"""Reproducible local CPU benchmark harness comparing base, RAG, raw SFT, and self-edit LoRA."""

from __future__ import annotations

import argparse
import gc
import json
import shutil
from pathlib import Path

from shift.core.contracts import SelfEditProposal, TrainingConfig, TrainingExample
from shift.datasets import build_manifest_from_split_dirs, load_context_split, load_qa_split
from shift.inference import (
    DEFAULT_MODEL_COMMIT,
    DEFAULT_MODEL_ID,
    LocalCausalLMProvider,
    evaluate_closed_book,
)
from shift.knowledge import LexicalRetriever, evaluate_rag_baseline
from shift.self_edit import ProposalBudget, propose_self_edits
from shift.training import train_lora_candidate


def main() -> int:
    parser = argparse.ArgumentParser(description="Run Shift local CPU benchmark comparison.")
    parser.add_argument("--dataset-root", type=Path, default=Path("examples/knowledge"))
    parser.add_argument("--dataset-name", default="depot-bulletins-v1")
    parser.add_argument("--split", choices=["train", "reward", "final"], default="reward")
    parser.add_argument("--snapshot-dir", type=Path, default=Path("models/SmolLM2-135M-Instruct"))
    parser.add_argument("--work-dir", type=Path, default=Path(".shift/benchmark"))
    parser.add_argument("--output", type=Path, default=Path(".shift/benchmark/report.json"))
    parser.add_argument("--raw-steps", type=int, default=6)
    parser.add_argument("--self-edit-steps", type=int, default=4)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()

    manifest = build_manifest_from_split_dirs(args.dataset_root, name=args.dataset_name)
    ctxs = load_context_split(manifest, args.split)
    qa = load_qa_split(
        manifest, args.split, purpose="reward" if args.split == "reward" else "evaluation"
    )
    shutil.rmtree(args.work_dir, ignore_errors=True)
    args.work_dir.mkdir(parents=True, exist_ok=True)

    base_p = LocalCausalLMProvider(args.snapshot_dir, cpu_threads=4)
    base_ev = evaluate_closed_book(
        base_p, qa, subject_id="base-closed-book", split=args.split, dataset_version=manifest.dataset_version
    )
    rag_ev = evaluate_rag_baseline(
        base_p, LexicalRetriever(ctxs), qa, subject_id="base-lexical-rag", split=args.split, dataset_version=manifest.dataset_version
    )
    del base_p
    gc.collect()

    raw_exs = tuple(
        TrainingExample(
            prompt=f"What does the bulletin for {c.title} state?",
            completion=c.text,
            source_id=c.source_id,
            context_hash=c.content_hash,
            kind="fact",
        )
        for c in ctxs
    )
    raw_cfg = TrainingConfig(
        DEFAULT_MODEL_ID, DEFAULT_MODEL_COMMIT, max_steps=args.raw_steps, learning_rate=5e-4, seed=args.seed
    )
    raw_art = train_lora_candidate(
        args.snapshot_dir,
        SelfEditProposal("raw-sft", f"{args.split}-all", "all", "raw", "raw-sft-v1", raw_exs),
        raw_cfg,
        args.work_dir / "raw_sft",
    )
    raw_p = LocalCausalLMProvider(args.snapshot_dir, adapter_path=Path(raw_art.adapter_path), cpu_threads=4)
    raw_ev = evaluate_closed_book(
        raw_p, qa, subject_id="raw-sft-lora", split=args.split, dataset_version=manifest.dataset_version
    )
    del raw_p
    gc.collect()

    gen_p = LocalCausalLMProvider(args.snapshot_dir, cpu_threads=4)
    se_res = propose_self_edits(
        gen_p, ctxs[0], policy_version="base-policy-v0", budget=ProposalBudget(max_candidates=1, max_attempts_per_candidate=2, max_new_tokens=180), seed=args.seed
    )
    del gen_p
    gc.collect()

    se_info = None
    if se_res.proposals:
        se_cfg = TrainingConfig(
            DEFAULT_MODEL_ID, DEFAULT_MODEL_COMMIT, max_steps=args.self_edit_steps, learning_rate=3e-4, seed=args.seed
        )
        se_art = train_lora_candidate(args.snapshot_dir, se_res.proposals[0], se_cfg, args.work_dir / "self_edit")
        se_p = LocalCausalLMProvider(args.snapshot_dir, adapter_path=Path(se_art.adapter_path), cpu_threads=4)
        se_ev = evaluate_closed_book(
            se_p,
            tuple(q for q in qa if q.source_id == ctxs[0].source_id),
            subject_id="self-edit-lora",
            split=args.split,
            dataset_version=manifest.dataset_version,
        )
        del se_p
        gc.collect()
        se_info = {"artifact": se_art.to_dict(), "eval": se_ev.to_dict()}

    payload = {
        "dataset_version": manifest.dataset_version,
        "split": args.split,
        "base_closed_book": base_ev.to_dict(),
        "lexical_rag": rag_ev.to_dict(),
        "raw_sft_lora": {"artifact": raw_art.to_dict(), "eval": raw_ev.to_dict()},
        "self_edit_lora": se_info,
    }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(payload, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    print(f"Wrote {args.output}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
