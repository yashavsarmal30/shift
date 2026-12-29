"""Real-world benchmark suite: SQuAD v1.1 (Wikipedia) + Depot Bulletins v1 comparison.

Compares 5 strategies under identical decoding on real questions:
1. Base Closed-Book (no context, no retrieval)
2. Lexical RAG (top_k=1, retrieval-enabled — explicitly tagged)
3. Raw-Passage SFT LoRA (closed-book, passage text only, zero QA keys)
4. SEAL-style Self-Edit LoRA (model-generated QA self-edits, zero QA keys, closed-book)
5. QA-SFT Upper Bound (memorization ceiling using passage QA pairs — clearly flagged
   as an upper bound, NOT held-out generalization)

Reports Exact Match, official SQuAD Token F1, Substring Containment, loss curves,
trainable parameters, adapter size, latency, peak RSS, and every per-question prediction.
"""

from __future__ import annotations

import argparse
import gc
import json
import shutil
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from shift.core.contracts import (
    Provenance,
    QAItem,
    SelfEditProposal,
    TaskContext,
    TrainingConfig,
    TrainingExample,
    contains_gold_answer,
    normalize_answer,
    sha256_text,
    squad_token_f1,
)
from shift.datasets import build_manifest_from_split_dirs, load_context_split, load_qa_split
from shift.inference import (
    DEFAULT_MODEL_COMMIT,
    DEFAULT_MODEL_ID,
    LocalCausalLMProvider,
    evaluate_closed_book,
    probe_hardware,
)
from shift.knowledge import LexicalRetriever, evaluate_rag_baseline
from shift.self_edit import ProposalBudget, propose_self_edits
from shift.training import train_lora_candidate

DEFAULT_SQUAD_INDICES = (120, 400, 800, 1200, 1600)


def _summarize_eval(ev_dict: dict[str, Any], *, label: str, training_meta: dict[str, Any] | None = None) -> dict[str, Any]:
    preds = ev_dict.get("predictions", [])
    total = len(preds)
    enriched: list[dict[str, Any]] = []
    em_hits = 0
    sub_hits = 0
    f1_sum = 0.0
    for p in preds:
        pred_txt = str(p.get("predicted", ""))
        ref_txt = str(p.get("reference", ""))
        em = normalize_answer(pred_txt) == normalize_answer(ref_txt)
        f1 = squad_token_f1(pred_txt, ref_txt)
        sub = contains_gold_answer(pred_txt, ref_txt)
        if em:
            em_hits += 1
        if sub:
            sub_hits += 1
        f1_sum += f1
        enriched.append(
            {
                "item_id": p["item_id"],
                "source_id": p["source_id"],
                "question": p["question"],
                "reference": ref_txt,
                "predicted": pred_txt,
                "exact_match": em,
                "token_f1": f1,
                "contains_gold": sub,
                "retrieved_source_ids": p.get("retrieved_source_ids", []),
            }
        )
    return {
        "method": label,
        "num_total": total,
        "exact_match_count": em_hits,
        "exact_match_rate": round(em_hits / total, 6) if total else 0.0,
        "mean_token_f1": round(f1_sum / total, 6) if total else 0.0,
        "contains_gold_count": sub_hits,
        "contains_gold_rate": round(sub_hits / total, 6) if total else 0.0,
        "retrieval_enabled": bool(ev_dict.get("retrieval_enabled", False)),
        "source_context_provided": bool(ev_dict.get("source_context_provided", False)),
        "elapsed_seconds": float(ev_dict.get("elapsed_seconds", 0.0)),
        "training": training_meta,
        "predictions": enriched,
    }


def _load_squad_slice(squad_path: Path, indices: tuple[int, ...]) -> tuple[list[TaskContext], list[QAItem]]:
    raw = json.loads(squad_path.read_text(encoding="utf-8"))
    contexts: list[TaskContext] = []
    qa_items: list[QAItem] = []
    for idx in indices:
        art = raw[idx]
        sid = f"squad-{idx}"
        title = str(art["title"])
        text = str(art["context"])
        contexts.append(
            TaskContext(
                context_id=f"squad-val:{sid}",
                source_id=sid,
                title=title,
                text=text,
                dataset_version="squad-v1.1-val-slice",
                split="val",
                content_hash=sha256_text(text),
                provenance=Provenance(
                    source_uri=squad_path.as_posix(),
                    connector="squad_json",
                    license="CC-BY-SA-4.0",
                    authorized=True,
                ),
            )
        )
        for q_i, q in enumerate(art["questions"]):
            qa_items.append(
                QAItem(
                    item_id=f"{sid}-q{q_i + 1}",
                    source_id=sid,
                    question=str(q["question"]),
                    answer=str(q["answer"]),
                )
            )
    return contexts, qa_items


def _run_dataset_suite(
    *,
    dataset_id: str,
    title: str,
    license_name: str,
    description: str,
    contexts: list[TaskContext],
    qa_items: list[QAItem],
    snapshot_dir: Path,
    work_dir: Path,
    max_steps: int,
    qa_upper_steps: int,
    seed: int,
) -> dict[str, Any]:
    shutil.rmtree(work_dir, ignore_errors=True)
    work_dir.mkdir(parents=True, exist_ok=True)
    methods: list[dict[str, Any]] = []

    base_p = LocalCausalLMProvider(snapshot_dir, cpu_threads=4)
    base_ev = evaluate_closed_book(
        base_p, qa_items, subject_id=f"{dataset_id}-base", split="benchmark", dataset_version=dataset_id, seed=seed
    )
    methods.append(_summarize_eval(base_ev.to_dict(), label="Base (closed-book)"))

    rag_ev = evaluate_rag_baseline(
        base_p,
        LexicalRetriever(contexts),
        qa_items,
        subject_id=f"{dataset_id}-rag",
        split="benchmark",
        dataset_version=dataset_id,
        top_k=1,
        seed=seed,
    )
    methods.append(_summarize_eval(rag_ev.to_dict(), label="Lexical RAG (top-1)"))
    del base_p
    gc.collect()

    raw_exs = tuple(
        TrainingExample(
            prompt=f"What are the key facts about {c.title}?",
            completion=c.text,
            source_id=c.source_id,
            context_hash=c.content_hash,
            kind="fact",
        )
        for c in contexts
    )
    raw_cfg = TrainingConfig(
        DEFAULT_MODEL_ID,
        DEFAULT_MODEL_COMMIT,
        lora_rank=8,
        lora_alpha=16,
        max_steps=max_steps,
        learning_rate=5e-4,
        max_seq_length=256,
        cpu_threads=4,
        seed=seed,
    )
    raw_art = train_lora_candidate(
        snapshot_dir,
        SelfEditProposal(f"raw-{dataset_id}", dataset_id, "all", "raw", "raw-sft-v1", raw_exs),
        raw_cfg,
        work_dir / "raw_sft",
    )
    raw_p = LocalCausalLMProvider(snapshot_dir, adapter_path=Path(raw_art.adapter_path), cpu_threads=4)
    raw_ev = evaluate_closed_book(
        raw_p, qa_items, subject_id=f"{dataset_id}-raw-sft", split="benchmark", dataset_version=dataset_id, seed=seed
    )
    del raw_p
    gc.collect()
    methods.append(
        _summarize_eval(
            raw_ev.to_dict(),
            label="Raw-Passage SFT LoRA",
            training_meta={
                "candidate_id": raw_art.candidate_id,
                "steps": raw_art.optimizer_steps,
                "trainable_params": raw_art.trainable_params,
                "initial_loss": raw_art.initial_loss,
                "final_loss": raw_art.final_loss,
                "loss_history": list(raw_art.loss_history),
                "param_l2_delta": raw_art.param_l2_delta,
                "adapter_bytes": raw_art.adapter_bytes,
                "elapsed_seconds": raw_art.elapsed_seconds,
                "peak_rss_bytes": raw_art.peak_rss_bytes,
            },
        )
    )

    gen_p = LocalCausalLMProvider(snapshot_dir, cpu_threads=4)
    se_examples: list[TrainingExample] = []
    se_failed = 0
    se_accepted_props = 0
    for idx, c in enumerate(contexts):
        res = propose_self_edits(
            gen_p,
            c,
            policy_version="base-policy-v0",
            budget=ProposalBudget(max_candidates=1, max_attempts_per_candidate=2, max_new_tokens=180),
            seed=seed + idx,
        )
        se_failed += len(res.failed_attempts)
        if res.proposals:
            se_accepted_props += len(res.proposals)
            se_examples.extend(res.proposals[0].examples)
    del gen_p
    gc.collect()

    if se_examples:
        se_art = train_lora_candidate(
            snapshot_dir,
            SelfEditProposal(f"se-{dataset_id}", dataset_id, "all", "se", "seal-self-edit-v1", tuple(se_examples)),
            raw_cfg,
            work_dir / "self_edit",
        )
        se_p = LocalCausalLMProvider(snapshot_dir, adapter_path=Path(se_art.adapter_path), cpu_threads=4)
        se_ev = evaluate_closed_book(
            se_p, qa_items, subject_id=f"{dataset_id}-self-edit", split="benchmark", dataset_version=dataset_id, seed=seed
        )
        del se_p
        gc.collect()
        methods.append(
            _summarize_eval(
                se_ev.to_dict(),
                label="Self-Edit LoRA (model QA)",
                training_meta={
                    "candidate_id": se_art.candidate_id,
                    "steps": se_art.optimizer_steps,
                    "trainable_params": se_art.trainable_params,
                    "initial_loss": se_art.initial_loss,
                    "final_loss": se_art.final_loss,
                    "loss_history": list(se_art.loss_history),
                    "param_l2_delta": se_art.param_l2_delta,
                    "adapter_bytes": se_art.adapter_bytes,
                    "elapsed_seconds": se_art.elapsed_seconds,
                    "peak_rss_bytes": se_art.peak_rss_bytes,
                    "proposals_accepted": se_accepted_props,
                    "proposal_failures": se_failed,
                    "examples_generated": len(se_examples),
                },
            )
        )

    qa_exs = tuple(
        TrainingExample(
            prompt=f"Answer concisely with only the exact short answer.\nQuestion: {q.question}",
            completion=q.answer,
            source_id=q.source_id,
            context_hash="qa-upper-bound",
            kind="qa",
        )
        for q in qa_items
    )
    qa_cfg = TrainingConfig(
        DEFAULT_MODEL_ID,
        DEFAULT_MODEL_COMMIT,
        lora_rank=8,
        lora_alpha=16,
        max_steps=qa_upper_steps,
        learning_rate=5e-4,
        max_seq_length=256,
        cpu_threads=4,
        seed=seed,
    )
    qa_art = train_lora_candidate(
        snapshot_dir,
        SelfEditProposal(f"qa-ub-{dataset_id}", dataset_id, "all", "ub", "oracle-qa-upper-bound", qa_exs),
        qa_cfg,
        work_dir / "qa_upper_bound",
    )
    qa_p = LocalCausalLMProvider(snapshot_dir, adapter_path=Path(qa_art.adapter_path), cpu_threads=4)
    qa_ev = evaluate_closed_book(
        qa_p, qa_items, subject_id=f"{dataset_id}-qa-upper", split="benchmark", dataset_version=dataset_id, seed=seed
    )
    del qa_p
    gc.collect()
    methods.append(
        _summarize_eval(
            qa_ev.to_dict(),
            label="QA-SFT LoRA (upper bound)",
            training_meta={
                "candidate_id": qa_art.candidate_id,
                "steps": qa_art.optimizer_steps,
                "trainable_params": qa_art.trainable_params,
                "initial_loss": qa_art.initial_loss,
                "final_loss": qa_art.final_loss,
                "loss_history": list(qa_art.loss_history),
                "param_l2_delta": qa_art.param_l2_delta,
                "adapter_bytes": qa_art.adapter_bytes,
                "elapsed_seconds": qa_art.elapsed_seconds,
                "peak_rss_bytes": qa_art.peak_rss_bytes,
                "note": "Memorization ceiling using QA pairs directly; not held-out generalization.",
            },
        )
    )

    return {
        "dataset_id": dataset_id,
        "title": title,
        "license": license_name,
        "description": description,
        "num_passages": len(contexts),
        "num_questions": len(qa_items),
        "passage_titles": [c.title for c in contexts],
        "methods": methods,
    }


def main() -> int:
    parser = argparse.ArgumentParser(description="Run Shift real-world benchmark comparison suite.")
    parser.add_argument("--snapshot-dir", type=Path, default=Path("models/SmolLM2-135M-Instruct"))
    parser.add_argument("--squad-val", type=Path, default=Path("general-knowledge/data/squad_val.json"))
    parser.add_argument("--depot-root", type=Path, default=Path("examples/knowledge"))
    parser.add_argument("--work-dir", type=Path, default=Path(".shift/real_world_bench"))
    parser.add_argument(
        "--output",
        type=Path,
        default=Path("artifacts/evidence/benchmarks/real_world_comparison.json"),
    )
    parser.add_argument("--max-steps", type=int, default=15)
    parser.add_argument("--qa-upper-steps", type=int, default=25)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()

    t0 = time.perf_counter()
    hw = probe_hardware().to_dict()
    datasets: list[dict[str, Any]] = []

    if args.squad_val.exists():
        sq_ctx, sq_qa = _load_squad_slice(args.squad_val, DEFAULT_SQUAD_INDICES)
        datasets.append(
            _run_dataset_suite(
                dataset_id="squad-v1.1-val-5art",
                title="SQuAD v1.1 (Real Wikipedia Slice)",
                license_name="CC-BY-SA-4.0",
                description="5 diverse Wikipedia passages (21 real-world questions) from general-knowledge/data/squad_val.json.",
                contexts=sq_ctx,
                qa_items=sq_qa,
                snapshot_dir=args.snapshot_dir,
                work_dir=args.work_dir / "squad",
                max_steps=args.max_steps,
                qa_upper_steps=args.qa_upper_steps,
                seed=args.seed,
            )
        )

    manifest = build_manifest_from_split_dirs(args.depot_root, name="depot-bulletins-v1")
    dp_ctx = list(load_context_split(manifest, "reward"))
    dp_qa = list(load_qa_split(manifest, "reward", purpose="reward"))
    datasets.append(
        _run_dataset_suite(
            dataset_id="depot-bulletins-v1-reward",
            title="Depot Bulletins v1 (Unseen Fictional Facts)",
            license_name="MIT",
            description="3 fictional operational bulletins (6 closed-book QA pairs) with zero pretraining contamination.",
            contexts=dp_ctx,
            qa_items=dp_qa,
            snapshot_dir=args.snapshot_dir,
            work_dir=args.work_dir / "depot",
            max_steps=args.max_steps,
            qa_upper_steps=args.qa_upper_steps,
            seed=args.seed,
        )
    )

    payload = {
        "generated_at": datetime.now(timezone.utc).isoformat(),
        "model_id": DEFAULT_MODEL_ID,
        "model_revision": DEFAULT_MODEL_COMMIT,
        "hardware": hw,
        "config": {
            "max_steps": args.max_steps,
            "qa_upper_steps": args.qa_upper_steps,
            "lora_rank": 8,
            "lora_alpha": 16,
            "learning_rate": 5e-4,
            "seed": args.seed,
            "decoding": "greedy, max_new_tokens=24",
        },
        "elapsed_seconds": round(time.perf_counter() - t0, 2),
        "datasets": datasets,
    }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")
    print(f"REAL_WORLD_BENCH_OK -> {args.output} ({payload['elapsed_seconds']}s)")
    for ds in datasets:
        print(f"\n=== {ds['title']} ({ds['num_questions']} Qs) ===")
        for m in ds["methods"]:
            print(
                f"  {m['method']:<28} EM={m['exact_match_count']}/{m['num_total']} ({m['exact_match_rate']:.1%})  "
                f"F1={m['mean_token_f1']:.3f}  Sub={m['contains_gold_count']}/{m['num_total']} ({m['contains_gold_rate']:.1%})"
            )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
