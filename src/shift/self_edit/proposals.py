"""Model-generated self-edit proposals with strict schema, allowlist, and budget checks."""

from __future__ import annotations

import json
import re
from dataclasses import dataclass
from typing import Any

from shift.core.contracts import (
    SelfEditProposal,
    TaskContext,
    TrainingExample,
    normalize_text,
    sha256_json,
    sha256_text,
)
from shift.inference.provider import ModelProvider
from shift.ingestion.pipeline import detect_pii, detect_policy_flags

_JSON_FENCE_RE = re.compile(r"```(?:json)?\s*(.*?)```", re.DOTALL | re.IGNORECASE)
_ALLOWED_OVERRIDE_KEYS = frozenset(
    {"learning_rate", "max_steps", "lora_rank", "lora_alpha", "max_seq_length"}
)
_ALLOWED_EXAMPLE_KINDS = frozenset({"qa", "fact", "implication", "restatement"})
_ALLOWED_LORA_RANKS = frozenset({2, 4, 8})
_ALLOWED_LORA_ALPHAS = frozenset({4, 8, 16})


class ProposalError(ValueError):
    """Raised when a candidate self-edit violates schema, allowlist, safety, or budget."""


@dataclass(frozen=True)
class ProposalBudget:
    """Hard bounds enforced independently of model-proposed values."""

    max_candidates: int = 2
    max_attempts_per_candidate: int = 3
    max_examples: int = 6
    max_prompt_chars: int = 400
    max_completion_chars: int = 400
    min_learning_rate: float = 1e-5
    max_learning_rate: float = 1e-3
    min_steps: int = 1
    max_steps: int = 8
    min_seq_length: int = 64
    max_seq_length: int = 256
    max_new_tokens: int = 220


@dataclass(frozen=True)
class FailedAttempt:
    """Transparent record of a rejected model-generated proposal attempt."""

    candidate_index: int
    attempt_index: int
    reason: str
    raw_output_hash: str
    raw_excerpt: str


@dataclass(frozen=True)
class ProposalResult:
    """Aggregated outcome of generating self-edit proposals for one TaskContext."""

    proposals: tuple[SelfEditProposal, ...]
    failed_attempts: tuple[FailedAttempt, ...]
    duplicates_dropped: int


def build_self_edit_prompt(context: TaskContext, *, max_examples: int = 3) -> str:
    """Build a SEAL-inspired prompt requesting compact JSON training examples only.

    Uses one unrelated illustrative example so small instruction models emit grounded
    compact JSON rather than echoing schema placeholders.
    """
    return (
        "<|im_start|>system\n"
        "You convert a short passage into compact single-line JSON training QA pairs. "
        "Output ONLY valid minified JSON with no markdown fences and no extra words."
        "<|im_end|>\n"
        "<|im_start|>user\n"
        "Passage: At North Mill, spare hinges are kept in bin 7. Inspections happen on Friday.\n"
        "Emit up to 2 grounded QA pairs in compact JSON.\n"
        "<|im_end|>\n"
        "<|im_start|>assistant\n"
        '{"rationale":"mill facts","examples":['
        '{"kind":"qa","prompt":"Which bin holds spare hinges at North Mill?","completion":"7"},'
        '{"kind":"qa","prompt":"On which weekday do inspections happen at North Mill?","completion":"Friday"}'
        '],"training_overrides":{"max_steps":4,"learning_rate":0.0003}}'
        "<|im_end|>\n"
        "<|im_start|>user\n"
        f"Title: {context.title}\n"
        f"Passage: {context.text}\n"
        f"Emit up to {max_examples} grounded QA pairs in compact JSON.\n"
        "<|im_end|>\n"
        "<|im_start|>assistant\n"
    )


def _extract_json_object(raw_output: str) -> dict[str, Any]:
    text = raw_output.strip()
    if not text:
        raise ProposalError("Empty model output")
    fenced = _JSON_FENCE_RE.search(text)
    if fenced:
        text = fenced.group(1).strip()

    try:
        parsed = json.loads(text)
    except json.JSONDecodeError:
        start = text.find("{")
        end = text.rfind("}")
        if start == -1 or end <= start:
            raise ProposalError("No JSON object found in model output")
        try:
            parsed = json.loads(text[start : end + 1])
        except json.JSONDecodeError as exc:
            raise ProposalError(f"Invalid JSON in model output: {exc}") from exc

    if not isinstance(parsed, dict):
        raise ProposalError("Proposal root must be a JSON object")
    return parsed


def _validate_overrides(raw_overrides: Any, budget: ProposalBudget) -> dict[str, Any]:
    if raw_overrides is None:
        return {}
    if not isinstance(raw_overrides, dict):
        raise ProposalError("training_overrides must be a JSON object")
    unknown = set(raw_overrides.keys()) - _ALLOWED_OVERRIDE_KEYS
    if unknown:
        raise ProposalError(f"Disallowed training_overrides keys: {sorted(unknown)}")

    validated: dict[str, Any] = {}
    if "learning_rate" in raw_overrides:
        lr = raw_overrides["learning_rate"]
        if isinstance(lr, bool) or not isinstance(lr, (int, float)):
            raise ProposalError("learning_rate must be numeric")
        lr_f = float(lr)
        if not (budget.min_learning_rate <= lr_f <= budget.max_learning_rate):
            raise ProposalError(
                f"learning_rate {lr_f} outside [{budget.min_learning_rate}, "
                f"{budget.max_learning_rate}]"
            )
        validated["learning_rate"] = lr_f

    if "max_steps" in raw_overrides:
        steps = raw_overrides["max_steps"]
        if isinstance(steps, bool) or not isinstance(steps, int):
            raise ProposalError("max_steps must be an integer")
        if not (budget.min_steps <= steps <= budget.max_steps):
            raise ProposalError(
                f"max_steps {steps} outside [{budget.min_steps}, {budget.max_steps}]"
            )
        validated["max_steps"] = steps

    if "lora_rank" in raw_overrides:
        rank = raw_overrides["lora_rank"]
        if isinstance(rank, bool) or rank not in _ALLOWED_LORA_RANKS:
            raise ProposalError(f"lora_rank {rank!r} not in {sorted(_ALLOWED_LORA_RANKS)}")
        validated["lora_rank"] = rank

    if "lora_alpha" in raw_overrides:
        alpha = raw_overrides["lora_alpha"]
        if isinstance(alpha, bool) or alpha not in _ALLOWED_LORA_ALPHAS:
            raise ProposalError(f"lora_alpha {alpha!r} not in {sorted(_ALLOWED_LORA_ALPHAS)}")
        validated["lora_alpha"] = alpha

    if "max_seq_length" in raw_overrides:
        seq_len = raw_overrides["max_seq_length"]
        if isinstance(seq_len, bool) or not isinstance(seq_len, int):
            raise ProposalError("max_seq_length must be an integer")
        if not (budget.min_seq_length <= seq_len <= budget.max_seq_length):
            raise ProposalError(
                f"max_seq_length {seq_len} outside [{budget.min_seq_length}, "
                f"{budget.max_seq_length}]"
            )
        validated["max_seq_length"] = seq_len

    return validated


def parse_and_validate_proposal(
    raw_output: str,
    context: TaskContext,
    *,
    policy_version: str,
    budget: ProposalBudget | None = None,
) -> SelfEditProposal:
    """Validate raw model output against schema, allowlists, safety checks, and budget."""
    cfg = budget or ProposalBudget()
    if not context.provenance.authorized:
        raise ProposalError(f"Context {context.context_id!r} is not authorized")

    obj = _extract_json_object(raw_output)
    allowed_top = {"rationale", "examples", "training_overrides"}
    extra_top = set(obj.keys()) - allowed_top
    if extra_top:
        raise ProposalError(f"Disallowed top-level proposal keys: {sorted(extra_top)}")

    raw_examples = obj.get("examples")
    if not isinstance(raw_examples, list) or not raw_examples:
        raise ProposalError("Proposal must contain a non-empty 'examples' list")
    if len(raw_examples) > cfg.max_examples:
        raise ProposalError(f"Too many examples ({len(raw_examples)} > {cfg.max_examples})")

    overrides = _validate_overrides(obj.get("training_overrides"), cfg)
    rationale = obj.get("rationale", "")
    if not isinstance(rationale, str):
        raise ProposalError("rationale must be a string")
    rationale = normalize_text(rationale)[:300]
    rat_flags = detect_policy_flags(rationale)
    if rat_flags:
        raise ProposalError(f"Unsafe directive in rationale: {rat_flags}")

    examples: list[TrainingExample] = []
    seen_pairs: set[tuple[str, str]] = set()
    notes: list[str] = []

    for idx, item in enumerate(raw_examples, start=1):
        if not isinstance(item, dict):
            raise ProposalError(f"Example {idx} must be a JSON object")
        extra_keys = set(item.keys()) - {"prompt", "completion", "kind"}
        if extra_keys:
            raise ProposalError(f"Disallowed example keys at index {idx}: {sorted(extra_keys)}")
        prompt = item.get("prompt")
        completion = item.get("completion")
        kind = item.get("kind", "qa")
        if not isinstance(prompt, str) or not isinstance(completion, str):
            raise ProposalError(f"Example {idx} prompt and completion must be strings")
        if not isinstance(kind, str) or kind not in _ALLOWED_EXAMPLE_KINDS:
            raise ProposalError(f"Example {idx} kind {kind!r} not in allowlist")
        p_norm = normalize_text(prompt)
        c_norm = normalize_text(completion)
        if not p_norm or not c_norm:
            raise ProposalError(f"Example {idx} has empty prompt or completion")
        if len(p_norm) > cfg.max_prompt_chars or len(c_norm) > cfg.max_completion_chars:
            raise ProposalError(f"Example {idx} exceeds character budget")

        combined = f"{p_norm}\n{c_norm}"
        flags = detect_policy_flags(combined)
        if flags:
            raise ProposalError(f"Example {idx} failed policy check: {flags}")
        pii = detect_pii(combined)
        if pii:
            raise ProposalError(f"Example {idx} contains disallowed PII pattern: {pii}")

        pair_key = (p_norm.casefold(), c_norm.casefold())
        if pair_key in seen_pairs:
            notes.append(f"deduped_example_{idx}")
            continue
        seen_pairs.add(pair_key)
        examples.append(
            TrainingExample(
                prompt=p_norm,
                completion=c_norm,
                source_id=context.source_id,
                context_hash=context.content_hash,
                kind=kind,
                loss_on_completion_only=True,
                metadata={"context_id": context.context_id, "policy_version": policy_version},
            )
        )

    if not examples:
        raise ProposalError("No unique valid examples remain after validation")

    raw_hash = sha256_text(raw_output)
    prop_id = (
        "prop-"
        + sha256_json(
            {
                "ctx": context.content_hash,
                "pv": policy_version,
                "ex": [(e.prompt, e.completion, e.kind) for e in examples],
                "ov": overrides,
            }
        )[:12]
    )
    return SelfEditProposal(
        proposal_id=prop_id,
        context_id=context.context_id,
        source_id=context.source_id,
        context_hash=context.content_hash,
        policy_version=policy_version,
        examples=tuple(examples),
        training_overrides=overrides,
        raw_output=raw_output,
        raw_output_hash=raw_hash,
        rationale=rationale,
        validation_notes=tuple(notes),
    )


def propose_self_edits(
    provider: ModelProvider,
    context: TaskContext,
    *,
    policy_version: str = "base-policy-v0",
    budget: ProposalBudget | None = None,
    seed: int = 42,
    temperature: float = 0.2,
) -> ProposalResult:
    """Invoke a real model provider to generate, retry, validate, and deduplicate proposals.

    Never fabricates or falls back to a hardcoded successful output if generation fails.
    """
    cfg = budget or ProposalBudget()
    prompt = build_self_edit_prompt(context, max_examples=min(3, cfg.max_examples))
    proposals: list[SelfEditProposal] = []
    failed: list[FailedAttempt] = []
    seen_ids: set[str] = set()
    duplicates_dropped = 0

    for cand_idx in range(cfg.max_candidates):
        for attempt_idx in range(cfg.max_attempts_per_candidate):
            call_seed = seed + cand_idx * 101 + attempt_idx * 17
            call_temp = temperature if attempt_idx > 0 or cand_idx > 0 else max(temperature, 0.0)
            raw = provider.generate(
                prompt,
                max_new_tokens=cfg.max_new_tokens,
                temperature=call_temp,
                seed=call_seed,
            )
            try:
                proposal = parse_and_validate_proposal(
                    raw,
                    context,
                    policy_version=policy_version,
                    budget=cfg,
                )
            except ProposalError as exc:
                failed.append(
                    FailedAttempt(
                        candidate_index=cand_idx,
                        attempt_index=attempt_idx,
                        reason=str(exc),
                        raw_output_hash=sha256_text(raw),
                        raw_excerpt=raw.strip()[:240],
                    )
                )
                continue

            if proposal.proposal_id in seen_ids:
                duplicates_dropped += 1
                break
            seen_ids.add(proposal.proposal_id)
            proposals.append(proposal)
            break

    return ProposalResult(
        proposals=tuple(proposals),
        failed_attempts=tuple(failed),
        duplicates_dropped=duplicates_dropped,
    )
