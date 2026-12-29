"""Simple lexical RAG baseline kept strictly separate from persistent adaptation."""

from __future__ import annotations

import re
import time
from typing import Any

from shift.core.contracts import (
    EvaluationResult,
    QAItem,
    TaskContext,
    normalize_answer,
    sha256_json,
)
from shift.inference.provider import ModelProvider, _extract_short_answer

_WORD_RE = re.compile(r"[a-z0-9]+")


def _tokens(text: str) -> set[str]:
    return set(_WORD_RE.findall(text.casefold()))


class LexicalRetriever:
    """In-memory token-overlap retriever for honest RAG baseline comparisons."""

    def __init__(self, contexts: tuple[TaskContext, ...] | list[TaskContext]) -> None:
        self._docs = [(ctx, _tokens(f"{ctx.title} {ctx.text}")) for ctx in contexts]

    def retrieve(self, query: str, *, top_k: int = 1) -> tuple[TaskContext, ...]:
        q_toks = _tokens(query)
        ranked = sorted(
            self._docs,
            key=lambda pair: (-len(q_toks & pair[1]), pair[0].source_id),
        )
        return tuple(ctx for ctx, _ in ranked[:top_k])


def evaluate_rag_baseline(
    provider: ModelProvider,
    retriever: LexicalRetriever,
    qa_items: tuple[QAItem, ...] | list[QAItem],
    *,
    subject_id: str,
    split: str,
    dataset_version: str,
    top_k: int = 1,
    max_new_tokens: int = 24,
    seed: int = 42,
) -> EvaluationResult:
    """Evaluate a model WITH retrieved source context (explicitly tagged retrieval_enabled=True)."""
    t0 = time.perf_counter()
    predictions: list[dict[str, Any]] = []
    num_correct = 0

    for item in qa_items:
        docs = retriever.retrieve(item.question, top_k=top_k)
        ctx_block = "\n".join(f"{d.title}: {d.text}" for d in docs)
        prompt = (
            f"Context:\n{ctx_block}\n\n"
            "Answer concisely with only the exact short answer from the context.\n"
            f"Question: {item.question}\nAnswer:"
        )
        raw = provider.generate(prompt, max_new_tokens=max_new_tokens, temperature=0.0, seed=seed)
        extracted = _extract_short_answer(raw)
        correct = normalize_answer(extracted) == normalize_answer(item.answer)
        if correct:
            num_correct += 1
        predictions.append(
            {
                "item_id": item.item_id,
                "source_id": item.source_id,
                "retrieved_source_ids": [d.source_id for d in docs],
                "question": item.question,
                "reference": item.answer,
                "raw_completion": raw,
                "predicted": extracted,
                "correct": correct,
            }
        )

    elapsed = round(time.perf_counter() - t0, 4)
    total = len(qa_items)
    decoding = {
        "temperature": 0.0,
        "do_sample": False,
        "max_new_tokens": max_new_tokens,
        "seed": seed,
        "top_k": top_k,
    }
    eval_id = (
        "eval-"
        + sha256_json(
            {"s": subject_id, "rag": True, "sp": split, "dv": dataset_version, "d": decoding}
        )[:12]
    )
    return EvaluationResult(
        eval_id=eval_id,
        subject_id=subject_id,
        split=split,
        dataset_version=dataset_version,
        scorer="normalized_exact_match_v1",
        num_correct=num_correct,
        num_total=total,
        accuracy=round(num_correct / total, 6) if total else 0.0,
        retrieval_enabled=True,
        source_context_provided=True,
        decoding=decoding,
        predictions=tuple(predictions),
        elapsed_seconds=elapsed,
        metadata={"baseline_type": "lexical_rag"},
    )
