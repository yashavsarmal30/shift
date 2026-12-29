"""Bounded, authorized, versioned experience replay buffer and stability gates."""

from __future__ import annotations

import json
import random
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any

from shift.core.contracts import TrainingExample, sha256_json


@dataclass(frozen=True)
class ReplayManifest:
    """Immutable metadata describing a replay snapshot mixed into an adaptation run."""

    manifest_id: str
    max_examples: int
    source_ids: tuple[str, ...]
    example_count: int
    examples_sha256: str

    def to_dict(self) -> dict[str, Any]:
        data = asdict(self)
        data["source_ids"] = list(self.source_ids)
        return data


class ReplayBuffer:
    """Authorized bounded replay buffer keeping representative prior-task examples."""

    def __init__(self, max_size: int = 32, *, seed: int = 42) -> None:
        if max_size <= 0:
            raise ValueError("max_size must be positive")
        self.max_size = max_size
        self.seed = seed
        self._items: list[tuple[TrainingExample, str]] = []
        self._seen_keys: set[tuple[str, str, str]] = set()

    def add(
        self,
        examples: tuple[TrainingExample, ...] | list[TrainingExample],
        *,
        authorized: bool = True,
    ) -> int:
        """Add authorized examples up to capacity, skipping duplicates and superseded duplicates."""
        if not authorized:
            raise PermissionError("Refusing to add unauthorized examples to replay buffer")
        added = 0
        for ex in examples:
            key = (ex.source_id, ex.prompt.casefold(), ex.completion.casefold())
            if key in self._seen_keys:
                continue
            self._seen_keys.add(key)
            self._items.append((ex, ex.source_id))
            added += 1
        if len(self._items) > self.max_size:
            rng = random.Random(self.seed + len(self._items))
            # Retain at least one item per source where possible, deterministically trimming excess.
            keep_indices: list[int] = []
            seen_sources: set[str] = set()
            for idx, (_, sid) in enumerate(self._items):
                if sid not in seen_sources and len(keep_indices) < self.max_size:
                    keep_indices.append(idx)
                    seen_sources.add(sid)
            remaining = [i for i in range(len(self._items)) if i not in set(keep_indices)]
            rng.shuffle(remaining)
            need = self.max_size - len(keep_indices)
            selected_idx = sorted(keep_indices + remaining[:need])
            self._items = [self._items[i] for i in selected_idx]
            self._seen_keys = {
                (e.source_id, e.prompt.casefold(), e.completion.casefold()) for e, _ in self._items
            }
        return added

    def sample(
        self, k: int, *, exclude_source_ids: frozenset[str] = frozenset()
    ) -> tuple[tuple[TrainingExample, ...], ReplayManifest]:
        """Deterministically sample up to k prior-task replay examples with manifest hash."""
        eligible = [ex for ex, sid in self._items if sid not in exclude_source_ids]
        if k <= 0 or not eligible:
            empty_hash = sha256_json([])
            return (), ReplayManifest(
                manifest_id=f"replay-{empty_hash[:12]}",
                max_examples=k,
                source_ids=(),
                example_count=0,
                examples_sha256=empty_hash,
            )
        rng = random.Random(self.seed)
        ordered = sorted(eligible, key=lambda e: (e.source_id, e.prompt, e.completion))
        if len(ordered) > k:
            chosen = tuple(rng.sample(ordered, k))
        else:
            chosen = tuple(ordered)
        payload = [e.to_dict() for e in chosen]
        digest = sha256_json(payload)
        manifest = ReplayManifest(
            manifest_id=f"replay-{digest[:12]}",
            max_examples=k,
            source_ids=tuple(sorted({e.source_id for e in chosen})),
            example_count=len(chosen),
            examples_sha256=digest,
        )
        return chosen, manifest

    def save(self, path: Path) -> Path:
        """Persist replay buffer items as JSONL."""
        path.parent.mkdir(parents=True, exist_ok=True)
        lines = [json.dumps(ex.to_dict(), sort_keys=True) for ex, _ in self._items]
        path.write_text("\n".join(lines) + ("\n" if lines else ""), encoding="utf-8")
        return path

    def __len__(self) -> int:
        return len(self._items)


def check_stability_gate(
    prior_scores_before: dict[str, float],
    prior_scores_after: dict[str, float],
    *,
    max_per_task_drop: float = 0.25,
    max_mean_drop: float = 0.15,
) -> tuple[bool, tuple[str, ...]]:
    """Reject a candidate if prior-task performance regresses beyond configured bounds."""
    failures: list[str] = []
    common = sorted(set(prior_scores_before) & set(prior_scores_after))
    if not common:
        return True, ()
    drops: list[float] = []
    for task_id in common:
        drop = round(prior_scores_before[task_id] - prior_scores_after[task_id], 6)
        drops.append(drop)
        if drop > max_per_task_drop:
            failures.append(f"task_regression:{task_id}:drop={drop}>{max_per_task_drop}")
    mean_drop = round(sum(drops) / len(drops), 6)
    if mean_drop > max_mean_drop:
        failures.append(f"mean_regression:drop={mean_drop}>{max_mean_drop}")
    return len(failures) == 0, tuple(failures)
