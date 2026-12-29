"""Explicit retention, forgetting, backward transfer, and forward transfer definitions."""

from __future__ import annotations

from dataclasses import asdict, dataclass
from typing import Any


@dataclass(frozen=True)
class ContinualMetrics:
    """Measured continual learning summary across a sequential task matrix.

    Definitions (explicit, per continual-learning spec):
    - `average_accuracy`: mean accuracy across all tasks seen up to the final cycle.
    - `average_retention`: mean of (final_score[t] / initial_post_learn_score[t])
      for prior tasks where initial_post_learn_score[t] > 0 (None if no prior task > 0).
    - `average_forgetting`: mean of max(0, best_prior_score[t] - final_score[t])
      across all prior tasks (t < last cycle's new task).
    - `backward_transfer`: mean of (final_score[t] - score_when_learned[t])
      across all prior tasks (negative indicates forgetting).
    - `forward_transfer`: mean of (pre_learn_score[t] - base_zero_shot_score[t])
      across tasks introduced after cycle 0 (None if no pre-learn baseline provided).
    """

    num_cycles: int
    task_order: tuple[str, ...]
    score_matrix: tuple[dict[str, float], ...]
    average_accuracy: float
    average_retention: float | None
    average_forgetting: float | None
    backward_transfer: float | None
    forward_transfer: float | None
    per_task_forgetting: dict[str, float]

    def to_dict(self) -> dict[str, Any]:
        data = asdict(self)
        data["task_order"] = list(self.task_order)
        data["score_matrix"] = list(self.score_matrix)
        return data


def compute_continual_metrics(
    task_order: tuple[str, ...] | list[str],
    score_matrix: list[dict[str, float]],
    *,
    base_scores: dict[str, float] | None = None,
) -> ContinualMetrics:
    """Compute continual-learning metrics from cycle-indexed task evaluations.

    `score_matrix[i]` maps `task_id -> accuracy` evaluated right after training
    cycle `i` (introducing `task_order[i]`).
    """
    tasks = tuple(task_order)
    if not tasks:
        raise ValueError("task_order must be non-empty")
    if len(score_matrix) != len(tasks):
        raise ValueError("score_matrix length must match task_order length")

    final_row = score_matrix[-1]
    seen_scores = [float(final_row[t]) for t in tasks if t in final_row]
    avg_acc = round(sum(seen_scores) / len(seen_scores), 6) if seen_scores else 0.0

    per_task_forgetting: dict[str, float] = {}
    retentions: list[float] = []
    bwt_terms: list[float] = []
    fwt_terms: list[float] = []

    for idx, task_id in enumerate(tasks[:-1]):
        learned_score = float(score_matrix[idx][task_id])
        final_score = float(final_row[task_id])
        best_prior = max(float(score_matrix[c][task_id]) for c in range(len(tasks) - 1))
        forgetting = round(max(0.0, best_prior - final_score), 6)
        per_task_forgetting[task_id] = forgetting
        bwt_terms.append(final_score - learned_score)
        if learned_score > 0.0:
            retentions.append(final_score / learned_score)

    if base_scores is not None:
        for idx in range(1, len(tasks)):
            task_id = tasks[idx]
            if task_id in score_matrix[idx - 1] and task_id in base_scores:
                fwt_terms.append(
                    float(score_matrix[idx - 1][task_id]) - float(base_scores[task_id])
                )

    return ContinualMetrics(
        num_cycles=len(tasks),
        task_order=tasks,
        score_matrix=tuple(dict(row) for row in score_matrix),
        average_accuracy=avg_acc,
        average_retention=round(sum(retentions) / len(retentions), 6) if retentions else None,
        average_forgetting=(
            round(sum(per_task_forgetting.values()) / len(per_task_forgetting), 6)
            if per_task_forgetting
            else None
        ),
        backward_transfer=round(sum(bwt_terms) / len(bwt_terms), 6) if bwt_terms else None,
        forward_transfer=round(sum(fwt_terms) / len(fwt_terms), 6) if fwt_terms else None,
        per_task_forgetting=per_task_forgetting,
    )
