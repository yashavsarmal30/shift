"""SEAL few-shot ARC-inspired grid transformation and allowlisted augmentations.

Paper mapping: arXiv:2506.10943v2 Sections 3.2, 4.1, Appendix A.
Upstream reference: `few-shot/self-edit.py` (`get_augmenters`, `get_test_time_train_data`).
Uses a tiny synthetic grid benchmark for CPU verification without external ARC downloads.
"""

from __future__ import annotations

from dataclasses import dataclass

from shift.core.contracts import TrainingExample, sha256_text

ALLOWED_TRANSFORMS = frozenset({"identity", "rot90", "flip_h", "flip_v", "shift_colors"})


@dataclass(frozen=True)
class GridExample:
    """Single input/output integer grid pair."""

    input_grid: tuple[tuple[int, ...], ...]
    output_grid: tuple[tuple[int, ...], ...]


@dataclass(frozen=True)
class FewShotTask:
    """Few-shot demonstration pairs plus one held-out query pair."""

    task_id: str
    description: str
    demos: tuple[GridExample, ...]
    test_query: GridExample


def apply_grid_transform(
    grid: tuple[tuple[int, ...], ...],
    transform: str,
) -> tuple[tuple[int, ...], ...]:
    """Apply an allowlisted deterministic transformation to a 2D integer grid."""
    if transform not in ALLOWED_TRANSFORMS:
        raise ValueError(f"Transform {transform!r} not in allowlist {sorted(ALLOWED_TRANSFORMS)}")
    if transform == "identity":
        return grid
    if transform == "rot90":
        rows = len(grid)
        cols = len(grid[0]) if rows else 0
        return tuple(tuple(grid[rows - 1 - r][c] for r in range(rows)) for c in range(cols))
    if transform == "flip_h":
        return tuple(tuple(reversed(row)) for row in grid)
    if transform == "flip_v":
        return tuple(reversed(grid))
    # Deterministic non-zero palette shift preserving 0 background.
    return tuple(tuple((cell % 9) + 1 if cell > 0 else 0 for cell in row) for row in grid)


def format_grid(grid: tuple[tuple[int, ...], ...]) -> str:
    """Render a 2D grid canonically as space-separated digit rows."""
    return "\n".join(" ".join(str(cell) for cell in row) for row in grid)


def build_few_shot_training_examples(
    task: FewShotTask,
    transforms: tuple[str, ...] = ("identity", "flip_h"),
) -> tuple[TrainingExample, ...]:
    """Build augmented test-time-training examples strictly from demos (never test_query)."""
    if not transforms:
        raise ValueError("At least one allowlisted transform is required")
    for t in transforms:
        if t not in ALLOWED_TRANSFORMS:
            raise ValueError(f"Disallowed transform directive: {t!r}")

    ctx_hash = sha256_text(
        "\n".join(f"{format_grid(d.input_grid)}->{format_grid(d.output_grid)}" for d in task.demos)
    )
    examples: list[TrainingExample] = []
    for transform in transforms:
        for idx, demo in enumerate(task.demos):
            aug_in = apply_grid_transform(demo.input_grid, transform)
            aug_out = apply_grid_transform(demo.output_grid, transform)
            examples.append(
                TrainingExample(
                    prompt=f"Transform grid:\n{format_grid(aug_in)}",
                    completion=format_grid(aug_out),
                    source_id=task.task_id,
                    context_hash=ctx_hash,
                    kind="fact",
                    loss_on_completion_only=True,
                    metadata={"transform": transform, "demo_index": idx},
                )
            )
    return tuple(examples)


def synthetic_arc_tasks() -> tuple[FewShotTask, ...]:
    """Original fictional 2x2/3x3 grid tasks authored for Shift CPU verification."""
    return (
        FewShotTask(
            task_id="grid-flip-h-1",
            description="Mirror each row left to right.",
            demos=(
                GridExample(((1, 0, 2), (0, 3, 0)), ((2, 0, 1), (0, 3, 0))),
                GridExample(((4, 5, 0), (1, 1, 2)), ((0, 5, 4), (2, 1, 1))),
            ),
            test_query=GridExample(((6, 0, 7), (8, 9, 0)), ((7, 0, 6), (0, 9, 8))),
        ),
        FewShotTask(
            task_id="grid-swap-1-2",
            description="Swap color 1 with color 2 while keeping 0 unchanged.",
            demos=(
                GridExample(((1, 0), (2, 1)), ((2, 0), (1, 2))),
                GridExample(((2, 2), (0, 1)), ((1, 1), (0, 2))),
            ),
            test_query=GridExample(((1, 2), (0, 1)), ((2, 1), (0, 2))),
        ),
    )
