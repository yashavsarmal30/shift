"""Research-domain adaptation workflows: knowledge incorporation and few-shot grids."""

from .few_shot import (
    ALLOWED_TRANSFORMS,
    FewShotTask,
    GridExample,
    apply_grid_transform,
    build_few_shot_training_examples,
    format_grid,
    synthetic_arc_tasks,
)

__all__ = [
    "ALLOWED_TRANSFORMS",
    "FewShotTask",
    "GridExample",
    "apply_grid_transform",
    "build_few_shot_training_examples",
    "format_grid",
    "synthetic_arc_tasks",
]
