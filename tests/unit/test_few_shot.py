"""Unit tests for few-shot ARC-inspired grid transforms and augmentation allowlists."""

from __future__ import annotations

import unittest

from shift.adaptation import (
    apply_grid_transform,
    build_few_shot_training_examples,
    format_grid,
    synthetic_arc_tasks,
)


class FewShotTests(unittest.TestCase):
    def test_allowlisted_transforms_and_demo_isolation(self):
        grid = ((1, 0), (2, 3))
        self.assertEqual(apply_grid_transform(grid, "flip_h"), ((0, 1), (3, 2)))
        self.assertEqual(apply_grid_transform(grid, "flip_v"), ((2, 3), (1, 0)))
        self.assertEqual(apply_grid_transform(grid, "rot90"), ((2, 1), (3, 0)))
        with self.assertRaises(ValueError):
            apply_grid_transform(grid, "eval_python")

        task = synthetic_arc_tasks()[0]
        exs = build_few_shot_training_examples(task, transforms=("identity", "flip_h"))
        self.assertEqual(len(exs), 4)
        query_text = format_grid(task.test_query.input_grid)
        self.assertTrue(all(query_text not in ex.prompt for ex in exs))


if __name__ == "__main__":
    unittest.main()
