"""Unit tests for SQuAD v1.1 token F1, normalization, and substring containment scorers."""

from __future__ import annotations

import unittest

from shift.core.contracts import (
    contains_gold_answer,
    normalize_squad_text,
    squad_token_f1,
)


class SquadMetricTests(unittest.TestCase):
    def test_normalization_f1_and_containment(self):
        self.assertEqual(normalize_squad_text("The Denver Broncos!"), "denver broncos")
        self.assertAlmostEqual(squad_token_f1("Denver Broncos", "the Denver Broncos."), 1.0)
        self.assertAlmostEqual(
            squad_token_f1("in Santa Clara", "Santa Clara, California"), 0.666667, places=5
        )
        self.assertEqual(squad_token_f1("", "amber"), 0.0)
        self.assertTrue(contains_gold_answer("It sits on the coral bin.", "coral"))
        self.assertFalse(contains_gold_answer("The tray is blue.", "coral"))


if __name__ == "__main__":
    unittest.main()
