"""Unit tests for hardware inventory, provider capability guards, and closed-book eval."""

from __future__ import annotations

import unittest

from shift.core.contracts import QAItem
from shift.inference import (
    InferenceOnlyProvider,
    ModelCapability,
    ProviderError,
    UnsupportedTrainingError,
    evaluate_closed_book,
    format_qa_prompt,
    probe_hardware,
)


class _StubProvider:
    """In-memory stub solely for testing evaluator scoring and isolation contracts."""

    def __init__(self, mapping: dict[str, str]) -> None:
        self.model_id = "stub-local"
        self.revision = "test"
        self.capabilities = ModelCapability(
            trainable=False,
            local_weights=False,
            supports_lora=False,
            supports_full_ft=False,
            provider_kind="stub",
        )
        self.mapping = mapping
        self.seen_prompts: list[str] = []

    def assert_trainable(self) -> None:
        raise UnsupportedTrainingError("stub is not trainable")

    def count_parameters(self) -> dict[str, int]:
        return {"total_params": 0, "trainable_params": 0, "param_bytes": 0}

    def generate(
        self,
        prompt: str,
        *,
        max_new_tokens: int = 24,
        temperature: float = 0.0,
        seed: int = 42,
    ) -> str:
        self.seen_prompts.append(prompt)
        for q, ans in self.mapping.items():
            if q in prompt:
                return ans
        return "unknown"


class ProviderTests(unittest.TestCase):
    def test_inference_only_provider_rejects_training_and_offline_gen(self):
        provider = InferenceOnlyProvider("hosted/proprietary-model")
        self.assertFalse(provider.capabilities.trainable)
        with self.assertRaises(UnsupportedTrainingError):
            provider.assert_trainable()
        with self.assertRaises(ProviderError):
            provider.generate("hello")

    def test_hardware_inventory_runs_without_gpu_failures(self):
        hw = probe_hardware()
        self.assertGreaterEqual(hw.cpu_count, 1)
        self.assertTrue(hw.python_version)
        self.assertIn(hw.selected_device, {"cpu", "cuda"})

    def test_closed_book_evaluator_normalizes_answers_and_omits_context(self):
        items = (
            QAItem("q1", "d1", "Which shelf?", "lilac"),
            QAItem("q2", "d1", "Which day?", "Tuesday"),
        )
        stub = _StubProvider({"Which shelf?": "  Lilac. \nExtra", "Which day?": "Monday"})
        res = evaluate_closed_book(
            stub,
            items,
            subject_id="stub",
            split="reward",
            dataset_version="v1",
        )
        self.assertEqual(res.num_correct, 1)
        self.assertEqual(res.num_total, 2)
        self.assertAlmostEqual(res.accuracy, 0.5)
        self.assertFalse(res.retrieval_enabled)
        self.assertFalse(res.source_context_provided)
        self.assertEqual(len(stub.seen_prompts), 2)
        self.assertEqual(stub.seen_prompts[0], format_qa_prompt("Which shelf?"))
        self.assertNotIn("Which shelf?", stub.seen_prompts[1])

    def test_empty_qa_rejected(self):
        stub = _StubProvider({})
        with self.assertRaises(ProviderError):
            evaluate_closed_book(
                stub,
                (),
                subject_id="stub",
                split="reward",
                dataset_version="v1",
            )


if __name__ == "__main__":
    unittest.main()
