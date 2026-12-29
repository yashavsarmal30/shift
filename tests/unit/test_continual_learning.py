"""Unit tests for continual learning metrics, replay buffer, and adaptation decisions."""

from __future__ import annotations

import unittest

from shift.continual_learning import (
    AdaptationDecisionPolicy,
    ReplayBuffer,
    check_stability_gate,
    compute_continual_metrics,
    decide_adaptation,
)
from shift.core.contracts import Provenance, SourceRecord, TrainingExample


def _src(
    source_id: str,
    content_hash: str,
    *,
    authorized: bool = True,
    quality: float = 0.85,
    policy_flags: tuple[str, ...] = (),
    supersedes_hash: str | None = None,
) -> SourceRecord:
    return SourceRecord(
        source_id=source_id,
        title=f"Title {source_id}",
        text=f"Detailed factual statement for {source_id}.",
        content_hash=content_hash,
        provenance=Provenance(source_uri="local.jsonl", connector="jsonl", authorized=authorized),
        quality_score=quality,
        policy_flags=policy_flags,
        supersedes_hash=supersedes_hash,
    )


class ContinualMetricsTests(unittest.TestCase):
    def test_retention_forgetting_bwt_and_fwt(self):
        matrix = [
            {"t1": 1.0, "t2": 0.0, "t3": 0.0},
            {"t1": 0.5, "t2": 1.0, "t3": 0.0},
            {"t1": 0.5, "t2": 0.5, "t3": 1.0},
        ]
        m = compute_continual_metrics(
            ("t1", "t2", "t3"),
            matrix,
            base_scores={"t1": 0.0, "t2": 0.0, "t3": 0.0},
        )
        self.assertAlmostEqual(m.average_accuracy, (0.5 + 0.5 + 1.0) / 3, places=5)
        self.assertAlmostEqual(m.average_retention or 0.0, 0.5, places=5)
        self.assertAlmostEqual(m.average_forgetting or 0.0, 0.5, places=5)
        self.assertAlmostEqual(m.backward_transfer or 0.0, -0.5, places=5)
        self.assertAlmostEqual(m.forward_transfer or 0.0, 0.0, places=5)


class ReplayTests(unittest.TestCase):
    def test_bounded_authorized_replay_and_stability_gate(self):
        buf = ReplayBuffer(max_size=2, seed=42)
        with self.assertRaises(PermissionError):
            buf.add([TrainingExample("Q", "A", "s1", "h1")], authorized=False)

        exs = [
            TrainingExample("Q1", "A1", "s1", "h1"),
            TrainingExample("Q2", "A2", "s2", "h2"),
            TrainingExample("Q3", "A3", "s3", "h3"),
        ]
        buf.add(exs, authorized=True)
        self.assertEqual(len(buf), 2)
        sampled, manifest = buf.sample(2)
        self.assertEqual(len(sampled), 2)
        self.assertEqual(manifest.example_count, 2)
        self.assertTrue(manifest.examples_sha256)

        ok, failures = check_stability_gate({"t1": 1.0}, {"t1": 0.5}, max_per_task_drop=0.25)
        self.assertFalse(ok)
        self.assertTrue(any("t1" in f for f in failures))


class DecisionEngineTests(unittest.TestCase):
    def test_duplicate_conflict_forbidden_new_and_triggers(self):
        dup = decide_adaptation([_src("s1", "h1")], known_hashes=frozenset({"h1"}))
        self.assertEqual(dup.action, "skip_duplicate")

        conflict = decide_adaptation([_src("s1", "h2")], known_by_source={"s1": "h1"})
        self.assertEqual(conflict.action, "route_to_review")
        self.assertEqual(conflict.conflict_count, 1)

        unauth = decide_adaptation([_src("s1", "h1", authorized=False)])
        self.assertEqual(unauth.action, "reject_policy")

        flagged = decide_adaptation([_src("s1", "h1", policy_flags=("prompt_injection_ignore",))])
        self.assertEqual(flagged.action, "reject_policy")

        novel = decide_adaptation([_src("s1", "h1")])
        self.assertEqual(novel.action, "adapt_weights")
        self.assertTrue(novel.requires_human_approval)
        self.assertFalse(novel.auto_deploy_permitted)

        sched_blocked = decide_adaptation([_src("s1", "h1")], trigger="scheduled")
        self.assertEqual(sched_blocked.action, "route_to_review")

        sched_ok = decide_adaptation(
            [_src("s1", "h1")],
            trigger="scheduled",
            policy=AdaptationDecisionPolicy(allow_scheduled_triggers=True),
        )
        self.assertEqual(sched_ok.action, "adapt_weights")

        ephemeral = decide_adaptation([_src("s1", "h1")], ephemeral=True)
        self.assertEqual(ephemeral.action, "prefer_retrieval")


if __name__ == "__main__":
    unittest.main()
