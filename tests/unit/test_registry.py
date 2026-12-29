"""Unit tests for SQLite registry lifecycle, tampering detection, restarts, and rollback."""

from __future__ import annotations

import tempfile
import unittest
from pathlib import Path

from shift.core.contracts import CandidateArtifact, TrainingConfig
from shift.registry import (
    RegistryStore,
    StateTransitionError,
    TamperedArtifactError,
)
from shift.training import compute_adapter_dir_digest


def _make_artifact(root: Path, name: str, payload: bytes) -> CandidateArtifact:
    ad = root / name
    ad.mkdir(parents=True, exist_ok=True)
    (ad / "adapter_model.safetensors").write_bytes(payload)
    (ad / "adapter_config.json").write_text('{"r": 4}\n', encoding="utf-8")
    sha, total_bytes = compute_adapter_dir_digest(ad)
    return CandidateArtifact(
        candidate_id=f"cand-{name}",
        parent_model_id="m",
        parent_revision="r1",
        adapter_path=ad.as_posix(),
        adapter_sha256=sha,
        adapter_bytes=total_bytes,
        proposal_id="prop-1",
        context_id="ctx-1",
        source_id="d01",
        training_config=TrainingConfig("m", "r1"),
        trainable_params=100,
        total_params=1000,
        optimizer_steps=4,
        initial_loss=2.0,
        final_loss=1.0,
        loss_history=(2.0, 1.0),
        param_l2_delta=0.5,
        elapsed_seconds=5.0,
        peak_rss_bytes=1024,
        device="cpu",
    )


class RegistryTests(unittest.TestCase):
    def test_state_transitions_restart_persistence_and_rollback(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            db = root / "registry.sqlite"
            store = RegistryStore(db)
            self.assertEqual(store.schema_version(), 3)

            a1 = _make_artifact(root, "v1", b"weights-v1")
            a2 = _make_artifact(root, "v2", b"weights-v2")
            store.register_artifact(a1, tenant="acme", gates_passed=True)
            store.register_artifact(a2, tenant="acme", gates_passed=True)

            # Cannot jump directly from created -> deployed.
            with self.assertRaises(StateTransitionError):
                store.deploy_artifact(a1.candidate_id, tenant="acme")

            # Cannot approve without gates_passed.
            a_bad = _make_artifact(root, "bad", b"bad-weights")
            store.register_artifact(a_bad, tenant="acme", gates_passed=False)
            store.transition_artifact(a_bad.candidate_id, "training")
            store.transition_artifact(a_bad.candidate_id, "evaluating")
            store.transition_artifact(a_bad.candidate_id, "awaiting_approval")
            with self.assertRaises(StateTransitionError):
                store.transition_artifact(a_bad.candidate_id, "approved")

            for art in (a1, a2):
                store.transition_artifact(art.candidate_id, "training")
                store.transition_artifact(art.candidate_id, "evaluating")
                store.transition_artifact(art.candidate_id, "awaiting_approval")
                store.transition_artifact(art.candidate_id, "approved", actor="rev-1")

            store.deploy_artifact(a1.candidate_id, tenant="acme", actor="dep-1")
            store.deploy_artifact(a2.candidate_id, tenant="acme", actor="dep-1")

            # Re-open from disk to prove restart persistence.
            reloaded = RegistryStore(db)
            active = reloaded.get_active_deployment(tenant="acme")
            self.assertIsNotNone(active)
            assert active is not None
            self.assertEqual(active["candidate_id"], a2.candidate_id)

            rolled = reloaded.rollback_deployment(tenant="acme", actor="dep-1")
            self.assertEqual(rolled["candidate_id"], a1.candidate_id)
            self.assertEqual(len(reloaded.list_deployment_history(tenant="acme")), 3)

    def test_tampered_artifact_rejected_before_approval_or_deploy(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            store = RegistryStore(root / "registry.sqlite")
            art = _make_artifact(root, "tamper", b"clean-bytes")
            store.register_artifact(art, tenant="acme", gates_passed=True)
            store.transition_artifact(art.candidate_id, "training")
            store.transition_artifact(art.candidate_id, "evaluating")
            store.transition_artifact(art.candidate_id, "awaiting_approval")

            (Path(art.adapter_path) / "adapter_model.safetensors").write_bytes(b"evil-bytes")
            with self.assertRaises(TamperedArtifactError):
                store.transition_artifact(art.candidate_id, "approved")


if __name__ == "__main__":
    unittest.main()
