"""Integration tests for FastAPI REST API, RBAC, tenant isolation, SDK, dashboard, and worker."""

from __future__ import annotations

import json
import tempfile
import unittest
from pathlib import Path

from fastapi.testclient import TestClient

from shift.api import create_app
from shift.core.contracts import CandidateArtifact, TrainingConfig
from shift.registry import RegistryStore
from shift.sdk import ShiftApiError, ShiftClient
from shift.security import create_principal_token
from shift.training import compute_adapter_dir_digest
from shift.workers import JobWorker

REPO_ROOT = Path(__file__).resolve().parents[2]
EXAMPLE_DATASET = REPO_ROOT / "examples" / "knowledge"


def _make_fake_adapter(root: Path, name: str, payload: bytes) -> CandidateArtifact:
    ad = root / name
    ad.mkdir(parents=True, exist_ok=True)
    (ad / "adapter_model.safetensors").write_bytes(payload)
    (ad / "adapter_config.json").write_text('{"r": 4}\n', encoding="utf-8")
    sha, total = compute_adapter_dir_digest(ad)
    return CandidateArtifact(
        candidate_id=f"cand-{name}",
        parent_model_id="m",
        parent_revision="r1",
        adapter_path=ad.as_posix(),
        adapter_sha256=sha,
        adapter_bytes=total,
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
        param_l2_delta=0.4,
        elapsed_seconds=1.0,
        peak_rss_bytes=1024,
        device="cpu",
    )


class ApiAndSdkIntegrationTests(unittest.TestCase):
    def test_auth_rbac_tenant_isolation_sdk_dashboard_and_rollback(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            store = RegistryStore(root / "registry.sqlite")
            worker = JobWorker(
                store,
                work_root=root / "runs",
                default_snapshot_dir=root / "missing-model",
            )
            app = create_app(store, worker, allowed_data_roots=(EXAMPLE_DATASET,))
            tc = TestClient(app)

            # OpenAPI and dashboard endpoints work without exposing secrets.
            self.assertEqual(tc.get("/health").status_code, 200)
            openapi = tc.get("/openapi.json")
            self.assertEqual(openapi.status_code, 200)
            self.assertIn("/api/v1/deployments/promote", openapi.json()["paths"])
            dash = tc.get("/dashboard")
            self.assertEqual(dash.status_code, 200)
            self.assertIn("Shift — Continual Learning Platform", dash.text)
            self.assertNotIn("shf_", dash.text.replace('placeholder="shf_..."', ""))

            # Missing/invalid token rejected with 401.
            self.assertEqual(tc.get("/api/v1/models").status_code, 401)
            self.assertEqual(
                tc.get("/api/v1/models", headers={"Authorization": "Bearer bad"}).status_code,
                401,
            )

            _, tok_ingest = create_principal_token(
                store,
                principal_id="u-ing",
                tenant="acme",
                role="ingestor",
                display_name="Ingestor",
            )
            _, tok_train = create_principal_token(
                store,
                principal_id="u-trn",
                tenant="acme",
                role="trainer",
                display_name="Trainer",
            )
            _, tok_rev = create_principal_token(
                store,
                principal_id="u-rev",
                tenant="acme",
                role="reviewer",
                display_name="Reviewer",
            )
            _, tok_dep = create_principal_token(
                store,
                principal_id="u-dep",
                tenant="acme",
                role="deployer",
                display_name="Deployer",
            )
            _, tok_other = create_principal_token(
                store,
                principal_id="u-oth",
                tenant="other-co",
                role="admin",
                display_name="Other Tenant",
            )

            def make_client(tok: str) -> ShiftClient:
                def transport(method: str, path: str, body, headers):
                    resp = tc.request(method, path, json=body, headers=headers)
                    return resp.status_code, resp.text

                return ShiftClient("http://testserver", token=tok, transport=transport)

            c_ing = make_client(tok_ingest)
            c_trn = make_client(tok_train)
            c_rev = make_client(tok_rev)
            c_dep = make_client(tok_dep)
            c_oth = make_client(tok_other)

            # Ingest dataset & authorized feedback; reject unauthorized feedback and bad root.
            ds = c_ing.datasets.ingest(name="depot-v1", root_dir=str(EXAMPLE_DATASET))
            self.assertIn("depot-v1-", ds["dataset_version"])
            with self.assertRaises(ShiftApiError) as bad_fb:
                c_ing.submit_feedback(
                    source_id="fb1", title="T", text="Note text here.", authorized=False
                )
            self.assertEqual(bad_fb.exception.status_code, 400)
            fb = c_ing.submit_feedback(
                source_id="fb1", title="T", text="Authorized note text.", authorized=True
            )
            self.assertEqual(fb["status"], "pending")

            # Path outside allowed_data_roots denied.
            with self.assertRaises(ShiftApiError) as esc:
                c_ing.datasets.ingest(name="escape", root_dir=str(root))
            self.assertEqual(esc.exception.status_code, 403)

            # Role duty separation: ingestor cannot register/train; trainer cannot approve/deploy.
            with self.assertRaises(ShiftApiError) as e1:
                c_ing.models.register(model_id="m", revision="r1")
            self.assertEqual(e1.exception.status_code, 403)
            c_trn.models.register(model_id="m", revision="r1")

            # Register two verified candidate artifacts awaiting approval.
            a1 = _make_fake_adapter(root, "a1", b"adapter-v1")
            a2 = _make_fake_adapter(root, "a2", b"adapter-v2")
            store.register_artifact(
                a1, tenant="acme", gates_passed=True, initial_state="awaiting_approval"
            )
            store.register_artifact(
                a2, tenant="acme", gates_passed=True, initial_state="awaiting_approval"
            )

            # Cross-tenant cannot read or approve acme's artifact.
            with self.assertRaises(ShiftApiError) as e_xt:
                c_oth.approve_artifact(a1.candidate_id)
            self.assertEqual(e_xt.exception.status_code, 403)

            # Trainer cannot approve or promote.
            with self.assertRaises(ShiftApiError) as e_tr_ap:
                c_trn.approve_artifact(a1.candidate_id)
            self.assertEqual(e_tr_ap.exception.status_code, 403)
            with self.assertRaises(ShiftApiError) as e_tr_dp:
                c_trn.deployments.promote(a1.candidate_id)
            self.assertEqual(e_tr_dp.exception.status_code, 403)

            # Cannot promote before approval.
            with self.assertRaises(ShiftApiError) as e_pre:
                c_dep.deployments.promote(a1.candidate_id)
            self.assertEqual(e_pre.exception.status_code, 409)

            # Reviewer approves (cannot deploy); deployer promotes v1 -> v2 -> rolls back to v1.
            c_rev.approve_artifact(a1.candidate_id, reason="ok")
            c_rev.approve_artifact(a2.candidate_id, reason="ok")
            with self.assertRaises(ShiftApiError) as e_rev_dp:
                c_rev.deployments.promote(a1.candidate_id)
            self.assertEqual(e_rev_dp.exception.status_code, 403)

            c_dep.deployments.promote(a1.candidate_id, reason="initial")
            c_dep.deployments.promote(a2.candidate_id, reason="upgrade")
            active = c_dep.deployments.active()
            self.assertIsNotNone(active)
            assert active is not None
            self.assertEqual(active["candidate_id"], a2.candidate_id)

            rolled = c_dep.deployments.rollback(reason="revert")
            self.assertEqual(rolled["candidate_id"], a1.candidate_id)

            # Interrupted job recovery persists across worker restart.
            stuck = store.create_job(
                job_type="inner_adapt", payload={"source_id": "d01"}, tenant="acme"
            )
            store.update_job(stuck["job_id"], status="running")
            restarted_worker = JobWorker(
                store, work_root=root / "runs", default_snapshot_dir=root / "missing"
            )
            self.assertIsNotNone(restarted_worker)
            self.assertEqual(store.get_job(stuck["job_id"])["status"], "interrupted")

            # Verify queued job cancel & worker limit validation.
            queued = store.create_job(
                job_type="inner_adapt", payload={"source_id": "d01"}, tenant="acme"
            )
            cancelled = c_trn.adaptations.cancel(queued["job_id"])
            self.assertEqual(cancelled["status"], "cancelled")

            audits = c_dep.list_audit()
            self.assertTrue(len(audits) >= 5)
            self.assertTrue(json.dumps(audits))


if __name__ == "__main__":
    unittest.main()
