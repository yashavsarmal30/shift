"""Live PostgreSQL 16 integration check executed by GitHub Actions CI."""

from __future__ import annotations

import os
import pathlib
import tempfile
import threading
import time
from datetime import datetime, timedelta, timezone

from shift.core.contracts import CandidateArtifact, TrainingConfig
from shift.registry.postgres import PostgresRegistryStore
from shift.security import (
    AuthorizationError,
    authenticate_token,
    create_principal_token,
    revoke_principal,
)
from shift.training import compute_adapter_dir_digest
from shift.workers import JobWorker


def main() -> int:
    dsn = os.environ.get("SHIFT_POSTGRES_DSN", "").strip()
    if not dsn:
        raise SystemExit("SHIFT_POSTGRES_DSN is required")

    with PostgresRegistryStore(dsn, pool_min_size=1, pool_max_size=6) as store:
        assert store.schema_version() == 3, f"Expected schema v3, got {store.schema_version()}"

        # Concurrent multi-worker SKIP LOCKED job claiming
        for i in range(6):
            store.create_job(job_type="noop_ci", payload={"i": i}, tenant="cit")
        seen: list[tuple[str, int]] = []
        lock = threading.Lock()

        def make_handler(wid: str):
            def _handle(payload, cancel):
                time.sleep(0.05)
                with lock:
                    seen.append((wid, int(payload["i"])))
                return {"ok": True}

            return _handle

        with tempfile.TemporaryDirectory() as tmp:
            root = pathlib.Path(tmp)
            w1 = JobWorker(
                store,
                work_root=root / "w1",
                default_snapshot_dir=root,
                inline_execution=False,
                custom_handlers={"noop_ci": make_handler("ci-w1")},
                worker_id="ci-w1",
            )
            w2 = JobWorker(
                store,
                work_root=root / "w2",
                default_snapshot_dir=root,
                inline_execution=False,
                custom_handlers={"noop_ci": make_handler("ci-w2")},
                worker_id="ci-w2",
            )
            stop = threading.Event()
            t1 = threading.Thread(
                target=lambda: w1.serve_forever(poll_interval=0.01, stop_event=stop)
            )
            t2 = threading.Thread(
                target=lambda: w2.serve_forever(poll_interval=0.01, stop_event=stop)
            )
            t1.start()
            t2.start()
            deadline = time.monotonic() + 15.0
            while len(seen) < 6 and time.monotonic() < deadline:
                time.sleep(0.05)
            stop.set()
            t1.join(timeout=3.0)
            t2.join(timeout=3.0)
            assert len(seen) == 6 and len({i for _, i in seen}) == 6, seen

            # Crash / expired lease recovery
            stuck = store.create_job(job_type="noop_ci", payload={"i": 99}, tenant="cit")
            with store._conn() as conn:
                with conn.cursor() as cur:
                    cur.execute(
                        "UPDATE jobs SET status='running', worker_id='dead', "
                        "lease_expires_at=NOW() - INTERVAL '30 seconds' WHERE job_id=%s",
                        (stuck["job_id"],),
                    )
                conn.commit()
            assert store.recover_expired_leases(requeue=True) == 1
            recovered = w1.run_once()
            assert recovered is not None and recovered["status"] == "succeeded"

            # Modular domain adapter library, canary observation, and atomic rollback
            for nm in ("ci-d1", "ci-d2"):
                ad = root / nm
                ad.mkdir()
                (ad / "adapter_config.json").write_text('{"r":4}\n', encoding="utf-8")
                sha, sz = compute_adapter_dir_digest(ad)
                art = CandidateArtifact(
                    nm,
                    "m",
                    "r1",
                    ad.as_posix(),
                    sha,
                    sz,
                    "p",
                    "c",
                    "s",
                    TrainingConfig("m", "r1"),
                    1,
                    10,
                    1,
                    1.0,
                    0.5,
                    (1.0, 0.5),
                    0.1,
                    0.1,
                    1,
                    "cpu",
                )
                store.register_artifact(
                    art, tenant="cit", gates_passed=True, initial_state="awaiting_approval"
                )
                store.transition_artifact(nm, "approved", tenant="cit", actor="rev")
            store.upsert_domain_adapter(
                tenant="cit", domain="ops", candidate_id="ci-d1", keywords=["ops"], actor="dep"
            )
            store.upsert_domain_adapter(
                tenant="cit",
                domain="ops",
                candidate_id="ci-d2",
                keywords=["ops"],
                canary_candidate_id="ci-d1",
                canary_traffic_pct=20,
                actor="dep",
            )
            store.record_canary_observation(
                tenant="cit",
                domain="ops",
                slot_role="canary",
                candidate_id="ci-d1",
                latency_ms=11.0,
                score=0.95,
            )
            assert store.get_canary_comparison("ops", tenant="cit")["slots"][0]["requests"] == 1
            assert (
                store.rollback_domain_adapter("ops", tenant="cit", actor="dep")["candidate_id"]
                == "ci-d1"
            )

            # Inference metrics, session expiry, and expiring/revocable tokens
            store.record_inference_metric(
                request_id="req-ci-1",
                tenant="cit",
                slot="ops",
                serving_id="ci-d1",
                route_kind="domain_lora",
                prompt_tokens=10,
                completion_tokens=5,
                latency_ms=10.0,
                streamed=True,
                cache_hit=True,
            )
            assert store.get_inference_metrics_summary(tenant="cit")["requests_total"] == 1
            store.upsert_session_adapter(
                session_id="s-old",
                tenant="cit",
                adapter_path="",
                adapter_sha256="",
                base_model_id="m",
                base_revision="r1",
                steps_used=1,
                max_steps=12,
                ttl_seconds=1,
                expires_at=(datetime.now(timezone.utc) - timedelta(seconds=10)).isoformat(),
            )
            assert len(store.expire_stale_sessions()) == 1
            _, tok = create_principal_token(
                store,
                principal_id="p-ci",
                tenant="cit",
                role="viewer",
                display_name="V",
                expires_in_seconds=60,
            )
            assert authenticate_token(store, tok).principal_id == "p-ci"
            revoke_principal(store, principal_id="p-ci", actor="adm", tenant="cit")
            try:
                authenticate_token(store, tok)
                raise AssertionError("Revoked token must be rejected")
            except AuthorizationError:
                pass

    print("VERIFY_POSTGRES_CI_OK: schema=3 skip_locked=6 lease_recovery=1")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
