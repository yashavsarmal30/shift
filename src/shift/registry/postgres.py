"""PostgreSQL-backed immutable artifact registry using psycopg v3."""

from __future__ import annotations

import json
import uuid
from contextlib import contextmanager
from pathlib import Path
from typing import Any, Iterator

from shift.core.contracts import (
    CandidateArtifact,
    EvaluationResult,
    PolicyVersion,
    SelfEditProposal,
)
from shift.registry.store import (
    ALLOWED_TRANSITIONS,
    ARTIFACT_STATES,
    RegistryError,
    StateTransitionError,
    TamperedArtifactError,
    utc_now_iso,
)
from shift.training.lora import compute_adapter_dir_digest

_DEFAULT_SQL_PATH = Path(__file__).with_name("postgres_init.sql")
_PHASE08_SQL_PATH = Path(__file__).with_name("postgres_0002_phase08.sql")
_NUMBERED_MIGRATIONS: tuple[tuple[int, Path], ...] = (
    (2, _DEFAULT_SQL_PATH),
    (3, _PHASE08_SQL_PATH),
)


class PostgresRegistryStore:
    """PostgreSQL implementation of Shift's registry with psycopg_pool and SKIP LOCKED leases."""

    def __init__(
        self,
        dsn: str,
        *,
        migration_sql_path: Path | None = None,
        pool_min_size: int = 1,
        pool_max_size: int = 10,
    ) -> None:
        try:
            import psycopg  # type: ignore[import-not-found]
            from psycopg.rows import dict_row  # type: ignore[import-not-found]
            from psycopg_pool import ConnectionPool  # type: ignore[import-not-found]
        except ImportError as exc:
            raise RegistryError(
                "PostgreSQL registry requires optional extra `uv sync --extra connectors` "
                "(psycopg[binary] and psycopg-pool)"
            ) from exc
        self._psycopg = psycopg
        self._dict_row = dict_row
        self.dsn = dsn
        self._migration_sql_path = migration_sql_path
        self._pool = ConnectionPool(
            conninfo=dsn,
            min_size=max(1, int(pool_min_size)),
            max_size=max(1, int(pool_max_size)),
            open=True,
            kwargs={"connect_timeout": 10, "row_factory": dict_row},
        )
        self._migrate()

    def close(self) -> None:
        """Close underlying psycopg connection pool cleanly."""
        if getattr(self, "_pool", None) is not None:
            self._pool.close()

    def __enter__(self) -> "PostgresRegistryStore":
        return self

    def __exit__(self, *_: object) -> None:
        self.close()

    @contextmanager
    def _conn(self) -> Iterator[Any]:
        with self._pool.connection() as conn:
            yield conn

    def _migrate(self) -> None:
        migrations: list[tuple[int, Path]] = (
            [(2, self._migration_sql_path), (3, _PHASE08_SQL_PATH)]
            if self._migration_sql_path is not None
            else list(_NUMBERED_MIGRATIONS)
        )
        with self._conn() as conn:
            with conn.cursor() as cur:
                cur.execute(
                    "CREATE TABLE IF NOT EXISTS schema_migrations ("
                    "version INTEGER PRIMARY KEY, "
                    "applied_at TIMESTAMPTZ NOT NULL DEFAULT NOW())"
                )
                cur.execute("SELECT version FROM schema_migrations")
                applied = {int(r["version"]) for r in cur.fetchall()}
                for version, sql_path in migrations:
                    if version not in applied and sql_path.is_file():
                        cur.execute(sql_path.read_text(encoding="utf-8"))
                        cur.execute(
                            "INSERT INTO schema_migrations (version) VALUES (%s) "
                            "ON CONFLICT (version) DO NOTHING",
                            (version,),
                        )
            conn.commit()

    def schema_version(self) -> int:
        with self._conn() as conn:
            with conn.cursor() as cur:
                cur.execute("SELECT MAX(version) AS v FROM schema_migrations")
                row = cur.fetchone()
        return int(row["v"]) if row and row["v"] is not None else 0

    @staticmethod
    def _iso(val: Any) -> Any:
        return val.isoformat() if hasattr(val, "isoformat") else val

    def record_audit(
        self,
        *,
        tenant: str,
        actor: str,
        action: str,
        resource_type: str,
        resource_id: str,
        outcome: str,
        details: dict[str, Any] | None = None,
    ) -> str:
        audit_id = f"aud-{uuid.uuid4().hex[:12]}"
        with self._conn() as conn:
            with conn.cursor() as cur:
                cur.execute(
                    "INSERT INTO audit_events "
                    "(audit_id, tenant, actor, action, resource_type, resource_id, "
                    "outcome, details_json) VALUES (%s,%s,%s,%s,%s,%s,%s,%s::jsonb)",
                    (
                        audit_id,
                        tenant,
                        actor,
                        action,
                        resource_type,
                        resource_id,
                        outcome,
                        json.dumps(details or {}, sort_keys=True),
                    ),
                )
            conn.commit()
        return audit_id

    def list_audit_events(
        self,
        *,
        tenant: str | None = None,
        limit: int = 100,
        offset: int = 0,
    ) -> list[dict[str, Any]]:
        with self._conn() as conn:
            with conn.cursor() as cur:
                if tenant is not None:
                    cur.execute(
                        "SELECT * FROM audit_events WHERE tenant = %s "
                        "ORDER BY created_at DESC LIMIT %s OFFSET %s",
                        (tenant, limit, offset),
                    )
                else:
                    cur.execute(
                        "SELECT * FROM audit_events ORDER BY created_at DESC LIMIT %s OFFSET %s",
                        (limit, offset),
                    )
                rows = cur.fetchall()
        return [
            {
                "audit_id": r["audit_id"],
                "tenant": r["tenant"],
                "actor": r["actor"],
                "action": r["action"],
                "resource_type": r["resource_type"],
                "resource_id": r["resource_id"],
                "outcome": r["outcome"],
                "details": r["details_json"],
                "created_at": self._iso(r["created_at"]),
            }
            for r in rows
        ]

    def register_model(
        self,
        *,
        model_id: str,
        revision: str,
        provider_kind: str,
        trainable: bool,
        tenant: str = "default",
        snapshot_path: str | None = None,
        safetensors_sha256: str | None = None,
        license_name: str = "unspecified",
        metadata: dict[str, Any] | None = None,
        actor: str = "system",
    ) -> dict[str, Any]:
        with self._conn() as conn:
            with conn.cursor() as cur:
                cur.execute(
                    "INSERT INTO models "
                    "(model_id, tenant, provider_kind, revision, snapshot_path, safetensors_sha256, "
                    "trainable, license, metadata_json) "
                    "VALUES (%s,%s,%s,%s,%s,%s,%s,%s,%s::jsonb) "
                    "ON CONFLICT (model_id) DO UPDATE SET revision=EXCLUDED.revision, "
                    "provider_kind=EXCLUDED.provider_kind, trainable=EXCLUDED.trainable, "
                    "snapshot_path=EXCLUDED.snapshot_path, safetensors_sha256=EXCLUDED.safetensors_sha256, "
                    "license=EXCLUDED.license, metadata_json=EXCLUDED.metadata_json",
                    (
                        model_id,
                        tenant,
                        provider_kind,
                        revision,
                        snapshot_path,
                        safetensors_sha256,
                        trainable,
                        license_name,
                        json.dumps(metadata or {}, sort_keys=True),
                    ),
                )
            conn.commit()
        self.record_audit(
            tenant=tenant,
            actor=actor,
            action="model.register",
            resource_type="model",
            resource_id=model_id,
            outcome="ok",
        )
        return self.get_model(model_id, tenant=tenant)

    def get_model(self, model_id: str, *, tenant: str | None = None) -> dict[str, Any]:
        with self._conn() as conn:
            with conn.cursor() as cur:
                if tenant is not None:
                    cur.execute(
                        "SELECT * FROM models WHERE model_id = %s AND tenant = %s",
                        (model_id, tenant),
                    )
                else:
                    cur.execute("SELECT * FROM models WHERE model_id = %s", (model_id,))
                row = cur.fetchone()
        if row is None:
            raise RegistryError(f"Model not found: {model_id}")
        item = dict(row)
        item["metadata"] = item.pop("metadata_json")
        item["created_at"] = self._iso(item["created_at"])
        return item

    def list_models(
        self, *, tenant: str | None = None, limit: int = 100, offset: int = 0
    ) -> list[dict[str, Any]]:
        with self._conn() as conn:
            with conn.cursor() as cur:
                if tenant is not None:
                    cur.execute(
                        "SELECT * FROM models WHERE tenant = %s "
                        "ORDER BY created_at DESC LIMIT %s OFFSET %s",
                        (tenant, limit, offset),
                    )
                else:
                    cur.execute(
                        "SELECT * FROM models ORDER BY created_at DESC LIMIT %s OFFSET %s",
                        (limit, offset),
                    )
                rows = cur.fetchall()
        out: list[dict[str, Any]] = []
        for r in rows:
            item = dict(r)
            item["metadata"] = item.pop("metadata_json")
            item["created_at"] = self._iso(item["created_at"])
            out.append(item)
        return out

    def register_dataset(
        self,
        *,
        dataset_version: str,
        name: str,
        root_dir: str,
        license_name: str,
        manifest: dict[str, Any],
        tenant: str = "default",
        actor: str = "system",
    ) -> dict[str, Any]:
        with self._conn() as conn:
            with conn.cursor() as cur:
                cur.execute(
                    "INSERT INTO datasets "
                    "(dataset_version, tenant, name, root_dir, license, manifest_json) "
                    "VALUES (%s,%s,%s,%s,%s,%s::jsonb) ON CONFLICT (dataset_version) DO NOTHING",
                    (dataset_version, tenant, name, root_dir, license_name, json.dumps(manifest)),
                )
            conn.commit()
        self.record_audit(
            tenant=tenant,
            actor=actor,
            action="dataset.register",
            resource_type="dataset",
            resource_id=dataset_version,
            outcome="ok",
        )
        return self.get_dataset(dataset_version, tenant=tenant)

    def get_dataset(self, dataset_version: str, *, tenant: str | None = None) -> dict[str, Any]:
        with self._conn() as conn:
            with conn.cursor() as cur:
                if tenant is not None:
                    cur.execute(
                        "SELECT * FROM datasets WHERE dataset_version = %s AND tenant = %s",
                        (dataset_version, tenant),
                    )
                else:
                    cur.execute(
                        "SELECT * FROM datasets WHERE dataset_version = %s", (dataset_version,)
                    )
                row = cur.fetchone()
        if row is None:
            raise RegistryError(f"Dataset not found: {dataset_version}")
        item = dict(row)
        item["manifest"] = item.pop("manifest_json")
        item["created_at"] = self._iso(item["created_at"])
        return item

    def list_datasets(
        self, *, tenant: str | None = None, limit: int = 100, offset: int = 0
    ) -> list[dict[str, Any]]:
        with self._conn() as conn:
            with conn.cursor() as cur:
                if tenant is not None:
                    cur.execute(
                        "SELECT * FROM datasets WHERE tenant = %s "
                        "ORDER BY created_at DESC LIMIT %s OFFSET %s",
                        (tenant, limit, offset),
                    )
                else:
                    cur.execute(
                        "SELECT * FROM datasets ORDER BY created_at DESC LIMIT %s OFFSET %s",
                        (limit, offset),
                    )
                rows = cur.fetchall()
        out: list[dict[str, Any]] = []
        for r in rows:
            item = dict(r)
            item["manifest"] = item.pop("manifest_json")
            item["created_at"] = self._iso(item["created_at"])
            out.append(item)
        return out

    def register_policy(self, policy: PolicyVersion, *, tenant: str = "default") -> dict[str, Any]:
        with self._conn() as conn:
            with conn.cursor() as cur:
                cur.execute(
                    "INSERT INTO policies "
                    "(policy_id, tenant, round_index, base_model_id, base_revision, parent_policy_id, "
                    "adapter_path, adapter_sha256, mean_reward, status, payload_json) "
                    "VALUES (%s,%s,%s,%s,%s,%s,%s,%s,%s,%s,%s::jsonb) "
                    "ON CONFLICT (policy_id) DO UPDATE SET status=EXCLUDED.status, "
                    "payload_json=EXCLUDED.payload_json",
                    (
                        policy.policy_id,
                        tenant,
                        policy.round_index,
                        policy.base_model_id,
                        policy.base_revision,
                        policy.parent_policy_id,
                        policy.adapter_path,
                        policy.adapter_sha256,
                        policy.mean_reward,
                        policy.status,
                        json.dumps(policy.to_dict(), sort_keys=True),
                    ),
                )
            conn.commit()
        return policy.to_dict()

    def list_policies(
        self, *, tenant: str | None = None, limit: int = 100, offset: int = 0
    ) -> list[dict[str, Any]]:
        with self._conn() as conn:
            with conn.cursor() as cur:
                if tenant is not None:
                    cur.execute(
                        "SELECT payload_json FROM policies WHERE tenant = %s "
                        "ORDER BY round_index DESC LIMIT %s OFFSET %s",
                        (tenant, limit, offset),
                    )
                else:
                    cur.execute(
                        "SELECT payload_json FROM policies ORDER BY round_index DESC LIMIT %s OFFSET %s",
                        (limit, offset),
                    )
                rows = cur.fetchall()
        return [r["payload_json"] for r in rows]

    def record_self_edit(
        self, proposal: SelfEditProposal, *, tenant: str = "default"
    ) -> dict[str, Any]:
        with self._conn() as conn:
            with conn.cursor() as cur:
                cur.execute(
                    "INSERT INTO self_edits "
                    "(proposal_id, tenant, context_id, source_id, policy_version, "
                    "raw_output_hash, payload_json) "
                    "VALUES (%s,%s,%s,%s,%s,%s,%s::jsonb) "
                    "ON CONFLICT (proposal_id) DO NOTHING",
                    (
                        proposal.proposal_id,
                        tenant,
                        proposal.context_id,
                        proposal.source_id,
                        proposal.policy_version,
                        proposal.raw_output_hash,
                        json.dumps(proposal.to_dict(), sort_keys=True),
                    ),
                )
            conn.commit()
        return proposal.to_dict()

    def get_self_edit(self, proposal_id: str, *, tenant: str | None = None) -> dict[str, Any]:
        with self._conn() as conn:
            with conn.cursor() as cur:
                if tenant is not None:
                    cur.execute(
                        "SELECT payload_json FROM self_edits WHERE proposal_id = %s AND tenant = %s",
                        (proposal_id, tenant),
                    )
                else:
                    cur.execute(
                        "SELECT payload_json FROM self_edits WHERE proposal_id = %s",
                        (proposal_id,),
                    )
                row = cur.fetchone()
        if row is None:
            raise RegistryError(f"Self-edit proposal not found: {proposal_id}")
        return row["payload_json"]

    def list_self_edits(
        self, *, tenant: str | None = None, limit: int = 100, offset: int = 0
    ) -> list[dict[str, Any]]:
        with self._conn() as conn:
            with conn.cursor() as cur:
                if tenant is not None:
                    cur.execute(
                        "SELECT payload_json FROM self_edits WHERE tenant = %s "
                        "ORDER BY created_at DESC LIMIT %s OFFSET %s",
                        (tenant, limit, offset),
                    )
                else:
                    cur.execute(
                        "SELECT payload_json FROM self_edits ORDER BY created_at DESC LIMIT %s OFFSET %s",
                        (limit, offset),
                    )
                rows = cur.fetchall()
        return [r["payload_json"] for r in rows]

    def record_evaluation(self, ev: EvaluationResult, *, tenant: str = "default") -> dict[str, Any]:
        with self._conn() as conn:
            with conn.cursor() as cur:
                cur.execute(
                    "INSERT INTO evaluations "
                    "(eval_id, tenant, subject_id, split, dataset_version, scorer, "
                    "num_correct, num_total, accuracy, retrieval_enabled, source_context_provided, "
                    "payload_json) VALUES (%s,%s,%s,%s,%s,%s,%s,%s,%s,%s,%s,%s::jsonb) "
                    "ON CONFLICT (eval_id) DO UPDATE SET payload_json=EXCLUDED.payload_json",
                    (
                        ev.eval_id,
                        tenant,
                        ev.subject_id,
                        ev.split,
                        ev.dataset_version,
                        ev.scorer,
                        ev.num_correct,
                        ev.num_total,
                        ev.accuracy,
                        ev.retrieval_enabled,
                        ev.source_context_provided,
                        json.dumps(ev.to_dict(), sort_keys=True),
                    ),
                )
            conn.commit()
        return ev.to_dict()

    def get_evaluation(self, eval_id: str, *, tenant: str | None = None) -> dict[str, Any]:
        with self._conn() as conn:
            with conn.cursor() as cur:
                if tenant is not None:
                    cur.execute(
                        "SELECT payload_json FROM evaluations WHERE eval_id = %s AND tenant = %s",
                        (eval_id, tenant),
                    )
                else:
                    cur.execute(
                        "SELECT payload_json FROM evaluations WHERE eval_id = %s", (eval_id,)
                    )
                row = cur.fetchone()
        if row is None:
            raise RegistryError(f"Evaluation not found: {eval_id}")
        return row["payload_json"]

    def list_evaluations(
        self, *, tenant: str | None = None, limit: int = 100, offset: int = 0
    ) -> list[dict[str, Any]]:
        with self._conn() as conn:
            with conn.cursor() as cur:
                if tenant is not None:
                    cur.execute(
                        "SELECT payload_json FROM evaluations WHERE tenant = %s "
                        "ORDER BY created_at DESC LIMIT %s OFFSET %s",
                        (tenant, limit, offset),
                    )
                else:
                    cur.execute(
                        "SELECT payload_json FROM evaluations ORDER BY created_at DESC LIMIT %s OFFSET %s",
                        (limit, offset),
                    )
                rows = cur.fetchall()
        return [r["payload_json"] for r in rows]

    def register_artifact(
        self,
        artifact: CandidateArtifact,
        *,
        tenant: str = "default",
        dataset_version: str = "",
        policy_id: str = "base-policy-v0",
        metrics: dict[str, Any] | None = None,
        hardware: dict[str, Any] | None = None,
        actor: str = "system",
        gates_passed: bool = False,
        initial_state: str = "created",
    ) -> dict[str, Any]:
        if initial_state not in {"created", "evaluating", "awaiting_approval", "rejected"}:
            raise StateTransitionError(f"Illegal initial artifact state: {initial_state!r}")
        merged_metrics = {
            "initial_loss": artifact.initial_loss,
            "final_loss": artifact.final_loss,
            "loss_history": list(artifact.loss_history),
            "optimizer_steps": artifact.optimizer_steps,
            "param_l2_delta": artifact.param_l2_delta,
            "trainable_params": artifact.trainable_params,
            "total_params": artifact.total_params,
            "elapsed_seconds": artifact.elapsed_seconds,
            "peak_rss_bytes": artifact.peak_rss_bytes,
            **(metrics or {}),
        }
        with self._conn() as conn:
            with conn.cursor() as cur:
                cur.execute(
                    "INSERT INTO artifacts "
                    "(candidate_id, tenant, parent_model_id, parent_revision, parent_artifact_id, "
                    "adapter_path, adapter_sha256, adapter_bytes, proposal_id, context_id, source_id, "
                    "dataset_version, policy_id, state, config_json, metrics_json, hardware_json, "
                    "actor, gates_passed) VALUES (%s,%s,%s,%s,%s,%s,%s,%s,%s,%s,%s,%s,%s,%s,%s::jsonb,%s::jsonb,%s::jsonb,%s,%s)",
                    (
                        artifact.candidate_id,
                        tenant,
                        artifact.parent_model_id,
                        artifact.parent_revision,
                        artifact.parent_artifact_id,
                        artifact.adapter_path,
                        artifact.adapter_sha256,
                        artifact.adapter_bytes,
                        artifact.proposal_id,
                        artifact.context_id,
                        artifact.source_id,
                        dataset_version,
                        policy_id,
                        initial_state,
                        json.dumps(artifact.training_config.to_dict(), sort_keys=True),
                        json.dumps(merged_metrics, sort_keys=True),
                        json.dumps(hardware or {}, sort_keys=True),
                        actor,
                        gates_passed,
                    ),
                )
            conn.commit()
        self.record_audit(
            tenant=tenant,
            actor=actor,
            action="artifact.register",
            resource_type="artifact",
            resource_id=artifact.candidate_id,
            outcome="ok",
        )
        return self.get_artifact(artifact.candidate_id, tenant=tenant)

    def _unpack_artifact(self, row: dict[str, Any]) -> dict[str, Any]:
        item = dict(row)
        item["config"] = item.pop("config_json")
        item["metrics"] = item.pop("metrics_json")
        item["hardware"] = item.pop("hardware_json")
        item["created_at"] = self._iso(item["created_at"])
        item["updated_at"] = self._iso(item["updated_at"])
        item["approved_at"] = self._iso(item["approved_at"])
        return item

    def get_artifact(self, candidate_id: str, *, tenant: str | None = None) -> dict[str, Any]:
        with self._conn() as conn:
            with conn.cursor() as cur:
                if tenant is not None:
                    cur.execute(
                        "SELECT * FROM artifacts WHERE candidate_id = %s AND tenant = %s",
                        (candidate_id, tenant),
                    )
                else:
                    cur.execute("SELECT * FROM artifacts WHERE candidate_id = %s", (candidate_id,))
                row = cur.fetchone()
        if row is None:
            raise RegistryError(f"Artifact not found: {candidate_id}")
        return self._unpack_artifact(row)

    def list_artifacts(
        self, *, tenant: str | None = None, limit: int = 100, offset: int = 0
    ) -> list[dict[str, Any]]:
        with self._conn() as conn:
            with conn.cursor() as cur:
                if tenant is not None:
                    cur.execute(
                        "SELECT * FROM artifacts WHERE tenant = %s "
                        "ORDER BY created_at DESC LIMIT %s OFFSET %s",
                        (tenant, limit, offset),
                    )
                else:
                    cur.execute(
                        "SELECT * FROM artifacts ORDER BY created_at DESC LIMIT %s OFFSET %s",
                        (limit, offset),
                    )
                rows = cur.fetchall()
        return [self._unpack_artifact(r) for r in rows]

    def verify_artifact_integrity(
        self, candidate_id: str, *, tenant: str | None = None
    ) -> dict[str, Any]:
        art = self.get_artifact(candidate_id, tenant=tenant)
        try:
            actual_sha, actual_bytes = compute_adapter_dir_digest(Path(art["adapter_path"]))
        except Exception as exc:
            raise TamperedArtifactError(f"Artifact {candidate_id!r} unreadable: {exc}") from exc
        if actual_sha != art["adapter_sha256"] or actual_bytes != art["adapter_bytes"]:
            raise TamperedArtifactError(f"Artifact {candidate_id!r} integrity check failed")
        return art

    def transition_artifact(
        self,
        candidate_id: str,
        new_state: str,
        *,
        tenant: str | None = None,
        actor: str = "system",
        gates_passed: bool | None = None,
        reason: str = "",
    ) -> dict[str, Any]:
        if new_state not in ARTIFACT_STATES:
            raise StateTransitionError(f"Unknown artifact state: {new_state!r}")
        now = utc_now_iso()
        with self._conn() as conn:
            with conn.cursor() as cur:
                cur.execute(
                    "SELECT * FROM artifacts WHERE candidate_id = %s FOR UPDATE", (candidate_id,)
                )
                row = cur.fetchone()
                if row is None or (tenant is not None and row["tenant"] != tenant):
                    raise RegistryError(f"Artifact not found: {candidate_id}")
                current_state = str(row["state"])
                if new_state not in ALLOWED_TRANSITIONS[current_state]:
                    raise StateTransitionError(
                        f"Illegal transition for {candidate_id}: {current_state} -> {new_state}"
                    )
                effective_gates = (
                    bool(row["gates_passed"]) if gates_passed is None else gates_passed
                )
                if new_state == "approved":
                    if not effective_gates:
                        raise StateTransitionError(
                            f"Cannot approve {candidate_id}: mandatory evaluation gates failed"
                        )
                    actual_sha, actual_bytes = compute_adapter_dir_digest(Path(row["adapter_path"]))
                    if actual_sha != row["adapter_sha256"] or actual_bytes != row["adapter_bytes"]:
                        raise TamperedArtifactError(f"Checksum mismatch for {candidate_id}")
                    cur.execute(
                        "UPDATE artifacts SET state=%s, gates_passed=TRUE, approved_by=%s, "
                        "approved_at=%s, updated_at=%s WHERE candidate_id=%s",
                        (new_state, actor, now, now, candidate_id),
                    )
                else:
                    cur.execute(
                        "UPDATE artifacts SET state=%s, gates_passed=%s, updated_at=%s "
                        "WHERE candidate_id=%s",
                        (new_state, effective_gates, now, candidate_id),
                    )
                art_tenant = str(row["tenant"])
            conn.commit()
        self.record_audit(
            tenant=art_tenant,
            actor=actor,
            action=f"artifact.transition.{new_state}",
            resource_type="artifact",
            resource_id=candidate_id,
            outcome="ok",
            details={"from": current_state, "to": new_state, "reason": reason},
        )
        return self.get_artifact(candidate_id, tenant=art_tenant)

    def deploy_artifact(
        self,
        candidate_id: str,
        *,
        tenant: str = "default",
        slot: str = "default",
        actor: str = "admin",
        reason: str = "",
    ) -> dict[str, Any]:
        art = self.verify_artifact_integrity(candidate_id, tenant=tenant)
        if art["state"] != "approved" or not art["gates_passed"]:
            raise StateTransitionError(
                f"Only approved gate-passing artifacts may be deployed (got {art['state']!r})"
            )
        now = utc_now_iso()
        with self._conn() as conn:
            with conn.cursor() as cur:
                cur.execute(
                    "SELECT candidate_id FROM active_deployments WHERE tenant=%s AND slot=%s FOR UPDATE",
                    (tenant, slot),
                )
                curr = cur.fetchone()
                prev_id = str(curr["candidate_id"]) if curr else None
                if prev_id is not None and prev_id != candidate_id:
                    cur.execute(
                        "UPDATE artifacts SET state='approved', updated_at=%s "
                        "WHERE candidate_id=%s AND state='deployed'",
                        (now, prev_id),
                    )
                cur.execute(
                    "UPDATE artifacts SET state='deployed', updated_at=%s WHERE candidate_id=%s",
                    (now, candidate_id),
                )
                cur.execute(
                    "INSERT INTO active_deployments "
                    "(tenant, slot, candidate_id, adapter_sha256, deployed_by, deployed_at, previous_candidate_id) "
                    "VALUES (%s,%s,%s,%s,%s,%s,%s) "
                    "ON CONFLICT (tenant, slot) DO UPDATE SET candidate_id=EXCLUDED.candidate_id, "
                    "adapter_sha256=EXCLUDED.adapter_sha256, deployed_by=EXCLUDED.deployed_by, "
                    "deployed_at=EXCLUDED.deployed_at, previous_candidate_id=EXCLUDED.previous_candidate_id",
                    (tenant, slot, candidate_id, art["adapter_sha256"], actor, now, prev_id),
                )
                cur.execute(
                    "INSERT INTO deployment_history "
                    "(event_id, tenant, slot, action, from_candidate_id, to_candidate_id, actor, reason) "
                    "VALUES (%s,%s,%s,'promote',%s,%s,%s,%s)",
                    (
                        f"dep-{uuid.uuid4().hex[:12]}",
                        tenant,
                        slot,
                        prev_id,
                        candidate_id,
                        actor,
                        reason,
                    ),
                )
            conn.commit()
        self.record_audit(
            tenant=tenant,
            actor=actor,
            action="deployment.promote",
            resource_type="deployment",
            resource_id=f"{tenant}:{slot}",
            outcome="ok",
            details={"from": prev_id, "to": candidate_id, "reason": reason},
        )
        return self.get_active_deployment(tenant=tenant, slot=slot) or {}

    def rollback_deployment(
        self,
        *,
        tenant: str = "default",
        slot: str = "default",
        target_candidate_id: str | None = None,
        actor: str = "admin",
        reason: str = "rollback",
    ) -> dict[str, Any]:
        current = self.get_active_deployment(tenant=tenant, slot=slot)
        if current is None:
            raise RegistryError(f"No active deployment for {tenant}:{slot}")
        target = target_candidate_id or current.get("previous_candidate_id")
        if not target:
            raise RegistryError(f"No previous deployment available for {tenant}:{slot}")
        art = self.verify_artifact_integrity(str(target), tenant=tenant)
        if art["state"] not in {"approved", "deployed"}:
            raise StateTransitionError(
                f"Rollback target {target!r} in invalid state {art['state']!r}"
            )
        now = utc_now_iso()
        prev_id = str(current["candidate_id"])
        with self._conn() as conn:
            with conn.cursor() as cur:
                cur.execute(
                    "UPDATE artifacts SET state='approved', updated_at=%s WHERE candidate_id=%s",
                    (now, prev_id),
                )
                cur.execute(
                    "UPDATE artifacts SET state='deployed', updated_at=%s WHERE candidate_id=%s",
                    (now, target),
                )
                cur.execute(
                    "UPDATE active_deployments SET candidate_id=%s, adapter_sha256=%s, "
                    "deployed_by=%s, deployed_at=%s, previous_candidate_id=%s "
                    "WHERE tenant=%s AND slot=%s",
                    (target, art["adapter_sha256"], actor, now, prev_id, tenant, slot),
                )
                cur.execute(
                    "INSERT INTO deployment_history "
                    "(event_id, tenant, slot, action, from_candidate_id, to_candidate_id, actor, reason) "
                    "VALUES (%s,%s,%s,'rollback',%s,%s,%s,%s)",
                    (f"dep-{uuid.uuid4().hex[:12]}", tenant, slot, prev_id, target, actor, reason),
                )
            conn.commit()
        self.record_audit(
            tenant=tenant,
            actor=actor,
            action="deployment.rollback",
            resource_type="deployment",
            resource_id=f"{tenant}:{slot}",
            outcome="ok",
            details={"from": prev_id, "to": target, "reason": reason},
        )
        return self.get_active_deployment(tenant=tenant, slot=slot) or {}

    def get_active_deployment(
        self, *, tenant: str = "default", slot: str = "default"
    ) -> dict[str, Any] | None:
        with self._conn() as conn:
            with conn.cursor() as cur:
                cur.execute(
                    "SELECT * FROM active_deployments WHERE tenant = %s AND slot = %s",
                    (tenant, slot),
                )
                row = cur.fetchone()
        if row is None:
            return None
        item = dict(row)
        item["deployed_at"] = self._iso(item["deployed_at"])
        return item

    def list_deployment_history(
        self, *, tenant: str | None = None, limit: int = 50
    ) -> list[dict[str, Any]]:
        with self._conn() as conn:
            with conn.cursor() as cur:
                if tenant is not None:
                    cur.execute(
                        "SELECT * FROM deployment_history WHERE tenant=%s ORDER BY created_at DESC LIMIT %s",
                        (tenant, limit),
                    )
                else:
                    cur.execute(
                        "SELECT * FROM deployment_history ORDER BY created_at DESC LIMIT %s",
                        (limit,),
                    )
                rows = cur.fetchall()
        out = []
        for r in rows:
            item = dict(r)
            item["created_at"] = self._iso(item["created_at"])
            out.append(item)
        return out

    def create_job(
        self,
        *,
        job_type: str,
        payload: dict[str, Any],
        tenant: str = "default",
        idempotency_key: str | None = None,
        created_by: str = "system",
    ) -> dict[str, Any]:
        with self._conn() as conn:
            with conn.cursor() as cur:
                if idempotency_key is not None:
                    cur.execute(
                        "SELECT * FROM jobs WHERE idempotency_key=%s AND tenant=%s",
                        (idempotency_key, tenant),
                    )
                    existing = cur.fetchone()
                    if existing is not None:
                        return self._unpack_job(existing)
                job_id = f"job-{uuid.uuid4().hex[:12]}"
                cur.execute(
                    "INSERT INTO jobs (job_id, tenant, job_type, status, idempotency_key, payload_json, created_by) "
                    "VALUES (%s,%s,%s,'queued',%s,%s::jsonb,%s)",
                    (job_id, tenant, job_type, idempotency_key, json.dumps(payload), created_by),
                )
            conn.commit()
        return self.get_job(job_id, tenant=tenant)

    def _unpack_job(self, row: dict[str, Any]) -> dict[str, Any]:
        item = dict(row)
        item["payload"] = item.pop("payload_json")
        item["result"] = item.pop("result_json")
        item["created_at"] = self._iso(item["created_at"])
        item["updated_at"] = self._iso(item["updated_at"])
        if "lease_expires_at" in item:
            item["lease_expires_at"] = self._iso(item["lease_expires_at"])
        if "heartbeat_at" in item:
            item["heartbeat_at"] = self._iso(item["heartbeat_at"])
        return item

    def get_job(self, job_id: str, *, tenant: str | None = None) -> dict[str, Any]:
        with self._conn() as conn:
            with conn.cursor() as cur:
                if tenant is not None:
                    cur.execute(
                        "SELECT * FROM jobs WHERE job_id=%s AND tenant=%s", (job_id, tenant)
                    )
                else:
                    cur.execute("SELECT * FROM jobs WHERE job_id=%s", (job_id,))
                row = cur.fetchone()
        if row is None:
            raise RegistryError(f"Job not found: {job_id}")
        return self._unpack_job(row)

    def list_jobs(
        self, *, tenant: str | None = None, limit: int = 100, offset: int = 0
    ) -> list[dict[str, Any]]:
        with self._conn() as conn:
            with conn.cursor() as cur:
                if tenant is not None:
                    cur.execute(
                        "SELECT * FROM jobs WHERE tenant=%s ORDER BY created_at DESC LIMIT %s OFFSET %s",
                        (tenant, limit, offset),
                    )
                else:
                    cur.execute(
                        "SELECT * FROM jobs ORDER BY created_at DESC LIMIT %s OFFSET %s",
                        (limit, offset),
                    )
                rows = cur.fetchall()
        return [self._unpack_job(r) for r in rows]

    def update_job(
        self,
        job_id: str,
        *,
        status: str,
        result: dict[str, Any] | None = None,
        error: str | None = None,
    ) -> dict[str, Any]:
        with self._conn() as conn:
            with conn.cursor() as cur:
                cur.execute(
                    "UPDATE jobs SET status=%s, result_json=%s::jsonb, error=%s, updated_at=NOW() WHERE job_id=%s",
                    (status, json.dumps(result) if result is not None else None, error, job_id),
                )
            conn.commit()
        return self.get_job(job_id)

    def request_job_cancel(
        self, job_id: str, *, tenant: str | None = None, actor: str = "system"
    ) -> dict[str, Any]:
        with self._conn() as conn:
            with conn.cursor() as cur:
                cur.execute("SELECT * FROM jobs WHERE job_id=%s FOR UPDATE", (job_id,))
                row = cur.fetchone()
                if row is None or (tenant is not None and row["tenant"] != tenant):
                    raise RegistryError(f"Job not found: {job_id}")
                new_status = "cancelled" if row["status"] == "queued" else row["status"]
                cur.execute(
                    "UPDATE jobs SET cancel_requested=TRUE, status=%s, updated_at=NOW() WHERE job_id=%s",
                    (new_status, job_id),
                )
                job_tenant = str(row["tenant"])
            conn.commit()
        return self.get_job(job_id, tenant=job_tenant)

    def is_cancel_requested(self, job_id: str) -> bool:
        with self._conn() as conn:
            with conn.cursor() as cur:
                cur.execute("SELECT cancel_requested FROM jobs WHERE job_id=%s", (job_id,))
                row = cur.fetchone()
        return bool(row["cancel_requested"]) if row else False

    def recover_interrupted_jobs(self) -> int:
        with self._conn() as conn:
            with conn.cursor() as cur:
                cur.execute(
                    "UPDATE jobs SET status='interrupted', error='worker_restarted', updated_at=NOW() "
                    "WHERE status='running'"
                )
                count = int(cur.rowcount or 0)
            conn.commit()
        return count

    def claim_next_job(self, *, worker_id: str, lease_seconds: int = 120) -> dict[str, Any] | None:
        """Atomically claim one queued or expired-lease job using SKIP LOCKED."""
        lease_secs = max(5, int(lease_seconds))
        with self._conn() as conn:
            with conn.cursor() as cur:
                cur.execute(
                    "WITH next_job AS ("
                    "  SELECT job_id FROM jobs "
                    "  WHERE (status='queued' AND cancel_requested=FALSE) "
                    "     OR (status='running' AND lease_expires_at IS NOT NULL AND lease_expires_at < NOW()) "
                    "  ORDER BY created_at ASC LIMIT 1 FOR UPDATE SKIP LOCKED"
                    ") "
                    "UPDATE jobs SET status='running', worker_id=%s, "
                    "lease_expires_at=NOW() + (%s * INTERVAL '1 second'), "
                    "heartbeat_at=NOW(), attempts=attempts+1, updated_at=NOW() "
                    "FROM next_job WHERE jobs.job_id=next_job.job_id "
                    "RETURNING jobs.*",
                    (worker_id, lease_secs),
                )
                row = cur.fetchone()
            conn.commit()
        return self._unpack_job(row) if row else None

    def heartbeat_job(self, job_id: str, *, worker_id: str, lease_seconds: int = 120) -> bool:
        lease_secs = max(5, int(lease_seconds))
        with self._conn() as conn:
            with conn.cursor() as cur:
                cur.execute(
                    "UPDATE jobs SET heartbeat_at=NOW(), "
                    "lease_expires_at=NOW() + (%s * INTERVAL '1 second'), updated_at=NOW() "
                    "WHERE job_id=%s AND worker_id=%s AND status='running'",
                    (lease_secs, job_id, worker_id),
                )
                ok = int(cur.rowcount or 0) > 0
            conn.commit()
        return ok

    def recover_expired_leases(self, *, requeue: bool = True) -> int:
        target_status = "queued" if requeue else "interrupted"
        with self._conn() as conn:
            with conn.cursor() as cur:
                cur.execute(
                    "UPDATE jobs SET status=%s, worker_id=NULL, lease_expires_at=NULL, "
                    "error='lease_expired', updated_at=NOW() "
                    "WHERE status='running' AND lease_expires_at IS NOT NULL AND lease_expires_at < NOW()",
                    (target_status,),
                )
                count = int(cur.rowcount or 0)
            conn.commit()
        return count

    def record_inference_metric(
        self,
        *,
        request_id: str,
        tenant: str,
        slot: str,
        serving_id: str,
        route_kind: str,
        prompt_tokens: int,
        completion_tokens: int,
        latency_ms: float,
        streamed: bool,
        cache_hit: bool,
    ) -> None:
        with self._conn() as conn:
            with conn.cursor() as cur:
                cur.execute(
                    "INSERT INTO inference_metrics "
                    "(request_id, tenant, slot, serving_id, route_kind, prompt_tokens, "
                    "completion_tokens, latency_ms, streamed, cache_hit) "
                    "VALUES (%s,%s,%s,%s,%s,%s,%s,%s,%s,%s) "
                    "ON CONFLICT (request_id) DO NOTHING",
                    (
                        request_id,
                        tenant,
                        slot,
                        serving_id,
                        route_kind,
                        int(prompt_tokens),
                        int(completion_tokens),
                        float(latency_ms),
                        bool(streamed),
                        bool(cache_hit),
                    ),
                )
            conn.commit()

    def get_inference_metrics_summary(self, *, tenant: str) -> dict[str, Any]:
        with self._conn() as conn:
            with conn.cursor() as cur:
                cur.execute(
                    "SELECT COUNT(*) AS reqs, COALESCE(SUM(prompt_tokens), 0) AS ptoks, "
                    "COALESCE(SUM(completion_tokens), 0) AS ctoks, "
                    "COALESCE(SUM(latency_ms), 0.0) AS lat_sum, "
                    "COALESCE(AVG(latency_ms), 0.0) AS lat_avg, "
                    "COALESCE(SUM(CASE WHEN cache_hit THEN 1 ELSE 0 END), 0) AS cache_hits, "
                    "COALESCE(SUM(CASE WHEN streamed THEN 1 ELSE 0 END), 0) AS streamed_reqs "
                    "FROM inference_metrics WHERE tenant=%s",
                    (tenant,),
                )
                row = cur.fetchone()
        lat_sum = float(row["lat_sum"]) if row else 0.0
        ctoks = int(row["ctoks"]) if row else 0
        tps = round(ctoks / (lat_sum / 1000.0), 4) if lat_sum > 0 else 0.0
        return {
            "requests_total": int(row["reqs"]) if row else 0,
            "prompt_tokens_total": int(row["ptoks"]) if row else 0,
            "completion_tokens_total": ctoks,
            "latency_ms_sum": round(lat_sum, 2),
            "latency_ms_avg": round(float(row["lat_avg"]) if row else 0.0, 2),
            "tokens_per_second": tps,
            "cache_hits_total": int(row["cache_hits"]) if row else 0,
            "streamed_requests_total": int(row["streamed_reqs"]) if row else 0,
        }

    def upsert_domain_adapter(
        self,
        *,
        tenant: str,
        domain: str,
        candidate_id: str,
        description: str = "",
        keywords: list[str] | tuple[str, ...] = (),
        composition_allowlist: list[str] | tuple[str, ...] = (),
        canary_candidate_id: str | None = None,
        canary_traffic_pct: int = 0,
        shadow_candidate_id: str | None = None,
        enabled: bool = True,
        actor: str = "admin",
    ) -> dict[str, Any]:
        art = self.verify_artifact_integrity(candidate_id, tenant=tenant)
        if art["state"] not in {"approved", "deployed"} or not art["gates_passed"]:
            raise StateTransitionError(
                f"Domain adapter {domain!r} requires an approved gate-passing artifact"
            )
        pct = max(0, min(100, int(canary_traffic_pct)))
        with self._conn() as conn:
            with conn.cursor() as cur:
                cur.execute(
                    "SELECT candidate_id, previous_candidate_id FROM domain_adapters "
                    "WHERE tenant=%s AND domain=%s FOR UPDATE",
                    (tenant, domain),
                )
                prev = cur.fetchone()
                prev_id = None
                if prev:
                    prev_id = (
                        prev["previous_candidate_id"]
                        if prev["candidate_id"] == candidate_id
                        else prev["candidate_id"]
                    )
                cur.execute(
                    "INSERT INTO domain_adapters "
                    "(tenant, domain, candidate_id, adapter_sha256, previous_candidate_id, "
                    "description, keywords_json, composition_allowlist_json, canary_candidate_id, "
                    "canary_traffic_pct, shadow_candidate_id, enabled, updated_by, updated_at) "
                    "VALUES (%s,%s,%s,%s,%s,%s,%s::jsonb,%s::jsonb,%s,%s,%s,%s,%s,NOW()) "
                    "ON CONFLICT (tenant, domain) DO UPDATE SET candidate_id=EXCLUDED.candidate_id, "
                    "adapter_sha256=EXCLUDED.adapter_sha256, "
                    "previous_candidate_id=EXCLUDED.previous_candidate_id, "
                    "description=EXCLUDED.description, keywords_json=EXCLUDED.keywords_json, "
                    "composition_allowlist_json=EXCLUDED.composition_allowlist_json, "
                    "canary_candidate_id=EXCLUDED.canary_candidate_id, "
                    "canary_traffic_pct=EXCLUDED.canary_traffic_pct, "
                    "shadow_candidate_id=EXCLUDED.shadow_candidate_id, "
                    "enabled=EXCLUDED.enabled, updated_by=EXCLUDED.updated_by, updated_at=NOW()",
                    (
                        tenant,
                        domain,
                        candidate_id,
                        art["adapter_sha256"],
                        prev_id,
                        description,
                        json.dumps(list(keywords)),
                        json.dumps(list(composition_allowlist)),
                        canary_candidate_id,
                        pct,
                        shadow_candidate_id,
                        bool(enabled),
                        actor,
                    ),
                )
            conn.commit()
        return self.get_domain_adapter(domain, tenant=tenant)

    def _unpack_domain_adapter(self, row: dict[str, Any]) -> dict[str, Any]:
        item = dict(row)
        item["keywords"] = item.pop("keywords_json")
        item["composition_allowlist"] = item.pop("composition_allowlist_json")
        item["updated_at"] = self._iso(item["updated_at"])
        return item

    def get_domain_adapter(self, domain: str, *, tenant: str = "default") -> dict[str, Any]:
        with self._conn() as conn:
            with conn.cursor() as cur:
                cur.execute(
                    "SELECT * FROM domain_adapters WHERE tenant=%s AND domain=%s",
                    (tenant, domain),
                )
                row = cur.fetchone()
        if row is None:
            raise RegistryError(f"Domain adapter not found: {tenant}:{domain}")
        return self._unpack_domain_adapter(row)

    def list_domain_adapters(self, *, tenant: str = "default") -> list[dict[str, Any]]:
        with self._conn() as conn:
            with conn.cursor() as cur:
                cur.execute(
                    "SELECT * FROM domain_adapters WHERE tenant=%s ORDER BY domain ASC",
                    (tenant,),
                )
                rows = cur.fetchall()
        return [self._unpack_domain_adapter(r) for r in rows]

    def rollback_domain_adapter(
        self,
        domain: str,
        *,
        tenant: str = "default",
        target_candidate_id: str | None = None,
        actor: str = "admin",
        reason: str = "domain_rollback",
    ) -> dict[str, Any]:
        current = self.get_domain_adapter(domain, tenant=tenant)
        target = target_candidate_id or current.get("previous_candidate_id")
        if not target:
            raise RegistryError(f"No previous adapter recorded for domain {domain!r}")
        art = self.verify_artifact_integrity(str(target), tenant=tenant)
        if art["state"] not in {"approved", "deployed"}:
            raise StateTransitionError(f"Rollback target {target!r} invalid state")
        prev_id = str(current["candidate_id"])
        with self._conn() as conn:
            with conn.cursor() as cur:
                cur.execute(
                    "UPDATE domain_adapters SET candidate_id=%s, adapter_sha256=%s, "
                    "previous_candidate_id=%s, canary_candidate_id=NULL, canary_traffic_pct=0, "
                    "updated_by=%s, updated_at=NOW() WHERE tenant=%s AND domain=%s",
                    (target, art["adapter_sha256"], prev_id, actor, tenant, domain),
                )
            conn.commit()
        self.record_audit(
            tenant=tenant,
            actor=actor,
            action="domain_adapter.rollback",
            resource_type="domain_adapter",
            resource_id=domain,
            outcome="ok",
            details={"from": prev_id, "to": target, "reason": reason},
        )
        return self.get_domain_adapter(domain, tenant=tenant)

    def record_canary_observation(
        self,
        *,
        tenant: str,
        domain: str,
        slot_role: str,
        candidate_id: str,
        latency_ms: float,
        error: bool = False,
        score: float | None = None,
    ) -> str:
        obs_id = f"obs-{uuid.uuid4().hex[:12]}"
        with self._conn() as conn:
            with conn.cursor() as cur:
                cur.execute(
                    "INSERT INTO canary_observations "
                    "(obs_id, tenant, domain, slot_role, candidate_id, latency_ms, error, score) "
                    "VALUES (%s,%s,%s,%s,%s,%s,%s,%s)",
                    (
                        obs_id,
                        tenant,
                        domain,
                        slot_role,
                        candidate_id,
                        float(latency_ms),
                        bool(error),
                        score,
                    ),
                )
            conn.commit()
        return obs_id

    def get_canary_comparison(self, domain: str, *, tenant: str = "default") -> dict[str, Any]:
        with self._conn() as conn:
            with conn.cursor() as cur:
                cur.execute(
                    "SELECT slot_role, candidate_id, COUNT(*) AS requests, "
                    "AVG(latency_ms) AS avg_latency_ms, "
                    "SUM(CASE WHEN error THEN 1 ELSE 0 END) AS errors, "
                    "AVG(score) AS mean_score "
                    "FROM canary_observations WHERE tenant=%s AND domain=%s "
                    "GROUP BY slot_role, candidate_id ORDER BY slot_role ASC",
                    (tenant, domain),
                )
                rows = cur.fetchall()
        slots = [
            {
                "slot_role": r["slot_role"],
                "candidate_id": r["candidate_id"],
                "requests": int(r["requests"]),
                "avg_latency_ms": round(float(r["avg_latency_ms"] or 0.0), 2),
                "error_rate": round(int(r["errors"] or 0) / max(int(r["requests"]), 1), 4),
                "mean_score": round(float(r["mean_score"]), 4)
                if r["mean_score"] is not None
                else None,
            }
            for r in rows
        ]
        return {"tenant": tenant, "domain": domain, "slots": slots}

    def upsert_session_adapter(
        self,
        *,
        session_id: str,
        tenant: str,
        adapter_path: str,
        adapter_sha256: str,
        base_model_id: str,
        base_revision: str,
        steps_used: int,
        max_steps: int,
        ttl_seconds: int,
        expires_at: str,
        status: str = "active",
        graduated_candidate_id: str | None = None,
        proposal_ids: list[str] | tuple[str, ...] = (),
        metrics: dict[str, Any] | None = None,
        created_by: str = "system",
    ) -> dict[str, Any]:
        with self._conn() as conn:
            with conn.cursor() as cur:
                cur.execute(
                    "INSERT INTO session_adapters "
                    "(session_id, tenant, adapter_path, adapter_sha256, base_model_id, base_revision, "
                    "steps_used, max_steps, ttl_seconds, expires_at, status, graduated_candidate_id, "
                    "proposal_ids_json, metrics_json, created_by, updated_at) "
                    "VALUES (%s,%s,%s,%s,%s,%s,%s,%s,%s,%s,%s,%s,%s::jsonb,%s::jsonb,%s,NOW()) "
                    "ON CONFLICT (tenant, session_id) DO UPDATE SET adapter_path=EXCLUDED.adapter_path, "
                    "adapter_sha256=EXCLUDED.adapter_sha256, steps_used=EXCLUDED.steps_used, "
                    "ttl_seconds=EXCLUDED.ttl_seconds, expires_at=EXCLUDED.expires_at, "
                    "status=EXCLUDED.status, graduated_candidate_id=EXCLUDED.graduated_candidate_id, "
                    "proposal_ids_json=EXCLUDED.proposal_ids_json, metrics_json=EXCLUDED.metrics_json, "
                    "updated_at=NOW()",
                    (
                        session_id,
                        tenant,
                        adapter_path,
                        adapter_sha256,
                        base_model_id,
                        base_revision,
                        int(steps_used),
                        int(max_steps),
                        int(ttl_seconds),
                        expires_at,
                        status,
                        graduated_candidate_id,
                        json.dumps(list(proposal_ids)),
                        json.dumps(metrics or {}, sort_keys=True),
                        created_by,
                    ),
                )
            conn.commit()
        return self.get_session_adapter(session_id, tenant=tenant)

    def _unpack_session(self, row: dict[str, Any]) -> dict[str, Any]:
        item = dict(row)
        item["proposal_ids"] = item.pop("proposal_ids_json")
        item["metrics"] = item.pop("metrics_json")
        item["expires_at"] = self._iso(item["expires_at"])
        item["created_at"] = self._iso(item["created_at"])
        item["updated_at"] = self._iso(item["updated_at"])
        return item

    def get_session_adapter(self, session_id: str, *, tenant: str) -> dict[str, Any]:
        with self._conn() as conn:
            with conn.cursor() as cur:
                cur.execute(
                    "SELECT * FROM session_adapters WHERE tenant=%s AND session_id=%s",
                    (tenant, session_id),
                )
                row = cur.fetchone()
        if row is None:
            raise RegistryError(f"Session adapter not found: {tenant}:{session_id}")
        return self._unpack_session(row)

    def list_session_adapters(
        self, *, tenant: str, include_inactive: bool = False
    ) -> list[dict[str, Any]]:
        with self._conn() as conn:
            with conn.cursor() as cur:
                if include_inactive:
                    cur.execute(
                        "SELECT * FROM session_adapters WHERE tenant=%s ORDER BY updated_at DESC",
                        (tenant,),
                    )
                else:
                    cur.execute(
                        "SELECT * FROM session_adapters WHERE tenant=%s AND status='active' "
                        "ORDER BY updated_at DESC",
                        (tenant,),
                    )
                rows = cur.fetchall()
        return [self._unpack_session(r) for r in rows]

    def update_session_status(
        self,
        session_id: str,
        *,
        tenant: str,
        status: str,
        graduated_candidate_id: str | None = None,
    ) -> dict[str, Any]:
        with self._conn() as conn:
            with conn.cursor() as cur:
                cur.execute(
                    "UPDATE session_adapters SET status=%s, "
                    "graduated_candidate_id=COALESCE(%s, graduated_candidate_id), updated_at=NOW() "
                    "WHERE tenant=%s AND session_id=%s",
                    (status, graduated_candidate_id, tenant, session_id),
                )
            conn.commit()
        return self.get_session_adapter(session_id, tenant=tenant)

    def expire_stale_sessions(self) -> list[dict[str, Any]]:
        with self._conn() as conn:
            with conn.cursor() as cur:
                cur.execute(
                    "UPDATE session_adapters SET status='expired', updated_at=NOW() "
                    "WHERE status='active' AND expires_at <= NOW() RETURNING *"
                )
                rows = cur.fetchall()
            conn.commit()
        return [self._unpack_session(r) for r in rows]

    def record_continual_run(
        self,
        *,
        run_id: str,
        dataset_version: str,
        task_order: list[str],
        mode: str,
        metrics: dict[str, Any],
        payload: dict[str, Any],
        tenant: str = "default",
    ) -> dict[str, Any]:
        with self._conn() as conn:
            with conn.cursor() as cur:
                cur.execute(
                    "INSERT INTO continual_runs "
                    "(run_id, tenant, dataset_version, task_order_json, mode, average_accuracy, "
                    "average_retention, average_forgetting, backward_transfer, payload_json) "
                    "VALUES (%s,%s,%s,%s::jsonb,%s,%s,%s,%s,%s,%s::jsonb) "
                    "ON CONFLICT (run_id) DO UPDATE SET payload_json=EXCLUDED.payload_json",
                    (
                        run_id,
                        tenant,
                        dataset_version,
                        json.dumps(task_order),
                        mode,
                        float(metrics.get("average_accuracy", 0.0)),
                        metrics.get("average_retention"),
                        metrics.get("average_forgetting"),
                        metrics.get("backward_transfer"),
                        json.dumps(payload),
                    ),
                )
            conn.commit()
        return payload

    def list_continual_runs(
        self, *, tenant: str | None = None, limit: int = 100, offset: int = 0
    ) -> list[dict[str, Any]]:
        with self._conn() as conn:
            with conn.cursor() as cur:
                if tenant is not None:
                    cur.execute(
                        "SELECT payload_json FROM continual_runs WHERE tenant=%s "
                        "ORDER BY created_at DESC LIMIT %s OFFSET %s",
                        (tenant, limit, offset),
                    )
                else:
                    cur.execute(
                        "SELECT payload_json FROM continual_runs ORDER BY created_at DESC LIMIT %s OFFSET %s",
                        (limit, offset),
                    )
                rows = cur.fetchall()
        return [r["payload_json"] for r in rows]

    def get_learning_policy(self, *, tenant: str = "default") -> dict[str, Any]:
        with self._conn() as conn:
            with conn.cursor() as cur:
                cur.execute("SELECT policy_json FROM learning_policies WHERE tenant=%s", (tenant,))
                row = cur.fetchone()
        if row is None:
            return {
                "min_quality_score": 0.4,
                "min_records_for_adaptation": 1,
                "max_records_per_cycle": 20,
                "max_estimated_seconds": 600.0,
                "trigger_mode": "manual",
                "allow_scheduled_triggers": False,
                "allow_feedback_triggers": False,
                "require_human_approval": True,
                "prefer_retrieval_for_ephemeral": True,
            }
        return row["policy_json"]

    def set_learning_policy(
        self, *, tenant: str, policy: dict[str, Any], actor: str
    ) -> dict[str, Any]:
        with self._conn() as conn:
            with conn.cursor() as cur:
                cur.execute(
                    "INSERT INTO learning_policies (tenant, policy_json, updated_by, updated_at) "
                    "VALUES (%s,%s::jsonb,%s,NOW()) "
                    "ON CONFLICT (tenant) DO UPDATE SET policy_json=EXCLUDED.policy_json, "
                    "updated_by=EXCLUDED.updated_by, updated_at=NOW()",
                    (tenant, json.dumps(policy, sort_keys=True), actor),
                )
            conn.commit()
        self.record_audit(
            tenant=tenant,
            actor=actor,
            action="learning_policy.update",
            resource_type="learning_policy",
            resource_id=tenant,
            outcome="ok",
        )
        return policy

    def submit_feedback(
        self,
        *,
        source_id: str,
        title: str,
        text: str,
        authorized: bool,
        submitted_by: str,
        tenant: str = "default",
    ) -> dict[str, Any]:
        fid = f"fb-{uuid.uuid4().hex[:12]}"
        with self._conn() as conn:
            with conn.cursor() as cur:
                cur.execute(
                    "INSERT INTO feedback_items "
                    "(feedback_id, tenant, source_id, title, text, authorized, submitted_by, status) "
                    "VALUES (%s,%s,%s,%s,%s,%s,%s,'pending')",
                    (fid, tenant, source_id, title, text, authorized, submitted_by),
                )
            conn.commit()
        return self.list_feedback(tenant=tenant, limit=1)[0]

    def review_feedback(
        self,
        feedback_id: str,
        *,
        status: str,
        actor: str,
        tenant: str | None = None,
        note: str = "",
    ) -> dict[str, Any]:
        if status not in {"approved", "rejected"}:
            raise RegistryError(f"Invalid feedback review status: {status!r}")
        with self._conn() as conn:
            with conn.cursor() as cur:
                cur.execute(
                    "SELECT * FROM feedback_items WHERE feedback_id=%s FOR UPDATE", (feedback_id,)
                )
                row = cur.fetchone()
                if row is None or (tenant is not None and row["tenant"] != tenant):
                    raise RegistryError(f"Feedback item not found: {feedback_id}")
                cur.execute(
                    "UPDATE feedback_items SET status=%s, reviewed_by=%s, reviewed_at=NOW(), review_note=%s "
                    "WHERE feedback_id=%s",
                    (status, actor, note, feedback_id),
                )
                fb_tenant = str(row["tenant"])
                cur.execute("SELECT * FROM feedback_items WHERE feedback_id=%s", (feedback_id,))
                updated = cur.fetchone()
            conn.commit()
        self.record_audit(
            tenant=fb_tenant,
            actor=actor,
            action=f"feedback.review.{status}",
            resource_type="feedback",
            resource_id=feedback_id,
            outcome="ok",
        )
        item = dict(updated)
        item["created_at"] = self._iso(item["created_at"])
        item["reviewed_at"] = self._iso(item["reviewed_at"])
        return item

    def list_feedback(
        self, *, tenant: str | None = None, limit: int = 100, offset: int = 0
    ) -> list[dict[str, Any]]:
        with self._conn() as conn:
            with conn.cursor() as cur:
                if tenant is not None:
                    cur.execute(
                        "SELECT * FROM feedback_items WHERE tenant=%s "
                        "ORDER BY created_at DESC LIMIT %s OFFSET %s",
                        (tenant, limit, offset),
                    )
                else:
                    cur.execute(
                        "SELECT * FROM feedback_items ORDER BY created_at DESC LIMIT %s OFFSET %s",
                        (limit, offset),
                    )
                rows = cur.fetchall()
        out = []
        for r in rows:
            item = dict(r)
            item["created_at"] = self._iso(item["created_at"])
            item["reviewed_at"] = self._iso(item["reviewed_at"])
            out.append(item)
        return out

    def register_connector(
        self,
        *,
        connector_type: str,
        name: str,
        config: dict[str, Any],
        tenant: str = "default",
        actor: str = "system",
    ) -> dict[str, Any]:
        cid = f"conn-{uuid.uuid4().hex[:12]}"
        with self._conn() as conn:
            with conn.cursor() as cur:
                cur.execute(
                    "INSERT INTO connectors (connector_id, tenant, connector_type, name, config_json) "
                    "VALUES (%s,%s,%s,%s,%s::jsonb)",
                    (cid, tenant, connector_type, name, json.dumps(config, sort_keys=True)),
                )
            conn.commit()
        self.record_audit(
            tenant=tenant,
            actor=actor,
            action="connector.register",
            resource_type="connector",
            resource_id=cid,
            outcome="ok",
        )
        return self.get_connector(cid, tenant=tenant)

    def get_connector(self, connector_id: str, *, tenant: str | None = None) -> dict[str, Any]:
        with self._conn() as conn:
            with conn.cursor() as cur:
                if tenant is not None:
                    cur.execute(
                        "SELECT * FROM connectors WHERE connector_id=%s AND tenant=%s",
                        (connector_id, tenant),
                    )
                else:
                    cur.execute("SELECT * FROM connectors WHERE connector_id=%s", (connector_id,))
                row = cur.fetchone()
        if row is None:
            raise RegistryError(f"Connector not found: {connector_id}")
        item = dict(row)
        item["config"] = item.pop("config_json")
        item["cursor"] = item.pop("cursor_json")
        item["last_sync_summary"] = item.pop("last_sync_summary_json")
        item["created_at"] = self._iso(item["created_at"])
        item["last_synced_at"] = self._iso(item["last_synced_at"])
        return item

    def list_connectors(
        self, *, tenant: str | None = None, limit: int = 100, offset: int = 0
    ) -> list[dict[str, Any]]:
        with self._conn() as conn:
            with conn.cursor() as cur:
                if tenant is not None:
                    cur.execute(
                        "SELECT * FROM connectors WHERE tenant=%s "
                        "ORDER BY created_at DESC LIMIT %s OFFSET %s",
                        (tenant, limit, offset),
                    )
                else:
                    cur.execute(
                        "SELECT * FROM connectors ORDER BY created_at DESC LIMIT %s OFFSET %s",
                        (limit, offset),
                    )
                rows = cur.fetchall()
        out = []
        for r in rows:
            item = dict(r)
            item["config"] = item.pop("config_json")
            item["cursor"] = item.pop("cursor_json")
            item["last_sync_summary"] = item.pop("last_sync_summary_json")
            item["created_at"] = self._iso(item["created_at"])
            item["last_synced_at"] = self._iso(item["last_synced_at"])
            out.append(item)
        return out

    def update_connector_sync(
        self,
        connector_id: str,
        *,
        cursor: dict[str, Any],
        summary: dict[str, Any],
        tenant: str | None = None,
    ) -> dict[str, Any]:
        with self._conn() as conn:
            with conn.cursor() as cur:
                cur.execute(
                    "UPDATE connectors SET cursor_json=%s::jsonb, last_sync_summary_json=%s::jsonb, "
                    "last_synced_at=NOW() WHERE connector_id=%s",
                    (json.dumps(cursor), json.dumps(summary), connector_id),
                )
            conn.commit()
        return self.get_connector(connector_id, tenant=tenant)

    def upsert_principal(
        self,
        *,
        principal_id: str,
        tenant: str,
        role: str,
        token_sha256: str,
        display_name: str,
        expires_at: str | None = None,
    ) -> None:
        with self._conn() as conn:
            with conn.cursor() as cur:
                cur.execute(
                    "INSERT INTO principals (principal_id, tenant, role, token_sha256, display_name, "
                    "active, expires_at, revoked_at) VALUES (%s,%s,%s,%s,%s,TRUE,%s,NULL) "
                    "ON CONFLICT (principal_id) DO UPDATE SET tenant=EXCLUDED.tenant, "
                    "role=EXCLUDED.role, token_sha256=EXCLUDED.token_sha256, "
                    "display_name=EXCLUDED.display_name, active=TRUE, "
                    "expires_at=EXCLUDED.expires_at, revoked_at=NULL",
                    (principal_id, tenant, role, token_sha256, display_name, expires_at),
                )
            conn.commit()

    def revoke_principal(
        self, *, principal_id: str, actor: str, tenant: str | None = None
    ) -> dict[str, Any]:
        with self._conn() as conn:
            with conn.cursor() as cur:
                if tenant is not None:
                    cur.execute(
                        "UPDATE principals SET active=FALSE, revoked_at=NOW() "
                        "WHERE principal_id=%s AND tenant=%s RETURNING tenant, revoked_at",
                        (principal_id, tenant),
                    )
                else:
                    cur.execute(
                        "UPDATE principals SET active=FALSE, revoked_at=NOW() "
                        "WHERE principal_id=%s RETURNING tenant, revoked_at",
                        (principal_id,),
                    )
                row = cur.fetchone()
            conn.commit()
        if row is None:
            raise RegistryError(f"Principal not found: {principal_id}")
        ptenant = str(row["tenant"])
        self.record_audit(
            tenant=ptenant,
            actor=actor,
            action="auth.token_revoked",
            resource_type="principal",
            resource_id=principal_id,
            outcome="ok",
        )
        return {
            "principal_id": principal_id,
            "tenant": ptenant,
            "revoked_at": self._iso(row["revoked_at"]),
            "active": False,
        }

    def get_principal_by_token_hash(self, token_sha256: str) -> dict[str, Any] | None:
        with self._conn() as conn:
            with conn.cursor() as cur:
                cur.execute(
                    "SELECT principal_id, tenant, role, display_name, active, expires_at, revoked_at "
                    "FROM principals WHERE token_sha256=%s AND active=TRUE",
                    (token_sha256,),
                )
                row = cur.fetchone()
        if row is None:
            return None
        item = dict(row)
        item["expires_at"] = self._iso(item.get("expires_at"))
        item["revoked_at"] = self._iso(item.get("revoked_at"))
        return item
