"""SQLite-backed immutable artifact registry with migrations, checksums, and atomic rollback."""

from __future__ import annotations

import json
import sqlite3
import threading
import uuid
from contextlib import contextmanager
from datetime import datetime, timedelta, timezone
from pathlib import Path
from typing import Any, Iterator

from shift.core.contracts import (
    CandidateArtifact,
    EvaluationResult,
    PolicyVersion,
    SelfEditProposal,
)
from shift.training.lora import compute_adapter_dir_digest

ARTIFACT_STATES = frozenset(
    {
        "created",
        "training",
        "evaluating",
        "rejected",
        "awaiting_approval",
        "approved",
        "deployed",
        "archived",
    }
)

ALLOWED_TRANSITIONS: dict[str, frozenset[str]] = {
    "created": frozenset({"training", "rejected", "archived"}),
    "training": frozenset({"evaluating", "rejected", "archived"}),
    "evaluating": frozenset({"awaiting_approval", "rejected", "archived"}),
    "awaiting_approval": frozenset({"approved", "rejected", "archived"}),
    "approved": frozenset({"deployed", "rejected", "archived"}),
    "deployed": frozenset({"approved", "archived"}),
    "rejected": frozenset({"archived"}),
    "archived": frozenset(),
}

_MIGRATIONS: tuple[tuple[int, str], ...] = (
    (
        1,
        """
        CREATE TABLE IF NOT EXISTS models (
            model_id TEXT PRIMARY KEY,
            tenant TEXT NOT NULL DEFAULT 'default',
            provider_kind TEXT NOT NULL,
            revision TEXT NOT NULL,
            snapshot_path TEXT,
            safetensors_sha256 TEXT,
            trainable INTEGER NOT NULL,
            license TEXT NOT NULL DEFAULT 'unspecified',
            metadata_json TEXT NOT NULL DEFAULT '{}',
            created_at TEXT NOT NULL
        );

        CREATE TABLE IF NOT EXISTS datasets (
            dataset_version TEXT PRIMARY KEY,
            tenant TEXT NOT NULL DEFAULT 'default',
            name TEXT NOT NULL,
            root_dir TEXT NOT NULL,
            license TEXT NOT NULL,
            manifest_json TEXT NOT NULL,
            created_at TEXT NOT NULL
        );

        CREATE TABLE IF NOT EXISTS policies (
            policy_id TEXT PRIMARY KEY,
            tenant TEXT NOT NULL DEFAULT 'default',
            round_index INTEGER NOT NULL,
            base_model_id TEXT NOT NULL,
            base_revision TEXT NOT NULL,
            parent_policy_id TEXT,
            adapter_path TEXT,
            adapter_sha256 TEXT,
            mean_reward REAL NOT NULL,
            status TEXT NOT NULL,
            payload_json TEXT NOT NULL,
            created_at TEXT NOT NULL
        );

        CREATE TABLE IF NOT EXISTS artifacts (
            candidate_id TEXT PRIMARY KEY,
            tenant TEXT NOT NULL DEFAULT 'default',
            parent_model_id TEXT NOT NULL,
            parent_revision TEXT NOT NULL,
            parent_artifact_id TEXT,
            adapter_path TEXT NOT NULL,
            adapter_sha256 TEXT NOT NULL,
            adapter_bytes INTEGER NOT NULL,
            proposal_id TEXT NOT NULL,
            context_id TEXT NOT NULL,
            source_id TEXT NOT NULL,
            dataset_version TEXT NOT NULL DEFAULT '',
            policy_id TEXT NOT NULL DEFAULT 'base-policy-v0',
            state TEXT NOT NULL,
            config_json TEXT NOT NULL,
            metrics_json TEXT NOT NULL DEFAULT '{}',
            hardware_json TEXT NOT NULL DEFAULT '{}',
            actor TEXT NOT NULL DEFAULT 'system',
            gates_passed INTEGER NOT NULL DEFAULT 0,
            approved_by TEXT,
            approved_at TEXT,
            created_at TEXT NOT NULL,
            updated_at TEXT NOT NULL
        );

        CREATE TABLE IF NOT EXISTS evaluations (
            eval_id TEXT PRIMARY KEY,
            tenant TEXT NOT NULL DEFAULT 'default',
            subject_id TEXT NOT NULL,
            split TEXT NOT NULL,
            dataset_version TEXT NOT NULL,
            scorer TEXT NOT NULL,
            num_correct INTEGER NOT NULL,
            num_total INTEGER NOT NULL,
            accuracy REAL NOT NULL,
            retrieval_enabled INTEGER NOT NULL,
            source_context_provided INTEGER NOT NULL,
            payload_json TEXT NOT NULL,
            created_at TEXT NOT NULL
        );

        CREATE TABLE IF NOT EXISTS active_deployments (
            tenant TEXT NOT NULL,
            slot TEXT NOT NULL,
            candidate_id TEXT NOT NULL,
            adapter_sha256 TEXT NOT NULL,
            deployed_by TEXT NOT NULL,
            deployed_at TEXT NOT NULL,
            previous_candidate_id TEXT,
            PRIMARY KEY (tenant, slot),
            FOREIGN KEY (candidate_id) REFERENCES artifacts(candidate_id)
        );

        CREATE TABLE IF NOT EXISTS deployment_history (
            event_id TEXT PRIMARY KEY,
            tenant TEXT NOT NULL,
            slot TEXT NOT NULL,
            action TEXT NOT NULL,
            from_candidate_id TEXT,
            to_candidate_id TEXT NOT NULL,
            actor TEXT NOT NULL,
            reason TEXT NOT NULL DEFAULT '',
            created_at TEXT NOT NULL
        );

        CREATE TABLE IF NOT EXISTS jobs (
            job_id TEXT PRIMARY KEY,
            tenant TEXT NOT NULL DEFAULT 'default',
            job_type TEXT NOT NULL,
            status TEXT NOT NULL,
            idempotency_key TEXT UNIQUE,
            payload_json TEXT NOT NULL,
            result_json TEXT,
            error TEXT,
            cancel_requested INTEGER NOT NULL DEFAULT 0,
            created_by TEXT NOT NULL DEFAULT 'system',
            created_at TEXT NOT NULL,
            updated_at TEXT NOT NULL
        );

        CREATE TABLE IF NOT EXISTS feedback_items (
            feedback_id TEXT PRIMARY KEY,
            tenant TEXT NOT NULL DEFAULT 'default',
            source_id TEXT NOT NULL,
            title TEXT NOT NULL,
            text TEXT NOT NULL,
            authorized INTEGER NOT NULL,
            submitted_by TEXT NOT NULL,
            status TEXT NOT NULL DEFAULT 'pending',
            created_at TEXT NOT NULL
        );

        CREATE TABLE IF NOT EXISTS connectors (
            connector_id TEXT PRIMARY KEY,
            tenant TEXT NOT NULL DEFAULT 'default',
            connector_type TEXT NOT NULL,
            name TEXT NOT NULL,
            config_json TEXT NOT NULL,
            cursor_json TEXT NOT NULL DEFAULT '{}',
            last_synced_at TEXT,
            created_at TEXT NOT NULL
        );

        CREATE TABLE IF NOT EXISTS audit_events (
            audit_id TEXT PRIMARY KEY,
            tenant TEXT NOT NULL DEFAULT 'default',
            actor TEXT NOT NULL,
            action TEXT NOT NULL,
            resource_type TEXT NOT NULL,
            resource_id TEXT NOT NULL,
            outcome TEXT NOT NULL,
            details_json TEXT NOT NULL DEFAULT '{}',
            created_at TEXT NOT NULL
        );

        CREATE TABLE IF NOT EXISTS principals (
            principal_id TEXT PRIMARY KEY,
            tenant TEXT NOT NULL,
            role TEXT NOT NULL,
            token_sha256 TEXT UNIQUE NOT NULL,
            display_name TEXT NOT NULL,
            active INTEGER NOT NULL DEFAULT 1,
            created_at TEXT NOT NULL
        );
        """,
    ),
    (
        2,
        """
        CREATE TABLE IF NOT EXISTS self_edits (
            proposal_id TEXT PRIMARY KEY,
            tenant TEXT NOT NULL DEFAULT 'default',
            context_id TEXT NOT NULL,
            source_id TEXT NOT NULL,
            policy_version TEXT NOT NULL,
            raw_output_hash TEXT NOT NULL,
            payload_json TEXT NOT NULL,
            created_at TEXT NOT NULL
        );

        CREATE TABLE IF NOT EXISTS continual_runs (
            run_id TEXT PRIMARY KEY,
            tenant TEXT NOT NULL DEFAULT 'default',
            dataset_version TEXT NOT NULL,
            task_order_json TEXT NOT NULL,
            mode TEXT NOT NULL,
            average_accuracy REAL NOT NULL,
            average_retention REAL,
            average_forgetting REAL,
            backward_transfer REAL,
            payload_json TEXT NOT NULL,
            created_at TEXT NOT NULL
        );

        CREATE TABLE IF NOT EXISTS learning_policies (
            tenant TEXT PRIMARY KEY,
            policy_json TEXT NOT NULL,
            updated_by TEXT NOT NULL DEFAULT 'system',
            updated_at TEXT NOT NULL
        );

        ALTER TABLE feedback_items ADD COLUMN reviewed_by TEXT;
        ALTER TABLE feedback_items ADD COLUMN reviewed_at TEXT;
        ALTER TABLE feedback_items ADD COLUMN review_note TEXT NOT NULL DEFAULT '';
        ALTER TABLE connectors ADD COLUMN last_sync_summary_json TEXT NOT NULL DEFAULT '{}';
        """,
    ),
    (
        3,
        """
        ALTER TABLE jobs ADD COLUMN worker_id TEXT;
        ALTER TABLE jobs ADD COLUMN lease_expires_at TEXT;
        ALTER TABLE jobs ADD COLUMN heartbeat_at TEXT;
        ALTER TABLE jobs ADD COLUMN attempts INTEGER NOT NULL DEFAULT 0;

        CREATE INDEX IF NOT EXISTS idx_jobs_claimable
            ON jobs (status, lease_expires_at, created_at);

        ALTER TABLE principals ADD COLUMN expires_at TEXT;
        ALTER TABLE principals ADD COLUMN revoked_at TEXT;

        CREATE TABLE IF NOT EXISTS inference_metrics (
            request_id TEXT PRIMARY KEY,
            tenant TEXT NOT NULL DEFAULT 'default',
            slot TEXT NOT NULL DEFAULT 'default',
            serving_id TEXT NOT NULL,
            route_kind TEXT NOT NULL DEFAULT 'base',
            prompt_tokens INTEGER NOT NULL DEFAULT 0,
            completion_tokens INTEGER NOT NULL DEFAULT 0,
            latency_ms REAL NOT NULL DEFAULT 0.0,
            streamed INTEGER NOT NULL DEFAULT 0,
            cache_hit INTEGER NOT NULL DEFAULT 0,
            created_at TEXT NOT NULL
        );

        CREATE TABLE IF NOT EXISTS domain_adapters (
            tenant TEXT NOT NULL,
            domain TEXT NOT NULL,
            candidate_id TEXT NOT NULL REFERENCES artifacts(candidate_id),
            adapter_sha256 TEXT NOT NULL,
            previous_candidate_id TEXT,
            description TEXT NOT NULL DEFAULT '',
            keywords_json TEXT NOT NULL DEFAULT '[]',
            composition_allowlist_json TEXT NOT NULL DEFAULT '[]',
            canary_candidate_id TEXT,
            canary_traffic_pct INTEGER NOT NULL DEFAULT 0,
            shadow_candidate_id TEXT,
            enabled INTEGER NOT NULL DEFAULT 1,
            updated_by TEXT NOT NULL DEFAULT 'system',
            updated_at TEXT NOT NULL,
            PRIMARY KEY (tenant, domain)
        );

        CREATE TABLE IF NOT EXISTS session_adapters (
            session_id TEXT NOT NULL,
            tenant TEXT NOT NULL,
            adapter_path TEXT NOT NULL DEFAULT '',
            adapter_sha256 TEXT NOT NULL DEFAULT '',
            base_model_id TEXT NOT NULL,
            base_revision TEXT NOT NULL,
            steps_used INTEGER NOT NULL DEFAULT 0,
            max_steps INTEGER NOT NULL DEFAULT 12,
            ttl_seconds INTEGER NOT NULL DEFAULT 1800,
            expires_at TEXT NOT NULL,
            status TEXT NOT NULL DEFAULT 'active',
            graduated_candidate_id TEXT,
            proposal_ids_json TEXT NOT NULL DEFAULT '[]',
            metrics_json TEXT NOT NULL DEFAULT '{}',
            created_by TEXT NOT NULL DEFAULT 'system',
            created_at TEXT NOT NULL,
            updated_at TEXT NOT NULL,
            PRIMARY KEY (tenant, session_id)
        );

        CREATE TABLE IF NOT EXISTS canary_observations (
            obs_id TEXT PRIMARY KEY,
            tenant TEXT NOT NULL,
            domain TEXT NOT NULL,
            slot_role TEXT NOT NULL,
            candidate_id TEXT NOT NULL,
            latency_ms REAL NOT NULL DEFAULT 0.0,
            error INTEGER NOT NULL DEFAULT 0,
            score REAL,
            created_at TEXT NOT NULL
        );
        """,
    ),
)


class RegistryError(RuntimeError):
    """Base error for registry persistence, validation, and concurrency failures."""


class StateTransitionError(RegistryError):
    """Raised on illegal lifecycle state transitions."""


class TamperedArtifactError(RegistryError):
    """Raised when an adapter artifact on disk fails checksum verification."""


def utc_now_iso() -> str:
    return datetime.now(timezone.utc).isoformat()


class RegistryStore:
    """Thread-safe, restart-persistent SQLite registry with explicit migrations."""

    def __init__(self, db_path: Path) -> None:
        self.db_path = db_path.expanduser().resolve()
        self.db_path.parent.mkdir(parents=True, exist_ok=True)
        self._lock = threading.RLock()
        self._migrate()

    @contextmanager
    def _conn(self, *, immediate: bool = False) -> Iterator[sqlite3.Connection]:
        with self._lock:
            conn = sqlite3.connect(
                str(self.db_path),
                timeout=30.0,
                isolation_level=None,
            )
            conn.row_factory = sqlite3.Row
            try:
                conn.execute("PRAGMA foreign_keys = ON")
                conn.execute("PRAGMA journal_mode = WAL")
                conn.execute("PRAGMA busy_timeout = 30000")
                if immediate:
                    conn.execute("BEGIN IMMEDIATE")
                yield conn
                if immediate and conn.in_transaction:
                    conn.execute("COMMIT")
            except Exception:
                if immediate and conn.in_transaction:
                    conn.execute("ROLLBACK")
                raise
            finally:
                conn.close()

    def _migrate(self) -> None:
        with self._conn(immediate=True) as conn:
            conn.execute(
                "CREATE TABLE IF NOT EXISTS schema_migrations "
                "(version INTEGER PRIMARY KEY, applied_at TEXT NOT NULL)"
            )
            applied = {
                int(row["version"])
                for row in conn.execute("SELECT version FROM schema_migrations").fetchall()
            }
            for version, sql in _MIGRATIONS:
                if version not in applied:
                    conn.executescript(sql)
                    conn.execute("BEGIN IMMEDIATE")
                    conn.execute(
                        "INSERT INTO schema_migrations (version, applied_at) VALUES (?, ?)",
                        (version, utc_now_iso()),
                    )

    def schema_version(self) -> int:
        with self._conn() as conn:
            row = conn.execute("SELECT MAX(version) AS v FROM schema_migrations").fetchone()
            return int(row["v"]) if row and row["v"] is not None else 0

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
        with self._conn(immediate=True) as conn:
            conn.execute(
                "INSERT INTO audit_events "
                "(audit_id, tenant, actor, action, resource_type, resource_id, "
                "outcome, details_json, created_at) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)",
                (
                    audit_id,
                    tenant,
                    actor,
                    action,
                    resource_type,
                    resource_id,
                    outcome,
                    json.dumps(details or {}, sort_keys=True),
                    utc_now_iso(),
                ),
            )
        return audit_id

    def list_audit_events(
        self, *, tenant: str | None = None, limit: int = 100, offset: int = 0
    ) -> list[dict[str, Any]]:
        with self._conn() as conn:
            if tenant is not None:
                rows = conn.execute(
                    "SELECT * FROM audit_events WHERE tenant = ? "
                    "ORDER BY created_at DESC LIMIT ? OFFSET ?",
                    (tenant, limit, offset),
                ).fetchall()
            else:
                rows = conn.execute(
                    "SELECT * FROM audit_events ORDER BY created_at DESC LIMIT ? OFFSET ?",
                    (limit, offset),
                ).fetchall()
        out: list[dict[str, Any]] = []
        for r in rows:
            item = dict(r)
            item["details"] = json.loads(item.pop("details_json"))
            out.append(item)
        return out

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
        now = utc_now_iso()
        with self._conn(immediate=True) as conn:
            conn.execute(
                "INSERT OR REPLACE INTO models "
                "(model_id, tenant, provider_kind, revision, snapshot_path, safetensors_sha256, "
                "trainable, license, metadata_json, created_at) "
                "VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?)",
                (
                    model_id,
                    tenant,
                    provider_kind,
                    revision,
                    snapshot_path,
                    safetensors_sha256,
                    1 if trainable else 0,
                    license_name,
                    json.dumps(metadata or {}, sort_keys=True),
                    now,
                ),
            )
        self.record_audit(
            tenant=tenant,
            actor=actor,
            action="model.register",
            resource_type="model",
            resource_id=model_id,
            outcome="ok",
            details={"revision": revision, "trainable": trainable},
        )
        return self.get_model(model_id, tenant=tenant)

    def get_model(self, model_id: str, *, tenant: str | None = None) -> dict[str, Any]:
        with self._conn() as conn:
            if tenant is not None:
                row = conn.execute(
                    "SELECT * FROM models WHERE model_id = ? AND tenant = ?",
                    (model_id, tenant),
                ).fetchone()
            else:
                row = conn.execute(
                    "SELECT * FROM models WHERE model_id = ?", (model_id,)
                ).fetchone()
        if row is None:
            raise RegistryError(f"Model not found: {model_id}")
        item = dict(row)
        item["trainable"] = bool(item["trainable"])
        item["metadata"] = json.loads(item.pop("metadata_json"))
        return item

    def list_models(
        self, *, tenant: str | None = None, limit: int = 100, offset: int = 0
    ) -> list[dict[str, Any]]:
        with self._conn() as conn:
            rows = (
                conn.execute(
                    "SELECT * FROM models WHERE tenant = ? "
                    "ORDER BY created_at DESC LIMIT ? OFFSET ?",
                    (tenant, limit, offset),
                ).fetchall()
                if tenant is not None
                else conn.execute(
                    "SELECT * FROM models ORDER BY created_at DESC LIMIT ? OFFSET ?",
                    (limit, offset),
                ).fetchall()
            )
        out: list[dict[str, Any]] = []
        for r in rows:
            item = dict(r)
            item["trainable"] = bool(item["trainable"])
            item["metadata"] = json.loads(item.pop("metadata_json"))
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
        now = utc_now_iso()
        with self._conn(immediate=True) as conn:
            conn.execute(
                "INSERT OR IGNORE INTO datasets "
                "(dataset_version, tenant, name, root_dir, license, manifest_json, created_at) "
                "VALUES (?, ?, ?, ?, ?, ?, ?)",
                (
                    dataset_version,
                    tenant,
                    name,
                    root_dir,
                    license_name,
                    json.dumps(manifest, sort_keys=True),
                    now,
                ),
            )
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
            row = (
                conn.execute(
                    "SELECT * FROM datasets WHERE dataset_version = ? AND tenant = ?",
                    (dataset_version, tenant),
                ).fetchone()
                if tenant is not None
                else conn.execute(
                    "SELECT * FROM datasets WHERE dataset_version = ?", (dataset_version,)
                ).fetchone()
            )
        if row is None:
            raise RegistryError(f"Dataset not found: {dataset_version}")
        item = dict(row)
        item["manifest"] = json.loads(item.pop("manifest_json"))
        return item

    def list_datasets(
        self, *, tenant: str | None = None, limit: int = 100, offset: int = 0
    ) -> list[dict[str, Any]]:
        with self._conn() as conn:
            rows = (
                conn.execute(
                    "SELECT * FROM datasets WHERE tenant = ? "
                    "ORDER BY created_at DESC LIMIT ? OFFSET ?",
                    (tenant, limit, offset),
                ).fetchall()
                if tenant is not None
                else conn.execute(
                    "SELECT * FROM datasets ORDER BY created_at DESC LIMIT ? OFFSET ?",
                    (limit, offset),
                ).fetchall()
            )
        out: list[dict[str, Any]] = []
        for r in rows:
            item = dict(r)
            item["manifest"] = json.loads(item.pop("manifest_json"))
            out.append(item)
        return out

    def register_policy(
        self,
        policy: PolicyVersion,
        *,
        tenant: str = "default",
    ) -> dict[str, Any]:
        now = utc_now_iso()
        with self._conn(immediate=True) as conn:
            conn.execute(
                "INSERT OR REPLACE INTO policies "
                "(policy_id, tenant, round_index, base_model_id, base_revision, parent_policy_id, "
                "adapter_path, adapter_sha256, mean_reward, status, payload_json, created_at) "
                "VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)",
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
                    now,
                ),
            )
        return policy.to_dict()

    def list_policies(
        self, *, tenant: str | None = None, limit: int = 100, offset: int = 0
    ) -> list[dict[str, Any]]:
        with self._conn() as conn:
            rows = (
                conn.execute(
                    "SELECT payload_json FROM policies WHERE tenant = ? "
                    "ORDER BY round_index DESC LIMIT ? OFFSET ?",
                    (tenant, limit, offset),
                ).fetchall()
                if tenant is not None
                else conn.execute(
                    "SELECT payload_json FROM policies ORDER BY round_index DESC LIMIT ? OFFSET ?",
                    (limit, offset),
                ).fetchall()
            )
        return [json.loads(r["payload_json"]) for r in rows]

    def record_self_edit(
        self, proposal: SelfEditProposal, *, tenant: str = "default"
    ) -> dict[str, Any]:
        with self._conn(immediate=True) as conn:
            conn.execute(
                "INSERT OR IGNORE INTO self_edits "
                "(proposal_id, tenant, context_id, source_id, policy_version, "
                "raw_output_hash, payload_json, created_at) VALUES (?, ?, ?, ?, ?, ?, ?, ?)",
                (
                    proposal.proposal_id,
                    tenant,
                    proposal.context_id,
                    proposal.source_id,
                    proposal.policy_version,
                    proposal.raw_output_hash,
                    json.dumps(proposal.to_dict(), sort_keys=True),
                    utc_now_iso(),
                ),
            )
        return proposal.to_dict()

    def get_self_edit(self, proposal_id: str, *, tenant: str | None = None) -> dict[str, Any]:
        with self._conn() as conn:
            row = (
                conn.execute(
                    "SELECT payload_json FROM self_edits WHERE proposal_id = ? AND tenant = ?",
                    (proposal_id, tenant),
                ).fetchone()
                if tenant is not None
                else conn.execute(
                    "SELECT payload_json FROM self_edits WHERE proposal_id = ?",
                    (proposal_id,),
                ).fetchone()
            )
        if row is None:
            raise RegistryError(f"Self-edit proposal not found: {proposal_id}")
        return json.loads(row["payload_json"])

    def list_self_edits(
        self, *, tenant: str | None = None, limit: int = 100, offset: int = 0
    ) -> list[dict[str, Any]]:
        with self._conn() as conn:
            rows = (
                conn.execute(
                    "SELECT payload_json FROM self_edits WHERE tenant = ? "
                    "ORDER BY created_at DESC LIMIT ? OFFSET ?",
                    (tenant, limit, offset),
                ).fetchall()
                if tenant is not None
                else conn.execute(
                    "SELECT payload_json FROM self_edits ORDER BY created_at DESC LIMIT ? OFFSET ?",
                    (limit, offset),
                ).fetchall()
            )
        return [json.loads(r["payload_json"]) for r in rows]

    def record_evaluation(
        self,
        ev: EvaluationResult,
        *,
        tenant: str = "default",
    ) -> dict[str, Any]:
        with self._conn(immediate=True) as conn:
            conn.execute(
                "INSERT OR REPLACE INTO evaluations "
                "(eval_id, tenant, subject_id, split, dataset_version, scorer, "
                "num_correct, num_total, accuracy, retrieval_enabled, source_context_provided, "
                "payload_json, created_at) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)",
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
                    1 if ev.retrieval_enabled else 0,
                    1 if ev.source_context_provided else 0,
                    json.dumps(ev.to_dict(), sort_keys=True),
                    utc_now_iso(),
                ),
            )
        return ev.to_dict()

    def get_evaluation(self, eval_id: str, *, tenant: str | None = None) -> dict[str, Any]:
        with self._conn() as conn:
            row = (
                conn.execute(
                    "SELECT payload_json FROM evaluations WHERE eval_id = ? AND tenant = ?",
                    (eval_id, tenant),
                ).fetchone()
                if tenant is not None
                else conn.execute(
                    "SELECT payload_json FROM evaluations WHERE eval_id = ?", (eval_id,)
                ).fetchone()
            )
        if row is None:
            raise RegistryError(f"Evaluation not found: {eval_id}")
        return json.loads(row["payload_json"])

    def list_evaluations(
        self, *, tenant: str | None = None, limit: int = 100, offset: int = 0
    ) -> list[dict[str, Any]]:
        with self._conn() as conn:
            rows = (
                conn.execute(
                    "SELECT payload_json FROM evaluations WHERE tenant = ? "
                    "ORDER BY created_at DESC LIMIT ? OFFSET ?",
                    (tenant, limit, offset),
                ).fetchall()
                if tenant is not None
                else conn.execute(
                    "SELECT payload_json FROM evaluations ORDER BY created_at DESC LIMIT ? OFFSET ?",
                    (limit, offset),
                ).fetchall()
            )
        return [json.loads(r["payload_json"]) for r in rows]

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
        now = utc_now_iso()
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
        with self._conn(immediate=True) as conn:
            existing = conn.execute(
                "SELECT candidate_id FROM artifacts WHERE candidate_id = ?",
                (artifact.candidate_id,),
            ).fetchone()
            if existing is not None:
                raise RegistryError(f"Artifact already registered: {artifact.candidate_id}")
            conn.execute(
                "INSERT INTO artifacts "
                "(candidate_id, tenant, parent_model_id, parent_revision, parent_artifact_id, "
                "adapter_path, adapter_sha256, adapter_bytes, proposal_id, context_id, source_id, "
                "dataset_version, policy_id, state, config_json, metrics_json, hardware_json, "
                "actor, gates_passed, created_at, updated_at) "
                "VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)",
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
                    1 if gates_passed else 0,
                    now,
                    now,
                ),
            )
        self.record_audit(
            tenant=tenant,
            actor=actor,
            action="artifact.register",
            resource_type="artifact",
            resource_id=artifact.candidate_id,
            outcome="ok",
            details={"state": initial_state, "adapter_sha256": artifact.adapter_sha256},
        )
        return self.get_artifact(artifact.candidate_id, tenant=tenant)

    def get_artifact(self, candidate_id: str, *, tenant: str | None = None) -> dict[str, Any]:
        with self._conn() as conn:
            row = (
                conn.execute(
                    "SELECT * FROM artifacts WHERE candidate_id = ? AND tenant = ?",
                    (candidate_id, tenant),
                ).fetchone()
                if tenant is not None
                else conn.execute(
                    "SELECT * FROM artifacts WHERE candidate_id = ?", (candidate_id,)
                ).fetchone()
            )
        if row is None:
            raise RegistryError(f"Artifact not found: {candidate_id}")
        item = dict(row)
        item["gates_passed"] = bool(item["gates_passed"])
        item["config"] = json.loads(item.pop("config_json"))
        item["metrics"] = json.loads(item.pop("metrics_json"))
        item["hardware"] = json.loads(item.pop("hardware_json"))
        return item

    def list_artifacts(
        self, *, tenant: str | None = None, limit: int = 100, offset: int = 0
    ) -> list[dict[str, Any]]:
        with self._conn() as conn:
            rows = (
                conn.execute(
                    "SELECT * FROM artifacts WHERE tenant = ? "
                    "ORDER BY created_at DESC LIMIT ? OFFSET ?",
                    (tenant, limit, offset),
                ).fetchall()
                if tenant is not None
                else conn.execute(
                    "SELECT * FROM artifacts ORDER BY created_at DESC LIMIT ? OFFSET ?",
                    (limit, offset),
                ).fetchall()
            )
        out: list[dict[str, Any]] = []
        for r in rows:
            item = dict(r)
            item["gates_passed"] = bool(item["gates_passed"])
            item["config"] = json.loads(item.pop("config_json"))
            item["metrics"] = json.loads(item.pop("metrics_json"))
            item["hardware"] = json.loads(item.pop("hardware_json"))
            out.append(item)
        return out

    def verify_artifact_integrity(
        self, candidate_id: str, *, tenant: str | None = None
    ) -> dict[str, Any]:
        """Re-hash the adapter directory on disk and reject any tampering or missing file."""
        art = self.get_artifact(candidate_id, tenant=tenant)
        adapter_dir = Path(art["adapter_path"])
        try:
            actual_sha, actual_bytes = compute_adapter_dir_digest(adapter_dir)
        except Exception as exc:
            raise TamperedArtifactError(
                f"Artifact {candidate_id!r} missing or unreadable at {adapter_dir}: {exc}"
            ) from exc
        if actual_sha != art["adapter_sha256"] or actual_bytes != art["adapter_bytes"]:
            raise TamperedArtifactError(
                f"Artifact {candidate_id!r} integrity check failed: expected "
                f"sha={art['adapter_sha256']} bytes={art['adapter_bytes']}, "
                f"got sha={actual_sha} bytes={actual_bytes}"
            )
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
        with self._conn(immediate=True) as conn:
            row = (
                conn.execute(
                    "SELECT * FROM artifacts WHERE candidate_id = ? AND tenant = ?",
                    (candidate_id, tenant),
                ).fetchone()
                if tenant is not None
                else conn.execute(
                    "SELECT * FROM artifacts WHERE candidate_id = ?", (candidate_id,)
                ).fetchone()
            )
            if row is None:
                raise RegistryError(f"Artifact not found: {candidate_id}")
            current_state = str(row["state"])
            if new_state not in ALLOWED_TRANSITIONS[current_state]:
                raise StateTransitionError(
                    f"Illegal transition for {candidate_id}: {current_state} -> {new_state}"
                )
            effective_gates = bool(row["gates_passed"]) if gates_passed is None else gates_passed
            if new_state == "approved" and not effective_gates:
                raise StateTransitionError(
                    f"Cannot approve {candidate_id}: mandatory evaluation gates have not passed"
                )
            if new_state == "approved":
                adapter_dir = Path(str(row["adapter_path"]))
                try:
                    actual_sha, actual_bytes = compute_adapter_dir_digest(adapter_dir)
                except Exception as exc:
                    raise TamperedArtifactError(
                        f"Integrity failure for {candidate_id}: {exc}"
                    ) from exc
                if actual_sha != row["adapter_sha256"] or actual_bytes != row["adapter_bytes"]:
                    raise TamperedArtifactError(f"Checksum mismatch for {candidate_id}")
                conn.execute(
                    "UPDATE artifacts SET state = ?, gates_passed = 1, approved_by = ?, "
                    "approved_at = ?, updated_at = ? WHERE candidate_id = ?",
                    (new_state, actor, now, now, candidate_id),
                )
            else:
                conn.execute(
                    "UPDATE artifacts SET state = ?, gates_passed = ?, updated_at = ? "
                    "WHERE candidate_id = ?",
                    (new_state, 1 if effective_gates else 0, now, candidate_id),
                )
            art_tenant = str(row["tenant"])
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
        """Atomically promote an approved, integrity-verified artifact to the active slot."""
        art = self.verify_artifact_integrity(candidate_id, tenant=tenant)
        if art["state"] != "approved":
            raise StateTransitionError(
                f"Only 'approved' artifacts may be deployed (got {art['state']!r})"
            )
        if not art["gates_passed"]:
            raise StateTransitionError(f"Artifact {candidate_id!r} failed evaluation gates")
        now = utc_now_iso()
        with self._conn(immediate=True) as conn:
            current = conn.execute(
                "SELECT candidate_id FROM active_deployments WHERE tenant = ? AND slot = ?",
                (tenant, slot),
            ).fetchone()
            prev_id = str(current["candidate_id"]) if current else None
            if prev_id is not None and prev_id != candidate_id:
                conn.execute(
                    "UPDATE artifacts SET state = 'approved', updated_at = ? "
                    "WHERE candidate_id = ? AND state = 'deployed'",
                    (now, prev_id),
                )
            conn.execute(
                "UPDATE artifacts SET state = 'deployed', updated_at = ? WHERE candidate_id = ?",
                (now, candidate_id),
            )
            conn.execute(
                "INSERT OR REPLACE INTO active_deployments "
                "(tenant, slot, candidate_id, adapter_sha256, deployed_by, deployed_at, "
                "previous_candidate_id) VALUES (?, ?, ?, ?, ?, ?, ?)",
                (tenant, slot, candidate_id, art["adapter_sha256"], actor, now, prev_id),
            )
            conn.execute(
                "INSERT INTO deployment_history "
                "(event_id, tenant, slot, action, from_candidate_id, to_candidate_id, "
                "actor, reason, created_at) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)",
                (
                    f"dep-{uuid.uuid4().hex[:12]}",
                    tenant,
                    slot,
                    "promote",
                    prev_id,
                    candidate_id,
                    actor,
                    reason,
                    now,
                ),
            )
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
        """Atomically roll back an active slot to the previous (or specified) verified artifact."""
        current = self.get_active_deployment(tenant=tenant, slot=slot)
        if current is None:
            raise RegistryError(f"No active deployment for {tenant}:{slot}")
        target = target_candidate_id or current.get("previous_candidate_id")
        if not target:
            raise RegistryError(f"No previous deployment available to roll back {tenant}:{slot}")
        art = self.verify_artifact_integrity(str(target), tenant=tenant)
        if art["state"] not in {"approved", "deployed"}:
            raise StateTransitionError(
                f"Rollback target {target!r} is in invalid state {art['state']!r}"
            )
        now = utc_now_iso()
        prev_id = str(current["candidate_id"])
        with self._conn(immediate=True) as conn:
            conn.execute(
                "UPDATE artifacts SET state = 'approved', updated_at = ? WHERE candidate_id = ?",
                (now, prev_id),
            )
            conn.execute(
                "UPDATE artifacts SET state = 'deployed', updated_at = ? WHERE candidate_id = ?",
                (now, target),
            )
            conn.execute(
                "INSERT OR REPLACE INTO active_deployments "
                "(tenant, slot, candidate_id, adapter_sha256, deployed_by, deployed_at, "
                "previous_candidate_id) VALUES (?, ?, ?, ?, ?, ?, ?)",
                (tenant, slot, target, art["adapter_sha256"], actor, now, prev_id),
            )
            conn.execute(
                "INSERT INTO deployment_history "
                "(event_id, tenant, slot, action, from_candidate_id, to_candidate_id, "
                "actor, reason, created_at) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)",
                (
                    f"dep-{uuid.uuid4().hex[:12]}",
                    tenant,
                    slot,
                    "rollback",
                    prev_id,
                    target,
                    actor,
                    reason,
                    now,
                ),
            )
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
            row = conn.execute(
                "SELECT * FROM active_deployments WHERE tenant = ? AND slot = ?",
                (tenant, slot),
            ).fetchone()
        return dict(row) if row else None

    def list_deployment_history(
        self, *, tenant: str | None = None, limit: int = 50
    ) -> list[dict[str, Any]]:
        with self._conn() as conn:
            rows = (
                conn.execute(
                    "SELECT * FROM deployment_history WHERE tenant = ? "
                    "ORDER BY created_at DESC LIMIT ?",
                    (tenant, limit),
                ).fetchall()
                if tenant is not None
                else conn.execute(
                    "SELECT * FROM deployment_history ORDER BY created_at DESC LIMIT ?",
                    (limit,),
                ).fetchall()
            )
        return [dict(r) for r in rows]

    def create_job(
        self,
        *,
        job_type: str,
        payload: dict[str, Any],
        tenant: str = "default",
        idempotency_key: str | None = None,
        created_by: str = "system",
    ) -> dict[str, Any]:
        now = utc_now_iso()
        with self._conn(immediate=True) as conn:
            if idempotency_key is not None:
                existing = conn.execute(
                    "SELECT * FROM jobs WHERE idempotency_key = ? AND tenant = ?",
                    (idempotency_key, tenant),
                ).fetchone()
                if existing is not None:
                    return self._row_to_job(existing)
            job_id = f"job-{uuid.uuid4().hex[:12]}"
            conn.execute(
                "INSERT INTO jobs "
                "(job_id, tenant, job_type, status, idempotency_key, payload_json, "
                "cancel_requested, created_by, created_at, updated_at) "
                "VALUES (?, ?, ?, 'queued', ?, ?, 0, ?, ?, ?)",
                (
                    job_id,
                    tenant,
                    job_type,
                    idempotency_key,
                    json.dumps(payload, sort_keys=True),
                    created_by,
                    now,
                    now,
                ),
            )
        self.record_audit(
            tenant=tenant,
            actor=created_by,
            action="job.create",
            resource_type="job",
            resource_id=job_id,
            outcome="ok",
            details={"job_type": job_type},
        )
        return self.get_job(job_id, tenant=tenant)

    def _row_to_job(self, row: sqlite3.Row) -> dict[str, Any]:
        item = dict(row)
        item["cancel_requested"] = bool(item["cancel_requested"])
        item["payload"] = json.loads(item.pop("payload_json"))
        res_raw = item.pop("result_json")
        item["result"] = json.loads(res_raw) if res_raw else None
        return item

    def get_job(self, job_id: str, *, tenant: str | None = None) -> dict[str, Any]:
        with self._conn() as conn:
            row = (
                conn.execute(
                    "SELECT * FROM jobs WHERE job_id = ? AND tenant = ?",
                    (job_id, tenant),
                ).fetchone()
                if tenant is not None
                else conn.execute("SELECT * FROM jobs WHERE job_id = ?", (job_id,)).fetchone()
            )
        if row is None:
            raise RegistryError(f"Job not found: {job_id}")
        return self._row_to_job(row)

    def list_jobs(
        self, *, tenant: str | None = None, limit: int = 100, offset: int = 0
    ) -> list[dict[str, Any]]:
        with self._conn() as conn:
            rows = (
                conn.execute(
                    "SELECT * FROM jobs WHERE tenant = ? ORDER BY created_at DESC LIMIT ? OFFSET ?",
                    (tenant, limit, offset),
                ).fetchall()
                if tenant is not None
                else conn.execute(
                    "SELECT * FROM jobs ORDER BY created_at DESC LIMIT ? OFFSET ?",
                    (limit, offset),
                ).fetchall()
            )
        return [self._row_to_job(r) for r in rows]

    def update_job(
        self,
        job_id: str,
        *,
        status: str,
        result: dict[str, Any] | None = None,
        error: str | None = None,
    ) -> dict[str, Any]:
        with self._conn(immediate=True) as conn:
            conn.execute(
                "UPDATE jobs SET status = ?, result_json = ?, error = ?, updated_at = ? "
                "WHERE job_id = ?",
                (
                    status,
                    json.dumps(result, sort_keys=True) if result is not None else None,
                    error,
                    utc_now_iso(),
                    job_id,
                ),
            )
        return self.get_job(job_id)

    def request_job_cancel(
        self, job_id: str, *, tenant: str | None = None, actor: str = "system"
    ) -> dict[str, Any]:
        with self._conn(immediate=True) as conn:
            row = (
                conn.execute(
                    "SELECT * FROM jobs WHERE job_id = ? AND tenant = ?",
                    (job_id, tenant),
                ).fetchone()
                if tenant is not None
                else conn.execute("SELECT * FROM jobs WHERE job_id = ?", (job_id,)).fetchone()
            )
            if row is None:
                raise RegistryError(f"Job not found: {job_id}")
            status = str(row["status"])
            new_status = "cancelled" if status == "queued" else status
            conn.execute(
                "UPDATE jobs SET cancel_requested = 1, status = ?, updated_at = ? WHERE job_id = ?",
                (new_status, utc_now_iso(), job_id),
            )
            job_tenant = str(row["tenant"])
        self.record_audit(
            tenant=job_tenant,
            actor=actor,
            action="job.cancel",
            resource_type="job",
            resource_id=job_id,
            outcome="ok",
        )
        return self.get_job(job_id, tenant=job_tenant)

    def is_cancel_requested(self, job_id: str) -> bool:
        with self._conn() as conn:
            row = conn.execute(
                "SELECT cancel_requested FROM jobs WHERE job_id = ?", (job_id,)
            ).fetchone()
            return bool(row["cancel_requested"]) if row else False

    def recover_interrupted_jobs(self) -> int:
        """Mark jobs stuck in 'running' across restarts as 'interrupted' for safe retry."""
        with self._conn(immediate=True) as conn:
            cur = conn.execute(
                "UPDATE jobs SET status = 'interrupted', error = 'worker_restarted', "
                "updated_at = ? WHERE status = 'running'",
                (utc_now_iso(),),
            )
            return int(cur.rowcount)

    def claim_next_job(self, *, worker_id: str, lease_seconds: int = 120) -> dict[str, Any] | None:
        """Atomically claim the oldest queued or expired-lease job."""
        now_dt = datetime.now(timezone.utc)
        now = now_dt.isoformat()
        lease_exp = (now_dt + timedelta(seconds=max(5, int(lease_seconds)))).isoformat()
        with self._conn(immediate=True) as conn:
            row = conn.execute(
                "SELECT job_id FROM jobs "
                "WHERE (status = 'queued' AND cancel_requested = 0) "
                "OR (status = 'running' AND lease_expires_at IS NOT NULL AND lease_expires_at < ?) "
                "ORDER BY created_at ASC LIMIT 1",
                (now,),
            ).fetchone()
            if row is None:
                return None
            job_id = str(row["job_id"])
            conn.execute(
                "UPDATE jobs SET status = 'running', worker_id = ?, lease_expires_at = ?, "
                "heartbeat_at = ?, attempts = attempts + 1, updated_at = ? WHERE job_id = ?",
                (worker_id, lease_exp, now, now, job_id),
            )
            claimed = conn.execute("SELECT * FROM jobs WHERE job_id = ?", (job_id,)).fetchone()
        return self._row_to_job(claimed) if claimed else None

    def heartbeat_job(self, job_id: str, *, worker_id: str, lease_seconds: int = 120) -> bool:
        now_dt = datetime.now(timezone.utc)
        now = now_dt.isoformat()
        lease_exp = (now_dt + timedelta(seconds=max(5, int(lease_seconds)))).isoformat()
        with self._conn(immediate=True) as conn:
            cur = conn.execute(
                "UPDATE jobs SET heartbeat_at = ?, lease_expires_at = ?, updated_at = ? "
                "WHERE job_id = ? AND worker_id = ? AND status = 'running'",
                (now, lease_exp, now, job_id, worker_id),
            )
            return int(cur.rowcount) > 0

    def recover_expired_leases(self, *, requeue: bool = True) -> int:
        now = utc_now_iso()
        target_status = "queued" if requeue else "interrupted"
        with self._conn(immediate=True) as conn:
            cur = conn.execute(
                "UPDATE jobs SET status = ?, worker_id = NULL, lease_expires_at = NULL, "
                "error = 'lease_expired', updated_at = ? "
                "WHERE status = 'running' AND lease_expires_at IS NOT NULL AND lease_expires_at < ?",
                (target_status, now, now),
            )
            return int(cur.rowcount)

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
        with self._conn(immediate=True) as conn:
            conn.execute(
                "INSERT OR REPLACE INTO inference_metrics "
                "(request_id, tenant, slot, serving_id, route_kind, prompt_tokens, "
                "completion_tokens, latency_ms, streamed, cache_hit, created_at) "
                "VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)",
                (
                    request_id,
                    tenant,
                    slot,
                    serving_id,
                    route_kind,
                    int(prompt_tokens),
                    int(completion_tokens),
                    float(latency_ms),
                    1 if streamed else 0,
                    1 if cache_hit else 0,
                    utc_now_iso(),
                ),
            )

    def get_inference_metrics_summary(self, *, tenant: str) -> dict[str, Any]:
        with self._conn() as conn:
            row = conn.execute(
                "SELECT COUNT(*) AS reqs, COALESCE(SUM(prompt_tokens), 0) AS ptoks, "
                "COALESCE(SUM(completion_tokens), 0) AS ctoks, "
                "COALESCE(SUM(latency_ms), 0.0) AS lat_sum, "
                "COALESCE(AVG(latency_ms), 0.0) AS lat_avg, "
                "COALESCE(SUM(cache_hit), 0) AS cache_hits, "
                "COALESCE(SUM(streamed), 0) AS streamed_reqs "
                "FROM inference_metrics WHERE tenant = ?",
                (tenant,),
            ).fetchone()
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
                f"Domain adapter {domain!r} requires an approved gate-passing artifact "
                f"(got state={art['state']!r})"
            )
        if canary_candidate_id:
            c_art = self.verify_artifact_integrity(canary_candidate_id, tenant=tenant)
            if c_art["state"] not in {"approved", "deployed"} or not c_art["gates_passed"]:
                raise StateTransitionError("Canary candidate must be approved and gate-passing")
        if shadow_candidate_id:
            s_art = self.verify_artifact_integrity(shadow_candidate_id, tenant=tenant)
            if s_art["state"] not in {"approved", "deployed", "awaiting_approval"}:
                raise StateTransitionError("Shadow candidate in invalid state")
        pct = max(0, min(100, int(canary_traffic_pct)))
        now = utc_now_iso()
        with self._conn(immediate=True) as conn:
            prev = conn.execute(
                "SELECT candidate_id FROM domain_adapters WHERE tenant = ? AND domain = ?",
                (tenant, domain),
            ).fetchone()
            prev_id = str(prev["candidate_id"]) if prev else None
            if prev_id == candidate_id:
                prev_row = conn.execute(
                    "SELECT previous_candidate_id FROM domain_adapters WHERE tenant = ? AND domain = ?",
                    (tenant, domain),
                ).fetchone()
                prev_id = (
                    str(prev_row["previous_candidate_id"])
                    if prev_row and prev_row["previous_candidate_id"]
                    else None
                )
            conn.execute(
                "INSERT OR REPLACE INTO domain_adapters "
                "(tenant, domain, candidate_id, adapter_sha256, previous_candidate_id, "
                "description, keywords_json, composition_allowlist_json, canary_candidate_id, "
                "canary_traffic_pct, shadow_candidate_id, enabled, updated_by, updated_at) "
                "VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)",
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
                    1 if enabled else 0,
                    actor,
                    now,
                ),
            )
        self.record_audit(
            tenant=tenant,
            actor=actor,
            action="domain_adapter.upsert",
            resource_type="domain_adapter",
            resource_id=domain,
            outcome="ok",
            details={
                "candidate_id": candidate_id,
                "previous_candidate_id": prev_id,
                "canary_pct": pct,
            },
        )
        return self.get_domain_adapter(domain, tenant=tenant)

    def _unpack_domain_adapter(self, row: sqlite3.Row) -> dict[str, Any]:
        item = dict(row)
        item["keywords"] = json.loads(item.pop("keywords_json"))
        item["composition_allowlist"] = json.loads(item.pop("composition_allowlist_json"))
        item["enabled"] = bool(item["enabled"])
        return item

    def get_domain_adapter(self, domain: str, *, tenant: str = "default") -> dict[str, Any]:
        with self._conn() as conn:
            row = conn.execute(
                "SELECT * FROM domain_adapters WHERE tenant = ? AND domain = ?",
                (tenant, domain),
            ).fetchone()
        if row is None:
            raise RegistryError(f"Domain adapter not found: {tenant}:{domain}")
        return self._unpack_domain_adapter(row)

    def list_domain_adapters(self, *, tenant: str = "default") -> list[dict[str, Any]]:
        with self._conn() as conn:
            rows = conn.execute(
                "SELECT * FROM domain_adapters WHERE tenant = ? ORDER BY domain ASC",
                (tenant,),
            ).fetchall()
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
            raise StateTransitionError(f"Rollback target {target!r} invalid state {art['state']!r}")
        now = utc_now_iso()
        prev_id = str(current["candidate_id"])
        with self._conn(immediate=True) as conn:
            conn.execute(
                "UPDATE domain_adapters SET candidate_id = ?, adapter_sha256 = ?, "
                "previous_candidate_id = ?, canary_candidate_id = NULL, canary_traffic_pct = 0, "
                "updated_by = ?, updated_at = ? WHERE tenant = ? AND domain = ?",
                (target, art["adapter_sha256"], prev_id, actor, now, tenant, domain),
            )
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
        with self._conn(immediate=True) as conn:
            conn.execute(
                "INSERT INTO canary_observations "
                "(obs_id, tenant, domain, slot_role, candidate_id, latency_ms, error, score, created_at) "
                "VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)",
                (
                    obs_id,
                    tenant,
                    domain,
                    slot_role,
                    candidate_id,
                    float(latency_ms),
                    1 if error else 0,
                    score,
                    utc_now_iso(),
                ),
            )
        return obs_id

    def get_canary_comparison(self, domain: str, *, tenant: str = "default") -> dict[str, Any]:
        with self._conn() as conn:
            rows = conn.execute(
                "SELECT slot_role, candidate_id, COUNT(*) AS requests, "
                "AVG(latency_ms) AS avg_latency_ms, SUM(error) AS errors, "
                "AVG(score) AS mean_score "
                "FROM canary_observations WHERE tenant = ? AND domain = ? "
                "GROUP BY slot_role, candidate_id ORDER BY slot_role ASC",
                (tenant, domain),
            ).fetchall()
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
        now = utc_now_iso()
        with self._conn(immediate=True) as conn:
            conn.execute(
                "INSERT OR REPLACE INTO session_adapters "
                "(session_id, tenant, adapter_path, adapter_sha256, base_model_id, base_revision, "
                "steps_used, max_steps, ttl_seconds, expires_at, status, graduated_candidate_id, "
                "proposal_ids_json, metrics_json, created_by, created_at, updated_at) "
                "VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, "
                "COALESCE((SELECT created_at FROM session_adapters WHERE tenant=? AND session_id=?), ?), ?)",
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
                    tenant,
                    session_id,
                    now,
                    now,
                ),
            )
        return self.get_session_adapter(session_id, tenant=tenant)

    def _unpack_session(self, row: sqlite3.Row) -> dict[str, Any]:
        item = dict(row)
        item["proposal_ids"] = json.loads(item.pop("proposal_ids_json"))
        item["metrics"] = json.loads(item.pop("metrics_json"))
        return item

    def get_session_adapter(self, session_id: str, *, tenant: str) -> dict[str, Any]:
        with self._conn() as conn:
            row = conn.execute(
                "SELECT * FROM session_adapters WHERE tenant = ? AND session_id = ?",
                (tenant, session_id),
            ).fetchone()
        if row is None:
            raise RegistryError(f"Session adapter not found: {tenant}:{session_id}")
        return self._unpack_session(row)

    def list_session_adapters(
        self, *, tenant: str, include_inactive: bool = False
    ) -> list[dict[str, Any]]:
        with self._conn() as conn:
            if include_inactive:
                rows = conn.execute(
                    "SELECT * FROM session_adapters WHERE tenant = ? ORDER BY updated_at DESC",
                    (tenant,),
                ).fetchall()
            else:
                rows = conn.execute(
                    "SELECT * FROM session_adapters WHERE tenant = ? AND status = 'active' "
                    "ORDER BY updated_at DESC",
                    (tenant,),
                ).fetchall()
        return [self._unpack_session(r) for r in rows]

    def update_session_status(
        self,
        session_id: str,
        *,
        tenant: str,
        status: str,
        graduated_candidate_id: str | None = None,
    ) -> dict[str, Any]:
        with self._conn(immediate=True) as conn:
            conn.execute(
                "UPDATE session_adapters SET status = ?, "
                "graduated_candidate_id = COALESCE(?, graduated_candidate_id), updated_at = ? "
                "WHERE tenant = ? AND session_id = ?",
                (status, graduated_candidate_id, utc_now_iso(), tenant, session_id),
            )
        return self.get_session_adapter(session_id, tenant=tenant)

    def expire_stale_sessions(self) -> list[dict[str, Any]]:
        now = utc_now_iso()
        with self._conn(immediate=True) as conn:
            rows = conn.execute(
                "SELECT * FROM session_adapters WHERE status = 'active' AND expires_at <= ?",
                (now,),
            ).fetchall()
            if rows:
                conn.execute(
                    "UPDATE session_adapters SET status = 'expired', updated_at = ? "
                    "WHERE status = 'active' AND expires_at <= ?",
                    (now, now),
                )
        return [self._unpack_session(r) for r in rows]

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
        feedback_id = f"fb-{uuid.uuid4().hex[:12]}"
        now = utc_now_iso()
        with self._conn(immediate=True) as conn:
            conn.execute(
                "INSERT INTO feedback_items "
                "(feedback_id, tenant, source_id, title, text, authorized, submitted_by, status, created_at) "
                "VALUES (?, ?, ?, ?, ?, ?, ?, 'pending', ?)",
                (
                    feedback_id,
                    tenant,
                    source_id,
                    title,
                    text,
                    1 if authorized else 0,
                    submitted_by,
                    now,
                ),
            )
        self.record_audit(
            tenant=tenant,
            actor=submitted_by,
            action="feedback.submit",
            resource_type="feedback",
            resource_id=feedback_id,
            outcome="ok",
            details={"authorized": authorized, "source_id": source_id},
        )
        return {
            "feedback_id": feedback_id,
            "tenant": tenant,
            "source_id": source_id,
            "title": title,
            "authorized": authorized,
            "submitted_by": submitted_by,
            "status": "pending",
            "created_at": now,
        }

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
        with self._conn(immediate=True) as conn:
            conn.execute(
                "INSERT OR REPLACE INTO continual_runs "
                "(run_id, tenant, dataset_version, task_order_json, mode, average_accuracy, "
                "average_retention, average_forgetting, backward_transfer, payload_json, created_at) "
                "VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)",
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
                    json.dumps(payload, sort_keys=True),
                    utc_now_iso(),
                ),
            )
        return payload

    def list_continual_runs(
        self, *, tenant: str | None = None, limit: int = 100, offset: int = 0
    ) -> list[dict[str, Any]]:
        with self._conn() as conn:
            rows = (
                conn.execute(
                    "SELECT payload_json FROM continual_runs WHERE tenant = ? "
                    "ORDER BY created_at DESC LIMIT ? OFFSET ?",
                    (tenant, limit, offset),
                ).fetchall()
                if tenant is not None
                else conn.execute(
                    "SELECT payload_json FROM continual_runs ORDER BY created_at DESC LIMIT ? OFFSET ?",
                    (limit, offset),
                ).fetchall()
            )
        return [json.loads(r["payload_json"]) for r in rows]

    def get_learning_policy(self, *, tenant: str = "default") -> dict[str, Any]:
        with self._conn() as conn:
            row = conn.execute(
                "SELECT policy_json FROM learning_policies WHERE tenant = ?", (tenant,)
            ).fetchone()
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
        return json.loads(row["policy_json"])

    def set_learning_policy(
        self, *, tenant: str, policy: dict[str, Any], actor: str
    ) -> dict[str, Any]:
        with self._conn(immediate=True) as conn:
            conn.execute(
                "INSERT OR REPLACE INTO learning_policies "
                "(tenant, policy_json, updated_by, updated_at) VALUES (?, ?, ?, ?)",
                (tenant, json.dumps(policy, sort_keys=True), actor, utc_now_iso()),
            )
        self.record_audit(
            tenant=tenant,
            actor=actor,
            action="learning_policy.update",
            resource_type="learning_policy",
            resource_id=tenant,
            outcome="ok",
            details={"trigger_mode": policy.get("trigger_mode", "manual")},
        )
        return policy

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
        now = utc_now_iso()
        with self._conn(immediate=True) as conn:
            row = (
                conn.execute(
                    "SELECT * FROM feedback_items WHERE feedback_id = ? AND tenant = ?",
                    (feedback_id, tenant),
                ).fetchone()
                if tenant is not None
                else conn.execute(
                    "SELECT * FROM feedback_items WHERE feedback_id = ?", (feedback_id,)
                ).fetchone()
            )
            if row is None:
                raise RegistryError(f"Feedback item not found: {feedback_id}")
            conn.execute(
                "UPDATE feedback_items SET status = ?, reviewed_by = ?, reviewed_at = ?, "
                "review_note = ? WHERE feedback_id = ?",
                (status, actor, now, note, feedback_id),
            )
            updated = conn.execute(
                "SELECT * FROM feedback_items WHERE feedback_id = ?", (feedback_id,)
            ).fetchone()
            fb_tenant = str(row["tenant"])
        self.record_audit(
            tenant=fb_tenant,
            actor=actor,
            action=f"feedback.review.{status}",
            resource_type="feedback",
            resource_id=feedback_id,
            outcome="ok",
            details={"note": note},
        )
        item = dict(updated)
        item["authorized"] = bool(item["authorized"])
        return item

    def list_feedback(
        self, *, tenant: str | None = None, limit: int = 100, offset: int = 0
    ) -> list[dict[str, Any]]:
        with self._conn() as conn:
            rows = (
                conn.execute(
                    "SELECT * FROM feedback_items WHERE tenant = ? "
                    "ORDER BY created_at DESC LIMIT ? OFFSET ?",
                    (tenant, limit, offset),
                ).fetchall()
                if tenant is not None
                else conn.execute(
                    "SELECT * FROM feedback_items ORDER BY created_at DESC LIMIT ? OFFSET ?",
                    (limit, offset),
                ).fetchall()
            )
        out: list[dict[str, Any]] = []
        for r in rows:
            item = dict(r)
            item["authorized"] = bool(item["authorized"])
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
        with self._conn(immediate=True) as conn:
            conn.execute(
                "INSERT INTO connectors "
                "(connector_id, tenant, connector_type, name, config_json, created_at) "
                "VALUES (?, ?, ?, ?, ?, ?)",
                (
                    cid,
                    tenant,
                    connector_type,
                    name,
                    json.dumps(config, sort_keys=True),
                    utc_now_iso(),
                ),
            )
        self.record_audit(
            tenant=tenant,
            actor=actor,
            action="connector.register",
            resource_type="connector",
            resource_id=cid,
            outcome="ok",
            details={"connector_type": connector_type, "name": name},
        )
        return self.get_connector(cid, tenant=tenant)

    def get_connector(self, connector_id: str, *, tenant: str | None = None) -> dict[str, Any]:
        with self._conn() as conn:
            row = (
                conn.execute(
                    "SELECT * FROM connectors WHERE connector_id = ? AND tenant = ?",
                    (connector_id, tenant),
                ).fetchone()
                if tenant is not None
                else conn.execute(
                    "SELECT * FROM connectors WHERE connector_id = ?", (connector_id,)
                ).fetchone()
            )
        if row is None:
            raise RegistryError(f"Connector not found: {connector_id}")
        item = dict(row)
        item["config"] = json.loads(item.pop("config_json"))
        item["cursor"] = json.loads(item.pop("cursor_json"))
        item["last_sync_summary"] = json.loads(item.pop("last_sync_summary_json"))
        return item

    def list_connectors(
        self, *, tenant: str | None = None, limit: int = 100, offset: int = 0
    ) -> list[dict[str, Any]]:
        with self._conn() as conn:
            rows = (
                conn.execute(
                    "SELECT * FROM connectors WHERE tenant = ? "
                    "ORDER BY created_at DESC LIMIT ? OFFSET ?",
                    (tenant, limit, offset),
                ).fetchall()
                if tenant is not None
                else conn.execute(
                    "SELECT * FROM connectors ORDER BY created_at DESC LIMIT ? OFFSET ?",
                    (limit, offset),
                ).fetchall()
            )
        out: list[dict[str, Any]] = []
        for r in rows:
            item = dict(r)
            item["config"] = json.loads(item.pop("config_json"))
            item["cursor"] = json.loads(item.pop("cursor_json"))
            item["last_sync_summary"] = json.loads(item.pop("last_sync_summary_json"))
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
        with self._conn(immediate=True) as conn:
            conn.execute(
                "UPDATE connectors SET cursor_json = ?, last_sync_summary_json = ?, "
                "last_synced_at = ? WHERE connector_id = ?",
                (json.dumps(cursor), json.dumps(summary), utc_now_iso(), connector_id),
            )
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
        with self._conn(immediate=True) as conn:
            conn.execute(
                "INSERT OR REPLACE INTO principals "
                "(principal_id, tenant, role, token_sha256, display_name, active, "
                "expires_at, revoked_at, created_at) "
                "VALUES (?, ?, ?, ?, ?, 1, ?, NULL, ?)",
                (principal_id, tenant, role, token_sha256, display_name, expires_at, utc_now_iso()),
            )

    def revoke_principal(
        self, *, principal_id: str, actor: str, tenant: str | None = None
    ) -> dict[str, Any]:
        now = utc_now_iso()
        with self._conn(immediate=True) as conn:
            row = (
                conn.execute(
                    "SELECT * FROM principals WHERE principal_id = ? AND tenant = ?",
                    (principal_id, tenant),
                ).fetchone()
                if tenant is not None
                else conn.execute(
                    "SELECT * FROM principals WHERE principal_id = ?", (principal_id,)
                ).fetchone()
            )
            if row is None:
                raise RegistryError(f"Principal not found: {principal_id}")
            conn.execute(
                "UPDATE principals SET active = 0, revoked_at = ? WHERE principal_id = ?",
                (now, principal_id),
            )
            ptenant = str(row["tenant"])
        self.record_audit(
            tenant=ptenant,
            actor=actor,
            action="auth.token_revoked",
            resource_type="principal",
            resource_id=principal_id,
            outcome="ok",
        )
        return {"principal_id": principal_id, "tenant": ptenant, "revoked_at": now, "active": False}

    def get_principal_by_token_hash(self, token_sha256: str) -> dict[str, Any] | None:
        with self._conn() as conn:
            row = conn.execute(
                "SELECT principal_id, tenant, role, display_name, active, expires_at, revoked_at "
                "FROM principals WHERE token_sha256 = ? AND active = 1",
                (token_sha256,),
            ).fetchone()
        return dict(row) if row else None
