"""Tier 1 ephemeral session LoRA TTT + Tier 2 graduation into RegistryStore."""

from __future__ import annotations

import shutil
import threading
import uuid
from dataclasses import dataclass
from datetime import datetime, timedelta, timezone
from pathlib import Path
from typing import Any, Callable

from shift.core.contracts import (
    CandidateArtifact,
    SelfEditProposal,
    TrainingConfig,
    TrainingExample,
    sha256_text,
)
from shift.inference.provider import (
    DEFAULT_MODEL_COMMIT,
    DEFAULT_MODEL_ID,
    DEFAULT_SAFETENSORS_SHA256,
)
from shift.ingestion.pipeline import detect_pii, detect_policy_flags
from shift.security.rate_limit import RateLimitExceeded, SlidingWindowRateLimiter
from shift.training.lora import compute_adapter_dir_digest, train_lora_candidate


class SessionTTTError(RuntimeError):
    """Raised when live session TTT fails policy, quota, isolation, or TTL checks."""


@dataclass(frozen=True)
class SessionTTTConfig:
    """Strict guardrails bounding ephemeral live-serving test-time training."""

    enabled: bool = True
    max_steps_per_request: int = 4
    max_total_steps_per_session: int = 12
    max_lr: float = 5e-4
    default_ttl_seconds: int = 1800
    max_ttl_seconds: int = 3600
    max_active_sessions_per_tenant: int = 8
    rate_limit_per_minute: int = 10
    min_text_length: int = 10
    max_text_length: int = 4000
    device: str = "cpu"
    precision: str = "fp32"
    cpu_threads: int = 4


class SessionAdapterManager:
    """Manages strictly isolated `(tenant, session_id)` ephemeral LoRA adapters.

    Invariants:
    - PII and prompt-injection checks run BEFORE any optimizer step.
    - Session adapters live outside shared `active_deployments` and never touch base weights.
    - Graduation exports a snapshot into `awaiting_approval` with `gates_passed=False`,
      requiring held-out evaluation and human approval before any deployment.
    """

    def __init__(
        self,
        store: Any,
        *,
        session_root: Path,
        candidate_export_root: Path,
        snapshot_dir: Path,
        config: SessionTTTConfig | None = None,
        trainer: Callable[..., CandidateArtifact] | None = None,
    ) -> None:
        self.store = store
        self.session_root = session_root.expanduser().resolve()
        self.session_root.mkdir(parents=True, exist_ok=True)
        self.candidate_export_root = candidate_export_root.expanduser().resolve()
        self.candidate_export_root.mkdir(parents=True, exist_ok=True)
        self.snapshot_dir = snapshot_dir.expanduser().resolve()
        self.config = config or SessionTTTConfig()
        self._trainer = trainer or train_lora_candidate
        self._limiter = SlidingWindowRateLimiter(
            max_requests=self.config.rate_limit_per_minute, window_seconds=60.0
        )
        self._lock = threading.Lock()

    def _safe_session_dir(self, tenant: str, session_id: str) -> Path:
        if not session_id or any(c in session_id for c in ("/", "\\", "..", "\x00")):
            raise SessionTTTError(f"Invalid session_id: {session_id!r}")
        if not tenant or any(c in tenant for c in ("/", "\\", "..", "\x00")):
            raise SessionTTTError(f"Invalid tenant: {tenant!r}")
        path = (self.session_root / tenant / session_id).resolve()
        try:
            path.relative_to(self.session_root)
        except ValueError as exc:
            raise SessionTTTError("Session path escapes session_root") from exc
        return path

    def evict_expired(self, *, on_evict: Callable[[Path], Any] | None = None) -> int:
        expired = self.store.expire_stale_sessions()
        count = 0
        for row in expired:
            ap = row.get("adapter_path")
            if ap:
                p = Path(str(ap))
                if on_evict is not None:
                    on_evict(p)
                parent = p.parent if p.name == "adapter" else p
                if parent.exists():
                    shutil.rmtree(parent, ignore_errors=True)
            self.store.record_audit(
                tenant=str(row["tenant"]),
                actor="system-ttl",
                action="session_ttt.expired",
                resource_type="session",
                resource_id=str(row["session_id"]),
                outcome="ok",
            )
            count += 1
        return count

    def adapt_session(
        self,
        *,
        tenant: str,
        session_id: str,
        actor: str,
        text: str,
        prompt: str | None = None,
        completion: str | None = None,
        steps: int = 2,
        learning_rate: float = 3e-4,
        ttl_seconds: int | None = None,
        authorized: bool = True,
        expected_safetensors_sha256: str | None = DEFAULT_SAFETENSORS_SHA256,
    ) -> dict[str, Any]:
        if not self.config.enabled:
            raise SessionTTTError("Live session TTT is disabled by server policy")
        if not authorized:
            raise SessionTTTError("Session adaptation requires explicit authorized=True")

        self.evict_expired()

        # Validate session ID and text safety BEFORE any compute or disk mutation.
        base_dir = self._safe_session_dir(tenant, session_id)
        cleaned = text.strip()
        if len(cleaned) < self.config.min_text_length:
            raise SessionTTTError(f"Text too short (min {self.config.min_text_length} chars)")
        if len(cleaned) > self.config.max_text_length:
            raise SessionTTTError(f"Text too long (max {self.config.max_text_length} chars)")

        combined = f"{prompt or ''}\n{completion or ''}\n{cleaned}"
        policy_flags = detect_policy_flags(combined)
        if policy_flags:
            self.store.record_audit(
                tenant=tenant,
                actor=actor,
                action="session_ttt.rejected_policy",
                resource_type="session",
                resource_id=session_id,
                outcome="denied",
                details={"flags": list(policy_flags)},
            )
            raise SessionTTTError(f"Prompt-injection/policy block: {','.join(policy_flags)}")

        pii_hits = detect_pii(combined)
        if pii_hits:
            self.store.record_audit(
                tenant=tenant,
                actor=actor,
                action="session_ttt.rejected_pii",
                resource_type="session",
                resource_id=session_id,
                outcome="denied",
                details={"pii": list(pii_hits)},
            )
            raise SessionTTTError(f"PII detected and blocked before training: {','.join(pii_hits)}")

        try:
            self._limiter.check(f"{tenant}:{session_id}")
        except RateLimitExceeded as exc:
            raise SessionTTTError(str(exc)) from exc

        eff_steps = int(steps)
        if eff_steps <= 0 or eff_steps > self.config.max_steps_per_request:
            raise SessionTTTError(
                f"steps={eff_steps} outside [1, {self.config.max_steps_per_request}]"
            )
        if learning_rate <= 0.0 or learning_rate > self.config.max_lr:
            raise SessionTTTError(f"learning_rate={learning_rate} exceeds max {self.config.max_lr}")
        eff_ttl = min(
            int(ttl_seconds or self.config.default_ttl_seconds), self.config.max_ttl_seconds
        )
        if eff_ttl <= 0:
            raise SessionTTTError("ttl_seconds must be positive")

        with self._lock:
            existing: dict[str, Any] | None = None
            try:
                existing = self.store.get_session_adapter(session_id, tenant=tenant)
            except Exception:
                existing = None

            if existing is None or existing.get("status") != "active":
                active_list = self.store.list_session_adapters(tenant=tenant)
                if len(active_list) >= self.config.max_active_sessions_per_tenant:
                    raise SessionTTTError(
                        f"Tenant {tenant!r} reached max active sessions "
                        f"({self.config.max_active_sessions_per_tenant})"
                    )
                prev_steps = 0
                prev_proposals: list[str] = []
            else:
                prev_steps = int(existing.get("steps_used", 0))
                prev_proposals = list(existing.get("proposal_ids", ()))

            if prev_steps + eff_steps > self.config.max_total_steps_per_session:
                raise SessionTTTError(
                    f"Session step budget exceeded: {prev_steps}+{eff_steps} "
                    f"> {self.config.max_total_steps_per_session}"
                )

            run_dir = base_dir / f"rev-{uuid.uuid4().hex[:8]}"
            chash = sha256_text(cleaned)
            prop_id = f"sess-prop-{uuid.uuid4().hex[:8]}"
            ex = TrainingExample(
                prompt=(prompt or "What should I remember for this session?").strip(),
                completion=(completion or cleaned).strip(),
                source_id=f"session:{session_id}",
                context_hash=chash,
                kind="session_note",
            )
            proposal = SelfEditProposal(
                proposal_id=prop_id,
                context_id=f"sess-ctx-{session_id}",
                source_id=f"session:{session_id}",
                context_hash=chash,
                policy_version="session-ttt-v1",
                examples=(ex,),
            )
            cfg = TrainingConfig(
                base_model_id=DEFAULT_MODEL_ID,
                base_revision=DEFAULT_MODEL_COMMIT,
                device=self.config.device,
                precision=self.config.precision,
                lora_rank=4,
                lora_alpha=8,
                lora_dropout=0.0,
                target_modules=("q_proj", "v_proj"),
                learning_rate=learning_rate,
                max_steps=eff_steps,
                batch_size=1,
                max_seq_length=128,
                cpu_threads=self.config.cpu_threads,
                seed=42 + prev_steps,
                wall_clock_seconds=120,
            )
            artifact = self._trainer(
                self.snapshot_dir,
                proposal,
                cfg,
                run_dir,
                expected_safetensors_sha256=expected_safetensors_sha256,
            )

            expires_at = (datetime.now(timezone.utc) + timedelta(seconds=eff_ttl)).isoformat()
            record = self.store.upsert_session_adapter(
                session_id=session_id,
                tenant=tenant,
                adapter_path=artifact.adapter_path,
                adapter_sha256=artifact.adapter_sha256,
                base_model_id=artifact.parent_model_id,
                base_revision=artifact.parent_revision,
                steps_used=prev_steps + artifact.optimizer_steps,
                max_steps=self.config.max_total_steps_per_session,
                ttl_seconds=eff_ttl,
                expires_at=expires_at,
                status="active",
                proposal_ids=[*prev_proposals, prop_id],
                metrics={
                    "initial_loss": artifact.initial_loss,
                    "final_loss": artifact.final_loss,
                    "loss_history": list(artifact.loss_history),
                    "param_l2_delta": artifact.param_l2_delta,
                    "elapsed_seconds": artifact.elapsed_seconds,
                    "adapter_bytes": artifact.adapter_bytes,
                },
                created_by=actor,
            )
            self.store.record_self_edit(proposal, tenant=tenant)
            self.store.record_audit(
                tenant=tenant,
                actor=actor,
                action="session_ttt.adapt",
                resource_type="session",
                resource_id=session_id,
                outcome="ok",
                details={
                    "steps_used": record["steps_used"],
                    "expires_at": expires_at,
                    "param_l2_delta": artifact.param_l2_delta,
                },
            )
            return record

    def evict_session(
        self,
        *,
        tenant: str,
        session_id: str,
        actor: str,
        on_evict: Callable[[Path], Any] | None = None,
    ) -> dict[str, Any]:
        sess = self.store.get_session_adapter(session_id, tenant=tenant)
        if sess.get("adapter_path"):
            ap = Path(str(sess["adapter_path"]))
            if on_evict is not None:
                on_evict(ap)
        base_dir = self._safe_session_dir(tenant, session_id)
        if base_dir.exists():
            shutil.rmtree(base_dir, ignore_errors=True)
        updated = self.store.update_session_status(session_id, tenant=tenant, status="evicted")
        self.store.record_audit(
            tenant=tenant,
            actor=actor,
            action="session_ttt.evicted",
            resource_type="session",
            resource_id=session_id,
            outcome="ok",
        )
        return updated

    def graduate_session(
        self,
        *,
        tenant: str,
        session_id: str,
        actor: str,
    ) -> dict[str, Any]:
        """Export an ephemeral session adapter as an UNAPPROVED isolated candidate.

        Cannot bypass held-out evaluation or human approval (`gates_passed=False`,
        `state='evaluating'`).
        """
        sess = self.store.get_session_adapter(session_id, tenant=tenant)
        if sess.get("status") != "active":
            raise SessionTTTError(
                f"Only active session adapters may graduate (got {sess.get('status')!r})"
            )
        src_dir = Path(str(sess["adapter_path"]))
        actual_sha, actual_bytes = compute_adapter_dir_digest(src_dir)
        if actual_sha != sess["adapter_sha256"]:
            raise SessionTTTError("Session adapter failed SHA-256 integrity verification")

        cand_id = f"cand-grad-{uuid.uuid4().hex[:10]}"
        dest_dir = self.candidate_export_root / tenant / cand_id / "adapter"
        shutil.copytree(src_dir, dest_dir)
        metrics = dict(sess.get("metrics") or {})
        cfg = TrainingConfig(
            base_model_id=str(sess["base_model_id"]),
            base_revision=str(sess["base_revision"]),
            device=self.config.device,
            precision=self.config.precision,
            max_steps=int(sess["steps_used"]),
        )
        artifact = CandidateArtifact(
            candidate_id=cand_id,
            parent_model_id=str(sess["base_model_id"]),
            parent_revision=str(sess["base_revision"]),
            adapter_path=dest_dir.as_posix(),
            adapter_sha256=actual_sha,
            adapter_bytes=actual_bytes,
            proposal_id=(sess.get("proposal_ids") or ["graduated"])[-1],
            context_id=f"sess-ctx-{session_id}",
            source_id=f"session:{session_id}",
            training_config=cfg,
            trainable_params=int(metrics.get("trainable_params", 0)),
            total_params=int(metrics.get("total_params", 0)),
            optimizer_steps=int(sess["steps_used"]),
            initial_loss=float(metrics.get("initial_loss", 0.0)),
            final_loss=float(metrics.get("final_loss", 0.0)),
            loss_history=tuple(float(x) for x in metrics.get("loss_history", ())),
            param_l2_delta=float(metrics.get("param_l2_delta", 0.0)),
            elapsed_seconds=float(metrics.get("elapsed_seconds", 0.0)),
            peak_rss_bytes=0,
            device=self.config.device,
            status="isolated",
            metadata={"graduated_from_session": session_id},
        )
        # Strictly registers as 'evaluating' with gates_passed=False (cannot promote/approve yet).
        reg = self.store.register_artifact(
            artifact,
            tenant=tenant,
            dataset_version="session-graduated",
            policy_id="session-ttt-v1",
            metrics={**metrics, "graduated_from_session": session_id},
            actor=actor,
            gates_passed=False,
            initial_state="evaluating",
        )
        self.store.update_session_status(
            session_id,
            tenant=tenant,
            status="graduated",
            graduated_candidate_id=cand_id,
        )
        self.store.record_audit(
            tenant=tenant,
            actor=actor,
            action="session_ttt.graduated",
            resource_type="artifact",
            resource_id=cand_id,
            outcome="ok",
            details={"session_id": session_id, "gates_passed": False, "state": "evaluating"},
        )
        return reg
