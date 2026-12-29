"""Single-concurrency background worker executing real inner, outer, and sequential jobs."""

from __future__ import annotations

import gc
import json
import os
import socket
import threading
import time
import uuid
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Callable

from shift.continual_learning import (
    ReplayBuffer,
    check_stability_gate,
    compute_continual_metrics,
)
from shift.core.contracts import SelfEditProposal, TrainingConfig, TrainingExample
from shift.datasets import build_manifest_from_split_dirs, load_context_split, load_qa_split
from shift.evaluation import run_inner_adaptation_episode
from shift.inference import (
    DEFAULT_MODEL_COMMIT,
    DEFAULT_MODEL_ID,
    DEFAULT_SAFETENSORS_SHA256,
    LocalCausalLMProvider,
    evaluate_closed_book,
)
from shift.registry import RegistryStore
from shift.reinforcement import (
    run_candidate_trials,
    select_top_k_trajectories,
    train_policy_version,
)
from shift.self_edit import ProposalBudget
from shift.training import train_lora_candidate

BUILTIN_JOB_TYPES = frozenset({"inner_adapt", "candidate_trials", "outer_loop", "sequential_adapt"})


@dataclass(frozen=True)
class WorkerLimits:
    """Operational resource and quota limits enforced per job."""

    max_queued_per_tenant: int = 10
    max_candidates: int = 2
    max_steps: int = 8
    max_seq_length: int = 256
    wall_clock_seconds: int = 600
    cpu_threads: int = 4


class JobWorker:
    """Durable SQLite/PostgreSQL-backed worker with lease claiming and heartbeats.

    Never promotes or deploys any artifact.
    """

    def __init__(
        self,
        store: Any,
        *,
        work_root: Path,
        default_snapshot_dir: Path,
        limits: WorkerLimits | None = None,
        custom_handlers: dict[str, Callable[[dict[str, Any], Callable[[], bool]], dict[str, Any]]]
        | None = None,
        inline_execution: bool = True,
        lease_seconds: int = 120,
        worker_id: str | None = None,
    ) -> None:
        self.store: RegistryStore = store
        self.work_root = work_root.expanduser().resolve()
        self.work_root.mkdir(parents=True, exist_ok=True)
        self.default_snapshot_dir = default_snapshot_dir.expanduser().resolve()
        self.limits = limits or WorkerLimits()
        self.custom_handlers = dict(custom_handlers or {})
        self.inline_execution = inline_execution
        self.lease_seconds = max(5, int(lease_seconds))
        self.worker_id = worker_id or f"{socket.gethostname()}-{os.getpid()}-{uuid.uuid4().hex[:6]}"
        self._exec_lock = threading.Lock()
        self._threads: dict[str, threading.Thread] = {}
        if inline_execution:
            self.store.recover_interrupted_jobs()

    def enqueue(
        self,
        *,
        job_type: str,
        payload: dict[str, Any],
        tenant: str,
        created_by: str,
        idempotency_key: str | None = None,
        run_async: bool = True,
    ) -> dict[str, Any]:
        active = [
            j
            for j in self.store.list_jobs(tenant=tenant, limit=200)
            if j["status"] in {"queued", "running"}
        ]
        if len(active) >= self.limits.max_queued_per_tenant:
            raise RuntimeError(
                f"Tenant {tenant!r} reached concurrent/queued job quota "
                f"({self.limits.max_queued_per_tenant})"
            )
        if job_type not in (BUILTIN_JOB_TYPES | set(self.custom_handlers.keys())):
            raise ValueError(f"Unsupported job_type: {job_type!r}")
        if job_type in {"inner_adapt", "candidate_trials", "outer_loop", "sequential_adapt"}:
            steps = int(payload.get("max_steps", 4))
            if steps > self.limits.max_steps or steps <= 0:
                raise ValueError(
                    f"max_steps={steps} violates worker limit [1, {self.limits.max_steps}]"
                )
        if job_type in {"inner_adapt", "candidate_trials", "outer_loop"}:
            cands = int(payload.get("max_candidates", 2))
            if cands > self.limits.max_candidates or cands <= 0:
                raise ValueError(
                    f"max_candidates={cands} violates worker limit [1, {self.limits.max_candidates}]"
                )
        job = self.store.create_job(
            job_type=job_type,
            payload=payload,
            tenant=tenant,
            idempotency_key=idempotency_key,
            created_by=created_by,
        )
        if job["status"] == "queued" and self.inline_execution:
            if run_async:
                thread = threading.Thread(
                    target=self._run_job,
                    args=(job["job_id"],),
                    daemon=True,
                )
                self._threads[job["job_id"]] = thread
                thread.start()
            else:
                self._run_job(job["job_id"])
                return self.store.get_job(job["job_id"], tenant=tenant)
        return job

    def wait(self, job_id: str, timeout: float = 300.0) -> dict[str, Any]:
        thread = self._threads.get(job_id)
        if thread is not None:
            thread.join(timeout=timeout)
        return self.store.get_job(job_id)

    def run_once(self, *, worker_id: str | None = None) -> dict[str, Any] | None:
        """Claim and execute at most one queued or expired-lease job (standalone mode)."""
        wid = worker_id or self.worker_id
        job = self.store.claim_next_job(worker_id=wid, lease_seconds=self.lease_seconds)
        if job is None:
            return None
        job_id = str(job["job_id"])
        stop_hb = threading.Event()

        def _hb_loop() -> None:
            interval = max(1.0, self.lease_seconds / 3.0)
            while not stop_hb.wait(interval):
                try:
                    self.store.heartbeat_job(
                        job_id, worker_id=wid, lease_seconds=self.lease_seconds
                    )
                except Exception:
                    break

        hb_thread = threading.Thread(target=_hb_loop, daemon=True)
        hb_thread.start()
        try:
            self._execute_claimed_job(job)
        finally:
            stop_hb.set()
            hb_thread.join(timeout=2.0)
        return self.store.get_job(job_id)

    def serve_forever(
        self,
        *,
        worker_id: str | None = None,
        poll_interval: float = 0.5,
        max_jobs: int | None = None,
        stop_event: threading.Event | None = None,
    ) -> int:
        """Continuously claim and execute jobs until stopped or max_jobs reached."""
        wid = worker_id or self.worker_id
        processed = 0
        while True:
            if stop_event is not None and stop_event.is_set():
                break
            if max_jobs is not None and processed >= max_jobs:
                break
            result = self.run_once(worker_id=wid)
            if result is not None:
                processed += 1
            else:
                if stop_event is not None:
                    stop_event.wait(poll_interval)
                else:
                    time.sleep(poll_interval)
        return processed

    def _run_job(self, job_id: str) -> None:
        with self._exec_lock:
            job = self.store.get_job(job_id)
            if job["cancel_requested"] or job["status"] == "cancelled":
                self.store.update_job(job_id, status="cancelled", error="cancelled_before_start")
                return
            self.store.update_job(job_id, status="running")
            self._execute_claimed_job(job)

    def _execute_claimed_job(self, job: dict[str, Any]) -> None:
        job_id = str(job["job_id"])
        if job.get("cancel_requested"):
            self.store.update_job(job_id, status="cancelled", error="cancelled_before_start")
            return
        try:
            job_type = job["job_type"]
            payload = job["payload"]
            if job_type in self.custom_handlers:
                res = self.custom_handlers[job_type](
                    payload,
                    lambda: self.store.is_cancel_requested(job_id),
                )
            elif job_type == "inner_adapt":
                res = self._run_inner_adapt(job_id, job["tenant"], job["created_by"], payload)
            elif job_type == "candidate_trials":
                res = self._run_candidate_trials(job_id, job["tenant"], job["created_by"], payload)
            elif job_type == "outer_loop":
                res = self._run_outer_loop(job_id, job["tenant"], job["created_by"], payload)
            else:
                res = self._run_sequential_adapt(job_id, job["tenant"], job["created_by"], payload)
            if self.store.is_cancel_requested(job_id):
                self.store.update_job(job_id, status="cancelled", result=res)
            else:
                self.store.update_job(job_id, status="succeeded", result=res)
        except Exception as exc:
            status = "cancelled" if "cancelled" in str(exc).lower() else "failed"
            self.store.update_job(job_id, status=status, error=str(exc))

    def _base_config(self, payload: dict[str, Any]) -> TrainingConfig:
        max_steps = min(int(payload.get("max_steps", 4)), self.limits.max_steps)
        return TrainingConfig(
            base_model_id=str(payload.get("model_id", DEFAULT_MODEL_ID)),
            base_revision=str(payload.get("model_revision", DEFAULT_MODEL_COMMIT)),
            device="cpu",
            precision="fp32",
            lora_rank=4,
            lora_alpha=8,
            lora_dropout=0.0,
            target_modules=("q_proj", "v_proj"),
            learning_rate=float(payload.get("learning_rate", 3e-4)),
            max_steps=max_steps,
            batch_size=1,
            max_seq_length=min(int(payload.get("max_seq_length", 128)), self.limits.max_seq_length),
            cpu_threads=self.limits.cpu_threads,
            seed=int(payload.get("seed", 42)),
            wall_clock_seconds=self.limits.wall_clock_seconds,
        )

    def _run_inner_adapt(
        self, job_id: str, tenant: str, actor: str, payload: dict[str, Any]
    ) -> dict[str, Any]:
        if self.store.is_cancel_requested(job_id):
            raise RuntimeError("Job cancelled before execution")
        base_cfg = self._base_config(payload)
        max_candidates = min(int(payload.get("max_candidates", 2)), self.limits.max_candidates)
        snapshot_dir = Path(str(payload.get("snapshot_dir", self.default_snapshot_dir)))
        run_dir = self.work_root / tenant / job_id
        report = run_inner_adaptation_episode(
            dataset_root=Path(str(payload["dataset_root"])),
            dataset_name=str(payload.get("dataset_name", "depot-bulletins-v1")),
            split=str(payload.get("split", "train")),
            source_id=str(payload["source_id"]),
            snapshot_dir=snapshot_dir,
            work_dir=run_dir,
            model_id=base_cfg.base_model_id,
            model_revision=base_cfg.base_revision,
            expected_safetensors_sha256=payload.get(
                "expected_safetensors_sha256", DEFAULT_SAFETENSORS_SHA256
            ),
            base_training_config=base_cfg,
            proposal_budget=ProposalBudget(
                max_candidates=max_candidates,
                max_attempts_per_candidate=2,
                max_new_tokens=180,
            ),
            seed=base_cfg.seed,
        )
        for prop in report.proposals:
            self.store.record_self_edit(prop, tenant=tenant)
        self.store.record_evaluation(report.baseline_eval, tenant=tenant)
        registered_ids: list[str] = []
        for cand, ev, rew in zip(report.candidates, report.candidate_evals, report.rewards):
            self.store.record_evaluation(ev, tenant=tenant)
            self.store.register_artifact(
                cand,
                tenant=tenant,
                dataset_version=report.dataset_version,
                policy_id=report.policy_version,
                metrics={
                    "baseline_accuracy": report.baseline_eval.accuracy,
                    "candidate_accuracy": ev.accuracy,
                    "total_reward": rew.total_reward,
                    "gate_failures": list(rew.gate_failures),
                },
                hardware=report.hardware,
                actor=actor,
                gates_passed=rew.gates_passed,
                initial_state="awaiting_approval" if rew.gates_passed else "rejected",
            )
            registered_ids.append(cand.candidate_id)

        return {
            "run_id": report.run_id,
            "baseline_eval_id": report.baseline_eval.eval_id,
            "baseline_accuracy": report.baseline_eval.accuracy,
            "candidate_ids": registered_ids,
            "proposal_ids": [p.proposal_id for p in report.proposals],
            "num_failed_proposals": len(report.failed_attempts),
            "elapsed_seconds": report.elapsed_seconds,
            "report_path": (run_dir / "run_report.json").as_posix(),
        }

    def _run_candidate_trials(
        self, job_id: str, tenant: str, actor: str, payload: dict[str, Any]
    ) -> dict[str, Any]:
        if self.store.is_cancel_requested(job_id):
            raise RuntimeError("Job cancelled before execution")
        base_cfg = self._base_config(payload)
        manifest = build_manifest_from_split_dirs(
            Path(str(payload["dataset_root"])),
            name=str(payload.get("dataset_name", "depot-bulletins-v1")),
        )
        source_id = str(payload["source_id"])
        split = str(payload.get("split", "reward"))
        if split == "final":
            raise ValueError("Candidate trials cannot run against the final held-out split")
        ctx = next(
            (c for c in load_context_split(manifest, split) if c.source_id == source_id), None
        )
        if ctx is None:
            raise ValueError(f"source_id {source_id!r} not found in split {split!r}")
        qa = load_qa_split(manifest, split, purpose="reward" if split == "reward" else "evaluation")
        run_dir = self.work_root / tenant / job_id
        batch = run_candidate_trials(
            context=ctx,
            reward_qa=qa,
            snapshot_dir=Path(str(payload.get("snapshot_dir", self.default_snapshot_dir))),
            work_dir=run_dir,
            base_config=base_cfg,
            proposal_budget=ProposalBudget(
                max_candidates=min(
                    int(payload.get("max_candidates", 2)), self.limits.max_candidates
                ),
                max_attempts_per_candidate=2,
                max_new_tokens=180,
            ),
            seed=base_cfg.seed,
        )
        for trial in batch.trials:
            self.store.record_self_edit(trial.proposal, tenant=tenant)
            self.store.record_evaluation(trial.baseline_eval, tenant=tenant)
            self.store.record_evaluation(trial.candidate_eval, tenant=tenant)
            self.store.register_artifact(
                trial.artifact,
                tenant=tenant,
                dataset_version=manifest.dataset_version,
                policy_id=batch.policy_version,
                metrics={
                    "baseline_accuracy": trial.baseline_eval.accuracy,
                    "candidate_accuracy": trial.candidate_eval.accuracy,
                    "total_reward": trial.reward.total_reward,
                    "gate_failures": list(trial.reward.gate_failures),
                },
                actor=actor,
                gates_passed=trial.reward.gates_passed,
                initial_state="awaiting_approval" if trial.reward.gates_passed else "rejected",
            )
        return {
            "context_id": batch.context_id,
            "policy_version": batch.policy_version,
            "trial_count": len(batch.trials),
            "candidate_ids": [t.artifact.candidate_id for t in batch.trials],
            "rewards": [t.reward.total_reward for t in batch.trials],
            "report_path": (run_dir / "trials.json").as_posix(),
        }

    def _run_outer_loop(
        self, job_id: str, tenant: str, actor: str, payload: dict[str, Any]
    ) -> dict[str, Any]:
        if self.store.is_cancel_requested(job_id):
            raise RuntimeError("Job cancelled before execution")
        base_cfg = self._base_config(payload)
        pol_cfg = TrainingConfig(
            base_model_id=base_cfg.base_model_id,
            base_revision=base_cfg.base_revision,
            device="cpu",
            precision="fp32",
            lora_rank=4,
            lora_alpha=8,
            lora_dropout=0.0,
            target_modules=("q_proj", "v_proj"),
            learning_rate=min(float(payload.get("policy_lr", 2e-4)), 1e-3),
            max_steps=min(int(payload.get("policy_steps", 3)), self.limits.max_steps),
            max_seq_length=min(int(payload.get("max_seq_length", 256)), self.limits.max_seq_length),
            cpu_threads=self.limits.cpu_threads,
            seed=base_cfg.seed,
            wall_clock_seconds=self.limits.wall_clock_seconds,
        )
        manifest = build_manifest_from_split_dirs(
            Path(str(payload["dataset_root"])),
            name=str(payload.get("dataset_name", "depot-bulletins-v1")),
        )
        source_id = str(payload["source_id"])
        ctx = next(
            (c for c in load_context_split(manifest, "reward") if c.source_id == source_id), None
        )
        if ctx is None:
            raise ValueError(f"source_id {source_id!r} not found in reward split")
        qa = load_qa_split(manifest, "reward", purpose="reward")
        snap = Path(str(payload.get("snapshot_dir", self.default_snapshot_dir)))
        run_dir = self.work_root / tenant / job_id
        batch = run_candidate_trials(
            context=ctx,
            reward_qa=qa,
            snapshot_dir=snap,
            work_dir=run_dir / "trials",
            base_config=base_cfg,
            proposal_budget=ProposalBudget(
                max_candidates=min(
                    int(payload.get("max_candidates", 2)), self.limits.max_candidates
                ),
                max_attempts_per_candidate=2,
                max_new_tokens=180,
            ),
            seed=base_cfg.seed,
        )
        for trial in batch.trials:
            self.store.record_self_edit(trial.proposal, tenant=tenant)
            self.store.record_evaluation(trial.baseline_eval, tenant=tenant)
            self.store.record_evaluation(trial.candidate_eval, tenant=tenant)
        selected = select_top_k_trajectories(
            batch.trials,
            k=1,
            require_gates=True,
            allow_best_unimproved=bool(payload.get("allow_best_unimproved", True)),
        )
        if not selected:
            return {
                "updated": False,
                "reason": "no_selected_trials",
                "trial_count": len(batch.trials),
            }
        round_idx = int(payload.get("round_index", 1))
        policy = train_policy_version(
            snapshot_dir=snap,
            selected_trials=selected,
            config=pol_cfg,
            round_index=round_idx,
            output_dir=run_dir / f"policy_r{round_idx}",
        )
        self.store.register_policy(policy, tenant=tenant)
        return {
            "updated": True,
            "policy_id": policy.policy_id,
            "round_index": policy.round_index,
            "mean_reward": policy.mean_reward,
            "selected_proposal_ids": list(policy.selected_proposal_ids),
            "adapter_sha256": policy.adapter_sha256,
        }

    def _run_sequential_adapt(
        self, job_id: str, tenant: str, actor: str, payload: dict[str, Any]
    ) -> dict[str, Any]:
        if self.store.is_cancel_requested(job_id):
            raise RuntimeError("Job cancelled before execution")
        base_cfg = self._base_config(payload)
        manifest = build_manifest_from_split_dirs(
            Path(str(payload["dataset_root"])),
            name=str(payload.get("dataset_name", "depot-bulletins-v1")),
        )
        split = str(payload.get("split", "train"))
        if split == "final":
            raise ValueError("Sequential worker runs cannot execute on final held-out split")
        task_order = [str(s) for s in payload.get("task_order", ["d01", "d02"])]
        use_replay = bool(payload.get("use_replay", True))
        ctxs = {c.source_id: c for c in load_context_split(manifest, split)}
        qa_all = load_qa_split(
            manifest, split, purpose="reward" if split == "reward" else "evaluation"
        )
        qa_by_src = {sid: tuple(q for q in qa_all if q.source_id == sid) for sid in task_order}
        snap = Path(str(payload.get("snapshot_dir", self.default_snapshot_dir)))
        run_dir = self.work_root / tenant / job_id

        base_p = LocalCausalLMProvider(snap, cpu_threads=base_cfg.cpu_threads)
        base_scores = {
            sid: evaluate_closed_book(
                base_p,
                qa_by_src[sid],
                subject_id="base",
                split=split,
                dataset_version=manifest.dataset_version,
            ).accuracy
            for sid in task_order
        }
        del base_p
        gc.collect()

        buf = ReplayBuffer(max_size=8, seed=base_cfg.seed)
        matrix: list[dict[str, float]] = []
        cand_ids: list[str] = []
        for sid in task_order:
            if self.store.is_cancel_requested(job_id):
                raise RuntimeError("Job cancelled during sequential run")
            c = ctxs[sid]
            exs = (
                TrainingExample(
                    prompt=f"What does the bulletin for {c.title} state?",
                    completion=c.text,
                    source_id=sid,
                    context_hash=c.content_hash,
                    kind="fact",
                ),
            )
            replay_exs, _ = buf.sample(2) if use_replay else ((), None)
            prop = SelfEditProposal(
                f"seq-{job_id}-{sid}", c.context_id, sid, c.content_hash, "seq-worker-v1", exs
            )
            art = train_lora_candidate(
                snap, prop, base_cfg, run_dir / f"step_{sid}", extra_examples=replay_exs
            )
            cand_ids.append(art.candidate_id)
            prov = LocalCausalLMProvider(
                snap, adapter_path=Path(art.adapter_path), cpu_threads=base_cfg.cpu_threads
            )
            row = {
                s: evaluate_closed_book(
                    prov,
                    qa_by_src[s],
                    subject_id=art.candidate_id,
                    split=split,
                    dataset_version=manifest.dataset_version,
                ).accuracy
                for s in task_order
            }
            del prov
            gc.collect()
            matrix.append(row)
            buf.add(exs, authorized=True)

        metrics = compute_continual_metrics(task_order, matrix, base_scores=base_scores)
        gate_ok, gate_failures = (
            check_stability_gate(
                {task_order[0]: matrix[0][task_order[0]]},
                {task_order[0]: matrix[-1][task_order[0]]},
            )
            if len(task_order) >= 2
            else (True, ())
        )
        mode = "with_replay" if use_replay else "no_replay"
        record = {
            "run_id": f"seq-{job_id}",
            "dataset_version": manifest.dataset_version,
            "mode": mode,
            "task_order": task_order,
            "base_scores": base_scores,
            "candidate_ids": cand_ids,
            "metrics": metrics.to_dict(),
            "stability_gate_ok": gate_ok,
            "stability_gate_failures": list(gate_failures),
        }
        (run_dir / "sequential_report.json").write_text(
            json.dumps(record, indent=2, sort_keys=True) + "\n", encoding="utf-8"
        )
        self.store.record_continual_run(
            run_id=str(record["run_id"]),
            dataset_version=manifest.dataset_version,
            task_order=task_order,
            mode=mode,
            metrics=metrics.to_dict(),
            payload=record,
            tenant=tenant,
        )
        return record
