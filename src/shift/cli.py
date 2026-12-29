"""Command-line entry point for the local and self-hosted Shift installation."""

from __future__ import annotations

import argparse
import json
import platform
import shutil
import stat
import sys
from pathlib import Path
from typing import Any

from .config import load_config


def _doctor(config_path: Path | None) -> dict[str, str | bool | int]:
    config = load_config(config_path)
    data_dir = config.data_dir.resolve()
    volume_path = data_dir
    while True:
        try:
            mode = volume_path.stat().st_mode
            break
        except FileNotFoundError:
            if volume_path.parent == volume_path:
                raise
            volume_path = volume_path.parent
    if not stat.S_ISDIR(mode):
        raise ValueError(f"Storage path is not a directory: {volume_path}")

    return {
        "python_version": platform.python_version(),
        "platform": platform.platform(),
        "data_dir": str(data_dir),
        "disk_free_bytes": shutil.disk_usage(volume_path).free,
        "offline": config.offline,
    }


def _emit(payload: dict[str, Any] | list[Any], as_json: bool, text: str) -> None:
    if as_json:
        print(json.dumps(payload, indent=2, sort_keys=True))
    else:
        print(text)


def _store_for(config_path: Path | None):
    from .registry import open_registry_store

    cfg = load_config(config_path)
    return cfg, open_registry_store(cfg.data_dir / "registry.sqlite")


def _cmd_init(args: argparse.Namespace) -> int:
    cfg, store = _store_for(args.config)
    (cfg.data_dir / "runs").mkdir(parents=True, exist_ok=True)
    token_info: dict[str, Any] = {}
    if args.create_admin_token:
        from .security import create_principal_token

        principal, token = create_principal_token(
            store,
            principal_id=args.admin_id,
            tenant=args.tenant,
            role="admin",
            display_name="Local Admin",
        )
        token_info = {
            "principal_id": principal.principal_id,
            "tenant": principal.tenant,
            "role": principal.role,
            "token": token,
        }
    out = {
        "data_dir": str(cfg.data_dir),
        "db_path": str(store.db_path),
        "schema_version": store.schema_version(),
        **({"admin": token_info} if token_info else {}),
    }
    msg = f"Initialized Shift workspace at {cfg.data_dir} (schema v{store.schema_version()})"
    if token_info:
        msg += f"\nAdmin token (save securely, shown once): {token_info['token']}"
    _emit(out, args.json, msg)
    return 0


def _cmd_dataset_validate(args: argparse.Namespace) -> int:
    from .datasets import build_manifest_from_split_dirs, save_manifest

    manifest = build_manifest_from_split_dirs(
        Path(args.root),
        name=args.name,
        license_name=args.license,
    )
    if args.output:
        save_manifest(manifest, Path(args.output))
    _emit(
        manifest.to_dict(),
        args.json,
        f"Dataset {manifest.dataset_version} valid ({sorted(manifest.splits.keys())})",
    )
    return 0


def _cmd_ingest(args: argparse.Namespace) -> int:
    from .datasets import build_manifest_from_split_dirs

    cfg, store = _store_for(args.config)
    manifest = build_manifest_from_split_dirs(
        Path(args.root),
        name=args.name,
        license_name=args.license,
    )
    rec = store.register_dataset(
        dataset_version=manifest.dataset_version,
        name=manifest.name,
        root_dir=manifest.root_dir,
        license_name=manifest.license,
        manifest=manifest.to_dict(),
        tenant=args.tenant,
        actor="cli",
    )
    _emit(rec, args.json, f"Ingested dataset {rec['dataset_version']}")
    return 0


def _cmd_models(args: argparse.Namespace) -> int:
    _, store = _store_for(args.config)
    if args.models_cmd == "register":
        rec = store.register_model(
            model_id=args.model_id,
            revision=args.revision,
            provider_kind=args.provider_kind,
            trainable=not args.inference_only,
            tenant=args.tenant,
            snapshot_path=args.snapshot_path,
            safetensors_sha256=args.sha256,
            license_name=args.license,
            actor="cli",
        )
        _emit(rec, args.json, f"Registered model {rec['model_id']}@{rec['revision']}")
        return 0
    items = store.list_models(tenant=args.tenant)
    _emit(
        {"items": items},
        args.json,
        "\n".join(
            f"{m['model_id']} ({m['provider_kind']}, trainable={m['trainable']})" for m in items
        )
        or "No models registered.",
    )
    return 0


def _cmd_adapt(args: argparse.Namespace) -> int:
    from .workers import JobWorker

    cfg, store = _store_for(args.config)
    worker = JobWorker(
        store,
        work_root=cfg.data_dir / "runs",
        default_snapshot_dir=Path(args.snapshot_dir),
    )
    job = worker.enqueue(
        job_type="inner_adapt",
        payload={
            "dataset_root": str(Path(args.dataset_root).resolve()),
            "dataset_name": args.dataset_name,
            "source_id": args.source_id,
            "split": args.split,
            "snapshot_dir": str(Path(args.snapshot_dir).resolve()),
            "max_steps": args.max_steps,
            "max_candidates": args.max_candidates,
            "seed": args.seed,
        },
        tenant=args.tenant,
        created_by="cli",
        run_async=False,
    )
    _emit(job, args.json, f"Job {job['job_id']} finished with status={job['status']}")
    return 0 if job["status"] == "succeeded" else 1


def _cmd_evaluate(args: argparse.Namespace) -> int:
    from .datasets import build_manifest_from_split_dirs, load_qa_split
    from .inference import LocalCausalLMProvider, evaluate_closed_book

    manifest = build_manifest_from_split_dirs(Path(args.dataset_root), name=args.dataset_name)
    qa = load_qa_split(manifest, args.split, purpose="evaluation")
    if args.source_id:
        qa = tuple(q for q in qa if q.source_id == args.source_id)
    adapter = Path(args.adapter_path) if args.adapter_path else None
    provider = LocalCausalLMProvider(Path(args.snapshot_dir), adapter_path=adapter, cpu_threads=4)
    ev = evaluate_closed_book(
        provider,
        qa,
        subject_id=args.adapter_path or "base",
        split=args.split,
        dataset_version=manifest.dataset_version,
        seed=args.seed,
    )
    if args.record:
        _, store = _store_for(args.config)
        store.record_evaluation(ev, tenant=args.tenant)
    _emit(
        ev.to_dict(),
        args.json,
        f"Closed-book {args.split}: {ev.num_correct}/{ev.num_total} ({ev.accuracy:.3f})",
    )
    return 0


def _cmd_jobs(args: argparse.Namespace) -> int:
    _, store = _store_for(args.config)
    if args.jobs_cmd == "cancel":
        job = store.request_job_cancel(args.job_id, tenant=args.tenant, actor="cli")
        _emit(job, args.json, f"Cancel requested for {job['job_id']} (status={job['status']})")
        return 0
    items = store.list_jobs(tenant=args.tenant)
    _emit(
        {"items": items},
        args.json,
        "\n".join(f"{j['job_id']} {j['job_type']} {j['status']}" for j in items) or "No jobs.",
    )
    return 0


def _cmd_status(args: argparse.Namespace) -> int:
    _, store = _store_for(args.config)
    active = store.get_active_deployment(tenant=args.tenant, slot=args.slot)
    out = {
        "tenant": args.tenant,
        "slot": args.slot,
        "schema_version": store.schema_version(),
        "models": len(store.list_models(tenant=args.tenant)),
        "datasets": len(store.list_datasets(tenant=args.tenant)),
        "artifacts": len(store.list_artifacts(tenant=args.tenant)),
        "jobs": len(store.list_jobs(tenant=args.tenant)),
        "active_deployment": active,
    }
    _emit(out, args.json, json.dumps(out, indent=2))
    return 0


def _cmd_deploy(args: argparse.Namespace) -> int:
    _, store = _store_for(args.config)
    dep = store.deploy_artifact(
        args.candidate_id,
        tenant=args.tenant,
        slot=args.slot,
        actor=args.actor,
        reason=args.reason,
    )
    _emit(dep, args.json, f"Deployed {dep['candidate_id']} to {args.tenant}:{args.slot}")
    return 0


def _cmd_rollback(args: argparse.Namespace) -> int:
    _, store = _store_for(args.config)
    dep = store.rollback_deployment(
        tenant=args.tenant,
        slot=args.slot,
        target_candidate_id=args.target,
        actor=args.actor,
        reason=args.reason,
    )
    _emit(dep, args.json, f"Rolled back {args.tenant}:{args.slot} to {dep['candidate_id']}")
    return 0


def _cmd_approve(args: argparse.Namespace) -> int:
    _, store = _store_for(args.config)
    art = store.transition_artifact(
        args.candidate_id,
        "approved",
        tenant=args.tenant,
        actor=args.actor,
        reason=args.reason,
    )
    _emit(art, args.json, f"Approved {art['candidate_id']}")
    return 0


def _cmd_serve(args: argparse.Namespace) -> int:
    import uvicorn  # type: ignore[import-not-found]

    from .api import create_app
    from .workers import JobWorker

    cfg, store = _store_for(args.config)
    worker = JobWorker(
        store,
        work_root=cfg.data_dir / "runs",
        default_snapshot_dir=Path(args.snapshot_dir),
        inline_execution=not args.external_worker,
    )
    allowed = tuple(Path(p).resolve() for p in args.allow_root) if args.allow_root else ()
    app = create_app(
        store,
        worker,
        allowed_data_roots=allowed,
        allow_session_ttt=not args.disable_session_ttt,
        single_slot_mode=args.single_slot_mode,
        max_cached_adapters=args.max_cached_adapters,
    )
    uvicorn.run(app, host=args.host, port=args.port)
    return 0


def _cmd_worker(args: argparse.Namespace) -> int:
    from .workers import JobWorker

    cfg, store = _store_for(args.config)
    worker = JobWorker(
        store,
        work_root=cfg.data_dir / "runs",
        default_snapshot_dir=Path(args.snapshot_dir),
        inline_execution=False,
        lease_seconds=args.lease_seconds,
        worker_id=args.worker_id,
    )
    if args.once:
        job = worker.run_once()
        out = {"worker_id": worker.worker_id, "claimed": bool(job), "job": job}
        _emit(out, args.json, json.dumps(out, indent=2) if job else "No queued jobs.")
        return 0
    processed = worker.serve_forever(
        poll_interval=args.poll_interval,
        max_jobs=args.max_jobs,
    )
    out = {"worker_id": worker.worker_id, "processed": processed}
    _emit(out, args.json, f"Worker {worker.worker_id} processed {processed} job(s)")
    return 0


def _cmd_benchmark(args: argparse.Namespace) -> int:
    from .datasets import build_manifest_from_split_dirs, load_context_split, load_qa_split
    from .inference import LocalCausalLMProvider, evaluate_closed_book
    from .knowledge import LexicalRetriever, evaluate_rag_baseline

    manifest = build_manifest_from_split_dirs(Path(args.dataset_root), name=args.dataset_name)
    ctxs = load_context_split(manifest, args.split)
    qa = load_qa_split(manifest, args.split, purpose="evaluation")
    prov = LocalCausalLMProvider(Path(args.snapshot_dir), cpu_threads=4)
    base = evaluate_closed_book(
        prov, qa, subject_id="base", split=args.split, dataset_version=manifest.dataset_version
    )
    rag = evaluate_rag_baseline(
        prov,
        LexicalRetriever(ctxs),
        qa,
        subject_id="base+lexical-rag",
        split=args.split,
        dataset_version=manifest.dataset_version,
    )
    out = {"base_closed_book": base.to_dict(), "rag_enabled": rag.to_dict()}
    _emit(
        out,
        args.json,
        f"base={base.num_correct}/{base.num_total} rag={rag.num_correct}/{rag.num_total}",
    )
    return 0


def _add_common(p: argparse.ArgumentParser) -> None:
    p.add_argument("--config", type=Path, help="Configuration file to inspect")
    p.add_argument("--json", action="store_true", help="Print machine-readable output")


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(prog="shift")
    commands = parser.add_subparsers(dest="command", required=True)

    doctor = commands.add_parser("doctor", help="Inspect the local runtime and storage")
    _add_common(doctor)

    init_p = commands.add_parser("init", help="Initialize local SQLite registry and directories")
    _add_common(init_p)
    init_p.add_argument("--create-admin-token", action="store_true")
    init_p.add_argument("--admin-id", default="local-admin")
    init_p.add_argument("--tenant", default="default")

    ds_p = commands.add_parser("dataset", help="Dataset operations")
    ds_sub = ds_p.add_subparsers(dest="dataset_cmd", required=True)
    ds_val = ds_sub.add_parser("validate", help="Validate dataset manifest and split isolation")
    ds_val.add_argument("root")
    ds_val.add_argument("--name", default="dataset")
    ds_val.add_argument("--license", default="MIT")
    ds_val.add_argument("--output")
    ds_val.add_argument("--json", action="store_true")

    ing_p = commands.add_parser("ingest", help="Validate and register a split dataset")
    _add_common(ing_p)
    ing_p.add_argument("root")
    ing_p.add_argument("--name", default="dataset")
    ing_p.add_argument("--license", default="MIT")
    ing_p.add_argument("--tenant", default="default")

    m_p = commands.add_parser("models", help="Model registry operations")
    m_sub = m_p.add_subparsers(dest="models_cmd", required=True)
    m_reg = m_sub.add_parser("register", help="Register a model")
    _add_common(m_reg)
    m_reg.add_argument("model_id")
    m_reg.add_argument("--revision", required=True)
    m_reg.add_argument("--provider-kind", default="local_causal_lm")
    m_reg.add_argument("--inference-only", action="store_true")
    m_reg.add_argument("--snapshot-path")
    m_reg.add_argument("--sha256")
    m_reg.add_argument("--license", default="Apache-2.0")
    m_reg.add_argument("--tenant", default="default")
    m_list = m_sub.add_parser("list", help="List registered models")
    _add_common(m_list)
    m_list.add_argument("--tenant", default="default")

    ad_p = commands.add_parser("adapt", help="Run an isolated inner adaptation job")
    _add_common(ad_p)
    ad_p.add_argument("--dataset-root", required=True)
    ad_p.add_argument("--dataset-name", default="depot-bulletins-v1")
    ad_p.add_argument("--source-id", required=True)
    ad_p.add_argument("--split", choices=["train", "reward"], default="train")
    ad_p.add_argument("--snapshot-dir", default="models/SmolLM2-135M-Instruct")
    ad_p.add_argument("--max-steps", type=int, default=4)
    ad_p.add_argument("--max-candidates", type=int, default=1)
    ad_p.add_argument("--seed", type=int, default=42)
    ad_p.add_argument("--tenant", default="default")

    ev_p = commands.add_parser("evaluate", help="Run closed-book evaluation on a split")
    _add_common(ev_p)
    ev_p.add_argument("--dataset-root", required=True)
    ev_p.add_argument("--dataset-name", default="depot-bulletins-v1")
    ev_p.add_argument("--split", choices=["train", "reward", "final"], default="reward")
    ev_p.add_argument("--source-id")
    ev_p.add_argument("--snapshot-dir", default="models/SmolLM2-135M-Instruct")
    ev_p.add_argument("--adapter-path")
    ev_p.add_argument("--seed", type=int, default=42)
    ev_p.add_argument("--record", action="store_true")
    ev_p.add_argument("--tenant", default="default")

    j_p = commands.add_parser("jobs", help="Inspect or cancel jobs")
    j_sub = j_p.add_subparsers(dest="jobs_cmd", required=True)
    j_list = j_sub.add_parser("list", help="List jobs")
    _add_common(j_list)
    j_list.add_argument("--tenant", default="default")
    j_cancel = j_sub.add_parser("cancel", help="Cancel a job")
    _add_common(j_cancel)
    j_cancel.add_argument("job_id")
    j_cancel.add_argument("--tenant", default="default")

    st_p = commands.add_parser("status", help="Show registry and active deployment status")
    _add_common(st_p)
    st_p.add_argument("--tenant", default="default")
    st_p.add_argument("--slot", default="default")

    ap_p = commands.add_parser("approve", help="Approve a gate-passing verified candidate")
    _add_common(ap_p)
    ap_p.add_argument("candidate_id")
    ap_p.add_argument("--tenant", default="default")
    ap_p.add_argument("--actor", default="cli-reviewer")
    ap_p.add_argument("--reason", default="")

    dp_p = commands.add_parser("deploy", help="Promote an approved artifact")
    _add_common(dp_p)
    dp_p.add_argument("candidate_id")
    dp_p.add_argument("--tenant", default="default")
    dp_p.add_argument("--slot", default="default")
    dp_p.add_argument("--actor", default="cli-deployer")
    dp_p.add_argument("--reason", default="")

    rb_p = commands.add_parser("rollback", help="Roll back an active deployment slot")
    _add_common(rb_p)
    rb_p.add_argument("--tenant", default="default")
    rb_p.add_argument("--slot", default="default")
    rb_p.add_argument("--target")
    rb_p.add_argument("--actor", default="cli-deployer")
    rb_p.add_argument("--reason", default="rollback")

    srv_p = commands.add_parser("serve", help="Run the FastAPI service and admin dashboard")
    _add_common(srv_p)
    srv_p.add_argument("--host", default="127.0.0.1")
    srv_p.add_argument("--port", type=int, default=8000)
    srv_p.add_argument("--snapshot-dir", default="models/SmolLM2-135M-Instruct")
    srv_p.add_argument("--allow-root", action="append", default=[])
    srv_p.add_argument("--external-worker", action="store_true")
    srv_p.add_argument("--disable-session-ttt", action="store_true")
    srv_p.add_argument("--single-slot-mode", action="store_true")
    srv_p.add_argument("--max-cached-adapters", type=int, default=4)

    wk_p = commands.add_parser("worker", help="Run standalone distributed lease-claiming worker")
    _add_common(wk_p)
    wk_p.add_argument("--snapshot-dir", default="models/SmolLM2-135M-Instruct")
    wk_p.add_argument("--worker-id")
    wk_p.add_argument("--lease-seconds", type=int, default=120)
    wk_p.add_argument("--poll-interval", type=float, default=0.5)
    wk_p.add_argument("--once", action="store_true")
    wk_p.add_argument("--max-jobs", type=int)

    bm_p = commands.add_parser("benchmark", help="Compare closed-book base vs lexical RAG")
    _add_common(bm_p)
    bm_p.add_argument("--dataset-root", required=True)
    bm_p.add_argument("--dataset-name", default="depot-bulletins-v1")
    bm_p.add_argument("--split", choices=["train", "reward", "final"], default="reward")
    bm_p.add_argument("--snapshot-dir", default="models/SmolLM2-135M-Instruct")

    args = parser.parse_args(argv)
    try:
        if args.command == "doctor":
            report = _doctor(args.config)
            if args.json:
                print(json.dumps(report))
            else:
                print(f"Python {report['python_version']} on {report['platform']}")
                print(f"Data directory: {report['data_dir']}")
                print(f"Free disk space: {report['disk_free_bytes']} bytes")
                print(f"Offline mode: {report['offline']}")
            return 0
        dispatch = {
            "init": _cmd_init,
            "dataset": _cmd_dataset_validate,
            "ingest": _cmd_ingest,
            "models": _cmd_models,
            "adapt": _cmd_adapt,
            "evaluate": _cmd_evaluate,
            "jobs": _cmd_jobs,
            "status": _cmd_status,
            "approve": _cmd_approve,
            "deploy": _cmd_deploy,
            "rollback": _cmd_rollback,
            "serve": _cmd_serve,
            "worker": _cmd_worker,
            "benchmark": _cmd_benchmark,
        }
        return dispatch[args.command](args)
    except Exception as exc:
        if getattr(args, "json", False):
            print(json.dumps({"error": str(exc)}))
        else:
            print(f"shift {args.command}: {exc}", file=sys.stderr)
        return 1
