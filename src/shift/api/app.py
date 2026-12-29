"""FastAPI REST API enforcing RBAC, tenant isolation, audit logging, and real jobs."""

import json
import time
import uuid
from pathlib import Path
from typing import Any

from shift.continual_learning import AdaptationDecisionPolicy, decide_adaptation
from shift.core.contracts import Provenance, SourceRecord, sha256_text
from shift.datasets import DatasetError, build_manifest_from_split_dirs
from shift.deployment import (
    HybridRouter,
    SessionAdapterManager,
    SessionTTTConfig,
    SessionTTTError,
)
from shift.inference import ProviderError, WarmMultiLoRACache, probe_hardware
from shift.ingestion import (
    AuthenticatedHttpConnector,
    DirectoryConnector,
    HtmlConnector,
    IngestionError,
    JsonlConnector,
    PdfConnector,
    PostgresConnector,
    TextConnector,
    ingest_records,
)
from shift.registry import (
    RegistryError,
    StateTransitionError,
    TamperedArtifactError,
)
from shift.security import (
    AuthorizationError,
    OIDCConfig,
    Principal,
    RateLimitExceeded,
    SlidingWindowRateLimiter,
    TenantIsolationError,
    authenticate_token,
    create_principal_token,
    redact_secrets,
    require_permission,
    require_tenant_access,
    revoke_principal,
    verify_oidc_jwt,
)
from shift.workers import JobWorker

DASHBOARD_PATH = Path(__file__).with_name("dashboard.html")


def create_app(
    store: Any,
    worker: JobWorker,
    *,
    allowed_data_roots: tuple[Path, ...] | None = None,
    allow_network_connectors: bool = False,
    allow_session_ttt: bool = True,
    single_slot_mode: bool = False,
    max_cached_adapters: int = 4,
    serving_cache: Any = None,
    session_manager: SessionAdapterManager | None = None,
    oidc_config: OIDCConfig | None = None,
    rate_limit_per_minute: int = 120,
) -> Any:
    """Create a configured FastAPI application bound to the registry store and worker."""
    try:
        from fastapi import (  # type: ignore[import-not-found]
            Depends,
            FastAPI,
            Header,
            HTTPException,
            Query,
        )
        from fastapi.responses import (  # type: ignore[import-not-found]
            HTMLResponse,
            PlainTextResponse,
            StreamingResponse,
        )
        from pydantic import BaseModel, Field  # type: ignore[import-not-found]
    except ImportError as exc:
        raise RuntimeError("API dependencies missing. Install with `uv sync --extra api`.") from exc

    cache = serving_cache or WarmMultiLoRACache(
        worker.default_snapshot_dir,
        max_adapters=max_cached_adapters,
        cpu_threads=worker.limits.cpu_threads,
    )
    router = HybridRouter(store)
    sessions = session_manager or SessionAdapterManager(
        store,
        session_root=worker.work_root / "sessions",
        candidate_export_root=worker.work_root / "graduated",
        snapshot_dir=worker.default_snapshot_dir,
        config=SessionTTTConfig(enabled=allow_session_ttt, cpu_threads=worker.limits.cpu_threads),
    )
    api_limiter = SlidingWindowRateLimiter(max_requests=rate_limit_per_minute, window_seconds=60.0)

    roots = tuple(p.expanduser().resolve() for p in (allowed_data_roots or ()))

    def _check_allowed_root(path_str: str) -> Path:
        candidate = Path(path_str).expanduser().resolve()
        if roots:
            allowed = False
            for r in roots:
                try:
                    candidate.relative_to(r)
                    allowed = True
                    break
                except ValueError:
                    continue
            if not allowed:
                raise HTTPException(
                    status_code=403,
                    detail="Requested data path is outside configured allowed_data_roots",
                )
        return candidate

    def get_principal(authorization: str | None = Header(default=None)) -> Principal:
        if authorization and oidc_config is not None:
            raw = authorization.strip()
            if raw.lower().startswith("bearer "):
                raw = raw[7:].strip()
            if raw.count(".") == 2:
                try:
                    claims = verify_oidc_jwt(raw, oidc_config)
                    role = str(claims.get("role", oidc_config.default_role))
                    tenant = str(claims.get("tenant", oidc_config.default_tenant))
                    sub = str(claims["sub"])
                    return Principal(
                        principal_id=sub,
                        tenant=tenant,
                        role=role,
                        display_name=str(claims.get("name", sub)),
                    )
                except ValueError as exc:
                    raise HTTPException(status_code=401, detail=str(exc)) from exc
        try:
            return authenticate_token(store, authorization)
        except AuthorizationError as exc:
            raise HTTPException(status_code=401, detail=str(exc)) from exc

    def _check_rate_limit(key: str) -> None:
        try:
            api_limiter.check(key)
        except RateLimitExceeded as exc:
            raise HTTPException(
                status_code=429,
                detail=str(exc),
                headers={"Retry-After": str(exc.retry_after_seconds)},
            ) from exc

    def _require(p: Principal, perm: str, rtype: str = "api", rid: str = "*") -> None:
        try:
            require_permission(p, perm, store=store, resource_type=rtype, resource_id=rid)
        except AuthorizationError as exc:
            raise HTTPException(status_code=403, detail=str(exc)) from exc

    def _require_tenant(p: Principal, tenant: str, rtype: str, rid: str) -> None:
        try:
            require_tenant_access(p, tenant, store=store, resource_type=rtype, resource_id=rid)
        except TenantIsolationError as exc:
            raise HTTPException(status_code=403, detail=str(exc)) from exc

    class ModelRegisterBody(BaseModel):
        model_id: str = Field(min_length=1, max_length=200)
        revision: str = Field(min_length=1, max_length=120)
        provider_kind: str = "local_causal_lm"
        trainable: bool = True
        snapshot_path: str | None = None
        safetensors_sha256: str | None = None
        license: str = "unspecified"
        metadata: dict[str, Any] = Field(default_factory=dict)

    class DatasetIngestBody(BaseModel):
        name: str = Field(min_length=1, max_length=120)
        root_dir: str = Field(min_length=1, max_length=500)
        license: str = "MIT"

    class AdaptJobBody(BaseModel):
        dataset_root: str = Field(min_length=1, max_length=500)
        dataset_name: str = "depot-bulletins-v1"
        source_id: str = Field(min_length=1, max_length=120)
        split: str = Field(default="train", pattern="^(train|reward)$")
        max_steps: int = Field(default=4, ge=1, le=8)
        max_candidates: int = Field(default=1, ge=1, le=2)
        learning_rate: float = Field(default=3e-4, ge=1e-5, le=1e-3)
        max_seq_length: int = Field(default=128, ge=64, le=256)
        seed: int = 42
        idempotency_key: str | None = None

    class OuterLoopBody(BaseModel):
        dataset_root: str = Field(min_length=1, max_length=500)
        dataset_name: str = "depot-bulletins-v1"
        source_id: str = Field(min_length=1, max_length=120)
        round_index: int = Field(default=1, ge=1, le=100)
        max_steps: int = Field(default=4, ge=1, le=8)
        policy_steps: int = Field(default=3, ge=1, le=8)
        max_candidates: int = Field(default=2, ge=1, le=2)
        allow_best_unimproved: bool = True
        seed: int = 42
        idempotency_key: str | None = None

    class SequentialJobBody(BaseModel):
        dataset_root: str = Field(min_length=1, max_length=500)
        dataset_name: str = "depot-bulletins-v1"
        split: str = Field(default="train", pattern="^(train|reward)$")
        task_order: list[str] = Field(
            default_factory=lambda: ["d01", "d02"], min_length=2, max_length=6
        )
        use_replay: bool = True
        max_steps: int = Field(default=4, ge=1, le=8)
        seed: int = 42
        idempotency_key: str | None = None

    class ReasonBody(BaseModel):
        reason: str = ""

    class PromoteBody(BaseModel):
        candidate_id: str = Field(min_length=1)
        slot: str = Field(default="default", min_length=1, max_length=64)
        reason: str = ""

    class RollbackBody(BaseModel):
        slot: str = Field(default="default", min_length=1, max_length=64)
        target_candidate_id: str | None = None
        reason: str = "rollback"

    class FeedbackBody(BaseModel):
        source_id: str = Field(min_length=1, max_length=120)
        title: str = Field(default="", max_length=200)
        text: str = Field(min_length=1, max_length=5000)
        authorized: bool = False

    class FeedbackReviewBody(BaseModel):
        status: str = Field(pattern="^(approved|rejected)$")
        note: str = ""

    class ConnectorRegisterBody(BaseModel):
        connector_type: str = Field(
            pattern="^(text|jsonl|html|pdf|directory|http_rest|postgresql)$"
        )
        name: str = Field(min_length=1, max_length=120)
        config: dict[str, Any] = Field(default_factory=dict)

    class DecisionCheckBody(BaseModel):
        source_id: str = Field(min_length=1, max_length=120)
        title: str = ""
        text: str = Field(min_length=1, max_length=10000)
        authorized: bool = True
        quality_score: float = Field(default=0.85, ge=0.0, le=1.0)
        known_hashes: list[str] = Field(default_factory=list)
        known_by_source: dict[str, str] = Field(default_factory=dict)
        ephemeral: bool = False
        trigger: str = Field(default="manual", pattern="^(manual|scheduled|feedback)$")

    class LearningPolicyBody(BaseModel):
        min_quality_score: float = Field(default=0.4, ge=0.0, le=1.0)
        min_records_for_adaptation: int = Field(default=1, ge=1, le=1000)
        max_records_per_cycle: int = Field(default=20, ge=1, le=500)
        max_estimated_seconds: float = Field(default=600.0, ge=1.0, le=86400.0)
        trigger_mode: str = Field(default="manual", pattern="^(manual|scheduled|feedback)$")
        allow_scheduled_triggers: bool = False
        allow_feedback_triggers: bool = False
        require_human_approval: bool = True
        prefer_retrieval_for_ephemeral: bool = True

    class ChatMessage(BaseModel):
        role: str = Field(pattern="^(system|user|assistant)$")
        content: str = Field(min_length=1, max_length=4000)

    class ChatCompletionBody(BaseModel):
        model: str = "active"
        messages: list[ChatMessage] = Field(min_length=1, max_length=20)
        max_tokens: int = Field(default=48, ge=1, le=256)
        temperature: float = Field(default=0.0, ge=0.0, le=1.5)
        slot: str = "default"
        stream: bool = False
        session_id: str | None = None
        domain: str | None = None
        compose_domains: list[str] = Field(default_factory=list)
        ephemeral: bool = False
        context: str | None = None

    class DomainRouteBody(BaseModel):
        candidate_id: str = Field(min_length=1)
        description: str = ""
        keywords: list[str] = Field(default_factory=list)
        composition_allowlist: list[str] = Field(default_factory=list)
        canary_candidate_id: str | None = None
        canary_traffic_pct: int = Field(default=0, ge=0, le=100)
        shadow_candidate_id: str | None = None
        enabled: bool = True

    class RoutePreviewBody(BaseModel):
        query: str = Field(min_length=1, max_length=2000)
        domain: str | None = None
        compose_domains: list[str] = Field(default_factory=list)
        session_id: str | None = None
        ephemeral: bool = False
        routing_key: str = ""

    class CanaryObserveBody(BaseModel):
        slot_role: str = Field(pattern="^(primary|canary|shadow)$")
        candidate_id: str = Field(min_length=1)
        latency_ms: float = Field(ge=0.0)
        error: bool = False
        score: float | None = None

    class SessionAdaptBody(BaseModel):
        text: str = Field(min_length=1, max_length=8000)
        prompt: str | None = None
        completion: str | None = None
        steps: int = Field(default=2, ge=1, le=8)
        learning_rate: float = Field(default=3e-4, gt=0.0, le=1e-3)
        ttl_seconds: int | None = Field(default=None, ge=1, le=7200)
        authorized: bool = False

    class TokenIssueBody(BaseModel):
        principal_id: str = Field(min_length=1, max_length=120)
        tenant: str | None = None
        role: str = Field(pattern="^(viewer|ingestor|trainer|reviewer|deployer|admin)$")
        display_name: str = Field(default="", max_length=120)
        expires_in_seconds: int | None = Field(default=None, ge=1, le=31_536_000)

    class TokenRevokeBody(BaseModel):
        principal_id: str = Field(min_length=1, max_length=120)

    app = FastAPI(
        title="Shift Continual Learning API",
        version="0.2.0",
        description="Controlled, auditable continual learning platform grounded in SEAL.",
    )

    @app.get("/health")
    def health() -> dict[str, Any]:
        hw = probe_hardware()
        return {
            "status": "ok",
            "schema_version": store.schema_version(),
            "device": hw.selected_device,
            "python_version": hw.python_version,
        }

    @app.get("/metrics", response_class=PlainTextResponse)
    def metrics(p: Principal = Depends(get_principal)) -> str:
        """Prometheus exposition format over real persisted registry counts."""
        _require(p, "read", "metrics")
        jobs = store.list_jobs(tenant=p.tenant, limit=500)
        artifacts = store.list_artifacts(tenant=p.tenant, limit=500)
        evals = store.list_evaluations(tenant=p.tenant, limit=500)
        policies = store.list_policies(tenant=p.tenant, limit=200)
        connectors = store.list_connectors(tenant=p.tenant, limit=200)
        active = store.get_active_deployment(tenant=p.tenant, slot="default")
        inf = store.get_inference_metrics_summary(tenant=p.tenant)
        cstats = cache.stats()
        active_sessions = store.list_session_adapters(tenant=p.tenant)
        by_job_status: dict[str, int] = {}
        for j in jobs:
            by_job_status[j["status"]] = by_job_status.get(j["status"], 0) + 1
        by_art_state: dict[str, int] = {}
        for a in artifacts:
            by_art_state[a["state"]] = by_art_state.get(a["state"], 0) + 1
        lines = [
            "# HELP shift_artifacts_total Persisted candidate artifacts by state.",
            "# TYPE shift_artifacts_total gauge",
            *[
                f'shift_artifacts_total{{tenant="{p.tenant}",state="{k}"}} {v}'
                for k, v in sorted(by_art_state.items())
            ],
            "# HELP shift_jobs_total Persisted jobs by status.",
            "# TYPE shift_jobs_total gauge",
            *[
                f'shift_jobs_total{{tenant="{p.tenant}",status="{k}"}} {v}'
                for k, v in sorted(by_job_status.items())
            ],
            "# HELP shift_evaluations_total Persisted evaluations count.",
            "# TYPE shift_evaluations_total gauge",
            f'shift_evaluations_total{{tenant="{p.tenant}"}} {len(evals)}',
            "# HELP shift_policies_total Persisted outer policy versions count.",
            "# TYPE shift_policies_total gauge",
            f'shift_policies_total{{tenant="{p.tenant}"}} {len(policies)}',
            "# HELP shift_connectors_total Registered data connectors count.",
            "# TYPE shift_connectors_total gauge",
            f'shift_connectors_total{{tenant="{p.tenant}"}} {len(connectors)}',
            "# HELP shift_active_deployment Whether default deployment slot has an active adapter.",
            "# TYPE shift_active_deployment gauge",
            f'shift_active_deployment{{tenant="{p.tenant}",slot="default"}} {1 if active else 0}',
            "# HELP shift_inference_requests_total SQL-backed serving request count.",
            "# TYPE shift_inference_requests_total counter",
            f'shift_inference_requests_total{{tenant="{p.tenant}"}} {inf["requests_total"]}',
            "# HELP shift_inference_streamed_requests_total SQL-backed SSE streaming requests.",
            "# TYPE shift_inference_streamed_requests_total counter",
            f'shift_inference_streamed_requests_total{{tenant="{p.tenant}"}} {inf["streamed_requests_total"]}',
            "# HELP shift_inference_completion_tokens_total Total completion tokens served.",
            "# TYPE shift_inference_completion_tokens_total counter",
            f'shift_inference_completion_tokens_total{{tenant="{p.tenant}"}} {inf["completion_tokens_total"]}',
            "# HELP shift_inference_latency_ms_avg Mean serving latency in milliseconds.",
            "# TYPE shift_inference_latency_ms_avg gauge",
            f'shift_inference_latency_ms_avg{{tenant="{p.tenant}"}} {inf["latency_ms_avg"]}',
            "# HELP shift_inference_latency_ms_sum Cumulative serving latency in milliseconds.",
            "# TYPE shift_inference_latency_ms_sum counter",
            f'shift_inference_latency_ms_sum{{tenant="{p.tenant}"}} {inf["latency_ms_sum"]}',
            "# HELP shift_inference_tokens_per_second Aggregate completion token throughput.",
            "# TYPE shift_inference_tokens_per_second gauge",
            f'shift_inference_tokens_per_second{{tenant="{p.tenant}"}} {inf["tokens_per_second"]}',
            "# HELP shift_base_model_loads_total Number of base model disk loads.",
            "# TYPE shift_base_model_loads_total counter",
            f"shift_base_model_loads_total {cstats.base_model_loads}",
            "# HELP shift_lora_cache_hits_total Warm multi-LoRA cache hits.",
            "# TYPE shift_lora_cache_hits_total counter",
            f"shift_lora_cache_hits_total {cstats.adapter_cache_hits}",
            "# HELP shift_lora_cache_misses_total Warm multi-LoRA cache misses.",
            "# TYPE shift_lora_cache_misses_total counter",
            f"shift_lora_cache_misses_total {cstats.adapter_cache_misses}",
            "# HELP shift_lora_cache_evictions_total Warm multi-LoRA LRU evictions.",
            "# TYPE shift_lora_cache_evictions_total counter",
            f"shift_lora_cache_evictions_total {cstats.adapter_evictions}",
            "# HELP shift_lora_cache_loaded Currently cached adapter count.",
            "# TYPE shift_lora_cache_loaded gauge",
            f"shift_lora_cache_loaded {len(cstats.loaded_adapters)}",
            "# HELP shift_active_sessions_total Active ephemeral session LoRAs.",
            "# TYPE shift_active_sessions_total gauge",
            f'shift_active_sessions_total{{tenant="{p.tenant}"}} {len(active_sessions)}',
        ]
        return "\n".join(lines) + "\n"

    @app.get("/dashboard", response_class=HTMLResponse)
    def dashboard() -> str:
        return DASHBOARD_PATH.read_text(encoding="utf-8")

    @app.get("/api/v1/whoami")
    def whoami(p: Principal = Depends(get_principal)) -> dict[str, Any]:
        return {
            "principal_id": p.principal_id,
            "tenant": p.tenant,
            "role": p.role,
            "display_name": p.display_name,
            "permissions": sorted(p.permissions),
        }

    @app.post("/api/v1/models")
    def register_model(
        body: ModelRegisterBody, p: Principal = Depends(get_principal)
    ) -> dict[str, Any]:
        _require(p, "train", "model", body.model_id)
        return store.register_model(
            model_id=body.model_id,
            revision=body.revision,
            provider_kind=body.provider_kind,
            trainable=body.trainable,
            tenant=p.tenant,
            snapshot_path=body.snapshot_path,
            safetensors_sha256=body.safetensors_sha256,
            license_name=body.license,
            metadata=redact_secrets(body.metadata),
            actor=p.principal_id,
        )

    @app.get("/api/v1/models")
    def list_models(
        limit: int = Query(default=100, ge=1, le=500),
        offset: int = Query(default=0, ge=0),
        p: Principal = Depends(get_principal),
    ) -> dict[str, Any]:
        _require(p, "read", "model")
        return {
            "items": store.list_models(tenant=p.tenant, limit=limit, offset=offset),
            "limit": limit,
            "offset": offset,
        }

    @app.post("/api/v1/datasets/ingest")
    def ingest_dataset(
        body: DatasetIngestBody, p: Principal = Depends(get_principal)
    ) -> dict[str, Any]:
        _require(p, "ingest", "dataset", body.name)
        root = _check_allowed_root(body.root_dir)
        try:
            manifest = build_manifest_from_split_dirs(
                root, name=body.name, license_name=body.license
            )
        except (DatasetError, ValueError, OSError) as exc:
            raise HTTPException(status_code=400, detail=str(exc)) from exc
        return store.register_dataset(
            dataset_version=manifest.dataset_version,
            name=manifest.name,
            root_dir=manifest.root_dir,
            license_name=manifest.license,
            manifest=manifest.to_dict(),
            tenant=p.tenant,
            actor=p.principal_id,
        )

    @app.get("/api/v1/datasets")
    def list_datasets(
        limit: int = Query(default=100, ge=1, le=500),
        offset: int = Query(default=0, ge=0),
        p: Principal = Depends(get_principal),
    ) -> dict[str, Any]:
        _require(p, "read", "dataset")
        return {
            "items": store.list_datasets(tenant=p.tenant, limit=limit, offset=offset),
            "limit": limit,
            "offset": offset,
        }

    @app.post("/api/v1/connectors")
    def register_connector(
        body: ConnectorRegisterBody, p: Principal = Depends(get_principal)
    ) -> dict[str, Any]:
        _require(p, "ingest", "connector", body.name)
        safe_cfg = redact_secrets(body.config)
        if body.connector_type in {"text", "jsonl", "html", "pdf", "directory"}:
            path_val = body.config.get("path")
            if not isinstance(path_val, str) or not path_val.strip():
                raise HTTPException(status_code=400, detail="Local connector requires config.path")
            _check_allowed_root(path_val)
        return store.register_connector(
            connector_type=body.connector_type,
            name=body.name,
            config=safe_cfg,
            tenant=p.tenant,
            actor=p.principal_id,
        )

    @app.get("/api/v1/connectors")
    def list_connectors(
        limit: int = Query(default=100, ge=1, le=500),
        offset: int = Query(default=0, ge=0),
        p: Principal = Depends(get_principal),
    ) -> dict[str, Any]:
        _require(p, "read", "connector")
        return {
            "items": store.list_connectors(tenant=p.tenant, limit=limit, offset=offset),
            "limit": limit,
            "offset": offset,
        }

    @app.post("/api/v1/connectors/{connector_id}/sync")
    def sync_connector(connector_id: str, p: Principal = Depends(get_principal)) -> dict[str, Any]:
        _require(p, "ingest", "connector", connector_id)
        try:
            conn_rec = store.get_connector(connector_id)
        except RegistryError as exc:
            raise HTTPException(status_code=404, detail=str(exc)) from exc
        _require_tenant(p, conn_rec["tenant"], "connector", connector_id)
        ctype = conn_rec["connector_type"]
        cfg = conn_rec["config"]
        try:
            connector: Any
            if ctype == "text":
                connector = TextConnector(_check_allowed_root(cfg["path"]), tenant=p.tenant)
            elif ctype == "jsonl":
                connector = JsonlConnector(_check_allowed_root(cfg["path"]), tenant=p.tenant)
            elif ctype == "html":
                connector = HtmlConnector(_check_allowed_root(cfg["path"]), tenant=p.tenant)
            elif ctype == "pdf":
                connector = PdfConnector(_check_allowed_root(cfg["path"]), tenant=p.tenant)
            elif ctype == "directory":
                connector = DirectoryConnector(_check_allowed_root(cfg["path"]), tenant=p.tenant)
            elif ctype == "http_rest":
                connector = AuthenticatedHttpConnector(
                    str(cfg.get("url", "")),
                    token_env_var=cfg.get("token_env_var"),
                    allow_network=allow_network_connectors,
                    allow_loopback=bool(cfg.get("allow_loopback", False)),
                    tenant=p.tenant,
                )
            else:
                connector = PostgresConnector(
                    dsn_env_var=str(cfg.get("dsn_env_var", "")),
                    query=str(cfg.get("query", "")),
                    allow_network=allow_network_connectors,
                )
            batch = connector.fetch(limit=100)
            ing = ingest_records(batch.records)
        except IngestionError as exc:
            raise HTTPException(status_code=400, detail=str(exc)) from exc
        summary = {
            "fetched": len(batch.records),
            "accepted": len(ing.accepted),
            "rejected": len(ing.rejected),
            "duplicates_skipped": ing.duplicates_skipped,
            "conflicts": len(ing.conflicts),
        }
        return store.update_connector_sync(
            connector_id,
            cursor={"offset": batch.next_cursor.offset},
            summary=summary,
            tenant=p.tenant,
        )

    @app.post("/api/v1/jobs/adapt", status_code=202)
    def create_adapt_job(
        body: AdaptJobBody, p: Principal = Depends(get_principal)
    ) -> dict[str, Any]:
        _require(p, "train", "job", body.source_id)
        ds_root = _check_allowed_root(body.dataset_root)
        try:
            return worker.enqueue(
                job_type="inner_adapt",
                payload={
                    **body.model_dump(exclude={"idempotency_key"}),
                    "dataset_root": str(ds_root),
                },
                tenant=p.tenant,
                created_by=p.principal_id,
                idempotency_key=body.idempotency_key,
                run_async=True,
            )
        except (ValueError, RuntimeError) as exc:
            raise HTTPException(status_code=400, detail=str(exc)) from exc

    @app.post("/api/v1/jobs/trials", status_code=202)
    def create_trials_job(
        body: AdaptJobBody, p: Principal = Depends(get_principal)
    ) -> dict[str, Any]:
        _require(p, "train", "job", body.source_id)
        ds_root = _check_allowed_root(body.dataset_root)
        try:
            return worker.enqueue(
                job_type="candidate_trials",
                payload={
                    **body.model_dump(exclude={"idempotency_key"}),
                    "dataset_root": str(ds_root),
                },
                tenant=p.tenant,
                created_by=p.principal_id,
                idempotency_key=body.idempotency_key,
                run_async=True,
            )
        except (ValueError, RuntimeError) as exc:
            raise HTTPException(status_code=400, detail=str(exc)) from exc

    @app.post("/api/v1/jobs/outer-loop", status_code=202)
    def create_outer_loop_job(
        body: OuterLoopBody, p: Principal = Depends(get_principal)
    ) -> dict[str, Any]:
        _require(p, "train", "job", body.source_id)
        ds_root = _check_allowed_root(body.dataset_root)
        try:
            return worker.enqueue(
                job_type="outer_loop",
                payload={
                    **body.model_dump(exclude={"idempotency_key"}),
                    "dataset_root": str(ds_root),
                },
                tenant=p.tenant,
                created_by=p.principal_id,
                idempotency_key=body.idempotency_key,
                run_async=True,
            )
        except (ValueError, RuntimeError) as exc:
            raise HTTPException(status_code=400, detail=str(exc)) from exc

    @app.post("/api/v1/jobs/sequential", status_code=202)
    def create_sequential_job(
        body: SequentialJobBody, p: Principal = Depends(get_principal)
    ) -> dict[str, Any]:
        _require(p, "train", "job", ",".join(body.task_order))
        ds_root = _check_allowed_root(body.dataset_root)
        try:
            return worker.enqueue(
                job_type="sequential_adapt",
                payload={
                    **body.model_dump(exclude={"idempotency_key"}),
                    "dataset_root": str(ds_root),
                },
                tenant=p.tenant,
                created_by=p.principal_id,
                idempotency_key=body.idempotency_key,
                run_async=True,
            )
        except (ValueError, RuntimeError) as exc:
            raise HTTPException(status_code=400, detail=str(exc)) from exc

    @app.get("/api/v1/jobs")
    def list_jobs(
        limit: int = Query(default=100, ge=1, le=500),
        offset: int = Query(default=0, ge=0),
        p: Principal = Depends(get_principal),
    ) -> dict[str, Any]:
        _require(p, "read", "job")
        return {
            "items": store.list_jobs(tenant=p.tenant, limit=limit, offset=offset),
            "limit": limit,
            "offset": offset,
        }

    @app.get("/api/v1/jobs/{job_id}")
    def get_job(job_id: str, p: Principal = Depends(get_principal)) -> dict[str, Any]:
        _require(p, "read", "job", job_id)
        try:
            job = store.get_job(job_id)
        except RegistryError as exc:
            raise HTTPException(status_code=404, detail=str(exc)) from exc
        _require_tenant(p, job["tenant"], "job", job_id)
        return job

    @app.post("/api/v1/jobs/{job_id}/cancel")
    def cancel_job(job_id: str, p: Principal = Depends(get_principal)) -> dict[str, Any]:
        _require(p, "train", "job", job_id)
        try:
            existing = store.get_job(job_id)
        except RegistryError as exc:
            raise HTTPException(status_code=404, detail=str(exc)) from exc
        _require_tenant(p, existing["tenant"], "job", job_id)
        return store.request_job_cancel(job_id, tenant=p.tenant, actor=p.principal_id)

    @app.get("/api/v1/self-edits")
    def list_self_edits(
        limit: int = Query(default=100, ge=1, le=500),
        offset: int = Query(default=0, ge=0),
        p: Principal = Depends(get_principal),
    ) -> dict[str, Any]:
        _require(p, "read", "self_edit")
        return {
            "items": store.list_self_edits(tenant=p.tenant, limit=limit, offset=offset),
            "limit": limit,
            "offset": offset,
        }

    @app.get("/api/v1/self-edits/{proposal_id}")
    def get_self_edit(proposal_id: str, p: Principal = Depends(get_principal)) -> dict[str, Any]:
        _require(p, "read", "self_edit", proposal_id)
        try:
            return store.get_self_edit(proposal_id, tenant=p.tenant)
        except RegistryError as exc:
            raise HTTPException(status_code=404, detail=str(exc)) from exc

    @app.get("/api/v1/continual-runs")
    def list_continual_runs(
        limit: int = Query(default=100, ge=1, le=500),
        offset: int = Query(default=0, ge=0),
        p: Principal = Depends(get_principal),
    ) -> dict[str, Any]:
        _require(p, "read", "continual_run")
        return {
            "items": store.list_continual_runs(tenant=p.tenant, limit=limit, offset=offset),
            "limit": limit,
            "offset": offset,
        }

    @app.post("/api/v1/decisions/evaluate")
    def evaluate_decision(
        body: DecisionCheckBody, p: Principal = Depends(get_principal)
    ) -> dict[str, Any]:
        _require(p, "read", "decision")
        saved = store.get_learning_policy(tenant=p.tenant)
        policy = AdaptationDecisionPolicy(
            min_quality_score=float(saved.get("min_quality_score", 0.4)),
            min_records_for_adaptation=int(saved.get("min_records_for_adaptation", 1)),
            max_records_per_cycle=int(saved.get("max_records_per_cycle", 20)),
            max_estimated_seconds=float(saved.get("max_estimated_seconds", 600.0)),
            trigger_mode=saved.get("trigger_mode", "manual"),
            allow_scheduled_triggers=bool(saved.get("allow_scheduled_triggers", False)),
            allow_feedback_triggers=bool(saved.get("allow_feedback_triggers", False)),
            require_human_approval=bool(saved.get("require_human_approval", True)),
            prefer_retrieval_for_ephemeral=bool(saved.get("prefer_retrieval_for_ephemeral", True)),
        )
        rec = SourceRecord(
            source_id=body.source_id,
            title=body.title,
            text=body.text,
            content_hash=sha256_text(f"{body.title}\n{body.text}"),
            provenance=Provenance(
                source_uri="api://decision-check",
                connector="api",
                tenant=p.tenant,
                authorized=body.authorized,
            ),
            quality_score=body.quality_score,
        )
        decision = decide_adaptation(
            [rec],
            known_hashes=frozenset(body.known_hashes),
            known_by_source=body.known_by_source,
            policy=policy,
            ephemeral=body.ephemeral,
            trigger=body.trigger,  # type: ignore[arg-type]
        )
        return decision.to_dict()

    @app.get("/api/v1/learning-policy")
    def get_learning_policy(p: Principal = Depends(get_principal)) -> dict[str, Any]:
        _require(p, "read", "learning_policy")
        return store.get_learning_policy(tenant=p.tenant)

    @app.put("/api/v1/learning-policy")
    def update_learning_policy(
        body: LearningPolicyBody, p: Principal = Depends(get_principal)
    ) -> dict[str, Any]:
        _require(p, "approve", "learning_policy", p.tenant)
        return store.set_learning_policy(
            tenant=p.tenant, policy=body.model_dump(), actor=p.principal_id
        )

    @app.get("/api/v1/evaluations")
    def list_evaluations(
        limit: int = Query(default=100, ge=1, le=500),
        offset: int = Query(default=0, ge=0),
        p: Principal = Depends(get_principal),
    ) -> dict[str, Any]:
        _require(p, "read", "evaluation")
        return {
            "items": store.list_evaluations(tenant=p.tenant, limit=limit, offset=offset),
            "limit": limit,
            "offset": offset,
        }

    @app.get("/api/v1/evaluations/{eval_id}")
    def get_evaluation(eval_id: str, p: Principal = Depends(get_principal)) -> dict[str, Any]:
        _require(p, "read", "evaluation", eval_id)
        try:
            return store.get_evaluation(eval_id, tenant=p.tenant)
        except RegistryError as exc:
            raise HTTPException(status_code=404, detail=str(exc)) from exc

    @app.get("/api/v1/policies")
    def list_policies(
        limit: int = Query(default=100, ge=1, le=500),
        offset: int = Query(default=0, ge=0),
        p: Principal = Depends(get_principal),
    ) -> dict[str, Any]:
        _require(p, "read", "policy")
        return {
            "items": store.list_policies(tenant=p.tenant, limit=limit, offset=offset),
            "limit": limit,
            "offset": offset,
        }

    @app.get("/api/v1/artifacts")
    def list_artifacts(
        limit: int = Query(default=100, ge=1, le=500),
        offset: int = Query(default=0, ge=0),
        p: Principal = Depends(get_principal),
    ) -> dict[str, Any]:
        _require(p, "read", "artifact")
        return {
            "items": store.list_artifacts(tenant=p.tenant, limit=limit, offset=offset),
            "limit": limit,
            "offset": offset,
        }

    @app.get("/api/v1/artifacts/{candidate_id}")
    def get_artifact(candidate_id: str, p: Principal = Depends(get_principal)) -> dict[str, Any]:
        _require(p, "read", "artifact", candidate_id)
        try:
            art = store.get_artifact(candidate_id)
        except RegistryError as exc:
            raise HTTPException(status_code=404, detail=str(exc)) from exc
        _require_tenant(p, art["tenant"], "artifact", candidate_id)
        return art

    @app.post("/api/v1/artifacts/{candidate_id}/approve")
    def approve_artifact(
        candidate_id: str, body: ReasonBody, p: Principal = Depends(get_principal)
    ) -> dict[str, Any]:
        _require(p, "approve", "artifact", candidate_id)
        try:
            art = store.get_artifact(candidate_id)
        except RegistryError as exc:
            raise HTTPException(status_code=404, detail=str(exc)) from exc
        _require_tenant(p, art["tenant"], "artifact", candidate_id)
        try:
            return store.transition_artifact(
                candidate_id,
                "approved",
                tenant=p.tenant,
                actor=p.principal_id,
                reason=body.reason,
            )
        except (StateTransitionError, TamperedArtifactError) as exc:
            raise HTTPException(status_code=409, detail=str(exc)) from exc

    @app.post("/api/v1/artifacts/{candidate_id}/reject")
    def reject_artifact(
        candidate_id: str, body: ReasonBody, p: Principal = Depends(get_principal)
    ) -> dict[str, Any]:
        _require(p, "approve", "artifact", candidate_id)
        try:
            art = store.get_artifact(candidate_id)
        except RegistryError as exc:
            raise HTTPException(status_code=404, detail=str(exc)) from exc
        _require_tenant(p, art["tenant"], "artifact", candidate_id)
        try:
            return store.transition_artifact(
                candidate_id,
                "rejected",
                tenant=p.tenant,
                actor=p.principal_id,
                reason=body.reason,
            )
        except StateTransitionError as exc:
            raise HTTPException(status_code=409, detail=str(exc)) from exc

    @app.get("/api/v1/deployments/active")
    def get_active_deployment(
        slot: str = Query(default="default"),
        p: Principal = Depends(get_principal),
    ) -> dict[str, Any]:
        _require(p, "read", "deployment", slot)
        return {
            "active": store.get_active_deployment(tenant=p.tenant, slot=slot),
            "history": store.list_deployment_history(tenant=p.tenant, limit=25),
        }

    @app.post("/api/v1/deployments/promote")
    def promote_deployment(
        body: PromoteBody, p: Principal = Depends(get_principal)
    ) -> dict[str, Any]:
        _require(p, "deploy", "deployment", body.candidate_id)
        try:
            art = store.get_artifact(body.candidate_id)
        except RegistryError as exc:
            raise HTTPException(status_code=404, detail=str(exc)) from exc
        _require_tenant(p, art["tenant"], "artifact", body.candidate_id)
        try:
            return store.deploy_artifact(
                body.candidate_id,
                tenant=p.tenant,
                slot=body.slot,
                actor=p.principal_id,
                reason=body.reason,
            )
        except (StateTransitionError, TamperedArtifactError, RegistryError) as exc:
            raise HTTPException(status_code=409, detail=str(exc)) from exc

    @app.post("/api/v1/deployments/rollback")
    def rollback_deployment(
        body: RollbackBody, p: Principal = Depends(get_principal)
    ) -> dict[str, Any]:
        _require(p, "deploy", "deployment", body.slot)
        try:
            return store.rollback_deployment(
                tenant=p.tenant,
                slot=body.slot,
                target_candidate_id=body.target_candidate_id,
                actor=p.principal_id,
                reason=body.reason,
            )
        except (StateTransitionError, TamperedArtifactError, RegistryError) as exc:
            raise HTTPException(status_code=409, detail=str(exc)) from exc

    @app.post("/api/v1/feedback")
    def submit_feedback(
        body: FeedbackBody, p: Principal = Depends(get_principal)
    ) -> dict[str, Any]:
        _require(p, "ingest", "feedback", body.source_id)
        if not body.authorized:
            raise HTTPException(
                status_code=400,
                detail="Feedback submission requires explicit authorized=true consent",
            )
        return store.submit_feedback(
            source_id=body.source_id,
            title=body.title,
            text=body.text,
            authorized=True,
            submitted_by=p.principal_id,
            tenant=p.tenant,
        )

    @app.post("/api/v1/feedback/{feedback_id}/review")
    def review_feedback(
        feedback_id: str,
        body: FeedbackReviewBody,
        p: Principal = Depends(get_principal),
    ) -> dict[str, Any]:
        _require(p, "approve", "feedback", feedback_id)
        try:
            return store.review_feedback(
                feedback_id,
                status=body.status,
                actor=p.principal_id,
                tenant=p.tenant,
                note=body.note,
            )
        except RegistryError as exc:
            raise HTTPException(status_code=404, detail=str(exc)) from exc

    @app.get("/api/v1/feedback")
    def list_feedback(
        limit: int = Query(default=100, ge=1, le=500),
        offset: int = Query(default=0, ge=0),
        p: Principal = Depends(get_principal),
    ) -> dict[str, Any]:
        _require(p, "read", "feedback")
        return {
            "items": store.list_feedback(tenant=p.tenant, limit=limit, offset=offset),
            "limit": limit,
            "offset": offset,
        }

    @app.get("/api/v1/audit")
    def list_audit(
        limit: int = Query(default=100, ge=1, le=500),
        offset: int = Query(default=0, ge=0),
        p: Principal = Depends(get_principal),
    ) -> dict[str, Any]:
        _require(p, "read", "audit")
        return {
            "items": store.list_audit_events(tenant=p.tenant, limit=limit, offset=offset),
            "limit": limit,
            "offset": offset,
        }

    @app.get("/api/v1/cache/stats")
    def get_cache_stats(p: Principal = Depends(get_principal)) -> dict[str, Any]:
        _require(p, "read", "cache")
        return {
            **cache.stats().to_dict(),
            "inference_summary": store.get_inference_metrics_summary(tenant=p.tenant),
        }

    @app.get("/api/v1/routes")
    def list_routes(p: Principal = Depends(get_principal)) -> dict[str, Any]:
        _require(p, "read", "route")
        return {
            "items": store.list_domain_adapters(tenant=p.tenant),
            "default_slot": store.get_active_deployment(tenant=p.tenant, slot="default"),
            "single_slot_mode": single_slot_mode,
            "allow_session_ttt": allow_session_ttt,
        }

    @app.put("/api/v1/routes/{domain}")
    def upsert_route(
        domain: str, body: DomainRouteBody, p: Principal = Depends(get_principal)
    ) -> dict[str, Any]:
        _require(p, "deploy", "route", domain)
        try:
            return store.upsert_domain_adapter(
                tenant=p.tenant,
                domain=domain,
                candidate_id=body.candidate_id,
                description=body.description,
                keywords=body.keywords,
                composition_allowlist=body.composition_allowlist,
                canary_candidate_id=body.canary_candidate_id,
                canary_traffic_pct=body.canary_traffic_pct,
                shadow_candidate_id=body.shadow_candidate_id,
                enabled=body.enabled,
                actor=p.principal_id,
            )
        except (StateTransitionError, TamperedArtifactError, RegistryError) as exc:
            raise HTTPException(status_code=409, detail=str(exc)) from exc

    @app.post("/api/v1/routes/{domain}/rollback")
    def rollback_route(
        domain: str, body: ReasonBody, p: Principal = Depends(get_principal)
    ) -> dict[str, Any]:
        _require(p, "deploy", "route", domain)
        try:
            return store.rollback_domain_adapter(
                domain, tenant=p.tenant, actor=p.principal_id, reason=body.reason or "rollback"
            )
        except (StateTransitionError, TamperedArtifactError, RegistryError) as exc:
            raise HTTPException(status_code=409, detail=str(exc)) from exc

    @app.post("/api/v1/routes/preview")
    def preview_route(
        body: RoutePreviewBody, p: Principal = Depends(get_principal)
    ) -> dict[str, Any]:
        _require(p, "read", "route")
        dec = router.route(
            tenant=p.tenant,
            query=body.query,
            requested_domain=body.domain,
            compose_domains=body.compose_domains,
            session_id=body.session_id,
            ephemeral=body.ephemeral,
            allow_session_ttt=allow_session_ttt,
            single_slot_mode=single_slot_mode,
            routing_key=body.routing_key,
        )
        return dec.to_dict()

    @app.get("/api/v1/routes/{domain}/canary")
    def get_route_canary(domain: str, p: Principal = Depends(get_principal)) -> dict[str, Any]:
        _require(p, "read", "route", domain)
        return store.get_canary_comparison(domain, tenant=p.tenant)

    @app.post("/api/v1/routes/{domain}/canary/observe")
    def observe_route_canary(
        domain: str, body: CanaryObserveBody, p: Principal = Depends(get_principal)
    ) -> dict[str, Any]:
        _require(p, "evaluate", "route", domain)
        obs_id = store.record_canary_observation(
            tenant=p.tenant,
            domain=domain,
            slot_role=body.slot_role,
            candidate_id=body.candidate_id,
            latency_ms=body.latency_ms,
            error=body.error,
            score=body.score,
        )
        return {"obs_id": obs_id, "domain": domain, "slot_role": body.slot_role}

    @app.post("/v1/sessions/{session_id}/adapt")
    def adapt_session(
        session_id: str, body: SessionAdaptBody, p: Principal = Depends(get_principal)
    ) -> dict[str, Any]:
        _require(p, "train", "session", session_id)
        _check_rate_limit(f"session:{p.tenant}:{session_id}")
        try:
            return sessions.adapt_session(
                tenant=p.tenant,
                session_id=session_id,
                actor=p.principal_id,
                text=body.text,
                prompt=body.prompt,
                completion=body.completion,
                steps=body.steps,
                learning_rate=body.learning_rate,
                ttl_seconds=body.ttl_seconds,
                authorized=body.authorized,
            )
        except SessionTTTError as exc:
            raise HTTPException(status_code=400, detail=str(exc)) from exc

    @app.get("/v1/sessions")
    def list_sessions(
        include_inactive: bool = Query(default=False),
        p: Principal = Depends(get_principal),
    ) -> dict[str, Any]:
        _require(p, "read", "session")
        sessions.evict_expired(on_evict=lambda ap: cache.evict_path(ap))
        return {
            "items": store.list_session_adapters(tenant=p.tenant, include_inactive=include_inactive)
        }

    @app.get("/v1/sessions/{session_id}")
    def get_session(session_id: str, p: Principal = Depends(get_principal)) -> dict[str, Any]:
        _require(p, "read", "session", session_id)
        sessions.evict_expired(on_evict=lambda ap: cache.evict_path(ap))
        try:
            return store.get_session_adapter(session_id, tenant=p.tenant)
        except RegistryError as exc:
            raise HTTPException(status_code=404, detail=str(exc)) from exc

    @app.delete("/v1/sessions/{session_id}")
    def delete_session(session_id: str, p: Principal = Depends(get_principal)) -> dict[str, Any]:
        _require(p, "train", "session", session_id)
        try:
            return sessions.evict_session(
                tenant=p.tenant,
                session_id=session_id,
                actor=p.principal_id,
                on_evict=lambda ap: cache.evict_path(ap),
            )
        except RegistryError as exc:
            raise HTTPException(status_code=404, detail=str(exc)) from exc
        except SessionTTTError as exc:
            raise HTTPException(status_code=400, detail=str(exc)) from exc

    @app.post("/v1/sessions/{session_id}/graduate")
    def graduate_session(session_id: str, p: Principal = Depends(get_principal)) -> dict[str, Any]:
        _require(p, "train", "session", session_id)
        try:
            return sessions.graduate_session(
                tenant=p.tenant, session_id=session_id, actor=p.principal_id
            )
        except RegistryError as exc:
            raise HTTPException(status_code=404, detail=str(exc)) from exc
        except SessionTTTError as exc:
            raise HTTPException(status_code=409, detail=str(exc)) from exc

    @app.post("/api/v1/auth/tokens")
    def issue_token(body: TokenIssueBody, p: Principal = Depends(get_principal)) -> dict[str, Any]:
        _require(p, "admin", "auth", body.principal_id)
        target_tenant = body.tenant or p.tenant
        principal, raw = create_principal_token(
            store,
            principal_id=body.principal_id,
            tenant=target_tenant,
            role=body.role,
            display_name=body.display_name or body.principal_id,
            expires_in_seconds=body.expires_in_seconds,
        )
        return {
            "principal_id": principal.principal_id,
            "tenant": principal.tenant,
            "role": principal.role,
            "token": raw,
            "expires_in_seconds": body.expires_in_seconds,
        }

    @app.post("/api/v1/auth/tokens/revoke")
    def revoke_token(
        body: TokenRevokeBody, p: Principal = Depends(get_principal)
    ) -> dict[str, Any]:
        _require(p, "admin", "auth", body.principal_id)
        try:
            return revoke_principal(
                store,
                principal_id=body.principal_id,
                actor=p.principal_id,
                tenant=p.tenant,
            )
        except RegistryError as exc:
            raise HTTPException(status_code=404, detail=str(exc)) from exc

    @app.post("/v1/chat/completions")
    def chat_completions(body: ChatCompletionBody, p: Principal = Depends(get_principal)) -> Any:
        """OpenAI-compatible serving over warm multi-LoRA cache, hybrid router, and SSE."""
        _require(p, "read", "inference", body.slot)
        _check_rate_limit(f"chat:{p.tenant}")
        sessions.evict_expired(on_evict=lambda ap: cache.evict_path(ap))

        query_text = body.messages[-1].content
        req_id = f"chatcmpl-{uuid.uuid4().hex[:12]}"
        route = router.route(
            tenant=p.tenant,
            query=query_text,
            requested_domain=body.domain,
            compose_domains=body.compose_domains,
            session_id=body.session_id,
            ephemeral=body.ephemeral,
            allow_session_ttt=allow_session_ttt,
            single_slot_mode=single_slot_mode,
            routing_key=req_id,
        )

        adapter_path: Path | None = None
        expected_sha: str | None = None
        secondary_specs: list[tuple[Path, str | None, float]] = []
        serving_id = "base"

        if route.route_kind == "session_lora" and body.session_id:
            sess = store.get_session_adapter(body.session_id, tenant=p.tenant)
            adapter_path = Path(str(sess["adapter_path"]))
            expected_sha = str(sess["adapter_sha256"])
            serving_id = f"session:{body.session_id}"
        elif route.route_kind in {"domain_lora", "composed_lora"} and route.candidate_id:
            try:
                art = store.verify_artifact_integrity(route.candidate_id, tenant=p.tenant)
            except (TamperedArtifactError, RegistryError) as exc:
                raise HTTPException(status_code=409, detail=str(exc)) from exc
            adapter_path = Path(art["adapter_path"])
            expected_sha = str(art["adapter_sha256"])
            serving_id = str(route.candidate_id)
            if route.route_kind == "composed_lora" and route.secondary_candidates:
                for sec_id in route.secondary_candidates:
                    sec_art = store.verify_artifact_integrity(sec_id, tenant=p.tenant)
                    secondary_specs.append(
                        (Path(sec_art["adapter_path"]), str(sec_art["adapter_sha256"]), 1.0)
                    )
                serving_id = "+".join([serving_id, *route.secondary_candidates])

        prompt_parts: list[str] = []
        if route.route_kind == "rag" and body.context:
            prompt_parts.append(f"Context:\n{body.context}")
        prompt_parts.extend(f"{m.role.capitalize()}: {m.content}" for m in body.messages)
        prompt = "\n".join(prompt_parts) + "\nAssistant:"
        created_ts = int(time.time())

        if body.stream:

            def _sse_stream() -> Any:
                t0 = time.perf_counter()
                parts: list[str] = []
                try:
                    for chunk in cache.generate_stream(
                        prompt,
                        adapter_path=adapter_path,
                        expected_sha256=expected_sha,
                        secondary_adapters=tuple(secondary_specs),
                        max_new_tokens=body.max_tokens,
                        temperature=body.temperature,
                    ):
                        parts.append(chunk)
                        event = {
                            "id": req_id,
                            "object": "chat.completion.chunk",
                            "created": created_ts,
                            "model": serving_id,
                            "choices": [
                                {"index": 0, "delta": {"content": chunk}, "finish_reason": None}
                            ],
                        }
                        yield f"data: {json.dumps(event)}\n\n"
                except ProviderError as exc:
                    err_ev = {"error": {"message": str(exc)}}
                    yield f"data: {json.dumps(err_ev)}\n\n"
                    yield "data: [DONE]\n\n"
                    return
                lat_ms = round((time.perf_counter() - t0) * 1000.0, 2)
                full_text = "".join(parts)
                store.record_inference_metric(
                    request_id=req_id,
                    tenant=p.tenant,
                    slot=route.domain or body.slot,
                    serving_id=serving_id,
                    route_kind=route.route_kind,
                    prompt_tokens=max(1, len(prompt.split())),
                    completion_tokens=max(1, len(full_text.split())) if full_text.strip() else 0,
                    latency_ms=lat_ms,
                    streamed=True,
                    cache_hit=True,
                )
                end_ev = {
                    "id": req_id,
                    "object": "chat.completion.chunk",
                    "created": created_ts,
                    "model": serving_id,
                    "choices": [{"index": 0, "delta": {}, "finish_reason": "stop"}],
                }
                yield f"data: {json.dumps(end_ev)}\n\n"
                yield "data: [DONE]\n\n"

            return StreamingResponse(_sse_stream(), media_type="text/event-stream")

        try:
            content, meta = cache.generate(
                prompt,
                adapter_path=adapter_path,
                expected_sha256=expected_sha,
                secondary_adapters=tuple(secondary_specs),
                max_new_tokens=body.max_tokens,
                temperature=body.temperature,
            )
        except ProviderError as exc:
            if route.route_kind == "domain_lora" and route.domain and route.candidate_id:
                store.record_canary_observation(
                    tenant=p.tenant,
                    domain=route.domain,
                    slot_role=route.slot_role,
                    candidate_id=route.candidate_id,
                    latency_ms=0.0,
                    error=True,
                )
            raise HTTPException(status_code=503, detail=str(exc)) from exc

        lat_ms = float(meta.get("latency_ms", 0.0))
        store.record_inference_metric(
            request_id=req_id,
            tenant=p.tenant,
            slot=route.domain or body.slot,
            serving_id=serving_id,
            route_kind=route.route_kind,
            prompt_tokens=int(meta.get("prompt_tokens", max(1, len(prompt.split())))),
            completion_tokens=int(meta.get("completion_tokens", max(1, len(content.split())))),
            latency_ms=lat_ms,
            streamed=False,
            cache_hit=bool(meta.get("cache_hit", False)),
        )
        if route.route_kind == "domain_lora" and route.domain and route.candidate_id:
            store.record_canary_observation(
                tenant=p.tenant,
                domain=route.domain,
                slot_role=route.slot_role,
                candidate_id=route.candidate_id,
                latency_ms=lat_ms,
                error=False,
            )
        return {
            "id": req_id,
            "object": "chat.completion",
            "created": created_ts,
            "model": serving_id,
            "choices": [
                {
                    "index": 0,
                    "message": {"role": "assistant", "content": content.strip()},
                    "finish_reason": "stop",
                }
            ],
            "shift_deployment": {
                "tenant": p.tenant,
                "slot": body.slot,
                "candidate_id": route.candidate_id,
                "route": route.to_dict(),
                "cache_hit": meta.get("cache_hit", False),
                "latency_ms": lat_ms,
            },
        }

    @app.get("/api/v1/benchmarks")
    def get_benchmarks(p: Principal = Depends(get_principal)) -> dict[str, Any]:
        """Return persisted real-world benchmark comparison artifact from disk."""
        _require(p, "read", "benchmark")
        repo_root = Path(__file__).resolve().parents[3]
        candidates = (
            Path("artifacts/evidence/benchmarks/real_world_comparison.json"),
            repo_root / "artifacts" / "evidence" / "benchmarks" / "real_world_comparison.json",
        )
        for path in candidates:
            if path.exists():
                return dict(json.loads(path.read_text(encoding="utf-8")))
        return {"datasets": [], "note": "No benchmark artifact generated yet."}

    @app.get("/api/v1/benchmarks/upstream-reference")
    def get_upstream_reference(p: Principal = Depends(get_principal)) -> dict[str, Any]:
        """Return published upstream SEAL eval summaries from disk (reference only)."""
        _require(p, "read", "benchmark")
        repo_root = Path(__file__).resolve().parents[3]
        eval_dir = repo_root / "general-knowledge" / "results" / "query_server" / "eval"
        if not eval_dir.exists():
            eval_dir = Path("general-knowledge/results/query_server/eval")
        items: list[dict[str, Any]] = []
        if eval_dir.exists():
            for fp in sorted(eval_dir.glob("*.json")):
                raw = json.loads(fp.read_text(encoding="utf-8"))
                overall = raw.get("overall", {})
                items.append(
                    {
                        "name": fp.stem,
                        "source_file": fp.name,
                        "n_articles": raw.get("n_articles", 0),
                        "baseline_mean_accuracy": overall.get("baseline_mean_accuracy", 0.0),
                        "adapter_mean_accuracy": overall.get("adapter_mean_accuracy", 0.0),
                        "mean_gain": overall.get("mean_gain", 0.0),
                        "lora_params": raw.get("lora_params", {}),
                        "reference_only": True,
                    }
                )
        return {
            "reference_only": True,
            "note": "Upstream SEAL repo artifacts (Qwen2.5-7B on A100/H100), not executed locally.",
            "items": items,
        }

    return app
