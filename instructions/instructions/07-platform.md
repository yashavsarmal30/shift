# Platform specifications
Initial modular monolith plus isolated background training workers. Python 3 version determined by verified library compatibility; pyproject.toml, uv/lockfile or equivalent, PyTorch, Transformers, PEFT, Accelerate/TRL only if justified, FastAPI, Pydantic, Typer/Rich, SQLAlchemy with SQLite local and PostgreSQL self-hosted, local/S3-compatible artifacts. Optional MLflow/vLLM and distributed support after core. Record alternatives in ADRs.

## Registry
Immutable artifacts and hashes; base model/revision, tokenizer, parent, adapter, dataset/split, self-edit, policy, config, metrics, hardware, timestamps, actor, approval/deploy state. States: created/training/evaluating/rejected/awaiting approval/approved/deployed/archived; enforce transitions, recovery, idempotency and concurrency. Separate active deployment pointer from artifacts; atomic promotion and rollback, verify artifact compatibility/checksum. No candidate can become production via training endpoint.

## API and SDK
FastAPI REST for models, data sources, datasets, self-edits, adaptation/training jobs, evaluations, versions, approvals, deployments, rollback, feedback, audit and health; job polling/cancel/recovery, pagination, error schema, idempotency. OpenAPI docs. Python SDK maps real endpoints; local mode can expose core API. SDK conceptual calls models.register, datasets.ingest, adaptations.create/wait, evaluations.get, deployments.promote. OpenAI-compatible inference where feasible, document limits.

## CLI
shift init, doctor, serve, models register/list, ingest, dataset validate, adapt/train/evaluate, jobs list/cancel, deploy, rollback, status, benchmark. Clear progress/errors, JSON output where needed, configuration and resource checks. Real operations only.

## Phase 08 platform upgrades
- **Warm serving & streaming**: Replace per-request `LocalCausalLMProvider` construction in `/v1/chat/completions` with a warm base-model + LRU adapter cache (or vLLM multi-LoRA), SSE `stream=true`, and SQL-aggregated `/metrics` latency/throughput instrumentation.
- **Standalone distributed workers & storage**: Separate `shift worker` from API threads using PostgreSQL `SELECT ... FOR UPDATE SKIP LOCKED` leases/heartbeats, `psycopg_pool.ConnectionPool`, numbered forward-only migrations, and pluggable local/S3-compatible `ArtifactStore`.
- **Modular slots & session endpoints**: Extend deployment slots to domain/skill adapter routing (`/api/v1/routes`) and session-scoped ephemeral adaptation (`/v1/sessions/{id}/adapt`, `/api/v1/sessions/{id}/graduate`).
