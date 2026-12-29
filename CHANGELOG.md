# Changelog

## 0.2.0 (2026-12-30 — local CPU & Docker/PostgreSQL RC; CUDA/QLoRA hardware pending)

### Added (Phase 08)
- **Warm multi-LoRA inference cache & SSE streaming (`P08-T01`)**: `WarmMultiLoRACache` (`src/shift/inference/serving.py`) eliminating per-request disk reloads, LRU SHA-256-verified adapter caching, linear composition, opt-in `VLLMMultiLoRAProvider`, OpenAI-compatible SSE streaming (`stream=true`), SQL-backed `inference_metrics`, `/api/v1/cache/stats`, and expanded `/metrics`.
- **Standalone distributed worker, PG pooling & object storage (`P08-T02`)**: `psycopg_pool.ConnectionPool` in `PostgresRegistryStore`, forward-only `migrations/postgres/0002_phase08.sql` (schema v3), atomic `SELECT ... FOR UPDATE SKIP LOCKED` job claiming with heartbeats and expired-lease crash recovery, `shift worker` CLI, `shift-worker` Compose service (`--external-worker` API mode), and pluggable `LocalArtifactStore` + zero-dep AWS SigV4 `S3ArtifactStore` (`src/shift/storage/`).
- **CUDA/BF16/QLoRA unlock, patched ML stack & multi-metrics (`P08-T03`)**: Unlocked CUDA/BF16/FP16/auto + optional QLoRA (`BitsAndBytesConfig`), `gradient_checkpointing`, batched padded collation (`batch_size > 1`), and deterministic structured JSON + token F1 + substring evaluation (`check_structured_answer`). Upgraded `transformers==5.27.1`, `accelerate==1.16.0`, `peft==0.22.0`, `safetensors==0.8.0`, `psycopg-pool==3.3.4`; **`pip-audit` reports 0 known vulnerabilities across all extras including `train`**.
- **Modular domain adapter library & hybrid router (`P08-T04`)**: `src/shift/deployment/router.py`, `/api/v1/routes*`, allowlisted multi-domain composition, canary/shadow observation comparison, and atomic per-module rollback wired to `decide_adaptation`.
- **Two-tier ephemeral session LoRA TTT, auth hardening & UI (`P08-T05`)**: `src/shift/deployment/sessions.py`, `/v1/sessions/{id}/{adapt,graduate}` + eviction with pre-training PII/injection rejection, TTL expiry, and unapproved candidate graduation (`state='evaluating'`, `gates_passed=False`); expiring/revocable bearer tokens, built-in HS256 OIDC JWT validation, sliding-window rate limiter (`src/shift/security/rate_limit.py`); and **Serving & Routes** tab + SSE playground in `src/shift/api/dashboard.html`.

### Changed / Resolved
- Fixed circular import between `shift.inference.serving` and `shift.training.lora`.
- Switched `from_pretrained` calls to `dtype=` with `torch_dtype=` fallback for `transformers 5.x` compatibility.
- Docker / PostgreSQL verification (`P05-T03`, `P08-T02`) is verified on Docker `29.7.2` with `postgres:16-alpine` (non-root `USER shift`, `seal-shift-api:0.2.0`).

### Known limitations
- `P08-T03` real CUDA/BF16/QLoRA hardware execution remains **BLOCKED** on this CPU-only MX350/CPU-torch host.
- Full-scale Qwen2.5-7B SQuAD / Llama-3.2-1B-Instruct ARC reproductions and hosted GitHub Actions remain unrun.
- Asymmetric OIDC (`RS256`/`ES256`) requires an external JWKS/PyJWT verifier.

## 0.1.0 (in development)

### Added
- Reproducible `shift-continual` Python 3.12 package (`uv.lock`), `shift` CLI, local TOML config, and offline `doctor` diagnostics (Phase 00).
- Pinned SEAL research inventory (`6d9c9f9ee392c6cc618e771f399d436d190f6ca4`, arXiv:2506.10943v2), model profile (`HuggingFaceTB/SmolLM2-135M-Instruct` commit `12fd25f7`), original MIT fictional dataset (`examples/knowledge/`), `LICENSE-SHIFT`, `THIRD_PARTY_NOTICES.md`, `CITATION.cff`, `CONTRIBUTING.md`, `CODE_OF_CONDUCT.md`, and `SECURITY.md`.
- Core typed contracts (`src/shift/core/`), local ingestion connectors (`.txt`, `.md`, `.json`, `.jsonl`, `.csv`, directory, authorized feedback), heuristic PII/policy filtering, conflict tracking, and split-isolated dataset manifests (`src/shift/ingestion/`, `src/shift/datasets/`).
- Model provider interface separating trainable local models from inference-only APIs, hardware inventory, fixed 64-bit Windows/POSIX RSS tracking, and closed-book exact-match evaluation (`src/shift/inference/`).
- ChatML 1-shot structured JSON self-edit generation with strict allowlists, budgets, retry tracking, and safety filtering (`src/shift/self_edit/`).
- Isolated CPU FP32 LoRA SFT trainer verifying frozen base immutability, real optimizer steps, parameter L2 deltas, saved adapter digests, and clean disk reloads (`src/shift/training/`).
- Gate-aware reward computation (`src/shift/rewards/`), multi-candidate trial runner, 2-cycle ReST-EM-style outer editing policy (`src/shift/reinforcement/`), and synthetic few-shot grid transformation workflow (`src/shift/adaptation/`).
- Sequential continual-learning metrics (retention, forgetting, BWT, FWT), bounded authorized replay buffer, stability regression gate, and auditable adaptation decision engine (`src/shift/continual_learning/`).
- SQLite WAL registry with versioned migrations, strict artifact lifecycle state machine, SHA-256 tamper rejection, atomic active deployment pointer, and rollback (`src/shift/registry/`).
- Durable single-concurrency background `JobWorker` with quotas, cancellation, and restart recovery (`src/shift/workers/`), authenticated FastAPI REST API + OpenAPI docs (`src/shift/api/app.py`), zero-build responsive HTML admin dashboard (`src/shift/api/dashboard.html`), and stdlib `ShiftClient` Python SDK (`src/shift/sdk/`).
- Token auth, separate-duty RBAC (`viewer`, `ingestor`, `trainer`, `reviewer`, `deployer`, `admin`), strict tenant isolation, secret redaction, and audit logging (`src/shift/security/`).
- Enterprise connectors (`HtmlConnector`, opt-in SSRF-guarded `AuthenticatedHttpConnector`, honest optional `PdfConnector` and `PostgresConnector`) and lexical RAG comparison baseline (`src/shift/knowledge/`).
- Self-hosting deployment manifests (`Dockerfile`, `docker-compose.yml`, `.env.example`, `migrations/postgres/0001_init.sql`, `docs/operations.md`) and GitHub Actions CI workflow (`.github/workflows/ci.yml`).

### Known limitations / unvalidated
- Container build, Compose runtime, and live PostgreSQL migrations are **BLOCKED** on this host (Docker daemon unavailable).
- Optional `pypdf` and `psycopg` connectors are implemented with honest unavailability errors and remain unvalidated against live PDFs/PostgreSQL.
- GPU training (CUDA/QLoRA), full-scale SQuAD/ARC reproductions, and external LLM grading are unvalidated on this CPU-only 16 GiB RAM host.
- On the 135M CPU smoke profile (4–6 LoRA steps), closed-book exact-match accuracy remained `0/2` and `0/6` on fictional depot QA; token loss decreased and parameter updates persisted, while RAG baseline comparisons are documented separately.
