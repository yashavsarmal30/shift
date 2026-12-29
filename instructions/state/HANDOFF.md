# Session handoff

All **27 of 27** `0.1.0` tasks (`P00`–`P07`) and **4 of 5** Phase 08 (`0.2.0`) tasks (`P08-T01`, `P08-T02`, `P08-T04`, `P08-T05`) are **DONE** in the local CPU + Docker/PostgreSQL profile. `P08-T03` is **BLOCKED** solely on real CUDA/BF16/QLoRA GPU hardware execution (all code, batched collation, multi-metrics, CPU smoke, and zero-CVE dependency upgrades are verified).

Release status: **0.2.0 RELEASE CANDIDATE — LOCAL CPU & DOCKER/POSTGRES VERIFIED; CUDA/QLoRA HARDWARE UNVALIDATED**.

## Latest verified outcomes (Phase 08 — `0.2.0`)
- **Warm multi-LoRA cache & streaming (`P08-T01`)**: `WarmMultiLoRACache` (`src/shift/inference/serving.py`) + opt-in `VLLMMultiLoRAProvider` + SSE `stream=true` + SQL-backed `inference_metrics` in `/metrics` and `/api/v1/cache/stats`. Verified on real SmolLM2-135M CPU (`base_model_loads=1`, LRU eviction, `stream_chunks=6`).
- **Standalone worker, PG pooling & object storage (`P08-T02`)**: `psycopg_pool.ConnectionPool`, forward-only `0002_phase08.sql` (schema v3), `SELECT ... FOR UPDATE SKIP LOCKED` leases/heartbeats/crash recovery, CLI `shift worker`, `shift-worker` Compose service, `LocalArtifactStore` + zero-dep SigV4 `S3ArtifactStore`. Verified live on `postgres:16-alpine` (`schema=3`, 2 concurrent workers claimed 7 jobs with zero duplicates) and Docker `seal-shift-api:0.2.0`.
- **Zero-CVE ML stack & multi-metrics (`P08-T03` code/CPU done; GPU BLOCKED)**: Upgraded to `transformers==5.27.1`, `accelerate==1.16.0`, `peft==0.22.0`, `safetensors==0.8.0`, `psycopg-pool==3.3.4`; **`pip-audit` reports 0 known vulnerabilities across all extras including `train`**. Verified `batch_size=2` collated CPU LoRA step on SmolLM2 + `check_structured_answer` + `mean_token_f1` + `contains_gold_rate`.
- **Modular domain LoRA library & hybrid router (`P08-T04`)**: `src/shift/deployment/router.py`, `/api/v1/routes*`, canary/shadow observations, allowlisted composition, and atomic per-module rollback verified on SQLite and live PostgreSQL 16.
- **Session LoRA TTT, graduation, auth hardening & UI (`P08-T05`)**: `src/shift/deployment/sessions.py`, `/v1/sessions/*`, PII/injection rejection before training, TTL expiry, unapproved graduation (`evaluating`, `gates_passed=False`), expiring/revocable tokens, HS256 OIDC JWT verification, sliding-window rate limiter, and new **Serving & Routes** tab + SSE playground in `dashboard.html` (verified live in headless Edge/Chrome).
- **Quality & packaging**: `ruff` OK, `mypy --ignore-missing-imports --follow-imports=skip src/shift` OK (52 files), `secret_scan.py` OK (0 hits), **44/44 tests PASS** (`unit` 38, `integration` 3, `security` 1, `end_to_end` 2), rebuilt `dist/` (`0.2.0`, SHA-256 logged in `EVIDENCE.md`).

## Disclosed limitations
- `P08-T03` real CUDA/BF16/QLoRA GPU execution remains unrun on this CPU-only MX350/CPU-torch host.
- Full-scale SEAL paper GPU reproductions (Qwen2.5-7B SQuAD, Llama-3.2-1B-Instruct ARC) remain unrun.
- Asymmetric OIDC JWT (`RS256`/`ES256`) requires external JWKS/PyJWT verifier (HS256 built-in).
- Hosted GitHub Actions has not yet executed remotely; no git commit/tag created yet (awaiting user authorization).
