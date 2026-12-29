# Canonical execution state

Active task: None — P00–P07 (`0.1.0` RC) DONE; Phase 08 (`0.2.0`) local CPU + Docker/PostgreSQL gates DONE (`P08-T03` CUDA/QLoRA hardware run BLOCKED on CPU-only host)  
Next after active: `P08-T03` GPU validation (when CUDA hardware is available) or authorized git commit/tag  
Release status: 0.2.0 RELEASE CANDIDATE — LOCAL CPU & DOCKER/POSTGRES VERIFIED; CUDA/QLoRA HARDWARE UNVALIDATED

Evidence links track verified task gates.

| Task | Status | Evidence ID / blocker | Notes |
|---|---|---|---|
| P00-T01 | DONE | [E-P00-T01-01](state/EVIDENCE.md#e-p00-t01-01) | Host, source revision, paper and both domains verified |
| P00-T02 | DONE | [E-P00-T02-01](state/EVIDENCE.md#e-p00-t02-01) | Reproducible package foundation |
| P00-T03 | DONE | [E-P00-T03-01](state/EVIDENCE.md#e-p00-t03-01) | Research, model/dataset pins, notices and license plan verified |
| P01-T01 | DONE | [E-P01-T01-01](state/EVIDENCE.md#e-p01-t01-01) | Core contracts, connectors, PII/policy pipeline, isolated manifests |
| P01-T02 | DONE | [E-P01-T02-01](state/EVIDENCE.md#e-p01-t02-01) | Pinned SmolLM2-135M-Instruct loaded; baseline 0/6 train, 0/6 reward |
| P01-T03 | DONE | [E-P01-T03-01](state/EVIDENCE.md#e-p01-t03-01) | 2/2 real ChatML JSON self-edits validated (attempt 1 failure preserved) |
| P01-T04 | DONE | [E-P01-T04-01](state/EVIDENCE.md#e-p01-t04-01) | Real LoRA steps, base unchanged, 943 KB adapter reload verified |
| P01-T05 | DONE | [E-P01-T05-01](state/EVIDENCE.md#e-p01-t05-01) | Closed-book eval + gate-aware reward (honest 0/2 -> 0/2) |
| P02-T01 | DONE | [E-P02-T01-01](state/EVIDENCE.md#e-p02-t01-01) | Multi-candidate isolated trials on reward split `d04` |
| P02-T02 | DONE | [E-P02-T02-01](state/EVIDENCE.md#e-p02-t02-01) | 2-cycle ReST-EM policy LoRA updates (`policy-r1` -> `policy-r2`) |
| P02-T03 | DONE | [E-P02-T03-01](state/EVIDENCE.md#e-p02-t03-01) | Knowledge + synthetic few-shot grid workflows (honest small-CPU results) |
| P03-T01 | DONE | [E-P03-T01-01](state/EVIDENCE.md#e-p03-t01-01) | Real 2-cycle sequential benchmark `d01 -> d02` |
| P03-T02 | DONE | [E-P03-T02-01](state/EVIDENCE.md#e-p03-t02-01) | Replay vs no-replay run + stability gate tests |
| P03-T03 | DONE | [E-P03-T03-01](state/EVIDENCE.md#e-p03-t03-01) | Deterministic adaptation decision engine (manual default) |
| P04-T01 | DONE | [E-P04-T01-01](state/EVIDENCE.md#e-p04-t01-01) | SQLite WAL v2 + PostgreSQL `PostgresRegistryStore` verified |
| P04-T02 | DONE | [E-P04-T02-01](state/EVIDENCE.md#e-p04-t02-01) | FastAPI REST, OpenAPI 3.1, 4 built-in worker jobs, `/metrics`, `/v1/chat/completions`, pagination |
| P04-T03 | DONE | [E-P04-T03-01](state/EVIDENCE.md#e-p04-t03-01) | Full `shift` CLI + stdlib `ShiftClient` SDK verified |
| P04-T04 | DONE | [E-P04-T04-01](state/EVIDENCE.md#e-p04-t04-01) | HTML, HTTP, real `pypdf 7.4.2` PDF, and live `psycopg 3.3.11` PostgreSQL verified |
| P05-T01 | DONE | [E-P05-T01-01](state/EVIDENCE.md#e-p05-t01-01) | SHA-256 token auth, RBAC duty separation, tenant isolation, audit |
| P05-T02 | DONE | [E-P05-T02-01](state/EVIDENCE.md#e-p05-t02-01) | Quotas, path allowlist, SSRF, tamper/injection/proposal rejection verified |
| P05-T03 | DONE | [E-P05-T03-01](state/EVIDENCE.md#e-p05-t03-01) | Docker Compose + `postgres:16-alpine` + restart + `pg_dump`/`psql` restore verified |
| P06-T01 | DONE | [E-P06-FINAL-01](state/EVIDENCE.md#e-p06-final-01) | Full `/dashboard` views + SVG loss/reward curves + headless browser verified |
| P06-T02 | DONE | [E-P06-FINAL-01](state/EVIDENCE.md#e-p06-final-01) | Governance approve/reject/promote/rollback, feedback review & policy settings |
| P07-T01 | DONE | [E-P07-T01-01](state/EVIDENCE.md#e-p07-t01-01) | Real CLI E2E demo (`59s`) + 24-step closed-book recall probe (`1/2`) |
| P07-T02 | DONE | [E-P07-T02-01](state/EVIDENCE.md#e-p07-t02-01) | Frozen `final` comparison (`0/6` exact match; 4/6 RAG substring) |
| P07-T03 | DONE | [E-P07-FINAL-01](state/EVIDENCE.md#e-p07-final-01) | CI (`ruff`, `mypy`, `secret_scan`, `pip-audit`, 4 suites), rebuilt `shift` wheel/sdist OK |
| P07-T04 | DONE | [E-P07-FINAL-01](state/EVIDENCE.md#e-p07-final-01) | All 27 tasks DONE; RC verified locally (no GPU/hosted-CI claims, no commit/tag pushed) |
| P08-T01 | DONE | [E-P08-T01-01](state/EVIDENCE.md#e-p08-t01-01) | Warm base-model + LRU multi-LoRA cache (`base_model_loads=1`), SSE streaming, SQL-backed `/metrics` verified on real SmolLM2 CPU |
| P08-T02 | DONE | [E-P08-T02-01](state/EVIDENCE.md#e-p08-t02-01) | Standalone `shift worker`, PG `SKIP LOCKED` + `psycopg_pool`, migration v3 (`0002_phase08.sql`), Local + SigV4 S3 `ArtifactStore` verified live on PG 16 |
| P08-T03 | BLOCKED | [E-P08-T03-01](state/EVIDENCE.md#e-p08-t03-01) | Code/deps done (`transformers==5.27.1`, `accelerate==1.16.0`, `peft==0.22.0`, 0 `pip-audit` CVEs across all extras, multi-metrics, batch_size=2 CPU verified); real CUDA/BF16/QLoRA run BLOCKED on CPU-only host |
| P08-T04 | DONE | [E-P08-T04-01](state/EVIDENCE.md#e-p08-t04-01) | Modular domain LoRA library, hybrid RAG/LoRA router, allowlisted composition, canary/shadow comparison & atomic per-module rollback verified |
| P08-T05 | DONE | [E-P08-T05-01](state/EVIDENCE.md#e-p08-t05-01) | Session-isolated TTT, pre-train PII/injection block, TTL expiry, unapproved graduation, expiring/revocable + HS256 OIDC tokens, rate limits, & Serving UI verified |
