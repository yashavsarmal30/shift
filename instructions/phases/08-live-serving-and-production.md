# Phase 08 — Production serving, modular routing, and live session self-editing
Read [learning engine](../instructions/04-learning-engine.md), [continual learning](../instructions/05-continual-learning.md), [platform](../instructions/07-platform.md), [security](../instructions/08-security-and-deployment.md), [dashboard](../instructions/09-dashboard.md), and [ADR 0004](../../docs/adr/0004-live-serving-modular-ttt.md).

## P08-T01 — Warm multi-LoRA inference cache and streaming serving
Prerequisites: P07-T04.
Eliminate per-request disk reload and re-hashing of `model.safetensors` in `/v1/chat/completions`. Maintain a warm base-model instance with an LRU-cached, integrity-verified adapter loader (plus an optional vLLM multi-LoRA serving adapter behind `ModelProvider`). Add OpenAI-compatible SSE streaming (`stream=true`) and SQL-backed latency/token-throughput metrics in `/metrics`.
Gate: integration tests prove consecutive `/v1/chat/completions` calls across base and multiple adapters perform zero redundant base-weight disk reloads, SSE streaming returns valid delta chunks, LRU eviction and tampered-adapter rejection pass.

## P08-T02 — Standalone distributed worker, PostgreSQL pooling, and object storage
Prerequisites: P07-T04.
Decouple background training from API request threads into a standalone `shift worker` process. Use PostgreSQL `SELECT ... FOR UPDATE SKIP LOCKED` job claiming with lease heartbeats and crash recovery, `psycopg_pool.ConnectionPool`, numbered forward-only SQL migrations, and a pluggable `ArtifactStore` supporting local filesystem and S3-compatible object storage.
Gate: multi-worker concurrency tests prove two workers never claim the same job, simulated worker crash recovers expired leases cleanly, connection pool and object-storage roundtrip + SHA-256 verification tests pass.

## P08-T03 — CUDA/BF16/QLoRA compute profile, patched ML stack, and multi-metric evaluation
Prerequisites: P08-T01, P08-T02.
Remove CPU-only locks in `LocalCausalLMProvider` and `train_lora_candidate` when CUDA is verified; add BF16/FP16, optional QLoRA (`bitsandbytes`), batched padded collation, and gradient checkpointing. Unpin/upgrade `transformers` and `accelerate` to resolve known security advisories while keeping CPU regression green. Add token-level F1, substring/exact match, and verifiable structured/code checks alongside normalized exact match.
Gate: `pip-audit` reports zero advisories across core, `api`, `connectors`, `dev`, and `train` (or explicitly documents any upstream unfixed advisory); CPU regression suite passes; GPU training/eval suite passes on real CUDA hardware or is explicitly marked `BLOCKED` on CPU-only hosts without simulated CUDA success.

## P08-T04 — Modular domain adapter library and hybrid RAG/LoRA router
Prerequisites: P08-T01.
Implement the practical modular-network pattern from `self-edit-part1` using standard PEFT adapters: replace the single `(tenant, slot) -> candidate_id` bottleneck with a domain/skill adapter library and deterministic/hybrid router wired to `decide_adaptation`. Route queries across `base`, `RAG`, isolated domain LoRAs, or allowlisted adapter composition while keeping independent per-module approval and rollback.
Gate: sequential multi-domain test proves adapting Domain B produces zero regression on Domain A's held-out evaluation when routed, hybrid router selects RAG for ephemeral records and domain LoRA for adapted skills, and per-module rollback restores prior domain behavior atomically.

## P08-T05 — Ephemeral session LoRA self-editing while serving and candidate graduation
Prerequisites: P08-T01, P08-T04.
Implement Two-Tier Serving Customization:
1. **Tier 1 (Live Session LoRA TTT):** Allow authenticated `session_id` scopes to run bounded, sanitized SEAL self-edit + LoRA test-time training into an ephemeral session adapter (strict step/LR/VRAM/rate limits, TTL expiry, PII + prompt-injection checks, instant fallback to frozen production/RAG path). Live sessions may never mutate shared `active_deployments` or global base weights.
2. **Tier 2 (Candidate Graduation & Enterprise Hardening):** Allow exporting a high-value session adaptation into `RegistryStore` as an isolated candidate subject to held-out `reward`/`final` evaluation, stability gates, canary/shadow slot comparison, expiring/OIDC-compatible tokens, and dashboard visibility for session adapters and modular routes.
Gate: security tests prove strict session/tenant isolation (Session A weights never affect Session B or global serving), prompt-injection/PII triggers immediate rejection before training, TTL eviction removes expired adapters, graduation cannot bypass evaluation or human approval, and canary promotion/rollback + auth expiry tests pass.

Phase exit: decoupled multi-worker serving with warm multi-LoRA caching, modular skill routing, and safe session-scoped live self-editing validated in the declared hardware profile.
