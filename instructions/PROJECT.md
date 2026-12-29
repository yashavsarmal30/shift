# Product charter

## Goal
Build independent, open-source infrastructure for controlled continual learning and enterprise model adaptation, grounded in Self-Adapting Language Models (SEAL). Companies register compatible trainable models, ingest authorized knowledge or examples, propose self-edits, train isolated candidates, evaluate acquisition and retention, improve their editing policy, and promote only validated approved versions. Deliver local and self-hosted modes; not a research-only reproduction.

## Sources
- https://jyopari.github.io/posts/seal
- https://arxiv.org/abs/2506.10943
- https://arxiv.org/pdf/2506.10943
- https://github.com/Continual-Intelligence/SEAL

The source repository was identified as MIT-licensed in prior research; verify the exact pinned upstream revision and its LICENSE before reuse. Verify all model/data licenses separately. Credit the researchers and clearly distinguish original research from extensions.

## Product lifecycle
Authorized data -> normalized versioned dataset -> self-edit proposals -> validated candidates -> isolated fine-tuning -> held-out evaluation -> reward -> outer editing-policy improvement -> model registry -> approval -> deployment -> monitored feedback or rollback.

## Core user outcomes
- Real persistent adaptation through model or adapter parameters, measurable with no source context at inference.
- Genuine self-edit generation and ReST-EM-style outer policy improvement; ordinary supervised training alone is insufficient.
- Sequential learning with measured prior-task retention and mitigation strategies.
- Reproducible comparisons to unadapted model, RAG, raw-data SFT, synthetic-data SFT and adaptation variants.
- Local-first CLI, Python SDK, REST API, model registry, workers, and enterprise dashboard; reliable approvals and rollback.
- Strong provenance, data ownership, security and auditable results.

## Boundaries
The platform cannot independently modify proprietary hosted models through inference-only APIs. It is not a system for unbounded autonomous self-modification. Do not claim forgetting is solved, safety is guaranteed, or enterprise compliance certification exists. External providers are opt-in. Learning useful new facts is not guaranteed; publish negative and positive measured outcomes.

## Delivery
Working Python package and CLI, API and SDK, authentic demo, trained example adapter where lawful and feasible, tested registry/deployment/rollback, optional dashboard, benchmark harness and actual results, docs, Docker setup, CI, security and governance, GitHub-ready source tar/zip or repository. Record unvalidated hardware configurations, known limitations, and deferred capabilities.

## Target layout (evolve via ADR)
```
src/shift/{core,config,ingestion,datasets,knowledge,self_edit,adaptation,training,reinforcement,continual_learning,evaluation,rewards,registry,inference,deployment,storage,security,telemetry,workers,api,sdk,cli}/
```
Phase 08 (`0.2.0`) extends this modular monolith without breaking `0.1.0` contracts:
- Warm base-model + LRU multi-LoRA inference cache (and optional vLLM multi-LoRA backend) with SSE streaming (`src/shift/inference/`, `src/shift/api/`).
- Standalone `shift worker` process with PostgreSQL `SKIP LOCKED` job leases and pluggable local/S3 `ArtifactStore` (`src/shift/workers/`, `src/shift/storage/`).
- Modular domain/skill LoRA routing and Two-Tier Ephemeral Session LoRA TTT while serving—isolated per session with TTL, injection gates, and explicit graduation through `RegistryStore` (`src/shift/deployment/`, `src/shift/continual_learning/`).
```
dashboard/
configs/
examples/
benchmarks/
tests/{unit,integration,end_to_end,security}/
docs/{research,adr}/
scripts/
migrations/
.github/workflows/
pyproject.toml
Dockerfile
docker-compose.yml
.env.example
README.md
LICENSE
CITATION.cff
CONTRIBUTING.md
SECURITY.md
CHANGELOG.md
```
The current README is the instruction-pack entrypoint; preserve its onboarding guidance (move to docs/agent-workflow.md if needed) when replacing it with the software README. Do not create empty directories or fake implementations ahead of work.
