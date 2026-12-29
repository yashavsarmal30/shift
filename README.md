# Shift — Controlled Continual Learning Platform

Shift is an independent, open-source, self-hostable continual learning platform inspired by **SEAL** (*Self-Adapting Language Models*). Grounded in the original research by Adam Zweiger, Jyothish Pari, Han Guo, Ekin Akyürek, Yoon Kim, and Pulkit Agrawal: [Paper (arXiv:2506.10943v2)](https://arxiv.org/abs/2506.10943v2) · [Project post](https://jyopari.github.io/posts/seal) · [Upstream repository](https://github.com/Continual-Intelligence/SEAL).

> **Working name & status**: *Shift* is a working name (availability not claimed). Release status: **0.2.0 Release Candidate — local CPU & Docker/PostgreSQL profile verified (CUDA/QLoRA hardware, full-paper GPU runs, and hosted CI unvalidated)**. Documentation site: [yashavsarmal30.github.io/shift](https://yashavsarmal30.github.io/shift/).

## What Shift does

Authorized data → normalized versioned dataset → model-generated self-edit proposals → validated isolated LoRA candidates → held-out closed-book evaluation → gate-aware reward → ReST-EM-style outer editing policy → SQLite WAL registry → human approval → atomic deployment & rollback.

| Approach | Modifies weights? | Requires passage at inference? | Role in Shift |
| --- | --- | --- | --- |
| **RAG baseline** | No | Yes | Complementary comparison baseline (`retrieval_enabled=True`) |
| **Raw-data SFT** | Yes (LoRA adapter) | No | Baseline adaptation variant |
| **SEAL-inspired self-edit + ReST-EM** | Yes (isolated task + policy adapters) | No | Core inner adaptation + outer editing-policy loop |

## Quickstart (local Python 3.12 + uv)

```powershell
# 1. Core package + dev tools
uv sync --locked --python 3.12
uv run --locked shift doctor --config configs/local.toml --json

# 2. Optional CPU training + REST API / dashboard extras
uv sync --locked --extra train --extra api --python 3.12

# 3. Initialize local workspace and register a pinned local model snapshot
uv run --locked shift init --config configs/local.toml --create-admin-token
uv run --locked shift models register HuggingFaceTB/SmolLM2-135M-Instruct `
  --revision 12fd25f77366fa6b3b4b768ec3050bf629380bac `
  --snapshot-path models/SmolLM2-135M-Instruct `
  --sha256 5af571cbf074e6d21a03528d2330792e532ca608f24ac70a143f6b369968ab8c

# 4. Validate and ingest the MIT fictional knowledge dataset
uv run --locked shift ingest examples/knowledge --name depot-bulletins-v1

# 5. Run an isolated inner adaptation job (never promotes automatically)
uv run --locked shift adapt --dataset-root examples/knowledge --source-id d01 --split train --max-steps 4 --max-candidates 1

# 6. Approve, promote, check status, or roll back
uv run --locked shift approve <candidate_id> --actor reviewer
uv run --locked shift deploy <candidate_id> --actor deployer
uv run --locked shift status --json
uv run --locked shift rollback --actor deployer --reason "revert"

# 7. Launch authenticated FastAPI REST API + OpenAPI docs + connected admin console
uv run --locked shift serve --config configs/local.toml --allow-root examples/knowledge
# Open http://127.0.0.1:8000/dashboard and http://127.0.0.1:8000/docs
```

## Testing and verification

```powershell
uv run --locked ruff check src tests
uv run --locked ruff format --check src tests
uv run --locked python -m unittest discover -s tests/unit -v
uv run --locked python -m unittest discover -s tests/integration -v
uv build
```

## Architecture

- `src/shift/core/` — Versioned typed contracts (`SCHEMA_VERSION = "1.0.0"`), canonical SHA-256 and answer normalization helpers.
- `src/shift/ingestion/` — Text, Markdown, JSON, JSONL, CSV, directory, authorized feedback, HTML, opt-in SSRF-guarded HTTP REST, and optional PDF/PostgreSQL connectors; normalization, dedup, heuristic PII/injection filtering, conflict tracking.
- `src/shift/datasets/` — Immutable deterministic manifests and strict `train`/`reward`/`final` split isolation preventing QA leakage.
- `src/shift/inference/` — Trainable local vs inference-only provider interface, hardware inventory, pinned snapshot verification, closed-book evaluation.
- `src/shift/self_edit/` — ChatML 1-shot structured JSON proposal generation with strict allowlists, budgets, retry logging, and policy checks.
- `src/shift/training/` — Isolated CPU FP32 LoRA SFT verifying frozen base immutability, real optimizer steps, parameter L2 deltas, saved adapter digests, and clean disk reloads.
- `src/shift/rewards/` — Gate-aware reward scoring (rewards never override security/isolation/budget failures).
- `src/shift/reinforcement/` — Multi-candidate trials and ReST-EM-style outer editing-policy LoRA updates (separate lineage from task adapters).
- `src/shift/adaptation/` — Synthetic few-shot grid transformation workflow with allowlisted augmentations.
- `src/shift/continual_learning/` — Retention, forgetting, BWT/FWT metrics, bounded authorized replay buffer, stability regression gate, and auditable decision engine.
- `src/shift/knowledge/` — Complementary lexical RAG baseline (`retrieval_enabled=True`).
- `src/shift/registry/` — Thread-safe SQLite WAL registry with versioned migrations, checksum tamper rejection, strict lifecycle state machine, and atomic rollback.
- `src/shift/workers/` — Single-concurrency durable background worker with quotas, cancellation, and restart recovery.
- `src/shift/security/` — SHA-256 bearer-token auth, duty-separated RBAC, strict tenant isolation, secret redaction, and audit logging.
- `src/shift/api/` — FastAPI REST service, OpenAPI schema, and zero-build responsive HTML admin console (`/dashboard`).
- `src/shift/sdk/` — Zero-dependency stdlib Python SDK (`ShiftClient`).

## Inherited SEAL research code

The repository retains the pinned upstream research trees for provenance and reference:
- [general-knowledge](general-knowledge): Incorporating factual knowledge
- [few-shot](few-shot): Adapting to new tasks from few-shot examples

See [instructions](instructions/README.md) for the full instruction pack, [task ledger](instructions/PROGRESS.md) for verified task gates, [research mapping](instructions/docs/research/research-mapping.md) for paper-to-code traceability, [operations runbook](docs/operations.md) for backup/restore/rollback, and [CHANGELOG.md](CHANGELOG.md) for release notes.

## Known limitations

- **Not a claim of production readiness**: Validated on Windows 11 x64 CPU (Intel i5-1135G7, 16 GiB RAM, Python 3.12.14) with `SmolLM2-135M-Instruct`. GPU/CUDA/QLoRA, multi-node training, and full-scale SQuAD/ARC reproductions are unvalidated.
- **Docker / PostgreSQL**: Verified on Docker `29.7.2` with `postgres:16-alpine` (non-root `USER shift`, migrations v2, `PostgresRegistryStore` rollback, live `PostgresConnector`, restart persistence, and `pg_dump`/`psql` restore). Set `SHIFT_HOST_PORT` (default `8080`) if a port is reserved by Windows.
- **Pinned ML research advisories (resolved in `0.2.0`)**: Upgraded to `transformers==5.27.1`, `accelerate==1.16.0`, `peft==0.22.0`, `safetensors==0.8.0`, and `psycopg-pool==3.3.4`; `pip-audit` now reports **0 known vulnerabilities** across core, `api`, `connectors` (`pypdf==7.4.2`, `psycopg==3.3.11`), `dev`, and `train` extras.
- **Heuristic safety checks**: Regex PII and prompt-injection checks are imperfect and are not compliance certifications.
- **Forgetting is not solved**: Sequential adaptation metrics report forgetting and retention honestly; deletion of source records does not guarantee exact weight unlearning (use rollback/retraining).

## Phase 08 (`0.2.0`) status

Implemented & verified in local CPU + Docker/PostgreSQL profile ([Phase 08](instructions/phases/08-live-serving-and-production.md), [ADR 0004](docs/adr/0004-live-serving-modular-ttt.md)):
- **Warm multi-LoRA serving & SSE streaming (`P08-T01` — DONE)**: `WarmMultiLoRACache`, opt-in `VLLMMultiLoRAProvider`, SSE `stream=true`, SQL-backed `inference_metrics`, `/api/v1/cache/stats`, and extended `/metrics`.
- **Standalone `shift worker`, PG pooling & S3/local storage (`P08-T02` — DONE)**: `psycopg_pool`, forward-only `0002_phase08.sql` (schema v3), `SKIP LOCKED` leases/heartbeats/crash recovery, `shift-worker` Compose service, and `LocalArtifactStore` + SigV4 `S3ArtifactStore`.
- **CUDA/BF16/QLoRA code, zero-CVE ML stack & multi-metrics (`P08-T03` — BLOCKED on real GPU hardware)**: Dep upgrades, `batch_size > 1` collation, structured JSON + F1 + substring checks, and CPU regression verified; CUDA/QLoRA GPU run unrun on CPU-only host.
- **Modular domain LoRA library + hybrid RAG/LoRA router (`P08-T04` — DONE)** and **Two-Tier ephemeral session LoRA TTT + graduation + auth hardening + Serving UI (`P08-T05` — DONE)**.

## Licensing and citation

- Independent Shift platform code (`src/shift/`): **MIT License** ([LICENSE-SHIFT](LICENSE-SHIFT)).
- Inherited SEAL research code (`general-knowledge/`, `few-shot/`): **MIT License** ([LICENSE](LICENSE), Copyright (c) 2025 Adam Zweiger; see [THIRD_PARTY_NOTICES.md](THIRD_PARTY_NOTICES.md) for `marc` credit).
- Local example dataset (`examples/knowledge/`): **MIT License** ([examples/knowledge/LICENSE](examples/knowledge/LICENSE)).
- Model weights (`HuggingFaceTB/SmolLM2-135M-Instruct`, Apache-2.0): referenced by commit and kept outside git/distribution packages.
- Citation metadata: [CITATION.cff](CITATION.cff).

```bibtex
@misc{zweiger2025selfadaptinglanguagemodels,
  title={Self-Adapting Language Models},
  author={Adam Zweiger and Jyothish Pari and Han Guo and Ekin Aky{\"u}rek and Yoon Kim and Pulkit Agrawal},
  year={2025},
  eprint={2506.10943},
  archivePrefix={arXiv},
  primaryClass={cs.LG},
  url={https://arxiv.org/abs/2506.10943},
}
```
