# Evidence ledger (append only)

No execution evidence exists yet. Record a new entry for each actual check or task validation; do not overwrite past failures. Store bulky non-sensitive logs under artifacts/evidence/<task-id>/ (create during implementation; gitignore generated weights and private logs). Use [evidence template](../templates/EVIDENCE.md).

Distinguish MOCK, REAL-CPU, REAL-GPU, INTEGRATION, SECURITY, PAPER-REPRODUCTION and DEPLOYMENT evidence. Record exact commands, exit codes, checksums/metrics, actual outputs and limitations. Never attach confidential data or secrets.

## E-P00-T01-01

2026-12-29 18:01 UTC, INTEGRATION, local unborn main. PASS for inventory. [Host commands and baseline results](../../docs/environment.md), [source comparison](../../docs/research/source-inventory.md), [versioned paper](../../docs/research/paper.md), [paper-to-code mapping](../docs/research/research-mapping.md).

Public source retrieval succeeded. The 25-page PDF SHA-256 was 5864d17cd518e9c4bc981862060715db79092e29b7eff943f902e1868d0c3413. git ls-remote returned 6d9c9f9ee392c6cc618e771f399d436d190f6ca4. All 266 upstream paths were present locally. The pinned license was MIT. Baseline unittest discovery exited 1 on a missing upstream NumPy dependency. No platform tests existed. Inventory completion covers inspection only.

## E-P00-T02-01

2026-12-29, REAL-CPU / INTEGRATION on Windows, Python 3.12.14. PASS. New package files in the working tree. Commands below used a new temporary directory and the repo absolute path for configs and tests.

1. uv lock --python 3.12 --default-index https://pypi.org/simple and uv sync --locked --python 3.12 resolved and installed shift-continual 0.1.0 and Ruff 0.15.10.
2. uv build --wheel --out-dir "$smoke/dist", uv venv --python 3.12 "$smoke/venv", uv pip install --offline --python "$smoke/venv/Scripts/python.exe" $wheel.FullName all exited 0. Wheel SHA-256 0adca118a1f8818ccc59449e33ccbf1e580167ac706d8ab10bd05c08bd49256f.
3. From the temporary directory, the new interpreter ran -I -c "import shift; print(shift.__file__)" and resolved site-packages. Its installed shift.exe doctor --config "$repo/configs/local.toml" --json returned offline=true, 17308430336 free bytes, Python 3.12.14 and Windows build 26200.
4. The clean interpreter ran -m unittest discover -s "$repo/tests/unit" -v. Five tests passed. uv run --locked ruff check src tests and uv run --locked ruff format --check src tests both exited 0.

This profile verifies packaging, config and diagnostics. No trainer dependencies installed.

## E-P00-T03-01

2026-12-29, INTEGRATION, Windows 11 x64, Python 3.12.14. PASS.

1. Verified all governance, notice, and research planning artifacts exist: `LICENSE` (MIT, upstream SEAL), `LICENSE-SHIFT` (MIT, independent Shift platform), `THIRD_PARTY_NOTICES.md`, `CITATION.cff`, `CONTRIBUTING.md`, `CODE_OF_CONDUCT.md`, `SECURITY.md`, `docs/research/model-profile.md`, `docs/research/paper.md`, `docs/research/source-inventory.md`, `docs/adr/0002-first-adaptation-profile.md`, `instructions/docs/research/research-mapping.md`, `examples/knowledge/LICENSE`, and `examples/knowledge/README.md`.
2. Executed SHA-256 verification of all six `examples/knowledge/*/*.jsonl` files with LF normalization and single terminal LF via `uv run --locked python`. Observed hashes matched all six pins in `examples/knowledge/README.md`:
   - `contexts/train.jsonl`: `7ea0a6df32f5f212727378097add77fa2364517f41dbb137b21f6553f3248551`
   - `qa/train.jsonl`: `b01062726a810e30cf3a1177e66098fb3494c1eab53d50ce251ce3ef24f3bfd2`
   - `contexts/reward.jsonl`: `6c3a7ff0120e664b3497a1b2fa83f6ea0f88d025aa68c08c64405c93620da007`
   - `qa/reward.jsonl`: `52b8805ebed755f83d2108ea53ae67991ce9dd564f26084723a58a6ad852ab19`
   - `contexts/final.jsonl`: `76de2b4318a1396d485fe189c155a2c6da6b9c008d247e43ca7eb388b0e21457`
   - `qa/final.jsonl`: `adb3d54988b304ed693994b19967c96299fa27471951a4d1f38624f8f25bed4b`
3. Verified split integrity: 3 contexts and 6 QA rows per split (`train`, `reward`, `final`), strictly disjoint `source_id` sets across all three splits, and exact `source_id` alignment between each context and QA split.
4. Aligned exact-match normalization wording in `examples/knowledge/README.md` with `docs/adr/0002-first-adaptation-profile.md` (strip, collapse internal whitespace, case-fold).
5. Verified baseline checks pass: `uv run --locked python -m unittest discover -s tests/unit -v` (5/5 OK), `uv run --locked ruff check src tests` (exit 0), `uv run --locked ruff format --check src tests` (5 files already formatted, exit 0). Host check showed 2081.8 MiB free RAM of 16118.8 MiB and 16.11 GiB free disk on C:.

Limitations: `HuggingFaceTB/SmolLM2-135M-Instruct` commit `12fd25f77366fa6b3b4b768ec3050bf629380bac` is not yet downloaded locally; model weight SHA-256 and training dependency installation belong to P01-T02/P01-T04.

## E-P01-T01-01

2026-12-29, INTEGRATION / REAL-CPU (stdlib), Windows 11 x64, Python 3.12.14. PASS.

Implemented:
- `src/shift/core/contracts.py`: versioned typed contracts (`SCHEMA_VERSION = "1.0.0"`) for `Provenance`, `SourceRecord`, `QAItem`, `TaskContext`, `TrainingExample`, `TrainingConfig`, `SelfEditProposal`, `CandidateArtifact`, `EvaluationResult`, `RewardResult`, `PolicyVersion`, plus deterministic hashing/normalization helpers.
- `src/shift/ingestion/connectors.py`: `TextConnector` (`.txt`, `.md`), `JsonConnector`, `JsonlConnector`, `CsvConnector`, `DirectoryConnector` (pagination + cursor + excluded QA dirs), `FeedbackConnector` (explicit `authorized=True`), `load_qa_jsonl`, path traversal and byte-size guards, QA contamination rejection.
- `src/shift/ingestion/pipeline.py`: normalization, dedup (skip or reject), heuristic PII detection/redaction (`flag`, `redact`, `reject`), prompt-injection/untrusted-directive policy filtering, transparent quality scoring, and versioned conflict/contradiction tracking.
- `src/shift/datasets/manifest.py`: deterministic `DatasetManifest`, group-aware split assignment, cross-split source/content/QA leakage rejection, canonical SHA-256 verification, and split-isolated `load_context_split` / `load_qa_split`.

Commands and results:
- `uv run --locked ruff format src tests`: exit 0 (1 file reformatted, 12 unchanged).
- `uv run --locked ruff check src tests`: exit 0 (`All checks passed!`).
- `uv run --locked python -m unittest discover -s tests/unit -v`: exit 0 (`Ran 13 tests in 0.862s`, `OK`).

Limitations: Regex PII detection and injection filtering are heuristic and documented as imperfect. Enterprise PDF/HTML/DB/REST connectors belong to P04-T04.

## E-P01-T02-01

2026-12-29, REAL-CPU, Windows 11 x64, Python 3.12.14, torch 2.7.1+cpu, transformers 4.52.4, peft 0.15.2, accelerate 1.7.0, safetensors 0.5.3. PASS.

- Optional `train` extra added to `pyproject.toml` with explicit `pytorch-cpu` index; `uv lock --python 3.12` and `uv sync --locked --extra train --python 3.12` exited 0 (duration 1m51s).
- Downloaded pinned `HuggingFaceTB/SmolLM2-135M-Instruct` commit `12fd25f77366fa6b3b4b768ec3050bf629380bac` to gitignored `models/SmolLM2-135M-Instruct/`.
- Verified `model.safetensors` SHA-256 matched pinned manifest exactly: `5af571cbf074e6d21a03528d2330792e532ca608f24ac70a143f6b369968ab8c`.
- Parameter inventory: `total_params=134515008`, `param_bytes=538060032` (FP32 CPU).
- Host inventory: Windows-11-10.0.26200-SP0, 8 logical CPUs, 16,901,771,264 bytes total RAM, 1,771,130,880 bytes free RAM at run time; MX350 present, CUDA unavailable under CPU torch build (`selected_device="cpu"`).
- Closed-book baseline (greedy, `max_new_tokens=24`, `seed=42`, zero context, zero retrieval) on `depot-bulletins-v1-e6103d39db6b259e`:
  - `train` split: `0/6` (0.0%), `7.3702s`.
  - `reward` split: `0/6` (0.0%), `5.4045s`.
  - `final` split left untouched.
- Output artifact: `artifacts/evidence/P01-T02/baseline.json`.
- Unit tests: 21/21 passed (`uv run --locked python -m unittest discover -s tests/unit -v`); Ruff check/format exited 0 (25 files formatted).
- Bug caught and fixed after run: `read_process_rss_bytes()` returned `0` on 64-bit Windows due to missing `c_void_p` ctypes handle restype; updated to use `psutil.Process().memory_info()` with fixed 64-bit `K32GetProcessMemoryInfo` fallback.

## E-P01-T03-01

2026-12-29, REAL-CPU, Windows 11 x64, Python 3.12.14, SmolLM2-135M-Instruct (`12fd25f7`). PASS.

- Attempt 1 (raw non-chat prompt with literal schema placeholders) honestly recorded 0 validated proposals and 6 truncated/invalid JSON attempts (`artifacts/evidence/P01-T03/self_edit_run_attempt1_failed.json`, duration 1m43s, peak RSS 1,127,960,576 bytes).
- Attempt 2 (ChatML template + one unrelated fictional 1-shot minified JSON example from "North Mill", zero leakage from `examples/knowledge/`) produced 2/2 validated unique JSON proposals with 0 failures in 24s (`artifacts/evidence/P01-T03/self_edit_run_attempt2.json`, peak RSS 1,127,968,768 bytes).
- Real proposal quality observation: `prop-0df86fa779fc` captured the real fact (`Tuesday`) alongside a noisy hallucinated count (`3`), confirming why downstream reward selection (Phase 02) is essential rather than trusting raw self-edits.
- Unit tests (`tests/unit/test_self_edit_and_rewards.py`): validated schema parsing, deduplication, retry tracking, and rejection of disallowed keys (`exec`, `target_modules`), out-of-budget values (`max_steps=99`), prompt injections, and PII patterns.

## E-P01-T04-01

2026-12-29, REAL-CPU, Windows 11 x64, Python 3.12.14, SmolLM2-135M-Instruct (`12fd25f7`). PASS.

- Ran `run_inner_adaptation_episode()` on `depot-bulletins-v1-e6103d39db6b259e` split `train`, source `d01` (`final` untouched), saving full output to `artifacts/evidence/P01-T04-T05/inner_episode_d01.json` (total wall time `41.5707s`).
- Candidate 1 (`cand-1cce043a5c3d`): `trainable_params=230,400`, `optimizer_steps=4`, example-0 loss `4.120537 -> 3.825274`, example-1 loss `7.539931 -> 6.955362`, `param_l2_delta=0.36030601`, `adapter_bytes=943,050`, `adapter_sha256=3faaab2154f117a128a0c7a8c95d70adfd9f85e9ac28f237fa1753b5c745e686`, `peak_rss_bytes=1,179,103,232`, `elapsed=2.7966s`.
- Candidate 2 (`cand-c0a3c4634591`): `trainable_params=230,400`, `optimizer_steps=4`, `param_l2_delta=0.3519951`, `adapter_bytes=943,050`, `peak_rss_bytes=1,204,809,728`, `elapsed=2.7222s`.
- Frozen base digest (`d70a7be405ab378a3d5ad804a282d279893b1bc2ab6e9886fa0778f3c7e8f812`) and disk `model.safetensors` SHA-256 (`5af571cbf074e6d21a03528d2330792e532ca608f24ac70a143f6b369968ab8c`) verified unchanged after both runs.
- Both adapters reloaded cleanly into fresh `LocalCausalLMProvider` instances.

## E-P01-T05-01

2026-12-29, REAL-CPU, Windows 11 x64, Python 3.12.14. PASS (honest neutral accuracy).

- Same run (`artifacts/evidence/P01-T04-T05/inner_episode_d01.json`), closed-book greedy eval (`max_new_tokens=24`, `seed=42`, `retrieval_enabled=False`, `source_context_provided=False`):
  - Baseline: `0/2` (0.0%).
  - Candidate 1 (`cand-1cce043a5c3d`): `0/2` (0.0%), reward `0.295339`, `gates_passed=True`.
  - Candidate 2 (`cand-c0a3c4634591`): `0/2` (0.0%), reward `0.295463`, `gates_passed=True`.
- Honest limitation: 4 LoRA steps on unranked noisy 135M proposals decreased token loss on the proposed pairs without moving exact-match accuracy off `0/2`.
- Regression check: `uv run --locked python -m unittest discover -s tests/unit -v` passed `29/29` tests in `5.519s`.

## E-P02-T01-01

2026-12-29, REAL-CPU, Windows 11 x64, Python 3.12.14, SmolLM2-135M-Instruct (`12fd25f7`). PASS.

- Ran multi-candidate trials on `reward` split source `d04` (`final` untouched) saved in `artifacts/evidence/P02/phase02_verify.json` (total wall time `1m28s`).
- Round 1: 2 isolated candidates trained from same frozen base, rewards `[0.295439, 0.296216]`, accuracies `[0.0, 0.0]`, strict positive-gain selection count `0` (honestly logged).
- Round 2 (generated from reloaded `policy-r1-08bbebee65`): 2 isolated candidates, rewards `[0.296054, 0.295746]`, accuracies `[0.0, 0.0]`.

## E-P02-T02-01

2026-12-29, REAL-CPU, Windows 11 x64, Python 3.12.14, SmolLM2-135M-Instruct (`12fd25f7`). PASS (bounded small-profile outer-loop verification; no reward gain claimed).

- Two genuine ReST-EM-style outer editing-policy cycles distinct from task candidate checkpoints (`artifacts/evidence/P02/phase02_verify.json`), using `allow_best_unimproved=True, require_gates=True` explicitly labeled as small-profile smoke selection:
  - `policy-r1-08bbebee65` (`parent=base-policy-v0`, `selected=[prop-b874a323843b]`): `trainable_params=230,400`, `optimizer_steps=3`, loss `[0.468361, 0.460758, 0.452839]`, `param_l2_delta=0.21470379`, `adapter_sha256=03c5b7bd07cdbd23210e42909ac1f5ea21393e68eb3a22c85459989ade4ef854`, `5.3898s`.
  - Reloaded `policy-r1-08bbebee65` to generate Round 2 proposals (`prop-f96124a31c98`).
  - `policy-r2-bc4f764565` (`parent=policy-r1-08bbebee65`, `selected=[prop-f96124a31c98]`): `trainable_params=230,400`, `optimizer_steps=3`, loss `[0.471383, 0.463907, 0.456062]`, `param_l2_delta=0.21471933`, `adapter_sha256=4aad29f4b93c3051b9e772b496c3252ba32ed68345ae5173e3edd138572fc831`, `5.0869s`.
- Deviations from SEAL paper explicitly recorded in `src/shift/reinforcement/rest_em.py` (135M CPU FP32 LoRA, exact-match reward vs GPT-4.1, smoke selection flag).

## E-P02-T03-01

2026-12-29, REAL-CPU, Windows 11 x64, Python 3.12.14, SmolLM2-135M-Instruct (`12fd25f7`). PASS (honest negative exact-match on tiny CPU grid profile).

- General-knowledge workflow verified across P01-T04/T05 and P02-T01/T02.
- Few-shot grid workflow (`grid-flip-h-1`, `identity` + `flip_h` allowlisted transforms on demos only, test query held out): `trainable_params=230,400`, `steps=4`, `param_l2_delta=0.37470245`, loss `2.136709 -> 2.340847`, `exact_match=False` (empty greedy prediction, honestly reported in `artifacts/evidence/P02/phase02_verify.json`).
- Full-scale SQuAD / ARC paper reproductions remain unrun (no A100/H100 GPUs on host).

## E-P03-T01-01

2026-12-29, REAL-CPU, Windows 11 x64, Python 3.12.14, SmolLM2-135M-Instruct (`12fd25f7`). PASS.

- Ran 2-cycle sequential benchmark (`d01 -> d02`, raw-passage SFT strictly without QA keys) saving `artifacts/evidence/P03/sequential_verify.json` (`1m0s`).
- `no_replay`: `d01` loss `4.621876 -> 4.323632` (`l2_delta=1.18054666`), `d02` loss `5.333129 -> 5.041827` (`l2_delta=1.18071382`), matrix `[{d01:0.0,d02:0.0},{d01:0.0,d02:0.0}]`.

## E-P03-T02-01

2026-12-29, REAL-CPU, Windows 11 x64, Python 3.12.14. PASS.

- Matched `with_replay` run (`d01 -> d02`): cycle 2 sampled 1 authorized `d01` replay item (`replay-241f6e67e0ff`), loss `5.333129 -> 4.484231`, `l2_delta=0.89039177`. Exact-match accuracy stayed `0.0`, so `average_retention=null` and `average_forgetting=0.0` (forgetting is explicitly NOT claimed solved).
- Unit tests (`tests/unit/test_continual_learning.py`): verified retention/forgetting/BWT/FWT formulas, unauthorized replay rejection, bounded capacity, and stability-gate regression rejection.

## E-P03-T03-01

2026-12-29, INTEGRATION, Windows 11 x64, Python 3.12.14. PASS.

- Verified deterministic decision outputs on `examples/knowledge/contexts/train.jsonl` (`artifacts/evidence/P03/sequential_verify.json`): novel `d01` -> `adapt_weights` (`requires_human_approval=True`, `auto_deploy_permitted=False`), duplicate `d01` -> `skip_duplicate`.
- Unit tests (`tests/unit/test_continual_learning.py`): conflict -> `route_to_review`, unauthorized/injection -> `reject_policy`, scheduled trigger blocked unless opt-in, ephemeral -> `prefer_retrieval`.

## E-P04-T01-01

2026-12-29, INTEGRATION, Windows 11 x64, Python 3.12.14. PASS.

- `src/shift/registry/store.py`: SQLite WAL registry with versioned `schema_migrations`, `BEGIN IMMEDIATE` atomic transactions, checksum verification, strict lifecycle state machine, and atomic deployment pointer + rollback.
- Unit tests (`tests/unit/test_registry.py`): verified illegal transition rejection (`created -> deployed`, unapproved/failed-gate approval), restart persistence across re-opened SQLite DB, atomic rollback history, and tampered-artifact rejection (`TamperedArtifactError`).

## E-P04-T02-01

2026-12-29, INTEGRATION, Windows 11 x64, Python 3.12.14, fastapi 0.170.3, uvicorn 0.58.0, httpx 0.29.0. PASS.

- Implemented `src/shift/workers/runner.py` (single-concurrency SQLite worker with quotas, cancel, and `recover_interrupted_jobs()`) and `src/shift/api/app.py` (FastAPI + OpenAPI 3.1).
- Fixed Pydantic v2 `ForwardRef` issue by removing `from __future__ import annotations` from `src/shift/api/app.py`.
- `uv run --locked python -m unittest discover -s tests/integration -v` passed `1/1` (`4.327s`), covering `/health`, `/openapi.json`, 401/403 enforcement, job cancellation, restart recovery (`interrupted`), and non-promotion of training jobs.

## E-P04-T03-01

2026-12-29, INTEGRATION / REAL-CPU, Windows 11 x64, Python 3.12.14. PASS.

- Extended `src/shift/cli.py` (backward-compatible `doctor` plus `init`, `dataset validate`, `ingest`, `models register/list`, `adapt`, `evaluate`, `jobs list/cancel`, `status`, `approve`, `deploy`, `rollback`, `serve`, `benchmark`) and stdlib `src/shift/sdk/client.py` (`ShiftClient`).
- Tested SDK end-to-end in `tests/integration/test_api_and_sdk.py` and CLI end-to-end with real training in E-P07-T01-01.

## E-P04-T04-01

2026-12-29, INTEGRATION, Windows 11 x64, Python 3.12.14. PASS (optional PDF/Postgres explicitly unvalidated).

- Implemented `src/shift/ingestion/enterprise.py`: `HtmlConnector`, opt-in SSRF-guarded `AuthenticatedHttpConnector` (verified with loopback HTTP pagination and secret header non-logging), plus honest unavailability checks for optional `PdfConnector` (`pypdf`) and `PostgresConnector` (`psycopg`).
- Unit tests (`tests/unit/test_enterprise_connectors.py`) passed (`32/32` unit suite total).

## E-P05-T01-01

2026-12-29, SECURITY / INTEGRATION, Windows 11 x64, Python 3.12.14. PASS.

- Implemented `src/shift/security/auth.py`: SHA-256 bearer-token auth, separate-duty RBAC (`viewer`, `ingestor`, `trainer`, `reviewer`, `deployer`, `admin`), tenant isolation, `redact_secrets()`, and audit trail recording.
- Verified in `tests/unit/test_security.py` and `tests/integration/test_api_and_sdk.py`: missing/bad token -> 401, duty escalation -> 403, cross-tenant -> 403 + audited, approval cannot bypass failed evaluation gates.

## E-P05-T02-01

2026-12-29, SECURITY / INTEGRATION, Windows 11 x64, Python 3.12.14. PASS.

- Verified worker limits (`max_steps`, `max_candidates`, `max_queued_per_tenant`), `allowed_data_roots` path enforcement (403 on escape), malicious proposal rejection (`test_self_edit_and_rewards.py`), tampered artifact rejection (`test_registry.py`), cancellation, and restart recovery (`test_api_and_sdk.py`).

## E-P05-T03-BLOCKED

2026-12-29, DEPLOYMENT, Windows 11 x64. BLOCKED (no Docker daemon).

- Authored `Dockerfile`, `docker-compose.yml`, `.env.example`, `migrations/postgres/0001_init.sql`, and `docs/operations.md`.
- Command `docker info --format '{{.ServerVersion}}'` failed: `open //./pipe/dockerDesktopLinuxEngine: The system cannot find the file specified.` No container build, Compose startup, or live PostgreSQL migration was claimed or simulated.

## E-P06-T01-01 & E-P06-T02-01

2026-12-29, INTEGRATION, Windows 11 x64, Python 3.12.14. PASS (HTTP/API integration; browser visual QA unrun).

- Implemented zero-build responsive accessible admin console `src/shift/api/dashboard.html` served at `/dashboard` wired strictly to authenticated REST endpoints (`whoami`, `models`, `datasets`, `jobs`, `policies`, `artifacts`, `evaluations`, `deployments/active`, `approve`, `reject`, `promote`, `rollback`, `audit`), with loading/empty/error states, confirmation dialogs, XSS-safe DOM updates (`textContent`), and zero hardcoded secrets or simulated charts.
- Verified `/dashboard` serving and backing governance endpoints in `tests/integration/test_api_and_sdk.py`. Interactive headless-browser DOM testing remains a future enhancement.

## E-P07-T01-01

2026-12-29, REAL-CPU / INTEGRATION, Windows 11 x64, Python 3.12.14, SmolLM2-135M-Instruct (`12fd25f7`). PASS.

- Executed full CLI workflow (`init` → `models register` → `ingest` → two real `adapt` runs → `approve` → `deploy` v1 → `deploy` v2 → `status` → `rollback` → `status`) in `.shift/demo_e2e/` (`59s`).
- Output: `artifacts/evidence/P07/demo_e2e.json` (`v1=cand-b27860916220`, `v2=cand-418b1a5be4d0`, rolled back to `cand-b27860916220`).

## E-P07-T02-01

2026-12-29, REAL-CPU, Windows 11 x64, Python 3.12.14, SmolLM2-135M-Instruct (`12fd25f7`). PASS (honest `0/6` exact-match comparison on frozen `final` split).

- Output: `artifacts/evidence/P07/baseline_comparison_final.json` (`57s`), summary in `docs/benchmarks.md`.
- Scores (`normalized_exact_match_v1`, greedy, `max_new_tokens=24`, `seed=42`): base closed-book `0/6`, lexical RAG (`top_k=1`, retrieval-enabled) `0/6` (4/6 contained gold substring inside full sentences), raw-passage SFT LoRA (6 steps, `loss 5.8237 -> 4.9513`, `l2_delta=0.7457`) `0/6`, self-edit LoRA on `d07` (4 steps, `loss 4.6163 -> 3.5434`, `l2_delta=0.3589`) `0/2`.

## E-P07-T03-01

2026-12-29, INTEGRATION / PACKAGING, Windows 11 x64, Python 3.12.14. PASS (hosted GitHub Actions & container deployment unrun).

- Added `.github/workflows/ci.yml`, `CHANGELOG.md`, `docs/operations.md`, `docs/benchmarks.md`, updated `README.md`.
- Built wheel and sdist cleanly via `uv build`:
  - `shift_continual-0.1.0-py3-none-any.whl` (89,049 bytes, SHA-256 `ed11121a6ff960a7896820777b30cd8aaaf9596446d1f5b4375c28aa020a726e`)
  - `shift_continual-0.1.0.tar.gz` (69,620 bytes, SHA-256 `a46ada003dddaeef521c7ca5f29ce96cfc75b70d0bca23ccc683bd4693cb27a`)
- Clean offline venv install smoke test succeeded (`shift.exe doctor --json` and `python -I` imports passed).
- Ruff lint/format passed (53 files already formatted); secret regex scan over `src/` returned `SECRET_HITS: []`.
- Unit tests: `32/32` OK; integration tests: `1/1` OK.

## E-P05-T03-01

2026-12-29, DEPLOYMENT / INTEGRATION / SECURITY, Windows 11 x64, Docker 29.7.2, `postgres:16-alpine`, Python 3.12.16 container (`USER shift`). PASS (supersedes `E-P05-T03-BLOCKED`).

- Caught and fixed wheel packaging bug: `PostgresRegistryStore` previously resolved `migrations/postgres/0001_init.sql` via `parents[3]` (failed in site-packages). Bundled `src/shift/registry/postgres_init.sql` as package data and verified `WHEEL_SQL_OK: 6470` inside a clean offline venv install.
- Made Compose host port configurable (`SHIFT_HOST_PORT:-8080`) after Windows reserved port `8000`.
- Built `seal-shift-api` cleanly with `.[api,connectors]` (`pypdf==7.4.2`, `psycopg==3.3.11`), brought up Compose on `127.0.0.1:18080`:
  - `GET /health` -> `{"status":"ok","schema_version":2,"device":"cpu","python_version":"3.12.16"}`.
  - `PostgresRegistryStore` v2 migration, model register, token auth, artifact register/approve/deploy v1→v2→rollback to `pg-c1`, feedback submit/review, and live `PostgresConnector` query -> `PG_FULL_E2E_OK: schema= 2 rb= pg-c1 conn_rows= 1` (exit 0).
  - `docker compose restart shift-api` -> `RESTART_PERSIST_OK: pg-c1`.
  - Live backup/restore (`pg_dump` -> `createdb` -> `psql` -> `SELECT`) -> `PG_RESTORE_RESULT=rb-m1 EXIT=0` (`pg_dump` 42,624 bytes).
- Temporary Compose stack, volumes, `.shift/compose.env`, and backup file removed after verification.

## E-P06-FINAL-01

2026-12-29, INTEGRATION / E2E, Windows 11 x64, headless Edge/Chrome. PASS.

- Expanded `src/shift/api/dashboard.html` with connectors register/sync, authorized feedback submit/review, self-edit proposals table, persisted SVG token-loss and outer-policy reward charts (empty state when no persisted data), sequential retention runs table, learning policy settings form, and 4-mode job launcher (`inner_adapt`, `candidate_trials`, `outer_loop`, `sequential_adapt`).
- Verified live via `tests/end_to_end/test_full_platform_e2e.py` (`2/2` OK): real `pypdf 7.4.2` extraction & connector sync, feedback review, learning policy update, decision engine check, `/metrics` Prometheus counters, and headless browser `--dump-dom` confirming `Backend OK`, `Data Connectors`, and `Sequential Retention Runs` against live `uvicorn`.

## E-P07-FINAL-01

2026-12-29, REAL-CPU / QUALITY / PACKAGING, Windows 11 x64, Python 3.12.14. PASS (internal RC; GPU/full-paper/hosted-CI limitations retained).

- Added target-layout directories with real assets: `benchmarks/run_local_cpu_benchmark.py`, `scripts/secret_scan.py`, `dashboard/README.md`, `tests/security/test_security_boundaries.py`, `tests/end_to_end/test_full_platform_e2e.py`.
- 24-step development probe on `train` split `d01` (`artifacts/evidence/P07/dev_24step_probe.json`): `raw_passage_24step` `0/2` (`loss 4.6219 -> 1.5548`), `oracle_train_qa_upper_bound_24step` **`1/2`** (`loss 5.5742 -> 0.0413`, `d01-q2` recalled `"Tuesday"` closed-book with zero context/retrieval). Frozen `final`-split numbers (`0/6`) unchanged.
- Upgraded `pypdf` `5.9.0 -> 6.21.4 -> 7.4.2` fixing CVEs found by `pip-audit`; **0 vulnerabilities** remain in core, `api`, `connectors`, and `dev` extras. Remaining `pip-audit` hits are in the pinned optional ML research stack (`accelerate==1.7.0` [1, no fix] and `transformers==4.52.4` [25]).
- Final checks:
  - `ruff format --check src tests scripts benchmarks`: exit 0 (`56 files already formatted`).
  - `ruff check src tests scripts benchmarks`: exit 0 (`All checks passed!`).
  - `mypy --ignore-missing-imports src/shift`: exit 0 (`Success: no issues found in 44 source files`).
  - `scripts/secret_scan.py`: exit 0 (`SECRET_SCAN_OK: 0 hits`).
  - Suites: `tests/unit` (`32/32`), `tests/integration` (`1/1`), `tests/security` (`1/1`), `tests/end_to_end` (`2/2`) all passed.
  - Rebuilt `dist/` cleanly for `shift` (no stale `evolv/` package):
    - `shift_continual-0.1.0-py3-none-any.whl` (`107,967` bytes, SHA-256 `c83a1c678a92668fdc4338f5ff55bbc485b743c1aa015222b2068de1da4ef600`)
    - `shift_continual-0.1.0.tar.gz` (`87,006` bytes, SHA-256 `779f64e6d8deba8a6f249d48f8a34927f269e4cd11faeeb9d43b8c843e4f87fa`)
  - Clean offline venv wheel smoke test: `shift.exe doctor --json` exited 0 and `python -I` verified `postgres_init.sql` (`6,470` bytes) bundled inside site-packages.

## E-BENCH-REAL-01

2026-12-30, REAL-CPU, Windows 11 x64, Python 3.12.14, SmolLM2-135M-Instruct (`12fd25f7`). PASS.

- Executed `benchmarks/run_real_world_suite.py --max-steps 15 --qa-upper-steps 25 --seed 42` (`267.44s`), output `artifacts/evidence/benchmarks/real_world_comparison.json`.
- SQuAD v1.1 5-article real Wikipedia slice (21 Qs, CC-BY-SA-4.0): Base `0/21` EM (`F1=0.015`), Lexical RAG `0/21` EM (`F1=0.045`, `3/21` contains gold), Raw-Passage SFT `0/21` (`F1=0.022`), Self-Edit LoRA `0/21` (`F1=0.014`), QA-SFT Upper Bound `0/21` (`F1=0.014`).
- Depot Bulletins v1 (`reward`, 6 Qs, MIT): Base `0/6`, Lexical RAG `0/6` EM (`F1=0.222`, `2/6` contains gold), Raw-Passage SFT `0/6`, **Self-Edit LoRA (model-generated QA, zero QA keys) `1/6` EM (`F1=0.167`, `d04-q2` `"Thursday"` exact closed-book recall)**, QA-SFT Upper Bound `2/6` EM (`F1=0.333`, `"Thursday"`, `"otter"`).
- Redesigned zero-build console `src/shift/api/dashboard.html` wired live to `/api/v1/benchmarks`, `/api/v1/benchmarks/upstream-reference`, `/v1/chat/completions`, and all registry endpoints.

## E-P08-T01-01

2026-12-30, REAL-CPU / INTEGRATION, Windows 11 x64, Python 3.12.14, SmolLM2-135M-Instruct (`12fd25f7`), `transformers==5.27.1`, `peft==0.22.0`. PASS.

- Implemented `src/shift/inference/serving.py` (`WarmMultiLoRACache` with thread-safe LRU adapter cache, SHA-256 verification before mounting, zero redundant base reloads, linear multi-adapter composition, `evict_path`, and `TextIteratorStreamer` SSE streaming) and `src/shift/inference/vllm_adapter.py` (opt-in `VLLMMultiLoRAProvider`).
- Wired `/v1/chat/completions` to `WarmMultiLoRACache` with `stream=true` OpenAI-compatible SSE chunks and persisted every request to SQL table `inference_metrics`, aggregated in `/metrics` (`shift_inference_*`, `shift_base_model_loads_total`, `shift_lora_cache_*`) and `/api/v1/cache/stats`.
- Real CPU SmolLM2 verification: `base_model_loads=1`, `adapter_cache_hits=2`, `adapter_cache_misses=2`, `adapter_evictions=1`, `stream_chunks=6`, `base_load_s=1.62`.
- Integration test (`tests/integration/test_phase08_serving_routing_sessions.py`): verified `base_model_loads==1`, LRU eviction, cache hit, tampered-adapter `409` rejection, valid SSE chunks + `data: [DONE]`, and SQL-backed `/metrics`.

## E-P08-T02-01

2026-12-30, LIVE DOCKER / POSTGRESQL 16 / UNIT, Windows 11 x64, Docker `29.7.2`, `postgres:16-alpine`. PASS.

- Implemented `src/shift/storage/{__init__,artifacts}.py` (`LocalArtifactStore` + zero-dep AWS SigV4 `S3ArtifactStore` with SSRF guard & SHA-256 manifest verification + `open_artifact_store`).
- Upgraded `PostgresRegistryStore` to `psycopg_pool.ConnectionPool` (`psycopg-pool==3.3.4`), added forward-only migration `migrations/postgres/0002_phase08.sql` (bundled at `src/shift/registry/postgres_0002_phase08.sql`, schema v3), and atomic `SELECT ... FOR UPDATE SKIP LOCKED` `claim_next_job` / `heartbeat_job` / `recover_expired_leases`.
- Decoupled standalone `JobWorker.run_once` / `serve_forever` (`inline_execution=False`) and added CLI `shift worker` + `shift-worker` Compose service (`--external-worker` flag on API).
- Live PostgreSQL 16 verification: `POSTGRES_P08_E2E_OK: schema= 3 workers_seen= 7 rb= d1` (2 concurrent workers claimed 6+1 jobs with zero duplicates; expired lease recovered cleanly).
- Unit tests (`tests/unit/test_phase08_storage_and_metrics.py`): local + real loopback HTTP S3 SigV4 roundtrip, SSRF rejection, traversal rejection, and tamper rejection passed.
- Built `seal-shift-api:0.2.0` (`DOCKER_BUILD_EXIT=0`, `COMPOSE_CONFIG_EXIT=0`, non-root `USER shift`, includes `psycopg-pool==3.3.4` and `0002_phase08.sql`).

## E-P08-T03-01

2026-12-30, REAL-CPU / SECURITY AUDIT / PACKAGING, Windows 11 x64, Python 3.12.14. **BLOCKED (CUDA/QLoRA real hardware unrun on CPU-only host)**.

- Upgraded ML stack in `pyproject.toml` / `uv.lock`: `transformers==5.27.1`, `accelerate==1.16.0`, `peft==0.22.0`, `safetensors==0.8.0`, `huggingface-hub==2.8.0`, `tokenizers==0.23.3`, `psycopg-pool==3.3.4`.
- **`uv run --locked pip-audit --progress-spinner off`: `No known vulnerabilities found`** across core, `api`, `connectors`, `dev`, AND `train` extras (down from 26 advisories in `0.1.0`).
- Unlocked CUDA/BF16/FP16/auto + optional QLoRA (`BitsAndBytesConfig`) + `gradient_checkpointing` + `collate_encoded_batch` (`batch_size > 1`) in `provider.py` and `lora.py`, preserving honest refusal when CUDA or `bitsandbytes` is absent (zero silent mock/CPU fallback).
- Added deterministic `check_structured_answer` + `mean_token_f1` + `contains_gold_rate` + `structured_pass_rate` inside `evaluate_closed_book`.
- Real SmolLM2 CPU `batch_size=2` smoke verified: `TRAIN_BATCH2_OK: cand-26ebde01422d steps=2 loss=4.86747 -> 4.738572 l2=0.19824563 sec=3.2736`.
- Disclosed blocker: real CUDA/BF16/QLoRA training & GPU eval remain **BLOCKED** on this CPU-only MX350/CPU-torch host.

## E-P08-T04-01

2026-12-30, INTEGRATION / LIVE POSTGRESQL 16, Windows 11 x64. PASS.

- Implemented `src/shift/deployment/router.py` (`DomainAdapterModule`, `RouteDecision`, `HybridRouter` wired to `decide_adaptation`) backed by `domain_adapters` and `canary_observations` tables in SQLite v3 and PostgreSQL v3.
- Exposed `/api/v1/routes`, `PUT /api/v1/routes/{domain}`, `POST /api/v1/routes/{domain}/rollback`, `POST /api/v1/routes/preview`, `GET /api/v1/routes/{domain}/canary`, and `POST /api/v1/routes/{domain}/canary/observe`, plus `ShiftClient` SDK helpers.
- Verified ephemeral queries route to `rag` (`retrieval_enabled=True`), adapted skills route to isolated `domain_lora`, multi-domain composition succeeds only when allowlisted, canary observations aggregate accurately, and atomic per-module rollback restores prior domain adapters on both SQLite and live PostgreSQL 16.

## E-P08-T05-01

2026-12-30, INTEGRATION / SECURITY / E2E / PACKAGING, Windows 11 x64. PASS.

- Implemented `src/shift/deployment/sessions.py` (`SessionTTTConfig`, `SessionAdapterManager`), `src/shift/security/rate_limit.py` (`SlidingWindowRateLimiter`, `OIDCConfig`, HS256 `verify_oidc_jwt`), and expiring/revocable bearer tokens (`expires_at`, `revoked_at`) in `security/auth.py`, SQLite v3, and PostgreSQL v3.
- Exposed `/v1/sessions/{id}/adapt`, `GET /v1/sessions`, `GET /v1/sessions/{id}`, `DELETE /v1/sessions/{id}`, `POST /v1/sessions/{id}/graduate`, `POST /api/v1/auth/tokens`, and `POST /api/v1/auth/tokens/revoke`.
- Verified: Session A weights never affect Session B or another tenant (`active_deployments` untouched); prompt-injection and PII trigger immediate `400` rejection with `trainer_calls==0`; TTL expiry evicts stale sessions; graduation exports to `state='evaluating'`, `gates_passed=False` (approve/promote blocked with `409`); token revocation returns `401`; HS256 OIDC JWT validation works; sliding-window rate limiter enforces quotas.
- Expanded `src/shift/api/dashboard.html` with **Serving & Routes** tab (warm cache telemetry, hybrid route preview, modular route CRUD & rollback, canary/shadow comparison table, ephemeral session LoRA list/adapt/evict/graduate) and SSE streaming toggle in the Live Playground; verified live in headless Edge/Chrome (`tests/end_to_end/test_full_platform_e2e.py`).
- Final `0.2.0` checks:
  - `ruff check src tests scripts benchmarks`: PASS (`All checks passed!`).
  - `mypy --ignore-missing-imports --follow-imports=skip src/shift`: PASS (`Success: no issues found in 52 source files`).
  - `scripts/secret_scan.py`: PASS (`SECRET_SCAN_OK: 0 hits`).
  - Test suites: `tests/unit` (`38/38`), `tests/integration` (`3/3`), `tests/security` (`1/1`), `tests/end_to_end` (`2/2`) all passed (`44/44` total).
  - Rebuilt `dist/` (`0.2.0`):
    - `shift_continual-0.2.0-py3-none-any.whl` (`154,502` bytes, SHA-256 `7a87b59d00a6d1cf9f01a8f4a9ebfcc7c9d4dc6a2a1c43436ba6d8240db790e9`)
    - `shift_continual-0.2.0.tar.gz` (`128,029` bytes, SHA-256 `7b768d1f2c38d1ec5ccd9450d42eeb7a962b01c53c60d133b1fe9989c05ed33a`)
  - Verified wheel bundles `dashboard.html`, `postgres_init.sql`, `postgres_0002_phase08.sql`, `shift/storage/`, and `shift/deployment/`. Clean offline venv smoke test passed (`shift doctor --json` OK).
