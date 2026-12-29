# ADR 0004 — Warm multi-LoRA serving, modular adapter routing, and two-tier live session self-editing

- Status: accepted (local CPU & Docker/PostgreSQL verified; CUDA/QLoRA hardware run pending)
- Date: 2026-12-30
- Task: P08-T01 .. P08-T05
- Context and constraints:
  - In `0.1.0` (`P00`–`P07`), `/v1/chat/completions` instantiates a fresh `LocalCausalLMProvider` per request (reloading and re-hashing `model.safetensors` from disk), `JobWorker` runs in-process threads tied to the API server, training/inference are locked to `device="cpu"`, `active_deployments` stores only one active adapter per `(tenant, slot)`, and `transformers==4.52.4` / `accelerate==1.7.0` carry known advisories.
  - Evaluating `Towards Self-Editing Models: Part 1` (`self-edit-part1`) alongside Test-Time Training (TTT) literature shows a sharp reliability split between **modular subroutine adapters** (feasible and forgetting-reducing) vs. **unconstrained token-driven structural edits** and **differentiable architecture morphing** (unstable and incompatible with standard Hugging Face / PEFT / vLLM runtimes).
  - Non-negotiable project invariants forbid mutating active production model artifacts directly from live traffic, bypassing evaluation/human approval, or weakening tenant/security isolation.
- Evidence and verified sources:
  - `self-edit-part1`: Jyo Pari, *Towards Self-Editing Models: Part 1* (Jan 19, 2025), https://jyopari.github.io/posts/self-edit-part1 (modular networks, token-driven updates, differentiable edits).
  - SEAL: Zweiger et al., *Self-Adapting Language Models*, arXiv:2506.10943v2 (`docs/research/paper.md`).
  - Dynamic LoRA serving & Test-Time Training: *No Time Like the Present: Agentic Test-Time Training for LLM Agents* (`aTTT`, vLLM runtime LoRA API), *Query-Conditioned Test-Time Self-Training (`QueST`)*, *TTT Layers* (`arXiv:2407.04620`, `arXiv:2512.23675`), *Titans* (`arXiv:2501.00663`), *Text-to-LoRA* (`arXiv:2506.06105`), *Doc-to-LoRA* (`arXiv:2602.15902`).
  - Local codebase findings: `src/shift/api/app.py`, `src/shift/inference/provider.py`, `src/shift/training/lora.py`, `src/shift/workers/runner.py`, `src/shift/registry/postgres.py`, `instructions/state/BLOCKERS.md`.
- Options and tradeoffs:
  1. **Direct in-place mutation of the active serving adapter/weights during inference:** Lowest plumbing effort, unacceptable risk of prompt-injection weight poisoning, multi-tenant leakage, runaway drift, and zero rollback granularity. Rejected.
  2. **Differentiable architecture morphing / custom TTT-layer backbone (`self-edit-part1` / `Titans`):** High research novelty, breaks compatibility with all standard Hugging Face checkpoints, PEFT LoRA, and production inference servers. Deferred / out of scope.
  3. **Two-Tier Serving Adaptation + Modular PEFT Adapter Routing (Selected):** Keep the shared base model and approved production/domain LoRAs strictly read-only in a warm LRU/vLLM multi-LoRA serving layer. Route domain requests across modular skill LoRAs and RAG (`P08-T04`). Allow live weight customization *only* inside isolated, TTL-bounded **ephemeral session LoRA adapters** (`P08-T05`), with an explicit graduation path into `RegistryStore` -> held-out evaluation -> human approval.
- Decision:
  - Decouple serving cache (`P08-T01`), standalone distributed workers + object storage (`P08-T02`), and GPU/patched ML dependencies (`P08-T03`).
  - Implement `self-edit-part1`'s modular-network concept as a **Modular Domain Adapter Library + Hybrid RAG/LoRA Router** (`P08-T04`).
  - Implement live serving customization as **Two-Tier Ephemeral Session LoRA TTT** (`P08-T05`), retaining strict `ProposalBudget`, PII/injection filtering, and read-only global deployments.
  - Keep hypernetwork LoRA generation (`Text-to-LoRA` / `Doc-to-LoRA`) as a future pluggable `AdapterGenerator` option only after warm multi-LoRA serving and GPU training are validated.
- Consequences and risks:
  - Warm multi-LoRA caching requires memory/VRAM eviction policies and strict SHA-256 verification before mounting any adapter.
  - On CPU-only hosts, live session TTT remains latency-bound (~seconds per update), so async warmup with RAG fallback during Turn 1 is required for usable interactive UX; real-time session TTT requires GPU validation (`P08-T03`).
  - Multi-adapter routing introduces router-miss risk; deterministic fallbacks to base/RAG and per-module rollback mitigate regression.
- Validation plan:
  - Execute gates `P08-T01` through `P08-T05` with unit, integration, concurrency, security (cross-session/tenant isolation, injection rejection, TTL expiry), and real CPU + GPU (when hardware is available) benchmarks.
- Reversal strategy:
  - Disable session TTT and modular routing via feature/policy flags (`allow_session_ttt = false`, `single_slot_mode = true`), reverting `/v1/chat/completions` to single approved slot serving while keeping the warm base cache and standalone worker improvements intact.
- Supersedes (if any): Extends ADR 0003 (`0003-registry-and-api.md`) for multi-worker serving, modular slots, and session-scoped adaptation.
