# Roadmap and task routing

This table defines the ordered dependency graph. Every task has a corresponding phase specification with required linked readings, deliverables and mandatory acceptance checks. Read that phase file before implementation. Progress is recorded only in PROGRESS.md.

Default order: P00 -> P01 -> P02 -> P03 -> P04 -> P05 -> P06 -> P07 -> P08. Independent tasks may run when earlier tasks are blocked only if their exact dependencies are DONE. Never bypass a listed dependency. In a new session, resume active IN_PROGRESS/FAILED task if feasible before selecting earliest eligible pending task. Reject fake completion.

| Task | Objective | Requires DONE | Specification |
|---|---|---|---|
| P00-T01 | Environment and research inventory | None | [Phase 00](phases/00-foundation.md) |
| P00-T02 | Reproducible package foundation | None | [Phase 00](phases/00-foundation.md) |
| P00-T03 | Research and license plan | P00-T01, P00-T02 | [Phase 00](phases/00-foundation.md) |
| P01-T01 | Ingestion and datasets | P00-T03 | [Phase 01](phases/01-inner-loop.md) |
| P01-T02 | Model provider and baseline | P01-T01 | [Phase 01](phases/01-inner-loop.md) |
| P01-T03 | Self-edit candidates | P01-T02 | [Phase 01](phases/01-inner-loop.md) |
| P01-T04 | Isolated real SFT/LoRA | P01-T03 | [Phase 01](phases/01-inner-loop.md) |
| P01-T05 | Downstream evaluation and objective | P01-T04 | [Phase 01](phases/01-inner-loop.md) |
| P02-T01 | Candidate trials | P01-T05 | [Phase 02](phases/02-self-edit-policy.md) |
| P02-T02 | ReST-EM-style editing policy | P02-T01 | [Phase 02](phases/02-self-edit-policy.md) |
| P02-T03 | Research-domain workflows | P02-T02 | [Phase 02](phases/02-self-edit-policy.md) |
| P03-T01 | Sequential learning benchmark | P02-T03 | [Phase 03](phases/03-continual-learning.md) |
| P03-T02 | Replay and adapter isolation | P03-T01 | [Phase 03](phases/03-continual-learning.md) |
| P03-T03 | Adaptation decision policies | P03-T02 | [Phase 03](phases/03-continual-learning.md) |
| P04-T01 | Registry and artifact persistence | P01-T05 | [Phase 04](phases/04-platform.md) |
| P04-T02 | Durable jobs and service API | P04-T01, P03-T03 | [Phase 04](phases/04-platform.md) |
| P04-T03 | CLI and SDK | P04-T02 | [Phase 04](phases/04-platform.md) |
| P04-T04 | Enterprise data connectors | P04-T02 | [Phase 04](phases/04-platform.md) |
| P05-T01 | Auth and governance | P04-T02 | [Phase 05](phases/05-enterprise.md) |
| P05-T02 | Job hardening and operational limits | P05-T01 | [Phase 05](phases/05-enterprise.md) |
| P05-T03 | Self-hostable package | P05-T02, P04-T04 | [Phase 05](phases/05-enterprise.md) |
| P06-T01 | Connected administration views | P04-T03, P05-T01 | [Phase 06](phases/06-dashboard.md) |
| P06-T02 | Governance and deployment flows | P06-T01, P05-T02 | [Phase 06](phases/06-dashboard.md) |
| P07-T01 | Enterprise learning demo | P04-T03, P03-T03, P05-T02 | [Phase 07](phases/07-release.md) |
| P07-T02 | Baseline comparisons and reporting | P07-T01 | [Phase 07](phases/07-release.md) |
| P07-T03 | CI and distribution | P04-T03, P05-T03, P06-T02 | [Phase 07](phases/07-release.md) |
| P07-T04 | Final verification and release preparation | P07-T02, P07-T03 | [Phase 07](phases/07-release.md) |
| P08-T01 | Warm multi-LoRA inference cache and streaming serving | P07-T04 | [Phase 08](phases/08-live-serving-and-production.md) |
| P08-T02 | Standalone distributed worker, PG pooling, and object storage | P07-T04 | [Phase 08](phases/08-live-serving-and-production.md) |
| P08-T03 | CUDA/BF16/QLoRA compute profile, patched ML stack, and multi-metric eval | P08-T01, P08-T02 | [Phase 08](phases/08-live-serving-and-production.md) |
| P08-T04 | Modular domain adapter library and hybrid RAG/LoRA router | P08-T01 | [Phase 08](phases/08-live-serving-and-production.md) |
| P08-T05 | Ephemeral session LoRA self-editing while serving and graduation | P08-T01, P08-T04 | [Phase 08](phases/08-live-serving-and-production.md) |

## Gates and transitions
- P00: pinned research, license, environment and package.
- P01: genuine persistent adaptation verified with actual optimizer step and artifact reload.
- P02: genuine outer policy update and research workflows.
- P03: sequential runs and measured retention.
- P04: real API, registry, CLI, SDK and connectors.
- P05: auth, governance, worker limits and verified self-hosting.
- P06: connected UI, real metrics, approval and rollback.
- P07: demo, measured comparisons, tests and release evidence.
- P08: warm multi-LoRA serving, standalone workers, patched GPU/CPU stack, modular domain routing, and session-isolated live self-editing.

If a required task cannot run, log it as BLOCKED and continue only independent tasks. No gate may be silently waived. See [workflow](instructions/01-workflow.md).
