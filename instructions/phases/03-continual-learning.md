# Phase 03 — Sequential adaptation
Read [continual learning](../instructions/05-continual-learning.md), [evaluation](../instructions/06-evaluation.md), [data](../instructions/03-data-and-knowledge.md).

## P03-T01 — Sequential learning benchmark
Prerequisites: P02-T03.
Create task sequence with earlier/new tasks and corrected facts; evaluate prior knowledge after each cycle; calculate clearly defined retention, forgetting and transfer.
Gate: real sequential run of at least two adaptation cycles, metrics by task/version and no answer leakage.

## P03-T02 — Replay and adapter isolation
Prerequisites: P03-T01.
Implement bounded authorized replay manifests and separate adapters; compare with no-replay configuration. Add configurable stability gates.
Gate: actual comparable real runs; document tradeoffs even if mitigation fails, test isolation and rejection on excessive regression.

## P03-T03 — Adaptation decision policies
Prerequisites: P03-T02.
Implement novelty/duplication, contradiction/correction, retrieval vs training, data sufficiency, compute budget, trigger modes and approval; keep reasons auditable. Add optional research extension plan only if warranted.
Gate: deterministic decision tests for duplicate, conflicting, new and forbidden data; manual default; schedule/feedback opt-in. No automatic unapproved deployment.

Phase exit: measured sequential adaptation and safeguards, with clearly documented remaining forgetting limitations.
