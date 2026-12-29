# Phase 01 — Genuine adaptation pipeline
Read [data](../instructions/03-data-and-knowledge.md), [learning](../instructions/04-learning-engine.md), [evaluation](../instructions/06-evaluation.md).

## P01-T01 — Ingestion and datasets
Prerequisites: P00-T03.
Implement core file connectors, canonical schema, normalization, provenance, version/hash, dedup, auth/PII boundary and train/reward/test split manifest. Use fictional enterprise examples.
Gate: parse representative inputs; rejects malformed/duplicate records as configured; deterministic versions and split isolation tests pass.

## P01-T02 — Model provider and baseline
Prerequisites: P01-T01.
Load pinned small licensed trainable model/tokenizer, record hardware, run no-context baseline. Define provider interface separating trainable and inference-only providers.
Gate: real downloaded/local checkpoint loads; baseline outputs and metrics persisted; parameter and memory inventory present; unsupported providers reject training.

## P01-T03 — Self-edit candidates
Prerequisites: P01-T02.
Implement actual model-based self-edit proposals, structured example/config schemas, parsing/retries, bounded allowlists, provenance and budget. Reject untrusted instructions. No reliance on manually hardcoded successful output for genuine demo.
Gate: real inference produces at least one validated candidate or records genuine failure; tests reject malicious/invalid proposals and budget violations; trace data sources.

## P01-T04 — Isolated real SFT/LoRA
Prerequisites: P01-T03.
Implement trainer, isolated adapter artifacts and training config, progress/checkpoints and interruption handling. Use same parent for candidate comparison. Save metadata and artifact hash.
Gate: actual optimizer step and changed trainable weights/adapters verified, base unchanged, checkpoint reload/inference works, real test executed with hardware/profile recorded; mock-only tests do not pass this gate.

## P01-T05 — Downstream evaluation and objective
Prerequisites: P01-T04.
Evaluate adapted checkpoint and baseline on disjoint held-out data without original source context; implement reward/gates and artifact report.
Gate: actual metrics for both models, sample size and config logged; evaluation isolation verified; honest negative results permitted. Reproduce adaptation command from clean documented config.

Phase exit: working no-context adaptation pipeline, persistent parameters, measured acquisition regardless of whether improvement achieved, no fake GPU results.
