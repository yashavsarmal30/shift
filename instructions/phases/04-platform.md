# Phase 04 — Usable infrastructure
Read [platform](../instructions/07-platform.md), [data](../instructions/03-data-and-knowledge.md), [security](../instructions/08-security-and-deployment.md).

## P04-T01 — Registry and artifact persistence
Prerequisites: P01-T05 (independent of outer-loop tasks).
Implement local database, immutable artifact storage, model lineage/versions, migrations, checksums, states, concurrency, atomic active pointer and rollback.
Gate: state transition tests, tampering rejection, reload and rollback to verified checkpoint, persisted registry after restart.

## P04-T02 — Durable jobs and service API
Prerequisites: P04-T01, P03-T03.
Integrate real inner/outer and sequential pipeline with background workers. API model/data/job/eval/version/feedback/approval/deployment/rollback/health endpoints, job cancel/recovery, error schemas and OpenAPI.
Gate: actual job through REST runs real small training, survives service restart or resumes per documented contract; cancel, failure and permission boundary tests. No training endpoint can promote.

## P04-T03 — CLI and SDK
Prerequisites: P04-T02.
Implement commands and Python SDK from platform spec. Include doctor and one documented complete local workflow. If existing CLI foundation exists extend it.
Gate: installed CLI and SDK invoke actual operations, polling/status/eval/artifact/rollback, tests for errors and JSON output.

## P04-T04 — Enterprise data connectors
Prerequisites: P04-T02.
Add PDF/HTML, PostgreSQL, authenticated HTTP connectors and feedback ingestion; incremental sync, cursor/schema handling, permissions, provenance, data quality and no secret logs.
Gate: fixtures/integration environments exercise supported connectors, idempotent sync and malformed input, access and leakage tests; unavailable connector marked blocked/unvalidated rather than claimed supported.

Phase exit: usable local platform with real adaptation, documented API/CLI/SDK, persistence and rollback.
