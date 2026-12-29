# 0003 — Local SQLite registry, FastAPI service, and connected dashboard

Accepted 2026-12-29 for Phases 04–06.

## Decisions

1. **Registry persistence**: Use Python standard library `sqlite3` with WAL mode, `PRAGMA foreign_keys = ON`, `BEGIN IMMEDIATE` write transactions, and versioned SQL migrations in `src/shift/registry/store.py`. No external database server is required for local mode. Separate PostgreSQL deployment schema and connector paths are explicitly labeled unvalidated on hosts without a running PostgreSQL server.
2. **REST API and background worker**: Add an optional `api` extra (`fastapi`, `uvicorn`, `httpx`) to expose versioned REST endpoints with auto-generated OpenAPI documentation (`/openapi.json`, `/docs`), bearer-token RBAC authentication, strict tenant isolation, durable audit logs, and a single-concurrency local `JobWorker` that recovers interrupted `running` jobs across restarts. No training endpoint may promote or deploy an artifact.
3. **CLI and Python SDK**: Extend `src/shift/cli.py` while keeping `shift doctor --config ... --json` backward-compatible. Provide `ShiftClient` in `src/shift/sdk/` using only the standard library `urllib` so consumers can talk to any self-hosted Shift server without installing extra client dependencies.
4. **Administrative dashboard**: Serve an accessible, responsive HTML/CSS/JS administration console directly from FastAPI (`/dashboard`) wired solely to authenticated backend REST endpoints. Every table, job status, metric, approval, promotion, rollback, and audit event comes from persisted SQLite records with explicit loading, empty, error, and unauthorized states. Zero Node build tooling or simulated chart data is required.
