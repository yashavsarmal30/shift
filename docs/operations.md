# Operations, backup, restore, and rollback runbook

## Local SQLite backup and restore

1. Stop the API/worker process cleanly (or use SQLite's online backup API):
   ```powershell
   uv run --locked python -c "import sqlite3; src=sqlite3.connect('.shift/registry.sqlite'); dst=sqlite3.connect('backup-registry.sqlite'); src.backup(dst); dst.close(); src.close()"
   ```
2. Archive adapter artifacts alongside the database backup (verify SHA-256 digests stay intact):
   - Source: `~/.shift/runs/` (or configured `local.data_dir/runs/`)
3. Restore by placing `backup-registry.sqlite` back at `local.data_dir/registry.sqlite`, restoring `runs/`, and verifying each active adapter via `RegistryStore.verify_artifact_integrity()`.

## Rollback

```powershell
uv run --locked shift rollback --config configs/local.toml --tenant default --slot default --actor ops-admin --reason "regression revert" --json
```

Rollback re-verifies the target adapter directory SHA-256 and byte count before swapping `active_deployments` atomically and recording an audit event.

## Self-hosted Docker status

`Dockerfile`, `docker-compose.yml`, `.env.example`, `migrations/postgres/0001_init.sql` (also bundled inside the wheel at `src/shift/registry/postgres_init.sql`), and `PostgresRegistryStore` are **VERIFIED** on Docker `29.7.2` with `postgres:16-alpine` (2026-12-29):
- `shift-api` built as non-root `USER shift` with `.[api,connectors]` (`pypdf==7.4.2`, `psycopg==3.3.11`).
- Default host port uses `SHIFT_HOST_PORT:-8080` (verified on `127.0.0.1:18080/health` returning `{"status":"ok","schema_version":2,"device":"cpu","python_version":"3.12.16"}`). Windows hosts may reserve port `8000`.
- Live `PostgresRegistryStore` CRUD, token auth, artifact approval/deploy v1→v2→rollback to v1, feedback review, live `PostgresConnector` `SELECT`, container restart persistence, and `pg_dump` → `createdb` → `psql` restore all exited `0`.
