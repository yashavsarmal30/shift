"""Durable SQLite/PostgreSQL registry for models, datasets, artifacts, jobs, and rollbacks."""

from __future__ import annotations

import os
from pathlib import Path
from typing import Any

from .store import (
    ALLOWED_TRANSITIONS,
    ARTIFACT_STATES,
    RegistryError,
    RegistryStore,
    StateTransitionError,
    TamperedArtifactError,
)


def open_registry_store(db_path: Path, *, postgres_dsn: str | None = None) -> Any:
    """Open PostgreSQL store when DSN is configured, otherwise local SQLite WAL store."""
    dsn = postgres_dsn or os.environ.get("SHIFT_POSTGRES_DSN", "").strip()
    if dsn:
        from .postgres import PostgresRegistryStore

        return PostgresRegistryStore(dsn)
    return RegistryStore(db_path)


__all__ = [
    "ALLOWED_TRANSITIONS",
    "ARTIFACT_STATES",
    "RegistryError",
    "RegistryStore",
    "StateTransitionError",
    "TamperedArtifactError",
    "open_registry_store",
]
