"""Local file and authorized feedback connectors with cursors and pagination."""

from __future__ import annotations

import csv
import json
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Protocol

from shift.core.contracts import Provenance, QAItem


class IngestionError(ValueError):
    """Raised when an input cannot be safely parsed or fails authorization."""


@dataclass(frozen=True)
class RawRecord:
    """Unnormalized record yielded by a connector."""

    source_id: str
    title: str
    text: str
    provenance: Provenance
    metadata: dict[str, Any] = field(default_factory=dict)


@dataclass(frozen=True)
class ImportCursor:
    """Incremental connector cursor tracking offset and seen checksums."""

    offset: int = 0
    seen_hashes: frozenset[str] = frozenset()


@dataclass(frozen=True)
class ImportBatch:
    """Paginated batch returned by a connector fetch."""

    records: tuple[RawRecord, ...]
    next_cursor: ImportCursor
    has_more: bool


class Connector(Protocol):
    """Contract shared by local and future enterprise data connectors."""

    name: str

    def fetch(self, cursor: ImportCursor | None = None, limit: int = 100) -> ImportBatch: ...


def _ensure_safe_path(path: Path, allowed_root: Path | None = None) -> Path:
    resolved = path.expanduser().resolve()
    if allowed_root is not None:
        root = allowed_root.expanduser().resolve()
        try:
            resolved.relative_to(root)
        except ValueError as exc:
            raise IngestionError(f"Path escapes allowed root {root}: {resolved}") from exc
    if not resolved.exists() or not resolved.is_file():
        raise IngestionError(f"Input file does not exist: {resolved}")
    return resolved


def _read_bounded_utf8(path: Path, max_bytes: int) -> str:
    size = path.stat().st_size
    if size > max_bytes:
        raise IngestionError(f"File {path} exceeds size limit ({size} > {max_bytes} bytes)")
    try:
        return path.read_text(encoding="utf-8")
    except UnicodeDecodeError as exc:
        raise IngestionError(f"File {path} is not valid UTF-8: {exc}") from exc


def _paginate(items: list[RawRecord], cursor: ImportCursor | None, limit: int) -> ImportBatch:
    if limit <= 0:
        raise IngestionError("Pagination limit must be positive")
    cur = cursor or ImportCursor()
    if cur.offset < 0:
        raise IngestionError("Cursor offset cannot be negative")
    page = tuple(items[cur.offset : cur.offset + limit])
    next_offset = cur.offset + len(page)
    has_more = next_offset < len(items)
    return ImportBatch(
        records=page,
        next_cursor=ImportCursor(offset=next_offset, seen_hashes=cur.seen_hashes),
        has_more=has_more,
    )


def _record_from_mapping(
    obj: Any,
    *,
    source_uri: str,
    connector_name: str,
    owner: str,
    tenant: str,
    license_name: str,
    visibility: str,
    authorized: bool,
    row_index: int,
) -> RawRecord:
    if not isinstance(obj, dict):
        raise IngestionError(f"Row {row_index} in {source_uri} must be an object")
    if "answer" in obj or "question" in obj:
        raise IngestionError(
            f"QA fields are forbidden in context ingestion ({source_uri} row {row_index})"
        )
    source_id = obj.get("source_id")
    title = obj.get("title", "")
    text = obj.get("text")
    if not isinstance(source_id, str) or not source_id.strip():
        raise IngestionError(f"Missing/invalid source_id in {source_uri} row {row_index}")
    if not isinstance(title, str):
        raise IngestionError(f"Invalid title in {source_uri} row {row_index}")
    if not isinstance(text, str) or not text.strip():
        raise IngestionError(f"Missing/invalid text in {source_uri} row {row_index}")
    metadata = obj.get("metadata", {})
    if not isinstance(metadata, dict):
        raise IngestionError(f"Invalid metadata in {source_uri} row {row_index}")
    rec_authorized = bool(obj.get("authorized", authorized))
    provenance = Provenance(
        source_uri=source_uri,
        connector=connector_name,
        owner=str(obj.get("owner", owner)),
        tenant=str(obj.get("tenant", tenant)),
        license=str(obj.get("license", license_name)),
        visibility=str(obj.get("visibility", visibility)),
        authorized=rec_authorized,
        revision=str(obj.get("revision", "")),
    )
    return RawRecord(
        source_id=source_id.strip(),
        title=title.strip(),
        text=text,
        provenance=provenance,
        metadata=dict(metadata),
    )


class TextConnector:
    """Ingests a single plain-text (.txt) or Markdown (.md) document."""

    def __init__(
        self,
        path: Path,
        *,
        source_id: str | None = None,
        title: str | None = None,
        owner: str = "local",
        tenant: str = "default",
        license_name: str = "unspecified",
        visibility: str = "internal",
        authorized: bool = True,
        allowed_root: Path | None = None,
        max_bytes: int = 2_000_000,
    ) -> None:
        self.path = _ensure_safe_path(path, allowed_root)
        self.name = "markdown" if self.path.suffix.lower() == ".md" else "text"
        self.source_id = source_id or self.path.stem
        self.title = title
        self.owner = owner
        self.tenant = tenant
        self.license_name = license_name
        self.visibility = visibility
        self.authorized = authorized
        self.max_bytes = max_bytes

    def fetch(self, cursor: ImportCursor | None = None, limit: int = 100) -> ImportBatch:
        text = _read_bounded_utf8(self.path, self.max_bytes)
        if not text.strip():
            raise IngestionError(f"Empty document: {self.path}")
        title = self.title or self.path.stem
        if self.name == "markdown" and self.title is None:
            for line in text.splitlines():
                stripped = line.strip()
                if stripped.startswith("# "):
                    title = stripped[2:].strip()
                    break
        record = RawRecord(
            source_id=self.source_id,
            title=title,
            text=text,
            provenance=Provenance(
                source_uri=self.path.as_posix(),
                connector=self.name,
                owner=self.owner,
                tenant=self.tenant,
                license=self.license_name,
                visibility=self.visibility,
                authorized=self.authorized,
            ),
        )
        return _paginate([record], cursor, limit)


class JsonlConnector:
    """Ingests structured knowledge context records from a JSONL file."""

    name = "jsonl"

    def __init__(
        self,
        path: Path,
        *,
        owner: str = "local",
        tenant: str = "default",
        license_name: str = "unspecified",
        visibility: str = "internal",
        authorized: bool = True,
        allowed_root: Path | None = None,
        max_bytes: int = 20_000_000,
    ) -> None:
        self.path = _ensure_safe_path(path, allowed_root)
        self.owner = owner
        self.tenant = tenant
        self.license_name = license_name
        self.visibility = visibility
        self.authorized = authorized
        self.max_bytes = max_bytes

    def fetch(self, cursor: ImportCursor | None = None, limit: int = 100) -> ImportBatch:
        content = _read_bounded_utf8(self.path, self.max_bytes)
        records: list[RawRecord] = []
        for idx, line in enumerate(content.splitlines(), start=1):
            if not line.strip():
                continue
            try:
                obj = json.loads(line)
            except json.JSONDecodeError as exc:
                raise IngestionError(f"Malformed JSONL at {self.path}:{idx}: {exc}") from exc
            records.append(
                _record_from_mapping(
                    obj,
                    source_uri=self.path.as_posix(),
                    connector_name=self.name,
                    owner=self.owner,
                    tenant=self.tenant,
                    license_name=self.license_name,
                    visibility=self.visibility,
                    authorized=self.authorized,
                    row_index=idx,
                )
            )
        return _paginate(records, cursor, limit)


class JsonConnector:
    """Ingests a JSON object or JSON array of knowledge records."""

    name = "json"

    def __init__(
        self,
        path: Path,
        *,
        owner: str = "local",
        tenant: str = "default",
        license_name: str = "unspecified",
        visibility: str = "internal",
        authorized: bool = True,
        allowed_root: Path | None = None,
        max_bytes: int = 20_000_000,
    ) -> None:
        self.path = _ensure_safe_path(path, allowed_root)
        self.owner = owner
        self.tenant = tenant
        self.license_name = license_name
        self.visibility = visibility
        self.authorized = authorized
        self.max_bytes = max_bytes

    def fetch(self, cursor: ImportCursor | None = None, limit: int = 100) -> ImportBatch:
        content = _read_bounded_utf8(self.path, self.max_bytes)
        try:
            payload = json.loads(content)
        except json.JSONDecodeError as exc:
            raise IngestionError(f"Malformed JSON in {self.path}: {exc}") from exc
        rows = payload if isinstance(payload, list) else [payload]
        records = [
            _record_from_mapping(
                row,
                source_uri=self.path.as_posix(),
                connector_name=self.name,
                owner=self.owner,
                tenant=self.tenant,
                license_name=self.license_name,
                visibility=self.visibility,
                authorized=self.authorized,
                row_index=idx,
            )
            for idx, row in enumerate(rows, start=1)
        ]
        return _paginate(records, cursor, limit)


class CsvConnector:
    """Ingests knowledge records from a CSV file with source_id, title, text columns."""

    name = "csv"

    def __init__(
        self,
        path: Path,
        *,
        owner: str = "local",
        tenant: str = "default",
        license_name: str = "unspecified",
        visibility: str = "internal",
        authorized: bool = True,
        allowed_root: Path | None = None,
        max_bytes: int = 20_000_000,
    ) -> None:
        self.path = _ensure_safe_path(path, allowed_root)
        self.owner = owner
        self.tenant = tenant
        self.license_name = license_name
        self.visibility = visibility
        self.authorized = authorized
        self.max_bytes = max_bytes

    def fetch(self, cursor: ImportCursor | None = None, limit: int = 100) -> ImportBatch:
        content = _read_bounded_utf8(self.path, self.max_bytes)
        reader = csv.DictReader(content.splitlines())
        if reader.fieldnames is None:
            raise IngestionError(f"CSV file has no header: {self.path}")
        required = {"source_id", "text"}
        missing = required - set(reader.fieldnames)
        if missing:
            raise IngestionError(f"CSV {self.path} missing columns: {sorted(missing)}")
        if {"question", "answer"} & set(reader.fieldnames):
            raise IngestionError(f"QA columns are forbidden in context CSV: {self.path}")
        records = [
            _record_from_mapping(
                row,
                source_uri=self.path.as_posix(),
                connector_name=self.name,
                owner=self.owner,
                tenant=self.tenant,
                license_name=self.license_name,
                visibility=self.visibility,
                authorized=self.authorized,
                row_index=idx,
            )
            for idx, row in enumerate(reader, start=2)
        ]
        return _paginate(records, cursor, limit)


class DirectoryConnector:
    """Ingests supported files from a local directory without recursing into QA paths."""

    name = "directory"
    SUPPORTED_SUFFIXES = frozenset({".txt", ".md", ".json", ".jsonl", ".csv"})

    def __init__(
        self,
        root: Path,
        *,
        owner: str = "local",
        tenant: str = "default",
        license_name: str = "unspecified",
        visibility: str = "internal",
        authorized: bool = True,
        recursive: bool = False,
        excluded_names: frozenset[str] = frozenset({"qa", "eval", "answers", "holdout"}),
    ) -> None:
        resolved = root.expanduser().resolve()
        if not resolved.exists() or not resolved.is_dir():
            raise IngestionError(f"Directory does not exist: {resolved}")
        self.root = resolved
        self.owner = owner
        self.tenant = tenant
        self.license_name = license_name
        self.visibility = visibility
        self.authorized = authorized
        self.recursive = recursive
        self.excluded_names = excluded_names

    def fetch(self, cursor: ImportCursor | None = None, limit: int = 100) -> ImportBatch:
        entries = sorted(self.root.rglob("*") if self.recursive else self.root.iterdir())
        records: list[RawRecord] = []
        for entry in entries:
            if not entry.is_file() or entry.suffix.lower() not in self.SUPPORTED_SUFFIXES:
                continue
            rel_parts = {p.lower() for p in entry.relative_to(self.root).parts}
            if rel_parts & self.excluded_names:
                raise IngestionError(
                    f"Refusing to ingest excluded evaluation path inside directory: {entry}"
                )
            connector: Connector
            suffix = entry.suffix.lower()
            if suffix in {".txt", ".md"}:
                connector = TextConnector(
                    entry,
                    owner=self.owner,
                    tenant=self.tenant,
                    license_name=self.license_name,
                    visibility=self.visibility,
                    authorized=self.authorized,
                    allowed_root=self.root,
                )
            elif suffix == ".jsonl":
                connector = JsonlConnector(
                    entry,
                    owner=self.owner,
                    tenant=self.tenant,
                    license_name=self.license_name,
                    visibility=self.visibility,
                    authorized=self.authorized,
                    allowed_root=self.root,
                )
            elif suffix == ".json":
                connector = JsonConnector(
                    entry,
                    owner=self.owner,
                    tenant=self.tenant,
                    license_name=self.license_name,
                    visibility=self.visibility,
                    authorized=self.authorized,
                    allowed_root=self.root,
                )
            else:
                connector = CsvConnector(
                    entry,
                    owner=self.owner,
                    tenant=self.tenant,
                    license_name=self.license_name,
                    visibility=self.visibility,
                    authorized=self.authorized,
                    allowed_root=self.root,
                )
            sub_cursor: ImportCursor | None = None
            while True:
                batch = connector.fetch(cursor=sub_cursor, limit=1000)
                records.extend(batch.records)
                if not batch.has_more:
                    break
                sub_cursor = batch.next_cursor
        return _paginate(records, cursor, limit)


class FeedbackConnector:
    """Ingests explicitly authorized user-submitted feedback items."""

    name = "user_feedback"

    def __init__(
        self,
        items: list[dict[str, Any]],
        *,
        owner: str = "user",
        tenant: str = "default",
        license_name: str = "internal-feedback",
        visibility: str = "internal",
    ) -> None:
        self.items = items
        self.owner = owner
        self.tenant = tenant
        self.license_name = license_name
        self.visibility = visibility

    def fetch(self, cursor: ImportCursor | None = None, limit: int = 100) -> ImportBatch:
        records: list[RawRecord] = []
        for idx, item in enumerate(self.items, start=1):
            if not isinstance(item, dict):
                raise IngestionError(f"Feedback item {idx} must be an object")
            if item.get("authorized") is not True:
                raise IngestionError(
                    f"Feedback item {idx} lacks explicit authorized=True consent flag"
                )
            records.append(
                _record_from_mapping(
                    item,
                    source_uri=f"feedback://{self.tenant}/{item.get('source_id', idx)}",
                    connector_name=self.name,
                    owner=self.owner,
                    tenant=self.tenant,
                    license_name=self.license_name,
                    visibility=self.visibility,
                    authorized=True,
                    row_index=idx,
                )
            )
        return _paginate(records, cursor, limit)


def load_qa_jsonl(path: Path, *, max_bytes: int = 20_000_000) -> tuple[QAItem, ...]:
    """Explicit evaluation-only loader for QA JSONL files."""
    resolved = _ensure_safe_path(path)
    content = _read_bounded_utf8(resolved, max_bytes)
    items: list[QAItem] = []
    seen_ids: set[str] = set()
    for idx, line in enumerate(content.splitlines(), start=1):
        if not line.strip():
            continue
        try:
            obj = json.loads(line)
        except json.JSONDecodeError as exc:
            raise IngestionError(f"Malformed QA JSONL at {resolved}:{idx}: {exc}") from exc
        if not isinstance(obj, dict):
            raise IngestionError(f"QA row {idx} in {resolved} must be an object")
        item_id = obj.get("id")
        source_id = obj.get("source_id")
        question = obj.get("question")
        answer = obj.get("answer")
        if not all(isinstance(v, str) and v.strip() for v in (item_id, source_id, question)):
            raise IngestionError(f"Invalid QA fields at {resolved}:{idx}")
        if not isinstance(answer, str) or not answer.strip():
            raise IngestionError(f"Invalid QA answer at {resolved}:{idx}")
        assert isinstance(item_id, str) and isinstance(source_id, str)
        assert isinstance(question, str)
        if item_id in seen_ids:
            raise IngestionError(f"Duplicate QA item id {item_id!r} in {resolved}")
        seen_ids.add(item_id)
        items.append(
            QAItem(
                item_id=item_id.strip(),
                source_id=source_id.strip(),
                question=question.strip(),
                answer=answer.strip(),
            )
        )
    return tuple(items)
