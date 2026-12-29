"""Enterprise data connectors (HTML, authenticated HTTP, optional PDF & PostgreSQL)."""

from __future__ import annotations

import ipaddress
import json
import os
import urllib.error
import urllib.parse
import urllib.request
from html.parser import HTMLParser
from pathlib import Path
from typing import Any

from shift.core.contracts import Provenance
from shift.ingestion.connectors import (
    ImportBatch,
    ImportCursor,
    IngestionError,
    RawRecord,
    _ensure_safe_path,
    _paginate,
    _read_bounded_utf8,
    _record_from_mapping,
)


class _TextExtractor(HTMLParser):
    """Minimal stdlib HTML-to-text extractor stripping script/style tags."""

    def __init__(self) -> None:
        super().__init__()
        self._skip_depth = 0
        self._in_title = False
        self.title_parts: list[str] = []
        self.text_parts: list[str] = []

    def handle_starttag(self, tag: str, attrs: list[tuple[str, str | None]]) -> None:
        t = tag.lower()
        if t in {"script", "style", "noscript"}:
            self._skip_depth += 1
        elif t == "title":
            self._in_title = True

    def handle_endtag(self, tag: str) -> None:
        t = tag.lower()
        if t in {"script", "style", "noscript"} and self._skip_depth > 0:
            self._skip_depth -= 1
        elif t == "title":
            self._in_title = False
        elif t in {"p", "div", "br", "li", "h1", "h2", "h3", "tr"}:
            self.text_parts.append(" ")

    def handle_data(self, data: str) -> None:
        if self._skip_depth > 0:
            return
        if self._in_title:
            self.title_parts.append(data)
        self.text_parts.append(data)


class HtmlConnector:
    """Ingests visible text from a local HTML document without executing scripts."""

    name = "html"

    def __init__(
        self,
        path: Path,
        *,
        source_id: str | None = None,
        owner: str = "local",
        tenant: str = "default",
        license_name: str = "unspecified",
        visibility: str = "internal",
        authorized: bool = True,
        allowed_root: Path | None = None,
        max_bytes: int = 5_000_000,
    ) -> None:
        self.path = _ensure_safe_path(path, allowed_root)
        self.source_id = source_id or self.path.stem
        self.owner = owner
        self.tenant = tenant
        self.license_name = license_name
        self.visibility = visibility
        self.authorized = authorized
        self.max_bytes = max_bytes

    def fetch(self, cursor: ImportCursor | None = None, limit: int = 100) -> ImportBatch:
        raw_html = _read_bounded_utf8(self.path, self.max_bytes)
        parser = _TextExtractor()
        parser.feed(raw_html)
        title = " ".join("".join(parser.title_parts).split()) or self.path.stem
        text = " ".join("".join(parser.text_parts).split())
        if not text:
            raise IngestionError(f"HTML document contains no visible text: {self.path}")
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


def _validate_remote_url(url: str, *, allow_loopback: bool = False) -> urllib.parse.ParseResult:
    parsed = urllib.parse.urlparse(url)
    if parsed.scheme not in {"https", "http"}:
        raise IngestionError(f"Unsupported URL scheme: {parsed.scheme!r}")
    if not parsed.hostname:
        raise IngestionError(f"URL missing hostname: {url!r}")
    host = parsed.hostname.lower()
    if not allow_loopback:
        if host in {"localhost", "127.0.0.1", "::1"}:
            raise IngestionError("Loopback HTTP targets are blocked by default")
        try:
            ip = ipaddress.ip_address(host)
        except ValueError:
            ip = None
        if ip is not None and (
            ip.is_private or ip.is_loopback or ip.is_link_local or ip.is_multicast
        ):
            raise IngestionError(f"Private/link-local target address blocked: {host}")
    if parsed.scheme == "http" and not allow_loopback:
        raise IngestionError("Plaintext HTTP disallowed for remote hosts; use HTTPS")
    return parsed


class AuthenticatedHttpConnector:
    """Opt-in authenticated REST JSON connector. Never logs secret tokens."""

    name = "http_rest"

    def __init__(
        self,
        url: str,
        *,
        token_env_var: str | None = None,
        allow_network: bool = False,
        allow_loopback: bool = False,
        timeout_seconds: float = 10.0,
        max_bytes: int = 2_000_000,
        owner: str = "external",
        tenant: str = "default",
        license_name: str = "unspecified",
        visibility: str = "internal",
        authorized: bool = True,
    ) -> None:
        self.url = url
        self.token_env_var = token_env_var
        self.allow_network = allow_network
        self.allow_loopback = allow_loopback
        self.timeout_seconds = timeout_seconds
        self.max_bytes = max_bytes
        self.owner = owner
        self.tenant = tenant
        self.license_name = license_name
        self.visibility = visibility
        self.authorized = authorized
        _validate_remote_url(url, allow_loopback=allow_loopback)

    def fetch(self, cursor: ImportCursor | None = None, limit: int = 100) -> ImportBatch:
        if not self.allow_network:
            raise IngestionError(
                "Network connectors are disabled by default; pass allow_network=True explicitly"
            )
        headers = {"Accept": "application/json", "User-Agent": "shift-continual/0.1.0"}
        if self.token_env_var:
            token = os.environ.get(self.token_env_var)
            if not token:
                raise IngestionError(
                    f"Required secret environment variable {self.token_env_var!r} is not set"
                )
            headers["Authorization"] = f"Bearer {token}"

        sep = "&" if "?" in self.url else "?"
        offset = cursor.offset if cursor else 0
        paged_url = f"{self.url}{sep}offset={offset}&limit={limit}"
        req = urllib.request.Request(paged_url, headers=headers, method="GET")
        try:
            with urllib.request.urlopen(req, timeout=self.timeout_seconds) as resp:
                raw_bytes = resp.read(self.max_bytes + 1)
        except urllib.error.HTTPError as exc:
            raise IngestionError(f"HTTP connector failed with status {exc.code}") from exc
        except (urllib.error.URLError, TimeoutError, OSError) as exc:
            raise IngestionError(f"HTTP connector request error: {exc}") from exc

        if len(raw_bytes) > self.max_bytes:
            raise IngestionError(f"HTTP payload exceeded max_bytes ({self.max_bytes})")
        try:
            payload = json.loads(raw_bytes.decode("utf-8"))
        except (UnicodeDecodeError, json.JSONDecodeError) as exc:
            raise IngestionError(f"HTTP connector received invalid JSON: {exc}") from exc

        rows: list[Any]
        if isinstance(payload, dict) and isinstance(payload.get("items"), list):
            rows = payload["items"]
        elif isinstance(payload, list):
            rows = payload
        else:
            raise IngestionError("Expected JSON list or object with 'items' array")

        records = [
            _record_from_mapping(
                row,
                source_uri=self.url.split("?")[0],
                connector_name=self.name,
                owner=self.owner,
                tenant=self.tenant,
                license_name=self.license_name,
                visibility=self.visibility,
                authorized=self.authorized,
                row_index=offset + idx,
            )
            for idx, row in enumerate(rows, start=1)
        ]
        has_more = len(records) == limit
        return ImportBatch(
            records=tuple(records),
            next_cursor=ImportCursor(
                offset=offset + len(records),
                seen_hashes=(cursor.seen_hashes if cursor else frozenset()),
            ),
            has_more=has_more,
        )


class PdfConnector:
    """Optional PDF connector using pypdf when installed (never fakes extraction)."""

    name = "pdf"

    def __init__(self, path: Path, *, allowed_root: Path | None = None, **kwargs: Any) -> None:
        self.path = _ensure_safe_path(path, allowed_root)
        self.kwargs = kwargs

    def fetch(self, cursor: ImportCursor | None = None, limit: int = 100) -> ImportBatch:
        try:
            from pypdf import PdfReader  # type: ignore[import-not-found]
        except ImportError as exc:
            raise IngestionError(
                "PDF connector unavailable: optional dependency 'pypdf' is not installed."
            ) from exc
        reader = PdfReader(str(self.path))
        pages = [page.extract_text() or "" for page in reader.pages]
        text = "\n".join(pages).strip()
        if not text:
            raise IngestionError(f"PDF contains no extractable text: {self.path}")
        rec = RawRecord(
            source_id=str(self.kwargs.get("source_id", self.path.stem)),
            title=str(self.kwargs.get("title", self.path.stem)),
            text=text,
            provenance=Provenance(
                source_uri=self.path.as_posix(),
                connector=self.name,
                owner=str(self.kwargs.get("owner", "local")),
                tenant=str(self.kwargs.get("tenant", "default")),
                license=str(self.kwargs.get("license_name", "unspecified")),
                visibility=str(self.kwargs.get("visibility", "internal")),
                authorized=bool(self.kwargs.get("authorized", True)),
            ),
        )
        return _paginate([rec], cursor, limit)


class PostgresConnector:
    """Optional PostgreSQL connector requiring psycopg and explicit DSN env var."""

    name = "postgresql"

    def __init__(self, *, dsn_env_var: str, query: str, allow_network: bool = False) -> None:
        self.dsn_env_var = dsn_env_var
        self.query = query
        self.allow_network = allow_network

    def fetch(self, cursor: ImportCursor | None = None, limit: int = 100) -> ImportBatch:
        if not self.allow_network:
            raise IngestionError(
                "PostgreSQL connector is disabled by default; pass allow_network=True explicitly"
            )
        try:
            import psycopg  # type: ignore[import-not-found]
        except ImportError as exc:
            raise IngestionError(
                "PostgreSQL connector unavailable: optional dependency 'psycopg' is not installed."
            ) from exc
        dsn = os.environ.get(self.dsn_env_var)
        if not dsn:
            raise IngestionError(f"Environment variable {self.dsn_env_var!r} is not set")
        if not self.query.strip().lower().startswith("select "):
            raise IngestionError("PostgreSQL connector allows read-only SELECT queries only")
        offset = cursor.offset if cursor else 0
        rows: list[RawRecord] = []
        with psycopg.connect(dsn, connect_timeout=10) as conn:
            with conn.cursor() as cur:
                cur.execute(
                    f"SELECT source_id, title, text FROM ({self.query.rstrip(';')}) AS sub "
                    "LIMIT %s OFFSET %s",
                    (limit, offset),
                )
                for idx, (source_id, title, text) in enumerate(cur.fetchall(), start=1):
                    rows.append(
                        _record_from_mapping(
                            {"source_id": source_id, "title": title or "", "text": text},
                            source_uri=f"postgresql://{self.dsn_env_var}",
                            connector_name=self.name,
                            owner="database",
                            tenant="default",
                            license_name="internal",
                            visibility="internal",
                            authorized=True,
                            row_index=offset + idx,
                        )
                    )
        return ImportBatch(
            records=tuple(rows),
            next_cursor=ImportCursor(offset=offset + len(rows)),
            has_more=len(rows) == limit,
        )
