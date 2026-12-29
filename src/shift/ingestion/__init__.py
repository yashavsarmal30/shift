"""Local data ingestion connectors, normalization, PII checks, and provenance."""

from .connectors import (
    Connector,
    CsvConnector,
    DirectoryConnector,
    FeedbackConnector,
    ImportBatch,
    ImportCursor,
    IngestionError,
    JsonConnector,
    JsonlConnector,
    RawRecord,
    TextConnector,
    load_qa_jsonl,
)
from .enterprise import (
    AuthenticatedHttpConnector,
    HtmlConnector,
    PdfConnector,
    PostgresConnector,
)
from .pipeline import (
    IngestionPolicy,
    IngestionResult,
    detect_pii,
    detect_policy_flags,
    ingest_records,
    redact_pii,
    score_quality,
)

__all__ = [
    "AuthenticatedHttpConnector",
    "Connector",
    "CsvConnector",
    "DirectoryConnector",
    "FeedbackConnector",
    "HtmlConnector",
    "ImportBatch",
    "ImportCursor",
    "IngestionError",
    "IngestionPolicy",
    "IngestionResult",
    "JsonConnector",
    "JsonlConnector",
    "PdfConnector",
    "PostgresConnector",
    "RawRecord",
    "TextConnector",
    "detect_pii",
    "detect_policy_flags",
    "ingest_records",
    "load_qa_jsonl",
    "redact_pii",
    "score_quality",
]
