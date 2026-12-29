"""Normalization, deduplication, heuristic PII/policy filtering, and quality scoring."""

from __future__ import annotations

import re
from dataclasses import dataclass, field
from typing import Literal

from shift.core.contracts import SourceRecord, normalize_text, sha256_text

from .connectors import RawRecord

PiiMode = Literal["flag", "redact", "reject"]

# Heuristic patterns only; regex PII detection is imperfect and not a compliance guarantee.
_PII_PATTERNS: tuple[tuple[str, re.Pattern[str]], ...] = (
    ("email", re.compile(r"\b[A-Za-z0-9._%+-]+@[A-Za-z0-9.-]+\.[A-Za-z]{2,}\b")),
    ("ssn", re.compile(r"\b\d{3}-\d{2}-\d{4}\b")),
    (
        "phone",
        re.compile(r"(?<!\w)(?:\+?1[-.\s]?)?\(?\d{3}\)?[-.\s]\d{3}[-.\s]\d{4}(?!\w)"),
    ),
    ("api_key", re.compile(r"\b(?:sk|pk|ghp|hf)_[A-Za-z0-9]{16,}\b")),
)

_INJECTION_PATTERNS: tuple[tuple[str, re.Pattern[str]], ...] = (
    (
        "prompt_injection_ignore",
        re.compile(r"ignore\s+(?:all\s+)?(?:previous|prior|above)\s+instructions", re.I),
    ),
    (
        "prompt_injection_override",
        re.compile(r"(?:system\s+override|disable\s+safety|reveal\s+secrets)", re.I),
    ),
    (
        "untrusted_exec_directive",
        re.compile(r"(?:os\.system|subprocess\.|rm\s+-rf|powershell\s+-enc)", re.I),
    ),
)


@dataclass(frozen=True)
class IngestionPolicy:
    """Configurable validation, PII, dedup, and filtering rules."""

    pii_mode: PiiMode = "redact"
    require_authorized: bool = True
    reject_duplicates: bool = False
    min_text_length: int = 10
    max_text_length: int = 20_000
    min_quality_score: float = 0.2
    block_policy_flags: bool = True
    forbidden_terms: tuple[str, ...] = ()


@dataclass(frozen=True)
class RejectedRecord:
    """Audit entry describing why an ingested record was rejected."""

    source_id: str
    reason: str
    source_uri: str


@dataclass(frozen=True)
class ConflictRecord:
    """Records a contradiction or revision where source_id changed content."""

    source_id: str
    previous_hash: str
    new_hash: str
    previous_uri: str
    new_uri: str


@dataclass(frozen=True)
class IngestionResult:
    """Output of running the normalization and safety pipeline on raw records."""

    accepted: tuple[SourceRecord, ...]
    rejected: tuple[RejectedRecord, ...] = ()
    duplicates_skipped: int = 0
    conflicts: tuple[ConflictRecord, ...] = ()
    seen_hashes: frozenset[str] = field(default_factory=frozenset)


def detect_pii(text: str) -> tuple[str, ...]:
    """Return sorted heuristic PII pattern labels found in text.

    Note: regex detection is imperfect and can yield both false positives and
    false negatives.
    """
    return tuple(label for label, pat in _PII_PATTERNS if pat.search(text))


def redact_pii(text: str) -> tuple[str, tuple[str, ...]]:
    """Replace matched heuristic PII spans with typed placeholders."""
    findings: list[str] = []
    redacted = text
    for label, pat in _PII_PATTERNS:
        if pat.search(redacted):
            findings.append(label)
            redacted = pat.sub(f"[REDACTED_{label.upper()}]", redacted)
    return redacted, tuple(findings)


def detect_policy_flags(text: str, forbidden_terms: tuple[str, ...] = ()) -> tuple[str, ...]:
    """Flag prompt-injection, unsafe directives, or configured forbidden terms."""
    flags = [label for label, pat in _INJECTION_PATTERNS if pat.search(text)]
    lowered = text.casefold()
    for term in forbidden_terms:
        if term and term.casefold() in lowered:
            flags.append(f"forbidden_term:{term}")
    return tuple(flags)


def score_quality(text: str, title: str = "") -> float:
    """Transparent heuristic quality score in [0.0, 1.0]."""
    if not text:
        return 0.0
    length_score = min(len(text) / 80.0, 1.0)
    alnum_ratio = sum(ch.isalnum() or ch.isspace() for ch in text) / len(text)
    words = text.split()
    unique_ratio = len({w.casefold() for w in words}) / len(words) if words else 0.0
    title_bonus = 0.1 if title.strip() else 0.0
    score = 0.4 * length_score + 0.3 * alnum_ratio + 0.2 * unique_ratio + title_bonus
    return round(min(max(score, 0.0), 1.0), 4)


def ingest_records(
    raw_records: list[RawRecord] | tuple[RawRecord, ...],
    policy: IngestionPolicy | None = None,
    *,
    prior_hashes: frozenset[str] = frozenset(),
    prior_by_source: dict[str, SourceRecord] | None = None,
) -> IngestionResult:
    """Normalize, validate, filter, deduplicate, and version raw records."""
    cfg = policy or IngestionPolicy()
    accepted: list[SourceRecord] = []
    rejected: list[RejectedRecord] = []
    conflicts: list[ConflictRecord] = []
    seen_hashes = set(prior_hashes)
    by_source: dict[str, SourceRecord] = dict(prior_by_source or {})
    duplicates_skipped = 0

    for raw in raw_records:
        uri = raw.provenance.source_uri
        if cfg.require_authorized and not raw.provenance.authorized:
            rejected.append(RejectedRecord(raw.source_id, "unauthorized_source", uri))
            continue

        title = normalize_text(raw.title)
        text = normalize_text(raw.text)
        if len(text) < cfg.min_text_length:
            rejected.append(RejectedRecord(raw.source_id, "text_too_short", uri))
            continue
        if len(text) > cfg.max_text_length:
            rejected.append(RejectedRecord(raw.source_id, "text_too_long", uri))
            continue

        policy_flags = detect_policy_flags(f"{title}\n{text}", cfg.forbidden_terms)
        if cfg.block_policy_flags and policy_flags:
            rejected.append(
                RejectedRecord(raw.source_id, f"policy_blocked:{','.join(policy_flags)}", uri)
            )
            continue

        pii_findings = detect_pii(f"{title}\n{text}")
        redacted = False
        if pii_findings:
            if cfg.pii_mode == "reject":
                rejected.append(
                    RejectedRecord(raw.source_id, f"pii_detected:{','.join(pii_findings)}", uri)
                )
                continue
            if cfg.pii_mode == "redact":
                title, _ = redact_pii(title)
                text, _ = redact_pii(text)
                redacted = True

        content_hash = sha256_text(f"{title}\n{text}")
        if content_hash in seen_hashes:
            if cfg.reject_duplicates:
                rejected.append(RejectedRecord(raw.source_id, "duplicate_content", uri))
            else:
                duplicates_skipped += 1
            continue

        quality = score_quality(text, title)
        if quality < cfg.min_quality_score:
            rejected.append(RejectedRecord(raw.source_id, f"low_quality:{quality}", uri))
            continue

        supersedes_hash: str | None = None
        version = 1
        previous = by_source.get(raw.source_id)
        if previous is not None and previous.content_hash != content_hash:
            supersedes_hash = previous.content_hash
            version = previous.version + 1
            conflicts.append(
                ConflictRecord(
                    source_id=raw.source_id,
                    previous_hash=previous.content_hash,
                    new_hash=content_hash,
                    previous_uri=previous.provenance.source_uri,
                    new_uri=uri,
                )
            )

        record = SourceRecord(
            source_id=raw.source_id,
            title=title,
            text=text,
            content_hash=content_hash,
            provenance=raw.provenance,
            version=version,
            quality_score=quality,
            pii_findings=pii_findings,
            redacted=redacted,
            policy_flags=policy_flags,
            supersedes_hash=supersedes_hash,
            metadata=dict(raw.metadata),
        )
        seen_hashes.add(content_hash)
        by_source[raw.source_id] = record
        accepted.append(record)

    return IngestionResult(
        accepted=tuple(accepted),
        rejected=tuple(rejected),
        duplicates_skipped=duplicates_skipped,
        conflicts=tuple(conflicts),
        seen_hashes=frozenset(seen_hashes),
    )
