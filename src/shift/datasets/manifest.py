"""Deterministic versioned dataset manifests and split-leakage guards."""

from __future__ import annotations

import hashlib
import json
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from shift.core.contracts import (
    SCHEMA_VERSION,
    Provenance,
    QAItem,
    TaskContext,
    sha256_canonical_file,
    sha256_json,
)
from shift.ingestion.connectors import JsonlConnector, load_qa_jsonl
from shift.ingestion.pipeline import IngestionPolicy, ingest_records

SPLITS = ("train", "reward", "final")


class DatasetError(ValueError):
    """Raised on split leakage, hash mismatch, or invalid dataset manifest."""


@dataclass(frozen=True)
class SplitManifest:
    """Pinned hashes and counts for one split partition."""

    split: str
    context_file: str
    context_sha256: str
    context_count: int
    source_ids: tuple[str, ...]
    qa_file: str | None = None
    qa_sha256: str | None = None
    qa_count: int = 0

    def to_dict(self) -> dict[str, Any]:
        return {
            "split": self.split,
            "context_file": self.context_file,
            "context_sha256": self.context_sha256,
            "context_count": self.context_count,
            "source_ids": list(self.source_ids),
            "qa_file": self.qa_file,
            "qa_sha256": self.qa_sha256,
            "qa_count": self.qa_count,
        }


@dataclass(frozen=True)
class DatasetManifest:
    """Immutable deterministic manifest for a versioned multi-split dataset."""

    name: str
    dataset_version: str
    root_dir: str
    license: str
    splits: dict[str, SplitManifest]
    schema_version: str = SCHEMA_VERSION

    def to_dict(self) -> dict[str, Any]:
        return {
            "schema_version": self.schema_version,
            "name": self.name,
            "dataset_version": self.dataset_version,
            "root_dir": self.root_dir,
            "license": self.license,
            "splits": {k: self.splits[k].to_dict() for k in sorted(self.splits)},
        }


def build_split_assignments(
    source_ids: list[str] | tuple[str, ...],
    *,
    train_ratio: float = 0.5,
    reward_ratio: float = 0.25,
    seed: str = "shift-v1",
) -> dict[str, str]:
    """Deterministically assign unique source IDs to train, reward, or final."""
    if not (0.0 < train_ratio < 1.0 and 0.0 <= reward_ratio < 1.0):
        raise DatasetError("Invalid split ratios")
    if train_ratio + reward_ratio >= 1.0:
        raise DatasetError("train_ratio + reward_ratio must leave room for final split")
    unique_ids = sorted(set(source_ids))
    if len(unique_ids) < 3:
        raise DatasetError("Need at least 3 unique source_ids to populate all splits")

    scored = sorted(
        unique_ids,
        key=lambda sid: hashlib.sha256(f"{seed}:{sid}".encode("utf-8")).hexdigest(),
    )
    n = len(scored)
    n_train = max(1, round(n * train_ratio))
    n_reward = max(1, round(n * reward_ratio))
    if n_train + n_reward >= n:
        n_train = max(1, n - 2)
        n_reward = 1

    assignments: dict[str, str] = {}
    for idx, sid in enumerate(scored):
        if idx < n_train:
            assignments[sid] = "train"
        elif idx < n_train + n_reward:
            assignments[sid] = "reward"
        else:
            assignments[sid] = "final"
    return assignments


def build_manifest_from_split_dirs(
    root_dir: Path,
    *,
    name: str,
    license_name: str = "MIT",
    policy: IngestionPolicy | None = None,
) -> DatasetManifest:
    """Build and validate a deterministic manifest from contexts/*.jsonl and qa/*.jsonl."""
    root = root_dir.expanduser().resolve()
    splits: dict[str, SplitManifest] = {}
    seen_sources: dict[str, str] = {}
    seen_content_hashes: dict[str, str] = {}
    seen_qa_ids: dict[str, str] = {}

    for split in SPLITS:
        ctx_path = root / "contexts" / f"{split}.jsonl"
        if not ctx_path.exists():
            raise DatasetError(f"Missing context split file: {ctx_path}")
        connector = JsonlConnector(
            ctx_path,
            license_name=license_name,
            allowed_root=root,
        )
        batch = connector.fetch(limit=10_000)
        ingested = ingest_records(batch.records, policy=policy or IngestionPolicy())
        if ingested.rejected:
            reasons = [(r.source_id, r.reason) for r in ingested.rejected]
            raise DatasetError(f"Context split {split!r} rejected records: {reasons}")

        split_source_ids: list[str] = []
        for rec in ingested.accepted:
            if rec.source_id in seen_sources:
                raise DatasetError(
                    f"Split leakage: source_id {rec.source_id!r} appears in both "
                    f"{seen_sources[rec.source_id]!r} and {split!r}"
                )
            if rec.content_hash in seen_content_hashes:
                raise DatasetError(
                    f"Split leakage: duplicate content hash appears in both "
                    f"{seen_content_hashes[rec.content_hash]!r} and {split!r}"
                )
            seen_sources[rec.source_id] = split
            seen_content_hashes[rec.content_hash] = split
            split_source_ids.append(rec.source_id)

        qa_path = root / "qa" / f"{split}.jsonl"
        qa_rel: str | None = None
        qa_hash: str | None = None
        qa_count = 0
        if qa_path.exists():
            qa_items = load_qa_jsonl(qa_path)
            split_id_set = set(split_source_ids)
            for item in qa_items:
                if item.source_id not in split_id_set:
                    raise DatasetError(
                        f"QA source mismatch in split {split!r}: {item.item_id!r} references "
                        f"unknown source_id {item.source_id!r}"
                    )
                if item.item_id in seen_qa_ids:
                    raise DatasetError(
                        f"QA leakage: item_id {item.item_id!r} appears in both "
                        f"{seen_qa_ids[item.item_id]!r} and {split!r}"
                    )
                seen_qa_ids[item.item_id] = split
            qa_rel = qa_path.relative_to(root).as_posix()
            qa_hash = sha256_canonical_file(qa_path)
            qa_count = len(qa_items)

        splits[split] = SplitManifest(
            split=split,
            context_file=ctx_path.relative_to(root).as_posix(),
            context_sha256=sha256_canonical_file(ctx_path),
            context_count=len(ingested.accepted),
            source_ids=tuple(sorted(split_source_ids)),
            qa_file=qa_rel,
            qa_sha256=qa_hash,
            qa_count=qa_count,
        )

    version_payload = {
        "name": name,
        "license": license_name,
        "splits": {k: splits[k].to_dict() for k in sorted(splits)},
    }
    dataset_version = f"{name}-{sha256_json(version_payload)[:16]}"
    return DatasetManifest(
        name=name,
        dataset_version=dataset_version,
        root_dir=root.as_posix(),
        license=license_name,
        splits=splits,
    )


def save_manifest(manifest: DatasetManifest, path: Path) -> Path:
    """Persist manifest JSON deterministically."""
    path.parent.mkdir(parents=True, exist_ok=True)
    rendered = json.dumps(manifest.to_dict(), indent=2, sort_keys=True) + "\n"
    path.write_text(rendered, encoding="utf-8")
    return path


def load_manifest(path: Path) -> DatasetManifest:
    """Load and validate a DatasetManifest from disk."""
    raw = json.loads(path.read_text(encoding="utf-8"))
    if raw.get("schema_version") != SCHEMA_VERSION:
        raise DatasetError(f"Unsupported manifest schema version: {raw.get('schema_version')}")
    splits: dict[str, SplitManifest] = {}
    for key, val in raw["splits"].items():
        splits[key] = SplitManifest(
            split=val["split"],
            context_file=val["context_file"],
            context_sha256=val["context_sha256"],
            context_count=int(val["context_count"]),
            source_ids=tuple(val["source_ids"]),
            qa_file=val.get("qa_file"),
            qa_sha256=val.get("qa_sha256"),
            qa_count=int(val.get("qa_count", 0)),
        )
    return DatasetManifest(
        name=raw["name"],
        dataset_version=raw["dataset_version"],
        root_dir=raw["root_dir"],
        license=raw["license"],
        splits=splits,
        schema_version=raw["schema_version"],
    )


def verify_manifest_files(manifest: DatasetManifest, root_dir: Path | None = None) -> None:
    """Verify every context and QA file hash matches the immutable manifest."""
    root = Path(root_dir or manifest.root_dir).resolve()
    for split, spec in manifest.splits.items():
        ctx_path = (root / spec.context_file).resolve()
        if not ctx_path.exists():
            raise DatasetError(f"Missing context file for {split!r}: {ctx_path}")
        actual = sha256_canonical_file(ctx_path)
        if actual != spec.context_sha256:
            raise DatasetError(
                f"Context hash mismatch for {split!r}: expected {spec.context_sha256}, got {actual}"
            )
        if spec.qa_file is not None:
            qa_path = (root / spec.qa_file).resolve()
            if not qa_path.exists():
                raise DatasetError(f"Missing QA file for {split!r}: {qa_path}")
            actual_qa = sha256_canonical_file(qa_path)
            if actual_qa != spec.qa_sha256:
                raise DatasetError(
                    f"QA hash mismatch for {split!r}: expected {spec.qa_sha256}, got {actual_qa}"
                )


def load_context_split(
    manifest: DatasetManifest,
    split: str,
    *,
    root_dir: Path | None = None,
    policy: IngestionPolicy | None = None,
) -> tuple[TaskContext, ...]:
    """Load context-only TaskContext items for a split. Never reads QA files."""
    if split not in manifest.splits:
        raise DatasetError(f"Unknown split {split!r}")
    root = Path(root_dir or manifest.root_dir).resolve()
    spec = manifest.splits[split]
    ctx_path = (root / spec.context_file).resolve()
    ctx_path.relative_to(root)
    if sha256_canonical_file(ctx_path) != spec.context_sha256:
        raise DatasetError(f"Context file hash mismatch for split {split!r}")
    connector = JsonlConnector(ctx_path, license_name=manifest.license, allowed_root=root)
    ingested = ingest_records(connector.fetch(limit=10_000).records, policy=policy)
    if ingested.rejected:
        raise DatasetError(f"Unexpected rejection loading split {split!r}: {ingested.rejected}")
    contexts: list[TaskContext] = []
    for rec in ingested.accepted:
        contexts.append(
            TaskContext(
                context_id=f"{manifest.dataset_version}:{split}:{rec.source_id}",
                source_id=rec.source_id,
                title=rec.title,
                text=rec.text,
                dataset_version=manifest.dataset_version,
                split=split,
                content_hash=rec.content_hash,
                provenance=Provenance(
                    source_uri=rec.provenance.source_uri,
                    connector=rec.provenance.connector,
                    owner=rec.provenance.owner,
                    tenant=rec.provenance.tenant,
                    license=rec.provenance.license,
                    visibility=rec.provenance.visibility,
                    authorized=rec.provenance.authorized,
                    revision=manifest.dataset_version,
                ),
            )
        )
    return tuple(contexts)


def load_qa_split(
    manifest: DatasetManifest,
    split: str,
    *,
    root_dir: Path | None = None,
    purpose: str = "evaluation",
) -> tuple[QAItem, ...]:
    """Explicit evaluation-only QA loader. Rejects non-evaluation access intent."""
    if purpose not in {"evaluation", "reward"}:
        raise DatasetError(
            f"QA split {split!r} may only be loaded for evaluation or reward, not {purpose!r}"
        )
    if split == "final" and purpose == "reward":
        raise DatasetError("Final held-out QA split cannot be used for reward selection")
    if split not in manifest.splits:
        raise DatasetError(f"Unknown split {split!r}")
    spec = manifest.splits[split]
    if spec.qa_file is None or spec.qa_sha256 is None:
        raise DatasetError(f"Split {split!r} has no QA file")
    root = Path(root_dir or manifest.root_dir).resolve()
    qa_path = (root / spec.qa_file).resolve()
    qa_path.relative_to(root)
    if sha256_canonical_file(qa_path) != spec.qa_sha256:
        raise DatasetError(f"QA file hash mismatch for split {split!r}")
    return load_qa_jsonl(qa_path)
