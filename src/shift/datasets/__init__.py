"""Versioned dataset manifests and strict train/reward/final split isolation."""

from .manifest import (
    DatasetError,
    DatasetManifest,
    SplitManifest,
    build_manifest_from_split_dirs,
    build_split_assignments,
    load_context_split,
    load_manifest,
    load_qa_split,
    save_manifest,
    verify_manifest_files,
)

__all__ = [
    "DatasetError",
    "DatasetManifest",
    "SplitManifest",
    "build_manifest_from_split_dirs",
    "build_split_assignments",
    "load_context_split",
    "load_manifest",
    "load_qa_split",
    "save_manifest",
    "verify_manifest_files",
]
