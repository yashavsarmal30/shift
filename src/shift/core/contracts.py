"""Versioned typed contracts for Shift learning, data, and evaluation."""

from __future__ import annotations

import hashlib
import json
import re
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any

SCHEMA_VERSION = "1.0.0"

_WHITESPACE_RE = re.compile(r"\s+")
_CONTROL_RE = re.compile(r"[\x00-\x08\x0b\x0c\x0e-\x1f\x7f]")
_PUNCT_RE = re.compile(r"[^\w\s]")
_ARTICLES_RE = re.compile(r"\b(?:a|an|the)\b")


def canonical_json(value: Any) -> str:
    """Serialize data deterministically as compact UTF-8 JSON."""
    return json.dumps(value, sort_keys=True, ensure_ascii=False, separators=(",", ":"))


def sha256_text(text: str) -> str:
    """Compute SHA-256 hex digest of UTF-8 text with LF-normalized line endings."""
    normalized = text.replace("\r\n", "\n").replace("\r", "\n")
    return hashlib.sha256(normalized.encode("utf-8")).hexdigest()


def sha256_canonical_file(path: Path) -> str:
    """Compute SHA-256 hex digest matching the dataset LF + single trailing LF pin."""
    text = path.read_text(encoding="utf-8").replace("\r\n", "\n").replace("\r", "\n")
    canonical = text.rstrip("\n") + "\n"
    return hashlib.sha256(canonical.encode("utf-8")).hexdigest()


def sha256_json(value: Any) -> str:
    """Compute SHA-256 hex digest of a JSON-serializable object."""
    return hashlib.sha256(canonical_json(value).encode("utf-8")).hexdigest()


def normalize_text(text: str) -> str:
    """Strip control characters and collapse whitespace without altering semantics."""
    cleaned = _CONTROL_RE.sub("", text.replace("\r\n", "\n").replace("\r", "\n"))
    return _WHITESPACE_RE.sub(" ", cleaned).strip()


def normalize_answer(text: str) -> str:
    """Normalize a short answer for exact-match evaluation.

    Matches ADR 0002: trim surrounding whitespace, collapse internal whitespace,
    and case-fold.
    """
    return _WHITESPACE_RE.sub(" ", text.strip()).casefold()


def normalize_squad_text(text: str) -> str:
    """Standard SQuAD v1.1 normalization (lowercase, strip punctuation/articles/whitespace)."""
    lowered = text.casefold()
    no_punct = _PUNCT_RE.sub(" ", lowered)
    no_articles = _ARTICLES_RE.sub(" ", no_punct)
    return _WHITESPACE_RE.sub(" ", no_articles).strip()


def squad_token_f1(prediction: str, reference: str) -> float:
    """Compute official SQuAD v1.1 bag-of-tokens F1 score in [0.0, 1.0]."""
    from collections import Counter

    pred_toks = normalize_squad_text(prediction).split()
    ref_toks = normalize_squad_text(reference).split()
    if not pred_toks and not ref_toks:
        return 1.0
    if not pred_toks or not ref_toks:
        return 0.0
    common = sum((Counter(pred_toks) & Counter(ref_toks)).values())
    if common == 0:
        return 0.0
    precision = common / len(pred_toks)
    recall = common / len(ref_toks)
    return round(2.0 * precision * recall / (precision + recall), 6)


def contains_gold_answer(prediction: str, reference: str) -> bool:
    """Return True when the normalized gold answer appears inside the prediction."""
    ref_norm = normalize_squad_text(reference)
    pred_norm = normalize_squad_text(prediction)
    return bool(ref_norm) and ref_norm in pred_norm


def check_structured_answer(prediction: str, reference: str) -> bool | None:
    """Deterministic structural verification for JSON/grid outputs (no eval/exec).

    Returns None when reference is not structured JSON; otherwise returns True/False
    comparing canonical parsed JSON equality.
    """
    ref_s = reference.strip()
    if not (ref_s.startswith(("{", "[")) and ref_s.endswith(("}", "]"))):
        return None
    try:
        ref_obj = json.loads(ref_s)
    except json.JSONDecodeError:
        return None
    pred_s = prediction.strip()
    # Extract first balanced JSON object/array if model added prose around it.
    if pred_s.startswith("```"):
        lines = [ln for ln in pred_s.splitlines() if not ln.strip().startswith("```")]
        pred_s = "\n".join(lines).strip()
    try:
        pred_obj = json.loads(pred_s)
    except json.JSONDecodeError:
        return False
    return canonical_json(pred_obj) == canonical_json(ref_obj)


@dataclass(frozen=True)
class Provenance:
    """Origin and governance metadata attached to records and artifacts."""

    source_uri: str
    connector: str
    owner: str = "local"
    tenant: str = "default"
    license: str = "unspecified"
    visibility: str = "internal"
    authorized: bool = True
    ingested_at: str = ""
    revision: str = ""
    schema_version: str = SCHEMA_VERSION

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


@dataclass(frozen=True)
class SourceRecord:
    """Normalized source knowledge record prior to adaptation."""

    source_id: str
    title: str
    text: str
    content_hash: str
    provenance: Provenance
    version: int = 1
    quality_score: float = 1.0
    pii_findings: tuple[str, ...] = ()
    redacted: bool = False
    policy_flags: tuple[str, ...] = ()
    supersedes_hash: str | None = None
    metadata: dict[str, Any] = field(default_factory=dict)
    schema_version: str = SCHEMA_VERSION

    def to_dict(self) -> dict[str, Any]:
        data = asdict(self)
        data["pii_findings"] = list(self.pii_findings)
        data["policy_flags"] = list(self.policy_flags)
        return data


@dataclass(frozen=True)
class QAItem:
    """Held-out evaluation item kept strictly outside proposal and training inputs."""

    item_id: str
    source_id: str
    question: str
    answer: str
    metadata: dict[str, Any] = field(default_factory=dict)
    schema_version: str = SCHEMA_VERSION

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


@dataclass(frozen=True)
class TaskContext:
    """Context handed to self-edit proposal and adaptation workers (never contains QA)."""

    context_id: str
    source_id: str
    title: str
    text: str
    dataset_version: str
    split: str
    content_hash: str
    provenance: Provenance
    task_kind: str = "knowledge"
    schema_version: str = SCHEMA_VERSION

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


@dataclass(frozen=True)
class TrainingExample:
    """A single validated supervised example derived from an authorized TaskContext."""

    prompt: str
    completion: str
    source_id: str
    context_hash: str
    kind: str = "qa"
    loss_on_completion_only: bool = True
    metadata: dict[str, Any] = field(default_factory=dict)
    schema_version: str = SCHEMA_VERSION

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


@dataclass(frozen=True)
class TrainingConfig:
    """Bounded, allowlisted inner-loop training configuration."""

    base_model_id: str
    base_revision: str
    device: str = "cpu"
    precision: str = "fp32"
    lora_rank: int = 4
    lora_alpha: int = 8
    lora_dropout: float = 0.0
    target_modules: tuple[str, ...] = ("q_proj", "v_proj")
    learning_rate: float = 3e-4
    max_steps: int = 4
    batch_size: int = 1
    gradient_accumulation_steps: int = 1
    max_seq_length: int = 128
    max_grad_norm: float = 1.0
    cpu_threads: int = 4
    seed: int = 42
    wall_clock_seconds: int = 600
    use_qlora: bool = False
    gradient_checkpointing: bool = False
    schema_version: str = SCHEMA_VERSION

    def to_dict(self) -> dict[str, Any]:
        data = asdict(self)
        data["target_modules"] = list(self.target_modules)
        return data


@dataclass(frozen=True)
class SelfEditProposal:
    """Validated structured proposal emitted by a model policy."""

    proposal_id: str
    context_id: str
    source_id: str
    context_hash: str
    policy_version: str
    examples: tuple[TrainingExample, ...]
    training_overrides: dict[str, Any] = field(default_factory=dict)
    raw_output: str = ""
    raw_output_hash: str = ""
    rationale: str = ""
    validation_notes: tuple[str, ...] = ()
    schema_version: str = SCHEMA_VERSION

    def to_dict(self) -> dict[str, Any]:
        data = asdict(self)
        data["examples"] = [ex.to_dict() for ex in self.examples]
        data["validation_notes"] = list(self.validation_notes)
        return data


@dataclass(frozen=True)
class CandidateArtifact:
    """Immutable record of an isolated trained adapter artifact."""

    candidate_id: str
    parent_model_id: str
    parent_revision: str
    adapter_path: str
    adapter_sha256: str
    adapter_bytes: int
    proposal_id: str
    context_id: str
    source_id: str
    training_config: TrainingConfig
    trainable_params: int
    total_params: int
    optimizer_steps: int
    initial_loss: float
    final_loss: float
    loss_history: tuple[float, ...]
    param_l2_delta: float
    elapsed_seconds: float
    peak_rss_bytes: int
    device: str
    status: str = "isolated"
    parent_artifact_id: str | None = None
    metadata: dict[str, Any] = field(default_factory=dict)
    schema_version: str = SCHEMA_VERSION

    def to_dict(self) -> dict[str, Any]:
        data = asdict(self)
        data["training_config"] = self.training_config.to_dict()
        data["loss_history"] = list(self.loss_history)
        return data


@dataclass(frozen=True)
class EvaluationResult:
    """Closed-book evaluation metrics for one model or candidate on one split."""

    eval_id: str
    subject_id: str
    split: str
    dataset_version: str
    scorer: str
    num_correct: int
    num_total: int
    accuracy: float
    retrieval_enabled: bool
    source_context_provided: bool
    decoding: dict[str, Any]
    predictions: tuple[dict[str, Any], ...] = ()
    elapsed_seconds: float = 0.0
    metadata: dict[str, Any] = field(default_factory=dict)
    schema_version: str = SCHEMA_VERSION

    def to_dict(self) -> dict[str, Any]:
        data = asdict(self)
        data["predictions"] = list(self.predictions)
        return data


@dataclass(frozen=True)
class RewardResult:
    """Gate-aware reward computation comparing candidate against baseline."""

    reward_id: str
    candidate_id: str
    baseline_eval_id: str
    candidate_eval_id: str
    total_reward: float
    components: dict[str, float]
    weights: dict[str, float]
    gates_passed: bool
    gate_failures: tuple[str, ...] = ()
    schema_version: str = SCHEMA_VERSION

    def to_dict(self) -> dict[str, Any]:
        data = asdict(self)
        data["gate_failures"] = list(self.gate_failures)
        return data


@dataclass(frozen=True)
class PolicyVersion:
    """Versioned outer-loop editing policy (separate from task candidate artifacts)."""

    policy_id: str
    round_index: int
    base_model_id: str
    base_revision: str
    parent_policy_id: str | None
    adapter_path: str | None
    adapter_sha256: str | None
    selected_proposal_ids: tuple[str, ...]
    mean_reward: float
    status: str = "active"
    metadata: dict[str, Any] = field(default_factory=dict)
    schema_version: str = SCHEMA_VERSION

    def to_dict(self) -> dict[str, Any]:
        data = asdict(self)
        data["selected_proposal_ids"] = list(self.selected_proposal_ids)
        return data
