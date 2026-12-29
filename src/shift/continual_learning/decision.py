"""Auditable adaptation decision engine (manual default, opt-in automated triggers)."""

from __future__ import annotations

from dataclasses import asdict, dataclass
from typing import Any, Literal

from shift.core.contracts import SourceRecord

DecisionAction = Literal[
    "skip_duplicate",
    "reject_policy",
    "route_to_review",
    "prefer_retrieval",
    "adapt_weights",
]
TriggerMode = Literal["manual", "scheduled", "feedback"]


@dataclass(frozen=True)
class AdaptationDecisionPolicy:
    """Explicit thresholds governing whether incoming knowledge triggers adaptation."""

    min_quality_score: float = 0.4
    min_records_for_adaptation: int = 1
    max_records_per_cycle: int = 20
    max_estimated_seconds: float = 600.0
    estimated_seconds_per_record: float = 20.0
    trigger_mode: TriggerMode = "manual"
    allow_scheduled_triggers: bool = False
    allow_feedback_triggers: bool = False
    require_human_approval: bool = True
    prefer_retrieval_for_ephemeral: bool = True


@dataclass(frozen=True)
class AdaptationDecision:
    """Structured, auditable decision explaining why and how to handle incoming records."""

    action: DecisionAction
    reasons: tuple[str, ...]
    source_ids: tuple[str, ...]
    trigger_mode: TriggerMode
    requires_human_approval: bool
    auto_deploy_permitted: bool
    estimated_seconds: float
    novel_count: int
    duplicate_count: int
    conflict_count: int

    def to_dict(self) -> dict[str, Any]:
        data = asdict(self)
        data["reasons"] = list(self.reasons)
        data["source_ids"] = list(self.source_ids)
        return data


def decide_adaptation(
    records: tuple[SourceRecord, ...] | list[SourceRecord],
    *,
    known_hashes: frozenset[str] = frozenset(),
    known_by_source: dict[str, str] | None = None,
    policy: AdaptationDecisionPolicy | None = None,
    ephemeral: bool = False,
    trigger: TriggerMode = "manual",
) -> AdaptationDecision:
    """Deterministically decide skip/reject/review/retrieve/adapt for incoming records.

    Manual approval is enforced by default; no decision permits automatic unapproved deployment.
    """
    cfg = policy or AdaptationDecisionPolicy()
    prior_sources = known_by_source or {}
    reasons: list[str] = []
    source_ids = tuple(sorted({r.source_id for r in records}))

    if trigger == "scheduled" and not cfg.allow_scheduled_triggers:
        return AdaptationDecision(
            action="route_to_review",
            reasons=("scheduled_triggers_disabled",),
            source_ids=source_ids,
            trigger_mode=trigger,
            requires_human_approval=True,
            auto_deploy_permitted=False,
            estimated_seconds=0.0,
            novel_count=0,
            duplicate_count=0,
            conflict_count=0,
        )
    if trigger == "feedback" and not cfg.allow_feedback_triggers:
        return AdaptationDecision(
            action="route_to_review",
            reasons=("feedback_triggers_disabled",),
            source_ids=source_ids,
            trigger_mode=trigger,
            requires_human_approval=True,
            auto_deploy_permitted=False,
            estimated_seconds=0.0,
            novel_count=0,
            duplicate_count=0,
            conflict_count=0,
        )

    if not records:
        return AdaptationDecision(
            action="skip_duplicate",
            reasons=("empty_batch",),
            source_ids=(),
            trigger_mode=trigger,
            requires_human_approval=True,
            auto_deploy_permitted=False,
            estimated_seconds=0.0,
            novel_count=0,
            duplicate_count=0,
            conflict_count=0,
        )

    # Check authorization and policy flags first — cannot be bypassed.
    for rec in records:
        if not rec.provenance.authorized:
            return AdaptationDecision(
                action="reject_policy",
                reasons=(f"unauthorized_source:{rec.source_id}",),
                source_ids=source_ids,
                trigger_mode=trigger,
                requires_human_approval=True,
                auto_deploy_permitted=False,
                estimated_seconds=0.0,
                novel_count=0,
                duplicate_count=0,
                conflict_count=0,
            )
        if rec.policy_flags:
            return AdaptationDecision(
                action="reject_policy",
                reasons=(f"policy_flags:{rec.source_id}:{','.join(rec.policy_flags)}",),
                source_ids=source_ids,
                trigger_mode=trigger,
                requires_human_approval=True,
                auto_deploy_permitted=False,
                estimated_seconds=0.0,
                novel_count=0,
                duplicate_count=0,
                conflict_count=0,
            )

    novel_count = 0
    duplicate_count = 0
    conflict_count = 0
    low_quality: list[str] = []

    for rec in records:
        if rec.content_hash in known_hashes:
            duplicate_count += 1
            continue
        prev_hash = prior_sources.get(rec.source_id)
        if prev_hash is not None and prev_hash != rec.content_hash:
            conflict_count += 1
        elif rec.supersedes_hash is not None:
            conflict_count += 1
        novel_count += 1
        if rec.quality_score < cfg.min_quality_score:
            low_quality.append(rec.source_id)

    est_seconds = round(novel_count * cfg.estimated_seconds_per_record, 2)

    if novel_count == 0:
        return AdaptationDecision(
            action="skip_duplicate",
            reasons=("all_records_already_known",),
            source_ids=source_ids,
            trigger_mode=trigger,
            requires_human_approval=True,
            auto_deploy_permitted=False,
            estimated_seconds=0.0,
            novel_count=0,
            duplicate_count=duplicate_count,
            conflict_count=0,
        )

    if conflict_count > 0:
        reasons.append(f"contradiction_or_correction_detected:{conflict_count}")
        return AdaptationDecision(
            action="route_to_review",
            reasons=tuple(reasons),
            source_ids=source_ids,
            trigger_mode=trigger,
            requires_human_approval=True,
            auto_deploy_permitted=False,
            estimated_seconds=est_seconds,
            novel_count=novel_count,
            duplicate_count=duplicate_count,
            conflict_count=conflict_count,
        )

    if low_quality:
        reasons.append(f"low_quality_evidence:{','.join(sorted(low_quality))}")
        return AdaptationDecision(
            action="route_to_review",
            reasons=tuple(reasons),
            source_ids=source_ids,
            trigger_mode=trigger,
            requires_human_approval=True,
            auto_deploy_permitted=False,
            estimated_seconds=est_seconds,
            novel_count=novel_count,
            duplicate_count=duplicate_count,
            conflict_count=conflict_count,
        )

    if ephemeral and cfg.prefer_retrieval_for_ephemeral:
        return AdaptationDecision(
            action="prefer_retrieval",
            reasons=("ephemeral_knowledge_suited_for_retrieval",),
            source_ids=source_ids,
            trigger_mode=trigger,
            requires_human_approval=True,
            auto_deploy_permitted=False,
            estimated_seconds=0.0,
            novel_count=novel_count,
            duplicate_count=duplicate_count,
            conflict_count=conflict_count,
        )

    if novel_count < cfg.min_records_for_adaptation:
        return AdaptationDecision(
            action="prefer_retrieval",
            reasons=(f"insufficient_records:{novel_count}<{cfg.min_records_for_adaptation}",),
            source_ids=source_ids,
            trigger_mode=trigger,
            requires_human_approval=True,
            auto_deploy_permitted=False,
            estimated_seconds=est_seconds,
            novel_count=novel_count,
            duplicate_count=duplicate_count,
            conflict_count=conflict_count,
        )

    if novel_count > cfg.max_records_per_cycle or est_seconds > cfg.max_estimated_seconds:
        return AdaptationDecision(
            action="route_to_review",
            reasons=(f"compute_budget_exceeded:records={novel_count},est_seconds={est_seconds}",),
            source_ids=source_ids,
            trigger_mode=trigger,
            requires_human_approval=True,
            auto_deploy_permitted=False,
            estimated_seconds=est_seconds,
            novel_count=novel_count,
            duplicate_count=duplicate_count,
            conflict_count=conflict_count,
        )

    reasons.append(f"novel_authorized_records:{novel_count}")
    return AdaptationDecision(
        action="adapt_weights",
        reasons=tuple(reasons),
        source_ids=source_ids,
        trigger_mode=trigger,
        requires_human_approval=cfg.require_human_approval,
        auto_deploy_permitted=False,
        estimated_seconds=est_seconds,
        novel_count=novel_count,
        duplicate_count=duplicate_count,
        conflict_count=conflict_count,
    )
