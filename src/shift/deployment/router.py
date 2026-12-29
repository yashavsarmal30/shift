"""Modular domain/skill LoRA router wired to decide_adaptation (ADR 0004)."""

from __future__ import annotations

import hashlib
from dataclasses import asdict, dataclass
from typing import Any

from shift.continual_learning import AdaptationDecisionPolicy, decide_adaptation
from shift.core.contracts import Provenance, SourceRecord, sha256_text


@dataclass(frozen=True)
class DomainAdapterModule:
    """Metadata describing one approved domain/skill LoRA module in the registry."""

    tenant: str
    domain: str
    candidate_id: str
    adapter_sha256: str
    previous_candidate_id: str | None = None
    description: str = ""
    keywords: tuple[str, ...] = ()
    composition_allowlist: tuple[str, ...] = ()
    canary_candidate_id: str | None = None
    canary_traffic_pct: int = 0
    shadow_candidate_id: str | None = None
    enabled: bool = True

    @classmethod
    def from_record(cls, rec: dict[str, Any]) -> "DomainAdapterModule":
        return cls(
            tenant=str(rec["tenant"]),
            domain=str(rec["domain"]),
            candidate_id=str(rec["candidate_id"]),
            adapter_sha256=str(rec["adapter_sha256"]),
            previous_candidate_id=rec.get("previous_candidate_id"),
            description=str(rec.get("description", "")),
            keywords=tuple(str(k) for k in rec.get("keywords", ())),
            composition_allowlist=tuple(str(d) for d in rec.get("composition_allowlist", ())),
            canary_candidate_id=rec.get("canary_candidate_id"),
            canary_traffic_pct=int(rec.get("canary_traffic_pct", 0)),
            shadow_candidate_id=rec.get("shadow_candidate_id"),
            enabled=bool(rec.get("enabled", True)),
        )


@dataclass(frozen=True)
class RouteDecision:
    """Deterministic serving decision explaining which adapter/RAG path handles a query."""

    route_kind: str  # "base" | "rag" | "domain_lora" | "composed_lora" | "session_lora"
    domain: str | None
    candidate_id: str | None
    secondary_candidates: tuple[str, ...] = ()
    slot_role: str = "primary"  # "primary" | "canary" | "shadow"
    shadow_candidate_id: str | None = None
    retrieval_enabled: bool = False
    fallback_used: bool = False
    reasons: tuple[str, ...] = ()

    def to_dict(self) -> dict[str, Any]:
        data = asdict(self)
        data["secondary_candidates"] = list(self.secondary_candidates)
        data["reasons"] = list(self.reasons)
        return data


def _stable_bucket(routing_key: str) -> int:
    digest = hashlib.sha256(routing_key.encode("utf-8")).digest()
    return int.from_bytes(digest[:4], "big") % 100


class HybridRouter:
    """Routes requests across base, RAG, isolated domain LoRAs, composition, or session LoRA."""

    def __init__(self, store: Any) -> None:
        self.store = store

    def route(
        self,
        *,
        tenant: str,
        query: str,
        requested_domain: str | None = None,
        compose_domains: list[str] | tuple[str, ...] = (),
        session_id: str | None = None,
        ephemeral: bool = False,
        allow_session_ttt: bool = True,
        single_slot_mode: bool = False,
        routing_key: str = "",
        policy: AdaptationDecisionPolicy | None = None,
    ) -> RouteDecision:
        # 1. Check ephemeral knowledge routing via decide_adaptation first.
        if ephemeral:
            rec = SourceRecord(
                source_id="ephemeral-query",
                title="query",
                text=query if len(query) >= 1 else "empty",
                content_hash=sha256_text(query),
                provenance=Provenance(
                    source_uri="api://router", connector="api", tenant=tenant, authorized=True
                ),
                quality_score=0.9,
            )
            dec = decide_adaptation(
                [rec],
                policy=policy or AdaptationDecisionPolicy(prefer_retrieval_for_ephemeral=True),
                ephemeral=True,
                trigger="manual",
            )
            if dec.action == "prefer_retrieval":
                return RouteDecision(
                    route_kind="rag",
                    domain=requested_domain,
                    candidate_id=None,
                    retrieval_enabled=True,
                    reasons=("ephemeral_routed_to_rag", *dec.reasons),
                )

        # 2. Check active unexpired session-scoped ephemeral LoRA (never leaks across sessions).
        if allow_session_ttt and session_id:
            try:
                sess = self.store.get_session_adapter(session_id, tenant=tenant)
                if sess.get("status") == "active" and sess.get("adapter_path"):
                    from datetime import datetime, timezone

                    exp = datetime.fromisoformat(str(sess["expires_at"]).replace("Z", "+00:00"))
                    if exp.tzinfo is None:
                        exp = exp.replace(tzinfo=timezone.utc)
                    if datetime.now(timezone.utc) < exp:
                        return RouteDecision(
                            route_kind="session_lora",
                            domain=f"session:{session_id}",
                            candidate_id=f"session:{session_id}",
                            reasons=("active_session_adapter",),
                        )
            except Exception:
                pass

        # Reversal switch: single_slot_mode falls straight back to legacy default slot.
        if single_slot_mode:
            active = self.store.get_active_deployment(tenant=tenant, slot="default")
            return RouteDecision(
                route_kind="domain_lora" if active else "base",
                domain="default" if active else None,
                candidate_id=str(active["candidate_id"]) if active else None,
                fallback_used=True,
                reasons=("single_slot_mode_enabled",),
            )

        modules = [
            DomainAdapterModule.from_record(r)
            for r in self.store.list_domain_adapters(tenant=tenant)
            if r.get("enabled", True)
        ]
        by_domain = {m.domain: m for m in modules}

        # 3. Allowlisted multi-domain adapter composition.
        if compose_domains:
            unique = [d for d in dict.fromkeys(compose_domains) if d in by_domain]
            if len(unique) >= 2:
                primary = by_domain[unique[0]]
                allowed_set = set(primary.composition_allowlist)
                secondaries = [d for d in unique[1:] if d in allowed_set]
                if len(secondaries) == len(unique) - 1:
                    return RouteDecision(
                        route_kind="composed_lora",
                        domain="+".join(unique),
                        candidate_id=primary.candidate_id,
                        secondary_candidates=tuple(by_domain[d].candidate_id for d in secondaries),
                        reasons=("allowlisted_domain_composition",),
                    )
                return RouteDecision(
                    route_kind="domain_lora",
                    domain=primary.domain,
                    candidate_id=primary.candidate_id,
                    fallback_used=True,
                    reasons=("composition_denied_not_allowlisted",),
                )

        # 4. Explicit domain match or deterministic keyword match.
        selected: DomainAdapterModule | None = None
        match_reason = ""
        if requested_domain and requested_domain in by_domain:
            selected = by_domain[requested_domain]
            match_reason = f"explicit_domain:{requested_domain}"
        elif not requested_domain:
            q_lower = query.casefold()
            best_score = 0
            for mod in modules:
                hits = sum(1 for kw in mod.keywords if kw and kw.casefold() in q_lower)
                if hits > best_score:
                    best_score = hits
                    selected = mod
                    match_reason = f"keyword_match:{mod.domain}:hits={hits}"

        if selected is not None:
            slot_role = "primary"
            cand_id = selected.candidate_id
            if (
                selected.canary_candidate_id
                and selected.canary_traffic_pct > 0
                and _stable_bucket(routing_key or query) < selected.canary_traffic_pct
            ):
                slot_role = "canary"
                cand_id = selected.canary_candidate_id
            return RouteDecision(
                route_kind="domain_lora",
                domain=selected.domain,
                candidate_id=cand_id,
                slot_role=slot_role,
                shadow_candidate_id=selected.shadow_candidate_id,
                reasons=(match_reason, f"slot_role:{slot_role}"),
            )

        # 5. Safe fallback to legacy active slot, or frozen base model.
        active = self.store.get_active_deployment(tenant=tenant, slot="default")
        if active is not None:
            return RouteDecision(
                route_kind="domain_lora",
                domain="default",
                candidate_id=str(active["candidate_id"]),
                fallback_used=True,
                reasons=("fallback_default_active_slot",),
            )
        return RouteDecision(
            route_kind="base",
            domain=None,
            candidate_id=None,
            reasons=("fallback_frozen_base",),
        )
