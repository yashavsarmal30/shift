"""Token authentication, separate-duty RBAC, tenant isolation, and secret redaction."""

from __future__ import annotations

import hashlib
import hmac
import re
import secrets
from dataclasses import dataclass
from datetime import datetime, timedelta, timezone
from typing import Any

from shift.registry.store import RegistryStore

ROLE_PERMISSIONS: dict[str, frozenset[str]] = {
    "viewer": frozenset({"read"}),
    "ingestor": frozenset({"read", "ingest"}),
    "trainer": frozenset({"read", "train", "evaluate"}),
    "reviewer": frozenset({"read", "evaluate", "approve"}),
    "deployer": frozenset({"read", "deploy"}),
    "admin": frozenset({"read", "ingest", "train", "evaluate", "approve", "deploy", "admin"}),
}

_SENSITIVE_KEY_RE = re.compile(
    r"(?:password|secret|token|api[_-]?key|authorization|credential|private[_-]?key|dsn)",
    re.IGNORECASE,
)
_BEARER_VALUE_RE = re.compile(r"\b(?:Bearer\s+\S+|(?:sk|pk|ghp|hf|shf)_[A-Za-z0-9_-]{12,})\b")


class AuthorizationError(PermissionError):
    """Raised when authentication fails or a principal lacks a required permission."""


class TenantIsolationError(AuthorizationError):
    """Raised when a principal attempts to access another tenant's resource."""


@dataclass(frozen=True)
class Principal:
    """Authenticated caller identity scoped to one tenant and role."""

    principal_id: str
    tenant: str
    role: str
    display_name: str

    @property
    def permissions(self) -> frozenset[str]:
        return ROLE_PERMISSIONS.get(self.role, frozenset())


def hash_token(token: str) -> str:
    """Compute SHA-256 hex digest of an API bearer token for storage."""
    return hashlib.sha256(token.encode("utf-8")).hexdigest()


def create_principal_token(
    store: RegistryStore,
    *,
    principal_id: str,
    tenant: str,
    role: str,
    display_name: str,
    raw_token: str | None = None,
    expires_in_seconds: int | None = None,
) -> tuple[Principal, str]:
    """Create/rotate a principal and return (Principal, raw_token_once).

    Only the SHA-256 digest is persisted; callers must store the token externally.
    """
    if role not in ROLE_PERMISSIONS:
        raise ValueError(f"Unknown role {role!r}; allowed: {sorted(ROLE_PERMISSIONS)}")
    token = raw_token or f"shf_{secrets.token_urlsafe(24)}"
    expires_at: str | None = None
    if expires_in_seconds is not None:
        if expires_in_seconds <= 0:
            raise ValueError("expires_in_seconds must be positive")
        expires_at = (
            datetime.now(timezone.utc) + timedelta(seconds=expires_in_seconds)
        ).isoformat()
    store.upsert_principal(
        principal_id=principal_id,
        tenant=tenant,
        role=role,
        token_sha256=hash_token(token),
        display_name=display_name,
        expires_at=expires_at,
    )
    return Principal(principal_id, tenant, role, display_name), token


def revoke_principal(
    store: RegistryStore,
    *,
    principal_id: str,
    actor: str,
    tenant: str | None = None,
) -> dict[str, Any]:
    """Immediately revoke a principal's API token."""
    return store.revoke_principal(principal_id=principal_id, actor=actor, tenant=tenant)


def authenticate_token(store: RegistryStore, raw_token: str | None) -> Principal:
    """Validate a bearer token against stored SHA-256 hashes, expiry, and revocation."""
    if not raw_token or not raw_token.strip():
        raise AuthorizationError("Missing authentication token")
    cleaned = raw_token.strip()
    if cleaned.lower().startswith("bearer "):
        cleaned = cleaned[7:].strip()
    digest = hash_token(cleaned)
    row = store.get_principal_by_token_hash(digest)
    if row is None:
        raise AuthorizationError("Invalid or inactive authentication token")
    if row.get("revoked_at"):
        raise AuthorizationError("Authentication token has been revoked")
    exp_raw = row.get("expires_at")
    if exp_raw:
        exp_dt = datetime.fromisoformat(str(exp_raw).replace("Z", "+00:00"))
        if exp_dt.tzinfo is None:
            exp_dt = exp_dt.replace(tzinfo=timezone.utc)
        if datetime.now(timezone.utc) >= exp_dt:
            raise AuthorizationError("Authentication token has expired")
    # Constant-time defense-in-depth comparison after lookup.
    if not hmac.compare_digest(digest, hash_token(cleaned)):
        raise AuthorizationError("Invalid authentication token")
    return Principal(
        principal_id=str(row["principal_id"]),
        tenant=str(row["tenant"]),
        role=str(row["role"]),
        display_name=str(row["display_name"]),
    )


def require_permission(
    principal: Principal,
    permission: str,
    *,
    store: RegistryStore | None = None,
    resource_type: str = "api",
    resource_id: str = "*",
) -> None:
    """Ensure principal holds the explicit permission; log denials to audit trail."""
    if permission not in principal.permissions:
        if store is not None:
            store.record_audit(
                tenant=principal.tenant,
                actor=principal.principal_id,
                action=f"authz.denied.{permission}",
                resource_type=resource_type,
                resource_id=resource_id,
                outcome="denied",
                details={"role": principal.role, "required": permission},
            )
        raise AuthorizationError(
            f"Role {principal.role!r} lacks required permission {permission!r}"
        )


def require_tenant_access(
    principal: Principal,
    resource_tenant: str,
    *,
    store: RegistryStore | None = None,
    resource_type: str = "resource",
    resource_id: str = "*",
) -> None:
    """Enforce strict tenant isolation across reads, writes, training, and deploys."""
    if principal.tenant != resource_tenant:
        if store is not None:
            store.record_audit(
                tenant=principal.tenant,
                actor=principal.principal_id,
                action="authz.cross_tenant_denied",
                resource_type=resource_type,
                resource_id=resource_id,
                outcome="denied",
                details={"target_tenant": resource_tenant},
            )
        raise TenantIsolationError(
            f"Tenant {principal.tenant!r} cannot access resource owned by {resource_tenant!r}"
        )


def redact_secrets(value: Any) -> Any:
    """Recursively redact sensitive keys and token-like values before logging."""
    if isinstance(value, dict):
        return {
            k: "[REDACTED]" if _SENSITIVE_KEY_RE.search(str(k)) else redact_secrets(v)
            for k, v in value.items()
        }
    if isinstance(value, list):
        return [redact_secrets(v) for v in value]
    if isinstance(value, tuple):
        return tuple(redact_secrets(v) for v in value)
    if isinstance(value, str):
        return _BEARER_VALUE_RE.sub("[REDACTED_SECRET]", value)
    return value
