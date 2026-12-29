"""Authentication, RBAC, tenant isolation, and secret redaction."""

from .auth import (
    ROLE_PERMISSIONS,
    AuthorizationError,
    Principal,
    TenantIsolationError,
    authenticate_token,
    create_principal_token,
    hash_token,
    redact_secrets,
    require_permission,
    require_tenant_access,
    revoke_principal,
)
from .rate_limit import (
    OIDCConfig,
    RateLimitExceeded,
    SlidingWindowRateLimiter,
    mint_hs256_jwt,
    verify_oidc_jwt,
)

__all__ = [
    "OIDCConfig",
    "ROLE_PERMISSIONS",
    "AuthorizationError",
    "Principal",
    "RateLimitExceeded",
    "SlidingWindowRateLimiter",
    "TenantIsolationError",
    "authenticate_token",
    "create_principal_token",
    "hash_token",
    "mint_hs256_jwt",
    "redact_secrets",
    "require_permission",
    "require_tenant_access",
    "revoke_principal",
    "verify_oidc_jwt",
]
