"""Sliding-window rate limiting and optional HS256 OIDC/JWT validation."""

from __future__ import annotations

import base64
import hashlib
import hmac
import json
import threading
import time
from collections import deque
from dataclasses import dataclass
from typing import Any


class RateLimitExceeded(RuntimeError):
    """Raised when a tenant or session exceeds its sliding-window request quota."""

    def __init__(self, message: str, retry_after_seconds: int = 1) -> None:
        super().__init__(message)
        self.retry_after_seconds = max(1, int(retry_after_seconds))


class SlidingWindowRateLimiter:
    """Thread-safe in-memory sliding-window limiter keyed by arbitrary scope string."""

    def __init__(self, max_requests: int = 60, window_seconds: float = 60.0) -> None:
        self.max_requests = max_requests
        self.window_seconds = float(window_seconds)
        self._lock = threading.Lock()
        self._events: dict[str, deque[float]] = {}

    def check(self, key: str, *, now: float | None = None) -> None:
        ts = time.monotonic() if now is None else now
        cutoff = ts - self.window_seconds
        with self._lock:
            dq = self._events.setdefault(key, deque())
            while dq and dq[0] <= cutoff:
                dq.popleft()
            if len(dq) >= self.max_requests:
                retry = int(max(1.0, (dq[0] + self.window_seconds) - ts))
                raise RateLimitExceeded(
                    f"Rate limit exceeded for {key!r}: {self.max_requests}/{self.window_seconds:.0f}s",
                    retry_after_seconds=retry,
                )
            dq.append(ts)


@dataclass(frozen=True)
class OIDCConfig:
    """Optional OIDC/JWT verification settings (HS256 built-in; asymmetric needs PyJWT)."""

    issuer: str
    audience: str
    hs256_secret: str | None = None
    leeway_seconds: int = 30
    default_role: str = "viewer"
    default_tenant: str = "default"


def _b64url_decode(segment: str) -> bytes:
    pad = "=" * ((4 - len(segment) % 4) % 4)
    return base64.urlsafe_b64decode((segment + pad).encode("ascii"))


def _b64url_encode(data: bytes) -> str:
    return base64.urlsafe_b64encode(data).rstrip(b"=").decode("ascii")


def mint_hs256_jwt(claims: dict[str, Any], secret: str) -> str:
    """Helper for generating HS256 JWT tokens in tests and local OIDC setups."""
    header = _b64url_encode(
        json.dumps({"alg": "HS256", "typ": "JWT"}, separators=(",", ":")).encode()
    )
    payload = _b64url_encode(json.dumps(claims, separators=(",", ":")).encode())
    signing_input = f"{header}.{payload}".encode("ascii")
    sig = hmac.new(secret.encode("utf-8"), signing_input, hashlib.sha256).digest()
    return f"{header}.{payload}.{_b64url_encode(sig)}"


def verify_oidc_jwt(
    token: str,
    config: OIDCConfig,
    *,
    now_epoch: float | None = None,
) -> dict[str, Any]:
    """Validate an OIDC JWT token's signature, issuer, audience, and expiration."""
    parts = token.strip().split(".")
    if len(parts) != 3:
        raise ValueError("Invalid JWT structure")
    try:
        header = json.loads(_b64url_decode(parts[0]).decode("utf-8"))
        claims = json.loads(_b64url_decode(parts[1]).decode("utf-8"))
    except (ValueError, UnicodeDecodeError) as exc:
        raise ValueError(f"Malformed JWT payload: {exc}") from exc

    alg = str(header.get("alg", ""))
    if alg == "HS256":
        if not config.hs256_secret:
            raise ValueError("HS256 secret not configured for OIDC verification")
        signing_input = f"{parts[0]}.{parts[1]}".encode("ascii")
        expected = hmac.new(
            config.hs256_secret.encode("utf-8"), signing_input, hashlib.sha256
        ).digest()
        actual = _b64url_decode(parts[2])
        if not hmac.compare_digest(expected, actual):
            raise ValueError("Invalid JWT signature")
    else:
        raise ValueError(f"Unsupported JWT algorithm {alg!r} without external JWKS/PyJWT verifier")

    now = time.time() if now_epoch is None else now_epoch
    exp = claims.get("exp")
    if exp is None or not isinstance(exp, (int, float)):
        raise ValueError("JWT missing numeric exp claim")
    if now > float(exp) + config.leeway_seconds:
        raise ValueError("JWT token expired")
    nbf = claims.get("nbf")
    if nbf is not None and isinstance(nbf, (int, float)):
        if now + config.leeway_seconds < float(nbf):
            raise ValueError("JWT token not yet valid")
    if claims.get("iss") != config.issuer:
        raise ValueError(f"JWT issuer mismatch: expected {config.issuer!r}")
    aud = claims.get("aud")
    aud_list = aud if isinstance(aud, list) else [aud]
    if config.audience not in aud_list:
        raise ValueError(f"JWT audience mismatch: expected {config.audience!r}")
    if not claims.get("sub"):
        raise ValueError("JWT missing sub claim")
    return dict(claims)
