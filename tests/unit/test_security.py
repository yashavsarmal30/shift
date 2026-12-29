"""Unit tests for token auth, RBAC duty separation, tenant isolation, and redaction."""

from __future__ import annotations

import tempfile
import unittest
from pathlib import Path

from shift.registry import RegistryStore
from shift.security import (
    AuthorizationError,
    TenantIsolationError,
    authenticate_token,
    create_principal_token,
    redact_secrets,
    require_permission,
    require_tenant_access,
)


class SecurityTests(unittest.TestCase):
    def test_auth_rbac_duty_separation_and_tenant_isolation(self):
        with tempfile.TemporaryDirectory() as tmp:
            store = RegistryStore(Path(tmp) / "reg.sqlite")
            trainer, trainer_tok = create_principal_token(
                store,
                principal_id="u-train",
                tenant="tenant-a",
                role="trainer",
                display_name="Trainer A",
            )
            deployer, _ = create_principal_token(
                store,
                principal_id="u-deploy",
                tenant="tenant-a",
                role="deployer",
                display_name="Deployer A",
            )

            authed = authenticate_token(store, f"Bearer {trainer_tok}")
            self.assertEqual(authed.principal_id, trainer.principal_id)

            with self.assertRaises(AuthorizationError):
                authenticate_token(store, "wrong-token")

            # Trainer cannot approve or deploy.
            require_permission(trainer, "train", store=store)
            with self.assertRaises(AuthorizationError):
                require_permission(trainer, "deploy", store=store)
            with self.assertRaises(AuthorizationError):
                require_permission(deployer, "approve", store=store)

            # Cross-tenant access denied and audited.
            with self.assertRaises(TenantIsolationError):
                require_tenant_access(trainer, "tenant-b", store=store)
            audits = store.list_audit_events(tenant="tenant-a")
            self.assertTrue(any(e["action"] == "authz.cross_tenant_denied" for e in audits))

    def test_secret_redaction(self):
        payload = {
            "api_key": "super-secret",
            "nested": {"authorization": "Bearer abc123", "note": "key=sk_1234567890abcdef"},
        }
        red = redact_secrets(payload)
        self.assertEqual(red["api_key"], "[REDACTED]")
        self.assertEqual(red["nested"]["authorization"], "[REDACTED]")
        self.assertNotIn("sk_1234567890abcdef", red["nested"]["note"])


if __name__ == "__main__":
    unittest.main()
