# Phase 05 — Security, governance and self-hosting
Read [security](../instructions/08-security-and-deployment.md), [platform](../instructions/07-platform.md), [quality](../instructions/10-quality-and-release.md).

## P05-T01 — Auth and governance
Prerequisites: P04-T02.
Implement authentication, roles/tenant isolation, training/deploy separate permissions, secure credentials, audit, source permissions, PII controls and explicit approvals.
Gate: cross-tenant and role escalation denied, unauthorized training/deploy denied, logs redact sensitive values, approval cannot bypass evaluation.

## P05-T02 — Job hardening and operational limits
Prerequisites: P05-T01.
Validate worker isolation, quotas, cancellation/recovery, resource budgets and restricted egress, artifact safety, monitoring/log events. Test failure/recovery and denial.
Gate: real worker job within limit, malicious proposal rejected, tampered artifact denied, resource policy enforced, relevant security tests pass.

## P05-T03 — Self-hostable package
Prerequisites: P05-T02, P04-T04.
Docker/Compose, PostgreSQL migration and object storage where justified, healthchecks, persistent volumes, non-root, env example and backup/restore runbook.
Gate: if Docker available, build/start services, migrate, run actual minimal workflow with persistent artifacts after restart, backup/restore test; if unavailable, block validation and clearly document untested deployment. No simulated container success.

Phase exit: security and self-hosting controls validated in named environment, limitations disclosed.
