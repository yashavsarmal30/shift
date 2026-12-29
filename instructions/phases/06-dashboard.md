# Phase 06 — Administrative interface
Read [dashboard](../instructions/09-dashboard.md), [security](../instructions/08-security-and-deployment.md).

## P06-T01 — Connected administration views
Prerequisites: P04-T03, P05-T01.
Build UI for models, datasets, connectors, jobs, self-edits, actual training/reward/evaluation metrics, retention and versions. Empty/error/loading states and accessibility. Connect real endpoints.
Gate: UI via running backend shows actual job status, sample metrics only from persisted records, denied access/error states work; no simulated charts.

## P06-T02 — Governance and deployment flows
Prerequisites: P06-T01, P05-T02.
Approval, rejection, promotion, rollback, audit and policy settings via authenticated backend. Include clear irreversible/sensitive action confirmations and role boundaries.
Gate: end-to-end UI tests for approve/deploy/rollback of validated artifact, unauthorized and failed-gate cases denied, no inert required controls.

Phase exit: dashboard supported by genuine API and verified workflow.
