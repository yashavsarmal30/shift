# Phase 07 — Release and evidence
Read [quality](../instructions/10-quality-and-release.md), [evaluation](../instructions/06-evaluation.md), [research](../instructions/02-research-and-licensing.md).

## P07-T01 — Enterprise learning demo
Prerequisites: P04-T03, P03-T03, P05-T02.
Run fictional enterprise scenario from baseline through no-context adaptation, outer policy update, subsequent correction/new learning, retention checks, approval, inference deployment, rollback. Provide runnable commands and sample dataset.
Gate: actual end-to-end run with artifacts, metrics, versions, and rollback; include any failed results instead of cherry-picking.

## P07-T02 — Baseline comparisons and reporting
Prerequisites: P07-T01.
Run base, RAG, raw SFT, synthetic SFT, self-edit and retention variants where possible; record matched budgets or differences, sample size and configs. Collect raw results and report limitations; original paper figures separate from local results.
Gate: actual measured comparison in documented small profile; if any required baseline cannot run, mark BLOCKED or explicitly seek revised scope. No invented accuracy.

## P07-T03 — CI and distribution
Prerequisites: P04-T03, P05-T03, P06-T02.
Set up CI, dependency/secret scans, package builds, installation/quickstart docs, deployment runbook, contribution/security/citation/licenses/changelog; verify clean install and container deployment. Preserve agent pack.
Gate: execute feasible CI-equivalent commands, package build/install and core regression; test clean deployment as supported, report any unavailable hosted CI checks.

## P07-T04 — Final verification and release preparation
Prerequisites: P07-T02, P07-T03.
Review all task evidence, open blockers and research mapping. Verify no keys/private data/unlicensed weights in distribution. Produce final report with tests, actual metrics, compatibility, limitations, status and next roadmap. Commit locally if authorized and prepare version/tag; remote publish only when authorized.
Gate: every required predecessor DONE, file/package integrity verified, readiness statement matches actual validation. If blocked, publish internal progress report not false release claims.

Phase exit: GitHub-ready verified release candidate or explicit incomplete status; never claim universal enterprise production readiness.
