# Phase 00 — Research, environment and foundation
Read: [workflow](../instructions/01-workflow.md), [research](../instructions/02-research-and-licensing.md), [platform](../instructions/07-platform.md).

## P00-T01 — Environment and research inventory
Prerequisites: none.
Inspect current workspace, git, Python, installed tools, CPU/RAM/storage/GPU, network restrictions. Obtain paper and upstream reference at pinned revision; inspect complete paper and both research domains. Record access failures rather than guessing. Deliver docs/environment.md, source inventory and research-mapping initial entries.
Gate: actual environment commands and results recorded; verified paper/version and upstream revision/license documented, research methods and limitations mapped to verified locations. If sources unavailable, block research-dependent tasks; P00-T02 can proceed using environment evidence only.

## P00-T02 — Reproducible package foundation
Prerequisites: none; inspect environment even if T01 is blocked.
Create independent git workspace if needed, minimal Python package, pyproject.toml, lockfile, configuration, test/lint setup, .gitignore, example config, basic doctor command. Choose compatible dependencies and provisional name; avoid empty modules. Record architecture decision and actual version availability.
Gate: fresh install/import, doctor and minimal unit test execute; report environment limitations. No fake model or training logic.

## P00-T03 — Research and license plan
Prerequisites: P00-T01, P00-T02.
Select initial small trainable model and dataset; verify exact license and revisions, choose model training profile and identify original algorithms. Create license/notices/citation and architectural design, dataset and evaluation policy; initialize verified mapping of research mechanisms.
Gate: license compatibility checked, dataset split strategy and compute limits recorded, original paper vs extensions identified; no unsupported model claims.

Phase exit: all three tasks DONE; progress and research mapping verified.
