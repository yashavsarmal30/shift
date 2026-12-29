# 0001 — Local Python package

Accepted 2026-12-29 for P00-T02. Package the platform under src/shift with the shift CLI and the provisional distribution name shift-continual. Support CPython 3.12 for this initial profile, verified on Windows with 3.12.14. The legacy SEAL scripts remain a separate installation.

Use TOML, argparse, pathlib and unittest from the standard library. The doctor can run offline before model libraries or a workspace data directory exist. Relative configuration paths are anchored to the config file. Installing the upstream research requirements would introduce GPU and service dependencies before any platform operation needs them.

Use uv 0.11.14, its matching build backend and the checked-in uv.lock. Ruff 0.15.10 is a development dependency. The pinned packages resolved from PyPI. The wheel smoke test is recorded in [the evidence ledger](../../instructions/state/EVIDENCE.md#e-p00-t02-01). Revisit the Python range and optional dependency groups when a real trainer is integrated.
