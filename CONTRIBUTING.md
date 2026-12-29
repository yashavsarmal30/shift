# Contributing to Shift

Read the development contract, the active task in the progress ledger and its phase acceptance checks before editing. Keep evidence and handoff notes alongside the implementation. [Development contract](AGENTS.md) · [Progress](instructions/PROGRESS.md) · [Handoff](instructions/state/HANDOFF.md)

## Local checks

Use Python 3.12 and uv at the repository root.

```shell
uv sync --locked --python 3.12
uv run --locked shift doctor --config configs/local.toml --json
uv run --locked python -m unittest discover -s tests/unit -v
uv run --locked ruff check src tests
```

Document the exact checks run, environment and any remaining validation gaps. For changes involving real training, include the model and data revisions, seeds, split definitions and before/after evidence. Keep private training inputs, credentials, and model weights outside version control.

Include attribution and applicable license text with reused material. Submit independent platform code under the project’s MIT terms. [Platform license](LICENSE-SHIFT) · [Third-party notices](THIRD_PARTY_NOTICES.md) · [Community expectations](CODE_OF_CONDUCT.md)
