"""Reusable secret scanner for Shift source, config, and docs (zero third-party deps)."""

from __future__ import annotations

import re
import sys
from pathlib import Path

_PATTERNS: tuple[tuple[str, re.Pattern[str]], ...] = (
    ("api_token", re.compile(r"\b(?:sk|pk|ghp|hf)_[A-Za-z0-9]{20,}\b")),
    ("private_key", re.compile(r"BEGIN (?:RSA |EC |OPENSSH )?PRIVATE KEY")),
    ("aws_key", re.compile(r"\bAKIA[0-9A-Z]{16}\b")),
)
_SCAN_ROOTS = ("src", "tests", "configs", "scripts", "benchmarks", "docs", ".github")
_EXTENSIONS = {".py", ".toml", ".yml", ".yaml", ".md", ".html", ".json", ".sql"}


def scan_repo(root: Path) -> list[tuple[str, str, int]]:
    findings: list[tuple[str, str, int]] = []
    for folder in _SCAN_ROOTS:
        base = root / folder
        if not base.exists():
            continue
        for path in base.rglob("*"):
            if not path.is_file() or path.suffix.lower() not in _EXTENSIONS:
                continue
            if "__pycache__" in path.parts:
                continue
            text = path.read_text(encoding="utf-8", errors="ignore")
            for idx, line in enumerate(text.splitlines(), start=1):
                for label, pattern in _PATTERNS:
                    if pattern.search(line):
                        findings.append((path.relative_to(root).as_posix(), label, idx))
    return findings


def main() -> int:
    root = Path(__file__).resolve().parents[1]
    hits = scan_repo(root)
    if hits:
        for rel, label, line_no in hits:
            print(f"SECRET_SCAN_HIT {label} {rel}:{line_no}", file=sys.stderr)
        return 1
    print("SECRET_SCAN_OK: 0 hits")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
