"""Local settings for Shift."""

import tomllib
from dataclasses import dataclass
from pathlib import Path


class ConfigError(ValueError):
    """The configuration file could not be read or a setting is invalid."""


@dataclass(frozen=True)
class Config:
    data_dir: Path
    offline: bool


def load_config(path: Path | None = None) -> Config:
    """Load local settings without creating directories or contacting services."""
    default_dir = Path.home() / ".shift"
    if path is None:
        return Config(data_dir=default_dir, offline=True)

    try:
        path = Path(path).expanduser().absolute()
        with path.open("rb") as stream:
            document = tomllib.load(stream)
    except (OSError, ValueError, RuntimeError) as exc:
        raise ConfigError(f"Cannot read configuration {path}: {exc}") from exc

    unknown = document.keys() - {"local"}
    if unknown:
        raise ConfigError(f"Unknown top-level setting(s) in {path}: {', '.join(sorted(unknown))}")
    local = document.get("local", {})
    if not isinstance(local, dict):
        raise ConfigError(f"Expected a [local] table in {path}")
    unknown = local.keys() - {"data_dir", "offline"}
    if unknown:
        raise ConfigError(f"Unknown local setting(s) in {path}: {', '.join(sorted(unknown))}")

    offline = local.get("offline", True)
    if not isinstance(offline, bool):
        raise ConfigError(f"local.offline in {path} must be true or false")
    directory = local.get("data_dir", str(default_dir))
    if not isinstance(directory, str) or not directory.strip() or "\x00" in directory:
        raise ConfigError(f"local.data_dir in {path} must be a nonempty path string")
    try:
        data_dir = (path.parent / Path(directory).expanduser()).resolve()
    except (OSError, ValueError, RuntimeError) as exc:
        raise ConfigError(f"Invalid local.data_dir in {path}: {exc}") from exc
    return Config(data_dir=data_dir, offline=offline)
