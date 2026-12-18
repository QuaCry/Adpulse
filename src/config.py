"""Configuration helpers for AdPulse.

Reads settings from configs/config.yaml and resolves relative paths against
the project root so scripts work no matter what directory you run them from.
"""

from pathlib import Path
from typing import Any

import yaml

# src/config.py -> parent is src/ -> parent.parent is the project root.
PROJECT_ROOT: Path = Path(__file__).resolve().parent.parent
DEFAULT_CONFIG_PATH: Path = PROJECT_ROOT / "configs" / "config.yaml"


def load_config(config_path: Path | str | None = None) -> dict[str, Any]:
    """Load YAML configuration into a Python dictionary.

    Args:
        config_path: Optional path to a YAML config file. Defaults to
            configs/config.yaml at the repository root.

    Returns:
        Dictionary containing the parsed configuration sections.

    Raises:
        FileNotFoundError: If the config file does not exist.
        ValueError: If the YAML file is empty or does not parse to a mapping.
    """
    path = Path(config_path) if config_path is not None else DEFAULT_CONFIG_PATH
    if not path.exists():
        raise FileNotFoundError(f"Configuration file not found: {path}")

    with path.open("r", encoding="utf-8") as file:
        config = yaml.safe_load(file)

    if not isinstance(config, dict):
        raise ValueError(f"Config file must contain a YAML mapping: {path}")

    return config


def resolve_path(relative_or_absolute: str | Path) -> Path:
    """Resolve a path relative to the project root if it is not already absolute."""
    path = Path(relative_or_absolute)
    if path.is_absolute():
        return path
    return PROJECT_ROOT / path
