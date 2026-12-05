"""Centralized configuration loader for `configs/experiment.yaml`."""

from __future__ import annotations

from pathlib import Path
from typing import Any

from src.utils.paths import CONFIGS_DIR

DEFAULT_CONFIG_PATH: Path = CONFIGS_DIR / "experiment.yaml"


def load_config(config_path: Path | None = None) -> dict[str, Any]:
    """Load and validate the central YAML experiment configuration."""
    target = Path(config_path) if config_path is not None else DEFAULT_CONFIG_PATH
    if not target.exists():
        raise FileNotFoundError(f"Configuration file not found: {target}")
    try:
        import yaml  # type: ignore[import-untyped]
    except ImportError as exc:
        raise RuntimeError(
            "PyYAML (`pyyaml`) is required to load configs/experiment.yaml. "
            "Install project dependencies first (Step 2)."
        ) from exc

    with target.open("r", encoding="utf-8") as fh:
        data = yaml.safe_load(fh)
    if not isinstance(data, dict):
        raise ValueError(f"Expected mapping at root of {target}, got {type(data).__name__}")
    return data
