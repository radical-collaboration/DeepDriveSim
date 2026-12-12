"""Config loading utility for DeepDriveSim workflows."""

import os
from pathlib import Path

import yaml


def _expand(value):
    if isinstance(value, str):
        return os.path.expandvars(value)
    if isinstance(value, dict):
        return {k: _expand(v) for k, v in value.items()}
    if isinstance(value, list):
        return [_expand(v) for v in value]
    return value


def load_config(config_file: str) -> dict:
    """Load a YAML config file, expanding environment variables in string values,
    nested ones included."""
    path = Path(config_file)
    if not path.exists():
        raise FileNotFoundError(f"Config file not found: {config_file}")
    with open(path) as f:
        raw = yaml.safe_load(f) or {}
    if not isinstance(raw, dict):
        raise ValueError(f"{config_file}: expected a mapping of settings")
    return _expand(raw)
