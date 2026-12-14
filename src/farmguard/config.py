"""Load experiment configs (YAML with optional single-parent inheritance)."""

from __future__ import annotations

import copy
from pathlib import Path
from typing import Any

import yaml

PROJECT_ROOT = Path(__file__).resolve().parents[2]


def _deep_merge(base: dict[str, Any], override: dict[str, Any]) -> dict[str, Any]:
    """Return ``base`` updated recursively with ``override`` (override wins)."""
    out = copy.deepcopy(base)
    for key, value in override.items():
        if isinstance(value, dict) and isinstance(out.get(key), dict):
            out[key] = _deep_merge(out[key], value)
        else:
            out[key] = copy.deepcopy(value)
    return out


def load_config(path: str | Path) -> dict[str, Any]:
    """Load a YAML config, resolving an ``inherit:`` key relative to the file.

    Args:
        path: Path to the YAML file.

    Returns:
        The merged config dict, with ``_path`` set to the resolved file path.
    """
    path = Path(path).resolve()
    with path.open(encoding="utf-8") as f:
        cfg: dict[str, Any] = yaml.safe_load(f) or {}
    parent = cfg.pop("inherit", None)
    if parent:
        cfg = _deep_merge(load_config(path.parent / parent), cfg)
    cfg["_path"] = str(path)
    return cfg


def class_names(cfg: dict[str, Any]) -> list[str]:
    """Class names in model output order."""
    return [c["name"] for c in cfg["classes"]]


def resolve(cfg: dict[str, Any], rel: str) -> Path:
    """Resolve a config path relative to the project root."""
    p = Path(rel)
    return p if p.is_absolute() else PROJECT_ROOT / p
