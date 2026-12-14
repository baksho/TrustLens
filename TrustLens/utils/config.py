"""YAML configuration loading with deep-merge overrides.

A track config may name a parent with ``inherits: base.yaml``. Overrides are
applied in order: parent -> track file -> override files -> keyword overrides
given as dotted keys (``{"training.epochs": 2}``).
"""

from __future__ import annotations

import copy
import hashlib
import json
from pathlib import Path
from typing import Any

import yaml


class Config(dict):
    """A dict that also allows attribute access (``cfg.training.epochs``)."""

    def __getattr__(self, key: str) -> Any:
        try:
            return self[key]
        except KeyError as exc:  # pragma: no cover - message clarity only
            raise AttributeError(f"Config has no key '{key}'") from exc

    def __setattr__(self, key: str, value: Any) -> None:
        self[key] = value

    def get_path(self, dotted: str, default: Any = None) -> Any:
        node: Any = self
        for part in dotted.split("."):
            if not isinstance(node, dict) or part not in node:
                return default
            node = node[part]
        return node

    def to_dict(self) -> dict:
        return json.loads(json.dumps(self))

    def fingerprint(self) -> str:
        """Short stable hash, stored with every ledger entry."""
        blob = json.dumps(self.to_dict(), sort_keys=True).encode()
        return hashlib.sha256(blob).hexdigest()[:12]


def _wrap(obj: Any) -> Any:
    if isinstance(obj, dict):
        return Config({k: _wrap(v) for k, v in obj.items()})
    if isinstance(obj, list):
        return [_wrap(v) for v in obj]
    return obj


def deep_merge(base: dict, override: dict) -> dict:
    out = copy.deepcopy(base)
    for key, value in override.items():
        if isinstance(value, dict) and isinstance(out.get(key), dict):
            out[key] = deep_merge(out[key], value)
        else:
            out[key] = copy.deepcopy(value)
    return out


def _set_dotted(cfg: dict, dotted: str, value: Any) -> None:
    node = cfg
    parts = dotted.split(".")
    for part in parts[:-1]:
        node = node.setdefault(part, {})
    node[parts[-1]] = value


def _read_yaml(path: Path) -> dict:
    with open(path, encoding="utf-8") as handle:
        data = yaml.safe_load(handle) or {}
    parent = data.pop("inherits", None)
    if parent:
        data = deep_merge(_read_yaml(path.parent / parent), data)
    return data


def load_config(path: str | Path, override_files: list[str | Path] | None = None,
                overrides: dict[str, Any] | None = None) -> Config:
    """Load a YAML config, apply override files and dotted-key overrides."""
    path = Path(path)
    data = _read_yaml(path)
    for extra in override_files or []:
        data = deep_merge(data, _read_yaml(Path(extra)))
    for dotted, value in (overrides or {}).items():
        _set_dotted(data, dotted, value)
    data.setdefault("config_file", path.name)
    return _wrap(data)
