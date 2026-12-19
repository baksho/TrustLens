"""Aggregate per-seed ledger entries into mean / sd / per-seed summaries."""

from __future__ import annotations

import re
from collections import defaultdict

import numpy as np

from trustlens.utils.ledger import Ledger

_SEED = re.compile(r"^seed(\d+)/(.*)$")


def aggregate_seeds(ledger: Ledger, prefix: str = "", seeds: list[int] | None = None) -> dict[str, dict]:
    """For every key ``seed<s>/<rest>`` with numeric values, write ``agg/<rest>``."""
    groups: dict[str, dict[int, float]] = defaultdict(dict)
    for key, entry in ledger.all().items():
        m = _SEED.match(key)
        if not m or not m.group(2).startswith(prefix):
            continue
        seed, rest = int(m.group(1)), m.group(2)
        if seeds is not None and seed not in seeds:
            continue
        value = entry["value"]
        if isinstance(value, bool):
            value = float(value)
        if isinstance(value, (int, float)) or value is None:
            groups[rest][seed] = np.nan if value is None else float(value)
    out = {}
    for rest, per_seed in groups.items():
        vals = np.array([per_seed[s] for s in sorted(per_seed)], dtype=float)
        finite = vals[np.isfinite(vals)]
        out[f"agg/{rest}"] = {
            "mean": float(finite.mean()) if len(finite) else None,
            "sd": float(finite.std(ddof=1)) if len(finite) > 1 else None,
            "n_seeds": int(len(finite)),
            "per_seed": {str(s): (None if not np.isfinite(per_seed[s]) else per_seed[s]) for s in sorted(per_seed)},
        }
    if out:
        ledger.log_many(out)
    return out


def flatten(d: dict, prefix: str = "") -> dict[str, float]:
    out = {}
    for k, v in d.items():
        key = f"{prefix}/{k}" if prefix else str(k)
        if isinstance(v, dict):
            out.update(flatten(v, key))
        else:
            out[key] = v
    return out
