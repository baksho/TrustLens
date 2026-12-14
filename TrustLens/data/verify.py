"""Dataset / shift sanity checks shown in stage1_01 (one row per split)."""

from __future__ import annotations

import numpy as np
import pandas as pd


def _phi(y: np.ndarray, a: np.ndarray) -> float:
    y, a = y.astype(float), a.astype(float)
    if y.std() == 0 or a.std() == 0:
        return float("nan")
    return float(np.corrcoef(y, a)[0, 1])


def split_row(split) -> dict:
    y = split.y.numpy() if hasattr(split.y, "numpy") else np.asarray(split.y)
    row = {"split": split.name, "family": split.family, "severity": split.severity, "n": len(y),
           "majority_class_frac": float(np.bincount(y).max() / len(y))}
    m = split.meta
    if "spurious_aligned" in m:
        row["spurious_aligned_frac"] = float(np.mean(m["spurious_aligned"]))
    if "identity" in m:
        row["identity_frac"] = float(np.mean(m["identity"]))
        row["toxic_frac"] = float(np.mean(y))
        row["phi(label, identity)"] = _phi(y, np.asarray(m["identity"]))
    return row


def shift_summary(track, seed: int = 0, max_lazy: int | None = None) -> pd.DataFrame:
    d = track.load_data(seed)
    rows = [split_row(d.train), split_row(d.val), split_row(d.test)]
    for i, lazy in enumerate(d.shifts):
        if max_lazy is not None and i >= max_lazy:
            rows.append({"split": f"... {len(d.shifts) - max_lazy} more", "family": lazy.family})
            break
        rows.append(split_row(lazy.load()))
    return pd.DataFrame(rows).round(4)
