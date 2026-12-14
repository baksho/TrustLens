"""Shift-severity curves: how accuracy / calibration / signals change along a
shift family (rho sweep, CIFAR-10-C severities, CivilComments phi sweep)."""

from __future__ import annotations

from collections import defaultdict

import numpy as np


def severity_table(rows: list[dict], family_key: str = "family", severity_key: str = "severity",
                   metrics: tuple[str, ...] = ("accuracy", "ece", "nll")) -> dict[str, list[dict]]:
    """Group per-split metric rows into {family: [rows sorted by severity]}."""
    out = defaultdict(list)
    for r in rows:
        if r.get(severity_key) is None:
            continue
        out[r[family_key]].append({severity_key: r[severity_key], "split": r["split"],
                                   **{m: r.get(m) for m in metrics}})
    return {k: sorted(v, key=lambda d: d[severity_key]) for k, v in out.items()}


def accuracy_drop(id_accuracy: float, shift_accuracy: float) -> float:
    """Percentage-point drop (positive = worse under shift)."""
    return 100.0 * (id_accuracy - shift_accuracy)


def mean_over_corruptions(per_split: dict[str, float], corruptions: list[str], severity: int) -> float:
    vals = [per_split.get(f"{c}_s{severity}") for c in corruptions]
    vals = [v for v in vals if v is not None]
    return float(np.mean(vals)) if vals else float("nan")
