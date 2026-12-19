"""Subgroup robustness: per-group accuracy and worst-group accuracy.

Groups are defined by the track (``meta['group']``):
  * synthetic tasks / Colored MNIST: (label, spurious attribute aligned?)
  * CivilComments: (identity mentioned?, toxic?) and each WILDS identity x label.
"""

from __future__ import annotations

import numpy as np


def group_accuracies(correct: np.ndarray, groups: np.ndarray, min_size: int = 10) -> dict[str, dict]:
    correct = np.asarray(correct, dtype=bool)
    out = {}
    for g in np.unique(groups):
        m = groups == g
        out[str(int(g))] = {"n": int(m.sum()), "accuracy": float(correct[m].mean()) if m.sum() >= min_size else None}
    return out


def worst_group_accuracy(correct: np.ndarray, groups: np.ndarray, min_size: int = 10) -> float:
    accs = [v["accuracy"] for v in group_accuracies(correct, groups, min_size).values() if v["accuracy"] is not None]
    return float(min(accs)) if accs else float("nan")


def aligned_vs_conflicting(correct: np.ndarray, aligned: np.ndarray) -> dict[str, float]:
    """Accuracy where the spurious attribute agrees vs disagrees with the label."""
    correct, aligned = np.asarray(correct, dtype=bool), np.asarray(aligned, dtype=bool)
    return {
        "acc_aligned": float(correct[aligned].mean()) if aligned.any() else float("nan"),
        "acc_conflicting": float(correct[~aligned].mean()) if (~aligned).any() else float("nan"),
        "frac_conflicting": float((~aligned).mean()),
    }


def civil_identity_metrics(correct: np.ndarray, y: np.ndarray, meta: dict, identity_vars: list[str],
                           min_size: int = 20) -> dict[str, float | None]:
    """WILDS-style: accuracy for each (identity, label) cell and the worst one."""
    out, worst = {}, []
    for v in identity_vars:
        for label in (0, 1):
            m = (meta[v] == 1) & (y == label)
            acc = float(correct[m].mean()) if m.sum() >= min_size else None
            out[f"{v}_y{label}"] = acc
            if acc is not None:
                worst.append(acc)
    out["worst_identity_group_accuracy"] = float(min(worst)) if worst else None
    return out
