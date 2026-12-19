"""Error detection and selective prediction.

Conventions: every per-sample *signal* is oriented so that higher = more
likely to be an error. The positive class for error-detection AUROC is
"misclassified".
  * risk-coverage: sort samples by signal ascending (most trusted first) and
    report the error rate among the retained samples at each coverage k/n.
  * AURC: mean selective risk over all coverage points k = 1..n (Geifman et
    al., 2019 definition; equivalent to a left Riemann sum, no trapz needed).
  * E-AURC: AURC minus the AURC of an oracle ranking with the same accuracy.
"""

from __future__ import annotations

import numpy as np
from scipy.stats import rankdata


def fast_auroc(labels: np.ndarray, scores: np.ndarray) -> float:
    """Mann-Whitney AUROC with average ranks for ties (matches sklearn)."""
    labels = np.asarray(labels, dtype=bool)
    n_pos, n_neg = labels.sum(), (~labels).sum()
    if n_pos == 0 or n_neg == 0:
        return float("nan")
    ranks = rankdata(scores)
    return float((ranks[labels].sum() - n_pos * (n_pos + 1) / 2) / (n_pos * n_neg))


def risk_coverage(correct: np.ndarray, signal: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    correct = np.asarray(correct, dtype=bool)
    signal = np.asarray(signal, dtype=float)
    if correct.ndim != 1 or signal.shape != correct.shape:
        raise ValueError("correct and signal must be matching 1-D arrays")
    order = np.argsort(signal, kind="stable")
    kept = np.arange(1, len(correct) + 1)
    risk = np.cumsum(~correct[order]) / kept
    return kept / len(correct), risk


def aurc(correct: np.ndarray, signal: np.ndarray) -> float:
    return float(risk_coverage(correct, signal)[1].mean())


def oracle_aurc(correct: np.ndarray) -> float:
    correct = np.asarray(correct, dtype=bool)
    return aurc(correct, (~correct).astype(float))


def risk_at_coverage(correct: np.ndarray, signal: np.ndarray, coverage: float = 0.8) -> float:
    cov, risk = risk_coverage(correct, signal)
    k = max(1, int(np.floor(coverage * len(cov))))
    return float(risk[k - 1])


def error_detection_metrics(correct: np.ndarray, signal: np.ndarray) -> dict[str, float]:
    correct = np.asarray(correct, dtype=bool)
    a = aurc(correct, signal)
    return {
        "error_auroc": fast_auroc(~correct, signal),
        "aurc": a,
        "e_aurc": a - oracle_aurc(correct),
        "risk_at_80_coverage": risk_at_coverage(correct, signal, 0.8),
        "error_rate": float((~correct).mean()),
    }
