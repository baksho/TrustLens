"""Probability-quality metrics (numpy only; no interpretability dependencies).

Definitions (pre-registered in configs/hypotheses_preregistered.yaml):
  * ECE: 15 equal-width bins on max-probability confidence, L1, weighted by bin mass.
  * Adaptive ECE: 15 equal-mass bins (sorted confidences split into equal counts).
  * NLL: mean -log p(y), from log-probabilities (numerically stable).
  * Brier: multi-class Brier score, mean over samples of sum_k (p_k - 1[y=k])^2
    (for 2 classes this is twice the binary Brier score).
"""

from __future__ import annotations

import numpy as np
from scipy.special import log_softmax


def log_probs_from_logits(logits: np.ndarray, temperature: float = 1.0) -> np.ndarray:
    return log_softmax(np.asarray(logits, dtype=np.float64) / temperature, axis=1)


def ece_equal_width(conf: np.ndarray, correct: np.ndarray, bins: int = 15) -> float:
    edges = np.linspace(0.0, 1.0, bins + 1)
    ids = np.clip(np.searchsorted(edges, conf, side="left") - 1, 0, bins - 1)
    ece = 0.0
    for b in range(bins):
        m = ids == b
        if m.any():
            ece += m.mean() * abs(correct[m].mean() - conf[m].mean())
    return float(ece)


def ece_adaptive(conf: np.ndarray, correct: np.ndarray, bins: int = 15) -> float:
    order = np.argsort(conf, kind="stable")
    ece = 0.0
    for chunk in np.array_split(order, bins):
        if len(chunk):
            ece += len(chunk) / len(conf) * abs(correct[chunk].mean() - conf[chunk].mean())
    return float(ece)


def reliability_curve(conf: np.ndarray, correct: np.ndarray, bins: int = 15):
    edges = np.linspace(0.0, 1.0, bins + 1)
    ids = np.clip(np.searchsorted(edges, conf, side="left") - 1, 0, bins - 1)
    acc, cf, cnt = np.full(bins, np.nan), np.full(bins, np.nan), np.zeros(bins)
    for b in range(bins):
        m = ids == b
        cnt[b] = m.sum()
        if m.any():
            acc[b], cf[b] = correct[m].mean(), conf[m].mean()
    return edges, acc, cf, cnt


def calibration_metrics_from_logprobs(log_p: np.ndarray, labels: np.ndarray, bins: int = 15) -> dict[str, float]:
    labels = np.asarray(labels, dtype=int)
    p = np.exp(log_p)
    conf = p.max(axis=1)
    pred = p.argmax(axis=1)
    correct = (pred == labels).astype(float)
    one_hot = np.eye(p.shape[1])[labels]
    return {
        "accuracy": float(correct.mean()),
        "nll": float(-log_p[np.arange(len(labels)), labels].mean()),
        "brier": float(np.mean(np.sum((p - one_hot) ** 2, axis=1))),
        "ece": ece_equal_width(conf, correct, bins),
        "adaptive_ece": ece_adaptive(conf, correct, bins),
        "mean_confidence": float(conf.mean()),
    }


def calibration_metrics(logits: np.ndarray, labels: np.ndarray, temperature: float = 1.0,
                        bins: int = 15) -> dict[str, float]:
    return calibration_metrics_from_logprobs(log_probs_from_logits(logits, temperature), labels, bins)


def calibration_metrics_from_probs(probs: np.ndarray, labels: np.ndarray, bins: int = 15) -> dict[str, float]:
    """For ensembles (averaged probabilities)."""
    return calibration_metrics_from_logprobs(np.log(np.clip(probs, 1e-12, 1.0)), labels, bins)
