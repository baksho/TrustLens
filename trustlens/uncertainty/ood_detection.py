"""Feature-space shift / OOD scores.

ClassConditionalMahalanobis follows Lee et al. (2018): class means and one
tied covariance (here Ledoit-Wolf shrunk for stability) fitted on training
features; the score is the minimum Mahalanobis distance to any class mean.
Applied to the penultimate layer it is the critical baseline for H1; applied
to earlier layers it is one of the "internal activation" signals.
"""

from __future__ import annotations

import numpy as np
from sklearn.covariance import LedoitWolf
from sklearn.metrics import roc_auc_score


class ClassConditionalMahalanobis:
    def fit(self, features: np.ndarray, labels: np.ndarray, max_samples: int | None = 50000,
            seed: int = 0) -> "ClassConditionalMahalanobis":
        x = np.asarray(features, dtype=np.float64)
        y = np.asarray(labels, dtype=int)
        if max_samples and len(x) > max_samples:
            keep = np.random.default_rng(seed).choice(len(x), max_samples, replace=False)
            x, y = x[keep], y[keep]
        self.classes_ = np.unique(y)
        self.means_ = np.stack([x[y == c].mean(axis=0) for c in self.classes_])
        centred = x - self.means_[np.searchsorted(self.classes_, y)]
        self.precision_ = LedoitWolf().fit(centred).precision_
        return self

    def score(self, features: np.ndarray, batch: int = 4096) -> np.ndarray:
        """Higher = further from training data (more anomalous)."""
        x = np.asarray(features, dtype=np.float64)
        out = np.empty(len(x))
        for s in range(0, len(x), batch):
            xb = x[s:s + batch]
            d = xb[:, None, :] - self.means_[None, :, :]                   # (b, K, d)
            m = np.einsum("bkd,de,bke->bk", d, self.precision_, d, optimize=True)
            out[s:s + batch] = np.sqrt(np.maximum(m.min(axis=1), 0.0))
        return out


def ood_auroc(score_id: np.ndarray, score_shift: np.ndarray) -> float:
    """AUROC for separating shifted (positive) from ID samples; higher score = shifted."""
    y = np.r_[np.zeros(len(score_id)), np.ones(len(score_shift))]
    s = np.r_[score_id, score_shift]
    if not np.all(np.isfinite(s)):
        return float("nan")
    return float(roc_auc_score(y, s))
