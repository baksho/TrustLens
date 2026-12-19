"""Temperature scaling (Guo et al., 2017) fitted on the validation split.

Fixes relative to the earlier Stage-1 code:
  * NLL is computed with log-softmax (no probability saturation);
  * the search interval is T in [t_min, t_max] (default [0.05, 20]) and the
    fit reports ``at_bound`` when the optimum hits an edge, which happens when
    the validation set is (nearly) separable. Such fits are flagged in the
    ledger instead of silently producing T ~ 0.
"""

from __future__ import annotations

import numpy as np
from scipy.optimize import minimize_scalar
from scipy.special import log_softmax


class TemperatureScaler:
    def __init__(self, t_min: float = 0.05, t_max: float = 20.0):
        self.t_min, self.t_max = t_min, t_max
        self.temperature_: float | None = None
        self.at_bound_: bool | None = None

    def fit(self, logits, labels) -> "TemperatureScaler":
        logits = np.asarray(logits, dtype=np.float64)
        labels = np.asarray(labels, dtype=int)
        if logits.ndim != 2 or len(logits) != len(labels):
            raise ValueError("logits must be (n_samples, n_classes) and match labels")
        rows = np.arange(len(labels))

        def nll(log_t: float) -> float:
            return float(-log_softmax(logits / np.exp(log_t), axis=1)[rows, labels].mean())

        lo, hi = np.log(self.t_min), np.log(self.t_max)
        res = minimize_scalar(nll, bounds=(lo, hi), method="bounded", options={"xatol": 1e-4})
        self.temperature_ = float(np.exp(res.x))
        # Degenerate fit: optimum at a search bound, or NLL flat between the optimum and a
        # bound (e.g. perfectly separated logits, where any small T gives NLL ~ 0).
        f = float(res.fun)
        flat = min(abs(nll(lo) - f), abs(nll(hi) - f)) < 1e-9
        self.at_bound_ = bool(min(res.x - lo, hi - res.x) < 1e-2 or flat)
        return self

    def transform(self, logits) -> np.ndarray:
        if self.temperature_ is None:
            raise RuntimeError("Call fit before transform")
        return np.asarray(logits, dtype=np.float64) / self.temperature_
