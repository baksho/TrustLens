"""Logistic-regression signal combiners for error detection.

Two pre-registered protocols:
  primary   "fit_on_val": fit on the ID validation split (labels available
            at deployment time), apply unchanged to the shifted test split.
            Nothing is fitted on any test split (spec section 4).
  secondary "crossfit": 5-fold stratified cross-fitting on the shifted test
            split itself; every sample is scored by a model that never saw
            its label. Measures the information content of the signals
            (an optimistic upper bound, not a deployable detector).
"""

from __future__ import annotations

import numpy as np
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import StratifiedKFold
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler


def _matrix(signals: dict[str, np.ndarray], names: list[str]) -> np.ndarray:
    return np.column_stack([np.asarray(signals[n], float) for n in names])


def _impute(train: np.ndarray, *others: np.ndarray):
    med = np.nanmedian(train, axis=0)
    med = np.where(np.isfinite(med), med, 0.0)
    fill = lambda m: np.where(np.isfinite(m), m, med)  # noqa: E731
    return (fill(train), *[fill(o) for o in others])


def _model(C: float = 1.0):
    return make_pipeline(StandardScaler(), LogisticRegression(C=C, max_iter=5000))


def fit_apply(train_signals: dict, train_error: np.ndarray, test_signals: dict, names: list[str],
              C: float = 1.0) -> np.ndarray:
    X_tr, X_te = _impute(_matrix(train_signals, names), _matrix(test_signals, names))
    y = np.asarray(train_error, dtype=int)
    if y.min() == y.max():
        return np.zeros(len(X_te))
    return _model(C).fit(X_tr, y).decision_function(X_te)


def crossfit(signals: dict, error: np.ndarray, names: list[str], folds: int = 5, seed: int = 0,
             C: float = 1.0) -> np.ndarray:
    X = _matrix(signals, names)
    y = np.asarray(error, dtype=int)
    out = np.zeros(len(y))
    k = min(folds, int(y.sum()), int((1 - y).sum()))
    if k < 2:
        return out
    for tr, te in StratifiedKFold(k, shuffle=True, random_state=seed).split(X, y):
        X_tr, X_te = _impute(X[tr], X[te])
        out[te] = _model(C).fit(X_tr, y[tr]).decision_function(X_te)
    return out
