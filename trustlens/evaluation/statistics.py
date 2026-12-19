"""Statistical tests used by the pre-registered hypotheses."""

from __future__ import annotations

import numpy as np
from scipy.stats import rankdata, ttest_rel

from trustlens.calibration.metrics import ece_equal_width


def _auroc_rows(labels: np.ndarray, scores: np.ndarray) -> np.ndarray:
    """Row-wise AUROC; labels/scores (B, n) with boolean labels."""
    ranks = rankdata(scores, axis=1)
    n_pos = labels.sum(1)
    n_neg = labels.shape[1] - n_pos
    with np.errstate(invalid="ignore", divide="ignore"):
        return ((ranks * labels).sum(1) - n_pos * (n_pos + 1) / 2) / (n_pos * n_neg)


def paired_bootstrap_auroc_diff(is_error: np.ndarray, score_a: np.ndarray, score_b: np.ndarray,
                                n_boot: int = 10000, seed: int = 0, ci: float = 0.95,
                                chunk: int = 250) -> dict[str, float]:
    """AUROC(a) - AUROC(b) on the same samples, with a paired percentile bootstrap CI."""
    from trustlens.uncertainty.selective_prediction import fast_auroc
    e = np.asarray(is_error, dtype=bool)
    a, b = np.asarray(score_a, float), np.asarray(score_b, float)
    delta = fast_auroc(e, a) - fast_auroc(e, b)
    rng = np.random.default_rng(seed)
    diffs = []
    n = len(e)
    for start in range(0, n_boot, chunk):
        B = min(chunk, n_boot - start)
        idx = rng.integers(0, n, size=(B, n))
        lab = e[idx]
        diffs.append(_auroc_rows(lab, a[idx]) - _auroc_rows(lab, b[idx]))
    diffs = np.concatenate(diffs)
    diffs = diffs[np.isfinite(diffs)]
    alpha = (1 - ci) / 2
    # Resamples with no errors (or no correct samples) have undefined AUROC and are dropped;
    # if fewer than half the resamples are usable the CI is reported as undefined (NaN),
    # which every decision rule treats as "not significant".
    if len(diffs) < n_boot / 2:
        lo = hi = float("nan")
    else:
        lo, hi = float(np.quantile(diffs, alpha)), float(np.quantile(diffs, 1 - alpha))
    return {"delta": float(delta), "ci_low": lo, "ci_high": hi, "n": int(n), "n_errors": int(e.sum()),
            "n_valid_boot": int(len(diffs))}


def bootstrap_mean_threshold(reference: np.ndarray, batch_size: int, q: float = 0.95, n_boot: int = 2000,
                             seed: int = 0) -> float:
    """q-quantile of means of size-``batch_size`` resamples of the ID reference values."""
    rng = np.random.default_rng(seed)
    ref = np.asarray(reference, float)
    means = np.array([ref[rng.integers(0, len(ref), batch_size)].mean() for _ in range(n_boot)])
    return float(np.quantile(means, q))


def ece_increase_significant(conf_id, correct_id, conf_s, correct_s, n_boot: int = 2000, alpha: float = 0.05,
                             seed: int = 0, bins: int = 15) -> dict[str, float]:
    """One-sided test that ECE(shift) > ECE(ID): lower alpha-quantile of the bootstrap difference > 0."""
    rng = np.random.default_rng(seed)
    d = []
    for _ in range(n_boot):
        i = rng.integers(0, len(conf_id), len(conf_id))
        j = rng.integers(0, len(conf_s), len(conf_s))
        d.append(ece_equal_width(conf_s[j], correct_s[j], bins) - ece_equal_width(conf_id[i], correct_id[i], bins))
    d = np.array(d)
    lo = float(np.quantile(d, alpha))
    return {"delta_ece": float(ece_equal_width(conf_s, correct_s, bins) - ece_equal_width(conf_id, correct_id, bins)),
            "lower_bound": lo, "significant": bool(lo > 0)}


def one_sided_paired_ttest(x, y) -> dict[str, float]:
    """H_a: mean(x - y) > 0 across seeds."""
    x, y = np.asarray(x, float), np.asarray(y, float)
    if len(x) < 2:
        return {"t": float("nan"), "p": float("nan"), "mean_diff": float(np.mean(x - y)) if len(x) else float("nan")}
    res = ttest_rel(x, y, alternative="greater")
    return {"t": float(res.statistic), "p": float(res.pvalue), "mean_diff": float(np.mean(x - y))}
