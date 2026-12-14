"""M2: metric library matches reference implementations to 1e-6."""
import numpy as np
import pytest
from scipy.special import softmax
from sklearn.metrics import log_loss, roc_auc_score

from trustlens.calibration.metrics import calibration_metrics, ece_equal_width
from trustlens.calibration.temperature_scaling import TemperatureScaler
from trustlens.uncertainty.selective_prediction import aurc, error_detection_metrics, fast_auroc, oracle_aurc


@pytest.fixture
def toy():
    rng = np.random.default_rng(0)
    logits = rng.normal(size=(2000, 5)) * 2
    y = np.where(rng.random(2000) < 0.7, logits.argmax(1), rng.integers(0, 5, 2000))
    return logits, y


def test_nll_brier_accuracy(toy):
    logits, y = toy
    m = calibration_metrics(logits, y)
    p = softmax(logits, 1)
    assert abs(m["nll"] - log_loss(y, p, labels=range(5))) < 1e-6
    assert abs(m["brier"] - np.mean(np.sum((p - np.eye(5)[y]) ** 2, 1))) < 1e-6
    assert abs(m["accuracy"] - np.mean(p.argmax(1) == y)) < 1e-12


def test_ece_hand_computed():
    conf = np.array([0.1, 0.15, 0.55, 0.9, 0.95, 0.99])
    correct = np.array([0, 1, 1, 1, 0, 1], float)
    # 15 equal-width bins (edges k/15); manual bin assignment
    edges = np.linspace(0, 1, 16)
    ids = np.clip(np.searchsorted(edges, conf, side="left") - 1, 0, 14)
    exp = sum((ids == b).mean() * abs(correct[ids == b].mean() - conf[ids == b].mean())
              for b in np.unique(ids))
    assert abs(ece_equal_width(conf, correct, 15) - exp) < 1e-12


def test_ece_matches_netcal(toy):
    netcal = pytest.importorskip("netcal.metrics")
    logits, y = toy
    p = softmax(logits, 1)
    conf, correct = p.max(1), (p.argmax(1) == y).astype(float)
    ref = netcal.ECE(bins=15).measure(p, y)
    ours = ece_equal_width(conf, correct, 15)
    # netcal bins with right-open intervals; allow a looser tolerance only if a sample sits exactly on an edge
    assert abs(ours - ref) < 1e-6


def test_auroc_matches_sklearn(toy):
    logits, y = toy
    err = logits.argmax(1) != y
    s = -softmax(logits, 1).max(1)
    s[:50] = s[50]  # ties
    assert abs(fast_auroc(err, s) - roc_auc_score(err, s)) < 1e-12


def test_aurc_oracle_and_random():
    correct = np.array([1] * 80 + [0] * 20, bool)
    perfect = (~correct).astype(float)
    assert aurc(correct, perfect) == pytest.approx(oracle_aurc(correct))
    m = error_detection_metrics(correct, perfect)
    assert m["e_aurc"] == pytest.approx(0.0, abs=1e-12)
    assert m["error_auroc"] == pytest.approx(1.0)


def test_temperature_scaling_reduces_nll_and_flags_bound():
    rng = np.random.default_rng(1)
    logits = rng.normal(size=(3000, 3)) * 6          # overconfident
    y = np.where(rng.random(3000) < 0.6, logits.argmax(1), rng.integers(0, 3, 3000))
    ts = TemperatureScaler().fit(logits, y)
    assert ts.temperature_ > 1 and not ts.at_bound_
    assert calibration_metrics(logits, y, ts.temperature_)["nll"] < calibration_metrics(logits, y)["nll"]
    sep = np.c_[np.zeros(100), np.r_[np.full(50, 30.0), np.full(50, -30.0)]]
    ys = np.r_[np.ones(50), np.zeros(50)].astype(int)
    assert TemperatureScaler().fit(sep, ys).at_bound_      # perfectly separable -> T hits lower bound


def test_binary_ts_does_not_change_ranking():
    rng = np.random.default_rng(2)
    logits = rng.normal(size=(500, 2)) * 3
    p1 = softmax(logits, 1).max(1)
    p2 = softmax(logits / 2.7, 1).max(1)
    assert np.array_equal(np.argsort(p1, kind="stable"), np.argsort(p2, kind="stable"))
