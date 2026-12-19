"""Per-sample reliability signals (Stage 1 + activation statistics).

Every signal is oriented so that HIGHER = MORE LIKELY TO BE AN ERROR / SHIFTED.
The target model whose errors are detected is ensemble member 0.

Signal groups (pre-registered; see configs/hypotheses_preregistered.yaml):
  confidence   msp, ts_msp, ts_entropy, margin, ens_msp, ens_entropy, ens_mi
  mahalanobis  maha_penultimate                    (critical H1 baseline)
  activation   maha_<earlier layer>..., neg_featnorm_penultimate
  xai          xai_*   (Stage 2, explainability module)
  mechanistic  mech_*  (Stage 2, mechanistic module)
"""

from __future__ import annotations

from pathlib import Path

import numpy as np
from scipy.special import log_softmax

from trustlens.calibration.temperature_scaling import TemperatureScaler
from trustlens.uncertainty.ensembles import ensemble_log_probs, entropy_from_logprobs, mutual_information
from trustlens.uncertainty.ood_detection import ClassConditionalMahalanobis

CONFIDENCE_SIGNALS = ["msp", "ts_msp", "ts_entropy", "margin", "ens_msp", "ens_entropy", "ens_mi"]
MAHALANOBIS_SIGNAL = "maha_penultimate"


def signal_group(name: str) -> str:
    if name in CONFIDENCE_SIGNALS:
        return "confidence"
    if name == MAHALANOBIS_SIGNAL:
        return "mahalanobis"
    if name.startswith("maha_") or name.startswith("neg_featnorm"):
        return "activation"
    if name.startswith("xai_"):
        return "xai"
    if name.startswith("mech_"):
        return "mechanistic"
    return "other"


def confidence_signals(member_logits: np.ndarray, temperature: float) -> dict[str, np.ndarray]:
    """member_logits: (M, n, C); member 0 is the target model."""
    z = member_logits[0].astype(np.float64)
    lp = log_softmax(z, axis=1)
    lp_t = log_softmax(z / temperature, axis=1)
    top2 = np.sort(z, axis=1)[:, -2:]
    out = {
        "msp": -lp.max(axis=1),                  # -log p_max: no saturation at p ~ 1
        "ts_msp": -lp_t.max(axis=1),
        "ts_entropy": entropy_from_logprobs(lp_t),
        "margin": -(top2[:, 1] - top2[:, 0]),
    }
    if member_logits.shape[0] > 1:
        lp_e = ensemble_log_probs(member_logits)
        out.update({"ens_msp": -lp_e.max(axis=1), "ens_entropy": entropy_from_logprobs(lp_e),
                    "ens_mi": mutual_information(member_logits)})
    return out


class ActivationSignalModel:
    """Fits class-conditional Mahalanobis detectors per feature layer on train features."""

    def __init__(self, layers: list[str]):
        self.layers = layers
        self.detectors: dict[str, ClassConditionalMahalanobis] = {}

    def fit(self, train_feats: dict[str, np.ndarray], train_labels: np.ndarray) -> "ActivationSignalModel":
        for layer in self.layers:
            self.detectors[layer] = ClassConditionalMahalanobis().fit(train_feats[layer], train_labels, max_samples=None)
        return self

    def signals(self, feats: dict[str, np.ndarray]) -> dict[str, np.ndarray]:
        out = {f"maha_{l}": det.score(feats[l]) for l, det in self.detectors.items()}
        if "penultimate" in feats:
            out["neg_featnorm_penultimate"] = -np.linalg.norm(feats["penultimate"], axis=1)
        return out

    def save(self, path: str | Path) -> None:
        arrays = {}
        for l, d in self.detectors.items():
            arrays[f"{l}/means"], arrays[f"{l}/precision"], arrays[f"{l}/classes"] = d.means_, d.precision_, d.classes_
        np.savez_compressed(path, **arrays)

    @classmethod
    def load(cls, path: str | Path, layers: list[str]) -> "ActivationSignalModel":
        obj = cls(layers)
        with np.load(path) as data:
            for l in layers:
                d = ClassConditionalMahalanobis()
                d.means_, d.precision_, d.classes_ = data[f"{l}/means"], data[f"{l}/precision"], data[f"{l}/classes"]
                obj.detectors[l] = d
        return obj


def fit_temperature(val_logits: np.ndarray, val_y: np.ndarray, bounds=(0.05, 20.0)) -> TemperatureScaler:
    return TemperatureScaler(*bounds).fit(val_logits, val_y)
