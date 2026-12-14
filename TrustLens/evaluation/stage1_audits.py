"""Confidence audit and robustness audit (Stage 1), written to the ledger.

Ledger keys (per track file):
  seed<s>/confidence/<split>/{raw,ts,ensemble}/<metric>
  seed<s>/confidence/<split>/error_detection/<signal>/<metric>
  seed<s>/confidence/temperature, .../temperature_at_bound
  seed<s>/robustness/<split>/{accuracy, accuracy_drop_pts, ensemble_accuracy}
  seed<s>/robustness/<split>/subgroups/...
  seed<s>/robustness/<split>/ood_auroc/<signal>
  seed<s>/milestones/M3_shift_drop_pts, M4_ts_lowers_id_ece
followed by agg/... (mean, sd, per seed) via aggregate_seeds.
"""

from __future__ import annotations

import numpy as np

from trustlens.calibration.metrics import calibration_metrics, calibration_metrics_from_logprobs
from trustlens.evaluation.aggregate import aggregate_seeds, flatten
from trustlens.evaluation.stage1_pipeline import available_splits, load_prep, load_split
from trustlens.robustness.distribution_shift import accuracy_drop
from trustlens.robustness.subgroups import aligned_vs_conflicting, civil_identity_metrics, worst_group_accuracy
from trustlens.uncertainty.ensembles import ensemble_log_probs
from trustlens.uncertainty.ood_detection import ood_auroc
from trustlens.uncertainty.selective_prediction import error_detection_metrics

IDENTITY_VARS = ["male", "female", "LGBTQ", "christian", "muslim", "other_religions", "black", "white"]


def confidence_audit(track, seed: int, ledger) -> dict:
    prep = load_prep(track, seed)
    T = float(prep["temperatures"][0])
    bins = int(track.cfg.evaluation.ece_bins)
    out = {f"seed{seed}/confidence/temperature": T,
           f"seed{seed}/confidence/temperature_at_bound": bool(prep["at_bound"][0])}
    for name in available_splits(track, seed):
        s = load_split(track, seed, name)
        z, y = s["member_logits"], s["y"]
        base = f"seed{seed}/confidence/{name}"
        res = {"raw": calibration_metrics(z[0], y, 1.0, bins), "ts": calibration_metrics(z[0], y, T, bins)}
        if z.shape[0] > 1:
            res["ensemble"] = calibration_metrics_from_logprobs(ensemble_log_probs(z), y, bins)
        res["error_detection"] = {sig: error_detection_metrics(s["correct"], v) for sig, v in s["signals"].items()}
        out.update(flatten(res, base))
    raw_ece = out.get(f"seed{seed}/confidence/test_id/raw/ece")
    ts_ece = out.get(f"seed{seed}/confidence/test_id/ts/ece")
    if raw_ece is not None and ts_ece is not None:
        out[f"seed{seed}/milestones/M4_ts_lowers_id_ece"] = bool(ts_ece < raw_ece)
    ledger.log_many(out)
    return out


def robustness_audit(track, seed: int, ledger) -> dict:
    out = {}
    names = available_splits(track, seed)
    ref = load_split(track, seed, "test_id")
    id_acc = float(ref["correct"].mean())
    for name in names:
        if name == "val":
            continue
        s = load_split(track, seed, name)
        base = f"seed{seed}/robustness/{name}"
        acc = float(s["correct"].mean())
        out[f"{base}/accuracy"] = acc
        out[f"{base}/accuracy_drop_pts"] = accuracy_drop(id_acc, acc)
        out[f"{base}/family"] = s["family"]
        out[f"{base}/severity"] = None if np.isnan(s["severity"]) else s["severity"]
        z = s["member_logits"]
        if z.shape[0] > 1:
            out[f"{base}/ensemble_accuracy"] = float((ensemble_log_probs(z).argmax(1) == s["y"]).mean())
        meta = s["meta"]
        if "spurious_aligned" in meta:
            out.update(flatten(aligned_vs_conflicting(s["correct"], meta["spurious_aligned"]), f"{base}/subgroups"))
        if "group" in meta:
            out[f"{base}/subgroups/worst_group_accuracy"] = worst_group_accuracy(s["correct"], meta["group"])
        if "identity" in meta:
            out.update(flatten(civil_identity_metrics(s["correct"], s["y"], meta, IDENTITY_VARS),
                               f"{base}/subgroups"))
        if name != "test_id":
            for sig, v in s["signals"].items():
                out[f"{base}/ood_auroc/{sig}"] = ood_auroc(ref["signals"][sig], v)
    primary = track.h1_shift_splits.get("primary", "")
    key = f"seed{seed}/robustness/{primary}/accuracy_drop_pts"
    if key in out:
        out[f"seed{seed}/milestones/M3_shift_drop_pts"] = out[key]
    elif primary and primary.startswith("cifar10c_pooled_s"):
        # pooled CIFAR-10-C split: mean accuracy drop over the corruptions at that severity
        sev = primary.rsplit("_s", 1)[1]
        drops = [v for k, v in out.items() if k.endswith(f"_s{sev}/accuracy_drop_pts")]
        if drops:
            out[f"seed{seed}/milestones/M3_shift_drop_pts"] = float(np.mean(drops))
    ledger.log_many(out)
    return out


def run_stage1_audits(track, ledger, seeds: list[int] | None = None) -> None:
    seeds = seeds or track.seeds
    for seed in seeds:
        confidence_audit(track, seed, ledger)
        robustness_audit(track, seed, ledger)
    aggregate_seeds(ledger, seeds=seeds)
