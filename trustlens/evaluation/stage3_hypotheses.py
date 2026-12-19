"""Stage 3: pre-registered hypothesis tests H1-H3 and the ablation study (D3).

H1 (detection)  On the shift-test split, a logistic-regression combiner of
                [MSP + internal signals] (activation, XAI and mechanistic
                groups) has higher error-detection AUROC than (a) the best
                confidence-only baseline and (b) Mahalanobis-on-penultimate.
                Per seed: paired bootstrap (10k) over test samples.
                Support: delta >= +0.02 with 95% CI excluding 0 vs BOTH
                baselines in >= 4/5 seeds. Refute: CI includes 0 or delta < 0
                (vs either baseline) in >= 3/5 seeds. Else inconclusive.
                Primary protocol: combiner fitted on ID val (see combiner.py).
H2 (earliness)  Along a shift-severity family, the internal-shift statistic
                (batch mean of maha_penultimate) exceeds the 95th percentile of
                its ID bootstrap distribution at a lower severity than the
                temperature-scaled ECE increase becomes significant
                (one-sided bootstrap, alpha = 0.05). A seed counts as
                "earlier" if earlier in more families than later. Support:
                >= 4/5 seeds earlier; refute: >= 3/5 seeds later; else inconclusive.
H3 (causal)     synthetic_sequence: mean-ablating the component identified by
                patching reduces shift-test errors more than mean-ablating
                matched components (all other components of the same kind).
                Support: larger reduction in >= 4/5 seeds and one-sided paired
                t-test p < 0.05; refute: larger in <= 2/5 seeds; else inconclusive.
                The GPT-2 identity-term analogue is reported as exploratory.
"""

from __future__ import annotations

import fnmatch
from typing import Callable

import numpy as np
import torch

from trustlens.evaluation.combiner import crossfit, fit_apply
from trustlens.evaluation.signals import CONFIDENCE_SIGNALS, MAHALANOBIS_SIGNAL, signal_group
from trustlens.evaluation.stage1_pipeline import available_splits, load_prep, load_split
from trustlens.evaluation.stage2_mechanistic import load_mech_signals, mech_dir
from trustlens.evaluation.stage2_xai import XAI_SIGNALS, load_xai
from trustlens.evaluation.statistics import (bootstrap_mean_threshold, ece_increase_significant,
                                             one_sided_paired_ttest, paired_bootstrap_auroc_diff)
from trustlens.uncertainty.selective_prediction import error_detection_metrics, fast_auroc
from trustlens.utils.checkpointing import atomic_write_json, read_json
from trustlens.utils.seeding import derive_seed

# Pre-registered constants; tests/test_preregistration.py checks they equal
# configs/hypotheses_preregistered.yaml.
H1_MIN_DELTA = 0.02
SUPPORT_SEED_FRACTION = 0.8
REFUTE_SEED_FRACTION = 0.6
H3_ALPHA = 0.05

INTERNAL_GROUPS = ("activation", "xai", "mechanistic")


# --------------------------------------------------------------------------- data assembly
def _parts(track, seed: int, spec: str) -> list[tuple[str, np.ndarray | None]]:
    if spec.startswith("cifar10c_pooled_s"):
        sev = spec.rsplit("_s", 1)[1]
        parts = []
        for c in track.cfg.data.corruptions:
            x = load_xai(track, seed, f"{c}_s{sev}")
            parts.append((f"{c}_s{sev}", None if x is None else x["index"]))
        return parts
    x = load_xai(track, seed, spec)
    return [(spec, None if x is None else x["index"])]


def assemble(track, seed: int, spec: str, use_xai: bool = True, use_mech: bool = True) -> dict:
    sig_parts, correct, sources = [], [], []
    for name, idx in _parts(track, seed, spec):
        s1 = load_split(track, seed, name)
        sel = np.arange(len(s1["y"])) if idx is None else idx
        sig = {k: v[sel] for k, v in s1["signals"].items()}
        if use_xai:
            x = load_xai(track, seed, name)
            if x is not None:
                if not np.array_equal(x["index"], sel):
                    raise RuntimeError(f"XAI index mismatch for {name}")
                sig.update({k: x[k] for k in XAI_SIGNALS})
        if use_mech:
            m = load_mech_signals(track, seed, name)
            if m is not None:
                sig.update({k: v[sel] for k, v in m.items()})
        sig_parts.append(sig)
        correct.append(s1["correct"][sel])
        sources.append((name, sel))
    common = set.intersection(*(set(p) for p in sig_parts))
    signals = {k: np.concatenate([p[k] for p in sig_parts]) for k in sorted(common)}
    return {"signals": signals, "correct": np.concatenate(correct), "sources": sources}


def combos(names: list[str]) -> dict[str, list[str]]:
    g = {grp: [n for n in names if signal_group(n) == grp] for grp in
         ("confidence", "mahalanobis", *INTERNAL_GROUPS)}
    internal = g["activation"] + g["xai"] + g["mechanistic"]
    out = {
        "LR_confidence": g["confidence"],
        "LR_confidence+mahalanobis": g["confidence"] + g["mahalanobis"],
        "H1_msp+internal": ["msp"] + internal,
        "LR_all": g["confidence"] + g["mahalanobis"] + internal,
    }
    for grp in INTERNAL_GROUPS:
        if g[grp]:
            out[f"LR_msp+{grp}"] = ["msp"] + g[grp]
    for grp in ("confidence", "mahalanobis", *INTERNAL_GROUPS):
        if g[grp]:
            rest = [n for n in out["LR_all"] if n not in g[grp]]
            if rest:
                out[f"LR_all_minus_{grp}"] = rest
    return {k: v for k, v in out.items() if v}


# --------------------------------------------------------------------------- H1
def h1_seed(track, seed: int, spec: str, n_boot: int = 10000, folds: int = 5) -> dict:
    tgt = assemble(track, seed, spec)
    src = assemble(track, seed, "val")
    names = sorted(n for n in tgt["signals"] if n in src["signals"])
    err_t, err_s = ~tgt["correct"], ~src["correct"]
    res = {"n": int(len(err_t)), "n_errors": int(err_t.sum()), "signals_used": names, "protocols": {}}
    single = {n: fast_auroc(err_t, tgt["signals"][n]) for n in names}
    res["single_signal_auroc"] = single
    res["single_signal_metrics"] = {n: error_detection_metrics(tgt["correct"], tgt["signals"][n]) for n in names}
    cmb = combos(names)
    res["combos"] = cmb
    if "H1_msp+internal" not in cmb or len(cmb["H1_msp+internal"]) < 2:
        res["skipped"] = "no internal signals available"
        return res
    for protocol in ("fit_on_val", "crossfit"):
        scores = {}
        for cname, cols in cmb.items():
            if protocol == "fit_on_val":
                scores[cname] = fit_apply(src["signals"], err_s, tgt["signals"], cols)
            else:
                scores[cname] = crossfit(tgt["signals"], err_t, cols, folds, derive_seed(seed, "cf", spec))
        aurocs = {k: fast_auroc(err_t, v) for k, v in scores.items()}
        conf_candidates = {n: single[n] for n in names if n in CONFIDENCE_SIGNALS}
        conf_candidates["LR_confidence"] = aurocs["LR_confidence"]
        best = max(conf_candidates, key=lambda k: -np.inf if not np.isfinite(conf_candidates[k]) else conf_candidates[k])
        best_score = scores[best] if best in scores else tgt["signals"][best]
        h1 = scores["H1_msp+internal"]
        vs_best = paired_bootstrap_auroc_diff(err_t, h1, best_score, n_boot, derive_seed(seed, "b1", spec, protocol))
        vs_maha = paired_bootstrap_auroc_diff(err_t, h1, tgt["signals"][MAHALANOBIS_SIGNAL], n_boot,
                                              derive_seed(seed, "b2", spec, protocol))
        thr = H1_MIN_DELTA
        passes = [(c["delta"] >= thr and c["ci_low"] > 0) for c in (vs_best, vs_maha)]
        fails = [(c["ci_low"] <= 0 <= c["ci_high"]) or c["delta"] < 0 for c in (vs_best, vs_maha)]
        res["protocols"][protocol] = {
            "combo_auroc": aurocs, "best_confidence": best, "best_confidence_auroc": conf_candidates[best],
            "vs_best_confidence": vs_best, "vs_mahalanobis": vs_maha,
            "seed_support": bool(all(passes)), "seed_refute": bool(any(fails))}
    return res


def decide(support_flags: list[bool], refute_flags: list[bool]) -> str:
    """4/5 seeds to support, 3/5 to refute (scaled as 0.8n / 0.6n for other seed counts)."""
    n = len(support_flags)
    if n and sum(support_flags) >= int(np.ceil(SUPPORT_SEED_FRACTION * n)):
        return "support"
    if n and sum(refute_flags) >= int(np.ceil(REFUTE_SEED_FRACTION * n)):
        return "refute"
    return "inconclusive"


# --------------------------------------------------------------------------- H2
def h2_seed(track, seed: int, n_boot: int = 2000, internal: str = MAHALANOBIS_SIGNAL) -> dict:
    ref = load_split(track, seed, "test_id")
    T = float(load_prep(track, seed)["temperatures"][0])
    bins = int(track.cfg.evaluation.ece_bins)

    def conf(split):
        z = split["member_logits"][0] / T
        z = z - z.max(1, keepdims=True)
        p = np.exp(z) / np.exp(z).sum(1, keepdims=True)
        return p.max(1)

    conf_ref = conf(ref)
    by_family: dict[str, list[dict]] = {}
    for name in available_splits(track, seed):
        if name in ("val", "test_id"):
            continue
        s = load_split(track, seed, name)
        if np.isnan(s["severity"]) or not any(fnmatch.fnmatch(s["family"], p) for p in track.h2_families):
            continue
        by_family.setdefault(s["family"], []).append(s)
    secondary = [n for n in ref["signals"] if signal_group(n) in ("activation", "mahalanobis")]
    mech_ref = load_mech_signals(track, seed, "test_id") or {}
    secondary += [n for n in mech_ref if n.startswith("mech_sae")]
    families = {}
    for fam, splits in by_family.items():
        splits.sort(key=lambda d: d["severity"])
        rows = []
        for s in splits:
            m = len(s["y"])
            mech = load_mech_signals(track, seed, s["name"]) or {}
            row = {"split": s["name"], "severity": s["severity"]}
            for stat in [internal, "ts_msp", *secondary]:
                ref_vals = ref["signals"].get(stat, mech_ref.get(stat))
                vals = s["signals"].get(stat, mech.get(stat))
                if ref_vals is None or vals is None:
                    continue
                thr = bootstrap_mean_threshold(ref_vals, m, 0.95, n_boot, derive_seed(seed, "h2", fam, stat))
                row[f"cross/{stat}"] = bool(np.mean(vals) > thr)
                row[f"mean/{stat}"] = float(np.mean(vals))
                row[f"threshold/{stat}"] = thr
            sig = ece_increase_significant(conf_ref, ref["correct"].astype(float), conf(s), s["correct"].astype(float),
                                           n_boot, 0.05, derive_seed(seed, "ece", s["name"]), bins)
            row.update({f"ece/{k}": v for k, v in sig.items()})
            row["accuracy"] = float(s["correct"].mean())
            rows.append(row)

        def first(key):
            hits = [r["severity"] for r in rows if r.get(key)]
            return min(hits) if hits else float("inf")
        s_int, s_ece, s_conf = first(f"cross/{internal}"), first("ece/significant"), first("cross/ts_msp")
        families[fam] = {"rows": rows, "first_internal": s_int, "first_ece": s_ece, "first_confidence": s_conf,
                         "earlier_than_ece": bool(s_int < s_ece), "later_than_ece": bool(s_int > s_ece),
                         "earlier_than_confidence": bool(s_int < s_conf),
                         "secondary_first": {st: first(f"cross/{st}") for st in secondary}}
    n_earlier = sum(f["earlier_than_ece"] for f in families.values())
    n_later = sum(f["later_than_ece"] for f in families.values())
    return {"families": families, "n_families": len(families), "n_earlier": n_earlier, "n_later": n_later,
            "seed_earlier": bool(n_earlier > n_later), "seed_later": bool(n_later > n_earlier)}


# --------------------------------------------------------------------------- H3
@torch.no_grad()
def _error_rate(model, split, device, bs, hooks_fn=None) -> float:
    wrong, total = 0, 0
    for s in range(0, len(split), bs):
        idx = torch.arange(s, min(s + bs, len(split)))
        inputs = {k: v[idx].to(device) for k, v in split.inputs.items()}
        logits = hooks_fn(inputs) if hooks_fn else model(**inputs)
        wrong += (logits.argmax(1).cpu() != split.y[idx]).sum().item()
        total += len(idx)
    return wrong / total


def h3_seed(track, seed: int, device, shift_name: str, log: Callable[[str], None] = print,
            max_matched: int | None = None) -> dict:
    from trustlens.mechanistic.activation_cache import Component, all_components
    from trustlens.mechanistic.interventions import mean_ablated_logits, reference_means
    from trustlens.training.trainer import load_trained
    path = mech_dir(track, seed) / f"h3_{shift_name}.json"
    cached = read_json(path)
    if cached is not None:
        return cached
    patch = read_json(mech_dir(track, seed) / "patching.json")
    if patch is None:
        raise RuntimeError("Run the Stage-2 mechanistic notebook (patching) first")
    data = track.load_data(seed)
    model = load_trained(track.build_model(seed, 0), track.ckpt_dir(seed, 0), device)
    comp = Component.parse(patch["component"])
    matched = [c for c in all_components(model.tl) if c.kind == comp.kind and c != comp]
    if max_matched:
        matched = matched[:max_matched]
    bs = 256 if track.name == "synthetic_sequence" else 32

    def ref_iter():
        for s in range(0, len(data.val), bs):
            idx = torch.arange(s, min(s + bs, len(data.val)))
            yield {k: v[idx].to(device) for k, v in data.val.inputs.items()}
    means = reference_means(model, ref_iter(), [comp] + matched)
    shift = data.get_shift(shift_name)
    out = {"component": comp.label, "shift_split": shift_name}
    for label, split in (("shift", shift), ("id", data.test)):
        base = _error_rate(model, split, device, bs)
        abl = _error_rate(model, split, device, bs, lambda x: mean_ablated_logits(model, x, comp, means[comp]))
        rand = [_error_rate(model, split, device, bs, lambda x, c=c: mean_ablated_logits(model, x, c, means[c]))
                for c in matched]
        out[label] = {"error_base": base, "error_ablate_identified": abl,
                      "error_ablate_matched": {c.label: r for c, r in zip(matched, rand)},
                      "reduction_identified": base - abl,
                      "reduction_matched_mean": float(np.mean([base - r for r in rand])) if rand else float("nan")}
    atomic_write_json(out, path)
    log(f"[H3] seed {seed}: shift error {out['shift']['error_base']:.3f} -> {out['shift']['error_ablate_identified']:.3f} "
        f"(identified {comp.label}); matched mean reduction {out['shift']['reduction_matched_mean']:.3f}")
    return out


def h3_decision(per_seed: list[dict]) -> dict:
    ident = [r["shift"]["reduction_identified"] for r in per_seed]
    rand = [r["shift"]["reduction_matched_mean"] for r in per_seed]
    larger = [a > b for a, b in zip(ident, rand)]
    test = one_sided_paired_ttest(ident, rand)
    n = len(per_seed)
    if sum(larger) >= max(1, int(np.ceil(SUPPORT_SEED_FRACTION * n))) and test["p"] < H3_ALPHA:
        decision = "support"
    elif sum(larger) <= int(np.floor(0.4 * n)):
        decision = "refute"
    else:
        decision = "inconclusive"
    return {"n_seeds": n, "n_seeds_larger_reduction": int(sum(larger)), "ttest": test, "decision": decision}
