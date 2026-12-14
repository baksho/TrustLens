"""High-level, notebook-facing entry points. Each function is idempotent and
resumable: re-running after a disconnect skips finished work.

Stage 1  train_track, run_stage1 (outputs + confidence/robustness audits)
Stage 2  run_stage2_xai_audit, run_stage2_mechanistic_audit
Stage 3  run_h1, run_h2, run_h3, run_failure_case_analysis
"""

from __future__ import annotations

from typing import Callable

import numpy as np
import torch

from trustlens.evaluation.aggregate import aggregate_seeds, flatten
from trustlens.evaluation.signals import signal_group
from trustlens.evaluation.stage1_audits import run_stage1_audits
from trustlens.evaluation.stage1_pipeline import run_stage1_outputs
from trustlens.evaluation.stage2_mechanistic import run_mech_signals, run_patching
from trustlens.evaluation.stage2_xai import load_xai, run_stage2_xai, xai_plan
from trustlens.evaluation.stage3_hypotheses import assemble, decide, h1_seed, h2_seed, h3_decision, h3_seed
from trustlens.evaluation.statistics import one_sided_paired_ttest
from trustlens.training.trainer import is_trained, train_model
from trustlens.utils.checkpointing import atomic_write_json, read_json


# ------------------------------------------------------------------ Stage 1
def train_track(track, device, seeds: list[int] | None = None, members: list[int] | None = None,
                log: Callable[[str], None] = print) -> None:
    seeds = seeds if seeds is not None else track.seeds
    members = members if members is not None else list(range(track.ensemble_members))
    for seed in seeds:
        data = track.load_data(seed)
        for m in members:
            ckpt = track.ckpt_dir(seed, m)
            if is_trained(ckpt):
                log(f"[train] {track.name} seed {seed} member {m}: done")
                continue
            log(f"[train] {track.name} seed {seed} member {m}: training / resuming")
            model = track.build_model(seed, m)
            hist = train_model(model, data.train, data.val, track.train_config, ckpt, track.run_seed(seed, m),
                               device, augment=track.augment(), augment_key=track.input_key, log=log)
            if not hist.get("completed"):
                log("[train] session step budget reached; re-run this cell to continue")
                return
            del model
            if device.type == "cuda":
                torch.cuda.empty_cache()


def run_stage1(track, ledger, device, seeds: list[int] | None = None, log=print) -> None:
    seeds = seeds if seeds is not None else track.seeds
    for seed in seeds:
        run_stage1_outputs(track, seed, device, log)
    run_stage1_audits(track, ledger, seeds)


# ------------------------------------------------------------------ Stage 2
def run_stage2_xai_audit(track, ledger, device, seeds=None, log=print) -> dict:
    seeds = seeds if seeds is not None else track.seeds
    per_seed_del_ig, per_seed_del_rand, gaps = [], [], []
    out = {}
    for seed in seeds:
        run_stage2_xai(track, seed, device, log)
        data = track.load_data(seed)
        for name, _, _ in xai_plan(track, seed, data):
            x = load_xai(track, seed, name)
            base = f"seed{seed}/xai/{name}"
            vals = {
                "completeness_gap_median": float(np.median(x["xai_ig_completeness_gap"])),
                "deletion_auc/ig": float(x["del_auc_ig"].mean()), "deletion_auc/ablation": float(x["del_auc_abl"].mean()),
                "deletion_auc/random": float(x["del_auc_rand"].mean()),
                "insertion_auc/ig": float(x["ins_auc_ig"].mean()), "insertion_auc/ablation": float(x["ins_auc_abl"].mean()),
                "insertion_auc/random": float(x["ins_auc_rand"].mean()),
                "stability_spearman_mean": float(np.nanmean(x["stability_spearman"])),
                "ig_vs_ablation_spearman_mean": float(np.nanmean(x["ig_abl_spearman"])),
            }
            if "gt_spurious_mass_ig" in x:
                vals["gt_spurious_mass_ig_mean"] = float(x["gt_spurious_mass_ig"].mean())
            for k in ("xai_ig_entropy", "xai_ig_instability", "xai_abl_max_drop"):
                vals[f"signal_mean/{k}"] = float(np.mean(x[k]))
            out.update(flatten(vals, base))
        ref = load_xai(track, seed, "test_id")
        per_seed_del_ig.append(float(ref["del_auc_ig"].mean()))
        per_seed_del_rand.append(float(ref["del_auc_rand"].mean()))
        gaps.append(float(np.median(ref["xai_ig_completeness_gap"])))
    t = one_sided_paired_ttest(per_seed_del_rand, per_seed_del_ig)   # random deletion AUC > IG deletion AUC
    m5 = {"ig_deletion_beats_random_p": t["p"], "ig_deletion_beats_random_mean_diff": t["mean_diff"],
          "completeness_gap_median_max_over_seeds": max(gaps),
          "completeness_check_pass": bool(max(gaps) < 0.05),
          "faithfulness_check_pass": bool(np.isfinite(t["p"]) and t["p"] < 0.05)}
    m5["pass"] = bool(m5["completeness_check_pass"] and m5["faithfulness_check_pass"])
    out.update(flatten(m5, "milestones/M5"))
    ledger.log_many(out)
    aggregate_seeds(ledger, prefix="xai/", seeds=seeds)
    return m5


def run_stage2_mechanistic_audit(track, ledger, device, seeds=None, log=print) -> dict:
    if not track.uses_transformer_lens:
        log(f"[mech] {track.name}: patching audit applies to Transformer tracks only; activation "
            "statistics for this track are the maha_<layer> signals from Stage 1")
        return {"skipped": True}
    seeds = seeds if seeds is not None else track.seeds
    out, m6 = {}, []
    for seed in seeds:
        p = run_patching(track, seed, device, log)
        base = f"seed{seed}/mechanistic"
        out.update({f"{base}/identified_component": p["component"], f"{base}/recovery": p["recovery"],
                    f"{base}/matched_mean_recovery": p["matched_mean_recovery"],
                    f"{base}/matched_max_recovery": p["matched_max_recovery"], f"{base}/m6_pass": p["m6_pass"]})
        out.update(flatten(p.get("recovery_by_component", {}), f"{base}/recovery_by_component"))
        m6.append(bool(p["m6_pass"]))
        run_mech_signals(track, seed, device, log)
    comps = [out[f"seed{s}/mechanistic/identified_component"] for s in seeds]
    out["milestones/M6/pass_all_seeds"] = bool(all(m6))
    out["milestones/M6/n_seeds_pass"] = int(sum(m6))
    out["mechanistic/identified_components"] = comps
    ledger.log_many(out)
    aggregate_seeds(ledger, prefix="mechanistic/", seeds=seeds)
    return {"m6": m6, "components": comps}


# ------------------------------------------------------------------ Stage 3
def run_h1(track, ledger, seeds=None, n_boot: int | None = None, log=print) -> dict:
    seeds = seeds if seeds is not None else track.seeds
    n_boot = int(n_boot or track.cfg.hypotheses.n_bootstrap)
    folds = int(track.cfg.hypotheses.combiner_folds)
    summary = {}
    for role, spec in track.h1_shift_splits.items():
        per_seed = []
        for seed in seeds:
            path = track.output_dir(seed) / "stage3" / f"h1_{spec}.json"
            res = read_json(path)
            if res is None:
                res = h1_seed(track, seed, spec, n_boot, folds)
                atomic_write_json(res, path)
            per_seed.append(res)
            log(f"[H1] {track.name} seed {seed} {spec}: done")
        out = {}
        for seed, res in zip(seeds, per_seed):
            base = f"seed{seed}/hypotheses/H1/{role}"
            out[f"{base}/n"], out[f"{base}/n_errors"] = res["n"], res["n_errors"]
            out.update(flatten(res["single_signal_auroc"], f"{base}/single_signal_auroc"))
            for proto, pr in res.get("protocols", {}).items():
                out.update(flatten({"combo_auroc": pr["combo_auroc"], "vs_best_confidence": pr["vs_best_confidence"],
                                    "vs_mahalanobis": pr["vs_mahalanobis"],
                                    "best_confidence_auroc": pr["best_confidence_auroc"],
                                    "seed_support": pr["seed_support"], "seed_refute": pr["seed_refute"]},
                                   f"{base}/{proto}"))
                out[f"{base}/{proto}/best_confidence"] = pr["best_confidence"]
        for proto in ("fit_on_val", "crossfit"):
            sup = [r["protocols"][proto]["seed_support"] for r in per_seed if proto in r.get("protocols", {})]
            ref = [r["protocols"][proto]["seed_refute"] for r in per_seed if proto in r.get("protocols", {})]
            decision = decide(sup, ref) if sup else "not_run"
            out[f"hypotheses/H1/{role}/{proto}/decision"] = decision
            out[f"hypotheses/H1/{role}/{proto}/n_seeds_support"] = int(sum(sup))
            out[f"hypotheses/H1/{role}/{proto}/n_seeds_refute"] = int(sum(ref))
            summary[f"{role}/{proto}"] = decision
        out[f"hypotheses/H1/{role}/split"] = spec
        ledger.log_many(out)
    aggregate_seeds(ledger, prefix="hypotheses/H1/", seeds=seeds)
    pre = summary.get("primary/fit_on_val", "not_run")
    ledger.log("hypotheses/H1/preregistered_decision", pre)
    log(f"[H1] {track.name}: pre-registered decision (primary split, fit_on_val) = {pre}")
    return summary


def run_h2(track, ledger, seeds=None, n_boot: int = 2000, log=print) -> str:
    seeds = seeds if seeds is not None else track.seeds
    per_seed = []
    for seed in seeds:
        path = track.output_dir(seed) / "stage3" / "h2.json"
        res = read_json(path)
        if res is None:
            res = h2_seed(track, seed, n_boot)
            atomic_write_json(res, path)
        per_seed.append(res)
        out = {f"seed{seed}/hypotheses/H2/n_families": res["n_families"],
               f"seed{seed}/hypotheses/H2/n_earlier": res["n_earlier"],
               f"seed{seed}/hypotheses/H2/n_later": res["n_later"],
               f"seed{seed}/hypotheses/H2/seed_earlier": res["seed_earlier"]}
        for fam, f in res["families"].items():
            b = f"seed{seed}/hypotheses/H2/family/{fam}"
            for k in ("first_internal", "first_ece", "first_confidence"):
                out[f"{b}/{k}"] = None if not np.isfinite(f[k]) else f[k]
            out.update(flatten({st: (None if not np.isfinite(v) else v) for st, v in f["secondary_first"].items()},
                               f"{b}/secondary_first"))
            for r in f["rows"]:
                out[f"{b}/rows/{r['split']}/accuracy"] = r["accuracy"]
                out[f"{b}/rows/{r['split']}/delta_ece"] = r["ece/delta_ece"]
        ledger.log_many(out)
    decision = decide([r["seed_earlier"] for r in per_seed], [r["seed_later"] for r in per_seed])
    ledger.log_many({"hypotheses/H2/preregistered_decision": decision,
                     "hypotheses/H2/n_seeds_earlier": int(sum(r["seed_earlier"] for r in per_seed)),
                     "hypotheses/H2/n_seeds_later": int(sum(r["seed_later"] for r in per_seed))})
    log(f"[H2] {track.name}: decision = {decision}")
    return decision


def run_h3(track, ledger, device, seeds=None, shift_name: str | None = None, log=print) -> dict:
    seeds = seeds if seeds is not None else track.seeds
    shift_name = shift_name or (track.h1_shift_splits["primary"] if track.name == "synthetic_sequence"
                                else "identity_subpopulation")
    per_seed = [h3_seed(track, s, device, shift_name, log) for s in seeds]
    dec = h3_decision(per_seed)
    label = "preregistered" if track.name == "synthetic_sequence" else "exploratory"
    out = {}
    for s, r in zip(seeds, per_seed):
        out.update(flatten({k: r[k] for k in ("shift", "id")}, f"seed{s}/hypotheses/H3/{shift_name}"))
        out[f"seed{s}/hypotheses/H3/{shift_name}/component"] = r["component"]
    out.update(flatten(dec, f"hypotheses/H3/{label}"))
    ledger.log_many(out)
    log(f"[H3] {track.name} ({label}): {dec['decision']}")
    return dec


def run_failure_case_analysis(track, ledger, seeds=None, conf_threshold: float = 0.9, flag_frac: float = 0.2) -> dict:
    """Integrated-report core: where do confidence, correctness and internal/XAI evidence disagree?

    Per H1 primary split: among *confident* predictions (TS confidence >= conf_threshold),
    how many errors does the internal-evidence score (H1 combiner, crossfit) flag in its
    top ``flag_frac`` of samples, versus how many correct predictions it flags (false alarms).
    """
    from trustlens.evaluation.combiner import crossfit
    from trustlens.evaluation.stage3_hypotheses import combos
    seeds = seeds if seeds is not None else track.seeds
    spec = track.h1_shift_splits["primary"]
    out = {}
    for seed in seeds:
        d = assemble(track, seed, spec)
        sig, correct = d["signals"], d["correct"]
        cmb = combos(sorted(sig))
        cols = cmb.get("H1_msp+internal")
        if not cols or len(cols) < 2:
            continue
        score = crossfit(sig, ~correct, cols, int(track.cfg.hypotheses.combiner_folds), seed)
        conf = np.exp(-sig["ts_msp"])
        # flag exactly the top ceil(flag_frac * n) scores (stable order, so ties cannot flag everything)
        flagged = np.zeros(len(score), bool)
        flagged[np.argsort(-score, kind="stable")[:int(np.ceil(flag_frac * len(score)))]] = True
        confident = conf >= conf_threshold
        ce = confident & ~correct
        cc = confident & correct
        base = f"seed{seed}/integrated/{spec}"
        out.update({f"{base}/n": int(len(correct)), f"{base}/confident_errors": int(ce.sum()),
                    f"{base}/confident_errors_flagged_frac": float(flagged[ce].mean()) if ce.any() else None,
                    f"{base}/confident_correct_flagged_frac": float(flagged[cc].mean()) if cc.any() else None,
                    f"{base}/accuracy": float(correct.mean()), f"{base}/mean_confidence": float(conf.mean())})
        top = np.argsort(-(score * ce))[:10]
        examples = [{"source": _source_of(d["sources"], int(i)), "confidence": float(conf[i]),
                     "internal_score": float(score[i])} for i in top if ce[i]]
        atomic_write_json(examples, track.output_dir(seed) / "stage3" / "failure_examples.json")
    ledger.log_many(out)
    aggregate_seeds(ledger, prefix="integrated/", seeds=seeds)
    return out


def _source_of(sources, i: int) -> dict:
    for name, sel in sources:
        if i < len(sel):
            return {"split": name, "index": int(sel[i])}
        i -= len(sel)
    return {}
