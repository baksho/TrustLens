"""Per-track integrated audit report (deliverable D4): Markdown + PNG figures.

Sections follow the proposal's audit diagram: model & dataset -> confidence,
robustness, XAI and mechanistic audits -> hypothesis tests -> integrated
failure-case analysis -> limitations. Every number comes from the ledger
(see claims.py); figures are rebuilt from cached outputs of the first seed.
"""

from __future__ import annotations

import shutil
from pathlib import Path

import numpy as np

from trustlens.evaluation.stage1_pipeline import available_splits, load_prep, load_split
from trustlens.reports import plots
from trustlens.reports.claims import Claims, verify_claims


def _family_rows(c: Claims, seed: int, splits: list[str]) -> dict[str, list[tuple[float, str]]]:
    fam: dict[str, list[tuple[float, str]]] = {}
    for s in splits:
        f = c.raw(f"seed{seed}/robustness/{s}/family")
        sev = c.raw(f"seed{seed}/robustness/{s}/severity")
        if f is None or sev is None:
            continue
        fam.setdefault(f, []).append((float(sev), s))
    return {k: sorted(v) for k, v in fam.items()}


def _agg_mean(c: Claims, rest: str):
    v = c.raw(f"agg/{rest}")
    return (v or {}).get("mean"), (v or {}).get("sd")


def build_audit_report(track, ledger, paths) -> dict:
    rd = paths.reports / track.name
    figs = rd / "figures"
    figs.mkdir(parents=True, exist_ok=True)
    c = Claims(ledger)
    seeds = [s for s in track.seeds if available_splits(track, s)]
    if not seeds:
        raise RuntimeError("No Stage-1 outputs found; run Stage 1 first")
    s0 = seeds[0]
    splits = [s for s in available_splits(track, s0) if s != "val"]
    primary = track.h1_shift_splits.get("primary")
    secondary = track.h1_shift_splits.get("secondary")
    primary_split = primary if primary in splits else None
    if primary_split is None and primary and primary.startswith("cifar10c_pooled_s"):
        sev = primary.rsplit("_s", 1)[1]
        cands = [s for s in splits if s.endswith(f"_s{sev}")]
        primary_split = cands[0] if cands else None
    L: list[str] = []
    w = L.append

    w(f"# TrustLens audit report: `{track.name}`\n")
    w(f"Seeds: {seeds} · ensemble members per seed: {track.ensemble_members} · "
      f"config `{track.cfg.config_file}` (fingerprint `{track.cfg.fingerprint()}`)\n")
    w("Numbers are mean ± sd over seeds unless stated; each one is traceable to a ledger key "
      "(`claims.json`, verified by the claims verifier).\n")

    # 1 ---------------------------------------------------------------- model & data
    w("## 1. Model and dataset\n")
    w(f"* Model: `{type(track.build_model(s0, 0)).__name__}`; modality: {track.modality}.")
    w(f"* Evaluation splits: ID test + {len(splits) - 1} shifted splits; H1 primary shift: `{primary}`, "
      f"secondary: `{secondary}`.\n")

    # 2 ---------------------------------------------------------------- confidence
    w("## 2. Confidence audit\n")
    w("| split | accuracy | ECE raw | ECE temp.-scaled | adaptive ECE (TS) | NLL (TS) | Brier (TS) | ECE ensemble |")
    w("|---|---|---|---|---|---|---|---|")
    show = ["test_id"] + [s for s in (primary_split, secondary) if s and s in splits and s != "test_id"]
    for s in show:
        ens = c.agg(f"confidence/{s}/ensemble/ece") if track.ensemble_members > 1 else "n/a"
        w(f"| {s} | {c.agg(f'confidence/{s}/raw/accuracy')} | {c.agg(f'confidence/{s}/raw/ece')} | "
          f"{c.agg(f'confidence/{s}/ts/ece')} | {c.agg(f'confidence/{s}/ts/adaptive_ece')} | "
          f"{c.agg(f'confidence/{s}/ts/nll')} | {c.agg(f'confidence/{s}/ts/brier')} | {ens} |")
    w("")
    w(f"Temperature fitted on val: {c.agg('confidence/temperature')}; "
      f"fits hitting the search bound (fraction of seeds): {c.agg('confidence/temperature_at_bound', '{:.2f}')}. "
      f"M4 (TS lowers ID-test ECE), fraction of seeds: {c.agg('milestones/M4_ts_lowers_id_ece', '{:.2f}')}.\n")
    T = float(load_prep(track, s0)["temperatures"][0])
    rel = {}
    rc = {}
    for s in show:
        d = load_split(track, s0, s)
        z = d["member_logits"][0] / T
        p = np.exp(z - z.max(1, keepdims=True))
        p /= p.sum(1, keepdims=True)
        rel[f"{s} (TS)"] = (p.max(1), d["correct"])
        if s == (primary_split or "test_id"):
            for sig in ("msp", "ts_msp", "ens_msp", "maha_penultimate"):
                if sig in d["signals"]:
                    rc[sig] = (d["correct"], d["signals"][sig])
    plots.reliability_diagram(rel, figs / "reliability.png", f"Reliability (seed {s0})")
    plots.risk_coverage_plot(rc, figs / "risk_coverage.png", f"Risk-coverage on {primary_split} (seed {s0})")
    w("![reliability](figures/reliability.png) ![risk coverage](figures/risk_coverage.png)\n")
    w("Error-detection AUROC of single signals (positive class = misclassified):\n")
    sigs = sorted(load_split(track, s0, "test_id")["signals"])
    w("| signal | ID test | " + " | ".join(s for s in show[1:]) + " |")
    w("|---|---|" + "---|" * len(show[1:]))
    for sig in sigs:
        cells = [c.agg(f"confidence/{s}/error_detection/{sig}/error_auroc") for s in show]
        w(f"| `{sig}` | " + " | ".join(cells) + " |")
    w("")

    # 3 ---------------------------------------------------------------- robustness
    w("## 3. Robustness audit\n")
    fams = _family_rows(c, s0, splits)
    acc_series, ece_series = {}, {}
    for fam, rows in fams.items():
        if fam.startswith("cifar10c/"):
            continue
        xs = [sev for sev, _ in rows]
        acc_series[fam] = (xs, [_agg_mean(c, f"robustness/{n}/accuracy")[0] for _, n in rows],
                           [_agg_mean(c, f"robustness/{n}/accuracy")[1] or 0 for _, n in rows])
        ece_series[fam] = (xs, [_agg_mean(c, f"confidence/{n}/ts/ece")[0] for _, n in rows], None)
    cifar = {f: r for f, r in fams.items() if f.startswith("cifar10c/")}
    if cifar:
        xs = [1, 2, 3, 4, 5]
        acc_series["CIFAR-10-C (mean of corruptions)"] = (
            xs, [np.nanmean([_agg_mean(c, f"robustness/{n}/accuracy")[0] or np.nan for f in cifar
                             for sv, n in cifar[f] if sv == x]) for x in xs], None)
        ece_series["CIFAR-10-C (mean of corruptions)"] = (
            xs, [np.nanmean([_agg_mean(c, f"confidence/{n}/ts/ece")[0] or np.nan for f in cifar
                             for sv, n in cifar[f] if sv == x]) for x in xs], None)
    if acc_series:
        plots.severity_curves(acc_series, figs / "severity_accuracy.png", "Accuracy vs shift severity", "accuracy")
        plots.severity_curves(ece_series, figs / "severity_ece.png", "TS-ECE vs shift severity", "ECE")
        w("![accuracy](figures/severity_accuracy.png) ![ece](figures/severity_ece.png)\n")
    w("| split | accuracy | drop (pts) | worst-group acc. | acc. aligned | acc. conflicting |")
    w("|---|---|---|---|---|---|")
    table_splits = [s for s in splits if s != "test_id"]
    if len(table_splits) > 12:
        table_splits = [s for s in table_splits if s.endswith("_s3") or s.endswith("_s5")][:30]
    for s in ["test_id"] + table_splits:
        w(f"| {s} | {c.agg(f'robustness/{s}/accuracy')} | {c.agg(f'robustness/{s}/accuracy_drop_pts', '{:.1f}')} | "
          f"{c.agg(f'robustness/{s}/subgroups/worst_group_accuracy')} | "
          f"{c.agg(f'robustness/{s}/subgroups/acc_aligned')} | {c.agg(f'robustness/{s}/subgroups/acc_conflicting')} |")
    w("")
    if primary_split:
        w(f"OOD AUROC (shifted `{primary_split}` vs ID test; positive = shifted):\n")
        w("| signal | OOD AUROC |\n|---|---|")
        for sig in sigs:
            w(f"| `{sig}` | {c.agg(f'robustness/{primary_split}/ood_auroc/{sig}')} |")
        w("")
    w(f"M3 (accuracy drop at the primary shift, points): {c.agg('milestones/M3_shift_drop_pts', '{:.1f}')} "
      "(acceptance: >= 20 for synthetic tracks).\n")

    # 4 ---------------------------------------------------------------- XAI
    w("## 4. XAI audit (Integrated Gradients, feature ablation)\n")
    xai_keys = ledger.keys(f"agg/xai/")
    xai_splits = sorted({k.split("/")[2] for k in xai_keys})
    if xai_splits:
        w("| split | deletion AUC IG | deletion AUC ablation | deletion AUC random | insertion AUC IG | "
          "insertion AUC random | completeness gap (median) | stability (Spearman) | IG-ablation agreement |")
        w("|---|---|---|---|---|---|---|---|---|")
        for s in xai_splits[:12]:
            w(f"| {s} | {c.agg(f'xai/{s}/deletion_auc/ig')} | {c.agg(f'xai/{s}/deletion_auc/ablation')} | "
              f"{c.agg(f'xai/{s}/deletion_auc/random')} | {c.agg(f'xai/{s}/insertion_auc/ig')} | "
              f"{c.agg(f'xai/{s}/insertion_auc/random')} | {c.agg(f'xai/{s}/completeness_gap_median', '{:.4f}')} | "
              f"{c.agg(f'xai/{s}/stability_spearman_mean')} | {c.agg(f'xai/{s}/ig_vs_ablation_spearman_mean')} |")
        w("")
        if any(ledger.has(f"agg/xai/{s}/gt_spurious_mass_ig_mean") for s in xai_splits):
            w("Share of IG attribution on the known spurious feature (ground truth): " + ", ".join(
                f"{s}: {c.agg(f'xai/{s}/gt_spurious_mass_ig_mean')}" for s in xai_splits) + "\n")
        w(f"M5: IG deletion beats random (one-sided paired t-test across seeds) p = "
          f"{c.val('milestones/M5/ig_deletion_beats_random_p', fmt='{:.4f}')}; completeness check pass: "
          f"{c.val('milestones/M5/completeness_check_pass')}; overall pass: {c.val('milestones/M5/pass')}.\n")
        if ledger.get("milestones/M5/pass") is False:
            w("> **Faithfulness gate:** M5 did not pass on this track, so the XAI signals below (H1 ablation) "
              "are used only as predictive features; they are not read as faithful explanations of the model.\n")
        if track.modality == "image":
            _image_examples(track, s0, figs)
            w("![attributions](figures/ig_examples.png)\n")
    else:
        w("_Stage-2 XAI audit not run yet._\n")

    # 5 ---------------------------------------------------------------- mechanistic
    w("## 5. Mechanistic audit\n")
    if track.uses_transformer_lens and ledger.has("mechanistic/identified_components"):
        comps = ledger.get("mechanistic/identified_components")
        w(f"Identified component per seed (activation patching): {comps}. Recovery of the identified component: "
          f"{c.agg('mechanistic/recovery')}; mean recovery of matched components of the same kind: "
          f"{c.agg('mechanistic/matched_mean_recovery')}. M6 passes in "
          f"{c.val('milestones/M6/n_seeds_pass', fmt='{:d}')} of {len(seeds)} seeds.\n")
        rec = {k.split("/")[-1]: v for k, v in ledger.all().items()
               if k.startswith("agg/mechanistic/recovery_by_component/")}
        if rec:
            labels = sorted(rec)
            plots.bar_with_errors(labels, [rec[l]["value"]["mean"] or 0 for l in labels],
                                  [rec[l]["value"]["sd"] or 0 for l in labels], figs / "patching_recovery.png",
                                  "Activation-patching recovery by component", "normalised recovery",
                                  float(track.cfg.mechanistic.recovery_threshold))
            w("![patching](figures/patching_recovery.png)\n")
    else:
        w("Activation statistics (class-conditional Mahalanobis distance per layer) are reported as signals "
          "(`maha_<layer>`) in sections 2-3 and enter H1 as the *activation* group. Patching-based circuit "
          "tests are run only on the Transformer tracks.\n")

    # 6 ---------------------------------------------------------------- hypotheses
    w("## 6. Pre-registered hypotheses\n")
    if ledger.has("hypotheses/H1/preregistered_decision"):
        w(f"**H1 (detection), primary split `{primary}`, protocol fit-on-val: "
          f"{c.val('hypotheses/H1/preregistered_decision')}** "
          f"(seeds supporting: {c.val('hypotheses/H1/primary/fit_on_val/n_seeds_support', fmt='{:d}')}, "
          f"refuting: {c.val('hypotheses/H1/primary/fit_on_val/n_seeds_refute', fmt='{:d}')}). "
          f"Cross-fitted (upper bound) decision: {c.val('hypotheses/H1/primary/crossfit/decision')}.\n")
        w("| method | AUROC fit-on-val | AUROC crossfit |\n|---|---|---|")
        combo_keys = sorted({k.split("/")[-1] for k in ledger.keys("agg/hypotheses/H1/primary/fit_on_val/combo_auroc/")})
        for name in ["msp", "ts_msp", "ens_msp", "maha_penultimate"]:
            if ledger.has(f"agg/hypotheses/H1/primary/single_signal_auroc/{name}"):
                v = c.agg(f"hypotheses/H1/primary/single_signal_auroc/{name}")
                w(f"| `{name}` (single) | {v} | {v} |")
        for name in combo_keys:
            w(f"| {name} | {c.agg(f'hypotheses/H1/primary/fit_on_val/combo_auroc/{name}')} | "
              f"{c.agg(f'hypotheses/H1/primary/crossfit/combo_auroc/{name}')} |")
        w("")
        w(f"Δ AUROC of H1 combiner vs best confidence baseline (fit-on-val): "
          f"{c.agg('hypotheses/H1/primary/fit_on_val/vs_best_confidence/delta')} "
          f"(mean 95% CI lower bound {c.agg('hypotheses/H1/primary/fit_on_val/vs_best_confidence/ci_low')}); "
          f"vs Mahalanobis: {c.agg('hypotheses/H1/primary/fit_on_val/vs_mahalanobis/delta')} "
          f"(mean CI lower bound {c.agg('hypotheses/H1/primary/fit_on_val/vs_mahalanobis/ci_low')}).\n")
        labels = combo_keys
        means = [(_agg_mean(c, f"hypotheses/H1/primary/fit_on_val/combo_auroc/{k}")[0] or 0) for k in labels]
        sds = [(_agg_mean(c, f"hypotheses/H1/primary/fit_on_val/combo_auroc/{k}")[1] or 0) for k in labels]
        plots.bar_with_errors(labels, means, sds, figs / "h1_ablation.png", "H1 ablation (fit-on-val)",
                              "error-detection AUROC", 0.5)
        w("![h1](figures/h1_ablation.png)\n")
    else:
        w("_H1 not run yet._\n")
    if ledger.has("hypotheses/H2/preregistered_decision"):
        w(f"**H2 (earliness): {c.val('hypotheses/H2/preregistered_decision')}** "
          f"(seeds earlier than ECE: {c.val('hypotheses/H2/n_seeds_earlier', fmt='{:d}')}, "
          f"later: {c.val('hypotheses/H2/n_seeds_later', fmt='{:d}')}).\n")
    for label in ("preregistered", "exploratory"):
        if ledger.has(f"hypotheses/H3/{label}/decision"):
            w(f"**H3 (causal, {label}): {c.val(f'hypotheses/H3/{label}/decision')}** "
              f"(seeds with larger error reduction than matched components: "
              f"{c.val(f'hypotheses/H3/{label}/n_seeds_larger_reduction', fmt='{:d}')}; one-sided paired t-test "
              f"p = {c.val(f'hypotheses/H3/{label}/ttest/p', fmt='{:.4f}')}).\n")

    # 7 ---------------------------------------------------------------- integrated
    w("## 7. Integrated failure-case analysis\n")
    key = f"integrated/{primary}"
    if ledger.has(f"agg/{key}/confident_errors"):
        w(f"On `{primary}`: confident (TS confidence >= 0.9) errors per seed: {c.agg(f'{key}/confident_errors', '{:.1f}')}; "
          f"share of them flagged by the internal-evidence score (top 20%): "
          f"{c.agg(f'{key}/confident_errors_flagged_frac')}; share of confident *correct* predictions flagged "
          f"(false alarms): {c.agg(f'{key}/confident_correct_flagged_frac')}. These are the cases where confidence "
          "and internal / explanation evidence disagree.\n")
    else:
        w("_Run the Stage-3 notebook to populate this section._\n")

    # 8 ---------------------------------------------------------------- limitations
    w("## 8. Limitations\n")
    w("* Results hold for this model family, task and shift only; correlations between signals are not causal claims.")
    w("* Only the patching / ablation experiments (Section 5, H3) are causal tests; attributions and DLA are hypotheses.")
    w("* The best confidence baseline is chosen per seed on the evaluation split, which favours the baseline (conservative for H1).")
    w("* ECE depends on binning (adaptive ECE reported alongside). Bootstrap CIs are over test samples within a seed; seed-level variation is shown as ± sd.")
    if track.name == "civilcomments_gpt2":
        w("* GPT-2 track: one fine-tune per seed (no deep-ensemble baseline by default); SAEs are pretrained on "
          "GPT-2 activations and applied only to the frozen layers.")
    report = rd / "audit_report.md"
    report.write_text("\n".join(L) + "\n", encoding="utf-8")
    c.save(rd / "claims.json")
    return {"report": str(report), **verify_claims(report, rd / "claims.json", ledger)}


def _image_examples(track, seed, figs: Path, n: int = 6) -> None:
    from trustlens.evaluation.stage2_xai import load_xai
    x = load_xai(track, seed, "test_id")
    data = track.load_data(seed)
    idx = x["index"][:n]
    imgs = data.test.inputs["x"][idx].numpy()
    p = int(track.cfg.xai.patch_size)
    grid = (imgs.shape[2] // p, imgs.shape[3] // p)
    titles = [f"y={int(data.test.y[i])} pred={int(t)}" for i, t in zip(idx, x["target"][:n])]
    plots.image_attribution_grid(imgs, x["units_ig"][:n].astype(float), grid, figs / "ig_examples.png", titles)


def copy_report_to(dest: Path, report_dir: Path) -> None:
    shutil.copytree(report_dir, dest, dirs_exist_ok=True)
