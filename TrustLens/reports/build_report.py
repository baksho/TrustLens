"""Build report: milestone (M1-M8) and hypothesis status across all tracks."""

from __future__ import annotations

from pathlib import Path

from trustlens.reports.claims import Claims, verify_claims
from trustlens.utils.ledger import Ledger

TRACKS = ["synthetic_tabular", "synthetic_sequence", "colored_mnist", "cifar10_resnet18", "civilcomments_gpt2"]


def build_build_report(paths, tests_passed: bool | None = None, audit_results: dict | None = None) -> dict:
    rd = paths.reports
    lines = ["# TrustLens build report\n",
             "Status of the dry-run spec milestones and the pre-registered hypotheses, read from the ledger.\n",
             "## Milestones\n",
             f"* **M1** scaffold, env, tests: pytest {'passed' if tests_passed else 'not recorded' if tests_passed is None else 'FAILED'} "
             "(core import without extras, checkpoint round-trip and exact-resume tests are part of the suite).",
             "* **M2** metrics library: covered by `tests/test_metrics.py` (matches sklearn / netcal / hand-computed values to 1e-6).\n",
             "| track | M3 drop (pts) | M4 TS lowers ID ECE | M5 XAI faithful | M6 patching | H1 | H2 | H3 |",
             "|---|---|---|---|---|---|---|---|"]
    all_claims = []
    for t in TRACKS:
        led = Ledger(paths.ledger, t)
        if not led.all():
            lines.append(f"| {t} | not run | | | | | | |")
            continue
        c = Claims(led)
        h3 = (c.val("hypotheses/H3/preregistered/decision") if led.has("hypotheses/H3/preregistered/decision")
              else c.val("hypotheses/H3/exploratory/decision") + " (expl.)" if led.has("hypotheses/H3/exploratory/decision")
              else "n/a")
        lines.append(f"| {t} | {c.agg('milestones/M3_shift_drop_pts', '{:.1f}')} | "
                     f"{c.agg('milestones/M4_ts_lowers_id_ece', '{:.2f}')} | {c.val('milestones/M5/pass')} | "
                     f"{c.val('milestones/M6/pass_all_seeds') if led.has('milestones/M6/pass_all_seeds') else 'n/a'} | "
                     f"{c.val('hypotheses/H1/preregistered_decision')} | {c.val('hypotheses/H2/preregistered_decision')} | {h3} |")
        all_claims.append((t, c))
    lines.append("\nM3 acceptance: >= 20 points (synthetic tracks). M4: fraction of seeds (acceptance >= 0.8). "
                 "M5: IG deletion beats random (p < 0.05) and completeness check. M6: identified component recovers "
                 ">= 50% and matched components do not, in every seed.\n")
    if audit_results:
        lines.append("## M8: audit reports and claims verifier\n")
        lines.append("| track | report | claims | verifier |\n|---|---|---|---|")
        for t, r in audit_results.items():
            lines.append(f"| {t} | `{Path(r['report']).relative_to(paths.root)}` | {r['n_claims']} | "
                         f"{'PASS' if r['pass'] else 'FAIL (' + str(r['n_failed']) + ')'} |")
    out = rd / "build_report.md"
    out.write_text("\n".join(lines) + "\n", encoding="utf-8")
    results = {}
    for t, c in all_claims:
        cp = rd / f"build_report_claims_{t}.json"
        c.save(cp)
        results[t] = verify_claims(out, cp, Ledger(paths.ledger, t))
    return {"report": str(out), "verifier": results}
