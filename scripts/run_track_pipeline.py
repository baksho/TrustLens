"""Run every stage of one track from the command line (same calls as the notebooks).

    python scripts/run_track_pipeline.py synthetic_tabular [--smoke] [--stages train,stage1,xai,mech,h1,h2,h3,report]

Mainly used for the CPU smoke test; on Colab use the notebooks.
"""

from __future__ import annotations

import argparse
import os
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

ALL = ["prepare", "train", "stage1", "xai", "mech", "h1", "h2", "h3", "failure", "report"]


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("track")
    ap.add_argument("--smoke", action="store_true")
    ap.add_argument("--stages", default=",".join(ALL))
    a = ap.parse_args()
    if a.smoke:
        os.environ["TRUSTLENS_SMOKE"] = "1"
    from trustlens.evaluation import run_stages as R
    from trustlens.reports.audit_report import build_audit_report
    from trustlens.session import open_track

    S = open_track(a.track, notebook="scripts/run_track_pipeline", mlflow=True)
    t, led, dev = S.track, S.ledger, S.device
    stages = a.stages.split(",")
    t0 = time.time()

    def stamp(msg):
        print(f"[{time.time() - t0:7.1f}s] {msg}", flush=True)

    if "prepare" in stages:
        t.prepare_data(); stamp("prepared")
    if "train" in stages:
        R.train_track(t, dev); stamp("trained")
    if "stage1" in stages:
        R.run_stage1(t, led, dev); stamp("stage1")
    if "xai" in stages:
        stamp(f"xai {R.run_stage2_xai_audit(t, led, dev)}")
    if "mech" in stages:
        stamp(f"mech {R.run_stage2_mechanistic_audit(t, led, dev)}")
    if "h1" in stages:
        stamp(f"H1 {R.run_h1(t, led)}")
    if "h2" in stages:
        stamp(f"H2 {R.run_h2(t, led, n_boot=300 if S.smoke else 2000)}")
    if "h3" in stages and t.uses_transformer_lens:
        stamp(f"H3 {R.run_h3(t, led, dev)}")
    if "failure" in stages:
        stamp(f"failure {R.run_failure_case_analysis(t, led)}")
    if "report" in stages:
        stamp(f"report {build_audit_report(t, led, S.paths)}")


if __name__ == "__main__":
    main()
