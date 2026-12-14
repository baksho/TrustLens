"""Generate the Colab notebooks in notebooks/ (single source of truth for their code).

    python scripts/make_notebooks.py
"""

from __future__ import annotations

from pathlib import Path

import nbformat as nbf

OUT = Path(__file__).resolve().parents[1] / "notebooks"

SETUP = '''# --- Setup: run first, and again after any disconnect (everything below resumes) ---
import os, sys, subprocess, importlib.util
SMOKE = False   # True = tiny CPU configs that only check the pipeline runs; results are meaningless

IN_COLAB = importlib.util.find_spec("google.colab") is not None
if IN_COLAB:
    from google.colab import drive
    drive.mount("/content/drive")
    PROJECT_DIR = "/content/drive/MyDrive/TrustLens"   # folder holding trustlens/, configs/, notebooks/
else:
    PROJECT_DIR = os.environ.get("TRUSTLENS_ROOT", os.path.abspath(".."))
os.environ["TRUSTLENS_ROOT"] = PROJECT_DIR
if SMOKE:
    os.environ["TRUSTLENS_SMOKE"] = "1"
os.environ.setdefault("TRUSTLENS_SMOKE", "0")
if PROJECT_DIR not in sys.path:
    sys.path.insert(0, PROJECT_DIR)
NEEDED = ["captum", "transformer_lens", "sae_lens", "mlflow"]
if IN_COLAB and any(importlib.util.find_spec(m) is None for m in NEEDED):
    subprocess.run([sys.executable, "-m", "pip", "install", "-q", "-r",
                    f"{PROJECT_DIR}/requirements-colab.txt"], check=True)

import torch, pandas as pd
from IPython.display import Markdown, Image, display
from trustlens.session import open_track, session_paths, ALL_TRACKS
from trustlens.evaluation import run_stages as R
from trustlens.reports import notebook_views as V
pd.set_option("display.width", 200, "display.max_columns", 30, "display.max_rows", 200)
print("device:", torch.cuda.get_device_name(0) if torch.cuda.is_available() else "CPU",
      "| smoke mode:", os.environ["TRUSTLENS_SMOKE"] == "1", "| results root:", session_paths().root)
'''


def md(s: str):
    return nbf.v4.new_markdown_cell(s.strip())


def code(s: str):
    return nbf.v4.new_code_cell(s.strip())


def notebook(name: str, title: str, intro: str, cells: list, gpu: bool = True) -> None:
    nb = nbf.v4.new_notebook()
    nb.metadata = {"kernelspec": {"name": "python3", "display_name": "Python 3"},
                   "language_info": {"name": "python"},
                   "accelerator": "GPU" if gpu else "None",
                   "colab": {"provenance": [], "gpuType": "T4" if gpu else ""}}
    header = (f"# {title}\n\n{intro.strip()}\n\n"
              "**Resuming:** every step writes checkpoints / cached outputs to Google Drive. If the runtime "
              "disconnects, reconnect, run the setup cell, then re-run the remaining cells; finished work "
              "is skipped and interrupted work continues from its last checkpoint.")
    nb.cells = [md(header), code(SETUP), code(f'NB = "{name}"'), *cells]
    OUT.mkdir(exist_ok=True)
    nbf.write(nb, OUT / f"{name}.ipynb")


def per_track_loop(body: str, tracks: str = "ALL_TRACKS") -> str:
    return f"TRACKS = {tracks}   # edit to run a subset\nfor name in TRACKS:\n" + "\n".join(
        "    " + line if line else "" for line in body.strip().splitlines())


def build() -> None:
    # ------------------------------------------------------------------ 00
    notebook("00_setup_environment_drive_and_tests", "00 · Setup: environment, Drive layout and test suite", """
Run once per project (and whenever the code changes). It installs the pinned extras, runs the test suite
(milestones **M1** scaffold/resume and **M2** metrics) and prints the resolved configuration of every track.

Before the first run: upload the `TrustLens` folder to `MyDrive/TrustLens` (so that
`MyDrive/TrustLens/trustlens/__init__.py` exists). Use a **T4 GPU** runtime for all later notebooks.
""", [
        code('''r = subprocess.run([sys.executable, "-m", "pip", "install", "-q", "pytest", "netcal"], capture_output=True, text=True)
r = subprocess.run([sys.executable, "-m", "pytest", "-q", f"{PROJECT_DIR}/tests"], capture_output=True, text=True,
                   cwd=PROJECT_DIR)
print(r.stdout[-3000:], r.stderr[-2000:])
from trustlens.utils.checkpointing import atomic_write_json
atomic_write_json({"passed": r.returncode == 0, "summary": r.stdout.strip().splitlines()[-1] if r.stdout else ""},
                  session_paths().results / "tests_status.json")
assert r.returncode == 0, "Tests failed - fix before running experiments"'''),
        md("Resolved configuration per track (edit `configs/track_*.yaml` to change anything)."),
        code('''rows = []
for name in ALL_TRACKS:
    S = open_track(name, notebook=NB, mlflow=False)
    c = S.cfg
    rows.append({"track": name, "seeds": c.seeds, "ensemble": c.ensemble_members, "epochs": c.training.epochs,
                 "batch": c.training.batch_size, "lr": c.training.lr, "feature_layers": c.signals.feature_layers,
                 "H1 primary": c.hypotheses.h1_shift_splits["primary"], "fingerprint": c.fingerprint()})
pd.DataFrame(rows)'''),
    ], gpu=False)

    # ------------------------------------------------------------------ stage1_01
    notebook("stage1_01_prepare_datasets_and_verify_shifts", "Stage 1 · 01 · Prepare datasets and verify the shifts", """
Downloads / builds every dataset once (to Drive) and checks that each shift is what the spec says:
* synthetic tabular / sequence and Colored MNIST: fraction of spurious-aligned samples follows the rho sweep;
* CIFAR-10-C: all 15 corruptions x 5 severities present (about 2.9 GB download, checksum-verified, resumable);
* CivilComments: identity rate, toxicity rate and phi(label, identity) of the subgroup split and the phi sweep.
""", [
        code(per_track_loop('''S = open_track(name, notebook=NB, mlflow=False)
print(f"== {name}: preparing ...")
S.track.prepare_data()''')),
        code('''from trustlens.data.verify import shift_summary
for name in TRACKS:
    S = open_track(name, notebook=NB, mlflow=False)
    display(Markdown(f"### {name} (seed 0)"))
    display(shift_summary(S.track, seed=0, max_lazy=6 if name == "cifar10_resnet18" else None))'''),
        md("Example inputs (images: ID test vs strongest shift)."),
        code('''import matplotlib.pyplot as plt, numpy as np
for name in [t for t in TRACKS if t in ("colored_mnist", "cifar10_resnet18")]:
    d = open_track(name, notebook=NB, mlflow=False).track.load_data(0)
    shifted = d.shifts[-1].load()
    fig, ax = plt.subplots(2, 8, figsize=(12, 3.4))
    for row, split in enumerate([d.test, shifted]):
        for j in range(8):
            img = split.inputs["x"][j].numpy().transpose(1, 2, 0)
            ax[row, j].imshow(img if img.dtype == np.uint8 else np.clip(img, 0, 1)); ax[row, j].axis("off")
            ax[row, j].set_title(f"y={int(split.y[j])}", fontsize=8)
    ax[0, 0].set_ylabel("ID"); fig.suptitle(f"{name}: ID test (top) vs {shifted.name} (bottom)"); plt.show()'''),
    ], gpu=False)

    # ------------------------------------------------------------------ training notebooks
    train_cells = lambda tracks: [  # noqa: E731
        md("Train every (seed, ensemble member). Set `training.max_steps_this_session` in the config to stop "
           "cleanly before a Colab limit; time-based checkpoints are written every few minutes anyway."),
        code(per_track_loop('''S = open_track(name, notebook=NB)
R.train_track(S.track, S.device)''', tracks)),
        code(per_track_loop('''display(Markdown(f"### {name}"))
display(V.training_summary(open_track(name, notebook=NB, mlflow=False).track))''', tracks)),
    ]
    notebook("stage1_02_train_synthetic_tabular_and_sequence_models",
             "Stage 1 · 02 · Train the synthetic-track models (MLP, tiny Transformer)", """
Trains 5 seeds x 3 ensemble members for the two synthetic tracks: an MLP on the tabular spurious-feature task
and a 2-layer TransformerLens model trained from scratch on the trigger-token sequence task. Fast (minutes).
""", train_cells('["synthetic_tabular", "synthetic_sequence"]'))
    notebook("stage1_03_train_colored_mnist_smallcnn_ensembles",
             "Stage 1 · 03 · Train Colored-MNIST small-CNN ensembles", """
5 seeds x 3 members of a small CNN on 10-class Colored MNIST (colour is a 95%-aligned shortcut in training).
""", train_cells('["colored_mnist"]'))
    notebook("stage1_04_train_cifar10_resnet18_ensembles", "Stage 1 · 04 · Train CIFAR-10 ResNet-18 ensembles", """
5 seeds x 3 members of ResNet-18 (CIFAR variant), SGD + Nesterov, cosine schedule, AMP, crop/flip augmentation.
This is the longest step (several hours on a T4; the exact time depends on the runtime). It is safe to
split across sessions: re-run the training cell after a disconnect and it resumes mid-epoch.
""", train_cells('["cifar10_resnet18"]'))
    notebook("stage1_05_finetune_gpt2_civilcomments", "Stage 1 · 05 · Fine-tune GPT-2 small on CivilComments", """
GPT-2 small (TransformerLens) with embeddings and blocks 0-7 frozen (so the pretrained SAEs at layers 4 and 8
stay valid) and a linear head on the last real token; 5 seeds on a 50k training subsample
(`data.train_subset`, set to `full` for all comments).
""", train_cells('["civilcomments_gpt2"]'))

    # ------------------------------------------------------------------ stage1_06
    notebook("stage1_06_confidence_and_robustness_audits_all_tracks",
             "Stage 1 · 06 · Confidence and robustness audits (all tracks)", """
For every seed: cache logits and internal features on val / ID test / every shifted split, fit temperature
scaling on val, fit the activation detectors (class-conditional Mahalanobis per layer, feature norm) on train
features, then compute the **confidence audit** (ECE, adaptive ECE, NLL, Brier; raw, temperature-scaled and
ensemble; error-detection AUROC / AURC per signal) and the **robustness audit** (accuracy drop per shift,
severity curves, worst-group accuracy, OOD AUROC). Milestones **M3** (shift is non-degenerate) and **M4**.
""", [
        code(per_track_loop('''S = open_track(name, notebook=NB)
R.run_stage1(S.track, S.ledger, S.device)''')),
        code(per_track_loop('''S = open_track(name, notebook=NB, mlflow=False)
from trustlens.evaluation.stage1_pipeline import available_splits
splits = [s for s in available_splits(S.track, S.track.seeds[0]) if s != "val"]
if len(splits) > 12:
    splits = ["test_id"] + [s for s in splits if s.endswith("_s3") or s.endswith("_s5")][:10]
display(Markdown(f"### {name}: mean over seeds"))
display(V.stage1_overview(S.ledger, splits))
display(V.agg_table(S.ledger, "milestones/M*"))''')),
    ])

    # ------------------------------------------------------------------ stage2
    notebook("stage2_01_xai_audit_integrated_gradients_feature_ablation",
             "Stage 2 · 01 · XAI audit: Integrated Gradients and feature ablation", """
Per explained sample: Integrated Gradients (Captum; LayerIG on the token embeddings for Transformers) and
feature ablation / occlusion over the same units (features, 4x4 patches, tokens). Faithfulness via
deletion / insertion curves against a random-order baseline, IG completeness gap, stability under small
input perturbations, IG-vs-ablation agreement, and (synthetic tracks) the share of attribution on the known
spurious feature. These per-sample quantities also become the *XAI* signal group for H1. Milestone **M5**.
Work is saved in chunks, so a disconnect loses at most one chunk.
""", [
        code(per_track_loop('''S = open_track(name, notebook=NB)
print(name, R.run_stage2_xai_audit(S.track, S.ledger, S.device))''')),
        code(per_track_loop('''S = open_track(name, notebook=NB, mlflow=False)
display(Markdown(f"### {name}"))
display(V.agg_table(S.ledger, "xai/*/deletion_auc/*"))
display(V.agg_table(S.ledger, "xai/*_mean"))
display(V.values(S.ledger, "milestones/M5/*"))''')),
    ])
    notebook("stage2_02_mechanistic_audit_tiny_transformer_patching",
             "Stage 2 · 02 · Mechanistic audit: activation patching on the tiny Transformer", """
On (clean, trigger-flipped) pairs, patch each attention head and MLP output from the clean run into the
flipped run and measure normalised logit-difference recovery. The component with the largest recovery is
the candidate *shortcut circuit*; milestone **M6** requires recovery >= 0.5 for it and < 0.5 on average for
matched components. Direct-logit-attribution signals of that component are cached for H1 / H2.
""", [
        code('''S = open_track("synthetic_sequence", notebook=NB)
print(R.run_stage2_mechanistic_audit(S.track, S.ledger, S.device))'''),
        code('''display(V.values(S.ledger, "seed*/mechanistic/identified_component"))
display(V.agg_table(S.ledger, "mechanistic/recovery_by_component/*", strip="mechanistic/recovery_by_component/"))
display(V.values(S.ledger, "milestones/M6/*"))'''),
    ])
    notebook("stage2_03_mechanistic_audit_gpt2_sae_and_identity_patching",
             "Stage 2 · 03 · Mechanistic audit: GPT-2 SAE features and identity-term patching", """
GPT-2 track: (1) pretrained SAELens residual-stream SAEs (`gpt2-small-res-jb`, layers 4 and 8, both in the
frozen part of the network) give per-sample signals: reconstruction error, L0 and the mass on rare features;
(2) activation patching on pairs that differ only in one identity term (e.g. " gay" -> " person") finds the
component most responsible for identity-driven score changes (exploratory). Needs internet for the SAE weights.
""", [
        code('''S = open_track("civilcomments_gpt2", notebook=NB)
print(R.run_stage2_mechanistic_audit(S.track, S.ledger, S.device))'''),
        code('''display(V.values(S.ledger, "seed*/mechanistic/identified_component"))
display(V.agg_table(S.ledger, "mechanistic/*recovery"))'''),
    ])

    # ------------------------------------------------------------------ stage3
    notebook("stage3_01_h1_error_detection_ablation_study", "Stage 3 · 01 · H1: error detection + ablation study", """
**H1** (pre-registered in `configs/hypotheses_preregistered.yaml`): on the shift-test split, a logistic
combiner of MSP + internal signals detects errors better than the best confidence-only baseline *and*
Mahalanobis-on-penultimate (Δ AUROC >= 0.02 with 95% bootstrap CI excluding 0, in >= 4/5 seeds).
Primary protocol: combiner fitted on ID validation data only; the cross-fitted protocol is an upper bound.
The ablation adds / removes each signal group (activation, XAI, mechanistic).
""", [
        code(per_track_loop('''S = open_track(name, notebook=NB)
print(name, R.run_h1(S.track, S.ledger))''')),
        code(per_track_loop('''S = open_track(name, notebook=NB, mlflow=False)
display(Markdown(f"### {name}"))
display(V.values(S.ledger, "hypotheses/H1/*decision*"))
display(V.agg_table(S.ledger, "hypotheses/H1/primary/fit_on_val/combo_auroc/*"))
display(V.agg_table(S.ledger, "hypotheses/H1/primary/*/vs_*/*"))''')),
    ], gpu=False)
    notebook("stage3_02_h2_shift_earliness", "Stage 3 · 02 · H2: does the internal shift statistic fire earlier than ECE?", """
**H2**: along each shift-severity family (rho sweep, CIFAR-10-C corruption, phi sweep), find the lowest
severity at which the batch-mean Mahalanobis statistic exceeds its ID bootstrap 95th percentile, and the
lowest severity at which the temperature-scaled ECE increase is significant. Earlier internal detection in
>= 4/5 seeds supports H2.
""", [
        code(per_track_loop('''S = open_track(name, notebook=NB)
print(name, R.run_h2(S.track, S.ledger, n_boot=300 if S.smoke else 2000))''')),
        code(per_track_loop('''S = open_track(name, notebook=NB, mlflow=False)
display(Markdown(f"### {name}"))
display(V.values(S.ledger, "hypotheses/H2/*"))''')),
    ], gpu=False)
    notebook("stage3_03_h3_causal_intervention", "Stage 3 · 03 · H3: causal intervention on the identified component", """
**H3** (synthetic sequence, pre-registered): mean-ablating the component identified in Stage 2 reduces
shift-test errors more than mean-ablating matched components (>= 4/5 seeds and one-sided paired t-test
p < 0.05). The GPT-2 identity-component analogue is run as an exploratory analysis.
""", [
        code(per_track_loop('''S = open_track(name, notebook=NB)
print(name, R.run_h3(S.track, S.ledger, S.device))''', '["synthetic_sequence", "civilcomments_gpt2"]')),
        code('''for name in TRACKS:
    S = open_track(name, notebook=NB, mlflow=False)
    display(Markdown(f"### {name}")); display(V.values(S.ledger, "hypotheses/H3/*"))'''),
    ])
    notebook("stage3_04_integrated_audit_reports_and_build_report",
             "Stage 3 · 04 · Integrated audit reports (D4) and build report", """
Integrated failure-case analysis (confident errors that internal evidence flags), then one Markdown + PNG
audit report per track under `reports/<track>/audit_report.md`, and `reports/build_report.md` with the
milestone and hypothesis status. Every number in a report is registered as a claim and re-checked
against the ledger by the claims verifier (milestone **M8**).
""", [
        code(per_track_loop('''S = open_track(name, notebook=NB)
R.run_failure_case_analysis(S.track, S.ledger)''')),
        code('''from trustlens.reports.audit_report import build_audit_report
from trustlens.reports.build_report import build_build_report
from trustlens.utils.checkpointing import read_json
results = {}
for name in TRACKS:
    S = open_track(name, notebook=NB)
    results[name] = build_audit_report(S.track, S.ledger, S.paths)
    print(name, "claims:", results[name]["n_claims"], "verifier pass:", results[name]["pass"])
tests = read_json(session_paths().results / "tests_status.json", default={}).get("passed")
b = build_build_report(session_paths(), tests_passed=tests, audit_results=results)
display(Markdown(open(b["report"]).read()))'''),
        code('''name = TRACKS[0]   # show one full report inline; all are in reports/<track>/
rd = session_paths().reports / name
text = open(rd / "audit_report.md").read()
display(Markdown(text.replace("](figures/", f"]({rd}/figures/")))
for png in sorted((rd / "figures").glob("*.png")):
    display(Markdown(f"**{png.name}**")); display(Image(filename=str(png)))'''),
    ], gpu=False)


if __name__ == "__main__":
    build()
    print("\n".join(sorted(p.name for p in OUT.glob("*.ipynb"))))
