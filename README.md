# TrustLens

**Auditing model confidence, internal mechanisms and reliability under distribution shift.**

TrustLens is a modular audit framework with four audits (confidence, robustness, XAI, mechanistic) and an
integrated per-model report. It uses them to test one pre-registered question: *under distribution shift,
do internal-representation, explanation or causal signals detect unreliable predictions better or earlier
than confidence alone?* A null result is a valid outcome.

**Key objectives**

- Build four independent, reusable audits of a trained model: **confidence** (calibration, error detection), **robustness** (behaviour under shift), **XAI** (attribution faithfulness and stability) and **mechanistic** (activation patching, ablation, SAE features).
- Test three hypotheses fixed in advance (`configs/hypotheses_preregistered.yaml`): **H1** internal signals detect errors better than confidence and Mahalanobis alone, **H2** they react to shift earlier than calibration error does, **H3** ablating the identified component causally reduces errors.
- Compare against strong, honest baselines (temperature scaling, deep ensembles, max-softmax, Mahalanobis); nothing is tuned on shifted test data.
- Cover tabular, sequence, image and text models, with planted shortcuts where the ground truth is known and real benchmarks (CIFAR-10-C, CivilComments) where it is not.
- Make every run resumable (checkpoints on Google Drive), reproducible (seeded, config-fingerprinted) and checkable (every number in a report is verified against the results ledger).
- Report null and negative results as faithfully as positive ones.

```
          ┌──────────────── Stage 1 ────────────────┐ ┌──────────── Stage 2 ────────────┐
model ──► │ Confidence audit │ Robustness audit      │ │ XAI audit │ Mechanistic audit   │ ──► Stage 3: H1 H2 H3 ──► audit report
          └──────────────────────────────────────────┘ └──────────────────────────────────┘     (+ ablation)          (Markdown + PNG)
```

## Tracks (dataset × shift × model)

| track | data / shift | model | internal signals | H3 |
|---|---|---|---|---|
| `synthetic_tabular` | Gaussian task with a known spurious feature, ρ_train = 0.95, ρ sweep 0.8 → 0 | MLP | Mahalanobis per layer, feature norm, IG/ablation | – |
| `synthetic_sequence` | trigger-token shortcut, ρ sweep | 2-layer Transformer (TransformerLens, from scratch) | + patching-identified component DLA | pre-registered |
| `colored_mnist` | 10-class Colored MNIST, ρ sweep | small CNN | Mahalanobis per conv layer, IG/ablation | – |
| `cifar10_resnet18` | CIFAR-10 → CIFAR-10-C (15 corruptions × 5 severities) | ResNet-18, 3-member ensembles | Mahalanobis per stage, IG/occlusion | – |
| `civilcomments_gpt2` | CivilComments: identity subgroup split + phi(label, identity) sweep | GPT-2 small (blocks 0–7 frozen) | + SAE features (layers 4, 8), identity patching | exploratory |

All tracks: 5 seeds; numbers are reported as mean ± sd over seeds.

## Run it on Google Colab

1. Upload this whole folder to Google Drive as **`MyDrive/TrustLens`**, so that `MyDrive/TrustLens/trustlens/__init__.py` exists.
2. Open the notebooks from `MyDrive/TrustLens/notebooks/` in Colab, choose **Runtime → Change runtime type → T4 GPU**, and run them **in this order**:

| # | notebook | what it does | GPU |
|---|---|---|---|
| 0 | `00_setup_environment_drive_and_tests` | installs pinned extras, runs the test suite (M1, M2), shows configs | no |
| 1 | `stage1_01_prepare_datasets_and_verify_shifts` | downloads MNIST, CIFAR-10, CIFAR-10-C (2.9 GB), CivilComments; checks every shift | no |
| 2 | `stage1_02_train_synthetic_tabular_and_sequence_models` | MLP + tiny Transformer, 5 seeds × 3 members | yes |
| 3 | `stage1_03_train_colored_mnist_smallcnn_ensembles` | small CNN ensembles | yes |
| 4 | `stage1_04_train_cifar10_resnet18_ensembles` | ResNet-18 ensembles (the longest step) | yes |
| 5 | `stage1_05_finetune_gpt2_civilcomments` | GPT-2 fine-tuning | yes |
| 6 | `stage1_06_confidence_and_robustness_audits_all_tracks` | Stage-1 audits, M3, M4 | yes |
| 7 | `stage2_01_xai_audit_integrated_gradients_feature_ablation` | XAI audit + faithfulness, M5 | yes |
| 8 | `stage2_02_mechanistic_audit_tiny_transformer_patching` | patching + DLA on the tiny Transformer, M6 | yes |
| 9 | `stage2_03_mechanistic_audit_gpt2_sae_and_identity_patching` | SAE features + identity patching on GPT-2 | yes |
| 10 | `stage3_01_h1_error_detection_ablation_study` | H1 + ablation | no |
| 11 | `stage3_02_h2_shift_earliness` | H2 | no |
| 12 | `stage3_03_h3_causal_intervention` | H3 | yes |
| 13 | `stage3_04_integrated_audit_reports_and_build_report` | audit reports, build report, claims verifier (M8) | no |

Notebooks 2–5 are independent of each other, and each later notebook has a `TRACKS = [...]` line, so you
can work one track at a time (e.g. run all synthetic notebooks first while CIFAR trains).

**Resuming.** All state lives on Drive. After a disconnect, reconnect, run the setup cell and re-run the
remaining cells. Training resumes mid-epoch from the last checkpoint (written every 5 minutes and at each epoch
end), and every analysis step skips finished work. For a fixed session budget, set
`training.max_steps_this_session` in the track config.

**Smoke mode.** Set `SMOKE = True` in a notebook's setup cell, or `TRUSTLENS_SMOKE=1`, for tiny CPU configs
(`configs/smoke/`). They write to `smoke_run/` and only check that the code runs. All 14 notebooks were run
this way on CPU before delivery.

## Outputs

```
TrustLens/
├── artifacts/                     (created on first run)
│   ├── data/                      datasets (CIFAR-10-C .npy, CivilComments csv, token caches)
│   ├── checkpoints/<track>/seed<s>/member<m>/   train_state.pt (resumable), final_model.pt
│   ├── outputs/<track>/seed<s>/   stage1/ (logits, signals per split), stage2_xai/, stage2_mech/, stage3/
│   └── results/ledger/<track>.json   every number, with notebook + config fingerprint + time
├── mlruns/                        MLflow mirror of aggregate metrics, hypotheses, milestones
└── reports/<track>/audit_report.md (+ figures/, claims.json) and reports/build_report.md
```

## Code layout

```
configs/        base.yaml, track_*.yaml, hypotheses_preregistered.yaml, smoke/
trustlens/
  utils/        config (YAML + inheritance), paths, seeding, atomic checkpointing, ledger (+ MLflow mirror)
  data/         synthetic_tabular, synthetic_sequence, colored_mnist, cifar10 (+ -C), civilcomments, download, verify
  models/       MLP, SmallCNN, ResNet18CIFAR, TinyTransformerClassifier, GPT2Classifier
  training/     resumable trainer, augmentation
  calibration/  ECE / adaptive ECE / NLL / Brier, temperature scaling
  uncertainty/  ensembles, Mahalanobis, selective prediction (AUROC, AURC, risk-coverage)
  robustness/   subgroup and shift metrics
  explainability/ IG, feature ablation, faithfulness, stability
  mechanistic/  activation cache, patching / mean ablation, DLA, SAE features
  evaluation/   stage pipelines, signals, statistics, combiner, hypotheses, run_stages (notebook entry points)
  reports/      plots, claims verifier, audit report, build report, notebook views
  tracks/       one class per track (data + model + config glue)
  session.py    open_track(): config + paths + ledger + device in one call
notebooks/      generated by scripts/make_notebooks.py
scripts/        make_notebooks.py, execute_notebooks.py (headless run), run_track_pipeline.py (CLI)
tests/          pytest suite
docs/           decisions.md (design choices, spec open questions resolved)
```

## Local use

```bash
pip install -e ".[xai,mech,track,test]"
pytest -q
TRUSTLENS_SMOKE=1 python scripts/run_track_pipeline.py synthetic_tabular   # whole pipeline, CPU, ~1 min
```

See `docs/decisions.md` for every design choice and how the spec's open questions were resolved.

## Status: work in progress

The code, tests and notebooks are complete and have been smoke-tested on CPU with tiny settings and stand-in
data. **The full experiments have not been run yet, so this repository contains no scientific results.**

- [x] Four audits implemented (confidence, robustness, XAI, mechanistic) plus integrated per-model report
- [x] Five tracks implemented (synthetic tabular, synthetic sequence, Colored MNIST, CIFAR-10/-C, CivilComments + GPT-2)
- [x] Hypotheses H1-H3 and decision rules pre-registered and enforced by a test
- [x] Resumable training and analysis (bit-exact kill-and-resume verified on CPU)
- [x] 14 Colab notebooks, generated from `scripts/make_notebooks.py`
- [x] Test suite (17 tests: metrics vs reference implementations, resume, config, pre-registration)
- [x] All 14 notebooks executed end to end in CPU smoke mode; claims verifier passes on all five reports
- [ ] Verify real downloads and pinned package versions on Colab (CIFAR-10-C, CivilComments, GPT-2, SAEs)
- [ ] Run all notebooks on a Colab T4 with the full configs (5 seeds) and keep the output cells
- [ ] Inspect the results: M3-M6 milestones, H1-H3 decisions, per-track audit reports
- [ ] Optional: 3-member ensembles for the GPT-2 track (`ensemble_members: 3`)
- [ ] Literature check: are the findings novel and strong enough for a paper?
- [ ] If yes: write up the results; if not: document them as a negative / null result
- [ ] Publish executed notebooks and reports

## License

Released under the [MIT License](LICENSE).
