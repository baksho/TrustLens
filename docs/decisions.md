# Design decisions and resolved open questions

Each entry records what was decided, why, and where it lives in the code. Entries marked
**(user)** were chosen by you during planning; the rest are my judgement calls, made so the
pipeline is complete and runnable, and you can override any of them in the configs.

## 0. How the proposal (.docx) and the dry-run spec (.md) map to the code

The proposal has **3 stages**. Its diagram shows **4 audits + an integrated report**. They are
not in conflict: the audits are the *components*, and the stages say *when* each is built and used.

| proposal stage | audits / deliverables | notebooks |
|---|---|---|
| Stage 1: baseline benchmarking (D1) | **Confidence audit** (ECE, adaptive ECE, NLL, Brier; temperature scaling; deep ensembles; error-detection AUROC / AURC), **Robustness audit** (shift accuracy, severity curves, subgroup / worst-group accuracy, OOD AUROC) | `stage1_01` … `stage1_06` |
| Stage 2: explanations + mechanisms (D2) | **XAI audit** (Integrated Gradients, feature ablation, faithfulness: deletion/insertion vs random, completeness, stability), **Mechanistic audit** (activation statistics, activation patching, mean ablation, direct logit attribution, SAE features on GPT-2) | `stage2_01` … `stage2_03` |
| Stage 3: hypothesis test + ablation (D3) | H1 (detection, with ablation over signal groups), H2 (earliness), H3 (causal) | `stage3_01` … `stage3_03` |
| integrated report (D4) | per-track audit report (Markdown + PNG) with integrated failure-case analysis, build report, claims verifier | `stage3_04` |

D5 (paper) depends on the results and is not code.

## 1. Spec open questions (section 12) and how they are resolved

| Q | spec default | resolution |
|---|---|---|
| Q1: one shared task for both tracks? | H1–H3 on the synthetic sequence task; CIFAR only for Stage 1 + an H1 replication | **(user) Full on both tracks.** H1 and H2 run on every track (synthetic tabular, synthetic sequence, Colored MNIST, CIFAR-10/-C, CivilComments/GPT-2). H3 (causal) runs pre-registered on the synthetic sequence Transformer, where the shortcut is known, and as an exploratory analysis on GPT-2. CNN tracks use activation statistics (per-layer Mahalanobis, feature norm) as their "internal" signals; patching applies only to the Transformers. |
| Q2: is +0.02 AUROC the right threshold? | yes, plus beating Mahalanobis | **(user) Δ ≥ +0.02 with the 95% CI excluding 0 in ≥ 4/5 seeds**, against **both** the best confidence baseline and Mahalanobis-on-penultimate (`configs/hypotheses_preregistered.yaml`, enforced by `tests/test_preregistration.py`). |
| Q3: CIFAR-10-C download? | download once, keep 5 corruptions | **(user) All 15 corruptions × 5 severities.** The 2.9 GB tar is downloaded once to `/content` (resumable with HTTP Range, MD5-checked), and only the `.npy` files are extracted to Drive. |
| Q4: Hydra or YAML + argparse? | plain YAML | **Plain YAML** with `inherits:` and override files (`trustlens/utils/config.py`). Hydra would add little for notebook-driven runs. **(user) Tracking: YAML + JSON ledger + MLflow.** MLflow mirrors only the `agg/`, `hypotheses/` and `milestones/` keys; the JSON ledger is the source of truth. |
| Q5: WILDS? | defer | **(user) CivilComments, used directly rather than through the `wilds` package.** It is downloaded from the same archive the WILDS loader uses and read with pandas. This avoids the package's pinned dependencies, which clash with current Colab versions. Shift = (a) the official identity-subgroup split, plus (b) a phi-controlled resample in which the label–identity correlation is swept from its training value to its negative. |

## 2. Models and training

* **(user)** CIFAR: ResNet-18 (CIFAR stem), 5 seeds × 3-member deep ensembles, 30 epochs, SGD + Nesterov 0.1, cosine with 2% warm-up, wd 5e-4, AMP, crop + flip.
* **(user)** GPT-2 small + CivilComments, 5 seeds, 50k training subsample (`data.train_subset: full` uses everything).
* GPT-2: embeddings and blocks 0–7 frozen; blocks 8–11 and a linear head on the last real token are trained. Reason: the pretrained SAEs (`gpt2-small-res-jb`, layers 4 and 8) are only valid on activations of the *pretrained* network, so the layers they read must stay frozen. This also cuts memory and time on a T4.
* GPT-2 ensemble: 1 member per seed by default (`ensemble_members: 1`), for budget. The deep-ensemble baseline is therefore missing on that track, and the report says so. Set it to 3 if you have the time.
* Synthetic sequence Transformer: 2 layers, d_model 64, 4 heads, trained from scratch (spec: 1–2 layers, d ≤ 128).
* Colored MNIST (my choice for the synthetic *image* task): 10 classes; a colour per class is aligned with the label with probability ρ; 10% label noise makes colour (95.5% predictive) a better feature than shape (90%), so the network prefers the shortcut.
* Trainer: per-step deterministic seeding of the data order, augmentation and dropout. Atomic checkpoints every 5 minutes and at each epoch end, plus an optional `max_steps_this_session`. **Kill-and-resume gives bit-identical weights on CPU** (`tests/test_infrastructure.py::test_exact_resume_equals_uninterrupted`). On GPU, cuDNN nondeterminism can still cause tiny differences unless `training.deterministic: true`.

## 3. Data and shift definitions

* ρ (label–spurious correlation): binary tasks use alignment probability p = (1+ρ)/2; K-class tasks use p = ρ + (1−ρ)/K. Training ρ = 0.95; shift sweep ρ ∈ {0.8, 0.6, 0.5, 0.4, 0.2, 0.0}, read as severities 1–6. The spec's two shift points (ρ = 0.5 and ρ = 0) are the H1 secondary and primary splits.
* Synthetic label noise (0.1) makes the shortcut more predictive than the causal rule, so models really use it. Verified on CPU: tabular ID 0.975 → ρ=0 0.595; sequence ID 0.963 → ρ=0 0.549 (both pass M3).
* Colored MNIST test: half is ID, half is used for the shift sweep (no overlap).
* CivilComments: label = toxicity ≥ 0.5; 8 identity variables plus `identity_any`. ID test is a fixed half of the official test split; the other half is the pool for the shift splits. The phi sweep resamples the pool to multipliers {1, 0.5, 0, −0.5, −1} of the training phi.
* Nothing is tuned on any test split. Temperatures, activation detectors and the primary H1 combiner are all fitted on train/val.

## 4. Metrics and signals

* All error-detection signals are oriented so that **higher = more likely an error**. MSP is computed as −max log p (not 1 − max p), so float saturation cannot create ties.
* ECE: 15 equal-width bins, L1; adaptive ECE (equal mass) is reported alongside. Brier is the multi-class sum.
* AURC = mean selective risk over coverages k/n. This replaced the trapezoid rule in the spec, because `np.trapz` was removed in NumPy 2.5 and the Geifman et al. definition is the mean.
* Temperature search is bounded to [0.05, 20] with an `at_bound` flag, which is also set when the NLL is flat (perfectly separated logits). For binary tasks TS cannot change the ranking, so `ts_msp` and `msp` have identical AUROC; this is a property, not a bug (test included).
* Mahalanobis: class-conditional, tied Ledoit–Wolf covariance, minimum over classes, fitted on ≤ 50k training features. It is computed per feature layer. `maha_penultimate` is the spec's critical baseline; the other layers form the *activation* group.
* XAI per-sample signals: IG attribution entropy, top-unit mass, instability under small perturbations, completeness gap, maximum single-unit ablation drop, and IG-vs-ablation rank disagreement.
* Mechanistic per-sample signals: direct logit attribution of the identified component (spurious-direction DLA, its share, its output norm). On GPT-2 they also include SAE reconstruction error, L0 and rare-feature mass at layers 4 and 8.

## 5. Hypotheses: protocol details

* **H1 combiner.** The primary protocol fits the logistic regression on ID **val** and applies it to the shift test. Nothing is fitted on the shift test, so this is the honest deployment setting. The secondary protocol is 5-fold cross-fitting on the shift test, an optimistic upper bound. Only the primary protocol on the primary split is the pre-registered decision.
* **Best confidence baseline** is picked per seed by its AUROC *on the test split*. This favours the baseline, which makes H1 harder to support (conservative).
* **H2.** The internal statistic is the batch mean of `maha_penultimate` over the whole shifted split, compared with the 95th percentile of same-size bootstrap means on ID test. The ECE side is a one-sided bootstrap test that TS-ECE(shift) > TS-ECE(ID) at α = 0.05. "Earlier" = lower first-crossing severity. A seed counts as earlier if it is earlier in more families than it is later. Caveat: the internal statistic needs no labels while the ECE test does, so the two have different power. That is inherent to the question the proposal asks, and the report says so.
* **H3.** Mean-ablate the component identified by patching (per-position mean over ID val) and measure the reduction in shift-test error rate. Compare with the mean reduction when ablating each matched component of the same kind. Support needs ≥ 4/5 seeds and a one-sided paired t-test p < 0.05.
* **M5:** one-sided paired t-test across seeds that random-order deletion AUC > IG deletion AUC (p < 0.05), and a median completeness gap < 0.05.
* **M6:** the identified component recovers ≥ 0.5 of the clean–corrupt logit-difference gap and matched components do not on average.
* **Faithfulness gate (spec risk 3).** XAI and mechanistic signals always enter H1 as *predictive features*. If M5 (or M6) fails on a track, the report says that those signals cannot be read as faithful explanations. Their predictive value is still measured, but nothing is claimed about *why* they work.

## 6. Engineering

* Everything resumable: training (mid-epoch), Stage-1 outputs (one cached file per split), XAI (chunked), patching, H1/H3 per-seed results (cached JSON), reports (rebuilt from the ledger).
* The MLflow file store lives at `<root>/mlruns`, not under `artifacts/`. MLflow 3.18's file store fails to find runs when the path contains a directory named `artifacts` (found in testing). Writing JSON never fails on NaN/inf/NumPy types.
* Not used, with reasons: RobustBench (its CIFAR-10-C loader would duplicate our checksum-verified download), the `wilds` package (dependency pins; see Q5), Hydra (Q4). `netcal` is used only in tests, as a reference implementation.
* The forge "build report" is implemented as `reports/build_report.md`: milestones, hypothesis decisions and claims-verifier status per track.
* TransformerLens is pinned to 3.9.0, because 4.x removed `HookedTransformer`; sae-lens 6.56.5 requires transformer-lens < 5.
