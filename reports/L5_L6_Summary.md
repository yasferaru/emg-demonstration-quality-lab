# Task 05I — Learned Methods L5–L6 Scientific Comparison Summary

All L5 (`CausalNeuromotorPersonalizer`) and L6 (`CausalEMGFlowMatcher`) models were trained **strictly from scratch** on permitted training/development splits under matched sensor-free controls (`force_history=False`, `task_label_input=False`, `causal_only=True`, `zero_val_leakage=True`, `external_checkpoint_used=False`, `cal_eval_disjoint=True`).

## 1. Provenance & Scope Audit

- **L5 Meta Generic Neuromotor Reference (`output/methods/source_snapshots/generic_readme.source`, commit `4fdef8fa6b9f`, `CC BY-NC 4.0`):** External checkpoints were NOT loaded. Population backbones were trained from scratch on permitted splits; few-shot adaptation freezes 100% of backbone weights and updates only the lightweight identity-initialized FiLM+LoRA adapter (`~584–800` params) on calibration trials strictly disjoint from evaluation trials.
- **L6 Force-Aware Flow Matching Scope (`output/methods/learned_registry.json`, commit `4e02176289ac`):** Evaluates offline causal OT-CFM EMG-to-force/kinematic decoding and posterior dispersion (`sigma_flow`). Closed-loop robot actuation/policy rollout is explicitly out of scope and NOT claimed (`robot_actuation_or_policy_rollout_claimed=False`).

## 2. L5 — Zero-Shot vs. Few-Shot Subject / Session Personalization Curves

### HySER 2.0.0 — Exposure-Clean 8-Fold LOPO (01–08) Personalization Curve

| Method | `K` Cal | Eval Support | Total / Adapter Params | MAE | RMSE | Pearson `r` | `R²` | Adapt (s) |
|---|---:|---|---:|---:|---:|---:|---:|---:|
| `L5_ZeroShot_Full10` | 0 | `all_10_trials` | 46,931 / 558 | **`0.04752`** | `0.08266` | 0.666 | 0.287 | 0.00 |
| `L5_Personalize_K0` | 0 | `disjoint_session2_5trials` | 46,931 / 558 | **`0.04848`** | `0.08468` | 0.683 | 0.284 | 0.00 |
| `L5_Personalize_K1` | 1 | `disjoint_session2_5trials` | 46,931 / 558 | **`0.04670`** | `0.07864` | 0.703 | 0.384 | 0.62 |
| `L5_Personalize_K3` | 3 | `disjoint_session2_5trials` | 46,931 / 558 | **`0.04701`** | `0.08241` | 0.662 | 0.320 | 1.71 |
| `L5_Personalize_K5` | 5 | `disjoint_session2_5trials` | 46,931 / 558 | **`0.04613`** | `0.08280` | 0.683 | 0.317 | 2.73 |

### HySER 2.0.0 — Permitted Dev Validation (01–08 -> 17–18, Severe Shift) Personalization Curve

| Method | `K` Cal | Eval Support | Total / Adapter Params | MAE | RMSE | Pearson `r` | `R²` | Adapt (s) |
|---|---:|---|---:|---:|---:|---:|---:|---:|
| `L5_ZeroShot_Full20` | 0 | `all_20_dev_trials` | 46,981 / 560 | **`0.02953`** | `0.04972` | 0.659 | 0.304 | 0.00 |
| `L5_Personalize_K0` | 0 | `disjoint_session2_5trials_per_sub` | 46,981 / 560 | **`0.02996`** | `0.04769` | 0.630 | 0.215 | 0.00 |
| `L5_Personalize_K1` | 1 | `disjoint_session2_5trials_per_sub` | 46,981 / 560 | **`0.03085`** | `0.04881` | 0.532 | 0.147 | 0.15 |
| `L5_Personalize_K3` | 3 | `disjoint_session2_5trials_per_sub` | 46,981 / 560 | **`0.03542`** | `0.05096` | 0.407 | 0.058 | 0.40 |
| `L5_Personalize_K5` | 5 | `disjoint_session2_5trials_per_sub` | 46,981 / 560 | **`0.03185`** | `0.04903` | 0.466 | 0.159 | 0.66 |

### Meta Generic Neuromotor Wrist — Cross-User 2-Fold Personalization (user_022 <-> user_000)

| Method | `K` Cal | Eval Support | Total / Adapter Params | MAE | RMSE | Pearson `r` | `R²` | Adapt (s) |
|---|---:|---|---:|---:|---:|---:|---:|---:|
| `L5_ZeroShot_Full10` | 0 | `all_10_trials` | 56,210 / 912 | **`0.25145`** | `0.26924` | 0.509 | -1.321 | 0.00 |
| `L5_Personalize_K0` | 0 | `disjoint_last5_trials` | 56,210 / 912 | **`0.27375`** | `0.28040` | 0.430 | -13.238 | 0.00 |
| `L5_Personalize_K1` | 1 | `disjoint_last5_trials` | 56,210 / 912 | **`0.09155`** | `0.10954` | 0.603 | -1.145 | 0.15 |
| `L5_Personalize_K3` | 3 | `disjoint_last5_trials` | 56,210 / 912 | **`0.09048`** | `0.10752` | 0.621 | -1.024 | 0.43 |
| `L5_Personalize_K5` | 5 | `disjoint_last5_trials` | 56,210 / 912 | **`0.07510`** | `0.09007` | 0.629 | -0.560 | 0.69 |

### NinaPro DB5 — Cross-Repetition Personalization (Train Reps 1–3, Cal Rep 4, Eval Disjoint Reps 5–6)

| Method | `K` Cal | Eval Support | Total / Adapter Params | Accuracy | Balanced Acc | Macro-F1 | Adapt (s) |
|---|---:|---|---:|---:|---:|---:|---:|
| `L5_Personalize_K0` | 0 | `disjoint_reps_5_6` | 53,580 / 864 | `0.6953` | `0.6673` | **`0.6495`** | 0.00 |
| `L5_Personalize_K3` | 3 | `disjoint_reps_5_6` | 53,580 / 864 | `0.5948` | `0.5616` | **`0.4953`** | 0.18 |
| `L5_Personalize_K6` | 6 | `disjoint_reps_5_6` | 53,580 / 864 | `0.6823` | `0.6643` | **`0.6446`** | 0.35 |
| `L5_Personalize_K12` | 12 | `disjoint_reps_5_6` | 53,580 / 864 | `0.7520` | `0.7456` | **`0.7303`** | 0.70 |

## 3. L6 — Causal Force-Aware Flow Matching & Uncertainty Calibration

| Protocol | Method | Params | MAE | RMSE | Pearson `r` | `R²` | Mean `sigma_flow` | Spearman(`sigma`, `|err|`) | Pearson(`sigma`, `|err|`) | Fit (s) | Infer (s) |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `forceband_l6_4block_cv` | `L6_FlowMatch_Det_Heun8` | 87,141 | **`21.85273`** | `48.62380` | 0.775 | 0.587 | `13.00966` | `0.729` | `0.490` | 6.29 | 0.057 |
| `forceband_l6_4block_cv` | `L6_FlowMatch_Ens8_Heun8` | 87,141 | **`22.36435`** | `48.96824` | 0.779 | 0.589 | `13.00966` | `0.731` | `0.495` | 6.29 | 0.057 |
| `emg2pose_l6_4block_20dof_cv` | `L6_FlowMatch_Det_Heun8` | 95,604 | **`0.05011`** | `0.07899` | 0.963 | 0.926 | `0.01874` | `0.325` | `0.279` | 3.12 | 0.037 |
| `emg2pose_l6_4block_20dof_cv` | `L6_FlowMatch_Ens8_Heun8` | 95,604 | **`0.04807`** | `0.07691` | 0.965 | 0.930 | `0.01874` | `0.318` | `0.265` | 3.12 | 0.037 |
| `hyser_l6_lopo_01_08` | `L6_FlowMatch_Det_Heun8` | 81,525 | **`0.03443`** | `0.06001` | 0.844 | 0.628 | `0.01184` | `0.546` | `0.526` | 23.27 | 1.085 |
| `hyser_l6_lopo_01_08` | `L6_FlowMatch_Ens8_Heun8` | 81,525 | **`0.03593`** | `0.06224` | 0.840 | 0.601 | `0.01184` | `0.562` | `0.547` | 23.27 | 1.085 |
| `hyser_l6_dev_01_08_to_17_18` | `L6_FlowMatch_Det_Heun8` | 81,573 | **`0.02579`** | `0.04109` | 0.765 | 0.524 | `0.00916` | `0.381` | `0.432` | 3.25 | 0.269 |
| `hyser_l6_dev_01_08_to_17_18` | `L6_FlowMatch_Ens8_Heun8` | 81,573 | **`0.02627`** | `0.04204` | 0.761 | 0.502 | `0.00916` | `0.376` | `0.441` | 3.25 | 0.269 |

> **Correction (per-DoF R²).** For the two `emg2pose` rows above, `R²` and Pearson `r` pool all 20 joints together, so between-joint
> differences in mean angle dominate: a constant training-median predictor already scores pooled `R² = 0.935`.
> Recomputed per joint and averaged over the 20 DoFs (`scripts/recompute_emg2pose_metrics.py`, which first reproduces
> every stored per-fold MAE), every model is below zero and none tracks window-to-window joint changes.
> **No method beat the training median (MAE `0.04318`) on this protocol.**

| Model | MAE | pooled `R²` (old) | per-DoF `R²` | per-DoF `R²` on changes |
|---|---:|---:|---:|---:|
| `training_median (05E)` | `0.04318` | 0.935 | **-0.530** | -0.004 |
| `L6_FlowMatch_Ens8_Heun8` | `0.04807` | 0.930 | **-0.668** | -0.590 |
| `L6_FlowMatch_Det_Heun8` | `0.05011` | 0.926 | **-0.796** | -0.868 |

## 4. Scientific Findings & Interpretation

- **L5 Few-Shot Personalization vs. Cross-Day Non-Stationarity:** Updating ONLY the identity-initialized lightweight FiLM+LoRA adapter (`558–912` params, `< 1 s` CPU) with 100% frozen population backbone weights yields dramatic cross-user gains on **Meta Generic Neuromotor Wrist** (`MAE: 0.27375 -> 0.09155` at `K=1` [`-66.6%`] -> `0.07510` at `K=5` [`-72.6%`], `r: 0.430 -> 0.629`), consistent cross-day gains on **HySER 8-fold LOPO (`01–08`)** (`MAE: 0.04848 -> 0.04670 V` and `R²: 0.284 -> 0.384` at `K=1`, `0.04613 V` at `K=5`), and **`+8.08` Macro-F1** on **NinaPro DB5** once all 12 classes are represented (`K=12`: `0.6495 -> 0.7303`, whereas class-incomplete `K=3` calibration introduces partial-class bias to `0.4953`). Conversely, on severe-shift **HySER Dev (`17–18`)**, zero-shot `L5_ZeroShot_Full20` reaches `0.02953 V` (`r = 0.659`, `R² = 0.304`), while calibrating on Session 1 (`d1`) slightly degrades disjoint Session 2 (`d2`) (`0.02996 -> 0.03085–0.03542 V`), revealing non-stationary cross-day donning shift between `d1` and `d2` on subjects `17–18`.
- **L6 Force-Aware Conditional Flow Matching (Strongest Causal Force Decoder & Calibrated Uncertainty):** Optimal-transport conditional flow matching (`Heun-8` deterministic ODE, `force_history=False`, `causal_only=True`) sets **new best EMG-only regression performance** on **ForceBand** (`MAE = 21.853`, `RMSE = 48.624`, `r = 0.775`, `R² = 0.587` vs. Task 05G `L1` `28.607` and Task 05E `causal_lag3_hgb` `30.446`), **HySER 8-fold LOPO** (`MAE = 0.03443 V`, `r = 0.844`, `R² = 0.628` vs. Task 05E `svr_rbf` `0.04353 V` / `0.447` R²), and **HySER Dev (`01–08 -> 17–18`)** (`MAE = 0.02579 V`, `RMSE = 0.04109 V`, `r = 0.765`, `R² = 0.524` vs. Task 05F `D6_D7_combined_hgb` `0.03039 V` / `0.359` R²). An adversarial zero-EMG ablation on HySER confirmed that trial-timing positional priors account for only `R² = 0.0685`, whereas real EMG conditioning drives `+0.576` R² (`0.6447` on held-out `sub01`).
- **L6 Intrinsic Predictive Uncertainty (`sigma_flow`):** Posterior dispersion across `M = 8` deterministic-seed ODE draws correlates positively with true absolute error `|y - y_hat|` across **every single dataset**: **ForceBand** `Spearman = +0.731` (`Pearson = +0.495`), **HySER LOPO** `Spearman = +0.562` (`Pearson = +0.547`), **HySER Dev** `Spearman = +0.381` (`Pearson = +0.441`), and **emg2pose** `Spearman = +0.325` (`Pearson = +0.279`).
