# Task 05G — Learned Methods L1–L2 Scientific Comparison Summary

All L1 and L2 neural sequence models were trained **strictly from scratch** inside permitted training folds under matched sensor-free input privileges (`force_history=False`, `task_label_input=False`, `causal_only=True`, `zero_val_leakage=True`, `external_checkpoint_used=False`). No HySER confirmation arrays (`19–20`) or protected `Future_Evaluation_Reserve_Manifest.json` cohorts were touched.

## 1. Checkpoint Provenance & Reference Architecture Audit

- **ForceBand EMG2Force Reference (`output/benchmark/forceband_continuation/source/emg2force`, commit `4e02176289ac`):** Local checkpoint `emg2force.ckpt` (`29,007,773` params, SHA-256 `f528b3fb72ee7ea3...`) was audited and **NOT loaded** because (a) ForceBand recordings are described as its pretraining corpus with unverified membership, (b) `SpectroDINOEncoder` uses non-causal `center=True` reflection STFT, whole-window standardization, and bidirectional ViT attention, (c) `BasicTransformer` uses unmasked bidirectional self-attention, and (d) it uses unmatched 10-channel IMU + `use_prev_force` target-history inputs.
- **emg2pose Reference (`output/methods/source_snapshots/emg2pose_pose_modules.source`, commit `5f6f62b1a0a0`):** No local pre-trained checkpoint exists in the workspace. Reference `right_context` lookahead and `provide_initial_pos` ground-truth state anchoring were removed in Task 05G L2a/L2b.
- **Execution Environment:** PyTorch `2.15.0`, benchmark device = `cpu` (6 CPU threads; Apple Silicon MPS available = `True`, MPS L1 ForceBand block smoke latency = `1.152 ms`). CPU execution was selected for exact bit-level deterministic reproducibility.

## 2. Permitted Benchmark Comparisons vs. Task 05E / Task 05F Baselines

### ForceBand — Permitted Training 4-Block CV (Raw 1000 Hz, 8-ch EMG -> 5-Finger Force)

| Method | Source / Family | Params | Epochs | MAE | RMSE | Pearson `r` | `R²` | Fit (s) | Infer (s) |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|
| `L1_CausalSpectrogramTransformer` | Task 05G (`L1_spectrogram_transformer`) | 44,933 | 18.0 | **`28.60745`** | `58.72700` | 0.713 | 0.379 | 6.33 | 0.005 |
| `causal_lag3_hist_gradient_boosting (D1-D4)` | Task 05E baseline | — | — | **`30.44605`** | `65.39252` | 0.762 | 0.561 | 1.89 | — |
| `D1_D4_D6_D7_fused_hgb` | Task 05F baseline | — | — | **`38.71647`** | `74.62716` | 0.729 | 0.420 | 2.93 | — |
| `ridge_inner_cv (D1-D4)` | Task 05E baseline | — | — | **`39.79113`** | `71.56268` | 0.717 | 0.349 | 0.08 | — |
| `L2a_CausalEMGTCN` | Task 05G (`L2a_causal_tcn`) | 116,357 | 22.5 | **`43.17671`** | `85.39991` | 0.659 | 0.306 | 14.71 | 0.008 |
| `L2b_CausalEMG_GRU` | Task 05G (`L2b_causal_rnn`) | 90,485 | 21.8 | **`44.17222`** | `85.10017` | 0.649 | 0.345 | 16.34 | 0.012 |
| `L2b_CausalEMG_LSTM` | Task 05G (`L2b_causal_rnn`) | 99,893 | 30.0 | **`44.55533`** | `85.31906` | 0.663 | 0.350 | 18.55 | 0.012 |
| `training_mean` | Task 05E baseline | — | — | **`68.33216`** | `113.68145` | 0.547 | -0.388 | 0.01 | — |

### emg2pose — Permitted Training 4-Block 20-DoF CV (Raw 2000 Hz, 16-ch EMG -> 20-DoF Angles)

| Method | Source / Family | Params | Epochs | MAE | RMSE | Pearson `r` | `R²` | Fit (s) | Infer (s) |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|
| `training_median` | Task 05E baseline | — | — | **`0.04318`** | `0.07381` | 0.967 | 0.935 | 0.01 | — |
| `D1_D4_D6_D7_fused_ridge` | Task 05F baseline | — | — | **`0.04334`** | `0.07323` | 0.968 | 0.936 | 0.87 | — |
| `random_forest (D1-D4)` | Task 05E baseline | — | — | **`0.04335`** | `0.07314` | 0.968 | 0.936 | 0.08 | — |
| `L2a_CausalEMGTCN` | Task 05G (`L2a_causal_tcn`) | 148,580 | 10.5 | **`0.04469`** | `0.07477` | 0.967 | 0.933 | 7.33 | 0.008 |
| `L2b_CausalEMG_LSTM` | Task 05G (`L2b_causal_rnn`) | 132,116 | 17.8 | **`0.04565`** | `0.07589` | 0.966 | 0.932 | 8.54 | 0.007 |
| `L2b_CausalEMG_GRU` | Task 05G (`L2b_causal_rnn`) | 122,708 | 16.2 | **`0.04646`** | `0.07676` | 0.965 | 0.931 | 8.40 | 0.007 |
| `L1_CausalSpectrogramTransformer` | Task 05G (`L1_spectrogram_transformer`) | 52,196 | 18.8 | **`0.04730`** | `0.07590` | 0.966 | 0.932 | 3.20 | 0.005 |

> **Correction (per-DoF R²).** The `R²` and Pearson `r` columns above pool all 20 joints together, so between-joint
> differences in mean angle dominate: a constant training-median predictor already scores pooled `R² = 0.935`.
> Recomputed per joint and averaged over the 20 DoFs (`scripts/recompute_emg2pose_metrics.py`, which first reproduces
> every stored per-fold MAE), every model is below zero and none tracks window-to-window joint changes.
> **No method beat the training median (MAE `0.04318`) on this protocol.**

| Model | MAE | pooled `R²` (old) | per-DoF `R²` | per-DoF `R²` on changes |
|---|---:|---:|---:|---:|
| `training_median (05E)` | `0.04318` | 0.935 | **-0.530** | -0.004 |
| `D1_D4_D6_D7_fused_ridge (05F)` | `0.04334` | 0.936 | **-0.499** | -0.002 |
| `random_forest (05E)` | `0.04335` | 0.936 | **-0.483** | -0.046 |
| `L2a_CausalEMGTCN` | `0.04469` | 0.933 | **-0.592** | -0.064 |
| `L2b_CausalEMG_LSTM` | `0.04565` | 0.932 | **-0.655** | -0.310 |
| `L2b_CausalEMG_GRU` | `0.04646` | 0.931 | **-0.723** | -0.323 |
| `L1_CausalSpectrogramTransformer` | `0.04730` | 0.932 | **-0.686** | -0.405 |

### HySER 2.0.0 — Exposure-Clean 8-Fold LOPO (01–08, Conditioned 99-Step Trial Sequences)

| Method | Source / Family | Params | Epochs | MAE | RMSE | Pearson `r` | `R²` | Fit (s) | Infer (s) |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|
| `svr_rbf_inner_cv (D2)` | Task 05E baseline | — | — | **`0.04353`** | `0.07343` | 0.715 | 0.447 | 13.82 | — |
| `causal_lag3_hist_gradient_boosting (D2)` | Task 05E baseline | — | — | **`0.04378`** | `0.07662` | 0.657 | 0.392 | 6.30 | — |
| `D2_D6_D7_fused_hgb` | Task 05F baseline | — | — | **`0.04427`** | `0.07497` | 0.694 | 0.422 | 30.12 | — |
| `D6_biomechanics_hill_ridge` | Task 05F baseline | — | — | **`0.04534`** | `0.07361` | 0.745 | 0.445 | 17.00 | — |
| `L2a_CausalEMGTCN` | Task 05G (`L2a_causal_tcn`) | 57,845 | 32.5 | **`0.04802`** | `0.08488` | 0.597 | 0.243 | 46.00 | 0.063 |
| `L1_CausalSpectrogramTransformer` | Task 05G (`L1_spectrogram_transformer`) | 44,789 | 35.0 | **`0.04921`** | `0.08519` | 0.662 | 0.245 | 26.37 | 0.060 |
| `L2b_CausalEMG_LSTM` | Task 05G (`L2b_causal_rnn`) | 41,381 | 31.9 | **`0.05071`** | `0.08728` | 0.587 | 0.202 | 32.50 | 0.082 |
| `L2b_CausalEMG_GRU` | Task 05G (`L2b_causal_rnn`) | 31,973 | 27.9 | **`0.05087`** | `0.08764` | 0.585 | 0.197 | 30.35 | 0.083 |
| `training_mean` | Task 05E baseline | — | — | **`0.05886`** | `0.09738` | 0.016 | -0.003 | 0.51 | — |

### HySER 2.0.0 — Permitted Dev Validation (01–08 -> 17–18, Severe Cross-Subject Shift)

| Method | Source / Family | Params | Epochs | MAE | RMSE | Pearson `r` | `R²` | Fit (s) | Infer (s) |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|
| `L1_CausalSpectrogramTransformer` | Task 05G (`L1_spectrogram_transformer`) | 45,125 | 35.0 | **`0.02948`** | `0.05149` | 0.576 | 0.253 | 3.59 | 0.014 |
| `D6_D7_combined_hgb` | Task 05F baseline | — | — | **`0.03039`** | `0.04771` | 0.606 | 0.359 | 3.81 | — |
| `L2a_CausalEMGTCN` | Task 05G (`L2a_causal_tcn`) | 57,893 | 35.0 | **`0.03100`** | `0.05255` | 0.534 | 0.222 | 6.71 | 0.015 |
| `L2b_CausalEMG_GRU` | Task 05G (`L2b_causal_rnn`) | 32,021 | 35.0 | **`0.03153`** | `0.05372` | 0.504 | 0.187 | 4.30 | 0.021 |
| `random_forest (D2)` | Task 05E baseline | — | — | **`0.03189`** | `0.05067` | 0.550 | 0.277 | 0.66 | — |
| `D7_envelope_bss_ridge` | Task 05F baseline | — | — | **`0.03195`** | `0.04930` | 0.623 | 0.315 | 0.08 | — |
| `L2b_CausalEMG_LSTM` | Task 05G (`L2b_causal_rnn`) | 41,429 | 35.0 | **`0.03238`** | `0.05415` | 0.488 | 0.174 | 4.38 | 0.020 |
| `training_mean` | Task 05E baseline | — | — | **`0.03518`** | `0.05970` | 0.037 | -0.004 | 0.08 | — |

## 3. Scientific Findings & Shift-Generalization Assessment

- **ForceBand (Raw 1000 Hz, Chronological 4-Block CV):** `L1_CausalSpectrogramTransformer` (`44,933` params, trained strictly from scratch on raw 8-ch EMG without hand-engineered D1–D7 features) achieves **`MAE = 28.607`** and **`RMSE = 58.727`** (`r = 0.713`, `R² = 0.379`), outperforming Task 05E `causal_lag3_hist_gradient_boosting` (`MAE = 30.446`, `RMSE = 65.393`, `R² = 0.561`) and Task 05F `D1_D4_D6_D7_fused_hgb` (`MAE = 38.716`, `RMSE = 74.627`) on MAE and RMSE while trailing `causal_lag3_hist_gradient_boosting` on `r` and `R²`. Notably, L1's causal STFT front-end outperforms raw-waveform strided-conv L2a TCN (`MAE = 43.177`) and L2b GRU/LSTM (`44.172` / `44.555`) by ~34% MAE on 359 windows because spectral log-magnitude directly exposes zero-mean sEMG power envelopes without needing thousands of windows to learn bandpass filters from scratch.
- **emg2pose (Raw 2000 Hz, 20-DoF 4-Block CV):** Negative result. No neural or classical model beat the `training_median` reference (`MAE = 0.04318`); the best neural model, `L2a_CausalEMGTCN`, reaches `MAE = 0.04469`. The previously reported `r ≈ 0.97` / `R² ≈ 0.93` were pooled across the 20 joints and are matched by a constant predictor; per-DoF `R²` is negative for every model (see the correction table above). The bounded clip has only 125 valid 250 ms windows (~31 windows per held-out block), and pose changes slowly relative to that, so each held-out block differs from training mainly by a posture offset that ~94 training windows cannot predict.
- **HySER 2.0.0 — Exposure-Clean 8-Fold LOPO (`01–08`):** Conditioned neural sequence models (`L2a_CausalEMGTCN` `MAE = 0.04802 V`, `r = 0.597`, `R² = 0.243`) clearly beat `training_mean` (`0.05886 V`) by ~18% MAE, but exhibit higher variance and lower `R²` than classical kernel, tree, and biomechanical baselines (`svr_rbf_inner_cv` `0.04353 V`, `R² = 0.447`; `D2_D6_D7_fused_hgb` `0.04427 V`, `R² = 0.422`; `D6_biomechanics_hill_ridge` `0.04534 V`, `R² = 0.445`) when trained from scratch on only 70 trials across 7 subjects.
- **HySER 2.0.0 — Severe Cross-Subject Shift (`01–08 -> 17–18`):** Task 05C train-only conditioning (`zClip[-5, 5] + SVD`) + Huber loss + strong weight decay + inner-fold early stopping prevents catastrophic extrapolation across all four neural architectures (all beat `training_mean` `0.03518 V`). `L1_CausalSpectrogramTransformer` achieves the lowest MAE (`0.02948 V` vs. Task 05F `D6_D7_combined_hgb` `0.03039 V`), whereas `D6_D7_combined_hgb` retains substantially better `RMSE` (`0.04771 V` vs. `0.05149 V`), `r` (`0.606` vs. `0.576`), and `R²` (`0.359` vs. `0.253`), illustrating that Huber-trained neural models shrink peak-force excursions under severe inter-subject shift while biomechanically bounded ensembles preserve stronger variance explanation.
