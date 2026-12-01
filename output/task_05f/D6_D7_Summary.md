# Task 05F — D6 (Biomechanics) & D7 (Motor-Unit BSS) Scientific Summary

All models and decompositions were fit strictly inside training folds (`zero_val_leakage=True`, `force_history=False`, `task_label_input=False`, `causal_only=True`) on permitted training/development splits only.

## 1. Cross-Dataset D6 & D7 Structural & Quality Verification (9 Branches / 8 Datasets)

| Dataset | Branch | Array | `fs` (Hz) | D6 Dim | D6 Mean `a(t)` | D7 Ext `R` | D7 Sources | Mean `SIL` | Max `SIL` | Mean `PNR` (dB) | Max `PNR` (dB) | High-Conf Units | Status |
|---|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---|
| HySER 2.0.0 | `hd_256ch_raw_s01` | HD-sEMG (256ch) | 2048 | 278 | 0.969 | 1 | 8 | 0.947 | 0.970 | 20.4 | 22.6 | 6 | `PASS` |
| GRABMyo | `hd_28ch_raw_s1` | Multi-ring (28ch) | 2048 | 50 | 0.691 | 2 | 8 | 0.943 | 0.982 | 20.4 | 25.2 | 4 | `PASS` |
| ForceBand | `wearable_8ch_train` | Wearable (8ch) | 1000 | 30 | 0.518 | 3 | 8 | 0.996 | 1.000 | 21.0 | 25.0 | 6 | `PASS` |
| emg2pose | `wrist_16ch_train` | Wrist band (16ch) | 2000 | 38 | 0.963 | 3 | 8 | 0.903 | 0.994 | 18.8 | 27.5 | 2 | `PASS` |
| EMG-1 | `3ch-ego_6ch_bilateral` | Sparse wearable (6ch) | 2132 | 28 | 0.819 | 3 | 6 | 0.960 | 0.977 | 21.0 | 22.2 | 6 | `PASS` |
| EMG-1 | `8ch-mocap_train` | Wearable (8ch) | 2000 | 30 | 0.719 | 3 | 8 | 0.956 | 0.990 | 22.1 | 25.5 | 6 | `PASS` |
| putEMG | `forearm_24ch_p03` | Forearm array (24ch) | 5120 | 46 | 0.913 | 2 | 8 | 0.936 | 0.981 | 18.2 | 28.8 | 2 | `PASS` |
| NinaPro DB2 | `train_s1_12ch_2000hz` | Forearm (12ch) | 2000 | 34 | 0.707 | 3 | 8 | 0.964 | 0.990 | 19.7 | 22.7 | 4 | `PASS` |
| NinaPro DB5 | `train_s1_16ch_200hz` | Myo armbands (16ch) | 200 | 38 | 0.325 | 3 | 8 | 0.998 | 0.999 | 34.3 | 37.3 | 8 | `PASS` |

## 2. Permitted Predictive Benchmark Results

### HySER 2.0.0 — Exposure-Clean 8-Fold LOPO (01–08)

| Method | Family | Readout | Dim | MAE | RMSE | Pearson `r` | `R²` | Fit (s) |
|---|---|---|---:|---:|---:|---:|---:|---:|
| `D2_D6_D7_fused_hgb` | `D6+D7_fused` | `hist_gradient_boosting` | 823 | **`0.04427`** | `0.07497` | 0.694 | 0.422 | 30.12 |
| `D6_D7_combined_hgb` | `D6+D7` | `hist_gradient_boosting` | 311 | **`0.04479`** | `0.07694` | 0.670 | 0.391 | 27.34 |
| `D6_D7_combined_ridge` | `D6+D7` | `ridge_inner_cv` | 311 | **`0.04484`** | `0.07584` | 0.736 | 0.410 | 20.12 |
| `D2_D6_D7_fused_ridge` | `D6+D7_fused` | `ridge_inner_cv` | 823 | **`0.04489`** | `0.07559` | 0.732 | 0.413 | 27.14 |
| `D6_biomechanics_hill_ridge` | `D6_alone` | `ridge_hill` | 285 | **`0.04534`** | `0.07361` | 0.745 | 0.445 | 17.00 |
| `D2_baseline_ridge` | `D2_baseline` | `ridge_inner_cv` | 512 | **`0.04568`** | `0.07688` | 0.717 | 0.391 | 6.37 |
| `D7_envelope_bss_ridge` | `D7_alone` | `ridge_inner_cv` | 26 | **`0.04597`** | `0.07832` | 0.711 | 0.368 | 0.58 |

### HySER 2.0.0 — Permitted Dev Validation (01–08 -> 17–18)

| Method | Family | Readout | Dim | MAE | RMSE | Pearson `r` | `R²` | Fit (s) |
|---|---|---|---:|---:|---:|---:|---:|---:|
| `D6_D7_combined_hgb` | `D6+D7` | `hist_gradient_boosting` | 311 | **`0.03039`** | `0.04771` | 0.606 | 0.359 | 3.81 |
| `D2_D6_D7_fused_hgb` | `D6+D7_fused` | `hist_gradient_boosting` | 823 | **`0.03089`** | `0.04822` | 0.599 | 0.345 | 4.10 |
| `D7_envelope_bss_ridge` | `D7_alone` | `ridge_inner_cv` | 26 | **`0.03195`** | `0.04930` | 0.623 | 0.315 | 0.08 |
| `D6_D7_combined_ridge` | `D6+D7` | `ridge_inner_cv` | 311 | **`0.03492`** | `0.05052` | 0.565 | 0.281 | 2.87 |
| `D2_D6_D7_fused_ridge` | `D6+D7_fused` | `ridge_inner_cv` | 823 | **`0.03545`** | `0.05146` | 0.533 | 0.254 | 3.86 |
| `D2_baseline_ridge` | `D2_baseline` | `ridge_inner_cv` | 512 | **`0.03549`** | `0.05252` | 0.493 | 0.223 | 0.91 |
| `D6_biomechanics_hill_ridge` | `D6_alone` | `ridge_hill` | 285 | **`0.03678`** | `0.04974` | 0.570 | 0.303 | 2.43 |

### ForceBand — Permitted Training 4-Block CV (Raw 1000 Hz)

| Method | Family | Readout | Dim | MAE | RMSE | Pearson `r` | `R²` | Fit (s) |
|---|---|---|---:|---:|---:|---:|---:|---:|
| `D1_D4_D6_D7_fused_hgb` | `D6+D7_fused` | `hist_gradient_boosting` | 246 | **`38.71647`** | `74.62716` | 0.729 | 0.420 | 2.93 |
| `D1_D4_D6_D7_fused_ridge` | `D6+D7_fused` | `ridge_inner_cv` | 246 | **`39.28379`** | `70.27059` | 0.718 | 0.353 | 0.82 |
| `D1_D4_baseline_ridge` | `D1-D4_baseline` | `ridge_inner_cv` | 188 | **`39.79113`** | `71.56268` | 0.717 | 0.349 | 0.07 |
| `D6_biomechanics_hill_ridge` | `D6_alone` | `ridge_hill` | 30 | **`57.71912`** | `101.72646` | 0.607 | -0.024 | 0.59 |
| `D6_D7_combined_ridge` | `D6+D7` | `ridge_inner_cv` | 58 | **`58.40604`** | `99.49568` | 0.664 | 0.081 | 0.76 |
| `D7_motor_unit_bss_ridge` | `D7_alone` | `ridge_inner_cv` | 28 | **`69.00176`** | `116.75505` | 0.509 | -0.882 | 0.16 |

### emg2pose — Permitted Training 4-Block 20-DoF CV (Raw 2000 Hz)

| Method | Family | Readout | Dim | MAE | RMSE | Pearson `r` | `R²` | Fit (s) |
|---|---|---|---:|---:|---:|---:|---:|---:|
| `D1_D4_D6_D7_fused_ridge` | `D6+D7_fused` | `ridge_inner_cv` | 421 | **`0.04334`** | `0.07323` | 0.968 | 0.936 | 0.87 |
| `D1_D4_baseline_ridge` | `D1-D4_baseline` | `ridge_inner_cv` | 348 | **`0.04345`** | `0.07332` | 0.968 | 0.936 | 0.07 |
| `D6_biomechanics_hill_ridge` | `D6_alone` | `ridge_hill` | 45 | **`0.04384`** | `0.07357` | 0.968 | 0.936 | 0.67 |
| `D6_D7_combined_ridge` | `D6+D7` | `ridge_inner_cv` | 73 | **`0.04387`** | `0.07376` | 0.967 | 0.935 | 0.82 |
| `D7_motor_unit_bss_ridge` | `D7_alone` | `ridge_inner_cv` | 28 | **`0.04470`** | `0.07505` | 0.966 | 0.933 | 0.15 |
| `D1_D4_D6_D7_fused_hgb` | `D6+D7_fused` | `hist_gradient_boosting` | 421 | **`0.04657`** | `0.07595` | 0.966 | 0.932 | 4.24 |

> **Correction (per-DoF R²).** The `R²` and Pearson `r` columns above pool all 20 joints together, so between-joint
> differences in mean angle dominate: a constant training-median predictor already scores pooled `R² = 0.935`.
> Recomputed per joint and averaged over the 20 DoFs (`scripts/recompute_emg2pose_metrics.py`, which first reproduces
> every stored per-fold MAE), every model is below zero and none tracks window-to-window joint changes.
> **No method beat the training median (MAE `0.04318`) on this protocol.**

| Model | MAE | pooled `R²` (old) | per-DoF `R²` | per-DoF `R²` on changes |
|---|---:|---:|---:|---:|
| `training_median (05E)` | `0.04318` | 0.935 | **-0.530** | -0.004 |
| `D1_D4_D6_D7_fused_ridge` | `0.04334` | 0.936 | **-0.499** | -0.002 |
| `D1_D4_baseline_ridge` | `0.04345` | 0.936 | **-0.506** | -0.004 |
| `D6_biomechanics_hill_ridge` | `0.04384` | 0.936 | **-0.525** | -0.019 |
| `D6_D7_combined_ridge` | `0.04387` | 0.935 | **-0.513** | -0.011 |
| `D7_motor_unit_bss_ridge` | `0.04470` | 0.933 | **-0.527** | -0.019 |
| `D1_D4_D6_D7_fused_hgb` | `0.04657` | 0.932 | **-0.650** | -0.497 |

### NinaPro DB5 — 12-Class Active Gestures (3-Fold Rep CV, Raw 200 Hz)

| Method | Family | Readout | Dim | Accuracy | Balanced Acc | Macro-F1 | Fit (s) |
|---|---|---|---:|---:|---:|---:|---:|
| `D1_D4_D6_D7_fused_logreg_causal_ema` | `D6+D7_fused_causal` | `logreg_l2_inner_cv+causal_ema` | 415 | `0.8071` | `0.8172` | **`0.8089`** | 2.01 |
| `D6_biomechanics_lda` | `D6_alone` | `lda_shrinkage` | 45 | `0.7870` | `0.7888` | **`0.7852`** | 0.07 |
| `D1_D4_D6_D7_fused_lda` | `D6+D7_fused` | `lda_shrinkage` | 415 | `0.7855` | `0.7870` | **`0.7850`** | 0.52 |
| `D6_D7_combined_lda` | `D6+D7` | `lda_shrinkage` | 73 | `0.7778` | `0.7808` | **`0.7784`** | 0.45 |
| `D1_D4_baseline_lda` | `D1-D4_baseline` | `lda_shrinkage` | 342 | `0.7432` | `0.7432` | **`0.7429`** | 0.06 |
| `D7_motor_unit_bss_lda` | `D7_alone` | `lda_shrinkage` | 28 | `0.4931` | `0.4991` | **`0.4893`** | 0.39 |

## 3. Scientific Interpretation & Identifiability Limits

- **D6 (Hill-type phenomenological dynamics):** Because electrode-to-muscle anatomy, moment arms, MVC calibration, and N/V force scaling are unverified in source metadata, D6 acts as a strictly causal, bounded (`a(t) in [0, 1]`) neuromuscular temporal smoothing + non-negative synergy representation rather than a physically calibrated musculoskeletal inverse model.
- **D7 (Convolutive FastICA motor-unit BSS):** Across both HD-sEMG (`HySER`, `GRABMyo`) and sparse wearable arrays (`ForceBand`, `emg2pose`, `EMG-1`, `putEMG`, `NinaPro`), regularized eigenvalue-floored whitening + FastICA extracts putative sparse neural-drive pulse trains cleanly with zero unexpected `NaN`s. `SIL` and `PNR` quantify internal peak-vs-background separation and do NOT establish intramuscular ground-truth motor-unit identity.
- **Cross-subject generalization caveat:** While D7 unmixing filters are learned strictly on training folds (`zero_val_leakage=True`), fixed linear spatial unmixing filters are inherently sensitive to inter-subject electrode placement shifts; fusing D6+D7 with conditioned Task 05D/05E features and bounded tree ensembles provides stronger stability across subjects.
