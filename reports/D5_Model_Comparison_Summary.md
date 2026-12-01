# Task 05E — D5 Classical & Causal Temporal Model Comparison Summary

All models were evaluated under strictly matched sensor-free input privileges (`force_history=False`, `task_label_input=False`, `causal_only=True`, `zero_val_leakage=True`) on permitted training/development partitions only. No HySER confirmation (`19–20`) or `Future_Evaluation_Reserve_Manifest.json` cohorts were opened.

## Continuous Regression Benchmarks

### HySER 2.0.0 — Exposure-Clean 8-Fold LOPO (01–08)

| Feature Set | Model | Family | Eff. Dim | MAE | RMSE | Pearson `r` | `R²` | Fit (s) | Infer (s) |
|---|---|---|---:|---:|---:|---:|---:|---:|---:|
| `D2_mav_rms` | `svr_rbf_inner_cv` | `kernel_regression` | 18.9 | `0.04353` | `0.07343` | 0.715 | 0.447 | 13.82 | 0.252 |
| `D2_mav_rms` | `causal_lag3_hist_gradient_boosting` | `causal_temporal` | 25.0 | `0.04378` | `0.07662` | 0.657 | 0.392 | 6.30 | 0.067 |
| `D2_mav_rms` | `hist_gradient_boosting` | `tree_ensemble` | 18.9 | `0.04418` | `0.07567` | 0.676 | 0.410 | 6.22 | 0.081 |
| `D1_D2_D3_D4_combined` | `hist_gradient_boosting` | `tree_ensemble` | 31.5 | `0.04443` | `0.07552` | 0.688 | 0.410 | 6.74 | 0.093 |
| `D2_mav_rms` | `causal_lag3_ridge_inner_cv` | `causal_temporal` | 25.0 | `0.04484` | `0.07606` | 0.735 | 0.405 | 2.27 | 0.002 |
| `D1_D2_D3_D4_combined` | `svr_rbf_inner_cv` | `kernel_regression` | 24.0 | `0.04491` | `0.07580` | 0.685 | 0.407 | 16.42 | 0.269 |
| `D1_D2_D3_D4_combined` | `causal_lag3_hist_gradient_boosting` | `causal_temporal` | 32.0 | `0.04495` | `0.07676` | 0.676 | 0.397 | 8.25 | 0.090 |
| `D1_D2_D3_D4_combined` | `causal_lag3_ridge_inner_cv` | `causal_temporal` | 39.6 | `0.04512` | `0.07638` | 0.730 | 0.400 | 3.26 | 0.003 |
| `D1_D2_D3_D4_combined` | `pls_inner_cv` | `latent_space` | 558.0 | `0.04529` | `0.07543` | 0.723 | 0.416 | 15.87 | 0.013 |
| `D2_mav_rms` | `pls_inner_cv` | `latent_space` | 512.0 | `0.04533` | `0.07544` | 0.721 | 0.416 | 13.99 | 0.014 |
| `D2_mav_rms` | `svr_linear_inner_cv` | `kernel_regression` | 18.9 | `0.04534` | `0.07557` | 0.719 | 0.413 | 7.18 | 0.015 |
| `D2_mav_rms` | `ridge_inner_cv` | `linear_regularized` | 18.9 | `0.04568` | `0.07688` | 0.717 | 0.391 | 6.43 | 0.013 |
| `D2_mav_rms` | `elastic_net_inner_cv` | `linear_regularized` | 18.9 | `0.04572` | `0.07698` | 0.718 | 0.390 | 6.60 | 0.013 |
| `D1_D2_D3_D4_combined` | `elastic_net_inner_cv` | `linear_regularized` | 31.5 | `0.04590` | `0.07623` | 0.713 | 0.401 | 6.75 | 0.012 |
| `D1_D2_D3_D4_combined` | `ridge_inner_cv` | `linear_regularized` | 32.1 | `0.04590` | `0.07610` | 0.712 | 0.403 | 5.58 | 0.012 |
| `D2_mav_rms` | `random_forest` | `tree_ensemble` | 18.9 | `0.04773` | `0.08062` | 0.681 | 0.330 | 4.60 | 0.029 |
| `D2_mav_rms` | `extra_trees` | `tree_ensemble` | 18.9 | `0.05083` | `0.08511` | 0.695 | 0.247 | 2.37 | 0.031 |
| `D1_D2_D3_D4_combined` | `extra_trees` | `tree_ensemble` | 31.5 | `0.05214` | `0.08695` | 0.688 | 0.213 | 2.63 | 0.031 |
| `D2_mav_rms` | `training_median` | `reference_baseline` | 512.0 | `0.05863` | `0.09745` | -0.019 | -0.005 | 0.50 | 0.011 |
| `D2_mav_rms` | `training_mean` | `reference_baseline` | 512.0 | `0.05886` | `0.09738` | 0.016 | -0.003 | 0.51 | 0.011 |

### HySER 2.0.0 — Permitted Dev Validation (01–08 -> 17–18)

| Feature Set | Model | Family | Eff. Dim | MAE | RMSE | Pearson `r` | `R²` | Fit (s) | Infer (s) |
|---|---|---|---:|---:|---:|---:|---:|---:|---:|
| `D2_mav_rms` | `random_forest` | `tree_ensemble` | 20.0 | `0.03189` | `0.05067` | 0.550 | 0.277 | 0.66 | 0.006 |
| `D2_mav_rms` | `hist_gradient_boosting` | `tree_ensemble` | 20.0 | `0.03205` | `0.05039` | 0.547 | 0.285 | 0.80 | 0.014 |
| `D2_mav_rms` | `causal_lag3_hist_gradient_boosting` | `causal_temporal` | 27.0 | `0.03215` | `0.05072` | 0.541 | 0.275 | 0.84 | 0.009 |
| `D2_mav_rms` | `extra_trees` | `tree_ensemble` | 20.0 | `0.03232` | `0.05223` | 0.661 | 0.232 | 0.34 | 0.006 |
| `D1_D2_D3_D4_combined` | `hist_gradient_boosting` | `tree_ensemble` | 32.0 | `0.03347` | `0.05162` | 0.514 | 0.250 | 0.93 | 0.011 |
| `D1_D2_D3_D4_combined` | `extra_trees` | `tree_ensemble` | 32.0 | `0.03385` | `0.05485` | 0.561 | 0.153 | 0.45 | 0.006 |
| `D2_mav_rms` | `pls_inner_cv` | `latent_space` | 512.0 | `0.03500` | `0.05121` | 0.540 | 0.261 | 2.08 | 0.004 |
| `D2_mav_rms` | `training_median` | `reference_baseline` | 512.0 | `0.03500` | `0.05984` | 0.005 | -0.009 | 0.08 | 0.003 |
| `D2_mav_rms` | `svr_rbf_inner_cv` | `kernel_regression` | 20.0 | `0.03516` | `0.05291` | 0.555 | 0.212 | 1.87 | 0.068 |
| `D2_mav_rms` | `training_mean` | `reference_baseline` | 512.0 | `0.03518` | `0.05970` | 0.037 | -0.004 | 0.08 | 0.004 |
| `D2_mav_rms` | `elastic_net_inner_cv` | `linear_regularized` | 20.0 | `0.03534` | `0.05240` | 0.497 | 0.227 | 0.93 | 0.003 |
| `D2_mav_rms` | `ridge_inner_cv` | `linear_regularized` | 20.0 | `0.03549` | `0.05252` | 0.493 | 0.223 | 0.92 | 0.003 |
| `D2_mav_rms` | `causal_lag3_ridge_inner_cv` | `causal_temporal` | 27.0 | `0.03576` | `0.05287` | 0.482 | 0.213 | 0.33 | 0.001 |
| `D1_D2_D3_D4_combined` | `svr_rbf_inner_cv` | `kernel_regression` | 24.0 | `0.03594` | `0.05369` | 0.519 | 0.188 | 2.31 | 0.069 |
| `D1_D2_D3_D4_combined` | `ridge_inner_cv` | `linear_regularized` | 34.0 | `0.03633` | `0.05265` | 0.487 | 0.219 | 0.78 | 0.003 |
| `D1_D2_D3_D4_combined` | `pls_inner_cv` | `latent_space` | 558.0 | `0.03662` | `0.05365` | 0.460 | 0.189 | 2.37 | 0.003 |
| `D2_mav_rms` | `svr_linear_inner_cv` | `kernel_regression` | 20.0 | `0.03684` | `0.05344` | 0.483 | 0.196 | 1.02 | 0.004 |
| `D1_D2_D3_D4_combined` | `elastic_net_inner_cv` | `linear_regularized` | 32.0 | `0.03751` | `0.05397` | 0.455 | 0.180 | 1.11 | 0.003 |
| `D1_D2_D3_D4_combined` | `causal_lag3_hist_gradient_boosting` | `causal_temporal` | 32.0 | `0.03833` | `0.06065` | 0.322 | -0.036 | 1.02 | 0.011 |
| `D1_D2_D3_D4_combined` | `causal_lag3_ridge_inner_cv` | `causal_temporal` | 39.0 | `0.03921` | `0.05586` | 0.420 | 0.121 | 0.45 | 0.001 |

### ForceBand — Permitted Training 4-Block CV (Raw 1000 Hz)

| Feature Set | Model | Family | Eff. Dim | MAE | RMSE | Pearson `r` | `R²` | Fit (s) | Infer (s) |
|---|---|---|---:|---:|---:|---:|---:|---:|---:|
| `D1_D2_D3_D4_raw_1000hz` | `causal_lag3_hist_gradient_boosting` | `causal_temporal` | 32.0 | `30.44605` | `65.39252` | 0.762 | 0.561 | 1.89 | 0.033 |
| `D1_D2_D3_D4_raw_1000hz` | `ridge_inner_cv` | `linear_regularized` | 38.2 | `39.79113` | `71.56268` | 0.717 | 0.349 | 0.08 | 0.001 |
| `D1_D2_D3_D4_raw_1000hz` | `causal_lag3_ridge_inner_cv` | `causal_temporal` | 72.0 | `40.03584` | `69.72330` | 0.723 | 0.309 | 0.08 | 0.000 |
| `D1_D2_D3_D4_raw_1000hz` | `elastic_net_inner_cv` | `linear_regularized` | 32.0 | `40.05583` | `72.02047` | 0.711 | 0.294 | 0.15 | 0.001 |
| `D1_D2_D3_D4_raw_1000hz` | `svr_linear_inner_cv` | `kernel_regression` | 32.0 | `40.09768` | `72.24033` | 0.706 | 0.268 | 0.15 | 0.001 |
| `D1_D2_D3_D4_raw_1000hz` | `hist_gradient_boosting` | `tree_ensemble` | 32.0 | `41.39331` | `79.62666` | 0.717 | 0.292 | 1.60 | 0.032 |
| `D1_D2_D3_D4_raw_1000hz` | `pls_inner_cv` | `latent_space` | 186.0 | `41.65314` | `75.70956` | 0.688 | -0.018 | 0.12 | 0.001 |
| `D1_D2_D3_D4_raw_1000hz` | `svr_rbf_inner_cv` | `kernel_regression` | 24.0 | `47.39482` | `96.70481` | 0.687 | 0.342 | 0.30 | 0.010 |
| `D1_D2_D3_D4_raw_1000hz` | `random_forest` | `tree_ensemble` | 32.0 | `50.32260` | `87.92304` | 0.719 | 0.210 | 0.11 | 0.005 |
| `D1_D2_D3_D4_raw_1000hz` | `training_median` | `reference_baseline` | 186.0 | `54.45861` | `118.99334` | 0.512 | 0.059 | 0.01 | 0.000 |
| `D1_D2_D3_D4_raw_1000hz` | `extra_trees` | `tree_ensemble` | 32.0 | `56.65186` | `94.95527` | 0.697 | 0.105 | 0.08 | 0.006 |
| `D1_D2_D3_D4_raw_1000hz` | `training_mean` | `reference_baseline` | 186.0 | `68.33216` | `113.68145` | 0.547 | -0.388 | 0.01 | 0.000 |

### Generic Neuromotor Wrist — 2-Recording Cross-Recording CV (Raw 2000 Hz)

| Feature Set | Model | Family | Eff. Dim | MAE | RMSE | Pearson `r` | `R²` | Fit (s) | Infer (s) |
|---|---|---|---:|---:|---:|---:|---:|---:|---:|
| `D1_D2_D3_D4_raw_2000hz` | `training_mean` | `reference_baseline` | 346.0 | `0.23541` | `0.25843` | 0.613 | -1.145 | 0.01 | 0.000 |
| `D1_D2_D3_D4_raw_2000hz` | `extra_trees` | `tree_ensemble` | 30.5 | `0.24003` | `0.26247` | 0.577 | -1.154 | 0.03 | 0.003 |
| `D1_D2_D3_D4_raw_2000hz` | `random_forest` | `tree_ensemble` | 30.5 | `0.24203` | `0.26452` | 0.525 | -1.191 | 0.05 | 0.003 |
| `D1_D2_D3_D4_raw_2000hz` | `causal_lag3_hist_gradient_boosting` | `causal_temporal` | 32.0 | `0.24500` | `0.27250` | 0.434 | -1.323 | 0.29 | 0.007 |
| `D1_D2_D3_D4_raw_2000hz` | `training_median` | `reference_baseline` | 346.0 | `0.24582` | `0.26981` | 0.613 | -1.487 | 0.01 | 0.000 |
| `D1_D2_D3_D4_raw_2000hz` | `hist_gradient_boosting` | `tree_ensemble` | 30.5 | `0.24619` | `0.26991` | 0.426 | -1.296 | 0.27 | 0.007 |
| `D1_D2_D3_D4_raw_2000hz` | `svr_rbf_inner_cv` | `kernel_regression` | 24.0 | `0.24640` | `0.27191` | 0.464 | -1.366 | 0.09 | 0.002 |
| `D1_D2_D3_D4_raw_2000hz` | `causal_lag3_ridge_inner_cv` | `causal_temporal` | 67.5 | `0.25173` | `0.27459` | 0.308 | -1.245 | 0.05 | 0.000 |
| `D1_D2_D3_D4_raw_2000hz` | `elastic_net_inner_cv` | `linear_regularized` | 30.5 | `0.25455` | `0.27893` | 0.394 | -1.485 | 0.07 | 0.001 |
| `D1_D2_D3_D4_raw_2000hz` | `ridge_inner_cv` | `linear_regularized` | 34.5 | `0.25578` | `0.27867` | 0.373 | -1.453 | 0.05 | 0.001 |
| `D1_D2_D3_D4_raw_2000hz` | `pls_inner_cv` | `latent_space` | 346.0 | `0.25632` | `0.28151` | 0.356 | -1.530 | 0.07 | 0.001 |
| `D1_D2_D3_D4_raw_2000hz` | `svr_linear_inner_cv` | `kernel_regression` | 30.5 | `0.25992` | `0.28450` | 0.278 | -1.541 | 0.07 | 0.001 |

### emg2pose — Permitted Training 4-Block 20-DoF CV (Raw 2000 Hz)

| Feature Set | Model | Family | Eff. Dim | MAE | RMSE | Pearson `r` | `R²` | Fit (s) | Infer (s) |
|---|---|---|---:|---:|---:|---:|---:|---:|---:|
| `D1_D2_D3_D4_raw_2000hz` | `training_median` | `reference_baseline` | 346.0 | `0.04318` | `0.07381` | 0.967 | 0.935 | 0.01 | 0.000 |
| `D1_D2_D3_D4_raw_2000hz` | `random_forest` | `tree_ensemble` | 32.0 | `0.04335` | `0.07314` | 0.968 | 0.936 | 0.08 | 0.005 |
| `D1_D2_D3_D4_raw_2000hz` | `ridge_inner_cv` | `linear_regularized` | 50.8 | `0.04345` | `0.07332` | 0.968 | 0.936 | 0.07 | 0.000 |
| `D1_D2_D3_D4_raw_2000hz` | `training_mean` | `reference_baseline` | 346.0 | `0.04348` | `0.07333` | 0.968 | 0.936 | 0.01 | 0.000 |
| `D1_D2_D3_D4_raw_2000hz` | `causal_lag3_ridge_inner_cv` | `causal_temporal` | 57.8 | `0.04355` | `0.07348` | 0.968 | 0.936 | 0.06 | 0.000 |
| `D1_D2_D3_D4_raw_2000hz` | `elastic_net_inner_cv` | `linear_regularized` | 32.0 | `0.04388` | `0.07371` | 0.968 | 0.935 | 0.25 | 0.001 |
| `D1_D2_D3_D4_raw_2000hz` | `hist_gradient_boosting` | `tree_ensemble` | 32.0 | `0.04668` | `0.07532` | 0.966 | 0.933 | 3.74 | 0.149 |
| `D1_D2_D3_D4_raw_2000hz` | `pls_inner_cv` | `latent_space` | 346.0 | `0.05178` | `0.08003` | 0.963 | 0.925 | 0.18 | 0.001 |
| `D1_D2_D3_D4_raw_2000hz` | `svr_linear_inner_cv` | `kernel_regression` | 32.0 | `0.05499` | `0.08240` | 0.961 | 0.921 | 0.27 | 0.002 |

> **Correction (per-DoF R²).** The `R²` and Pearson `r` columns above pool all 20 joints together, so between-joint
> differences in mean angle dominate: a constant training-median predictor already scores pooled `R² = 0.935`.
> Recomputed per joint and averaged over the 20 DoFs (`scripts/recompute_emg2pose_metrics.py`, which first reproduces
> every stored per-fold MAE), every model is below zero and none tracks window-to-window joint changes.
> **No method beat the training median (MAE `0.04318`) on this protocol.**

| Model | MAE | pooled `R²` (old) | per-DoF `R²` | per-DoF `R²` on changes |
|---|---:|---:|---:|---:|
| `training_median` | `0.04318` | 0.935 | **-0.530** | -0.004 |
| `training_mean` | `0.04348` | 0.936 | **-0.501** | -0.004 |
| `random_forest` | `0.04335` | 0.936 | **-0.483** | -0.046 |
| `ridge_inner_cv` | `0.04345` | 0.936 | **-0.506** | -0.004 |
| `causal_lag3_ridge_inner_cv` | `0.04355` | 0.936 | **-0.517** | -0.013 |
| `elastic_net_inner_cv` | `0.04388` | 0.935 | **-0.517** | -0.003 |
| `hist_gradient_boosting` | `0.04668` | 0.933 | **-0.650** | -0.506 |
| `pls_inner_cv` | `0.05178` | 0.925 | **-0.981** | -1.281 |
| `svr_linear_inner_cv` | `0.05499` | 0.921 | **-1.130** | -1.892 |

## Discrete & Causal Temporal Classification Benchmarks

### NinaPro DB5 (200 Hz, Nyquist-Guarded) — 12-Class Active Gestures (3-Fold Rep CV)

| Model | Family | Eff. Dim | Accuracy | Balanced Acc | Macro-F1 | Fit (s) | Infer (s) |
|---|---|---:|---:|---:|---:|---:|---:|
| `logreg_causal_ema` | `causal_post_smoothed` | 114.3 | `0.8105` | `0.8176` | **`0.8125`** | 1.46 | 0.004 |
| `causal_lag3_lda` | `causal_temporal_clf` | 1296.0 | `0.8075` | `0.8047` | **`0.8044`** | 0.57 | 0.007 |
| `logreg_causal_markov` | `causal_post_smoothed` | 114.3 | `0.8006` | `0.8079` | **`0.8034`** | 1.02 | 0.006 |
| `causal_lag3_logreg` | `causal_temporal_clf` | 342.7 | `0.7821` | `0.7823` | **`0.7797`** | 2.76 | 0.011 |
| `lda_causal_markov` | `causal_post_smoothed` | 324.0 | `0.7753` | `0.7757` | **`0.7745`** | 0.07 | 0.005 |
| `lda_shrinkage` | `linear_classifier` | 324.0 | `0.7432` | `0.7432` | **`0.7429`** | 0.07 | 0.003 |
| `logreg_l2_inner_cv` | `linear_classifier` | 114.3 | `0.7123` | `0.7198` | **`0.7160`** | 1.03 | 0.003 |
| `causal_lag3_hgb` | `causal_temporal_clf` | 32.0 | `0.6950` | `0.7022` | **`0.6980`** | 3.84 | 0.073 |
| `random_forest_clf` | `tree_ensemble` | 32.0 | `0.6630` | `0.6650` | **`0.6605`** | 0.46 | 0.012 |
| `hist_gb_clf` | `tree_ensemble` | 32.0 | `0.6534` | `0.6586` | **`0.6577`** | 3.93 | 0.066 |
| `majority_dummy` | `reference_baseline` | 324.0 | `0.0952` | `0.0833` | **`0.0145`** | 0.02 | 0.002 |

### NinaPro DB5 (200 Hz, Nyquist-Guarded) — 13-Class Rest+Gesture Phase (3-Fold Rep CV)

| Model | Family | Eff. Dim | Accuracy | Balanced Acc | Macro-F1 | Fit (s) | Infer (s) |
|---|---|---:|---:|---:|---:|---:|---:|
| `logreg_causal_markov` | `causal_post_smoothed` | 110.0 | `0.7963` | `0.8003` | **`0.7951`** | 1.16 | 0.006 |
| `causal_lag3_lda` | `causal_temporal_clf` | 1296.0 | `0.7904` | `0.7870` | **`0.7886`** | 0.61 | 0.008 |
| `logreg_causal_ema` | `causal_post_smoothed` | 110.0 | `0.7833` | `0.7863` | **`0.7829`** | 1.66 | 0.004 |
| `causal_lag3_logreg` | `causal_temporal_clf` | 336.7 | `0.7787` | `0.7777` | **`0.7773`** | 3.47 | 0.013 |
| `lda_causal_markov` | `causal_post_smoothed` | 324.0 | `0.7649` | `0.7622` | **`0.7619`** | 0.07 | 0.006 |
| `lda_shrinkage` | `linear_classifier` | 324.0 | `0.7370` | `0.7323` | **`0.7339`** | 0.07 | 0.002 |
| `logreg_l2_inner_cv` | `linear_classifier` | 110.0 | `0.7313` | `0.7322` | **`0.7307`** | 1.17 | 0.003 |
| `causal_lag3_hgb` | `causal_temporal_clf` | 32.0 | `0.7009` | `0.7029` | **`0.7055`** | 3.85 | 0.069 |
| `random_forest_clf` | `tree_ensemble` | 32.0 | `0.6937` | `0.6866` | **`0.6845`** | 0.52 | 0.013 |
| `hist_gb_clf` | `tree_ensemble` | 32.0 | `0.6697` | `0.6663` | **`0.6692`** | 3.82 | 0.070 |
| `majority_dummy` | `reference_baseline` | 324.0 | `0.1156` | `0.0769` | **`0.0159`** | 0.02 | 0.002 |

### NinaPro DB2 (2000 Hz) — 17-Class Active Gestures (3-Fold Rep CV)

| Model | Family | Eff. Dim | Accuracy | Balanced Acc | Macro-F1 | Fit (s) | Infer (s) |
|---|---|---:|---:|---:|---:|---:|---:|
| `causal_lag3_lda` | `causal_temporal_clf` | 1040.0 | `0.8253` | `0.8259` | **`0.8273`** | 0.37 | 0.004 |
| `causal_lag3_logreg` | `causal_temporal_clf` | 187.3 | `0.8034` | `0.8077` | **`0.8065`** | 1.69 | 0.005 |
| `logreg_causal_markov` | `causal_post_smoothed` | 66.0 | `0.8020` | `0.8047` | **`0.8035`** | 0.91 | 0.003 |
| `lda_causal_markov` | `causal_post_smoothed` | 260.0 | `0.7938` | `0.7966` | **`0.7923`** | 0.05 | 0.003 |
| `logreg_causal_ema` | `causal_post_smoothed` | 66.0 | `0.7901` | `0.7920` | **`0.7910`** | 1.27 | 0.002 |
| `lda_shrinkage` | `linear_classifier` | 260.0 | `0.7723` | `0.7747` | **`0.7720`** | 0.05 | 0.001 |
| `logreg_l2_inner_cv` | `linear_classifier` | 66.0 | `0.7205` | `0.7210` | **`0.7212`** | 0.91 | 0.001 |
| `causal_lag3_hgb` | `causal_temporal_clf` | 32.0 | `0.7102` | `0.7133` | **`0.7087`** | 3.82 | 0.085 |
| `random_forest_clf` | `tree_ensemble` | 32.0 | `0.6998` | `0.7019` | **`0.7039`** | 0.32 | 0.009 |
| `hist_gb_clf` | `tree_ensemble` | 32.0 | `0.6641` | `0.6682` | **`0.6685`** | 3.88 | 0.081 |
| `majority_dummy` | `reference_baseline` | 260.0 | `0.0713` | `0.0588` | **`0.0078`** | 0.01 | 0.001 |
