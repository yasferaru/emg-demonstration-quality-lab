# Task 05E Handoff — Mathematical Method D5 (Classical Prediction & Causal Temporal Models)

**Status: COMPLETE (PASS) on permitted training/development splits only.** Every model ran under strictly matched sensor-free input privileges (`force_history=False`, `task_label_input=False`, `causal_only=True`, `zero_val_leakage=True`). No HySER confirmation arrays (`19–20`), no protected `Future_Evaluation_Reserve_Manifest.json` cohorts, and no Task 04, 05B, 05C, or 05D outputs were modified or consumed.

---

## 1. Implemented Modules (`output/task_05e/`)

1. **D5 Classical Regressor Suite ([d5_regressors.py](file:///Users/yasmynaferaru/Documents/Codex/2026-11-27/new-chat-3/output/task_05e/d5_regressors.py)):**
   - `TrainOnlyFiniteColumnImputer` + `TrainOnlyConditionedPreprocessor`: drops all-NaN columns (e.g., float-rail `NaN`s or Nyquist-masked `>100 Hz` bands on DB5) and median-imputes partial `NaN`s strictly from `X_train`, then applies train-only `StandardScaler`, symmetric `[-5, +5]` z-clipping, and optional deterministic SVD (`var = 0.95`).
   - Unified `ConditionedD5Regressor` covering all required classical families with group-disjoint inner-CV hyperparameter selection fit strictly on training folds:
     - **Reference baselines:** `training_mean`, `training_median`
     - **Linear & Regularized:** `ridge_inner_cv`, `elastic_net_inner_cv`
     - **Latent-Space:** `pls_inner_cv` (`PLSRegression` fit directly in conditioned z-clipped space)
     - **Kernel:** `svr_linear_inner_cv` (primal `LinearSVR`), `svr_rbf_inner_cv` (`SVR(kernel="rbf")`)
     - **Tree & Ensemble:** `random_forest`, `extra_trees`, `hist_gradient_boosting` (bounded depth/leaf/L2 regularization)

2. **D5 Causal Temporal & Discrete Classifiers ([d5_temporal_classifiers.py](file:///Users/yasmynaferaru/Documents/Codex/2026-11-27/new-chat-3/output/task_05e/d5_temporal_classifiers.py)):**
   - `build_causal_lag_features(X, trial_ids, n_lags=3, pad_mode="edge")`: stacks `[t-L, ..., t]` strictly inside contiguous `trial_ids` segments with verified zero cross-trial lag bleed and zero future-frame lookahead (`verify_causal_lag_boundaries`).
   - `ConditionedD5Classifier`: covers `majority_dummy`, `logreg_l2_inner_cv`, `lda_shrinkage`, `random_forest_clf`, and `hist_gb_clf`, paired with causal lag-3 stacking (`causal_lag3_*`) and two strictly train-fit causal post-smoothers that reset at every trial boundary:
     - `TrainOnlyCausalEMASmoother` (inner-CV tuned $\gamma$)
     - `TrainOnlyCausalMarkovFilter` (train-estimated transition matrix $T$ + strictly causal forward filtering).

---

## 2. Cross-Dataset Benchmark Findings (`D5_Classical_Benchmark.csv`, `D5_Model_Comparison_Summary.md`)

Evaluated across **473 per-fold & aggregate rows spanning 8 protocols and 6 permitted datasets**:

### Continuous Regression Highlights
- **HySER 2.0.0 — Exposure-Clean 8-Fold LOPO (`01–08`):**
  - **Best MAE & `R²`:** `svr_rbf_inner_cv` on conditioned D2 (`MAE = 0.04353 V`, `RMSE = 0.07343 V`, `r = 0.715`, `R² = 0.447`; `-26.0%` vs `training_mean` `0.05886 V`).
  - **Best causal temporal:** `causal_lag3_hist_gradient_boosting` (`MAE = 0.04378 V`, `R² = 0.392`) and `causal_lag3_ridge_inner_cv` (**highest `r = 0.735`**, `MAE = 0.04484 V`, improving over non-lagged `ridge_inner_cv` `0.04568 V`).
  - `pls_inner_cv` on `D1_D2_D3_D4_combined` achieves `0.04529 V` (`r = 0.723`, `R² = 0.416`).
- **HySER 2.0.0 — Permitted Dev Validation (`01–08 -> 17–18`, severe distribution shift):**
  - Bounded-depth tree ensembles outperform all linear/kernel methods AND beat `training_mean` (`0.03518 V`) by ~9%: `random_forest` (**`MAE = 0.03189 V`**, `r = 0.550`, `R² = 0.277`), `hist_gradient_boosting` (**`MAE = 0.03205 V`**, `RMSE = 0.05039 V`, **`R² = 0.285`**), `causal_lag3_hist_gradient_boosting` (`0.03215 V`), and `extra_trees` (`0.03232 V`, **`r = 0.661`**).
  - **Key scientific insight:** Piecewise-constant bounded tree leaves inherently cap extrapolation under severe cross-subject EMG amplitude shifts where linear/kernel predictors remain vulnerable to tail excursions.
- **ForceBand (`forceband_train_4block_cv`, full raw 1000 Hz D1–D4):**
  - `causal_lag3_hist_gradient_boosting` achieves **`MAE = 30.45`**, `RMSE = 65.39`, **`r = 0.762`**, **`R² = 0.561`** (`-55.4%` vs `training_mean` `68.33`, `-23.5%` vs non-lagged `ridge_inner_cv` `39.79`).
- **Generic Neuromotor Wrist (2-recording cross-recording CV) & emg2pose (20-DoF 4-block CV):**
  - On 2-recording cross-recording wrist angles, bounded `extra_trees` (`0.24003`) and `random_forest` (`0.24203`) are the most shift-resilient models near `training_mean` (`0.23541`), whereas linear models degrade to `0.255–0.260`. On `emg2pose` 20-DoF kinematics, `random_forest` (`0.04335`, `r = 0.968`, `R² = 0.936`) and `ridge_inner_cv` (`0.04345`, `R² = 0.936`) track near the low-variance median baseline (`0.04318`).

### Discrete & Causal Temporal Classification Highlights (3-Fold Repetition-Disjoint CV, Training Subject 1)
Causal temporal modeling (`causal_lag3_*` and train-fit `causal_markov` / `causal_ema`) occupies **all top-5 ranks across every classification benchmark**:
- **NinaPro DB5 (200 Hz, Nyquist-guarded) — 12-Class Active Gestures:** `logreg_causal_ema` (**`81.05%` Acc / `0.8125` Macro-F1**, `+9.65` F1 over `logreg_l2_inner_cv` `0.7160`) and `causal_lag3_lda` (`0.8044` Macro-F1, `+6.15` over `lda_shrinkage` `0.7429`).
- **NinaPro DB5 (200 Hz, Nyquist-guarded) — 13-Class Rest+Gesture Phase:** `logreg_causal_markov` (**`79.63%` Acc / `0.7951` Macro-F1**, `+6.44` F1 over `logreg_l2_inner_cv` `0.7307`) and `causal_lag3_lda` (`0.7886` Macro-F1).
- **NinaPro DB2 (2000 Hz) — 17-Class Active Gestures:** `causal_lag3_lda` (**`82.53%` Acc / `0.8273` Macro-F1**, `+5.53` over `lda_shrinkage` `0.7720`), `causal_lag3_logreg` (`0.8065` Macro-F1), and `logreg_causal_markov` (`0.8035` Macro-F1).

---

## 3. Tests & Preservation Gates

Executed on Python 3.14.6 (`/Library/Frameworks/Python.framework/Versions/3.14/bin/python3`) without bare root `pytest`:
- **Existing suites (`107 / 107 PASS`):** `66` Task 05B + `12` Task 05B.2 + `14` Task 05C + `15` Task 05D.
- **New Task 05E suite (`10 / 10 PASS`):** zero-leakage NaN imputer, validation-poisoning immunity & deterministic repeatability across all 10 regressors and 8 classifier/smoother configurations, strict causal lag & EMA/Markov trial-boundary assertions, and non-destructive preservation checks.
- **Grand total:** **`117 / 117 PASS (100%)`**
- **Preservation (`Completion_Gate.json`):** `637 / 637` Task 04 snapshot files, `15 / 15` checked training samples, `Future_Evaluation_Reserve_Manifest.json` SHA-256, `12 / 12` Task 05C artifacts, and `12 / 12` Task 05D artifacts all verified unchanged.
