# Task 05C Handoff — Distribution Shift, Extrapolation Diagnostics, and Ridge Reconciliation

**Status: COMPLETE (PASS) on permitted training/development splits only.** No held-out confirmation arrays (HySER subjects `19–20`), no protected `Future_Evaluation_Reserve_Manifest.json` cohorts, and no Task 05B or Task 04 historical outputs were modified or consumed.

---

## 1. Exact Reconciliation of Prior HySER Ridge Configurations

All three prior HySER Ridge MAE figures (`0.35257 V`, `0.07268 V`, and `0.802042 V`) originate from the **identical 512-feature MAV+RMS pipeline** (`250 ms` = `512` samples at `2048 Hz`, WFDB header-scaled Volts, no added filter, `valid[0] = False`), the **identical `StandardScaler(with_mean=True, with_std=True)` fit on training subjects `01–08` (`80` trials, `7,920` valid windows)**, and the **identical `Ridge(..., fit_intercept=True)` formulation**. Every discrepancy is accounted for with `< 1e-12 V` numerical residual:

| Configuration | Prior Artifact / Script | Alpha | Eval Split | Historical MAE (V) | Reproduced Dev MAE (17–18, V) | `||W||_F` | Exact Accounting of Discrepancy |
|---|---|---:|---|---:|---:|---:|---|
| **Task 04 frozen ridge** (also Task 03 validation ridge) | `output/benchmark/hyser_confirmation/execute.py` (`freeze`), `output/task_04_diagnostics/run_diagnostics.py` | `10.0` | Validation `17–18` (`1,980` win) | `0.352568` (`0.35257`) | **`0.352568`** (diff `0.0`) | `0.4439` | Reference baseline (`model.npz` weights matched bit-for-bit, max abs diff `0.0`). |
| **Earlier Task 05 exploratory ridge** (also Task 04 `ridge_alpha1000`) | `output/task_05_methods/run_development_benchmark.py` (L26), `Benchmark_Results.csv` | `1000.0` | Validation `17–18` (`1,980` win) | `0.072682` (`0.07268`) | **`0.072682`** (diff `0.0`) | `0.0691` | **SOLE DIFFERENCE:** `alpha = 1000.0` vs `10.0` (100× stronger L2 penalty on ill-conditioned design $\kappa = 4{,}601.3$, effective rank $= 2.28$). Cuts val MAE by `-0.279886 V` (`-79.38%`). |
| **Task 03 bounded pilot ridge** (`HANDOFF.md`) | `output/benchmark/hyser_confirmation/execute.py` (`confirmation`), `report.py`, `confirmation_instructed_participant.csv` | `10.0` | Historical Confirmation `19–20` (`1,980` win; **NOT opened in 05C**) | `0.802042` (`1.318597` s19 / `0.285488` s20) | **`0.352568`** on permitted val `17–18` | `0.4439` | **SOLE DIFFERENCE vs Task 04 frozen ridge:** Evaluation partition only. Byte-for-byte identical `model.npz` (`alpha = 10.0`); subject 19 experienced larger extrapolation (`1.318597 V`). Confirmation `.npz` arrays were NOT loaded. |

Controlled ablations in `output/task_05c/Ridge_Reconciliation.csv` and `output/task_05c/Ridge_Reconciliation.md` further confirm:
- **Centering / intercept:** Dropping `fit_intercept` changes validation MAE by `< 0.001 V` (not the driver).
- **Aggregation equivalence:** Equal `99` valid windows per trial make pooled window instructed-finger MAE algebraically identical (diff `< 1e-15`) to `report.py`'s equal-trial → equal-session → equal-participant hierarchy.
- **Within-training LOPO (`01–08` only, zero validation/confirmation exposure):** `alpha = 10` yields `0.082068 V` (worst subject `0.189224 V`) vs `alpha = 1000` yielding `0.048890 V` (worst subject `0.071699 V`), proving the regularization sensitivity is intrinsic to cross-participant HD-sEMG ill-conditioning.

---

## 2. Extrapolation & Distribution-Shift Diagnostics Across Permitted Data

Reusable module: `output/task_05c/shift_diagnostics.py` (`FeatureShiftDiagnostics`, `correlate_shift_with_error`, `classify_endpoint_vs_burst`). All reference scalers, regularized covariance precisions, Ridge leverage matrices, PCA-95% subspaces, and kNN references are fit strictly inside training folds.

- **7 permitted training/development datasets analyzed** (`38` fold/group summary rows in `Shift_Diagnostics_Summary.csv`, `54` shift-error correlation rows in `HySER_Shift_Error_Correlation.csv`, `10` rail-vs-burst rows in `Rail_vs_Burst_Diagnostics.csv`):
  1. **HySER 2.0.0** (`dev 01–08 -> 17–18`, within-train 8-fold LOPO `01–08`, and within-train cross-session `s1 -> s2`)
  2. **EMG-1 3ch-ego** (3 verified training recordings, leave-one-recording-out)
  3. **Generic Neuromotor Wrist** (2 verified training recordings, cross-recording)
  4. **ForceBand** (verified training recording, 4 chronological blocks)
  5. **emg2pose** (verified training recording, 4 chronological blocks)
  6. **putEMG** (verified participant 03 force vs gesture training recordings)
  7. **GRABMyo** (verified training trial WFDB int16 digital + physical halves)

### Key Quantitative Findings
- **Strong Shift–Error Explosion Coupling in Linear Models (`alpha = 10`):**
  - On HySER within-training 8-fold LOPO (`01–08` only, exposure-clean): `mahalanobis_reg` correlates at Pearson $r = 0.751$ (tail top-10% vs bottom-50% error explosion ratio = **`8.44×`**), `knn_dist_ratio` at Spearman $\rho = 0.609$ / Pearson $r = 0.728$ (**`10.41×`** explosion), `max_abs_z` at $r = 0.740$ (**`9.60×`**), `pca_orth_residual` (off-manifold SPE) at $r = 0.733$ (**`8.76×`**), and `leverage_alpha1000` at $\log_{10} r = 0.738$ (**`8.89×`**).
  - On HySER dev holdout (`01–08 -> 17–18`): `1,723 / 1,980` (`87.0%`) validation windows exceed `|z| > 10` (`max |z| = 180.95`); all OOD distance metrics correlate strongly with instructed error ($\rho = 0.579\text{–}0.602$, $\log_{10} r = 0.582\text{–}0.664$, tail explosion `2.05×–2.68×`).
  - Cross-dataset confirmation: ForceBand `heldout_block_3` hits `max |z| = 745.5` and `leverage_alpha10_max = 14,135`, causing `alpha = 10` MAE to explode from `~53–74` to `537.35` (`~8×`), while `alpha = 1000` reduces it to `190.66`. Similar out-of-support jumps occur in `putemg_train_p03` (`max |z| = 547.6`), `emg2pose_train` (`max |z| = 45.3`), `generic_neuromotor_wrist` (`max |z| = 20.3`, `knn_ratio_max = 388.5`), and `emg1_3ch_ego` (`max |z| = 12.9`).
- **Near-Rail Digital Endpoint Occupancy vs. Non-Rail Extreme RMS Bursts (`Rail_vs_Burst_Diagnostics.csv`):**
  - Across all `5,120` HySER validation channel-trials (`20` trials × `256` channels), **`100%` touch `±32767`** due to per-channel WFDB full-range encoding, yet median near-rail squared-energy share is only **`0.25%`** (p95 = `0.77%`).
  - Of `64` extreme-RMS (`> 5×` median RMS) HySER channel-trials, **`61` (`95.3%`) are non-rail extreme RMS bursts** (`< 5%` near-rail energy share) and only `3` (`4.7%`) are rail-heavy — confirming extreme amplitude excursions are **not** reducible to digital rail clipping.
  - Consistent with Task 05B `signal_methods.py`, float-stored releases (`forceband_train`, `emg2pose_train`, `generic_neuromotor_wrist`, `putemg_train_p03`) explicitly preserve `None`/`NaN` for digital endpoint occupancy because original hardware ADC rails are unknown, and EMG-1 source QC rail flags are explicitly marked as source-derived estimates rather than hardware saturation truth.

---

## 3. Zero-Leakage Feature Conditioning & Mitigation Benchmark

Reusable module: `output/task_05c/conditioning_benchmark.py` -> full per-fold and aggregate results in `output/task_05c/Conditioning_Shift_Benchmark.csv` (`441` rows across `4` protocols, `21` methods, `7` strategy families; `zero_val_leakage = True`, `force_history = False`, `task_label_input = False` on every row).

### HySER Within-Training 8-Fold LOPO CV (`01–08` only — Exposure-Clean Development Protocol)

| Rank | Method | Family | Eff. Dim | Train Cond (Before → After) | Instructed MAE (V) | RMSE (V) | Corr (`r`) |
|---:|---|---|---:|---|---:|---:|---:|
| 1 | `zclip5_pca_var95_ridge_inner_cv` | `combined_clip_pca` | `18.9` | `4831 → 16.4` | **`0.045679`** | `0.076878` | **`0.717`** |
| 2 | `pca_rank32_ridge_alpha10` | `pca_svd_projection` | `32.0` | `4831 → 16.2` | `0.046304` | `0.078203` | `0.677` |
| 3 | `pca_var90_ridge_alpha10` | `pca_svd_projection` | `19.0` | `4831 → 12.8` | `0.046540` | `0.078753` | `0.685` |
| 4 | `pca_var95_ridge_alpha10` | `pca_svd_projection` | `35.6` | `4831 → 17.1` | `0.046658` | `0.078508` | `0.672` |
| 5 | `pca_rank16_ridge_alpha10` | `pca_svd_projection` | `16.0` | `4831 → 11.7` | `0.046728` | `0.079196` | `0.680` |
| 6 | `zscore_clip_5sd_ridge_alpha1000` | `winsorization_clipping` | `512.0` | `4831 → 4545` | `0.046769` | **`0.074963`** | `0.711` |
| 7 | `quantile_winsor_0.5_99.5_ridge_alpha1000` | `winsorization_clipping` | `512.0` | `4831 → 4550` | `0.046781` | `0.075002` | `0.712` |
| 8 | `standard_ridge_inner_cv` | `standard_zscore` | `512.0` | `4831 → 4831` | `0.046830` | `0.077945` | `0.710` |
| — | `training_mean` (baseline) | `reference_baseline` | `0.0` | `—` | `0.058861` | `0.097381` | `0.016` |
| — | `standard_ridge_alpha10` (baseline) | `standard_zscore` | `512.0` | `4831 → 4831` | `0.082068` | `0.165422` | `0.384` |
| — | `robust_ridge_alpha10` | `robust_median_iqr` | `512.0` | `4831 → 5622` | `0.082918` | `0.168556` | `0.381` |

### Key Methodological Takeaways (Across HySER LOPO, HySER Dev `17–18`, ForceBand, and Neuromotor Wrist)
1. **Robust scaling (`RobustScaler`) alone does NOT prevent linear extrapolation:** On HySER LOPO (`0.082918 V`), HySER dev (`0.352553 V`), ForceBand (`419.90`), and Neuromotor Wrist (`0.3417`), unclipped median/IQR scaling with `alpha = 10` performs equal to or worse than standard z-scoring because it neither bounds extreme test excursions nor reduces feature-matrix ill-conditioning.
2. **Tail Winsorization/clipping + SVD rank reduction + inner-CV L2 shrinkage is consistently effective:** `zclip5_pca_var95_ridge_inner_cv` drops HySER design condition number from `4,831` to `16.4`, ranks #1 on exposure-clean HySER LOPO (`0.045679 V`, `-44.3%` vs `alpha = 10`, `-22.4%` vs `training_mean`, `r = 0.717`), and reaches `0.035488 V` MAE / `0.052524 V` RMSE (`r = 0.493`) on HySER dev `17–18`.
3. **Huber + SVD/clipping under matched privileges:** `pca_rank16_huber_alpha10` achieves the lowest HySER dev `17–18` MAE (`0.034196 V` vs `training_mean` `0.035180 V`, `r = 0.286`), and `zclip5_huber_alpha100` achieves #1 MAE on ForceBand chronological blocks (`60.68` vs `training_mean` `68.33` and `standard_ridge_alpha10` `182.78`). Unconditioned 512-dim Huber (`standard_huber_alpha100`) still suffers from ill-conditioning (`0.3991 V` on dev `17–18`), underscoring that **feature-space conditioning is essential even for robust-loss regressors**.

---

## 4. Verification, Tests, and Preservation Gates

All automated verification commands were executed on Python 3.14.6 (`/Library/Frameworks/Python.framework/Versions/3.14/bin/python3`) without running bare root `pytest`:
- **Existing Task 05B adapter & signal suite:** `66 / 66 PASS` (`PYTHONPATH=output/task_05_methods/vendor/mcap_clean:output/task_05_methods/vendor/pytables:output/task_05_methods python3 -m unittest discover -s output/task_05_methods -p 'test_*.py' -v`)
- **Existing Task 05B.2 timestamp-integrity suite:** `12 / 12 PASS` (`python3 -m unittest discover -s output/task_05b2 -p 'test_*.py' -v`)
- **New Task 05C leakage, reconciliation, diagnostics & preservation suite:** `14 / 14 PASS` (`PYTHONPATH=output/task_05c:output/task_05_methods python3 -m unittest discover -s output/task_05c -p 'test_*.py' -v`)
- **Grand total:** **`92 / 92 PASS (100%)`**
- **Preservation (non-destructive verification in `Completion_Gate.json`):**
  - `637 / 637` Task 04 snapshot files matched exact SHA-256.
  - `15 / 15` checked Task 05B training samples matched exact SHA-256.
  - `Future_Evaluation_Reserve_Manifest.json` SHA-256 unchanged (`5997aa05a8a7629d71340f37c4d18f80ba36ad841dc260bba3541972feb62a96`).
  - Zero Task 05B output artifacts modified or re-run.

---

## 5. Scientific Limitations & Next-Step Guidance

1. HySER validation subjects `17–18` were previously exposed in Tasks 03–04; within-training 8-fold LOPO (`01–08`) provides exposure-clean development comparison, and **neither** establishes fresh independent evaluation.
2. HySER force targets are uncalibrated sensor voltages (V), not physical newtons (N).
3. Digital endpoint occupancy in WFDB int16 records reflects stored encoding bounds, not verified hardware ADC clipping; float-stored releases have unknown original ADC rails.
4. Before any future main benchmark or confirmatory evaluation (Tasks 06–08), pre-register the conditioned pipeline (e.g., train-only Winsorization/z-clipping + SVD variance-retention projection + inner-CV L2/Huber regularization) on a fresh, exposure-audited, participant-disjoint evaluation partition checked by `split_validation.py`.
