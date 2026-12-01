# Task 05D Handoff — Mathematical Methods D1–D4 (Signal Integrity, Time-Domain, Spectral, and Spatial Features)

**Status: COMPLETE (PASS) on permitted training/development splits only.** No held-out confirmation partitions (HySER subjects `19–20`), no protected `Future_Evaluation_Reserve_Manifest.json` cohorts, and no Task 04, Task 05B, or Task 05C outputs were modified or consumed.

---

## 1. Implemented D1–D4 Feature Modules (`output/task_05d/`)

All modules are vectorized, deterministic, documented for amplitude/rate scaling, and fit all data-dependent thresholds/spatial transforms strictly inside training folds (`zero_val_leakage=True`):

1. **D1 — Signal Integrity & Artifact-Sensitivity ([d1_signal_integrity.py](file:///Users/yasmynaferaru/Documents/Codex/2026-11-27/new-chat-3/output/task_05d/d1_signal_integrity.py)):**
   - Per-channel & array-level descriptors: `digital_endpoint_occupancy`, `near_rail_energy_share`, `max_flatline_run_frac`, `stuck_sample_ratio`, `zero_variance_flag`, `kurtosis`, `crest_factor`, `mad_peak_ratio`, `impulsive_burst_energy_ratio`, `non_rail_burst_energy_ratio`, `baseline_drift_ratio` (`<20 Hz`), `mains_hum_50hz_ratio` & `mains_hum_60hz_ratio` (fundamental + harmonics guarded by Nyquist), `channel_dropout_flag`, `mean_abs_cross_channel_corr`, `array_corr_collapse_rate`, and `spatial_outlier_channel_score`.
   - **Scientific safeguards:** Integer endpoint occupancy and near-rail energy share are computed ONLY when integer digital arrays are provided; float-stored releases explicitly return `NaN`. Digital endpoint occupancy reflects stored encoding limits only, NOT verified hardware ADC saturation.
   - **Synthetic corruption sensitivity audit (`D1_Synthetic_Corruption_Sensitivity.csv`):** All **9/9** fault-severity scenarios across HySER training WFDB int16 (`s01`) and ForceBand training float32 (`rail_clipping`, `rail_clipping_energy`, `flatline_dropout`, `mains_hum_50hz`, `mains_hum_60hz`, `impulsive_motion_spikes`, and `gaussian_noise_decorrelation`) achieved exact monotonic directional response (`Spearman = ±1.0`, `monotonic_pass = True`).

2. **D2 — Time-Domain EMG Descriptors ([d2_time_domain.py](file:///Users/yasmynaferaru/Documents/Codex/2026-11-27/new-chat-3/output/task_05d/d2_time_domain.py)):**
   - Classic & extended Hudgins / Phinyomark features: `mav`, `rms`, `wl`, `zc`, `ssc`, `iemg`, `var`, `log_det`, `wamp`, and normalized order-3 `perm_entropy` (`[0, 1]`, strictly scale-invariant).
   - `D2TimeDomainExtractor` fits per-channel ZC, SSC, and WAMP noise-deadband thresholds strictly on training windows (`1.4826 * median(MAD(diff(x)))`).
   - **Exact Task 05C equivalence:** Verified bit-for-bit agreement (`max_abs_diff = 0.0 < 1e-14`) between D2 MAV/RMS computed from HySER raw WFDB (`smoke/1dof_raw_finger1_sample1`) and Task 05C's reconciled `derived/s01_d1_f1_sample1.npz` across all 100 windows and 99 valid windows.

3. **D3 — Spectral & Time-Frequency Descriptors ([d3_spectral.py](file:///Users/yasmynaferaru/Documents/Codex/2026-11-27/new-chat-3/output/task_05d/d3_spectral.py)):**
   - Welch Hann-windowed PSD features: `mnf`, `mdf`, `pkf`, `ttp`, normalized `spectral_entropy`, `sef90`, `sef95`, and physiological sub-band ratios (`low_lt20`, `semg_20_150`, `high_150_450`).
   - **Nyquist & short-window guards:** Automatically clamps `effective_nperseg = min(T, nperseg)`, caps sub-band upper edges at `fs / 2`, and returns explicit `NaN` when a band's lower edge `>= fs / 2` (verified on NinaPro DB5 at `fs = 200 Hz`, Nyquist = `100 Hz`, `T = 50`). Parseval energy consistency verified to `< 5.1e-15` max relative error across all 13 verified dataset branches.

4. **D4 — Spatial, Inter-Channel & Manifold Descriptors ([d4_spatial.py](file:///Users/yasmynaferaru/Documents/Codex/2026-11-27/new-chat-3/output/task_05d/d4_spatial.py)):**
   - Intrinsic per-window spatial organization: `cov_top1/3/5_ratio`, `cov_participation_ratio`, `cov_logdet_reg`, `cov_cond_reg`, `corr_mean_abs_offdiag`, `corr_effective_rank`, 1D channel-index `spatial_centroid_index` / `spatial_spread_index`, optional 2D grid centroid/spread, graceful `C == 1` fallback, and explicit `geometry_verified` metadata flag.
   - `TrainOnlyConditionedSpatialFilter`: supports `spatial_pca`, `whitened_pca`, and `supervised_csp` fit strictly inside training folds with Task 05C pre-clipping (`[-5, +5]` z-clip) and post-projection train-quantile clipping (`[0.5%, 99.5%]`), strictly bounding out-of-support validation bursts.

---

## 2. Cross-Dataset Real-Data Verification (`D1_D4_Dataset_Verification.csv`)

Verified across **13 permitted training branches spanning all 12 accessible Task 05B datasets** (`HySER 2.0.0`, `ForceBand`, `emg2pose`, `EMG-1 3ch-ego`, `EMG-1 8ch-mocap`, `Generic Neuromotor Wrist`, `putEMG`, `GRABMyo`, and `NinaPro DB2, DB5, DB6, DB7, DB8`):
- **13 / 13 PASS**, **`0` unexpected NaNs** across all D1–D4 outputs, and **max Parseval relative error = `5.05e-15`**.
- **Expected NaNs strictly respected:** Float-stored releases produce exact expected `NaN` counts on integer digital-rail metrics; NinaPro DB5 (`200 Hz`, `T = 50`) produces exact `256` expected `NaN` values on `band_ratio_high_150_450` (`150 Hz >= 100 Hz` Nyquist).
- **Notable real-data diagnostics surfaced by D1–D4:** NinaPro DB6 dead all-zero channels (`mean_flatline_run_frac = 1.0`), putEMG strong 50 Hz mains hum (`mean_mains_50hz_ratio = 0.642`, `MDF = 50.8 Hz`), ForceBand strong `<20 Hz` baseline/motion share (`0.838`), and HySER 256-ch spatial redundancy (`mean_cov_participation_ratio = 6.33`, `d4_pca95_rank = 7`).

---

## 3. Feature-Block Predictive Integration (`D1_D4_HySER_Dev_Summary.csv`)

Evaluated under matched sensor-free input privileges (`force_history = False`, `task_label_input = False`, `zero_val_leakage = True`) using the Task 05C conditioned inner-CV Ridge pipeline:
- **HySER Exposure-Clean 8-Fold LOPO (`01–08` only, derived 250 ms MAV/RMS envelopes):**
  - `D4_whitened_spatial_pca24` (`TrainOnlyConditionedSpatialFilter` on 256-ch RMS): **`0.045594 V` MAE** (`RMSE = 0.076613 V`, `r = 0.706`) — best overall, slightly improving on Task 05C's `D2_reconciled_mav_rms` (`0.045679 V`, `r = 0.717`) and beating `reference_training_mean` (`0.058861 V`) by `-22.5%`.
  - `D1_D2_D3_D4_combined`: `0.045917 V` MAE (`RMSE = 0.076204 V`, `r = 0.712`).
- **HySER Permitted Dev Split (`01–08 -> 17–18`, previously development-exposed):**
  - `D1_envelope_integrity` (`0.034888 V`) and `D3_causal_envelope_spectral` (`0.035041 V`) edge past `reference_training_mean` (`0.035180 V`), while `D2_reconciled_mav_rms` (`0.035488 V`, `RMSE = 0.052524 V`, `r = 0.493`) and `D1_D2_D3_D4_combined` (`0.036286 V`, `RMSE = 0.052622 V`, `r = 0.487`) preserve strong correlation with zero extrapolation blowup.
- **Full Raw-Waveform D1–D4 End-to-End Check on ForceBand (`1000 Hz`, 4 chronological blocks):**
  - `reference_training_mean`: MAE `68.33` -> `D2_raw_hudgins_phinyomark`: `59.93` -> `D3_raw_welch_spectral`: `43.25` -> `D4_raw_intrinsic_and_csp`: `42.34` -> **`D1_D2_D3_D4_raw_combined`: `39.79` MAE (`-41.8%` vs mean, `RMSE = 71.56`, `r = 0.717`)**.

---

## 4. Tests & Preservation Verification

Executed on Python 3.14.6 (`/Library/Frameworks/Python.framework/Versions/3.14/bin/python3`) without running bare root `pytest`:
- **Existing Task 05B adapter & signal suite:** `66 / 66 PASS`
- **Existing Task 05B.2 timestamp suite:** `12 / 12 PASS`
- **Existing Task 05C shift/reconciliation suite:** `14 / 14 PASS`
- **New Task 05D invariants, fault-sensitivity, leakage & preservation suite:** `15 / 15 PASS`
- **Grand total:** **`107 / 107 PASS (100%)`**
- **Non-destructive preservation (`Completion_Gate.json`):** `637 / 637` Task 04 snapshot files matched, `15 / 15` checked training samples matched, `Future_Evaluation_Reserve_Manifest.json` SHA-256 unchanged, and all `12 / 12` Task 05C pinned artifacts unchanged.
