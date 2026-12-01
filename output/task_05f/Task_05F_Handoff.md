# Task 05F Handoff — Mathematical Methods D6–D7 (Biomechanics & Motor-Unit BSS)

**Status: COMPLETE (PASS) on permitted training/development splits only.** Every biomechanical transformer, motor-unit unmixing matrix, and predictive readout ran under strictly matched sensor-free input privileges (`force_history=False`, `task_label_input=False`, `causal_only=True`, `zero_val_leakage=True`). No HySER confirmation arrays (`19–20`), no protected `Future_Evaluation_Reserve_Manifest.json` cohorts, and no Task 04, 05B, 05C, 05D, or 05E outputs were modified or consumed.

---

## 1. Implemented Modules (`output/task_05f/`)

1. **D6 — Biomechanical & Neuromuscular Activation Dynamics ([d6_biomechanics.py](file:///Users/yasmynaferaru/Documents/Codex/2026-11-27/new-chat-3/output/task_05f/d6_biomechanics.py)):**
   - **Causal Envelope & Twitch Dynamics:** `causal_raw_to_envelope` applies causal full-wave rectification and single-pole low-pass filtering ($f_c \approx 6\text{ Hz}$); `apply_causal_emd_lag` introduces strictly causal electromechanical delay shifting with edge padding inside contiguous trial segments.
   - **Second-Order Discrete Excitation Recursion:** `causal_second_order_excitation` implements the critically damped Zajac/Buchanan discrete recursion $u(t) = \alpha e(t) - \beta_1 u(t-1) - \beta_2 u(t-2)$ with explicit unit-DC-gain normalization ($\alpha = 1 + \beta_1 + \beta_2$) and deterministic resets at every trial boundary.
   - **Buchanan Nonlinear Activation Shaping:** `nonlinear_muscle_activation` maps bounded excitation $u(t) \in [0, 1]$ to nonlinear muscle activation $a(t) = (e^{A u(t)} - 1) / (e^A - 1) \in [0, 1]$ with train-only percentile MVC proxy normalization (`q_mvc`, `q_rest`) and causal activation velocity (`causal_activation_velocity`).
   - **Synergies, Co-Contraction & Phenomenological Readout:** `TrainOnlyBiomechanicsTransformer` fits non-negative matrix factorization (`NMF`) muscle synergies strictly on training folds, computes agonist-antagonist co-contraction index (`CCI`) and net directional drive from opposing synergy groups, and pairs with `D6BiomechanicsRegressor` (group-disjoint inner-CV selection over shape $A$, causal EMD lag, and Ridge / non-negative Hill-type readout).
   - **Explicit Identifiability Disclaimer (`D6_IDENTIFIABILITY_LIMITATIONS`):** Electrode-to-muscle anatomical mapping, tendon/joint moment arms, true MVC calibration, and force sensor N/V gain constants are unverified in source metadata; D6 is explicitly documented as a phenomenological, bounded causal neuromuscular dynamical model rather than a calibrated musculoskeletal inverse solver.

2. **D7 — Blind Source Separation & Motor-Unit Decomposition ([d7_motor_unit.py](file:///Users/yasmynaferaru/Documents/Codex/2026-11-27/new-chat-3/output/task_05f/d7_motor_unit.py)):**
   - **Causal Spatiotemporal Extension & Regularized Whitening:** `causal_spatiotemporal_extend` builds strictly causal delayed observation vectors `[t, t-1, ..., t-R]` (zero future-sample lookahead), followed by train-only mean centering, symmetric covariance eigendecomposition with eigenvalue floor regularization, and exact top-`k` whitening projection.
   - **Convolutive / Spatial FastICA & Spike-Train Proxy Extraction:** `TrainOnlyMotorUnitDecomposer` fits deterministic `FastICA(whiten=False)` (`logcosh` or `cube` contrast) strictly on training folds, orients putative source skewness, applies squared/signed peak enhancement, and learns train-only 1D 2-means peak/noise thresholds (`_fit_1d_two_means_threshold`) to extract:
     - Internal separation quality metrics: Silhouette score (`SIL`) and Pulse-to-Noise Ratio (`PNR` in dB via `compute_pnr_db`), plus high-confidence unit counts (`SIL >= 0.85` and `PNR >= 20 dB`).
     - Per-window neural-drive descriptors: mean firing-rate proxies, inter-spike interval variability (`CoV(ISI)`), peak amplitude summaries, and cumulative spike train (`CST`) rate/energy.
   - **Explicit Surface-BSS Disclaimer (`D7_DECOMPOSITION_DISCLAIMER`):** `SIL` and `PNR` measure internal peak-vs-background separability of putative surface-BSS pulse trains and do NOT verify intramuscular motor-unit identity. Fixed training-fold unmixing vectors remain sensitive to inter-subject electrode placement shifts.

---

## 2. Cross-Dataset Verification & Predictive Benchmarks

### Cross-Dataset Structural & Quality Verification ([D6_D7_Dataset_Verification.csv](file:///Users/yasmynaferaru/Documents/Codex/2026-11-27/new-chat-3/output/task_05f/D6_D7_Dataset_Verification.csv))
All **9 / 9 branches across 8 permitted datasets PASS** with **`0` unexpected NaNs** and `d6_activation_bounds_0_1_ok = True` across every HD-sEMG and sparse wearable geometry:
- **HD-sEMG & Multi-Ring:** `HySER 2.0.0` (`256ch`, 2048 Hz: D6 dim `278`, mean `SIL=0.947`, max `0.970`, mean `PNR=20.4 dB`, `6` high-conf units), `GRABMyo` (`28ch`, 2048 Hz: mean `SIL=0.943`, max `PNR=25.2 dB`, `4` high-conf units), `putEMG` (`24ch`, 5120 Hz: mean `SIL=0.936`, max `PNR=28.8 dB`, `2` high-conf units).
- **Wearable & Sparse Arrays:** `ForceBand` (`8ch`, 1000 Hz: mean `SIL=0.996`, mean `PNR=21.0 dB`, `6` high-conf units), `emg2pose` (`16ch`, 2000 Hz: max `SIL=0.994`, max `PNR=27.5 dB`, `2` high-conf units), `EMG-1 3ch-ego` (`6ch`, ~2132 Hz: mean `SIL=0.960`, mean `PNR=21.0 dB`, `6` high-conf units), `EMG-1 8ch-mocap` (`8ch`, 2000 Hz: mean `SIL=0.956`, mean `PNR=22.1 dB`, `6` high-conf units), `NinaPro DB2` (`12ch`, 2000 Hz: mean `SIL=0.964`, mean `PNR=19.7 dB`, `4` high-conf units), `NinaPro DB5` (`16ch`, 200 Hz: mean `SIL=0.998`, mean `PNR=34.3 dB`, `8` high-conf units).

### Permitted Predictive Benchmarks ([D6_D7_Benchmark.csv](file:///Users/yasmynaferaru/Documents/Codex/2026-11-27/new-chat-3/output/task_05f/D6_D7_Benchmark.csv), [D6_D7_Summary.md](file:///Users/yasmynaferaru/Documents/Codex/2026-11-27/new-chat-3/output/task_05f/D6_D7_Summary.md))
Evaluated across **154 per-fold & aggregate rows spanning 5 permitted protocols and 4 datasets**:
- **HySER 2.0.0 — Exposure-Clean 8-Fold LOPO (`01–08`):**
  - `D2_D6_D7_fused_hgb` achieves best **MAE = `0.04427 V`** (`RMSE = 0.07497 V`, `r = 0.694`, `R² = 0.422`), improving over `D2_baseline_ridge` (`0.04568 V`, `R² = 0.391`).
  - `D6_biomechanics_hill_ridge` alone achieves `MAE = 0.04534 V` along with the **best `RMSE = 0.07361 V`**, **highest `r = 0.745`**, and **highest `R² = 0.445`**.
  - `D6_D7_combined_ridge` achieves `0.04484 V` (`r = 0.736`, `R² = 0.410`); compact 26-dim `D7_envelope_bss_ridge` reaches `0.04597 V` (`r = 0.711`).
- **HySER 2.0.0 — Permitted Dev Validation (`01–08 -> 17–18`, severe distribution shift):**
  - `D6_D7_combined_hgb` sets a **new best HySER dev MAE = `0.03039 V`** (`RMSE = 0.04771 V`, `r = 0.606`, **`R² = 0.359`**), improving `-13.6%` vs `training_mean` (`0.03518 V`) and surpassing Task 05E's best dev model (`random_forest`, `0.03189 V`).
  - `D2_D6_D7_fused_hgb` reaches `0.03089 V` (`R² = 0.345`), and 26-dim `D7_envelope_bss_ridge` reaches **`0.03195 V`** (`RMSE = 0.04930 V`, **highest `r = 0.623`**, `R² = 0.315`), substantially outperforming 512-dim `D2_baseline_ridge` (`0.03549 V`, `r = 0.493`, `R² = 0.223`).
  - **Scientific insight:** D6's train-only MVC proxy + bounded `[0, 1]` Buchanan activation + causal twitch smoothing and D7's burst-bounded independent neural-drive projections compress extreme cross-subject amplitude shifts before readout.
- **ForceBand (`forceband_train_4block_cv`, raw 1000 Hz):**
  - `D1_D4_D6_D7_fused_hgb` reaches **`MAE = 38.716`** (`RMSE = 74.627`, `r = 0.729`, `R² = 0.420`) and `D1_D4_D6_D7_fused_ridge` reaches `39.284` (`RMSE = 70.271`, `R² = 0.353`), both improving over `D1_D4_baseline_ridge` (`39.791`, `R² = 0.349`).
- **emg2pose (`emg2pose_train_4block_20dof_cv`, raw 2000 Hz):**
  - `D1_D4_D6_D7_fused_ridge` achieves **`MAE = 0.04334`** (`RMSE = 0.07323`, `r = 0.968`, `R² = 0.936`), edging out `D1_D4_baseline_ridge` (`0.04345`).
- **NinaPro DB5 (`ninapro_db5_s1_12class_active_3fold_rep_cv`, raw 200 Hz):**
  - `D1_D4_D6_D7_fused_logreg_causal_ema` reaches **`80.71%` Acc / `0.8089` Macro-F1**.
  - Compact 45-dim **`D6_biomechanics_lda` alone reaches `78.70%` Acc / `0.7852` Macro-F1**, outperforming 342-dim `D1_D4_baseline_lda` (`74.32%` Acc / `0.7429` Macro-F1) by **`+4.23` Macro-F1 points**.

---

## 3. Tests & Preservation Gates

Executed on Python 3.14.6 (`/Library/Frameworks/Python.framework/Versions/3.14/bin/python3`) without bare root `pytest`:
- **Existing suites (`117 / 117 PASS`):** `66` Task 05B + `12` Task 05B.2 + `14` Task 05C + `15` Task 05D + `10` Task 05E.
- **New Task 05F suite (`11 / 11 PASS`, [test_task_05f.py](file:///Users/yasmynaferaru/Documents/Codex/2026-11-27/new-chat-3/output/task_05f/test_task_05f.py)):** D6 twitch stability, trial-boundary resets, `[0, 1]` activation bounds, zero validation leakage; D7 synthetic 3-motor-unit spike-train recovery (`SIL >= 0.85`, `PNR >= 20 dB`, `high_conf >= 2`, firing-rate `r > 0.70`), strictly causal spatiotemporal extension (zero future leak), zero validation leakage & burst bounding; and non-destructive preservation checks.
- **Grand total:** **`128 / 128 PASS (100%)`**
- **Preservation ([Completion_Gate.json](file:///Users/yasmynaferaru/Documents/Codex/2026-11-27/new-chat-3/output/task_05f/Completion_Gate.json)):** `637 / 637` Task 04 snapshot files, `15 / 15` checked training samples, `Future_Evaluation_Reserve_Manifest.json` SHA-256, `12 / 12` Task 05C artifacts, `12 / 12` Task 05D artifacts, and `9 / 9` Task 05E artifacts all verified unchanged.
