# method-benchmark — Comprehensive Cross-Method Scientific Synthesis Report (D1–D7 & L1–L6)

This report consolidates all executable method implementations, permitted-split benchmarks, shift/extrapolation diagnostics, and live 13-family cross-method verifications completed across **the method benchmark through 05L**. Every row in `Unified_Benchmark_Master.csv` (`324` schema-validated aggregate rows) strictly satisfies `force_history=False`, `task_label_input=False`, `causal_only=True`, `zero_val_leakage=True`, and `external_checkpoint_used=False`, with zero exposure of HySER confirmation subjects (`19–20`) or protected `Future_Evaluation_Reserve_Manifest.json` cohorts.

---

## 1. End-to-End 13-Family Method Matrix (`D1`–`D7` & `L1`–`L6`)

| Family | Method Name | Paradigm | Origin | Module | Causality Guarantee | Zero-Leakage Control |
|---|---|---|---|---|---|---|
| **`D1`** | Signal Integrity & Artifact-Sensitivity Features | `mathematical` | `05D` | `src/emgqlab/methods/d1_signal_integrity.py` | Per-window causal statistics; float-rail NaN guard; zero future window access | Train-only conditioned Ridge/imputer readout |
| **`D2`** | Time-Domain Hudgins/Phinyomark Descriptors | `mathematical` | `05D` | `src/emgqlab/methods/d2_time_domain.py` | Per-window causal waveform statistics; exact match (<1e-14) to HySER MAV/RMS | Train-only MAD noise-deadband thresholds (ZC/SSC/WAMP) |
| **`D3`** | Nyquist-Guarded Welch Spectral & Sub-Band Features | `mathematical` | `05D` | `src/emgqlab/methods/d3_spectral.py` | Per-window Hann-windowed Welch PSD with Nyquist guard (<5.1e-15 Parseval err) | Train-only imputer + conditioned readout |
| **`D4`** | Spatial Organization & Conditioned Manifold Filters | `mathematical` | `05D` | `src/emgqlab/methods/d4_spatial.py` | Per-window spatial covariance/correlation + train-fit spatial projections | Train-only zClip[-5,5] -> PCA/Whitened-PCA/CSP -> train quantile clip |
| **`D5`** | Classical Regressors & Causal Temporal Lag/Markov Classifiers | `mathematical` | `05E` | `src/emgqlab/methods/d5_regressors.py` | Strictly causal within-trial lags [t-L..t] and trial-reset EMA/Markov filters | Train-only imputer/scaler/zClip/SVD + group-disjoint inner-CV selection |
| **`D6`** | Phenomenological Hill-Type Neuromuscular Activation Dynamics | `mathematical` | `05F` | `src/emgqlab/methods/d6_biomechanics.py` | Causal 2nd-order discrete Zajac/Buchanan recursion + trial-boundary resets | Train-only MVC proxy quantiles, NMF synergies, and inner-CV shape/EMD |
| **`D7`** | Convolutive/Spatial FastICA Motor-Unit BSS Proxy | `mathematical` | `05F` | `src/emgqlab/methods/d7_motor_unit.py` | Strictly causal delayed extension [t..t-R] (zero future lookahead) | Train-only regularized whitening, FastICA unmixing, and 2-means peak thresholds |
| **`L1`** | Causal EMG2Force Spectrogram Transformer | `learned` | `05G` | `src/emgqlab/methods/l1_spectrogram_transformer.py` | Left-padded causal STFT + explicit upper-triangular mask (max_diff == 0.0) | Train-only spectrogram normalizer + zClip[-5,5] + inner-fold early stopping |
| **`L2`** | Causal Dilated TCN & Unidirectional GRU/LSTM | `learned` | `05G` | `src/emgqlab/methods/l2_tcn_rnn.py` | Left-padded dilated convs + per-timestep norm / unidirectional RNN + trial resets | Train-only normalizer + zClip[-5,5] + inner-fold early stopping |
| **`L3`** | Causal EMGFormer Residual Multimodal / Vision Fusion | `learned` | `05H` | `src/emgqlab/methods/l3_emgformer_fusion.py` | Causal self- & cross-attention + exact zero-gate EMG-only fallback on NaN/drop | Train-only EMG & aux normalizers + modality dropout (p=0.25) |
| **`L4`** | TinyMyo Masked EMG Autoencoder & Causal Downstream Transfer | `learned` | `05H` | `src/emgqlab/methods/l4_tinymyo_masked.py` | RoPE Transformer with enforced upper-triangular causal mask in downstream inference | Self-supervised MAE pretrained strictly on unlabeled training-fold EMG |
| **`L5`** | Causal Neuromotor Population Backbone & FiLM+LoRA Personalizer | `learned` | `05I` | `src/emgqlab/methods/l5_neuromotor_personalization.py` | Causal conv + upper-triangular Transformer; exact K=0 zero-shot identity | Frozen population backbone + fail-closed cal/eval trial-ID disjointness |
| **`L6`** | Causal Force-Aware Optimal-Transport Conditional Flow Matcher | `learned` | `05I` | `src/emgqlab/methods/l6_force_flow_matching.py` | Causal conditioner + left-padded causal vector field + deterministic Heun/Euler ODE | Train-only normalizers & target scalers; offline trajectory decoding only |

---

## 2. Cross-Domain Head-to-Head Performance Synthesis (Permitted Splits Only)

### 2.1 Flagship Cross-Method Progression Across Core Protocols (`K = 0` Zero-Shot vs. `K > 0` Few-Shot)

| Protocol (Dataset / Units) | Historical / Naive Baseline | Best Mathematical (`D1`–`D7`) | Best Learned Zero-Shot (`L1`–`L6`, `K=0`) | Best Adapted / Multimodal (`L3` / `L5 K>0`) | Net Gain vs. Baseline |
|---|---|---|---|---|---|
| **HySER 2.0.0 Dev Shift** (`01–08 -> 17–18`, Volts) | original HySER diagnostics Frozen Ridge `α=10`: **`0.35257 V`**; Train Mean: `0.03518 V` | `D6_D7_combined_hgb`: **`0.03039 V`** (`R²=0.359`, `r=0.606`) | **`L6_FlowMatch_Det_Heun8`**: **`0.02579 V`** (`RMSE=0.04109`, **`R²=0.524`**, `r=0.765`); `L1`: `0.02948 V` | `L5_ZeroShot_Full20`: `0.02953 V` (`d1->d2` shift limits `K>0` gain on `17–18`) | **`-26.7%`** vs. train mean; `-27.3%` vs. train-only conditioned Ridge (`zClip5+PCA95`, `0.03549 V`). The frozen unconditioned Ridge (`0.35257 V`, 10× the mean) is a diagnostic failure, not a baseline |
| **HySER 2.0.0 Exposure-Clean LOPO** (`01–08`, Volts) | Ridge `α=10`: `0.08207 V`; Train Mean: `0.05886 V` | `D5 svr_rbf_inner_cv`: **`0.04353 V`** (`R²=0.447`); `D2_D6_D7_fused_hgb`: `0.04427 V` | **`L6_FlowMatch_Det_Heun8`**: **`0.03443 V`** (`RMSE=0.06001`, **`R²=0.628`**, `r=0.844`) | `L5_Personalize_K5` (`d1->d2`): **`0.04613 V`** (`K=1`: `R²=0.384` vs `K=0` `0.284`) | **`-41.5%`** vs. train mean; `-24.6%` vs. train-only conditioned Ridge (`0.04568 V`) |
| **ForceBand** (`4-block CV`, 1000 Hz, Native Units) | Train Mean: `68.332`; Ridge `α=10`: `182.78` | `D5 causal_lag3_hgb`: **`30.446`** (`R²=0.561`, `r=0.762`); `D1_D4_D6_D7_hgb`: `38.716` | **`L6_FlowMatch_Det_Heun8`**: **`21.853`** (`RMSE=48.624`, **`R²=0.587`**, `r=0.775`); `L1`: `28.607` | `L3_EMGFormer_RGBFusion` (`30Hz RGB+EMG`): **`25.101`** (`RMSE=51.978`, `25.314` if vision dropped) | **`-68.0%`** vs. Mean (`-28.2%` vs. `causal_lag3_hgb`) |
| **emg2pose** (`4-block 20-DoF CV`, 2000 Hz, Radians) | **Train Median: `0.04318`** (best MAE on this protocol) | `D1_D4_D6_D7_fused_ridge`: `0.04334` (per-DoF `R²=-0.499`) | `L2a_CausalEMGTCN`: `0.04469` (per-DoF `R²=-0.592`); `L6_Ens8`: `0.04807` | N/A (single-modality clip) | **Negative result:** no method beat the training median; per-DoF `R²` < 0 for all 21 models (pooled `R²≈0.93` is matched by a constant predictor) |
| **NinaPro DB5** (`12-class 3-fold Rep CV`, 200 Hz) | Majority Dummy: `0.0145` F1 | **`D5 logreg_causal_ema`**: **`0.8125`** Macro-F1 (`81.05%` Acc); `D6_lda` alone: `0.7852` | `L3_EMGFormer_EMGOnly`: **`0.8011`** Macro-F1 (`81.86%` Acc); `L4_Scratch`: `0.7123` | **`L3_GloveIMUFusion_Clean`**: **`0.9110`** Macro-F1 (`92.27%` Acc); `L5_K12`: `0.7303` (`+8.08` vs `K=0`) | **`+9.85` Macro-F1** multimodal over best EMG-only |
| **NinaPro DB2** (`17-class 3-fold Rep CV`, 2000 Hz) | Majority Dummy: `0.0078` F1 | **`D5 causal_lag3_lda`**: **`0.8273`** Macro-F1 (`82.53%` Acc) | `L3_EMGFormer_EMGOnly`: `0.6999` Macro-F1 (`71.16%` Acc) | **`L3_GloveIMUFusion_Clean`**: **`0.7975`** Macro-F1 (`+9.76` over `L3` EMG-only) | Strong causal lag (`D5`) & multimodal (`L3`) gains |
| **Meta Neuromotor Wrist** (`2-user Cross-User CV`, rad) | Train Mean: `0.23541` | `D5 extra_trees`: **`0.24003`** (`r=0.577`) | `L5_ZeroShot_Full10`: `0.25145` (`K=0` last-5: `0.27375`) | **`L5_Personalize_K5`** (`912` adapter params): **`0.07510`** (`K=1`: `0.09155`, `r=0.629`) | **`-72.6%`** MAE via 5-trial FiLM+LoRA adaptation |

### 2.2 Why Conditioned, Biomechanical, and Flow-Matching Decoders Dominate Unconditioned Linear Baselines

1. **Root Cause of Linear Catastrophic Failure (shift-diagnostics Reconciliation):** Unconditioned 512-ch HySER Ridge (`α = 10`) has design condition number `κ = 4,601.3` and effective rank `2.28`. Under cross-subject amplitude shift (`87%` of validation `17–18` windows exceed `|z| > 10`, `max |z| = 180.95`), linear weights explode to `0.35257 V` (`0.80204 V` on historical `19–20`). Train-only `zClip[-5, 5] + SVD(var=0.95)` cuts `κ` from `4,831 -> 16.4` and collapses LOPO error by `-44.3%` (`0.08207 -> 0.04568 V`).
2. **Bounded Nonlinear Representations Resist Amplitude Shift (method benchmark):** Bounded tree leaves (`RF`, `HGB`), Hill-type `[0, 1]` Buchanan activations (`D6`), and burst-bounded FastICA projections (`D7`) cap tail excursions before readout, bringing HySER Dev MAE down to `0.03039 V` (`R² = 0.359`).
3. **Time-Frequency Inductive Bias vs. Raw Waveforms in Low-Data Regimes (L1–L2):** On 359 raw 1000 Hz ForceBand windows, `L1_CausalSpectrogramTransformer` (`44.9k` params, causal STFT log-magnitude) reaches `28.607` MAE vs. raw-waveform strided-conv `L2a/L2b` (`43.18–44.56`), because STFT immediately exposes bandlimited sEMG power envelopes without needing thousands of windows to learn bandpass filters.
4. **Optimal-Transport Flow Matching as a Causal Trajectory Regularizer (L5–L6):** `L6_CausalEMGFlowMatcher` combines stochastic Gaussian OT-CFM training (implicit manifold/Jacobian regularization) with 8 iterative Heun ODE steps through a left-padded causal 1D conv vector field (`force_history=False`). This yields smooth, physiologically plausible multi-finger force trajectories that beat every prior EMG-only model on ForceBand (`21.853` MAE, `R² = 0.587`), HySER LOPO (`0.03443 V`, `R² = 0.628`), and HySER Dev (`0.02579 V`, `R² = 0.524`). An adversarial zero-EMG ablation on HySER verified that trial-timing priors contribute only `R² = 0.0685`, while real EMG conditioning drives `+0.576` R².
5. **Honest Negative / Nuanced Transfer Findings:** (a) In-fold bidirectional `L4` TinyMyo MAE pretraining without an external unlabeled corpus slightly trails from-scratch causal training across all 4 bounded datasets due to bidirectional-to-causal attention shift and small data scale; (b) `L5` few-shot adaptation dramatically helps cross-user wrist (`-72.6%`) and LOPO HySER (`R²: 0.284 -> 0.384`), but partial-class calibration (`K=3` on 12-class DB5) induces class bias and cross-day donning shift (`d1 -> d2` on HySER `17–18`) can attenuate single-day adaptation.

---

## 3. Demonstration-Quality & Out-of-Distribution Signals: Scientific Foundation for quality-stage

method-benchmark established **six complementary, strictly train-fit, causal signal-quality & OOD indicators** ready to power **quality-stage (Artifact Detection, Annotation & Intervention)**:

| Quality / OOD Indicator | Source Family | Quantitative Validation in method-benchmark | Role in quality-stage |
|---|---|---|---|
| **Monotonic Fault Descriptors** (`rail`, `flatline`, `50/60 Hz hum`, `spikes`, `corr_collapse`) | `D1` (05D) | **`9 / 9`** synthetic fault regimes monotonic (`Spearman = ±1.0`); surfaced real DB6 dead channels & putEMG 50 Hz hum | Deterministic rule/feature detector & fault-type classifier |
| **Non-Rail Burst vs. Digital Endpoint Separation** | `05C` + `D1` | **`95.3%`** (`61/64`) of HySER extreme-RMS excursions are non-rail bursts (`<5%` rail energy), not digital clipping | Prevents false rail-clipping interventions on genuine high-amplitude bursts |
| **Regularized Mahalanobis / kNN / Leverage OOD Distance** | `05C` | Correlates at **`r = 0.751`** (`mahalanobis_reg`) with **`8.44x–10.41x`** tail error explosion on HySER LOPO | Pre-inference OOD gate & abstention trigger for linear/neural decoders |
| **Surface-BSS Source Separation Quality (`SIL`, `PNR`)** | `D7` (05F) | Verified `0` unexpected NaNs across `9/9` branches (`SIL` `0.903–0.998`, `PNR` `18.2–34.3 dB`) | Neural-drive coherence check (internal separation proxy, not intramuscular truth) |
| **Multimodal Zero-Gate Missing-Vision Fallback** | `L3` (05H) | Exact `0.0` `NaN`-fallback diff; `< 0.30` MAE drop on ForceBand when RGB vision drops; `+10.99` F1 when clean | Graceful sensor-dropout intervention under camera occlusion or sensor failure |
| **Masked-Reconstruction Anomaly Error (`L4`) & Posterior Flow Spread (`L6` `sigma_flow`)** | `L4` (05H) + `L6` (05I) | `L4` anomaly **`AUROC = 0.9787`** (`6.77x` on DB5) & **`0.8805`** (`2.72x` on ForceBand); `L6` **`Spearman(sigma_flow, |err|) = +0.731`** (ForceBand) & **`+0.562`** (HySER LOPO) | Learned unsupervised demonstration-quality scoring & predictive uncertainty abstention |

---

## 4. Live 13-Family End-to-End Unified Harness Verification (`Live_Cross_Method_Verification.csv`)

Every single one of the **13 registered families (`D1`–`D7`, `L1`–`L6`)** was executed live through `UnifiedBenchmarkHarness` on identical permitted folds and validated against the 24-column fail-closed schema (`0` schema violations):

| Family | Model | Protocol | MAE | RMSE | Pearson `r` | `R²` | Unc / Anomaly | Params | Runtime (s) |
|---|---|---|---:|---:|---:|---:|---:|---:|---:|
| **`D1`** | `D1_signal_integrity_ridge` | `forceband_live_verify_block3` | `70.3515` | `123.7446` | 0.705 | 0.403 | `—` | 60 | 0.04 |
| **`D2`** | `D2_time_domain_ridge` | `forceband_live_verify_block3` | `72.9502` | `129.8076` | 0.686 | 0.343 | `—` | 400 | 0.03 |
| **`D3`** | `D3_welch_spectral_ridge` | `forceband_live_verify_block3` | `50.8883` | `92.6937` | 0.821 | 0.665 | `—` | 400 | 0.02 |
| **`D4`** | `D4_spatial_csp_ridge` | `forceband_live_verify_block3` | `42.3886` | `76.7313` | 0.889 | 0.770 | `—` | 80 | 0.03 |
| **`D5`** | `D5_hist_gradient_boosting_D1_D4` | `forceband_live_verify_block3` | `50.5813` | `96.7831` | 0.799 | 0.635 | `—` | — | 0.48 |
| **`D6`** | `D6_biomechanics_hill_ridge` | `forceband_live_verify_block3` | `70.6558` | `132.2602` | 0.725 | 0.317 | `—` | 150 | 0.16 |
| **`D7`** | `D7_convolutive_fastica_ridge` | `forceband_live_verify_block3` | `75.9792` | `135.8970` | 0.623 | 0.279 | `0.9976` | 140 | 0.04 |
| **`L1`** | `L1_CausalSpectrogramTransformer` | `forceband_live_verify_block3` | `26.6003` | `52.0396` | 0.946 | 0.894 | `—` | 44,933 | 1.18 |
| **`L2`** | `L2a_CausalEMGTCN` | `forceband_live_verify_block3` | `24.5437` | `46.5926` | 0.957 | 0.915 | `—` | 116,357 | 1.95 |
| **`L3`** | `L3_CausalEMGFormerFusion_RGB` | `forceband_live_verify_block3` | `27.0580` | `50.6848` | 0.949 | 0.900 | `—` | 72,149 | 5.30 |
| **`L4`** | `L4_TinyMyo_MaskedReconAnomaly` | `forceband_live_verify_block3` | `—` | `—` | — | — | `0.8830` | 55,412 | 0.62 |
| **`L6`** | `L6_CausalEMGFlowMatcher_Heun8` | `forceband_live_verify_block3` | `22.2552` | `42.2713` | 0.965 | 0.930 | `0.7747` | 87,141 | 0.95 |
| **`L5`** | `L5_CausalNeuromotorPersonalizer_K0` | `hyser_dev_01_08_to_17_18_live_verify` | `0.0304` | `0.0520` | 0.628 | 0.238 | `—` | 46,981 | 1.50 |
| **`L6`** | `L6_CausalEMGFlowMatcher_Heun8` | `hyser_dev_01_08_to_17_18_live_verify` | `0.0279` | `0.0438` | 0.718 | 0.459 | `0.4418` | 81,573 | 2.81 |

---

## 5. Explicit Scope, Limitations & Readiness for quality-stage

1. **External Access Blockers Honored (Zero Bypass):** `EgoEMG` (Baidu errno 112), `Kaiwu Kitchen` (HTTP 404 / `PERMISSION NO ACCESS`), and `NinaPro DB6` eye/scene-video (absent from checked archive) remain `BLOCKED_EXTERNAL`.
2. **Unverified Physical Calibrations & Label Provenance:** HySER force targets are uncalibrated Volts (V); ForceBand force is in native sensor units; `emg2pose` joint angles are inverse-kinematic estimates; `EMG-1` supplement pose columns are explicitly tagged estimated model predictions (`estimated_model_predictions_not_independent_ground_truth`); `D6` biomechanics is a phenomenological bounded dynamical model rather than an anatomically calibrated musculoskeletal inverse solver; `D7` `SIL`/`PNR` measure internal BSS separation rather than intramuscular motor-unit ground truth; and `L6` evaluates offline EMG decoding only (zero robot actuation).
3. **Historical Provenance Exceptions Quarantined:** Five pre-existing historical exceptions (four SHA-256 mismatches + one missing audit list from before split-validation setup) remain quarantined and excluded from all scientific dependencies.
4. **Zero Confirmation / Reserve Exposure:** HySER confirmation subjects `19–20` and all protected `Future_Evaluation_Reserve_Manifest.json` cohorts remain untouched (reserve SHA-256 verified unchanged). method-benchmark results are permitted training/development comparisons establishing the complete, verified method library and OOD/quality toolkit ready for **quality-stage**.
