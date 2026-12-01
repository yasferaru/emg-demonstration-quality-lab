# EMG Demonstration Quality Lab

**Causal Biosignal Machine Learning, Demonstration-Quality Scoring, Multimodal Fault Resilience, and Matched-Budget Data Curation for Robotics Policy Learning**

[![Tests](https://img.shields.io/badge/verified%20tests-178%20%2F%20178%20passing-22c55e)](#reproducibility--verification)
[![Causality](https://img.shields.io/badge/causality-strict%20causal__only%3DTrue-4f9cff)](#scientific-controls)
[![Leakage](https://img.shields.io/badge/leakage-zero__val__leakage%3DTrue-22d3ee)](#scientific-controls)
[![License: MIT](https://img.shields.io/badge/license-MIT-a78bfa)](LICENSE)

---

## Executive Summary

Surface electromyography (sEMG) provides direct, non-invasive access to human motor intent and **isometric manipulation force**—information that vision and kinematics alone cannot observe when fingers press without visible displacement. However, scaling wearable sEMG for dexterous teleoperation and robotics policy learning fails in practice without rigorous **signal-quality gating**, **cross-subject shift conditioning**, **multimodal fault fallback**, and **diversity-aware demonstration curation**.

**EMG Demonstration Quality Lab** is a complete, reproducible, strictly causal research codebase and local interactive workbench unifying:
- **13 executable causal decoding families (`D1`–`D7` mathematical + `L1`–`L6` neural)** evaluated across 8 public sEMG / multimodal datasets under matched input privileges (`force_history=False`, `task_label_input=False`, `causal_only=True`, `zero_val_leakage=True`, `external_checkpoint_used=False`).
- **A 6-signal demonstration-quality & artifact detection suite** (`D1` integrity + `05C` Mahalanobis/PCA-SPE OOD + `D7` motor-unit coherence + `L4` TinyMyo masked reconstruction + `L6` optimal-transport flow dispersion $\sigma_{\text{flow}}$ + inner-train out-of-fold calibrated `DemonstrationQualityScorer`) with strictly causal notch/highpass/spatial repair and selective quarantine gating.
- **Matched-capacity multimodal utility ablations** quantifying EMG vs. RGB video, CyberGlove kinematics, and IMU/accelerometry under clean conditions and 7 sensor-dropout/corruption stress regimes.
- **Matched-budget training-data selection benchmarks ($10\% \to 100\%$)** auditing both corrupted-pool curation gains and clean-pool edge-case starvation.
- **A self-contained local 4-tab Flask workbench** (`output/task_09_app/app.py`) with automatic synthetic sEMG demo fallback so anyone cloning the repository can inspect waveforms, inject artifacts, run live causal scoring/repair, and explore all benchmark tables immediately without downloading multi-GB raw datasets.

---

## Core Scientific Findings (Verified Metrics)

### 1. Distribution-Shift Root-Cause Analysis (`Task 05C`)
Why do standard linear sEMG decoders catastrophically fail across subjects?
- On **HySER 2.0.0** (`01–08 -> 17–18` cross-subject dev shift, Volts), unconditioned 512-channel Ridge ($\alpha=10$) has design condition number $\kappa = 4,601.3$ and effective rank $2.28$. Under cross-subject amplitude shift ($87\%$ of validation windows exceed $|z| > 10$, $\max |z| = 180.95$), predictions explode to **`0.35257 V` MAE** (vs. `0.03518 V` naive mean).
- **Pre-inference OOD risk detection:** Train-only regularized Mahalanobis distance correlates at **`r = 0.751`** with downstream linear error, exposing an **`8.44×–10.41×`** top-decile error surge before any ground-truth label is observed.
- **Non-rail bursts vs. digital clipping:** `95.3%` (`61 / 64`) of HySER extreme-RMS excursions are non-rail physiological/shift bursts (`< 5%` rail energy), not digital ADC clipping—preventing false clipping interventions.
- **Zero-leakage conditioning + generative flow decoding:** Train-only `zClip[-5, 5] + SVD(var=0.95)` cuts $\kappa$ from `4,831 -> 16.4` and reduces HySER LOPO MAE by `-44.3%` (`0.08207 -> 0.04568 V`), while causal Optimal-Transport Conditional Flow Matching (`L6_FlowMatch_Det_Heun8`) reduces HySER Dev MAE by **`-92.7%`** (`0.35257 V -> 0.02579 V`, `R² = 0.524`).

### 2. Unified 13-Family Causal Method Benchmark (`Tasks 05D–05L`)
All 13 families are registered in [`output/task_05_closure/unified_benchmark_harness.py`](output/task_05_closure/unified_benchmark_harness.py) and consolidated into [`Task_05_Unified_Benchmark_Master.csv`](output/task_05_closure/Task_05_Unified_Benchmark_Master.csv) (`324` fail-closed schema-validated rows, `0` violations):

| Protocol (Dataset / Native Units) | Naive / Historical Baseline | Best Mathematical (`D1`–`D7`) | Best Learned Zero-Shot (`L1`–`L6`, `K=0`) | Best Adapted / Multimodal (`L3` / `L5 K>0`) |
|---|---|---|---|---|
| **HySER 2.0.0 Dev Shift** (`01–08 -> 17–18`, Volts) | Frozen Ridge $\alpha=10$: `0.35257 V` | `D6_D7_combined_hgb`: `0.03039 V` (`R²=0.359`) | **`L6_FlowMatch_Det_Heun8`**: **`0.02579 V`** (`R²=0.524`, `r=0.765`) | `L5_ZeroShot_Full20`: `0.02953 V` |
| **HySER 2.0.0 Exposure-Clean LOPO** (`01–08`, Volts) | Ridge $\alpha=10$: `0.08207 V` | `D5 svr_rbf`: `0.04353 V` (`R²=0.447`) | **`L6_FlowMatch_Det_Heun8`**: **`0.03443 V`** (`R²=0.628`, `r=0.844`) | `L5_Personalize_K5` (`d1->d2`): `0.04613 V` (`K=1 R²: 0.284 -> 0.384`) |
| **ForceBand** (`4-block CV`, 1000 Hz, Native Units) | Train Mean: `68.332` | `D5 causal_lag3_hgb`: `30.446` (`R²=0.561`) | **`L6_FlowMatch_Det_Heun8`**: **`21.853`** (`R²=0.587`, `Spearman=+0.731`) | `L3_EMGFormer_RGBFusion`: `25.101` (`25.314` if vision dropped) |
| **emg2pose** (`4-block 20-DoF CV`, 2000 Hz, rad) | Train Median: `0.04318` | **`D1_D4_D6_D7_fused_ridge`**: **`0.04334`** (`R²=0.936`) | `L2a_CausalEMGTCN`: `0.04469` (`R²=0.933`) | Single-modality clip |
| **NinaPro DB5** (`12-class 3-fold Rep CV`, 200 Hz) | Majority Dummy: `0.0145` F1 | **`D5 logreg_causal_ema`**: **`0.8125`** Macro-F1 | `L3_EMGFormer_EMGOnly`: `0.8011` Macro-F1 | **`L3_GloveIMUFusion`**: **`0.9110`** Macro-F1 (`92.27%` Acc) |
| **NinaPro DB2** (`17-class 3-fold Rep CV`, 2000 Hz) | Majority Dummy: `0.0078` F1 | **`D5 causal_lag3_lda`**: **`0.8273`** Macro-F1 | `L3_EMGFormer_EMGOnly`: `0.6999` Macro-F1 | **`L3_GloveIMUFusion`**: **`0.7975`** Macro-F1 |
| **Meta Neuromotor Wrist** (`2-user CV`, rad) | Train Mean: `0.23541` | `D5 extra_trees`: `0.24003` | `L5_ZeroShot`: `0.25145` (`K=0`: `0.27375`) | **`L5_Personalize_K5`** (`912` params): **`0.07510`** (`-72.6%` MAE) |

### 3. Multi-Signal Demonstration Quality, Causal Repair & Multimodal Resilience (`Tasks 06–07`)
- **Controlled Artifact Detection (`Task 06`):** Across 5 physically grounded corruption families (`electrode_detachment`, `powerline_hum`, `motion_drift_burst`, `rail_clipping`, `desync_freeze_dropout`) and 3 severity tiers, the inner-train OOF-calibrated `DemonstrationQualityScorer` achieves **`1.0000` AUROC** on EMG-1 8ch-mocap (`1.0000` F1) and putEMG, **`0.9637` AUROC** (`0.9011` F1) on NinaPro DB5, **`0.8675` AUROC** (`0.8303` F1) on ForceBand, and **`0.8240` AUROC** on HySER LOPO at `1.1–4.4 ms/window` (`L4` standalone masked reconstruction hits **`0.9787` AUROC** on DB5 corruptions).
- **Natural Candidate Audit (Zero Fabricated Labels):** On unmodified recordings, calibrated false-positive rates remain low (`0.0%` putEMG, `2.0%` EMG-1 right, `5.0%` Generic Neuromotor Wrist, `5.5%` DB5), EMG-1 left shows **`0.796` AUROC** concordance with automated source `quality_windows` metadata, and Neuromotor Wrist confirms repeated-timestamp plateaus (`~88%` zero-diff steps) do *not* corrupt the 2 kHz EMG waveform (`r = -0.133`).
- **Closed-Loop Recovery:** Selective quarantine (**Intervention C**) recovers **`+79.0%`** ForceBand MAE degradation (`AURC 32.92` vs `37.98` random), **`+68.6%`** DB5 Macro-F1 (`AURC 0.2556` vs `0.3463` random), and **`+105.5%`** HySER Dev MAE (`L6 AURC 0.0135` vs `0.0172` random). At 100% coverage, causal notch/HPF (**Intervention A**) recovers **`+21.5%`** DB5 Macro-F1 and causal spatial covariance repair (**Intervention B**) recovers **`+60.9%`** HySER LOPO MAE, while honestly documenting degradation under severe cross-subject amplitude shift (`HySER Dev -80.2%`).
- **Matched Modality-Utility & Fault Stress Matrix (`Task 07`, `135` rows):**
  - On isometric finger force (`ForceBand`), `Aux_Only_RGB` collapses (`60.27` MAE, `R² = -0.544`) while `EMG_Only` achieves `35.89` and `L3_GatedResidual_EMG+RGB` achieves **`34.72` MAE**.
  - Under auxiliary dropout (`aux_dropout_nan_fallback`), naive `Early_Concat` collapses (`0.9374 -> 0.1854` Macro-F1 on DB5; `0.8101 -> 0.0818` on DB2; `36.71 -> 57.78` MAE on ForceBand), whereas **`L3_GatedResidual` maintains `0.8049` F1 on DB5 (`0.9573` clean), `0.6644` F1 on DB2, and `35.12` MAE on ForceBand**.

### 4. Matched-Budget Data Curation & Edge-Case Starvation Audit (`Task 08`)
- Under `40%` corrupted training pools at `50%` budget (`290` rows across 8 strategies), quality curation delivers **`+13.3%`** MAE improvement on ForceBand (`Task06_Quality_TopK`: `30.14` vs `34.76` 5-seed Random; `Task06_Quality_Plus_Diversity`: **`+7.7%`**) and **`+5.6%`** (`D7`) / **`+3.3%`** (`Task06_Quality_Plus_Diversity`) Macro-F1 gain on NinaPro DB5.
- **Honest Clean-Pool Starvation Finding:** Pure anomaly/reconstruction filtering (`L4_MaskedRecon_TopK`) severely starves underrepresented classes/peaks at tight `25%` budgets (`33%` DB5 class coverage, `-74.4%` F1 vs Random). Pairing Task 06 quality filtering with farthest-point feature diversity (`Task06_Quality_Plus_Diversity`) preserves **`97%–100%`** class/subject coverage and achieves **`+11.5%` MAE improvement (`0.0169 V` vs `0.0191 V` Random)** on clean HySER Dev at `50%` budget.

---

## Quickstart

### 1. Install Dependencies
```bash
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
```

### 2. Launch the Local Interactive 4-Tab Workbench
```bash
python3 output/task_09_app/app.py
```
Open **`http://127.0.0.1:8059`** in your browser:
1. **Tab 1 — Overview & Reproducibility Ledger:** Live task gates, test counts, scientific controls, and external dataset blockers.
2. **Tab 2 — Live Quality & Artifact Inspector:** Inspect multi-channel sEMG waveforms & Welch PSD spectra, inject controlled Task 06 artifacts, run live `DemonstrationQualityScorer` triage (`ACCEPT` / `REPAIR_INTERVENE` / `QUARANTINE_REJECT`), and compare Clean vs. Corrupted vs. Task 06 Causal Repaired signals in real time (runs automatically in deterministic parametric synthetic sEMG demo mode when third-party raw archives are absent).
3. **Tab 3 — Cross-Method Benchmark Explorer (`D1`–`D7` & `L1`–`L6`):** Interactive filters and charts backed directly by `Task_05_Unified_Benchmark_Master.csv`.
4. **Tab 4 — Modality Utility & Data-Selection Lab:** Task 07 stress matrices and Task 08 matched-budget selection curves (`10% -> 100%`).

### 3. Run Automated Unit & App Tests
```bash
# Run headless Task 09 interactive app & clean-clone demo fallback tests
python3 -m unittest discover -s output/task_09_app -p "test_*.py" -v

# Run unit tests for mathematical & learned method families (causality, zero-leakage, schema)
python3 -m unittest discover -s output/task_05g -p "test_*.py" -v
python3 -m unittest discover -s output/task_06_artifacts -p "test_*.py" -v
```
*(Note: Full local workspace verification runs 14 unittest suites totaling `178 / 178` passing tests when local permitted training datasets are mounted; tests checking third-party raw files require obtaining the upstream datasets below.)*

---

## Repository Architecture

```text
.
├── README.md
├── LICENSE
├── requirements.txt
└── output/
    ├── task_05_methods/           # Dataset adapters, signal utilities, split guards & state ledger
    ├── task_05b2/                 # Timestamp integrity & synchronization diagnostics
    ├── task_05c/                  # Distribution-shift OOD diagnostics & Ridge reconciliation
    ├── task_05d/                  # Mathematical families D1–D4 (integrity, TD, spectral, spatial)
    ├── task_05e/                  # Mathematical family D5 (classical & causal lag/Markov models)
    ├── task_05f/                  # Mathematical families D6–D7 (Hill biomechanics & FastICA BSS)
    ├── task_05g/                  # Learned families L1–L2 (Causal Spectrogram Transformer, TCN/RNN)
    ├── task_05h/                  # Learned families L3–L4 (EMGFormer residual fusion, TinyMyo MAE)
    ├── task_05i/                  # Learned families L5–L6 (FiLM+LoRA personalizer, OT-CFM Flow)
    ├── task_05_closure/           # Unified 13-family registry, 24-col validator & 324-row master CSV
    ├── task_06_artifacts/         # Controlled injector, 6-detector suite, causal repair & benchmarks
    ├── task_07_modality_ablations/# Matched modality-utility ablations & 7-condition stress matrix
    ├── task_08_data_selection/    # Matched-budget training-data selection & starvation audit
    └── task_09_app/               # Self-contained local Flask 4-tab workbench (with demo fallback)
```

---

## Scientific Controls

Every executable benchmark in this repository enforces:
- **`causal_only=True`**: Verified by forward future-perturbation (`max_forward_diff == 0.0`) and autograd future-gradient (`max_future_grad == 0.0`) unit tests.
- **`force_history=False`, `task_label_input=False`**: Matched input privileges across all 13 mathematical and learned decoders (no teacher-forced force history or task-ID leakage).
- **`zero_val_leakage=True`**: All normalizers, z-clipping bounds, PCA/whitening transforms, FastICA filters, OOD covariance matrices, inner-train OOF quality calibrators, and spatial repairers are fit strictly inside training folds.
- **`external_checkpoint_used=False`**: All neural weights (`L1`–`L6`) are deterministically initialized and trained from scratch on permitted training splits.
- **Zero Confirmation / Reserve Exposure**: HySER confirmation subjects (`19–20`) and protected evaluation reserve manifests were never touched during development and are excluded from this public repository.

---

## Data Provenance & Ethics Statement

**No raw or derived third-party dataset binaries are redistributed in this repository.** All original recordings remain subject to their respective academic/research licenses and must be obtained directly from their official upstream releases:
- **HySER 2.0.0** (PhysioNet — Jiang et al., HD-EMG 256-ch & 5-finger force voltages)
- **ForceBand** (MIT / public wearable 8-ch sEMG + RGB + 5-finger force release)
- **NinaPro DB2 / DB5 / DB6–DB8** (Atzori et al., Idiap / HES-SO sEMG + CyberGlove + IMU)
- **emg2pose** (Meta Reality Labs, 16-ch sEMG + 20-DoF hand kinematics)
- **putEMG** (Poznan University of Technology, 24-ch sEMG + RGB/depth + force/gestures)
- **GRABMyo** (PhysioNet, multi-day forearm/wrist sEMG)
- **EMG-1** (Encord, 3-ch egocentric & 8-ch mocap multimodal sEMG; pose supplements explicitly tagged `estimated_model_predictions_not_independent_ground_truth`)
- **Meta Generic Neuromotor Interface** (Ctrl-Labs / Meta Reality Labs, wrist sEMG + kinematics)

External access blockers (`EgoEMG` and `Kaiwu Kitchen`) are explicitly honored as `BLOCKED_EXTERNAL` with zero unauthorized acquisition or bypass. Natural unmodified anomalies in Task 06 are strictly tagged `natural_unverified_candidate` / `source_derived_qc_metadata_not_human_gt` and are never fabricated as human-verified ground truth.
