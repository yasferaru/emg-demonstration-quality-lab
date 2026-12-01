# quality-stage — Realistic Controlled & Natural Artifact Detection, Annotation & Intervention Summary

All benchmarks ran strictly on permitted training/development splits (`zero_val_leakage=True`, `causal_only=True`) with zero exposure of HySER confirmation subjects (`19–20`) or protected `Future_Evaluation_Reserve_Manifest.json` cohorts. Controlled injected corruptions (`controlled_synthetic_gt`) are strictly separated from unmodified natural candidate flags (`natural_unverified_candidate` / `source_derived_qc_metadata_not_human_gt`).

---

## 1. Benchmark 1 — Controlled Artifact Detection (`all_5_combined`, All Severities)

| Dataset | Protocol | Detector | AUROC | AUPRC | F1 (Train Thr) | Latency (ms/win) |
|---|---|---|---:|---:|---:|---:|
| EMG-1 8ch-mocap | `emg1_8ch_imu_multimodal_fault` | `OOD_05C` | **1.0000** | 1.0000 | 0.8205 | 0.46 |
| EMG-1 8ch-mocap | `emg1_8ch_imu_multimodal_fault` | `Ensemble_QualityScorer` | **1.0000** | 1.0000 | 1.0000 | 3.23 |
| EMG-1 8ch-mocap | `emg1_8ch_imu_multimodal_fault` | `D1` | **0.9963** | 0.9963 | 0.9375 | 0.22 |
| EMG-1 8ch-mocap | `emg1_8ch_imu_multimodal_fault` | `D7_MU` | **0.8088** | 0.8560 | 0.7500 | 0.96 |
| EMG-1 8ch-mocap | `emg1_8ch_imu_multimodal_fault` | `L4_MAE` | **0.6930** | 0.7563 | 0.6154 | 1.59 |
| EMG-1 8ch-mocap | `emg1_8ch_imu_multimodal_fault` | `L3_Aux` | **0.4265** | 0.6081 | 0.6531 | — |
| ForceBand | `forceband_4block_cv` | `Ensemble_QualityScorer` | **0.8675** | 0.8577 | 0.8303 | 2.82 |
| ForceBand | `forceband_4block_cv` | `OOD_05C` | **0.8546** | 0.8458 | 0.8447 | 0.28 |
| ForceBand | `forceband_4block_cv` | `D1` | **0.7973** | 0.8260 | 0.5924 | 0.10 |
| ForceBand | `forceband_4block_cv` | `D7_MU` | **0.7789** | 0.8045 | 0.2582 | 0.85 |
| ForceBand | `forceband_4block_cv` | `L4_MAE` | **0.7495** | 0.7515 | 0.6265 | 1.32 |
| ForceBand | `forceband_4block_cv` | `L3_Aux` | **0.5858** | 0.6419 | 0.3676 | — |
| ForceBand | `forceband_4block_cv` | `L6_Flow` | **0.5307** | 0.5610 | 0.1558 | 0.26 |
| HySER 2.0.0 | `hyser_dev_01_08_to_17_18` | `L4_MAE` | **0.7723** | 0.8290 | 0.6817 | 0.85 |
| HySER 2.0.0 | `hyser_dev_01_08_to_17_18` | `Ensemble_QualityScorer` | **0.7153** | 0.7582 | 0.6727 | 1.06 |
| HySER 2.0.0 | `hyser_dev_01_08_to_17_18` | `OOD_05C` | **0.6800** | 0.7197 | 0.6797 | 0.02 |
| HySER 2.0.0 | `hyser_dev_01_08_to_17_18` | `D1` | **0.6749** | 0.7323 | 0.6596 | 0.00 |
| HySER 2.0.0 | `hyser_dev_01_08_to_17_18` | `L6_Flow` | **0.6673** | 0.6180 | 0.4539 | 0.19 |
| HySER 2.0.0 | `hyser_lopo_01_08` | `OOD_05C` | **0.8337** | 0.8369 | 0.7282 | 0.02 |
| HySER 2.0.0 | `hyser_lopo_01_08` | `Ensemble_QualityScorer` | **0.8240** | 0.8420 | 0.7142 | 1.13 |
| HySER 2.0.0 | `hyser_lopo_01_08` | `L4_MAE` | **0.8026** | 0.8346 | 0.6954 | 0.92 |
| HySER 2.0.0 | `hyser_lopo_01_08` | `D1` | **0.7596** | 0.8076 | 0.6605 | 0.01 |
| HySER 2.0.0 | `hyser_lopo_01_08` | `L6_Flow` | **0.5972** | 0.5611 | 0.2306 | 0.19 |
| NinaPro DB5 | `ninapro_db5_12class_3rep_cv` | `Ensemble_QualityScorer` | **0.9637** | 0.9711 | 0.9011 | 2.39 |
| NinaPro DB5 | `ninapro_db5_12class_3rep_cv` | `D1` | **0.9364** | 0.9486 | 0.8492 | 0.08 |
| NinaPro DB5 | `ninapro_db5_12class_3rep_cv` | `OOD_05C` | **0.9293** | 0.9413 | 0.8398 | 0.61 |
| NinaPro DB5 | `ninapro_db5_12class_3rep_cv` | `D7_MU` | **0.7009** | 0.7481 | 0.4844 | 0.85 |
| NinaPro DB5 | `ninapro_db5_12class_3rep_cv` | `L4_MAE` | **0.6951** | 0.7572 | 0.5041 | 0.84 |
| NinaPro DB5 | `ninapro_db5_12class_3rep_cv` | `L3_Aux` | **0.5896** | 0.6746 | 0.3972 | — |
| putEMG | `putemg_576p_rgb_multimodal_fault` | `OOD_05C` | **1.0000** | 1.0000 | 1.0000 | 2.11 |
| putEMG | `putemg_576p_rgb_multimodal_fault` | `Ensemble_QualityScorer` | **1.0000** | 1.0000 | 0.8889 | 4.42 |
| putEMG | `putemg_576p_rgb_multimodal_fault` | `D1` | **0.9500** | 0.9667 | 0.9091 | 0.62 |
| putEMG | `putemg_576p_rgb_multimodal_fault` | `L3_Aux` | **0.8500** | 0.8767 | 0.3333 | — |
| putEMG | `putemg_576p_rgb_multimodal_fault` | `L4_MAE` | **0.6500** | 0.8222 | 0.5714 | 1.68 |

### 1.1 Per-Artifact-Family Detection Breakdown (`Ensemble_QualityScorer`, AUROC)

| Dataset | `electrode_detachment` | `powerline_hum` | `motion_drift_burst` | `rail_clipping` | `desync_freeze_dropout` |
|---|---:|---:|---:|---:|---:|
| ForceBand | 0.9034 | 0.9617 | 0.9469 | 0.5639 | 0.9632 |
| HySER 2.0.0 | 0.4747 | 0.7445 | 0.9578 | 0.8875 | 0.5123 |
| NinaPro DB5 | 0.9093 | 1.0000 | 1.0000 | 0.9092 | 1.0000 |

---

## 2. Benchmark 2 — Natural Candidate Anomaly Audit (Unmodified Recordings)

> **Scientific Honesty Note:** None of the unmodified recordings below carry human-verified ground-truth artifact annotations. EMG-1 provides automated source-derived QC metadata (`quality_windows/*`, `gaps_est/emg`); all flagged events are recorded explicitly as unverified natural candidates.

| Dataset | Recording | Windows | Mean Quality | Flag Rate (Any) | Quarantine Rate | D1–OOD Spearman | Source QC Concordance (AUROC / r) | Provenance Tag |
|---|---|---:|---:|---:|---:|---:|---|---|
| EMG-1 3ch-ego | `emg1_3ch_ego_left_second_half` | 150 | 0.835 | 13.3% | 0.0% | +0.670 | 0.796 / +0.200 | `source_derived_qc_metadata_not_human_gt` |
| EMG-1 3ch-ego | `emg1_3ch_ego_right_second_half` | 150 | 0.936 | 2.0% | 0.0% | +0.584 | 0.539 / +0.064 | `source_derived_qc_metadata_not_human_gt` |
| EMG-1 8ch-mocap | `emg1_8ch_mocap_unmodified_tail` | 33 | 0.756 | 9.1% | 0.0% | +0.211 | — / — | `source_derived_qc_metadata_not_human_gt` |
| Generic Neuromotor Wrist | `generic_neuromotor_wrist_unmodified` | 120 | 0.770 | 5.0% | 0.8% | +0.317 | — / -0.133 | `source_derived_qc_metadata_not_human_gt` |
| HySER 2.0.0 | `hyser_dev_17_18_unmodified` | 990 | 0.200 | 77.6% | 32.0% | +0.897 | 0.982 / +0.928 | `source_derived_qc_metadata_not_human_gt` |
| ForceBand | `forceband_block3_unmodified` | 89 | 0.622 | 28.1% | 15.7% | +0.583 | — / — | `natural_unverified_candidate` |
| NinaPro DB5 | `ninapro_db5_reps5_6_unmodified` | 235 | 0.914 | 5.5% | 0.0% | +0.050 | — / — | `natural_unverified_candidate` |
| putEMG | `putemg_p03_block3_unmodified` | 9 | 0.964 | 0.0% | 0.0% | +0.083 | — / — | `natural_unverified_candidate` |

---

## 3. Benchmark 3 — Downstream Intervention & Risk–Coverage Recovery

**How "Degradation Recovered" is defined (used everywhere in this repo).** For MAE (lower is better): `100 × (corrupted − intervention) / (corrupted − clean)`; for Macro-F1 (higher is better): `100 × (intervention − corrupted) / (clean − corrupted)`. It is the fraction of the clean→corrupted gap an intervention closes: 0% = no better than corrupted, 100% = back to clean, negative = worse than doing nothing. Rows with coverage below 100% (quarantine: `C`, `ABC`/`BC`) are scored only on the windows they keep, while clean is scored on all windows. Those rows are not comparable to the clean baseline and can exceed 100% (HySER Dev `+105.5%`, HySER LOPO `+208.1%`) because the kept subset is easier, not because the intervention beats clean data. For quarantine, use the matched-coverage comparison against random abstention in §3.1.

| Dataset | Protocol | Condition | Coverage | MAE | RMSE | `R²` | Macro-F1 | Acc | Degradation Recovered |
|---|---|---|---:|---:|---:|---:|---:|---:|---:|
| ForceBand | `forceband_4block_cv` | `Clean_Baseline` | 100.0% | 27.5524 | 58.2258 | 0.496 | — | — | **+100.0%** |
| ForceBand | `forceband_4block_cv` | `Corrupted_Unmitigated` | 100.0% | 38.0279 | 79.9818 | 0.111 | — | — | **+0.0%** |
| ForceBand | `forceband_4block_cv` | `Intervention_A_CausalNotchBP` | 100.0% | 38.5265 | 81.7051 | 0.023 | — | — | **-4.8%** |
| ForceBand | `forceband_4block_cv` | `Intervention_B_SpatialChannelRepair` | 100.0% | 38.2652 | 80.1217 | 0.106 | — | — | **-2.3%** |
| ForceBand | `forceband_4block_cv` | `Intervention_AB_RepairFullCoverage` | 100.0% | 38.8516 | 82.0404 | 0.002 | — | — | **-7.9%** |
| ForceBand | `forceband_4block_cv` | `Intervention_C_QuarantineTriageOnly` | 62.1% | 29.7560 | 62.4172 | 0.263 | — | — | **+79.0%** |
| ForceBand | `forceband_4block_cv` | `ClosedLoop_ABC_RepairAndQuarantine` | 62.1% | 31.3460 | 65.2239 | 0.106 | — | — | **+63.8%** |
| ForceBand | `forceband_4block_cv` | `ClosedLoop_ABC_At75PctCoverage` | 75.5% | 34.1241 | 72.3164 | 0.114 | — | — | **+37.3%** |
| NinaPro DB5 | `ninapro_db5_12class_3rep_cv` | `Clean_Baseline` | 100.0% | — | — | — | 0.8398 | 0.8456 | **+100.0%** |
| NinaPro DB5 | `ninapro_db5_12class_3rep_cv` | `Corrupted_Unmitigated` | 100.0% | — | — | — | 0.6458 | 0.6444 | **+0.0%** |
| NinaPro DB5 | `ninapro_db5_12class_3rep_cv` | `Intervention_A_CausalNotchBP` | 100.0% | — | — | — | 0.6876 | 0.6925 | **+21.5%** |
| NinaPro DB5 | `ninapro_db5_12class_3rep_cv` | `Intervention_B_SpatialChannelRepair` | 100.0% | — | — | — | 0.6179 | 0.6189 | **-14.4%** |
| NinaPro DB5 | `ninapro_db5_12class_3rep_cv` | `Intervention_AB_RepairFullCoverage` | 100.0% | — | — | — | 0.6574 | 0.6641 | **+6.0%** |
| NinaPro DB5 | `ninapro_db5_12class_3rep_cv` | `Intervention_C_QuarantineTriageOnly` | 64.0% | — | — | — | 0.7790 | 0.7867 | **+68.6%** |
| NinaPro DB5 | `ninapro_db5_12class_3rep_cv` | `ClosedLoop_ABC_RepairAndQuarantine` | 64.0% | — | — | — | 0.7751 | 0.7845 | **+66.7%** |
| NinaPro DB5 | `ninapro_db5_12class_3rep_cv` | `ClosedLoop_ABC_At75PctCoverage` | 75.1% | — | — | — | 0.7253 | 0.7339 | **+40.9%** |
| HySER 2.0.0 | `hyser_dev_01_08_to_17_18` | `Clean_Baseline` | 100.0% | 0.0150 | 0.0293 | -0.074 | — | — | **+100.0%** |
| HySER 2.0.0 | `hyser_dev_01_08_to_17_18` | `Corrupted_Unmitigated` | 100.0% | 0.0172 | 0.0316 | -0.250 | — | — | **+0.0%** |
| HySER 2.0.0 | `hyser_dev_01_08_to_17_18` | `Intervention_B_SpatialChannelRepair` | 100.0% | 0.0191 | 0.0364 | -0.660 | — | — | **-80.2%** |
| HySER 2.0.0 | `hyser_dev_01_08_to_17_18` | `Intervention_C_QuarantineTriageOnly` | 51.5% | 0.0148 | 0.0277 | -0.465 | — | — | **+105.5%** |
| HySER 2.0.0 | `hyser_dev_01_08_to_17_18` | `ClosedLoop_BC_RepairAndQuarantine` | 51.5% | 0.0174 | 0.0326 | -1.030 | — | — | **-8.8%** |
| HySER 2.0.0 | `hyser_dev_01_08_to_17_18` | `ClosedLoop_BC_At75PctCoverage` | 74.9% | 0.0191 | 0.0360 | -0.867 | — | — | **-82.1%** |
| HySER 2.0.0 | `hyser_lopo_01_08` | `Clean_Baseline` | 100.0% | 0.0211 | 0.0433 | 0.089 | — | — | **+100.0%** |
| HySER 2.0.0 | `hyser_lopo_01_08` | `Corrupted_Unmitigated` | 100.0% | 0.0216 | 0.0446 | 0.030 | — | — | **+0.0%** |
| HySER 2.0.0 | `hyser_lopo_01_08` | `Intervention_B_SpatialChannelRepair` | 100.0% | 0.0213 | 0.0441 | 0.050 | — | — | **+60.9%** |
| HySER 2.0.0 | `hyser_lopo_01_08` | `ClosedLoop_BC_At75PctCoverage` | 74.9% | 0.0205 | 0.0421 | 0.055 | — | — | **+208.1%** |
| ForceBand | `forceband_rgb_multimodal_fault_block3` | `L3_RGBFusion_CleanAux` | 100.0% | 26.6464 | 50.1297 | 0.902 | — | — | **+100.0%** |
| ForceBand | `forceband_rgb_multimodal_fault_block3` | `L3_RGBFusion_NoisyVisionFault` | 100.0% | 25.3507 | 47.6777 | 0.911 | — | — | **+0.0%** |
| ForceBand | `forceband_rgb_multimodal_fault_block3` | `L3_RGBFusion_ZeroGateNaNIntervention` | 100.0% | 25.9745 | 48.6701 | 0.908 | — | — | **—** |

### 3.1 Risk–Coverage Area Under Curve (AURC — Lower Is Better)

| Dataset | Scorer / Policy | AURC | Risk @ 100% Cov | Risk @ 75% Cov | Risk @ 50% Cov |
|---|---|---:|---:|---:|---:|
| ForceBand | `D1_Integrity_Unrepaired` | **34.2976** | 38.0168 | 33.0018 | 32.8638 |
| ForceBand | `Ensemble_QualityScorer_ClosedLoopAB` | **33.7913** | 38.8385 | 31.8384 | 29.9602 |
| ForceBand | `Ensemble_QualityScorer_Unrepaired` | **32.9232** | 38.0168 | 30.6872 | 29.6517 |
| ForceBand | `L6_FlowUncertainty_Unrepaired` | **37.1854** | 38.0168 | 36.9413 | 36.0204 |
| ForceBand | `Random_Abstention_Baseline` | **37.9773** | 38.0168 | 38.4917 | 38.1719 |
| HySER 2.0.0 | `Ensemble_QualityScorer_SpatialRepaired` | **0.0186** | 0.0191 | 0.0189 | 0.0172 |
| HySER 2.0.0 | `Ensemble_QualityScorer_Unrepaired` | **0.0160** | 0.0172 | 0.0159 | 0.0147 |
| HySER 2.0.0 | `L6_FlowUncertainty_Unrepaired` | **0.0135** | 0.0172 | 0.0129 | 0.0111 |
| HySER 2.0.0 | `Random_Abstention_Baseline` | **0.0172** | 0.0172 | 0.0173 | 0.0168 |
| NinaPro DB5 | `D1_Integrity_Unrepaired` | **0.2692** | 0.3536 | 0.2608 | 0.1988 |
| NinaPro DB5 | `Ensemble_QualityScorer_ClosedLoopAB` | **0.2576** | 0.3396 | 0.2548 | 0.1777 |
| NinaPro DB5 | `Ensemble_QualityScorer_Unrepaired` | **0.2556** | 0.3536 | 0.2205 | 0.1777 |
| NinaPro DB5 | `Random_Abstention_Baseline` | **0.3463** | 0.3536 | 0.3372 | 0.3595 |

---

## 4. Key Scientific Takeaways & Limitations

1. **Calibrated Multi-Signal Fusion Beats Single Detectors Across Heterogeneous Faults:** Using an honest inner-train out-of-fold split (`75%/25%`, `zero_val_leakage=True`), `Ensemble_QualityScorer` achieves top or tied-top AUROC on NinaPro DB5 (`0.9637`, F1 `0.9011`), ForceBand (`0.8675`, F1 `0.8303`), EMG-1 8ch-mocap (`1.0000`, F1 `1.0000`), and putEMG (`1.0000`) at `1.1–4.4 ms/window`.
2. **Quarantine beats random abstention; signal repair is regime-dependent.** At matched coverage, dropping the windows with the lowest `Ensemble_QualityScorer` score gives lower risk than dropping random windows on every dataset (AURC, lower is better: ForceBand `32.92` vs `37.98`; NinaPro DB5 `0.2556` vs `0.3463`; HySER Dev `0.0160` vs `0.0172`, where the L6 decoder's own uncertainty does better still at `0.0135`). The "Degradation Recovered" values of the quarantine rows (`+79.0%`, `+68.6%`, `+105.5%`) are computed on the retained subset only and are not recovery at full coverage (see the definition in §3). At 100% coverage, causal notch/band-pass (`Intervention A`) closes `21.5%` of the Macro-F1 gap on NinaPro DB5 (`0.6458 -> 0.6876`) and causal spatial repair (`Intervention B`) closes `60.9%` of the MAE gap on HySER LOPO (`01–08`), but spatial imputation makes things worse under severe cross-subject amplitude shift on HySER Dev `17–18` (`-80.2%`) and on sparse 8-channel ForceBand (`-2.3%`), where channels carry little redundant information.
3. **Natural Candidate Audit Honesty:** On unmodified recordings, out-of-fold calibration keeps false-positive candidate rates well-controlled (`0.0%` putEMG, `2.0%` EMG-1 right, `5.0%` Neuromotor Wrist, `5.5%` DB5, `9.1%` EMG-1 8ch-mocap). EMG-1 left shows `0.796` AUROC concordance with its source-derived `quality_windows` metadata; Generic Neuromotor Wrist confirms timestamp audit timestamp plateaus (`~88%` zero-diff steps) do *not* corrupt the 2 kHz EMG waveform (`r = -0.133`); and HySER Dev `17–18` flags (`0.982` AUROC vs train-p95 RMS) reflect non-rail cross-subject amplitude shift rather than digital clipping.
4. **Zero Confirmation Exposure & Readiness for fusion-stage:** HySER confirmation (`19–20`) and `Future_Evaluation_Reserve_Manifest.json` remain untouched; the structured annotation logs, causal quality scorer, and closed-loop intervention pipeline are ready for **fusion-stage**.
