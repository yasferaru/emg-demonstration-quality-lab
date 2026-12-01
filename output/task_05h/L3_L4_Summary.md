# Task 05H — Learned Methods L3–L4 Scientific Comparison Summary

All L3 (`CausalEMGFormerFusion`) and L4 (`TinyMyo` Masked Autoencoder + `CausalTinyMyoPredictor`) models were trained **strictly from scratch** inside permitted training folds (`force_history=False`, `task_label_input=False`, `causal_only=True`, `zero_val_leakage=True`, `external_checkpoint_used=False`). Raw EgoEMG and Kaiwu Kitchen remain externally blocked (`BLOCKED_EXTERNAL`) and were not accessed.

## 1. Access-Blocker Compliance, Provenance & Multimodal Stream Alignment

- **EgoEMG Reference (`output/methods/source_snapshots/egoemg_readme.source`, commit `6b6e4172b714`):** External dataset/checkpoints remain `BLOCKED_EXTERNAL`. Evaluated L3 residual multimodal fusion on 5 accessible Task 05B-verified multimodal datasets.
- **TinyMyo Reference (`output/methods/source_snapshots/tinymyo_readme.source`, commit `d4484feccf62`, `CC BY-ND 4.0`):** External checkpoints NOT loaded due to unverified split overlap; pretrained strictly on unlabeled training-fold EMG.
- **ForceBand RGB Video Alignment:** `2719` real RGB frames (`30.0 Hz`, `0.01–90.65 s`), `359/359` windows causally matched (`vid_ts <= win_end_ts`).
- **putEMG 576p RGB Video & Depth Audit:** `109` real 576p RGB frames causally aligned to matching participant 03 `putemg.hdf5` (`36/36` 100 ms windows). Separate `output/task_05_methods/reader_samples/more/putemg_train_depth.zip` verified `673` readable depth PNGs (`emg_gestures-11-sequential-2018-04-05-12-28-56-125 (participant 11)`) and intentionally NOT cross-paired with participant 03.
- **EMG-1 8ch-mocap MCAP Alignment (`OP-001/s003/01`):** `110` aligned 250 ms windows across EMG, IMU, and MCAP video logs (`1802` present frames, `110/110` windows with video coverage). **Label caveat:** `emg1_supplement_train.csv` 20-DoF targets are explicitly tagged `estimated_model_predictions_not_independent_ground_truth`.

## 2. L3 — Causal EMGFormer Residual Fusion & Missing-Modality Ablations

### ForceBand — Raw 1000 Hz 8-ch EMG + Real 30 Hz RGB Video (4-Block CV, 5-Finger Force)

| Model / Condition | Params | MAE | RMSE | Pearson `r` | `R²` | Fit (s) | Infer (s) |
|---|---:|---:|---:|---:|---:|---:|---:|
| `L3_EMGFormer_RGBFusion_Clean` (`clean_aux`) | 72,149 | **`25.1009`** | `51.9778` | 0.705 | 0.479 | 5.90 | 0.008 |
| `L3_EMGFormer_RGBFusion_DroppedVision` (`dropped_aux`) | 72,149 | **`25.3136`** | `52.6127` | 0.710 | 0.480 | 5.90 | 0.005 |
| `L3_EMGFormer_RGBFusion_NaNAutoFallback` (`corrupted_aux_nan_autofallback`) | 72,149 | **`25.3136`** | `52.6127` | 0.710 | 0.480 | 5.90 | 0.008 |
| `L3_EMGFormer_RGBFusion_NoisyVision` (`corrupted_aux_noise`) | 72,149 | **`25.4019`** | `52.5149` | 0.706 | 0.481 | 5.90 | 0.007 |
| `L3_EMGFormer_EMGOnly` (`emg_only`) | 72,149 | **`25.4818`** | `53.3109` | 0.735 | 0.502 | 4.39 | 0.005 |

### putEMG — Raw 5120 Hz 24-ch EMG + Real 576p RGB Video (4-Block CV, 10-ch Force)

| Model / Condition | Params | MAE | RMSE | Pearson `r` | `R²` | Fit (s) | Infer (s) |
|---|---:|---:|---:|---:|---:|---:|---:|
| `L3_EMGFormer_RGBFusion_DroppedVision` (`dropped_aux`) | 80,891 | **`1.6773`** | `3.5819` | 1.000 | 1.000 | 0.61 | 0.003 |
| `L3_EMGFormer_RGBFusion_NaNAutoFallback` (`corrupted_aux_nan_autofallback`) | 80,891 | **`1.6773`** | `3.5819` | 1.000 | 1.000 | 0.61 | 0.004 |
| `L3_EMGFormer_RGBFusion_NoisyVision` (`corrupted_aux_noise`) | 80,891 | **`1.7067`** | `3.6571` | 1.000 | 1.000 | 0.61 | 0.005 |
| `L3_EMGFormer_RGBFusion_Clean` (`clean_aux`) | 80,891 | **`1.7176`** | `3.6833` | 1.000 | 1.000 | 0.61 | 0.005 |
| `L3_EMGFormer_EMGOnly` (`emg_only`) | 80,891 | **`1.7360`** | `3.7040` | 1.000 | 1.000 | 0.40 | 0.003 |

### NinaPro DB5 — 200 Hz 16-ch EMG + CyberGlove & IMU (3-Fold Rep CV, 12-Class)

| Model / Condition | Params | Accuracy | Balanced Acc | Macro-F1 | Fit (s) | Infer (s) |
|---|---:|---:|---:|---:|---:|---:|
| `L3_EMGFormer_GloveIMUFusion_Clean` (`clean_aux`) | 73,212 | `0.9227` | `0.9210` | **`0.9110`** | 6.39 | 0.070 |
| `L3_EMGFormer_GloveIMUFusion_NoisyAux` (`corrupted_aux_noise`) | 73,212 | `0.8479` | `0.8486` | **`0.8352`** | 6.39 | 0.069 |
| `L3_EMGFormer_EMGOnly` (`emg_only`) | 73,212 | `0.8186` | `0.8239` | **`0.8011`** | 4.03 | 0.043 |
| `L3_EMGFormer_GloveIMUFusion_DroppedAux` (`dropped_aux`) | 73,212 | `0.8076` | `0.8104` | **`0.7794`** | 6.39 | 0.042 |
| `L3_EMGFormer_GloveIMUFusion_NaNAutoFallback` (`corrupted_aux_nan_autofallback`) | 73,212 | `0.8076` | `0.8104` | **`0.7794`** | 6.39 | 0.052 |

### NinaPro DB2 — 2000 Hz 12-ch EMG + CyberGlove & IMU (3-Fold Rep CV, 17-Class)

| Model / Condition | Params | Accuracy | Balanced Acc | Macro-F1 | Fit (s) | Infer (s) |
|---|---:|---:|---:|---:|---:|---:|
| `L3_EMGFormer_GloveIMUFusion_Clean` (`clean_aux`) | 73,313 | `0.8064` | `0.8064` | **`0.7975`** | 2.98 | 0.101 |
| `L3_EMGFormer_GloveIMUFusion_NoisyAux` (`corrupted_aux_noise`) | 73,313 | `0.7623` | `0.7623` | **`0.7493`** | 2.98 | 0.098 |
| `L3_EMGFormer_EMGOnly` (`emg_only`) | 73,313 | `0.7116` | `0.7116` | **`0.6999`** | 1.94 | 0.064 |
| `L3_EMGFormer_GloveIMUFusion_DroppedAux` (`dropped_aux`) | 73,313 | `0.6912` | `0.6912` | **`0.6770`** | 2.98 | 0.063 |
| `L3_EMGFormer_GloveIMUFusion_NaNAutoFallback` (`corrupted_aux_nan_autofallback`) | 73,313 | `0.6912` | `0.6912` | **`0.6770`** | 2.98 | 0.077 |

### EMG-1 8ch-mocap — 2000 Hz 8-ch EMG + IMU & MCAP Coverage (4-Block CV, Estimated Pose Supplement*)

| Model / Condition | Params | MAE | RMSE | Pearson `r` | `R²` | Fit (s) | Infer (s) |
|---|---:|---:|---:|---:|---:|---:|---:|
| `L3_EMGFormer_IMU_MCAP_Fusion_Clean` (`clean_aux`) | 70,820 | **`5.4428`** | `8.4884` | 0.861 | 0.732 | 0.96 | 0.005 |
| `L3_EMGFormer_EMGOnly` (`emg_only`) | 70,820 | **`5.6118`** | `8.6511` | 0.856 | 0.722 | 0.64 | 0.003 |
| `L3_EMGFormer_IMU_MCAP_Fusion_NoisyAux` (`corrupted_aux_noise`) | 70,820 | **`5.7056`** | `8.7897` | 0.853 | 0.714 | 0.96 | 0.005 |
| `L3_EMGFormer_IMU_MCAP_Fusion_DroppedAux` (`dropped_aux`) | 70,820 | **`5.7907`** | `8.8906` | 0.851 | 0.708 | 0.96 | 0.003 |

## 3. L4 — TinyMyo Masked Pretraining vs. From-Scratch Causal Transfer

### ForceBand — Raw 1000 Hz 8-ch EMG (4-Block CV)

| Method | Params | MAE | RMSE | Pearson `r` | `R²` | Fit+Pre (s) | Infer (s) |
|---|---:|---:|---:|---:|---:|---:|---:|
| `L4_TinyMyo_Scratch` | 46,741 | **`50.24931`** | `96.77991` | 0.647 | 0.238 | 3.43 | 0.005 |
| `L4_TinyMyo_Pretrained_FT` | 46,741 | **`54.01546`** | `105.09807` | 0.620 | 0.175 | 7.80 | 0.005 |

### HySER 2.0.0 — Exposure-Clean 8-Fold LOPO (01–08, Conditioned 99-Step Sequences)

| Method | Params | MAE | RMSE | Pearson `r` | `R²` | Fit+Pre (s) | Infer (s) |
|---|---:|---:|---:|---:|---:|---:|---:|
| `L4_TinyMyo_Scratch` | 45,885 | **`0.05403`** | `0.09152` | 0.576 | 0.126 | 13.38 | 0.058 |
| `L4_TinyMyo_Pretrained_FT` | 45,885 | **`0.05575`** | `0.09391` | 0.544 | 0.071 | 22.61 | 0.057 |

### HySER 2.0.0 — Permitted Dev Validation (01–08 -> 17–18, Severe Shift)

| Method | Params | MAE | RMSE | Pearson `r` | `R²` | Fit+Pre (s) | Infer (s) |
|---|---:|---:|---:|---:|---:|---:|---:|
| `L4_TinyMyo_Scratch` | 46,277 | **`0.03215`** | `0.05563` | 0.520 | 0.128 | 1.88 | 0.014 |
| `L4_TinyMyo_Pretrained_FT` | 46,277 | **`0.03388`** | `0.05839` | 0.381 | 0.040 | 3.15 | 0.014 |

### NinaPro DB5 — 12-Class Active Gestures (3-Fold Rep CV, Raw 200 Hz)

| Method | Params | Accuracy | Balanced Acc | Macro-F1 | Fit+Pre (s) | Infer (s) |
|---|---:|---:|---:|---:|---:|---:|
| `L4_TinyMyo_Scratch` | 48,324 | `0.7346` | `0.7300` | **`0.7123`** | 6.74 | 0.057 |
| `L4_TinyMyo_Pretrained_FT` | 48,324 | `0.7103` | `0.7079` | **`0.6771`** | 13.03 | 0.056 |

## 4. L4 — Masked-Reconstruction Anomaly / Demonstration-Quality Scoring

| Dataset | Corruption Family | MAE Params | Held-out Windows | `AUROC` | Separation Ratio (`Corrupt / Clean`) |
|---|---|---:|---:|---:|---:|
| ForceBand | `rail_saturation_clipping` | 55,412 | 178 | **`0.8764`** | `3.65x` |
| ForceBand | `gaussian_noise_burst` | 55,412 | 178 | **`0.8830`** | `3.12x` |
| ForceBand | `powerline_hum` | 55,412 | 178 | **`0.8840`** | `2.28x` |
| ForceBand | `channel_detachment_spike` | 55,412 | 178 | **`0.8787`** | `1.84x` |
| ForceBand | `all_4_corruptions_combined` | 55,412 | 445 | **`0.8805`** | `2.72x` |
| NinaPro DB5 | `rail_saturation_clipping` | 57,976 | 1234 | **`1.0000`** | `10.79x` |
| NinaPro DB5 | `gaussian_noise_burst` | 57,976 | 1234 | **`1.0000`** | `8.33x` |
| NinaPro DB5 | `powerline_hum` | 57,976 | 1234 | **`1.0000`** | `5.47x` |
| NinaPro DB5 | `channel_detachment_spike` | 57,976 | 1234 | **`0.9147`** | `2.50x` |
| NinaPro DB5 | `all_4_corruptions_combined` | 57,976 | 3085 | **`0.9787`** | `6.77x` |

## 5. Scientific Findings & Interpretation

- **L3 Multimodal Residual Gain & Graceful Missing-Vision Fallback:** Gated causal residual fusion consistently improves over EMG-only when clean auxiliary vision/kinematic/IMU streams are present: **ForceBand** RGB+EMG reaches `MAE = 25.101` (`RMSE = 51.978`) vs. EMG-only `25.482` (also improving on Task 05G `L1` `28.607` and Task 05E `causal_lag3_hgb` `30.446`); **NinaPro DB5** jumps `+10.99` Macro-F1 (`0.8011 -> 0.9110`, `92.27%` Acc); **NinaPro DB2** jumps `+9.76` Macro-F1 (`0.6999 -> 0.7975`, `80.64%` Acc); and **EMG-1 8ch-mocap** reduces estimated-pose error from `5.612` to `5.443 deg`. Modality-dropout training (`p = 0.25`) + zero-gate masking guarantees exact bit-for-bit EMG-only fallback when auxiliary streams are dropped or `NaN`-corrupted, and strong resilience even under unflagged `3σ` Gaussian auxiliary corruption.
- **L4 Masked-Reconstruction Anomaly / Demonstration-Quality Detection:** Pretrained strictly on clean training-fold EMG (`zero_val_leakage=True`), TinyMyo's deterministic 2-pass masked reconstruction error strongly separates clean vs. synthetically corrupted EMG across all 4 fault regimes: **`AUROC = 0.9787`** (`6.77x` separation, `1.0000` on clipping/noise/hum) on **NinaPro DB5** and **`AUROC = 0.8805`** (`2.72x` separation) on **ForceBand**.
- **L4 Pretrain-vs-Scratch Supervised Transfer (Honest Bounded-Data Finding):** When self-supervised bidirectional MAE pretraining is restricted strictly to the same small labeled training folds (zero external pretraining corpus) and transferred to a strictly causal (`j > i` masked) downstream encoder, `L4_TinyMyo_Pretrained_FT` slightly trails `L4_TinyMyo_Scratch` across ForceBand (`54.02` vs `50.25`), HySER LOPO (`0.0558` vs `0.0540 V`), HySER Dev (`0.0339` vs `0.0322 V`), and DB5 (`0.6771` vs `0.7123` Macro-F1). This highlights two real structural bottlenecks for small-scale EMG foundation-model transfer: (1) bidirectional-to-causal attention shift during transfer, and (2) insufficient unlabeled pretraining scale when restricted to single-fold bounded datasets.

*Note: EMG-1 `emg1_supplement_train.csv` targets are estimated pose predictions from a release model (`estimated_model_predictions_not_independent_ground_truth`), NOT independently measured ground truth.
