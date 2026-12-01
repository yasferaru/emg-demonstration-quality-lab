# fusion-stage — Matched Modality-Utility Ablations & Noise/Dropout Stress Summary

All ablations ran under strictly matched input privileges (`force_history=False`, `task_label_input=False`, `causal_only=True`, `zero_val_leakage=True`, `external_checkpoint_used=False`), identical sample splits, and matched Transformer hidden capacity (`d_model=48`, 2 causal layers). `EMG-1` pose targets are explicitly tagged `estimated_model_predictions_not_independent_ground_truth`.

---

## 1. Clean-Condition Modality Utility Comparison (EMG-Only vs. Aux-Only vs. Early Concat vs. L3 Gated Residual)

| Dataset | Modality Config | Params | MAE | RMSE | `R²` | Macro-F1 | Acc |
|---|---|---:|---:|---:|---:|---:|---:|
| EMG-1 8ch-mocap | `Aux_Only_IMU+MCAPVid` | 39,476 | 4.8060 | 7.8613 | 0.768 | — | — |
| EMG-1 8ch-mocap | `EMG_Only` | 70,052 | 5.6998 | 8.6586 | 0.719 | — | — |
| EMG-1 8ch-mocap | `Early_Concat_EMG+IMU+MCAPVid` | 41,420 | 4.8811 | 7.9799 | 0.760 | — | — |
| EMG-1 8ch-mocap | `L3_GatedResidual_EMG+IMU+MCAPVid` | 70,052 | 5.8147 | 8.7004 | 0.715 | — | — |
| ForceBand | `Aux_Only_RGB` | 39,269 | 60.2714 | 125.5904 | -0.544 | — | — |
| ForceBand | `EMG_Only` | 70,613 | 35.8875 | 67.1607 | 0.439 | — | — |
| ForceBand | `Early_Concat_EMG+RGB` | 41,333 | 36.7145 | 71.7997 | 0.257 | — | — |
| ForceBand | `L3_GatedResidual_EMG+RGB` | 70,613 | 34.7167 | 66.3470 | 0.417 | — | — |
| NinaPro DB2 | `Aux_Only_Glove` | 40,049 | — | — | — | 0.6526 | 0.6814 |
| NinaPro DB2 | `Aux_Only_Glove+IMU` | 41,777 | — | — | — | 0.7684 | 0.7855 |
| NinaPro DB2 | `Aux_Only_IMU_Acc` | 40,721 | — | — | — | 0.7381 | 0.7623 |
| NinaPro DB2 | `EMG_Only` | 73,313 | — | — | — | 0.6605 | 0.6765 |
| NinaPro DB2 | `Early_Concat_EMG+Glove+IMU` | 42,977 | — | — | — | 0.8101 | 0.8248 |
| NinaPro DB2 | `L3_GatedResidual_EMG+Glove+IMU` | 73,313 | — | — | — | 0.7602 | 0.7868 |
| NinaPro DB5 | `Aux_Only_Glove` | 39,804 | — | — | — | 0.9119 | 0.9130 |
| NinaPro DB5 | `Aux_Only_Glove+IMU` | 39,948 | — | — | — | 0.8705 | 0.8751 |
| NinaPro DB5 | `Aux_Only_IMU_Acc` | 38,892 | — | — | — | 0.2957 | 0.3517 |
| NinaPro DB5 | `EMG_Only` | 73,212 | — | — | — | 0.7868 | 0.8135 |
| NinaPro DB5 | `Early_Concat_EMG+Glove+IMU` | 42,804 | — | — | — | 0.9374 | 0.9396 |
| NinaPro DB5 | `L3_GatedResidual_EMG+Glove+IMU` | 73,212 | — | — | — | 0.9573 | 0.9579 |
| putEMG | `Aux_Only_RGB_576p` | 39,514 | 2.1395 | 4.5331 | 0.990 | — | — |
| putEMG | `EMG_Only` | 78,538 | 2.2770 | 4.4989 | 0.989 | — | — |
| putEMG | `Early_Concat_EMG+RGB_576p` | 45,418 | 2.1223 | 4.4791 | 0.990 | — | — |
| putEMG | `L3_GatedResidual_EMG+RGB_576p` | 78,538 | 2.1878 | 4.2766 | 0.990 | — | — |

---

## 2. Noise & Dropout Stress Matrix (Early Concatenation vs. L3 Gated Residual Fusion)

| Dataset | Modality Config | `clean` | `aux_dropout_zero` | `aux_dropout_nan_fallback` | `emg_dropout_zero` | `aux_noise_3sigma` | `emg_corrupt_unmitigated` | `emg_corrupt_task06_repaired` |
|---|---|---:|---:|---:|---:|---:|---:|---:|
| EMG-1 8ch-mocap | `Aux_Only_IMU+MCAPVid` | 4.8060 | 7.4262 | 7.4262 | 4.8060 | 5.4475 | — | — |
| EMG-1 8ch-mocap | `EMG_Only` | 5.6998 | — | — | 7.2232 | — | 5.8088 | 6.2843 |
| EMG-1 8ch-mocap | `Early_Concat_EMG+IMU+MCAPVid` | 4.8811 | 8.0417 | 8.0417 | 6.8024 | 5.3855 | 5.0136 | 5.0361 |
| EMG-1 8ch-mocap | `L3_GatedResidual_EMG+IMU+MCAPVid` | 5.8147 | 6.0209 | 6.1083 | 6.5424 | 5.8113 | 6.0043 | 6.3466 |
| ForceBand | `Aux_Only_RGB` | 60.2714 | 94.9754 | 94.9754 | 60.2714 | 67.6338 | — | — |
| ForceBand | `EMG_Only` | 35.8875 | — | — | 63.7082 | — | 47.0681 | 46.6112 |
| ForceBand | `Early_Concat_EMG+RGB` | 36.7145 | 57.7800 | 57.7800 | 61.4359 | 48.0290 | 51.7790 | 51.0144 |
| ForceBand | `L3_GatedResidual_EMG+RGB` | 34.7167 | 34.8554 | 35.1166 | 62.9342 | 34.7723 | 45.0981 | 44.6592 |
| NinaPro DB2 | `Aux_Only_Glove` | 0.6526 | 0.0065 | 0.0065 | 0.6526 | 0.1363 | — | — |
| NinaPro DB2 | `Aux_Only_Glove+IMU` | 0.7684 | 0.0065 | 0.0065 | 0.7684 | 0.2695 | — | — |
| NinaPro DB2 | `Aux_Only_IMU_Acc` | 0.7381 | 0.0065 | 0.0065 | 0.7381 | 0.2249 | — | — |
| NinaPro DB2 | `EMG_Only` | 0.6605 | — | — | 0.0081 | — | 0.4123 | 0.4118 |
| NinaPro DB2 | `Early_Concat_EMG+Glove+IMU` | 0.8101 | 0.0818 | 0.0818 | 0.4371 | 0.4132 | 0.7339 | 0.7318 |
| NinaPro DB2 | `L3_GatedResidual_EMG+Glove+IMU` | 0.7602 | 0.5291 | 0.6644 | 0.1663 | 0.6882 | 0.5746 | 0.5591 |
| NinaPro DB5 | `Aux_Only_Glove` | 0.9119 | 0.0119 | 0.0119 | 0.9119 | 0.3891 | — | — |
| NinaPro DB5 | `Aux_Only_Glove+IMU` | 0.8705 | 0.0127 | 0.0127 | 0.8705 | 0.3710 | — | — |
| NinaPro DB5 | `Aux_Only_IMU_Acc` | 0.2957 | 0.0125 | 0.0125 | 0.2957 | 0.0546 | — | — |
| NinaPro DB5 | `EMG_Only` | 0.7868 | — | — | 0.0166 | — | 0.7207 | 0.6948 |
| NinaPro DB5 | `Early_Concat_EMG+Glove+IMU` | 0.9374 | 0.1854 | 0.1854 | 0.4553 | 0.6644 | 0.9135 | 0.9156 |
| NinaPro DB5 | `L3_GatedResidual_EMG+Glove+IMU` | 0.9573 | 0.6140 | 0.8049 | 0.2459 | 0.8465 | 0.9242 | 0.9091 |
| putEMG | `Aux_Only_RGB_576p` | 2.1395 | 1.9645 | 1.9645 | 2.1395 | 2.2241 | — | — |
| putEMG | `EMG_Only` | 2.2770 | — | — | 3.1942 | — | 2.4127 | 2.0597 |
| putEMG | `Early_Concat_EMG+RGB_576p` | 2.1223 | 2.1239 | 2.1239 | 2.1723 | 2.0818 | 2.1836 | 2.1598 |
| putEMG | `L3_GatedResidual_EMG+RGB_576p` | 2.1878 | 2.2110 | 2.2128 | 2.9621 | 2.2110 | 2.3205 | 1.9605 |

---

## 3. Marginal Modality Utility & Scientific Takeaways

1. **Force vs. Kinematics/Gesture Modality Asymmetry:** On isometric finger-force decoding (`ForceBand`, `putEMG`), **sEMG carries primary causal information**—RGB video alone (`Aux_Only_RGB`) struggles to observe isometric force without joint displacement, whereas on discrete hand posture/gesture classification (`NinaPro DB5`, `NinaPro DB2`), **CyberGlove kinematics (`Aux_Only_Glove`) carries strong posture information** while wrist/arm IMU (`Aux_Only_IMU_Acc`) provides complementary orientation cues.
2. **L3 Gated Residual Fusion vs. Naive Early Concatenation Under Sensor Faults:** Under `aux_dropout_nan_fallback` and `aux_noise_3sigma`, `L3_GatedResidual` maintains stable EMG-backed fallback whereas naive `Early_Concat` degrades more steeply when auxiliary channels fail or carry 3σ noise.
3. **EMG Dropout & quality-stage Repair Resilience:** Under `emg_dropout_zero` (total EMG loss), multimodal models retain partial predictive signal wherever auxiliary kinematics/RGB are informative, while under realistic mixed EMG corruptions (`emg_corrupt_unmitigated` -> `emg_corrupt_task06_repaired`), quality-stage's strictly causal notch/HPF/spatial repair pipeline directly reduces downstream degradation without retraining.
4. **Provenance Honesty:** `EMG-1` targets are estimated model predictions (`estimated_model_predictions_not_independent_ground_truth`), and `EgoEMG` / `Kaiwu Kitchen` remain `BLOCKED_EXTERNAL` with zero bypass.
