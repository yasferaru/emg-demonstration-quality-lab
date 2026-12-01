# Task 05H Handoff — Learned Methods L3–L4 (Causal EMGFormer Residual Fusion & TinyMyo Masked Reconstruction)

**Status: COMPLETE (PASS) on permitted training/development splits only.** Every L3 multimodal fusion model and L4 self-supervised masked autoencoder / causal transfer predictor was trained **strictly from scratch** inside permitted training folds under matched controls (`force_history=False`, `task_label_input=False`, `causal_only=True`, `zero_val_leakage=True`, `external_checkpoint_used=False`). Raw EgoEMG and Kaiwu Kitchen remain externally blocked (`BLOCKED_EXTERNAL`) and were never accessed. No HySER confirmation arrays (`19–20`), no protected `Future_Evaluation_Reserve_Manifest.json` cohorts, and no Task 04–05G outputs were modified.

---

## 1. Access-Blocker Compliance & Reference Architecture Audits

- **EgoEMG / EMGFormer (`output/methods/source_snapshots/egoemg_readme.source`, commit `6b6e4172b7141d78eda9983a919e6dcbf3a754df`):** Raw EgoEMG and Kaiwu Kitchen remain `BLOCKED_EXTERNAL` (`external_acquisition_attempted=False`). L3 implements EgoEMG's gated residual multimodal fusion paradigm and evaluates it on 5 accessible multimodal datasets verified in Task 05B: **ForceBand** (`2,719` real 30 Hz RGB frames + 1000 Hz 8-ch EMG), **putEMG** (`109` real 576p RGB frames + 5120 Hz 24-ch EMG, plus standalone readability audit of `673` participant-11 depth PNGs without cross-participant fabrication), **NinaPro DB5 & DB2** (EMG + CyberGlove + IMU), and **EMG-1 8ch-mocap** (`OP-001/s003/01`, EMG + IMU + MCAP video availability).
- **Label & Ground-Truth Honesty:** EMG-1 `emg1_supplement_train.csv` 20-DoF pose targets are explicitly tagged `estimated_model_predictions_not_independent_ground_truth` across every benchmark row, summary table, and completion gate.
- **TinyMyo (`output/methods/source_snapshots/tinymyo_readme.source`, commit `d4484feccf62eeec666380cb55b5d5b1d517cd71`, `CC BY-ND 4.0`):** External checkpoints (`PulpBio/TinyMyo`) were NOT loaded due to unverified split overlap; L4 pretrains strictly on unlabeled training-fold EMG only.

---

## 2. Implemented Modules (`output/task_05h/`)

1. **L3 — Causal EMGFormer Residual Fusion ([l3_emgformer_fusion.py](file:///Users/yasmynaferaru/Documents/Codex/2026-11-27/new-chat-3/output/task_05h/l3_emgformer_fusion.py)):**
   - Primary causal EMG Transformer branch (`CausalSTFTFrontEnd` + upper-triangular causal self-attention) paired with `CausalAuxiliaryEncoder` (non-finite sanitization + train-only normalizer + left-padded causal conv) and `CausalGatedResidualFusion` (`h_fused = h_emg + (gate * aux_mask) * ResidualCrossModal(h_emg, h_aux)`).
   - Trained with modality dropout (`p = 0.25`) and auxiliary noise augmentation (`p = 0.15`), guaranteeing exact deterministic zero-gate EMG-only fallback (`max_fallback_diff == 0.0`) when auxiliary vision/kinematic inputs are absent, masked, or `NaN`/`Inf`-corrupted.
   - Verified by `verify_l3_causality_and_modality_fallback` (`max_emg_future_diff == 0.0`, `max_aux_future_diff == 0.0`, `max_emg_future_grad == 0.0`, `max_aux_future_grad == 0.0`, `max_fallback_nan_diff == 0.0`).

2. **L4 — TinyMyo Masked Autoencoder & Causal Predictor ([l4_tinymyo_masked.py](file:///Users/yasmynaferaru/Documents/Codex/2026-11-27/new-chat-3/output/task_05h/l4_tinymyo_masked.py)):**
   - `ChannelAwarePatchEmbed` (shared per-channel temporal patch encoder + learned channel-slot embeddings + train-only normalizer) + `RoPETransformerBlock` (genuine Rotary Position Embeddings) + `TinyMyoMaskedAutoencoder` (`45%` mixed contiguous span + scattered masking, `MSE + 0.25 * spectral/envelope` reconstruction loss).
   - `CausalTinyMyoPredictor`: transfers pretrained encoder weights with an enforced upper-triangular causal attention mask (`causal=True`, `j > i` blocked), verified by `verify_l4_causality_and_no_leakage` (`max_forward_diff == 0.0`, `max_future_grad == 0.0`, exact deterministic weight repeatability).
   - `compute_anomaly_score`: deterministic 2-pass complementary masked reconstruction error strictly within each window (zero cross-window leakage) to score out-of-distribution / corrupted EMG.

---

## 3. Permitted Benchmark Findings ([L3_L4_Benchmark.csv](file:///Users/yasmynaferaru/Documents/Codex/2026-11-27/new-chat-3/output/task_05h/L3_L4_Benchmark.csv), [L3_L4_Summary.md](file:///Users/yasmynaferaru/Documents/Codex/2026-11-27/new-chat-3/output/task_05h/L3_L4_Summary.md))

Evaluated across **158 per-fold & aggregate rows spanning 11 protocols**:

### L3 Multimodal Fusion & Missing-Vision Ablations
- **ForceBand (`forceband_rgb_4block_cv`, Raw 1000 Hz 8-ch EMG + Real 30 Hz RGB Video):**
  - `L3_EMGFormer_RGBFusion_Clean`: **`MAE = 25.101`** (`RMSE = 51.978`, `r = 0.705`, `R² = 0.479`) — improving over `L3_EMGFormer_EMGOnly` (`25.482` MAE / `53.311` RMSE) and beating prior Task 05G `L1` (`28.607`) and Task 05E `causal_lag3_hgb` (`30.446`).
  - Under **dropped vision** (`25.314`), **NaN auto-fallback** (`25.314`, exact zero-gate match), and **3σ noisy vision** (`25.402`), degradation is `< 0.30` MAE.
- **NinaPro DB5 (`12-class 3-fold rep CV`, EMG + CyberGlove & IMU):**
  - Clean fusion achieves **`92.27%` Acc / `0.9110` Macro-F1** (**`+10.99` Macro-F1** over EMG-only `0.8011`); retains `0.8352` Macro-F1 under `3σ` noisy auxiliary and cleanly falls back to `0.7794` Macro-F1 under dropped/NaN auxiliary.
- **NinaPro DB2 (`17-class 3-fold rep CV`, EMG + CyberGlove & IMU):**
  - Clean fusion achieves **`80.64%` Acc / `0.7975` Macro-F1** (**`+9.76` Macro-F1** over EMG-only `0.6999`); retains `0.7493` under `3σ` noisy auxiliary and cleanly falls back to `0.6770` under dropped/NaN auxiliary.
- **putEMG (`576p RGB + 24-ch EMG`) & EMG-1 8ch-mocap (`IMU + MCAP Coverage -> Estimated Pose Supplement*`):**
  - `putEMG`: fusion (`1.677–1.718` MAE, `r = 1.000`) matches/improves slightly over EMG-only (`1.736`) with exact `NaN` auto-fallback.
  - `EMG-1 8ch-mocap` (`*estimated pose predictions, NOT ground truth`): clean fusion improves MAE from `5.612` to `5.443 deg` (`R² = 0.732` vs `0.722`) across `110` aligned 250 ms windows (`110/110` with MCAP video coverage).

### L4 TinyMyo Pretrain-vs-Scratch & Masked-Reconstruction Anomaly Scoring
- **Masked-Reconstruction Anomaly Detection (Strong Separation):**
  - **NinaPro DB5:** **`AUROC = 0.9787`** combined (`6.77x` corrupt/clean ratio), with **`1.0000`** AUROC on rail saturation (`10.79x`), Gaussian noise burst (`8.33x`), and powerline hum (`5.47x`), and `0.9147` (`2.50x`) on single-channel detachment.
  - **ForceBand:** **`AUROC = 0.8805`** combined (`2.72x` separation ratio; `0.876–0.884` across all 4 corruption regimes).
- **Pretrain-vs-Scratch Supervised Transfer (Honest Bounded-Data Finding):**
  - When MAE pretraining is restricted strictly to the same small training folds (zero extra unlabeled corpus) and transferred from bidirectional pretraining (`causal=False`) to strictly causal downstream inference (`causal=True`), `L4_TinyMyo_Pretrained_FT` slightly trails `L4_TinyMyo_Scratch` on ForceBand (`54.02` vs `50.25` MAE), HySER LOPO (`0.0558` vs `0.0540 V`), HySER Dev (`0.0339` vs `0.0322 V`), and DB5 (`0.6771` vs `0.7123` Macro-F1), highlighting bidirectional-to-causal attention shift and limited unlabeled corpus scale as key constraints for in-fold foundation-model transfer.

---

## 4. Tests & Preservation Gates

Executed on Python 3.14.6 (`/Library/Frameworks/Python.framework/Versions/3.14/bin/python3`) without bare root `pytest`:
- **Existing suites (`137 / 137 PASS`):** `66` Task 05B + `12` Task 05B.2 + `14` Task 05C + `15` Task 05D + `10` Task 05E + `11` Task 05F + `9` Task 05G.
- **New Task 05H suite (`8 / 8 PASS`, [test_task_05h.py](file:///Users/yasmynaferaru/Documents/Codex/2026-11-27/new-chat-3/output/task_05h/test_task_05h.py)):** exact temporal causality for L3 & L4, partial/complete missing-modality & `NaN`/`Inf` zero-gate fallback, zero validation leakage & z-clip bounding, deterministic L4 anomaly separation (`AUROC > 0.95`), access-blocker & estimated-pose provenance checks, and full preservation.
- **Grand total:** **`145 / 145 PASS (100%)`**
- **Preservation ([Completion_Gate.json](file:///Users/yasmynaferaru/Documents/Codex/2026-11-27/new-chat-3/output/task_05h/Completion_Gate.json)):** `637 / 637` Task 04 snapshot files, `15 / 15` checked training samples, `Future_Evaluation_Reserve_Manifest.json` SHA-256, and all pinned Task 05C (`12`), 05D (`12`), 05E (`9`), 05F (`10`), and 05G (`9`) artifacts verified unchanged.
