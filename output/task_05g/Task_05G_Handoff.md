# Task 05G Handoff — Learned Methods L1–L2 (Causal Spectrogram Transformer, TCN & RNN)

**Status: COMPLETE (PASS) on permitted training/development splits only.** Every neural architecture was initialized deterministically and trained **strictly from scratch** inside permitted training folds under matched sensor-free input privileges (`force_history=False`, `task_label_input=False`, `causal_only=True`, `zero_val_leakage=True`, `external_checkpoint_used=False`). No HySER confirmation arrays (`19–20`), no protected `Future_Evaluation_Reserve_Manifest.json` cohorts, and no Task 04, 05B, 05C, 05D, 05E, or 05F outputs were modified or consumed.

---

## 1. Checkpoint Provenance & Reference Architecture Audit

- **ForceBand EMG2Force Reference (`output/benchmark/forceband_continuation/source/emg2force`, commit `4e02176289acb3b70121ead16f3d1272a0b0d67d`):**
  - Inspected local `emg2force.ckpt` (`29,007,773` params, SHA-256 `f528b3fb72ee7ea3edebb03ca77e24e7fd66d08322fb3a95601dfc947176f01a`), `model.py`, and `encoder.py`.
  - **Not loaded / not used for initialization** because: (1) ForceBand recordings are described as its pretraining corpus with unverified membership; (2) `SpectroDINOEncoder` uses non-causal `torch.stft(..., center=True, pad_mode="reflect")`, full-window standardization across the entire time axis, bidirectional ViT patch attention, and full-window `F.interpolate`; (3) `BasicTransformer` runs `nn.TransformerEncoder` without a causal mask; and (4) it receives unmatched 10-channel IMU + `use_prev_force` teacher-forced/recursive target history.
- **emg2pose Reference (`output/methods/source_snapshots/emg2pose_pose_modules.source`, commit `5f6f62b1a0a08426adffe55900842e75a8adb38c`):**
  - No local pre-trained checkpoint exists in the workspace. Reference `right_context` future lookahead and `provide_initial_pos` ground-truth state anchoring were strictly removed (`right_context=0`, `force_history=False`, `initial_pos=None`).

---

## 2. Implemented Modules (`output/task_05g/`)

1. **L1 — Causal EMG2Force Spectrogram Transformer ([l1_spectrogram_transformer.py](file:///Users/yasmynaferaru/Documents/Codex/2026-11-27/new-chat-3/output/task_05g/l1_spectrogram_transformer.py)):**
   - `CausalSTFTFrontEnd`: left-only zero-padded causal STFT (`rfft` log-magnitude, no `center=True`, no future frame padding) + fixed linear frequency-bin pooling matrix (CPU- and MPS-safe, zero cross-time mixing) + causal RMS envelope + train-only channel-frequency normalizer with symmetric `[-5, +5]` z-clipping.
   - `CausalSpectrogramTransformer`: sinusoidal positional encodings + explicit upper-triangular masked multi-head self-attention blocking all $j > i$ + pre-LN residual MLP blocks + linear prediction head.
   - Verified strictly causal by `verify_l1_strict_causality` (`max_forward_diff == 0.0` AND `max_future_grad == 0.0`, `max_past_grad > 0.0`) on both raw-waveform and sequence modulation-STFT modes.

2. **L2 — Causal Dilated TCN & Unidirectional RNN ([l2_tcn_rnn.py](file:///Users/yasmynaferaru/Documents/Codex/2026-11-27/new-chat-3/output/task_05g/l2_tcn_rnn.py)):**
   - `CausalStridedConvStem`: train-only per-channel normalizer + z-clipping + optional rectified dual branch `[x_norm, |x_norm|]` + left-padded causal strided 1D conv blocks.
   - **L2a (`CausalEMGTCN`):** left-padded exponentially dilated 1D causal residual blocks (`dilations=(1, 2, 4, 8)`) + strictly per-timestep `CausalChannelLayerNorm` / `CausalGroupNorm1d` (avoiding PyTorch `nn.GroupNorm`'s cross-time future leakage) + `GELU`/`SiLU` + trial-boundary segment resets.
   - **L2b (`CausalEMGRNN`):** unidirectional (`bidirectional=False`) multi-layer `GRU` or `LSTM` with residual skip projection and explicit hidden-state resets (`hx=None`) at every trial boundary.
   - Verified strictly causal by `verify_l2_strict_causality` (`max_forward_diff == 0.0`, `max_future_grad == 0.0`) and `verify_trial_boundary_reset` (`max_trial1_diff == 0.0`).

3. **Unified Leakage-Safe Trainer & Benchmark ([run_l1_l2_benchmark.py](file:///Users/yasmynaferaru/Documents/Codex/2026-11-27/new-chat-3/output/task_05g/run_l1_l2_benchmark.py)):**
   - `LeakageSafeSequenceTrainer`: deterministic Huber/Smooth-L1/MSE optimization with `AdamW`, cosine/step LR schedule, gradient clipping (`max_norm=1.0`), train-only input & target scaling, and group-disjoint inner-fold early stopping strictly inside outer training folds (`zero_val_leakage=True`).
   - Verified on PyTorch `2.15.0` (Apple Silicon CPU `6` threads for bit-exact determinism; Apple Silicon MPS available = `True`, L1 ForceBand full 22.5 s block smoke inference = `1.152 ms`).

---

## 3. Permitted Benchmark Findings ([L1_L2_Benchmark.csv](file:///Users/yasmynaferaru/Documents/Codex/2026-11-27/new-chat-3/output/task_05g/L1_L2_Benchmark.csv), [L1_L2_Summary.md](file:///Users/yasmynaferaru/Documents/Codex/2026-11-27/new-chat-3/output/task_05g/L1_L2_Summary.md))

Evaluated across **80 per-fold & aggregate rows spanning 4 permitted protocols and 3 datasets**:

- **ForceBand (`forceband_train_4block_cv`, Raw 1000 Hz 8-ch EMG -> 5-Finger Force):**
  - **`L1_CausalSpectrogramTransformer`** (`44,933` params, `6.33 s` total 4-fold CPU fit, `0.005 s` infer) achieves **`MAE = 28.607`**, **`RMSE = 58.727`**, `r = 0.713`, `R² = 0.379` — outperforming Task 05E `causal_lag3_hist_gradient_boosting` (`MAE = 30.446`, `RMSE = 65.393`, `R² = 0.561`) and Task 05F `D1_D4_D6_D7_fused_hgb` (`MAE = 38.716`, `RMSE = 74.627`) on MAE and RMSE without hand-engineered D1–D7 features (while `causal_lag3_hist_gradient_boosting` retains higher `r = 0.762` and `R² = 0.561`).
  - Raw-waveform strided-conv `L2a_CausalEMGTCN` (`43.177`), `L2b_CausalEMG_GRU` (`44.172`), and `L2b_CausalEMG_LSTM` (`44.555`) beat `training_mean` (`68.332`) substantially, demonstrating the strong inductive-bias advantage of L1's causal STFT front-end in low-data raw-EMG regimes (`359` windows).
- **emg2pose (`emg2pose_train_4block_20dof_cv`, Raw 2000 Hz 16-ch EMG -> 20-DoF Angles):**
  - **`L2a_CausalEMGTCN`** (`148,580` params) leads the neural architectures at **`MAE = 0.04469`** (`RMSE = 0.07477`, `r = 0.967`, `R² = 0.933`), followed by `L2b_CausalEMG_LSTM` (`0.04565`), `L2b_CausalEMG_GRU` (`0.04646`), and `L1_CausalSpectrogramTransformer` (`0.04730`), closely tracking Task 05F `D1_D4_D6_D7_fused_ridge` (`0.04334`, `r = 0.968`, `R² = 0.936`) on only `125` valid windows.
- **HySER 2.0.0 — Exposure-Clean 8-Fold LOPO (`01–08`, Conditioned 99-Step Trial Sequences):**
  - `L2a_CausalEMGTCN` (`MAE = 0.04802 V`, `r = 0.597`, `R² = 0.243`) and `L1_CausalSpectrogramTransformer` (`0.04921 V`, `r = 0.662`, `R² = 0.245`) clearly beat `training_mean` (`0.05886 V`), but trail classical kernel/tree/biomechanical baselines (`svr_rbf_inner_cv` `0.04353 V` / `R² = 0.447`, `D2_D6_D7_fused_hgb` `0.04427 V` / `R² = 0.422`) when trained from scratch on `70` trials across `7` subjects.
- **HySER 2.0.0 — Permitted Dev Validation (`01–08 -> 17–18`, Severe Cross-Subject Shift):**
  - Task 05C train-only conditioning (`zClip5 + SVD`) + Huber loss + strong weight decay + inner-fold early stopping prevents catastrophic shift extrapolation across all four architectures. **`L1_CausalSpectrogramTransformer`** reaches **`MAE = 0.02948 V`** (`RMSE = 0.05149 V`, `r = 0.576`, `R² = 0.253`) ahead of Task 05F `D6_D7_combined_hgb` (`0.03039 V`) on MAE, while `D6_D7_combined_hgb` retains substantially better `RMSE` (`0.04771 V`), `r` (`0.606`), and `R²` (`0.359`).

---

## 4. Tests & Preservation Gates

Executed on Python 3.14.6 (`/Library/Frameworks/Python.framework/Versions/3.14/bin/python3`) without bare root `pytest`:
- **Existing suites (`128 / 128 PASS`):** `66` Task 05B + `12` Task 05B.2 + `14` Task 05C + `15` Task 05D + `10` Task 05E + `11` Task 05F.
- **New Task 05G suite (`9 / 9 PASS`, [test_task_05g.py](file:///Users/yasmynaferaru/Documents/Codex/2026-11-27/new-chat-3/output/task_05g/test_task_05g.py)):** exact mathematical causality (`max_forward_diff == 0.0`, `max_future_grad == 0.0`) for L1, L2a TCN (LayerNorm & GroupNorm), and L2b RNN (GRU & LSTM); exact trial-boundary resets (`max_trial1_diff == 0.0`); zero validation leakage & z-clip outlier bounding; bit-for-bit deterministic weight/prediction reproducibility; provenance audit & matched privilege checks; and full preservation verification.
- **Grand total:** **`137 / 137 PASS (100%)`**
- **Preservation ([Completion_Gate.json](file:///Users/yasmynaferaru/Documents/Codex/2026-11-27/new-chat-3/output/task_05g/Completion_Gate.json)):** `637 / 637` Task 04 snapshot files, `15 / 15` checked training samples, `Future_Evaluation_Reserve_Manifest.json` SHA-256, `12 / 12` Task 05C artifacts, `12 / 12` Task 05D artifacts, `9 / 9` Task 05E artifacts, and `10 / 10` Task 05F artifacts all verified unchanged.
