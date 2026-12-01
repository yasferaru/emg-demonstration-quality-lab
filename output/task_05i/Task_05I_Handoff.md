# Task 05I Handoff — Learned Methods L5–L6 (Causal Neuromotor Personalization & Force-Aware Flow Matching)

**Status: COMPLETE (PASS) on permitted training/development splits only.** Every L5 personalization backbone/adapter and L6 conditional flow-matching decoder was trained **strictly from scratch** inside permitted splits under matched sensor-free controls (`force_history=False`, `task_label_input=False`, `causal_only=True`, `zero_val_leakage=True`, `cal_eval_disjoint=True`, `external_checkpoint_used=False`). No HySER confirmation arrays (`19–20`), no protected `Future_Evaluation_Reserve_Manifest.json` cohorts, and no Task 04–05H outputs were modified.

---

## 1. Provenance & Scope Audit

- **L5 Meta Generic Neuromotor Reference (`output/methods/source_snapshots/generic_readme.source`, commit `4fdef8fa6b9f95528ff600c4c55943ae481fa2a4`, Nature 2025, `CC BY-NC 4.0`):** External checkpoints were NOT loaded. Population backbones were trained deterministically from scratch on permitted splits; bounded splits (8 HySER subjects, 2 Meta wrist users, 1 NinaPro DB5 subject) test genuine zero-shot vs. few-shot personalization mechanics without claiming Meta's 100-user corpus scale.
- **L6 Force-Aware Flow Matching Scope (`output/methods/learned_registry.json`, commit `4e02176289acb3b70121ead16f3d1272a0b0d67d`):** Evaluates offline causal optimal-transport conditional flow matching for EMG-to-force/kinematic decoding and predictive uncertainty (`sigma_flow`). Closed-loop robot actuation or policy rollout is explicitly out of scope and NOT claimed (`robot_actuation_or_policy_rollout_claimed=False`).

---

## 2. Implemented Modules (`output/task_05i/`)

1. **L5 — Causal Neuromotor Personalizer ([l5_neuromotor_personalization.py](file:///Users/yasmynaferaru/Documents/Codex/2026-11-27/new-chat-3/output/task_05i/l5_neuromotor_personalization.py)):**
   - `CausalNeuromotorPersonalizer`: strictly causal STFT/sequence front-end + left-padded causal conv + upper-triangular masked causal Transformer (`j > i` blocked) + lightweight `SubjectPersonalizationAdapter` (`558–912` params: input affine gain/shift + hidden FiLM `(1 + gamma_s) * h + beta_s` + rank-8 LoRA readout residual, initialized to exact identity/zero so `K = 0` equals the pure population backbone bit-for-bit).
   - `adapt_to_subject`: freezes 100% of population backbone weights, fails closed (`ValueError`) on any calibration/evaluation trial ID overlap, and adapts only the lightweight adapter with identity-anchor regularization.
   - Verified by `verify_l5_causality_and_calibration_isolation` (`max_zeroshot_diff == 0.0`, `max_forward_diff == 0.0`, `max_future_grad == 0.0`, `backbone_frozen_exact == True`, `overlap_rejected == True`).

2. **L6 — Causal Force-Aware Conditional Flow Matcher ([l6_force_flow_matching.py](file:///Users/yasmynaferaru/Documents/Codex/2026-11-27/new-chat-3/output/task_05i/l6_force_flow_matching.py)):**
   - `CausalEMGFlowMatcher`: rectified / optimal-transport conditional flow path ($x_t = (1 - t) z + t y$, $v^* = y - z$, velocity Huber loss + 1-step endpoint consistency) with `CausalEMGConditioner` ($j > i$ masked) and `CausalConditionalVelocityNet` (sinusoidal time FiLM + left-padded causal 1D conv refinement).
   - Deterministic `Euler` and `Heun` ODE solvers (`N = 8` steps) producing both `z = 0` deterministic point predictions and `M = 8` fixed-seed posterior ensembles yielding predictive dispersion $\sigma_{\text{flow}}$.
   - Verified by `verify_l6_causality_and_ode_determinism` (`max_det_future_diff == 0.0`, `max_ens_future_diff == 0.0`, `max_future_grad == 0.0`, `max_heun_repro_diff == 0.0`, `max_euler_repro_diff == 0.0`, `mean_sigma_flow > 0.0`).

---

## 3. Permitted Benchmark Highlights ([L5_L6_Benchmark.csv](file:///Users/yasmynaferaru/Documents/Codex/2026-11-27/new-chat-3/output/task_05i/L5_L6_Benchmark.csv), [L5_L6_Summary.md](file:///Users/yasmynaferaru/Documents/Codex/2026-11-27/new-chat-3/output/task_05i/L5_L6_Summary.md))

Evaluated across **117 per-fold & aggregate rows spanning 8 protocols**:

### L5 Zero-Shot vs. Few-Shot Personalization (Disjoint Evaluation Support)
- **Meta Generic Neuromotor Wrist (`user_022 <-> user_000`, 2-fold cross-user):** Adapting only `912` adapter params reduces cross-user wrist angle MAE by **`-66.6%`** at `K = 1` (`0.27375 -> 0.09155`, `r: 0.430 -> 0.603`, `0.15 s`) and **`-72.6%`** at `K = 5` (**`0.07510`**, `r = 0.629`, `0.69 s`).
- **HySER 2.0.0 — Exposure-Clean 8-Fold LOPO (`01–08`, Cross-Day `d1 -> d2`):** Adapting `558` params from Session 1 improves disjoint Session 2 from `K = 0` (`MAE = 0.04848 V`, `R² = 0.284`) to `K = 1` (**`0.04670 V`**, **`R² = 0.384`**, `r = 0.703`) and `K = 5` (**`0.04613 V`**).
- **HySER 2.0.0 — Severe Shift Dev (`01–08 -> 17–18`, Cross-Day `d1 -> d2`):** Zero-shot `L5_ZeroShot_Full20` achieves **`0.02953 V`** (`RMSE = 0.04972 V`, `r = 0.659`, `R² = 0.304`), beating Task 05F `D6_D7_combined_hgb` (`0.03039 V`) on MAE. Adapting on Session 1 (`d1`) slightly degrades disjoint Session 2 (`d2`) (`0.02996 -> 0.03085–0.03542 V`), exposing non-stationary day-to-day donning shift on subjects `17–18`.
- **NinaPro DB5 (`12-class`, Train Reps 1–3, Cal Rep 4, Eval Disjoint Reps 5–6):** Balanced 1-shot-per-class calibration (`K = 12`, `0.70 s`) improves Macro-F1 by **`+8.08` points** (`0.6495 -> 0.7303`, Acc `69.53% -> 75.20%`), whereas class-incomplete `K = 3` calibration causes partial-class bias (`0.4953`).

### L6 Conditional Flow Matching & Predictive Uncertainty Calibration (`Heun-8` ODE)
- **ForceBand (`4-block CV`, Raw 1000 Hz):** `L6_FlowMatch_Det_Heun8` sets a **new best EMG-only ForceBand score**: **`MAE = 21.853`**, **`RMSE = 48.624`**, **`r = 0.775`**, **`R² = 0.587`** (`Ens8`: `r = 0.779`, `R² = 0.589`), with strong error-uncertainty correlation **`Spearman(sigma_flow, |err|) = +0.731`** (`Pearson = +0.495`).
- **HySER 2.0.0 — 8-Fold LOPO (`01–08`):** `L6_FlowMatch_Det_Heun8` reaches **`MAE = 0.03443 V`**, **`RMSE = 0.06001 V`**, **`r = 0.844`**, **`R² = 0.628`** (`Spearman = +0.562`, `Pearson = +0.547`). Zero-EMG positional ablation confirmed trial-timing priors account for only `R² = 0.0685`, with real EMG driving `+0.576` R² (`0.6447` on `sub01`).
- **HySER 2.0.0 — Severe Shift Dev (`01–08 -> 17–18`):** `L6_FlowMatch_Det_Heun8` reaches **`MAE = 0.02579 V`**, **`RMSE = 0.04109 V`**, **`r = 0.765`**, **`R² = 0.524`** (substantially surpassing Task 05F `D6_D7_combined_hgb` `0.03039 V / R² = 0.359` and Task 05G `L1` `0.02948 V / R² = 0.253`), with positive uncertainty calibration (`Spearman = +0.381`, `Pearson = +0.441`).
- **emg2pose (`4-block 20-DoF CV`, Raw 2000 Hz):** `L6_FlowMatch_Ens8_Heun8` reaches `MAE = 0.04807` (`r = 0.965`, `R² = 0.930`) with positive uncertainty correlation (`Spearman = +0.325`).

---

## 4. Tests & Preservation Gates

Executed on Python 3.14.6 (`/Library/Frameworks/Python.framework/Versions/3.14/bin/python3`) without bare root `pytest`:
- **Existing suites (`145 / 145 PASS`):** `66` 05B + `12` 05B.2 + `14` 05C + `15` 05D + `10` 05E + `11` 05F + `9` 05G + `8` 05H.
- **New Task 05I suite (`7 / 7 PASS`, [test_task_05i.py](file:///Users/yasmynaferaru/Documents/Codex/2026-11-27/new-chat-3/output/task_05i/test_task_05i.py)):** exact temporal causality for L5 (adapted & unadapted) and L6 (deterministic & ensemble ODE), zero-shot identity equivalence, frozen backbone & overlap rejection, exact ODE reproducibility (Euler & Heun), positive uncertainty spread, provenance/offline scope checks, and full preservation.
- **Grand total:** **`152 / 152 PASS (100%)`**
- **Preservation ([Completion_Gate.json](file:///Users/yasmynaferaru/Documents/Codex/2026-11-27/new-chat-3/output/task_05i/Completion_Gate.json)):** `637 / 637` Task 04 snapshot files, `15 / 15` checked training samples, `Future_Evaluation_Reserve_Manifest.json` SHA-256, and all pinned Task 05C (`12`), 05D (`12`), 05E (`9`), 05F (`10`), 05G (`9`), and 05H (`9`) artifacts verified unchanged.
