# shift-diagnostics — HySER Ridge Configuration Reconciliation

## Executive Summary

All three prior HySER Ridge MAE figures (`0.35257 V`, `0.07268 V`, and `0.802042 V`) originate from the **exact same 512-feature MAV+RMS pipeline**, the **exact same `StandardScaler(with_mean=True, with_std=True)` fit on training subjects `01–08` (`n = 7,920` valid windows)**, and the **exact same `Ridge(..., fit_intercept=True)` formulation**. Every discrepancy is accounted for with zero unexplained residual (`< 1e-12 V` numerical agreement) by just two explicit factors:

1. **original HySER diagnostics frozen ridge (`0.35257 V` / `0.3525684927303279 V`) vs. earlier method-benchmark exploratory ridge (`0.07268 V` / `0.07268205858837115 V`):**
   - **Exact cause:** Regularization strength **`alpha = 10.0` vs. `alpha = 1000.0`** (100× stronger L2 penalty) on the identical training (`01–08`) and validation (`17–18`) split.
   - Because the standardized 512-feature training design matrix is severely ill-conditioned ($\kappa(Z_{\text{train}}) = 4601.3$, effective rank / participation ratio $= 2.28$), increasing $\alpha$ from `10` to `1000` shrinks the Frobenius weight norm $\|W\|_F$ from `0.4439` to `0.0691` and maximum absolute weight from `0.0538` to `0.0072`, reducing validation instructed-finger MAE by **`-0.279886 V` (`-79.38%`)**.
2. **original HySER diagnostics frozen ridge (`0.35257 V`) vs. pilot bounded pilot ridge (`0.802042 V` / `0.8020422662985941 V`):**
   - **Exact cause:** **Evaluation partition only.** Both numbers come from the **byte-for-byte identical frozen model (`model.npz`, `alpha = 10.0`)** produced by `output/benchmark/hyser_confirmation/execute.py` (`freeze` stage).
   - `0.352568 V` is `model.npz` evaluated on the **validation split (subjects `17–18`)**: subject `17` = `0.367357 V`, subject `18` = `0.337780 V`, mean = `0.352568 V`.
   - `0.802042 V` is the **exact same `model.npz`** evaluated historically once on the **confirmation split (subjects `19–20`)**: subject `19` = `1.318597 V`, subject `20` = `0.285488 V`, mean = `0.802042 V` (`+0.449474 V` higher due to severe extrapolation on subject 19).
   - **Compliance note:** No confirmation `.npz` feature or target arrays were opened in shift-diagnostics. The pilot `execute.py` pipeline was reproduced strictly on permitted `train 01–08 -> val 17–18` (matching frozen `model.npz` weights to `< 1e-12`), and the historical `0.802042 V` value was verified arithmetically from the already-published summary table `confirmation_instructed_participant.csv`.

## Primary Reconciliation Table

| Config ID | Prior Label | Alpha | Intercept | Historical Split | Historical MAE (V) | Reproduced Permitted Dev MAE (17–18, V) | Hierarchical MAE (V) | All-5ch MAE (V) | `||W||_F` | Exact Cause of Discrepancy |
|---|---|---:|---|---|---:|---:|---:|---:|---:|---|
| `prior_1_task04_frozen_ridge` | original HySER diagnostics frozen ridge (also pilot validation ridge) | 10.0 | `True` | HySER 1-DoF validation subjects 17-18 (20 trials, 1980 valid windows) | `0.352568` | `0.352568` | `0.352568` | `0.370267` | `0.4439` | Reference baseline configuration: alpha=10.0 selected from {0.1, 1.0, 10.0} on validation 17-18; matches model.npz weights to <1e-12 and validation_instructed_participant.csv exactly. |
| `prior_2_task05_exploratory_ridge` | Earlier method-benchmark exploratory ridge (also original HySER diagnostics ridge_alpha1000) | 1000.0 | `True` | HySER 1-DoF validation subjects 17-18 (20 trials, 1980 valid windows) | `0.072682` | `0.072682` | `0.072682` | `0.072966` | `0.0691` | SOLE DIFFERENCE vs original HySER diagnostics frozen ridge: L2 penalty alpha=1000.0 vs 10.0 (100x stronger regularization). Shrinks ||W||_F from 0.4439 to 0.0691, damping ill-conditioned singular directions (cond=4601) and cutting val MAE by -0.279886 V (-79.38%). |
| `prior_3_task03_bounded_pilot_ridge` | pilot bounded pilot confirmation ridge (HANDOFF.md) | 10.0 | `True` | HySER 1-DoF historical confirmation subjects 19-20 (20 trials, 1980 windows; NOT RE-OPENED IN 05C) | `0.802042` | `0.352568` | `0.352568` | `0.370267` | `0.4439` | SOLE DIFFERENCE vs original HySER diagnostics frozen ridge: EVALUATION PARTITION ONLY. Uses the exact same frozen model.npz (alpha=10.0, coef diff <1e-12). Historical confirmation subjects 19-20 yielded 1.318597 V (sub 19) and 0.285488 V (sub 20), mean = 0.802042 V (+0.449474 V higher than val 17-18 = 0.352568 V). Confirmation arrays were NOT loaded. |

## Exact Numerical Verification Checks

- **Frozen `model.npz` vs. fresh `StandardScaler + Ridge(alpha=10.0)` on `train 01–08`:**
  - Max `|sc.mean_ - frozen['sc_mean']|` = `0.000e+00`
  - Max `|sc.scale_ - frozen['sc_scale']|` = `0.000e+00`
  - Max `|rd.coef_ - frozen['coef']|` = `0.000e+00`
  - Max `|rd.intercept_ - frozen['intercept']|` = `0.000e+00`
  - Max `|pred_frozen - pred_fresh|` on validation `17–18` = `0.000e+00`
- **Aggregation equivalence:** Every HySER trial has exactly `99` valid windows (`valid[0] = False`), `5` trials per session, and `2` sessions per participant. Consequently, pooled window instructed-finger MAE (`0.3525684927303279 V`) is algebraically identical (diff `< 1e-15`) to `report.py`'s equal-trial → equal-session → equal-participant MAE (`0.3525684927303279 V`).
- **Within-training 8-fold LOPO CV (subjects `01–08` only, zero validation/confirmation exposure):**
  - `alpha = 10.0`: mean instructed MAE = `0.082068 V` (worst participant = `0.189224 V`)
  - `alpha = 1000.0`: mean instructed MAE = `0.048890 V` (worst participant = `0.071699 V`)
  - This confirms that the regularization sensitivity (`alpha=10` blowup vs `alpha=1000` damping) is a general property of ill-conditioned cross-participant HySER HD-sEMG features already visible purely inside `01–08`.

## Controlled Mathematical Ablations (Permitted Split `01–08 -> 17–18`)

| Config ID | Description | Alpha | Intercept | Scaling | Instructed MAE (V) | All-5ch MAE (V) | Pred SD (V) | `||W||_F` |
|---|---|---:|---|---|---:|---:|---:|---:|
| `ablation_alpha_0.1` | Alpha sweep: alpha=0.1 (pilot candidate) | 0.1 | `True` | StandardScaler(with_mean=True, with_std=True) fit on train 01-08 | `0.448710` | `0.477340` | `0.709199` | `1.3766` |
| `ablation_alpha_1.0` | Alpha sweep: alpha=1.0 (pilot candidate) | 1.0 | `True` | StandardScaler(with_mean=True, with_std=True) fit on train 01-08 | `0.403010` | `0.429622` | `0.638287` | `0.8862` |
| `ablation_alpha_100.0` | Alpha sweep: alpha=100.0 (intermediate) | 100.0 | `True` | StandardScaler(with_mean=True, with_std=True) fit on train 01-08 | `0.194735` | `0.207193` | `0.276013` | `0.1925` |
| `ablation_alpha_10000.0` | Alpha sweep: alpha=10000.0 (strong shrinkage) | 10000.0 | `True` | StandardScaler(with_mean=True, with_std=True) fit on train 01-08 | `0.039520` | `0.028569` | `0.032598` | `0.0228` |
| `ablation_alpha10_no_intercept` | Intercept check: alpha=10, fit_intercept=False | 10.0 | `False` | StandardScaler(with_mean=True, with_std=True) fit on train 01-08 | `0.352881` | `0.370584` | `0.522298` | `0.4439` |
| `ablation_alpha1000_no_intercept` | Intercept check: alpha=1000, fit_intercept=False | 1000.0 | `False` | StandardScaler(with_mean=True, with_std=True) fit on train 01-08 | `0.072910` | `0.073165` | `0.091016` | `0.0691` |
| `ablation_alpha10_unscaled` | Scaling check: alpha=10, no scaling (with_mean=False, with_std=False) | 10.0 | `True` | StandardScaler(with_mean=False, with_std=False) fit on train 01-08 | `0.035898` | `0.021889` | `0.021062` | `0.7124` |
| `ablation_alpha10_center_only` | Scaling check: alpha=10, center only (with_mean=True, with_std=False) | 10.0 | `True` | StandardScaler(with_mean=True, with_std=False) fit on train 01-08 | `0.035898` | `0.021889` | `0.021062` | `0.7124` |

### Interpretation of Ablations

- **Centering / Intercept (`fit_intercept=False` vs `True`):** Dropping the intercept changes validation instructed MAE by only `< 0.001 V` because target voltages are approximately zero-centered (mean near 0 V). Intercept/centering is **not** responsible for the discrepancy between prior results.
- **Scaling (`with_std=False` vs `True`):** Notice that `StandardScaler(with_std=True)` amplifies low-variance channels by dividing by small training standard deviations (`min scale ~ 0.004 V`); when those channels shift in validation, un-regularized `alpha=10` explodes. Removing `with_std` effectively increases the penalty on low-variance channels by $1/\sigma_j^2$, dramatically shrinking predictions on the unscaled physical voltage space.
- **Regularization (`alpha`):** Sweeping `alpha` from `0.1 -> 1.0 -> 10.0 -> 100.0 -> 1000.0 -> 10000.0` monotonically reduces validation extrapolation error from `0.45+ V` down to `~0.04–0.07 V` as ill-conditioned high-variance singular modes are damped.

## Source Provenance (Pinned SHA-256)

- `execute.py`: `25af0545d06d7f19c834ad1136939da259cd06358b0a66795afcf1fb1f857da1`
- `report.py`: `09ef68bdd05c68318f6365191f19a70ea968a7f445e1683b18914c10d6b58ff5`
- `run_diagnostics.py`: `692ebbb4ae876aece6e36f03ee47388ae82331e17a7b1b6fd32128ce074197bf`
- `run_development_benchmark.py`: `1d3bc7f91734ac6904ff0cc3c9c1c77f2054de3cd1648cf71f1f1e734114f903`
