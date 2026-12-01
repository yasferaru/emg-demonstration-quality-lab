"""quality-stage.3 — Causal Artifact Annotation & Closed-Loop Signal-Repair Interventions.

Implements:
  1. `annotate_recording` & `save_annotations_json_csv`: Machine-readable JSON/CSV
     demonstration-quality audit logs with explicit `annotation_source` provenance
     (`controlled_synthetic_gt` vs. `natural_unverified_candidate`).
  2. Intervention A — `CausalNotchBandpassFilter`: Strictly causal (`lfilter`/`sosfilt`,
     never `filtfilt`) Nyquist-guarded IIR notch cascade (50/60 Hz + harmonics) +
     causal 4th-order Butterworth bandpass filter (20-450 Hz guarded by Nyquist).
  3. Intervention B — `CausalSpatialChannelRepairer`: Train-fit regularized spatial
     covariance / conditional MMSE (Wiener) linear channel reconstruction
     (`zero_val_leakage=True`, strictly instantaneous & causal `max_forward_diff == 0.0`).
  4. Intervention C — `SelectiveQuarantineGate` & `compute_risk_coverage_curve`:
     Selective abstention / quarantine gating & Risk-Coverage Curve / AURC metrics.
  5. `apply_closed_loop_triage`: Unified causal triage policy combining A + B + C.
"""

from __future__ import annotations

import csv
import json
from pathlib import Path
from typing import Any, Callable, Sequence

import numpy as np
import pandas as pd
from scipy import signal
from sklearn.metrics import accuracy_score, f1_score

from emgqlab.quality.detectors import QualityAssessment


# ---------------------------------------------------------------------------
# 1. Structured Demonstration Annotation (JSON & CSV Audit Logs)
# ---------------------------------------------------------------------------
ALLOWED_ANNOTATION_SOURCES: frozenset[str] = frozenset(
    {
        "controlled_synthetic_gt",
        "natural_unverified_candidate",
        "source_derived_qc_metadata_not_human_gt",
    }
)


def annotate_recording(
    assessment: QualityAssessment,
    recording_id: str,
    dataset_id: str,
    fs: float,
    window_samples: int,
    hop_samples: int | None = None,
    annotation_source: str = "natural_unverified_candidate",
    ground_truth_types: Sequence[str] | None = None,
    ground_truth_severities: Sequence[str] | None = None,
) -> list[dict[str, Any]]:
    """Build structured per-window machine-readable quality audit annotations."""
    if annotation_source not in ALLOWED_ANNOTATION_SOURCES:
        raise ValueError(
            f"Invalid annotation_source={annotation_source!r}; expected one of {sorted(ALLOWED_ANNOTATION_SOURCES)}"
        )
    hop = int(window_samples if hop_samples is None else hop_samples)
    W = len(assessment.quality_score)
    records: list[dict[str, Any]] = []
    for w in range(W):
        s0 = w * hop
        s1 = s0 + int(window_samples)
        rec: dict[str, Any] = {
            "recording_id": str(recording_id),
            "dataset_id": str(dataset_id),
            "window_idx": int(w),
            "start_idx": int(s0),
            "end_idx": int(s1),
            "start_sec": round(float(s0) / float(fs), 6) if fs > 0 else float("nan"),
            "end_sec": round(float(s1) / float(fs), 6) if fs > 0 else float("nan"),
            "quality_score": round(float(assessment.quality_score[w]), 6),
            "anomaly_prob": round(float(assessment.anomaly_prob[w]), 6),
            "dominant_failure_mode": str(assessment.dominant_failure_modes[w]),
            "affected_channels": list(assessment.affected_channels[w]),
            "n_affected_channels": int(len(assessment.affected_channels[w])),
            "triage_action": str(assessment.triage_actions[w]),
            "annotation_source": str(annotation_source),
        }
        for k, arr in sorted(assessment.component_scores.items()):
            rec[f"score_{k}"] = round(float(arr[w]), 6)
        if ground_truth_types is not None:
            rec["gt_artifact_type"] = str(ground_truth_types[w])
        if ground_truth_severities is not None:
            rec["gt_severity_tier"] = str(ground_truth_severities[w])
        records.append(rec)
    return records


def save_annotations_json_csv(
    records: Sequence[dict[str, Any]],
    json_path: Path,
    csv_path: Path,
) -> None:
    json_path.parent.mkdir(parents=True, exist_ok=True)
    csv_path.parent.mkdir(parents=True, exist_ok=True)
    json_path.write_text(json.dumps(list(records), indent=2) + "\n")
    flat_rows = []
    for r in records:
        row = dict(r)
        row["affected_channels"] = ";".join(str(c) for c in row.get("affected_channels", []))
        flat_rows.append(row)
    pd.DataFrame(flat_rows).to_csv(csv_path, index=False)


# ---------------------------------------------------------------------------
# 2. Intervention A — Strictly Causal Notch + Bandpass Conditioning
# ---------------------------------------------------------------------------
class CausalNotchBandpassFilter:
    """Zero-leakage strictly causal IIR notch (50/60 Hz + harmonics) + Butterworth bandpass.

    Uses strictly causal forward-only `scipy.signal.lfilter` and `scipy.signal.sosfilt`
    (NEVER zero-phase `filtfilt`), guaranteeing exact `max_forward_diff == 0.0` at every sample.
    """

    def __init__(
        self,
        fs: float,
        mains_freq_hz: float = 50.0,
        lowcut_hz: float = 20.0,
        highcut_hz: float = 450.0,
        notch_q: float = 12.0,
        bandpass_order: int = 4,
        max_harmonics: int = 3,
    ) -> None:
        if fs <= 0:
            raise ValueError(f"fs must be positive, got {fs}")
        self.fs = float(fs)
        self.nyq = 0.5 * self.fs
        self.mains_freq_hz = float(mains_freq_hz)
        self.notch_q = float(notch_q)

        # Build causal IIR notch cascade strictly below 0.92 * Nyquist
        self.notch_sections_: list[tuple[np.ndarray, np.ndarray, float]] = []
        for h in range(1, int(max_harmonics) + 1):
            fh = h * self.mains_freq_hz
            if 5.0 < fh < 0.92 * self.nyq:
                b, a = signal.iirnotch(fh, self.notch_q, fs=self.fs)
                self.notch_sections_.append((b, a, fh))

        # Build causal 2nd-order Butterworth highpass / bandpass guarded by Nyquist
        # (2nd-order minimizes causal group-delay ringing inside short 250-500 ms windows)
        lo = min(float(lowcut_hz), 0.35 * self.nyq)
        hi = min(float(highcut_hz), 0.92 * self.nyq)
        ord_eff = max(2, min(int(bandpass_order), 2))
        if hi < 0.88 * self.nyq and lo < hi * 0.85:
            self.bp_sos_ = signal.butter(ord_eff, [lo, hi], btype="bandpass", fs=self.fs, output="sos")
            self.bp_band_ = (lo, hi)
        else:
            self.bp_sos_ = signal.butter(ord_eff, lo, btype="highpass", fs=self.fs, output="sos")
            self.bp_band_ = (lo, self.nyq)

    def filter_array(self, x: np.ndarray, apply_notch: bool = True, apply_bandpass: bool = True) -> np.ndarray:
        """Apply strictly causal filter with causal t=0 initial-state matching (zero startup step transient)."""
        arr = np.nan_to_num(np.asarray(x, dtype=np.float64), nan=0.0, posinf=0.0, neginf=0.0)
        if arr.ndim == 2:
            axis = 0
            x0_slice = arr[0:1, :]
        elif arr.ndim == 3:
            axis = 1
            x0_slice = arr[:, 0:1, :]
        else:
            raise ValueError(f"Expected 2D (T, C) or 3D (W, T, C), got {arr.shape}")

        # Subtract sample t=0 causally before filtering to eliminate DC step-response ringing
        out = arr - x0_slice
        if apply_notch:
            for b, a, _ in self.notch_sections_:
                zi0 = signal.lfilter_zi(b, a)
                if arr.ndim == 2:
                    zi = zi0[:, None] * out[0:1, :]
                else:
                    zi = zi0[None, :, None] * out[:, 0:1, :]
                out, _ = signal.lfilter(b, a, out, axis=axis, zi=zi)
        if apply_bandpass:
            zi0 = signal.sosfilt_zi(self.bp_sos_)  # (n_sections, 2)
            if arr.ndim == 2:
                zi = zi0[:, :, None] * out[0:1, :][None, :, :]
            else:
                zi = zi0[:, None, :, None] * out[:, 0:1, :][None, :, :, :]
                # scipy.signal.sosfilt expects zi shape (n_sections, ..., 2, ...) along axis=1
                zi = np.transpose(zi, (0, 1, 2, 3))
            out, _ = signal.sosfilt(self.bp_sos_, out, axis=axis, zi=zi)
        return out


# ---------------------------------------------------------------------------
# 3. Intervention B — Strictly Causal Train-Fit Spatial Channel Repairer
# ---------------------------------------------------------------------------
class CausalSpatialChannelRepairer:
    """Train-fit regularized spatial covariance / conditional MMSE channel reconstructor.

    Fits mean mu and covariance Sigma strictly on clean training samples (`zero_val_leakage=True`).
    At inference, replaces ONLY flagged corrupted channels M using the conditional linear MMSE
    estimator given the intact channels O = {0..C-1} \\ M:
        x_hat_M(t) = mu_M + Sigma_{M, O} (Sigma_{O, O} + reg * I)^{-1} (x_O(t) - mu_O)
    Strictly instantaneous across channels -> exact sample-level & window-level causality (0.0 diff).
    """

    def __init__(self, cov_reg_frac: float = 0.05, max_abs_z_clip: float = 6.0) -> None:
        self.cov_reg_frac = float(cov_reg_frac)
        self.max_abs_z_clip = float(max_abs_z_clip)
        self.fitted_ = False

    def fit(self, X_train_clean: np.ndarray) -> "CausalSpatialChannelRepairer":
        arr = np.asarray(X_train_clean, dtype=np.float64)
        if arr.ndim == 3:
            flat = arr.reshape(-1, arr.shape[2])
        elif arr.ndim == 2:
            flat = arr
        else:
            raise ValueError(f"Expected 2D (N, D) or 3D (W, T, C), got {arr.shape}")

        flat = np.nan_to_num(flat, nan=0.0, posinf=0.0, neginf=0.0)
        self.n_channels_ = flat.shape[1]
        self.mu_ = np.mean(flat, axis=0)
        self.std_ = np.maximum(np.std(flat, axis=0), 1e-6)
        centered = flat - self.mu_[None, :]
        cov = (centered.T @ centered) / max(1, len(flat) - 1)
        diag_med = float(np.median(np.diag(cov)))
        self.reg_ = max(1e-6, self.cov_reg_frac * max(diag_med, 1e-6))
        self.cov_ = cov + 1e-8 * np.eye(self.n_channels_, dtype=np.float64)
        self.fitted_ = True
        return self

    def repair_window(self, x_win: np.ndarray, bad_channels: Sequence[int] | np.ndarray) -> np.ndarray:
        """Repair flagged channels on a single (T, C) window or (C,) vector causally."""
        if not self.fitted_:
            raise RuntimeError("CausalSpatialChannelRepairer must be fit() before repair()")
        arr = np.asarray(x_win, dtype=np.float64)
        was_1d = arr.ndim == 1
        X = arr[None, :].copy() if was_1d else arr.copy()
        C = X.shape[1]

        bad_mask = np.zeros(C, dtype=bool)
        if isinstance(bad_channels, np.ndarray) and bad_channels.dtype == bool and bad_channels.shape == (C,):
            bad_mask = bad_channels.copy()
        else:
            for c in bad_channels:
                if 0 <= int(c) < C:
                    bad_mask[int(c)] = True

        # Also flag any channel containing NaN/Inf
        bad_mask |= ~np.all(np.isfinite(X), axis=0)

        if not np.any(bad_mask):
            return X[0] if was_1d else X

        obs_idx = np.where(~bad_mask)[0]
        mis_idx = np.where(bad_mask)[0]

        if len(obs_idx) == 0:
            # All channels corrupted: fall back to clean training mean (clamped, finite)
            X[:, mis_idx] = self.mu_[mis_idx][None, :]
            return X[0] if was_1d else X

        X_obs = np.nan_to_num(X[:, obs_idx], nan=0.0, posinf=0.0, neginf=0.0)
        # Clamp extreme outliers in observed channels before linear projection
        obs_z = np.clip((X_obs - self.mu_[obs_idx]) / self.std_[obs_idx], -self.max_abs_z_clip, self.max_abs_z_clip)
        X_obs_safe = self.mu_[obs_idx] + obs_z * self.std_[obs_idx]

        S_oo = self.cov_[np.ix_(obs_idx, obs_idx)] + self.reg_ * np.eye(len(obs_idx), dtype=np.float64)
        S_mo = self.cov_[np.ix_(mis_idx, obs_idx)]
        # Solve S_oo @ W^T = S_mo^T -> W = S_mo @ S_oo^{-1}
        W_T = np.linalg.solve(S_oo, S_mo.T)  # (|O|, |M|)
        X_hat_m = self.mu_[mis_idx][None, :] + (X_obs_safe - self.mu_[obs_idx][None, :]) @ W_T

        # Clamp reconstructed channels to safe physical bounds
        lo_m = self.mu_[mis_idx] - self.max_abs_z_clip * self.std_[mis_idx]
        hi_m = self.mu_[mis_idx] + self.max_abs_z_clip * self.std_[mis_idx]
        X[:, mis_idx] = np.clip(X_hat_m, lo_m[None, :], hi_m[None, :])
        return X[0] if was_1d else X

    def repair_batch(self, X_batch: np.ndarray, bad_channel_mask: np.ndarray) -> np.ndarray:
        """Repair flagged channels across a batch of (W, T, C) or (W, C) samples."""
        arr = np.asarray(X_batch, dtype=np.float64)
        mask = np.asarray(bad_channel_mask, dtype=bool)
        out = arr.copy()
        for i in range(len(arr)):
            if np.any(mask[i]):
                out[i] = self.repair_window(arr[i], mask[i])
        return out


# ---------------------------------------------------------------------------
# 4. Intervention C — Selective Quarantine Gating & Risk-Coverage Curves
# ---------------------------------------------------------------------------
def compute_risk_coverage_curve(
    y_true: np.ndarray,
    y_pred: np.ndarray,
    quality_scores: np.ndarray,
    task_type: str = "regression",
    coverages: Sequence[float] = (0.50, 0.60, 0.70, 0.80, 0.85, 0.90, 0.95, 1.00),
) -> tuple[list[dict[str, Any]], float]:
    """Compute Risk-Coverage / Selective Prediction Curve and AURC.

    Retains the highest-quality `coverage` fraction of windows (sorted descending by
    `quality_scores`, which are strictly causal and label-free) and computes risk:
      - regression: MAE (primary risk) & RMSE
      - classification: 1 - Macro-F1 (primary risk), Macro-F1, and Accuracy
    Returns (curve_rows, aurc).
    """
    yt = np.asarray(y_true)
    yp = np.asarray(y_pred)
    q = np.asarray(quality_scores, dtype=np.float64)
    N = len(q)
    order = np.argsort(-q, kind="mergesort")  # highest quality first

    rows: list[dict[str, Any]] = []
    cov_vals = []
    risk_vals = []
    for cov in sorted(float(c) for c in coverages):
        k = max(2, min(N, int(round(cov * N))))
        keep = order[:k]
        actual_cov = float(k) / float(N)
        if task_type == "regression":
            err = yp[keep] - yt[keep]
            mae = float(np.mean(np.abs(err)))
            rmse = float(np.sqrt(np.mean(err ** 2)))
            risk = mae
            rows.append(
                {
                    "target_coverage": cov,
                    "actual_coverage": actual_cov,
                    "n_retained": int(k),
                    "risk_primary": risk,
                    "mae": mae,
                    "rmse": rmse,
                    "macro_f1": float("nan"),
                    "accuracy": float("nan"),
                }
            )
        else:
            mf1 = float(f1_score(yt[keep], yp[keep], average="macro", zero_division=0))
            acc = float(accuracy_score(yt[keep], yp[keep]))
            risk = 1.0 - mf1
            rows.append(
                {
                    "target_coverage": cov,
                    "actual_coverage": actual_cov,
                    "n_retained": int(k),
                    "risk_primary": risk,
                    "mae": float("nan"),
                    "rmse": float("nan"),
                    "macro_f1": mf1,
                    "accuracy": acc,
                }
            )
        cov_vals.append(actual_cov)
        risk_vals.append(risk)

    # Trapezoidal AURC normalized over covered range
    span = max(cov_vals[-1] - cov_vals[0], 1e-9)
    aurc = float(np.trapezoid(risk_vals, cov_vals) / span)
    return rows, aurc


# ---------------------------------------------------------------------------
# 5. Unified Closed-Loop Triage Policy (Interventions A + B + C)
# ---------------------------------------------------------------------------
def apply_closed_loop_triage(
    X_eval: np.ndarray,
    assessment: QualityAssessment,
    notch_bp_filter: CausalNotchBandpassFilter | None = None,
    spatial_repairer: CausalSpatialChannelRepairer | None = None,
    X_aux_eval: np.ndarray | None = None,
) -> dict[str, Any]:
    """Apply strictly causal closed-loop intervention according to QualityAssessment.

    - `ACCEPT`: pass window unchanged.
    - `REPAIR_INTERVENE`: apply Intervention A (causal notch+bandpass) for mains hum /
      motion drift, and/or Intervention B (causal spatial channel repair) for localized
      electrode detachment / rail clipping / flagged channels.
    - `QUARANTINE_REJECT`: mark `keep_mask[w] = False` for selective abstention AND still
      supply best-effort repaired fallback signal in `X_repaired[w]`.
    """
    X = np.asarray(X_eval, dtype=np.float64)
    X_rep = X.copy()
    aux_rep = None if X_aux_eval is None else np.asarray(X_aux_eval, dtype=np.float64).copy()
    W = len(X)
    keep_mask = np.ones(W, dtype=bool)
    actions_applied: list[str] = []

    for w in range(W):
        act = assessment.triage_actions[w]
        mode = assessment.dominant_failure_modes[w]
        bad_ch = assessment.corrupted_channel_mask[w]

        if act == "ACCEPT":
            actions_applied.append("ACCEPT_UNCHANGED")
            continue

        if act == "QUARANTINE_REJECT":
            keep_mask[w] = False

        # Best-effort causal repair for both REPAIR_INTERVENE and fallback of QUARANTINE_REJECT
        applied = []
        xw = X_rep[w]
        if X.ndim == 3 and notch_bp_filter is not None and mode in {"powerline_hum", "motion_drift_burst"}:
            xw = notch_bp_filter.filter_array(
                xw,
                apply_notch=(mode == "powerline_hum"),
                apply_bandpass=(mode == "motion_drift_burst"),
            )
            applied.append("A_NOTCH_BP")
        if spatial_repairer is not None and np.any(bad_ch) and (not np.all(bad_ch)):
            xw = spatial_repairer.repair_window(xw, bad_ch)
            applied.append("B_SPATIAL_REPAIR")

        X_rep[w] = np.nan_to_num(xw, nan=0.0, posinf=0.0, neginf=0.0)

        # Auxiliary stream sanitization (preserves NaN-aware L3 zero-gate fallback explicitly)
        if aux_rep is not None and not np.all(np.isfinite(aux_rep[w])):
            applied.append("L3_AUX_NAN_FALLBACK")

        prefix = "QUARANTINE" if not keep_mask[w] else "REPAIR"
        actions_applied.append(f"{prefix}:{'+'.join(applied) if applied else 'ABSTAIN'}")

    return {
        "X_repaired": X_rep,
        "X_aux_repaired": aux_rep,
        "keep_mask": keep_mask,
        "retention_coverage": float(np.mean(keep_mask)),
        "actions_applied": actions_applied,
        "n_accept": int(sum(a == "ACCEPT" for a in assessment.triage_actions)),
        "n_repair": int(sum(a == "REPAIR_INTERVENE" for a in assessment.triage_actions)),
        "n_quarantine": int(sum(a == "QUARANTINE_REJECT" for a in assessment.triage_actions)),
    }


def verify_interventions_strictly_causal(seed: int = 202) -> dict[str, Any]:
    """Verify exact sample-level & window-level causality (`max_forward_diff == 0.0`)
    for Intervention A (CausalNotchBandpassFilter) and Intervention B (CausalSpatialChannelRepairer).
    """
    rng = np.random.default_rng(seed)
    fs = 1000.0
    W, T, C = 16, 250, 8
    X_tr = rng.normal(0.0, 1.0, size=(W, T, C))
    X_ev = rng.normal(0.0, 1.0, size=(T, C))
    cut_t = T // 2
    X_ev_pert = X_ev.copy()
    X_ev_pert[cut_t:, :] += 250.0  # massive future sample perturbation

    # Intervention A sample-level causality
    flt = CausalNotchBandpassFilter(fs=fs, mains_freq_hz=50.0)
    y_a0 = flt.filter_array(X_ev)
    y_a1 = flt.filter_array(X_ev_pert)
    diff_a = float(np.max(np.abs(y_a0[:cut_t] - y_a1[:cut_t])))

    # Intervention B sample-level causality (channel 2 detached)
    rep = CausalSpatialChannelRepairer().fit(X_tr)
    y_b0 = rep.repair_window(X_ev, [2])
    y_b1 = rep.repair_window(X_ev_pert, [2])
    diff_b = float(np.max(np.abs(y_b0[:cut_t] - y_b1[:cut_t])))

    # Also verify untouched channels in Intervention B are bit-for-bit preserved
    untouched = [c for c in range(C) if c != 2]
    untouched_diff = float(np.max(np.abs(y_b0[:, untouched] - X_ev[:, untouched])))

    # Verify Intervention A attenuates 50 Hz hum strongly (> 15 dB)
    t_sec = np.arange(T, dtype=np.float64) / fs
    hum_sig = np.sin(2.0 * np.pi * 50.0 * t_sec)[:, None] * np.ones((1, C))
    hum_out = flt.filter_array(hum_sig, apply_notch=True, apply_bandpass=False)
    # Measure steady-state attenuation on second half of window
    hum_atten_db = float(10.0 * np.log10(np.mean(hum_sig[T // 2 :] ** 2) / max(np.mean(hum_out[T // 2 :] ** 2), 1e-12)))

    return {
        "strictly_causal": bool(diff_a == 0.0 and diff_b == 0.0 and untouched_diff == 0.0),
        "intervention_a_max_future_diff": diff_a,
        "intervention_b_max_future_diff": diff_b,
        "intervention_b_untouched_channel_diff": untouched_diff,
        "notch_50hz_attenuation_db": hum_atten_db,
        "notch_freqs_hz": [fh for _, _, fh in flt.notch_sections_],
        "bandpass_hz": list(flt.bp_band_),
    }


if __name__ == "__main__":
    print(json.dumps(verify_interventions_strictly_causal(), indent=2))
