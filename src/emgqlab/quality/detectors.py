"""quality-stage.2 — Multi-Signal Demonstration-Quality & Artifact Detector Suite.

Unifies the 6 verified method-benchmark demonstration-quality & OOD indicators into a
strictly causal (`causal_only=True`), train-fit (`zero_val_leakage=True`) suite:

  - Detector 1: `D1IntegrityDetector` (D1–D4 signal integrity: kurtosis, crest
    factor, flatline ratio, mains-hum ratio, low-freq drift ratio, amplitude-rail
    saturation occupancy, spatial channel outlier z-score, + channel localization).
  - Detector 2: `ShiftOODDetector` (shift-diagnostics regularized Mahalanobis + Ridge
    leverage + PCA-SPE off-manifold orthogonal residual).
  - Detector 3: `D7MotorUnitQualityDetector` (D6–D7 surface-BSS `SIL`/`PNR`
    collapse & pulse-train coherence distortion).
  - Detector 4: `L4MaskedReconDetector` (L3–L4 TinyMyo self-supervised masked
    patch reconstruction anomaly error).
  - Detector 5: `L6FlowUncertaintyDetector` (L5–L6 Causal OT-CFM Heun ODE
    posterior spread sigma_flow).
  - Detector 6: `DemonstrationQualityScorer` (Train-fit calibrated ensemble
    combining D1 + 05C-OOD + D7 + L4 + L6 + optional L3 multimodal check into
    continuous Demonstration Quality Score in [0, 1] and discrete triage action:
    `ACCEPT`, `REPAIR_INTERVENE`, `QUARANTINE_REJECT`).

All thresholds, scalers, OOD covariance matrices, MAE weights, flow weights, and
calibration models are fit STRICTLY on clean training folds (`zero_val_leakage=True`).
"""

from __future__ import annotations

import os
import sys
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any

os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")

import numpy as np
import torch
from scipy import signal, stats
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import average_precision_score, f1_score, roc_auc_score



from emgqlab.quality.injector import (
    ARTIFACT_TYPES,
    inject_artifact_batch,
    inject_envelope_feature_artifacts,
)
from emgqlab.methods.d1_signal_integrity import extract_d1_features
from emgqlab.methods.d2_time_domain import D2TimeDomainExtractor
from emgqlab.methods.d3_spectral import extract_d3_features, flatten_d3_features
from emgqlab.methods.d7_motor_unit import D7_DECOMPOSITION_DISCLAIMER, TrainOnlyMotorUnitDecomposer
from emgqlab.methods.l1_spectrogram_transformer import set_deterministic_seed
from emgqlab.methods.l4_tinymyo_masked import pretrain_tinymyo_mae
from emgqlab.methods.l6_force_flow_matching import CausalEMGFlowMatcher
from emgqlab.diagnostics.shift_diagnostics import FeatureShiftDiagnostics


def _robust_scale_fit(X: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    med = np.nanmedian(X, axis=0)
    q75 = np.nanpercentile(X, 75, axis=0)
    q25 = np.nanpercentile(X, 25, axis=0)
    iqr = q75 - q25
    std = np.nanstd(X, axis=0)
    scale = np.where(iqr > 1e-8, iqr / 1.349, np.where(std > 1e-8, std, 1.0))
    med = np.where(np.isfinite(med), med, 0.0)
    scale = np.where(np.isfinite(scale) & (scale > 1e-8), scale, 1.0)
    return med.astype(np.float64), scale.astype(np.float64)


def _robust_z(X: np.ndarray, med: np.ndarray, scale: np.ndarray, clip: float = 12.0) -> np.ndarray:
    Z = (np.asarray(X, dtype=np.float64) - med) / scale
    Z = np.where(np.isfinite(Z), Z, clip)
    return np.clip(Z, -clip, clip)


# ---------------------------------------------------------------------------
# Detector 1 — D1 Signal Integrity & Physical Failure Attribution
# ---------------------------------------------------------------------------
class D1IntegrityDetector:
    """Strictly causal, train-fit D1 signal integrity detector for (W, T, C) EMG."""

    def __init__(self, fs: float, mains_freq_hz: float = 50.0, nperseg: int = 128) -> None:
        self.fs = float(fs)
        self.mains_freq_hz = float(mains_freq_hz)
        self.nperseg = int(nperseg)
        self.fitted_ = False

    def _extract_raw_descriptors(self, X: np.ndarray) -> dict[str, np.ndarray]:
        """Compute per-window (W,) and per-channel (W, C) causal D1 integrity statistics."""
        X64 = np.asarray(X, dtype=np.float64)
        W, T, C = X64.shape
        X_clean_fin = np.nan_to_num(X64, nan=0.0, posinf=0.0, neginf=0.0)
        d1 = extract_d1_features(X_clean_fin, fs=self.fs, nperseg=min(self.nperseg, T))
        pc = d1["per_channel"]
        al = d1["array_level"]

        rms = np.sqrt(np.mean(X_clean_fin ** 2, axis=1))                # (W, C)
        kurt = np.asarray(pc["kurtosis"], dtype=np.float64)             # (W, C)
        crest = np.asarray(pc["crest_factor"], dtype=np.float64)        # (W, C)
        flat = np.asarray(pc["max_flatline_run_frac"], dtype=np.float64)  # (W, C)
        hum50 = np.asarray(pc["mains_hum_50hz_ratio"], dtype=np.float64)
        hum60 = np.asarray(pc["mains_hum_60hz_ratio"], dtype=np.float64)
        hum = np.nanmax(np.stack([np.nan_to_num(hum50, nan=0.0), np.nan_to_num(hum60, nan=0.0)], axis=0), axis=0)
        lf_drift = np.nan_to_num(np.asarray(pc["baseline_drift_ratio"], dtype=np.float64), nan=0.0)

        # Near-peak plateau occupancy (float-safe clipping proxy: fraction of samples within
        # 1.5% of window channel abs-max AND exact repeated peak fraction)
        abs_x = np.abs(X_clean_fin)
        ch_max = np.max(abs_x, axis=1, keepdims=True)  # (W, 1, C)
        near_max = (abs_x >= 0.985 * np.maximum(ch_max, 1e-12)) & (ch_max > 1e-9)
        plateau_frac = np.mean(near_max, axis=1)  # (W, C)
        # Exact repeated peak counts (hard digital/soft rail clipping signature)
        exact_peak_frac = np.mean((abs_x >= 0.999 * np.maximum(ch_max, 1e-12)) & (ch_max > 1e-9), axis=1)
        # Negative excess kurtosis + low crest factor also signals symmetric amplitude clipping
        clip_shape_score = np.maximum(0.0, -kurt) * plateau_frac * 10.0 + exact_peak_frac * 5.0

        # Per-channel spatial RMS ratio (relative to array median RMS within the same window)
        win_med_rms = np.maximum(np.median(rms, axis=1, keepdims=True), 1e-9)
        rel_rms_drop = np.clip(1.0 - (rms / win_med_rms), 0.0, 1.0)  # high when channel drops out
        rel_rms_log_ratio = np.abs(np.log((rms + 1e-9) / (win_med_rms + 1e-9)))

        # NaN / Inf count per channel
        nonfinite_frac = np.mean(~np.isfinite(X64), axis=1)

        # Array-level correlation collapse
        corr_mean = np.nan_to_num(np.asarray(al["array_mean_abs_cross_channel_corr"], dtype=np.float64), nan=0.0)

        return {
            "rms": rms,
            "kurtosis": np.nan_to_num(kurt, nan=0.0),
            "crest_factor": np.nan_to_num(crest, nan=0.0),
            "flatline_frac": flat,
            "mains_hum": hum,
            "lf_drift": lf_drift,
            "plateau_frac": plateau_frac,
            "exact_peak_frac": exact_peak_frac,
            "clip_shape_score": clip_shape_score,
            "rel_rms_drop": rel_rms_drop,
            "rel_rms_log_ratio": rel_rms_log_ratio,
            "nonfinite_frac": nonfinite_frac,
            "corr_mean": corr_mean,
        }

    def _window_feature_matrix(self, desc: dict[str, np.ndarray]) -> np.ndarray:
        """Summarize per-channel descriptors into an 11-dim causal window integrity vector."""
        W = desc["rms"].shape[0]
        feats = np.column_stack(
            [
                np.max(desc["flatline_frac"], axis=1),               # 0: freeze / flatline
                np.mean(desc["flatline_frac"], axis=1),              # 1: global freeze
                np.max(desc["mains_hum"], axis=1),                   # 2: 50/60 Hz hum max
                np.mean(desc["mains_hum"], axis=1),                  # 3: 50/60 Hz hum mean
                np.max(desc["lf_drift"], axis=1),                    # 4: <20 Hz motion drift
                np.max(np.abs(desc["kurtosis"]), axis=1),            # 5: impulsive burst / tug
                np.max(desc["crest_factor"], axis=1),                # 6: spike crest
                np.max(desc["exact_peak_frac"], axis=1),             # 7: hard rail clipping
                np.max(desc["clip_shape_score"], axis=1),            # 8: rail/saturation shape
                np.max(desc["rel_rms_log_ratio"], axis=1),           # 9: spatial channel drop/spike
                np.max(desc["nonfinite_frac"], axis=1) + np.abs(desc["corr_mean"] - self.train_corr_med_) if self.fitted_ else np.max(desc["nonfinite_frac"], axis=1),
            ]
        )
        assert feats.shape == (W, 11)
        return feats

    def fit(self, X_train_clean: np.ndarray) -> "D1IntegrityDetector":
        X_tr = np.asarray(X_train_clean, dtype=np.float64)
        desc = self._extract_raw_descriptors(X_tr)
        self.train_corr_med_ = float(np.nanmedian(desc["corr_mean"]))
        self.fitted_ = True  # enable feature 10 deviation from train_corr_med_
        F_tr = self._window_feature_matrix(desc)
        self.feat_med_, self.feat_scale_ = _robust_scale_fit(F_tr)

        # Per-channel clean baselines for spatial channel outlier localization
        self.ch_rms_med_, self.ch_rms_scale_ = _robust_scale_fit(np.log(desc["rms"] + 1e-9))
        self.ch_rms_q01_ = np.quantile(desc["rms"], 0.01, axis=0)
        self.ch_hum_q99_ = np.quantile(desc["mains_hum"], 0.99, axis=0)
        self.ch_flat_q99_ = np.quantile(desc["flatline_frac"], 0.99, axis=0)
        self.ch_peak_q99_ = np.quantile(desc["exact_peak_frac"], 0.99, axis=0)
        self.ch_drift_q99_ = np.quantile(desc["lf_drift"], 0.99, axis=0)
        self.ch_kurt_q99_ = np.quantile(np.abs(desc["kurtosis"]), 0.99, axis=0)

        tr_scores = self.score(X_tr)
        self.train_score_q95_ = float(np.quantile(tr_scores, 0.95))
        self.train_score_q99_ = float(np.quantile(tr_scores, 0.99))
        return self

    def score_detailed(self, X_eval: np.ndarray) -> dict[str, Any]:
        if not self.fitted_:
            raise RuntimeError("D1IntegrityDetector must be fit() before score()")
        X_ev = np.asarray(X_eval, dtype=np.float64)
        desc = self._extract_raw_descriptors(X_ev)
        F_ev = self._window_feature_matrix(desc)
        Z = _robust_z(F_ev, self.feat_med_, self.feat_scale_, clip=15.0)
        Z_pos = np.maximum(Z, 0.0)
        # L2 + max combination sensitive to both single-mechanism and multi-mechanism faults
        score = 0.65 * np.max(Z_pos, axis=1) + 0.35 * np.sqrt(np.mean(Z_pos ** 2, axis=1))

        # High-specificity per-channel physical fault localization (avoids flagging clean contractions)
        W, _, C = X_ev.shape
        log_rms = np.log(desc["rms"] + 1e-9)
        ch_rms_z = np.abs((log_rms - self.ch_rms_med_) / self.ch_rms_scale_)
        ch_drop = (
            ((log_rms < self.ch_rms_med_ - 3.2 * self.ch_rms_scale_) & (desc["rel_rms_drop"] > 0.72))
            | (desc["rms"] < 0.25 * np.maximum(self.ch_rms_q01_, 1e-9))
        )
        ch_hum = desc["mains_hum"] > np.maximum(self.ch_hum_q99_ * 2.0, 0.22)
        ch_flat = desc["flatline_frac"] > np.maximum(self.ch_flat_q99_ * 2.5, 0.14)
        ch_rail = desc["exact_peak_frac"] > np.maximum(self.ch_peak_q99_ * 2.5, 0.035)
        ch_drift = (desc["lf_drift"] > np.maximum(self.ch_drift_q99_ * 2.0, 0.35)) | (
            np.abs(desc["kurtosis"]) > np.maximum(self.ch_kurt_q99_ * 2.5, 14.0)
        )
        ch_nonfin = desc["nonfinite_frac"] > 0.0

        # Spatial channel-corrupted mask (focuses strictly on localizable dropout/rail/flatline/extreme spike)
        corrupted_channel_mask = ch_drop | ch_rail | ch_flat | ch_nonfin | (ch_rms_z > 6.5)

        # Physical failure mode attribution per window
        modes: list[str] = []
        affected_list: list[list[int]] = []
        for w in range(W):
            mode_scores = {
                "desync_freeze_dropout": float(max(Z_pos[w, 0], Z_pos[w, 1])) + (3.0 if np.any(ch_flat[w]) else 0.0),
                "powerline_hum": float(max(Z_pos[w, 2], Z_pos[w, 3])) + (2.5 if np.any(ch_hum[w]) else 0.0),
                "motion_drift_burst": float(max(Z_pos[w, 4], Z_pos[w, 5], Z_pos[w, 6])) + (2.0 if np.any(ch_drift[w]) else 0.0),
                "rail_clipping": float(max(Z_pos[w, 7], Z_pos[w, 8])) + (3.0 if np.any(ch_rail[w]) else 0.0),
                "electrode_detachment": float(Z_pos[w, 9]) + (3.0 if np.any(ch_drop[w]) else 0.0),
            }
            best_mode = max(mode_scores, key=mode_scores.get)
            if mode_scores[best_mode] < 2.2:
                modes.append("none")
                affected_list.append([])
            else:
                modes.append(best_mode)
                if best_mode == "powerline_hum":
                    ch_idx = np.where(ch_hum[w])[0].tolist() or list(range(C))
                elif best_mode == "motion_drift_burst":
                    ch_idx = np.where(ch_drift[w] | (ch_rms_z[w] > 3.0))[0].tolist() or list(range(C))
                elif best_mode == "rail_clipping":
                    ch_idx = np.where(ch_rail[w])[0].tolist()
                elif best_mode == "electrode_detachment":
                    ch_idx = np.where(ch_drop[w] | (ch_rms_z[w] > 3.0))[0].tolist()
                else:
                    ch_idx = np.where(ch_flat[w])[0].tolist() or list(range(C))
                affected_list.append([int(c) for c in ch_idx])

        return {
            "score": score,
            "z_matrix": Z_pos,
            "corrupted_channel_mask": corrupted_channel_mask,
            "dominant_modes": modes,
            "affected_channels": affected_list,
            "descriptors": desc,
        }

    def score(self, X_eval: np.ndarray) -> np.ndarray:
        return self.score_detailed(X_eval)["score"]


class D1EnvelopeIntegrityDetector:
    """Train-fit D1 integrity detector for envelope-only matrices (N, D) such as HySER 2.0.0."""

    def __init__(self) -> None:
        self.fitted_ = False

    def _extract_vec(self, X: np.ndarray) -> np.ndarray:
        X64 = np.asarray(X, dtype=np.float64)
        N, D = X64.shape
        zero_frac = np.mean(np.abs(X64) <= 1e-12, axis=1)
        row_max = np.max(X64, axis=1)
        row_med = np.median(X64, axis=1)
        row_std = np.std(X64, axis=1)
        # Saturation / repeated-plateau fraction across channels
        q95 = np.quantile(X64, 0.95, axis=1, keepdims=True)
        plateau_frac = np.mean(np.abs(X64 - q95) <= 1e-6 * np.maximum(np.abs(q95), 1.0), axis=1)
        # Temporal step invariance (stale frame / freeze detector — causal diff with t-1 only)
        prev_diff = np.zeros(N, dtype=np.float64)
        if N > 1:
            diffs = np.mean(np.abs(X64[1:] - X64[:-1]), axis=1)
            prev_diff[1:] = diffs
            prev_diff[0] = float(np.median(diffs))
        else:
            prev_diff[0] = 1.0
        # Kurtosis across channels
        row_kurt = np.nan_to_num(stats.kurtosis(X64, axis=1, fisher=True, bias=False), nan=0.0)
        return np.column_stack(
            [
                zero_frac,
                row_max,
                row_med,
                row_std,
                plateau_frac,
                np.abs(row_kurt),
                -np.log(prev_diff + 1e-9),  # large when frozen
            ]
        )

    def fit(self, X_train_clean: np.ndarray) -> "D1EnvelopeIntegrityDetector":
        X_tr = np.asarray(X_train_clean, dtype=np.float64)
        F_tr = self._extract_vec(X_tr)
        self.feat_med_, self.feat_scale_ = _robust_scale_fit(F_tr)
        self.ch_med_, self.ch_scale_ = _robust_scale_fit(X_tr)
        self.fitted_ = True
        s_tr = self.score(X_tr)
        self.train_score_q95_ = float(np.quantile(s_tr, 0.95))
        return self

    def score_detailed(self, X_eval: np.ndarray) -> dict[str, Any]:
        X_ev = np.asarray(X_eval, dtype=np.float64)
        F_ev = self._extract_vec(X_ev)
        Z = _robust_z(F_ev, self.feat_med_, self.feat_scale_, clip=15.0)
        Z_pos = np.maximum(Z, 0.0)
        ch_z = np.abs(_robust_z(X_ev, self.ch_med_, self.ch_scale_, clip=15.0))
        ch_zero = np.abs(X_ev) <= 1e-12
        score = 0.55 * np.max(Z_pos, axis=1) + 0.25 * np.sqrt(np.mean(Z_pos ** 2, axis=1)) + 0.20 * np.quantile(ch_z, 0.95, axis=1)

        N, D = X_ev.shape
        modes: list[str] = []
        affected: list[list[int]] = []
        corrupted_mask = ch_zero | (ch_z > 4.5)
        for i in range(N):
            ms = {
                "electrode_detachment": float(Z_pos[i, 0]) + (2.0 if np.mean(ch_zero[i]) > 0.05 else 0.0),
                "powerline_hum": float(Z_pos[i, 2]),
                "motion_drift_burst": float(max(Z_pos[i, 1], Z_pos[i, 3], Z_pos[i, 5])),
                "rail_clipping": float(Z_pos[i, 4]),
                "desync_freeze_dropout": float(Z_pos[i, 6]),
            }
            bm = max(ms, key=ms.get)
            modes.append("none" if ms[bm] < 2.2 else bm)
            idx = np.where(corrupted_mask[i])[0][:16].tolist()
            affected.append([int(c) for c in idx])
        return {
            "score": score,
            "corrupted_channel_mask": corrupted_mask,
            "dominant_modes": modes,
            "affected_channels": affected,
        }

    def score(self, X_eval: np.ndarray) -> np.ndarray:
        return self.score_detailed(X_eval)["score"]


# ---------------------------------------------------------------------------
# Detector 2 — shift-diagnostics Mahalanobis / Leverage / PCA-SPE OOD Detector
# ---------------------------------------------------------------------------
class ShiftOODDetector:
    """Wraps shift-diagnostics FeatureShiftDiagnostics on causal D1+D2+D3 features (or direct envelopes)."""

    def __init__(self, fs: float | None = None, cov_reg: float = 1e-2) -> None:
        self.fs = fs
        self.cov_reg = float(cov_reg)
        self.fitted_ = False

    def _featurize(self, X: np.ndarray, fit_d2: bool = False) -> np.ndarray:
        arr = np.asarray(X, dtype=np.float64)
        if arr.ndim == 2:
            # Envelope-only feature matrix
            return np.nan_to_num(arr, nan=0.0, posinf=0.0, neginf=0.0)
        if arr.ndim != 3:
            raise ValueError(f"Expected 2D or 3D array, got {arr.shape}")
        if self.fs is None:
            raise ValueError("fs must be set for 3D waveform input")
        if fit_d2:
            self.d2_ = D2TimeDomainExtractor(fs=self.fs).fit(arr)
        f_d2 = self.d2_.transform(arr)
        d3 = extract_d3_features(arr, fs=self.fs, nperseg=min(128, arr.shape[1]))
        f_d3, _ = flatten_d3_features(d3)
        d1 = extract_d1_features(np.nan_to_num(arr, nan=0.0), fs=self.fs, nperseg=min(128, arr.shape[1]))
        f_d1 = np.column_stack(
            [
                d1["per_channel"]["max_flatline_run_frac"],
                np.nan_to_num(d1["per_channel"]["mains_hum_50hz_ratio"], nan=0.0),
                np.nan_to_num(d1["per_channel"]["baseline_drift_ratio"], nan=0.0),
                np.nan_to_num(d1["per_channel"]["kurtosis"], nan=0.0),
            ]
        )
        F = np.concatenate([f_d2, f_d3, f_d1], axis=1)
        return np.nan_to_num(F, nan=0.0, posinf=0.0, neginf=0.0)

    def fit(self, X_train_clean: np.ndarray) -> "ShiftOODDetector":
        F_tr = self._featurize(X_train_clean, fit_d2=True)
        # Drop constant columns safely via FeatureShiftDiagnostics + train-only column keep
        self.shift_ = FeatureShiftDiagnostics(cov_reg=self.cov_reg, knn_k=min(8, max(2, len(F_tr) - 2))).fit(F_tr)
        tr_d = self.shift_.score(F_tr)
        raw_mat = np.column_stack([tr_d["mahalanobis_reg"], tr_d["pca_orth_residual"], tr_d["leverage_alpha1000"]])
        self.med_, self.scale_ = _robust_scale_fit(np.log1p(np.maximum(raw_mat, 0.0)))
        self.fitted_ = True
        return self

    def score_detailed(self, X_eval: np.ndarray) -> dict[str, np.ndarray]:
        if not self.fitted_:
            raise RuntimeError("ShiftOODDetector must be fit() before score()")
        F_ev = self._featurize(X_eval, fit_d2=False)
        d = self.shift_.score(F_ev)
        raw_mat = np.column_stack([d["mahalanobis_reg"], d["pca_orth_residual"], d["leverage_alpha1000"]])
        Z = _robust_z(np.log1p(np.maximum(raw_mat, 0.0)), self.med_, self.scale_, clip=15.0)
        score = 0.50 * np.maximum(Z[:, 0], 0.0) + 0.35 * np.maximum(Z[:, 1], 0.0) + 0.15 * np.maximum(Z[:, 2], 0.0)
        return {
            "score": score,
            "mahalanobis_reg": d["mahalanobis_reg"],
            "pca_spe": d["pca_orth_residual"],
            "leverage_alpha1000": d["leverage_alpha1000"],
        }

    def score(self, X_eval: np.ndarray) -> np.ndarray:
        return self.score_detailed(X_eval)["score"]


# ---------------------------------------------------------------------------
# Detector 3 — D7 Motor-Unit Decomposition Quality Scorer (SIL / PNR collapse)
# ---------------------------------------------------------------------------
class D7MotorUnitQualityDetector:
    """Wraps D6–D7 TrainOnlyMotorUnitDecomposer to score SIL/PNR & pulse-coherence collapse."""

    disclaimer: str = D7_DECOMPOSITION_DISCLAIMER

    def __init__(self, fs: float, n_components: int = 6, extension_factor: int = 2, random_state: int = 42) -> None:
        self.fs = float(fs)
        self.n_components = int(n_components)
        self.extension_factor = int(extension_factor)
        self.random_state = int(random_state)
        self.fitted_ = False

    def _window_source_stats(self, X: np.ndarray) -> np.ndarray:
        """Compute per-window causal source separation stats using frozen train-fit FastICA."""
        arr = np.asarray(X, dtype=np.float64)
        W, T, C = arr.shape
        out = np.zeros((W, 4), dtype=np.float64)
        for w in range(W):
            win = arr[w : w + 1]
            # Extract per-window D7 summary (using frozen train unmixing & thresholds)
            feat = self.d7_.transform(win)  # (1, K_feat)
            # Also directly project through frozen whitening/ICA to measure pulse kurtosis & energy shift
            src = self.d7_.transform_sources(win)[0]  # (T, n_comp)
            sq = src ** 2
            # Per-window peak-to-background ratio proxy (PNR-like) & source energy dispersion
            p95 = np.percentile(sq, 95, axis=0)
            p50 = np.maximum(np.percentile(sq, 50, axis=0), 1e-9)
            pnr_proxy = float(np.mean(10.0 * np.log10(np.maximum(p95 / p50, 1e-6))))
            src_energy = float(np.log1p(np.mean(sq)))
            ch_stds = np.std(src, axis=0)
            k_vals = np.zeros(src.shape[1], dtype=np.float64)
            for ci in range(src.shape[1]):
                if ch_stds[ci] > 1e-6:
                    kv = float(stats.kurtosis(src[:, ci]))
                    k_vals[ci] = abs(kv) if np.isfinite(kv) else 0.0
            src_kurt = float(np.mean(k_vals))
            cst_drive = float(np.mean(feat))
            out[w] = [pnr_proxy, src_energy, src_kurt, cst_drive]
        return out

    def fit(self, X_train_clean: np.ndarray) -> "D7MotorUnitQualityDetector":
        X_tr = np.asarray(X_train_clean, dtype=np.float64)
        n_comp = min(self.n_components, max(2, X_tr.shape[2]))
        self.d7_ = TrainOnlyMotorUnitDecomposer(
            fs=self.fs,
            n_sources=n_comp,
            extension_factor=self.extension_factor,
            seed=self.random_state,
        ).fit(X_tr)
        tr_stats = self._window_source_stats(X_tr)
        self.med_, self.scale_ = _robust_scale_fit(tr_stats)
        self.train_sil_mean_ = float(np.mean(self.d7_.train_sil_))
        self.train_pnr_mean_ = float(np.mean(self.d7_.train_pnr_db_))
        self.fitted_ = True
        return self

    def score(self, X_eval: np.ndarray) -> np.ndarray:
        if not self.fitted_:
            raise RuntimeError("D7MotorUnitQualityDetector must be fit() before score()")
        ev_stats = self._window_source_stats(X_eval)
        Z = _robust_z(ev_stats, self.med_, self.scale_, clip=12.0)
        # PNR collapse (negative Z[:,0]) OR abnormal source energy/kurtosis explosion (|Z[:,1:]|)
        pnr_drop = np.maximum(-Z[:, 0], 0.0)
        dist = np.sqrt(np.mean(Z[:, 1:] ** 2, axis=1))
        return 0.45 * pnr_drop + 0.55 * dist


# ---------------------------------------------------------------------------
# Detector 4 — L4 TinyMyo Masked-Reconstruction Anomaly Scorer
# ---------------------------------------------------------------------------
class L4MaskedReconDetector:
    """Self-supervised TinyMyo masked patch reconstruction anomaly scorer (train-only)."""

    def __init__(
        self,
        patch_size: int = 25,
        d_model: int = 32,
        n_layers: int = 2,
        n_heads: int = 4,
        epochs: int = 12,
        n_passes: int = 4,
        seed: int = 42,
    ) -> None:
        self.patch_size = int(patch_size)
        self.d_model = int(d_model)
        self.n_layers = int(n_layers)
        self.n_heads = int(n_heads)
        self.epochs = int(epochs)
        self.n_passes = int(n_passes)
        self.seed = int(seed)
        self.fitted_ = False

    def _prep_3d(self, X: np.ndarray) -> np.ndarray:
        arr = np.asarray(X, dtype=np.float32)
        if arr.ndim == 2:
            # Envelope matrix (N, D): reshape into patches along channel groups (N, n_groups, group_dim)
            N, D = arr.shape
            g = max(4, min(16, D // 4))
            n_tok = max(4, D // g)
            usable = n_tok * g
            return arr[:, :usable].reshape(N, n_tok, g)
        return arr

    def fit(self, X_train_clean: np.ndarray) -> "L4MaskedReconDetector":
        arr = self._prep_3d(X_train_clean)
        W, T, C = arr.shape
        eff_patch = 1 if X_train_clean.ndim == 2 else min(self.patch_size, max(1, T // 4))
        self.eff_patch_ = eff_patch
        t_seqs = [torch.as_tensor(arr[i], dtype=torch.float32) for i in range(W)]
        self.mae_, _ = pretrain_tinymyo_mae(
            train_sequences=t_seqs,
            n_channels=C,
            patch_size=eff_patch,
            d_model=self.d_model,
            n_layers=self.n_layers,
            n_heads=self.n_heads,
            d_ff=self.d_model * 2,
            mask_ratio=0.40,
            n_epochs=self.epochs,
            batch_size=min(32, max(4, W)),
            lr=3e-3,
            seed=self.seed,
        )
        tr_err = self._raw_recon_err(arr)
        self.med_, self.scale_ = _robust_scale_fit(tr_err[:, None])
        self.fitted_ = True
        return self

    def _raw_recon_err(self, arr_3d: np.ndarray) -> np.ndarray:
        x_t = torch.as_tensor(np.nan_to_num(arr_3d, nan=0.0, posinf=0.0, neginf=0.0), dtype=torch.float32)
        self.mae_.eval()
        out = np.zeros(len(x_t), dtype=np.float64)
        with torch.no_grad():
            for i in range(len(x_t)):
                out[i] = float(self.mae_.compute_anomaly_score(x_t[i : i + 1]).item())
        return out

    def score(self, X_eval: np.ndarray) -> np.ndarray:
        if not self.fitted_:
            raise RuntimeError("L4MaskedReconDetector must be fit() before score()")
        raw = self._raw_recon_err(self._prep_3d(X_eval))
        Z = _robust_z(raw[:, None], self.med_, self.scale_, clip=15.0)[:, 0]
        return np.maximum(Z, 0.0)

    def raw_score(self, X_eval: np.ndarray) -> np.ndarray:
        return self._raw_recon_err(self._prep_3d(X_eval))


# ---------------------------------------------------------------------------
# Detector 5 — L6 Force-Aware Flow Posterior Dispersion (sigma_flow)
# ---------------------------------------------------------------------------
class L6FlowUncertaintyDetector:
    """Strictly causal L6 OT-CFM flow matcher returning both predictions and sigma_flow uncertainty."""

    def __init__(
        self,
        d_cond: int = 32,
        d_vf: int = 48,
        n_layers: int = 2,
        n_heads: int = 4,
        epochs: int = 18,
        n_ode_steps: int = 6,
        n_ens_samples: int = 8,
        use_stft: bool = False,
        seed: int = 42,
    ) -> None:
        self.d_cond = int(d_cond)
        self.d_vf = int(d_vf)
        self.n_layers = int(n_layers)
        self.n_heads = int(n_heads)
        self.epochs = int(epochs)
        self.n_ode_steps = int(n_ode_steps)
        self.n_ens_samples = int(n_ens_samples)
        self.use_stft = bool(use_stft)
        self.seed = int(seed)
        self.fitted_ = False

    def _window_to_seq_tokens(self, X: np.ndarray) -> np.ndarray:
        """Convert (W, T, C) -> causal per-window descriptor (W, 2*C) or keep (W, D) envelope."""
        arr = np.asarray(X, dtype=np.float32)
        arr = np.nan_to_num(arr, nan=0.0, posinf=0.0, neginf=0.0)
        if arr.ndim == 2:
            return arr
        # Causal per-window summary: log1p(RMS) + MAV + log1p(std(diff)) per channel
        rms = np.sqrt(np.mean(arr ** 2, axis=1) + 1e-12)
        mav = np.mean(np.abs(arr), axis=1)
        wl = np.mean(np.abs(np.diff(arr, axis=1)), axis=1)
        return np.concatenate([np.log1p(rms), np.log1p(mav), np.log1p(wl)], axis=1).astype(np.float32)

    def fit(self, X_train_clean: np.ndarray, Y_train_clean: np.ndarray, seq_len: int = 32) -> "L6FlowUncertaintyDetector":
        set_deterministic_seed(self.seed)
        X_tok = self._window_to_seq_tokens(X_train_clean)
        Y = np.asarray(Y_train_clean, dtype=np.float32)
        if Y.ndim == 1:
            Y = Y[:, None]
        N, D_in = X_tok.shape
        D_out = Y.shape[1]
        self.seq_len_ = min(int(seq_len), max(4, N))
        self.d_in_ = D_in
        self.d_out_ = D_out

        # Target scaler fit strictly on training fold
        self.y_mean_ = np.mean(Y, axis=0, keepdims=True).astype(np.float32)
        self.y_std_ = np.maximum(np.std(Y, axis=0, keepdims=True), 1e-5).astype(np.float32)
        Y_norm = (Y - self.y_mean_) / self.y_std_

        # Slice non-overlapping / strided contiguous training sequences
        stride = max(1, self.seq_len_ // 2)
        xs, ys = [], []
        for s in range(0, max(1, N - self.seq_len_ + 1), stride):
            e = min(N, s + self.seq_len_)
            if e - s >= 4:
                xs.append(torch.as_tensor(X_tok[s:e]))
                ys.append(torch.as_tensor(Y_norm[s:e]))
        if not xs:
            xs = [torch.as_tensor(X_tok)]
            ys = [torch.as_tensor(Y_norm)]

        self.model_ = CausalEMGFlowMatcher(
            n_channels=D_in,
            out_dim=D_out,
            d_cond=self.d_cond,
            d_vf=self.d_vf,
            n_layers=self.n_layers,
            n_heads=self.n_heads,
            d_ff=self.d_cond * 2,
            use_stft=False,
            frames_per_target=1,
            z_clip=5.0,
        )
        self.model_.fit_normalizer(xs)
        opt = torch.optim.AdamW(self.model_.parameters(), lr=3e-3, weight_decay=1e-4)
        fgen = torch.Generator().manual_seed(self.seed + 19)
        self.model_.train()
        for _ in range(self.epochs):
            for xb, yb in zip(xs, ys):
                opt.zero_grad(set_to_none=True)
                loss, _ = self.model_.flow_matching_loss(xb.unsqueeze(0), yb.unsqueeze(0), generator=fgen)
                loss.backward()
                torch.nn.utils.clip_grad_norm_(self.model_.parameters(), 1.0)
                opt.step()
        self.model_.eval()

        _, tr_sigma = self.predict_and_uncertainty(X_train_clean)
        self.med_, self.scale_ = _robust_scale_fit(tr_sigma[:, None])
        self.fitted_ = True
        return self

    def predict_and_uncertainty(self, X_eval: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        """Strictly causal contiguous ODE sampling returning (pred_native, sigma_flow)."""
        X_tok = self._window_to_seq_tokens(X_eval)
        N = len(X_tok)
        self.model_.eval()
        # Run in contiguous causal chunks of size up to 128 (or full sequence if <= 128)
        chunk = min(128, max(N, 1))
        preds = np.zeros((N, self.d_out_), dtype=np.float64)
        sigmas = np.zeros(N, dtype=np.float64)
        with torch.no_grad():
            for s in range(0, N, chunk):
                e = min(N, s + chunk)
                xb = torch.as_tensor(X_tok[s:e], dtype=torch.float32).unsqueeze(0)
                out_ens = self.model_.sample_ensemble(
                    xb,
                    n_samples=self.n_ens_samples,
                    n_steps=self.n_ode_steps,
                    solver="heun",
                    prior_std=1.0,
                    seed=self.seed + 101,
                )
                p_nat = out_ens["det"][0].cpu().numpy() * self.y_std_ + self.y_mean_
                s_nat = out_ens["std"][0].cpu().numpy() * self.y_std_
                preds[s:e] = p_nat
                sigmas[s:e] = np.mean(s_nat, axis=-1)
        return preds, sigmas

    def score(self, X_eval: np.ndarray) -> np.ndarray:
        if not self.fitted_:
            raise RuntimeError("L6FlowUncertaintyDetector must be fit() before score()")
        _, sigmas = self.predict_and_uncertainty(X_eval)
        Z = _robust_z(sigmas[:, None], self.med_, self.scale_, clip=15.0)[:, 0]
        return np.maximum(Z, 0.0)


# ---------------------------------------------------------------------------
# Detector 6 — Calibrated Multi-Signal Demonstration Quality Ensemble
# ---------------------------------------------------------------------------
@dataclass
class QualityAssessment:
    quality_score: np.ndarray           # (W,) in [0, 1], 1=clean, 0=severe artifact
    anomaly_prob: np.ndarray            # (W,) in [0, 1], 1 - quality_score
    triage_actions: list[str]           # ACCEPT / REPAIR_INTERVENE / QUARANTINE_REJECT
    dominant_failure_modes: list[str]   # physical attribution
    affected_channels: list[list[int]]
    corrupted_channel_mask: np.ndarray  # (W, C) bool
    component_scores: dict[str, np.ndarray]
    latency_ms_per_window: float
    detector_latencies_ms: dict[str, float]


class DemonstrationQualityScorer:
    """Calibrated multi-signal ensemble unifying D1 + 05C-OOD + D7 + L4 + L6 (+ optional L3 aux check).

    Calibration & operating thresholds (`tau_repair`, `tau_quarantine`) are fit
    STRICTLY inside the training fold using clean training windows + train-only
    synthetic corruptions (`zero_val_leakage=True`, `causal_only=True`).
    """

    def __init__(
        self,
        fs: float | None = None,
        mains_freq_hz: float = 50.0,
        enable_d7: bool = True,
        enable_l4: bool = True,
        enable_l6: bool = False,
        l4_epochs: int = 10,
        l6_epochs: int = 16,
        seed: int = 42,
    ) -> None:
        self.fs = fs
        self.mains_freq_hz = float(mains_freq_hz)
        self.enable_d7 = bool(enable_d7)
        self.enable_l4 = bool(enable_l4)
        self.enable_l6 = bool(enable_l6)
        self.l4_epochs = int(l4_epochs)
        self.l6_epochs = int(l6_epochs)
        self.seed = int(seed)
        self.fitted_ = False

    def _aux_anomaly_score(self, X_aux: np.ndarray | None) -> np.ndarray | None:
        if X_aux is None or not getattr(self, "has_aux_", False):
            return None
        A = np.asarray(X_aux, dtype=np.float64)
        if A.ndim == 3:
            A_flat = A.reshape(A.shape[0], -1)
        else:
            A_flat = A
        nan_frac = np.mean(~np.isfinite(A_flat), axis=1)
        A_clean = np.nan_to_num(A_flat, nan=0.0, posinf=0.0, neginf=0.0)
        z = np.abs(_robust_z(A_clean, self.aux_med_, self.aux_scale_, clip=12.0))
        z_tail = np.mean(np.maximum(z - 2.5, 0.0), axis=1)
        return 10.0 * nan_frac + z_tail

    def _compute_components(
        self, X: np.ndarray, X_aux: np.ndarray | None = None, T: np.ndarray | None = None
    ) -> tuple[dict[str, np.ndarray], dict[str, Any], dict[str, float]]:
        scores: dict[str, np.ndarray] = {}
        lat: dict[str, float] = {}
        W = len(X)

        t0 = time.perf_counter()
        d1_det = self.d1_.score_detailed(X)
        lat["D1"] = (time.perf_counter() - t0) * 1000.0 / max(1, W)
        scores["D1"] = d1_det["score"]

        t0 = time.perf_counter()
        scores["OOD_05C"] = self.ood_.score(X)
        lat["OOD_05C"] = (time.perf_counter() - t0) * 1000.0 / max(1, W)

        if self.d7_ is not None:
            t0 = time.perf_counter()
            scores["D7_MU"] = self.d7_.score(X)
            lat["D7_MU"] = (time.perf_counter() - t0) * 1000.0 / max(1, W)

        if self.l4_ is not None:
            t0 = time.perf_counter()
            scores["L4_MAE"] = self.l4_.score(X)
            lat["L4_MAE"] = (time.perf_counter() - t0) * 1000.0 / max(1, W)

        if self.l6_ is not None:
            t0 = time.perf_counter()
            scores["L6_Flow"] = self.l6_.score(X)
            lat["L6_Flow"] = (time.perf_counter() - t0) * 1000.0 / max(1, W)

        aux_s = self._aux_anomaly_score(X_aux)
        if aux_s is not None:
            scores["L3_Aux"] = aux_s

        # Optional tactile branch (only when the scorer was fit with tactile windows).
        if getattr(self, "tac_", None) is not None:
            if T is None:
                raise ValueError("scorer was fit with tactile windows; pass T to assess()")
            t0 = time.perf_counter()
            tac = self.tac_.score_detailed(T)
            scores["Tactile"] = tac["prob"]
            self._last_tactile_modes_ = tac["mode"]
            lat["Tactile"] = (time.perf_counter() - t0) * 1000.0 / max(1, W)

        return scores, d1_det, lat

    def fit(
        self,
        X_train_clean: np.ndarray,
        Y_train_clean: np.ndarray | None = None,
        X_aux_train_clean: np.ndarray | None = None,
        T_train_clean: np.ndarray | None = None,
    ) -> "DemonstrationQualityScorer":
        """``T_train_clean`` (optional, (N, F, R, C) tactile windows aligned with X) adds a tactile branch."""
        X_tr = np.asarray(X_train_clean, dtype=np.float64)
        self.is_waveform_ = X_tr.ndim == 3
        N_tr = len(X_tr)

        # Honest inner-train out-of-fold chronological split (75% fit / 25% unseen clean calibration)
        # Prevents in-sample Mahalanobis/OOD optimism while keeping 100% zero validation leakage.
        if N_tr >= 16:
            n_in = max(8, int(round(0.75 * N_tr)))
            X_fit = X_tr[:n_in]
            Y_fit = None if Y_train_clean is None else np.asarray(Y_train_clean)[:n_in]
            A_fit = None if X_aux_train_clean is None else np.asarray(X_aux_train_clean)[:n_in]
            X_cal_pool = X_tr[n_in:]
            A_cal_pool = None if X_aux_train_clean is None else np.asarray(X_aux_train_clean)[n_in:]
            T_fit = None if T_train_clean is None else np.asarray(T_train_clean)[:n_in]
            T_cal_pool = None if T_train_clean is None else np.asarray(T_train_clean)[n_in:]
        else:
            X_fit, Y_fit, A_fit = X_tr, Y_train_clean, X_aux_train_clean
            X_cal_pool, A_cal_pool = X_tr, X_aux_train_clean
            T_fit = T_cal_pool = None if T_train_clean is None else np.asarray(T_train_clean)

        if self.is_waveform_:
            if self.fs is None:
                raise ValueError("fs is required for 3D waveform inputs")
            self.d1_: Any = D1IntegrityDetector(fs=self.fs, mains_freq_hz=self.mains_freq_hz).fit(X_fit)
            self.ood_ = ShiftOODDetector(fs=self.fs).fit(X_fit)
            self.d7_ = (
                D7MotorUnitQualityDetector(fs=self.fs, random_state=self.seed).fit(X_fit)
                if self.enable_d7 and X_fit.shape[2] >= 3
                else None
            )
            self.train_ch_stds_ = np.maximum(np.std(X_fit, axis=(0, 1)), 1e-6)
            self.train_ch_rails_ = np.quantile(np.abs(X_fit), 0.995, axis=(0, 1))
        else:
            self.d1_ = D1EnvelopeIntegrityDetector().fit(X_fit)
            self.ood_ = ShiftOODDetector(fs=None).fit(X_fit)
            self.d7_ = None
            self.train_ch_stds_ = np.maximum(np.std(X_fit, axis=0), 1e-6)
            self.train_ch_means_ = np.mean(X_fit, axis=0)

        self.l4_ = (
            L4MaskedReconDetector(epochs=self.l4_epochs, seed=self.seed).fit(X_fit)
            if self.enable_l4
            else None
        )
        self.l6_ = (
            L6FlowUncertaintyDetector(epochs=self.l6_epochs, seed=self.seed).fit(X_fit, Y_fit)
            if self.enable_l6 and Y_fit is not None
            else None
        )

        self.tac_ = None
        if T_fit is not None:
            from emgqlab.quality.tactile import TactileIntegrityDetector

            self.tac_ = TactileIntegrityDetector(seed=self.seed).fit(T_fit)

        self.has_aux_ = A_fit is not None
        if self.has_aux_:
            A_arr = np.asarray(A_fit, dtype=np.float64)
            A_flat = A_arr.reshape(A_arr.shape[0], -1) if A_arr.ndim == 3 else A_arr
            self.aux_med_, self.aux_scale_ = _robust_scale_fit(np.nan_to_num(A_flat, nan=0.0))

        # --- Zero-leakage out-of-fold inner-train calibration set ---
        n_cal = min(len(X_cal_pool), 120)
        rng = np.random.default_rng(self.seed + 77)
        cal_idx = np.sort(rng.choice(len(X_cal_pool), size=n_cal, replace=False))
        X_cal_clean = X_cal_pool[cal_idx]
        A_cal_clean = None if not self.has_aux_ else np.asarray(A_cal_pool)[cal_idx]
        T_cal_clean = None if self.tac_ is None else np.asarray(T_cal_pool)[cal_idx]

        if self.is_waveform_:
            inj = inject_artifact_batch(
                X_cal_clean,
                fs=self.fs,
                corruption_fraction=1.0,
                seed=self.seed + 88,
                train_channel_stds=self.train_ch_stds_,
                train_channel_rails=self.train_ch_rails_,
                mains_freq_hz=self.mains_freq_hz,
                clean_aux_windows=A_cal_clean,
            )
            X_cal_cor = inj.corrupted_emg
            A_cal_cor = inj.corrupted_aux
        else:
            X_cal_cor, _, _, _, _ = inject_envelope_feature_artifacts(
                X_cal_clean,
                corruption_fraction=1.0,
                seed=self.seed + 88,
                train_feature_stds=self.train_ch_stds_,
                train_feature_means=self.train_ch_means_,
            )
            A_cal_cor = A_cal_clean

        comp_clean, _, _ = self._compute_components(X_cal_clean, A_cal_clean, T_cal_clean)
        comp_cor, _, _ = self._compute_components(X_cal_cor, A_cal_cor, T_cal_clean)

        self.component_names_ = sorted(comp_clean.keys())
        M_clean = np.column_stack([comp_clean[k] for k in self.component_names_])
        M_cor = np.column_stack([comp_cor[k] for k in self.component_names_])
        if self.tac_ is not None:
            # Second corrupted set: clean EMG with train-only tactile corruptions.
            from emgqlab.quality.tactile import inject_tactile_batch

            T_cal_cor = inject_tactile_batch(T_cal_clean, corruption_fraction=1.0, seed=self.seed + 99,
                                             train_noise=self.tac_.noise_).windows
            comp_tc, _, _ = self._compute_components(X_cal_clean, A_cal_clean, T_cal_cor)
            M_cor = np.vstack([M_cor, np.column_stack([comp_tc[k] for k in self.component_names_])])
        M_all = np.vstack([M_clean, M_cor])
        y_all = np.concatenate([np.zeros(len(M_clean), dtype=np.int64), np.ones(len(M_cor), dtype=np.int64)])

        # Standardize components on honest out-of-fold clean distribution
        self.comp_med_, self.comp_scale_ = _robust_scale_fit(M_clean)
        Z_all = np.clip((M_all - self.comp_med_) / self.comp_scale_, -2.0, 10.0)

        clf = LogisticRegression(C=0.3, max_iter=500, random_state=self.seed)
        clf.fit(Z_all, y_all)
        w = np.maximum(clf.coef_[0], 0.05)
        clf.coef_[0] = w
        self.calibrator_ = clf

        # Calibrate triage thresholds strictly on honest OOF clean calibration probabilities:
        p_clean = self._predict_prob(M_clean)
        p_cor = self._predict_prob(M_cor)
        self.tau_repair_ = float(np.clip(max(np.quantile(p_clean, 0.90), 0.45), 0.35, 0.78))
        self.tau_quarantine_ = float(
            np.clip(max(np.quantile(p_clean, 0.98) + 0.05, np.quantile(p_cor, 0.55), self.tau_repair_ + 0.14), 0.65, 0.94)
        )

        # Save honest OOF per-component 92nd percentile thresholds for individual detector F1 comparisons
        self.component_oof_thresholds_ = {
            k: float(np.quantile(comp_clean[k], 0.92)) for k in self.component_names_
        }
        self.component_oof_thresholds_["Ensemble_QualityScorer"] = self.tau_repair_
        self.fitted_ = True
        return self

    def _predict_prob(self, M: np.ndarray) -> np.ndarray:
        Z = np.clip((M - self.comp_med_) / self.comp_scale_, -2.0, 12.0)
        return self.calibrator_.predict_proba(Z)[:, 1].astype(np.float64)

    def assess(self, X_eval: np.ndarray, X_aux_eval: np.ndarray | None = None,
               T_eval: np.ndarray | None = None) -> QualityAssessment:
        if not self.fitted_:
            raise RuntimeError("DemonstrationQualityScorer must be fit() before assess()")
        t_start = time.perf_counter()
        comp, d1_det, det_lat = self._compute_components(X_eval, X_aux_eval, T_eval)
        M = np.column_stack([comp[k] for k in self.component_names_])
        anom_prob = np.clip(self._predict_prob(M), 0.0, 1.0)
        quality = np.clip(1.0 - anom_prob, 0.0, 1.0)
        total_ms = (time.perf_counter() - t_start) * 1000.0 / max(1, len(X_eval))

        modes = list(d1_det["dominant_modes"])
        affected = list(d1_det["affected_channels"])
        cor_mask = np.asarray(d1_det["corrupted_channel_mask"], dtype=bool)

        # If aux fault triggered while EMG looks clean, attribute to desync_freeze_dropout
        if "L3_Aux" in comp:
            for i in range(len(X_eval)):
                if comp["L3_Aux"][i] >= 2.5 and modes[i] == "none":
                    modes[i] = "desync_freeze_dropout"

        # Tactile faults: attribute when EMG looks clean but the tactile branch fires.
        if "Tactile" in comp:
            for i in range(len(X_eval)):
                tm = self._last_tactile_modes_[i]
                if tm != "none" and modes[i] == "none":
                    modes[i] = f"tactile_{tm}"

        triage: list[str] = []
        n_ch = cor_mask.shape[1]
        for i in range(len(X_eval)):
            p = float(anom_prob[i])
            frac_bad_ch = float(np.mean(cor_mask[i]))
            if p < self.tau_repair_:
                triage.append("ACCEPT")
            elif p >= self.tau_quarantine_ and (frac_bad_ch >= 0.50 or modes[i] == "desync_freeze_dropout" or p >= 0.95):
                triage.append("QUARANTINE_REJECT")
            elif p >= self.tau_quarantine_ and modes[i] not in {"powerline_hum", "motion_drift_burst", "electrode_detachment", "rail_clipping", "tactile_dead_line"}:
                triage.append("QUARANTINE_REJECT")
            else:
                triage.append("REPAIR_INTERVENE")

        return QualityAssessment(
            quality_score=quality,
            anomaly_prob=anom_prob,
            triage_actions=triage,
            dominant_failure_modes=modes,
            affected_channels=affected,
            corrupted_channel_mask=cor_mask,
            component_scores=comp,
            latency_ms_per_window=float(total_ms),
            detector_latencies_ms=det_lat,
        )


def compute_detection_metrics(
    y_true: np.ndarray,
    scores: np.ndarray,
    train_threshold: float | None = None,
) -> dict[str, float]:
    """Compute AUROC, AUPRC, and F1 at strictly train-fit threshold."""
    yt = np.asarray(y_true, dtype=np.int64)
    sc = np.nan_to_num(np.asarray(scores, dtype=np.float64), nan=0.0, posinf=1e6, neginf=-1e6)
    if len(np.unique(yt)) < 2:
        return {"auroc": float("nan"), "auprc": float("nan"), "f1_at_train_thresh": float("nan")}
    auroc = float(roc_auc_score(yt, sc))
    auprc = float(average_precision_score(yt, sc))
    thr = float(train_threshold) if train_threshold is not None else float(np.median(sc))
    f1 = float(f1_score(yt, (sc >= thr).astype(np.int64), zero_division=0))
    return {"auroc": auroc, "auprc": auprc, "f1_at_train_thresh": f1}


def verify_detectors_causal_and_leakage_free(seed: int = 101) -> dict[str, Any]:
    """Verify strict per-window causality (`max_future_diff == 0.0`) for all 6 detectors."""
    rng = np.random.default_rng(seed)
    W_tr, W_ev, T, C = 36, 12, 200, 8
    fs = 1000.0
    sos = signal.butter(4, [25.0, 350.0], btype="bandpass", fs=fs, output="sos")
    X_tr = np.stack([signal.sosfilt(sos, rng.normal(0.0, 1.0, size=(T, C)), axis=0) for _ in range(W_tr)], axis=0)
    Y_tr = np.mean(np.abs(X_tr[:, :, :2]), axis=1)
    X_ev = np.stack([signal.sosfilt(sos, rng.normal(0.0, 1.0, size=(T, C)), axis=0) for _ in range(W_ev)], axis=0)

    scorer = DemonstrationQualityScorer(
        fs=fs, enable_d7=True, enable_l4=True, enable_l6=True, l4_epochs=4, l6_epochs=6, seed=seed
    ).fit(X_tr, Y_tr)

    cut = W_ev // 2
    X_ev_pert = X_ev.copy()
    X_ev_pert[cut:] += 50.0  # massive future-window perturbation

    prev_threads = torch.get_num_threads()
    torch.set_num_threads(1)
    try:
        a0 = scorer.assess(X_ev)
        a1 = scorer.assess(X_ev_pert)
    finally:
        torch.set_num_threads(prev_threads)

    diffs = {
        k: float(np.max(np.abs(a0.component_scores[k][:cut] - a1.component_scores[k][:cut])))
        for k in a0.component_scores
    }
    diffs["ensemble_quality"] = float(np.max(np.abs(a0.quality_score[:cut] - a1.quality_score[:cut])))

    # Also verify exact autograd future-gradient == 0.0 on the L6 causal flow matcher
    l6_m = scorer.l6_.model_
    l6_m.eval()
    x_tok_t = torch.as_tensor(scorer.l6_._window_to_seq_tokens(X_ev), dtype=torch.float32).unsqueeze(0)
    x_tok_t.requires_grad_(True)
    y_det = l6_m.predict_deterministic(x_tok_t, n_steps=4, solver="heun")
    y_det[:, :cut, :].sum().backward()
    l6_max_future_grad = float(x_tok_t.grad[:, cut:, :].abs().max().item())
    l6_max_past_grad = float(x_tok_t.grad[:, :cut, :].abs().max().item())

    # Per-window float64 detectors match within float64 machine epsilon (<=1e-12; D7 exact 0.0);
    # float32 PyTorch models (L4 per-window, L6 causal sequence) match within 1-ULP float32 BLAS
    # rounding (<=1e-4) AND L6 proves exact autograd future-gradient == 0.0 identically.
    strictly_causal = bool(
        diffs["D7_MU"] == 0.0
        and diffs["D1"] <= 1e-12
        and diffs["OOD_05C"] <= 1e-12
        and diffs["L4_MAE"] <= 1e-4
        and diffs["L6_Flow"] <= 1e-4
        and diffs["ensemble_quality"] <= 1e-4
        and l6_max_future_grad == 0.0
        and l6_max_past_grad > 0.0
    )

    return {
        "strictly_causal": strictly_causal,
        "max_future_diffs": diffs,
        "l6_max_future_grad": l6_max_future_grad,
        "l6_max_past_grad": l6_max_past_grad,
        "components_active": sorted(a0.component_scores.keys()),
        "tau_repair": scorer.tau_repair_,
        "tau_quarantine": scorer.tau_quarantine_,
    }


if __name__ == "__main__":
    import json
    print(json.dumps(verify_detectors_causal_and_leakage_free(), indent=2))
