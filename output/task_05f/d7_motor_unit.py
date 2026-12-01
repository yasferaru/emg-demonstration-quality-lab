"""D7 — Blind Source Separation & Surface Motor-Unit Decomposition.

Implements convolutive / spatial blind source separation inspired by Negro et al.
(2016) and Holobar & Zazula (2007) safely adapted for both high-density arrays
(HySER 256-ch, GRABMyo 28-ch) and sparse wearable arrays (ForceBand 8-ch,
emg2pose 16-ch, EMG-1, putEMG, NinaPro DB2/DB5):
  1. Causal spatiotemporal extension [x(t), x(t-1), ..., x(t-R+1)] strictly
     within window/trial boundaries (zero cross-boundary or future bleed).
  2. Train-only pre-clipping + regularized eigenvalue-floored ZCA/PCA whitening.
  3. Deterministic FastICA (logcosh / cube contrast) fit STRICTLY on training
     samples with train-only skewness sign-alignment and burst-bounded transform.
  4. Peak detection + train-fit 2-means separation yielding Negro Silhouette
     (SIL in [0, 1]), Holobar Pulse-to-Noise Ratio (PNR in dB), causal firing-rate
     proxies, CoV of ISI, and Cumulative Spike Train (CST) drive.

Scientific honesty note: Surface BSS extracts putative neural-drive / motor-unit
pulse trains; without paired intramuscular recordings, SIL and PNR are internal
statistical separation metrics, not verified ground-truth motor-unit identity.
"""

from __future__ import annotations

import os
import warnings
from typing import Any

os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")

import numpy as np
from scipy import signal, stats
from sklearn.base import BaseEstimator, TransformerMixin
from sklearn.decomposition import FastICA
from sklearn.exceptions import ConvergenceWarning
from sklearn.preprocessing import StandardScaler

D7_DECOMPOSITION_DISCLAIMER = (
    "Surface-EMG convolutive FastICA yields putative neural-drive / motor-unit "
    "pulse trains; SIL and PNR measure statistical peak-vs-background separation "
    "and are not independently validated intramuscular motor-unit ground truth."
)


def causal_spatiotemporal_extend(
    windows: np.ndarray,
    extension_factor: int = 3,
) -> np.ndarray:
    """Causally extend (W, T, C) windows with delayed copies [t, t-1, ..., t-R+1].

    Edge-pads at the start of each window so it never crosses window boundaries
    and never reads future samples t + k. Output shape: (W, T, C * R).
    """
    X = np.asarray(windows, dtype=np.float64)
    if X.ndim != 3:
        raise ValueError(f"Expected 3D array (W, T, C), got shape {X.shape}")
    R = int(extension_factor)
    if R < 1:
        raise ValueError("extension_factor must be >= 1")
    if R == 1:
        return X.copy()
    W, T, C = X.shape
    out = np.empty((W, T, C * R), dtype=np.float64)
    for lag in range(R):
        c0, c1 = lag * C, (lag + 1) * C
        if lag == 0:
            out[:, :, c0:c1] = X
        else:
            if T > lag:
                out[:, lag:, c0:c1] = X[:, : T - lag, :]
            n_pad = min(lag, T)
            out[:, :n_pad, c0:c1] = X[:, 0:1, :]
    return out


def _fit_1d_two_means_threshold(values: np.ndarray) -> tuple[float, float]:
    """Deterministic 1D 2-means clustering separating spike peaks from background peaks.

    Returns (threshold, silhouette_score_SIL).
    """
    v = np.asarray(values, dtype=np.float64)
    v = v[np.isfinite(v)]
    if len(v) < 4 or float(np.std(v)) < 1e-12:
        return float(np.max(v)) if len(v) else 1.0, 0.0

    # Deterministic initialization: 25th percentile (noise) and 98th percentile (spikes)
    c_lo = float(np.quantile(v, 0.25))
    c_hi = float(np.quantile(v, 0.98))
    if c_hi <= c_lo + 1e-12:
        return float(c_hi), 0.0

    for _ in range(25):
        hi_mask = np.abs(v - c_hi) < np.abs(v - c_lo)
        lo_mask = ~hi_mask
        if not np.any(hi_mask) or not np.any(lo_mask):
            break
        new_lo = float(np.mean(v[lo_mask]))
        new_hi = float(np.mean(v[hi_mask]))
        if abs(new_lo - c_lo) < 1e-10 and abs(new_hi - c_hi) < 1e-10:
            break
        c_lo, c_hi = new_lo, new_hi

    hi_mask = np.abs(v - c_hi) < np.abs(v - c_lo)
    lo_mask = ~hi_mask
    if not np.any(hi_mask) or not np.any(lo_mask):
        return float(0.5 * (c_lo + c_hi)), 0.0

    thresh = float(0.5 * (c_lo + c_hi))
    # Negro et al. (2016) SIL silhouette metric on peak heights:
    # SIL = (sum_i d_between^2 - sum_i d_within^2) / max(sum_i d_between^2, sum_i d_within^2)
    within = float(np.sum((v[hi_mask] - c_hi) ** 2) + np.sum((v[lo_mask] - c_lo) ** 2))
    between = float(np.sum((v[hi_mask] - c_lo) ** 2) + np.sum((v[lo_mask] - c_hi) ** 2))
    sil = (between - within) / max(between, within, 1e-30)
    return thresh, float(np.clip(sil, 0.0, 1.0))


def compute_pnr_db(pulse_signal: np.ndarray, spike_indices: np.ndarray) -> float:
    """Compute Holobar et al. (2014) Pulse-to-Noise Ratio (PNR in dB) on squared source."""
    p = np.asarray(pulse_signal, dtype=np.float64)
    if len(p) == 0 or len(spike_indices) == 0:
        return 0.0
    mask = np.zeros(len(p), dtype=bool)
    mask[spike_indices] = True
    if not np.any(~mask):
        return 0.0
    e_sig = float(np.mean(p[mask] ** 2))
    e_noise = float(np.mean(p[~mask] ** 2))
    if e_noise <= 1e-30 or e_sig <= 1e-30:
        return 0.0
    return float(10.0 * np.log10(e_sig / e_noise))


class TrainOnlyMotorUnitDecomposer(BaseEstimator, TransformerMixin):
    """Zero-leakage convolutive FastICA motor-unit decomposer & spike-train feature extractor.

    Works in two seamlessly supported modes:
      - `raw_convolutive` (3D input `(W, T, C)`): causal temporal extension `R` ->
        train-only pre-clipping & regularized ZCA/PCA whitening -> FastICA (`logcosh`/`cube`)
        -> train-fit peak thresholds, SIL, PNR -> per-window firing rates, CoV(ISI), CST,
        and source drive features.
      - `envelope_bss` (2D input `(N, D)`): train-only pre-clipping & regularized whitening
        -> FastICA extracting `K` independent neural-drive source components + train-fit
        spike-activation thresholds & quality diagnostics (for derived envelope corpora like
        HySER's 100-trial MAV/RMS split).
    """

    def __init__(
        self,
        fs: float = 2000.0,
        n_sources: int = 8,
        extension_factor: int | None = None,
        contrast: str = "logcosh",
        pre_clip_z: float = 5.0,
        reg_eig_frac: float = 1e-2,
        max_fit_samples: int = 8000,
        sil_threshold: float = 0.70,
        pnr_threshold_db: float = 20.0,
        seed: int = 42,
    ) -> None:
        self.fs = float(fs)
        self.n_sources = int(n_sources)
        self.extension_factor = extension_factor
        self.contrast = contrast
        self.pre_clip_z = float(pre_clip_z)
        self.reg_eig_frac = float(reg_eig_frac)
        self.max_fit_samples = int(max_fit_samples)
        self.sil_threshold = float(sil_threshold)
        self.pnr_threshold_db = float(pnr_threshold_db)
        self.seed = int(seed)

    def _choose_extension(self, n_channels: int) -> int:
        if self.extension_factor is not None:
            return max(1, int(self.extension_factor))
        if n_channels <= 16:
            return 3
        if n_channels <= 48:
            return 2
        return 1

    def _project_raw_windows(self, windows: np.ndarray) -> np.ndarray:
        """Project (W, T, C) through frozen extension -> pre-clip -> whitening -> FastICA."""
        W, T, C = windows.shape
        ext = causal_spatiotemporal_extend(windows, self.ext_R_)  # (W, T, C*R)
        flat = ext.reshape(W * T, -1)
        Z = np.clip(self.scaler_.transform(flat), -self.pre_clip_z, self.pre_clip_z)
        Xw = (Z - self.z_mean_) @ self.whiten_mat_.T
        S = Xw @ self.unmix_mat_.T  # (W*T, K)
        S = S * self.sign_flips_[None, :]
        S = np.clip(S, self.src_lo_[None, :], self.src_hi_[None, :])
        return S.reshape(W, T, self.n_sources_eff_)

    def fit(self, X: np.ndarray, y: np.ndarray | None = None) -> "TrainOnlyMotorUnitDecomposer":
        arr = np.asarray(X, dtype=np.float64)
        self.input_ndim_ = arr.ndim

        if arr.ndim == 3:
            W, T, C = arr.shape
            self.ext_R_ = self._choose_extension(C)
            ext = causal_spatiotemporal_extend(arr, self.ext_R_)  # (W, T, C*R)
            flat = ext.reshape(W * T, -1)
        elif arr.ndim == 2:
            self.ext_R_ = 1
            flat = arr
        else:
            raise ValueError(f"Expected 2D or 3D array, got shape {arr.shape}")

        # Deterministic stride subsampling if total training samples exceed max_fit_samples
        if len(flat) > self.max_fit_samples:
            step = max(1, len(flat) // self.max_fit_samples)
            flat_fit = flat[::step][: self.max_fit_samples]
        else:
            flat_fit = flat

        self.scaler_ = StandardScaler().fit(flat_fit)
        Z = np.clip(self.scaler_.transform(flat_fit), -self.pre_clip_z, self.pre_clip_z)
        self.z_mean_ = np.mean(Z, axis=0)
        Zc = Z - self.z_mean_

        # Regularized eigenvalue-floored whitening (handles rank deficiency safely)
        cov = (Zc.T @ Zc) / float(max(1, len(Zc) - 1))
        eigvals, eigvecs = np.linalg.eigh(cov)
        order = np.argsort(eigvals)[::-1]
        eigvals = np.maximum(eigvals[order], 0.0)
        eigvecs = eigvecs[:, order]

        med_pos = float(np.median(eigvals[eigvals > 1e-12])) if np.any(eigvals > 1e-12) else 1.0
        eig_floor = max(1e-6, self.reg_eig_frac * med_pos)
        k_src = max(1, min(int(self.n_sources), len(eigvals), len(Zc) - 1))
        self.n_sources_eff_ = k_src
        top_vals = np.maximum(eigvals[:k_src], eig_floor)
        top_vecs = eigvecs[:, :k_src]
        self.whiten_mat_ = (top_vecs / np.sqrt(top_vals)[None, :]).T  # (k_src, D)

        Xw = Zc @ self.whiten_mat_.T

        # Fit deterministic FastICA strictly on whitened training samples (shape N x k_src)
        with warnings.catch_warnings():
            warnings.simplefilter("ignore", ConvergenceWarning)
            warnings.simplefilter("ignore", UserWarning)
            ica = FastICA(
                n_components=k_src,
                fun=self.contrast,
                whiten=False,
                max_iter=300,
                tol=1e-3,
                random_state=self.seed,
            )
            S_fit = ica.fit_transform(Xw)
        self.unmix_mat_ = np.asarray(ica.components_, dtype=np.float64)  # (k_src, k_src)

        # Sign-align sources strictly on training skewness so putative spikes are positive
        sk = stats.skew(S_fit, axis=0)
        self.sign_flips_ = np.where(np.isfinite(sk) & (sk < 0.0), -1.0, 1.0)
        S_fit = S_fit * self.sign_flips_[None, :]

        # Train-only post-projection burst bounds (99.9th / 0.1st percentiles with 1.5x margin)
        self.src_lo_ = np.quantile(S_fit, 0.001, axis=0) * 1.5
        self.src_hi_ = np.quantile(S_fit, 0.999, axis=0) * 1.5

        # Fit per-source peak thresholds, SIL, and PNR strictly on training sources
        self.peak_thresholds_ = np.zeros(k_src, dtype=np.float64)
        self.train_sil_ = np.zeros(k_src, dtype=np.float64)
        self.train_pnr_db_ = np.zeros(k_src, dtype=np.float64)
        self.min_peak_dist_ = max(1, int(round(0.010 * self.fs))) if arr.ndim == 3 else 1

        for k in range(k_src):
            pulse = np.maximum(S_fit[:, k], 0.0) ** 2
            peaks, _ = signal.find_peaks(pulse, distance=self.min_peak_dist_)
            if len(peaks) < 4:
                self.peak_thresholds_[k] = float(np.quantile(pulse, 0.98)) if len(pulse) else 1.0
                self.train_sil_[k] = 0.0
                self.train_pnr_db_[k] = 0.0
                continue
            p_vals = pulse[peaks]
            th, sil = _fit_1d_two_means_threshold(p_vals)
            spike_idx = peaks[p_vals >= th]
            pnr = compute_pnr_db(pulse, spike_idx)
            self.peak_thresholds_[k] = th
            self.train_sil_[k] = sil
            self.train_pnr_db_[k] = pnr

        self.high_conf_mask_ = (self.train_sil_ >= self.sil_threshold) & (
            self.train_pnr_db_ >= self.pnr_threshold_db
        )
        self.disclaimer_ = D7_DECOMPOSITION_DISCLAIMER
        return self

    def transform_sources(self, X: np.ndarray) -> np.ndarray:
        """Return raw projected source trajectories (W, T, K) for 3D or (N, K) for 2D."""
        if not hasattr(self, "unmix_mat_"):
            raise RuntimeError("TrainOnlyMotorUnitDecomposer must be fit() before transform()")
        arr = np.asarray(X, dtype=np.float64)
        if arr.ndim == 3:
            return self._project_raw_windows(arr)
        Z = np.clip(self.scaler_.transform(arr), -self.pre_clip_z, self.pre_clip_z)
        Xw = (Z - self.z_mean_) @ self.whiten_mat_.T
        S = (Xw @ self.unmix_mat_.T) * self.sign_flips_[None, :]
        return np.clip(S, self.src_lo_[None, :], self.src_hi_[None, :])

    def transform(self, X: np.ndarray) -> np.ndarray:
        """Extract window-level motor-unit / neural-drive feature matrix (W, F)."""
        arr = np.asarray(X, dtype=np.float64)
        S = self.transform_sources(arr)

        if arr.ndim == 2:
            # Envelope-BSS mode: return independent drive activations, positive rectified pulse
            # energy, and CST-like sum across sources
            pos = np.maximum(S, 0.0)
            above_th = (pos**2 >= self.peak_thresholds_[None, :]).astype(np.float64)
            cst = np.sum(pos, axis=1, keepdims=True)
            active_cnt = np.sum(above_th, axis=1, keepdims=True)
            return np.hstack([S, pos, cst, active_cnt])

        # Raw convolutive mode: (W, T, K) -> per-window firing rates, pulse energy, CoV(ISI), CST
        W, T, K = S.shape
        win_sec = max(float(T) / self.fs, 1e-6)
        rates = np.zeros((W, K), dtype=np.float64)
        mean_amp = np.zeros((W, K), dtype=np.float64)
        drive_rms = np.sqrt(np.mean(np.maximum(S, 0.0) ** 2, axis=1))  # (W, K)
        cov_isi = np.zeros((W, K), dtype=np.float64)

        for w in range(W):
            for k in range(K):
                pulse = np.maximum(S[w, :, k], 0.0) ** 2
                peaks, _ = signal.find_peaks(pulse, distance=self.min_peak_dist_)
                if len(peaks) == 0:
                    continue
                sel = peaks[pulse[peaks] >= self.peak_thresholds_[k]]
                rates[w, k] = float(len(sel)) / win_sec
                if len(sel) > 0:
                    mean_amp[w, k] = float(np.mean(np.sqrt(pulse[sel])))
                if len(sel) >= 3:
                    isis = np.diff(sel).astype(np.float64) / self.fs
                    m_isi = float(np.mean(isis))
                    cov_isi[w, k] = float(np.std(isis) / m_isi) if m_isi > 1e-12 else 0.0

        use_mask = self.high_conf_mask_ if np.any(self.high_conf_mask_) else np.ones(K, dtype=bool)
        cst_rate = np.sum(rates[:, use_mask], axis=1, keepdims=True)
        cst_all = np.sum(rates, axis=1, keepdims=True)
        active_sources = np.sum(rates > 0.0, axis=1, keepdims=True).astype(np.float64)
        mean_cov_isi = np.mean(cov_isi, axis=1, keepdims=True)

        return np.hstack([rates, drive_rms, mean_amp, cst_rate, cst_all, active_sources, mean_cov_isi])

    def quality_summary(self) -> dict[str, Any]:
        """Return training-fit source decomposition quality diagnostics (SIL, PNR, active count)."""
        return {
            "n_sources": int(self.n_sources_eff_),
            "extension_factor": int(self.ext_R_),
            "sil_mean": float(np.mean(self.train_sil_)),
            "sil_max": float(np.max(self.train_sil_)),
            "pnr_db_mean": float(np.mean(self.train_pnr_db_)),
            "pnr_db_max": float(np.max(self.train_pnr_db_)),
            "high_conf_source_count": int(np.sum(self.high_conf_mask_)),
            "per_source_sil": [float(x) for x in self.train_sil_],
            "per_source_pnr_db": [float(x) for x in self.train_pnr_db_],
            "disclaimer": self.disclaimer_,
        }
