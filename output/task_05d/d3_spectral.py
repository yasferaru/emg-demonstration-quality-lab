"""D3 — Spectral & Time-Frequency Descriptors (Welch PSD with Nyquist & Short-Window Guards).

Implements vectorized spectral descriptors:
  - Mean Frequency (MNF), Median Frequency (MDF), Peak Frequency (PKF)
  - Total Power (TTP), Normalized Spectral Entropy
  - Spectral Edge Frequencies (SEF90, SEF95)
  - Sub-band power ratios: low (<20 Hz), primary sEMG (20-150 Hz), high (150-450 Hz),
    each strictly capped at Nyquist (fs/2) and returning NaN when lower edge >= Nyquist.
"""

from __future__ import annotations

import os
from typing import Any

os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")

import numpy as np
from scipy import signal

DEFAULT_BANDS: dict[str, tuple[float, float]] = {
    "low_lt20": (0.0, 20.0),
    "semg_20_150": (20.0, 150.0),
    "high_150_450": (150.0, 450.0),
}


def _ensure_3d(arr: np.ndarray) -> tuple[np.ndarray, bool]:
    a = np.asarray(arr, dtype=np.float64)
    if a.ndim == 1:
        return a[None, :, None], True
    if a.ndim == 2:
        return a[None, :, :], True
    if a.ndim == 3:
        return a, False
    raise ValueError(f"Expected 1D, 2D (T, C), or 3D (W, T, C) array, got shape {a.shape}")


def _spectral_quantile_freq(freqs: np.ndarray, psd: np.ndarray, q: float) -> np.ndarray:
    """Compute exact linearly-interpolated frequency where cumulative PSD reaches quantile q.

    freqs: (F,), psd: (W, F, C). Returns (W, C).
    """
    W, F, C = psd.shape
    if F < 2:
        return np.zeros((W, C), dtype=np.float64)
    # Trapezoidal cumulative integral along frequency axis
    df = np.diff(freqs)[None, :, None]  # (1, F-1, 1)
    seg_area = 0.5 * (psd[:, :-1, :] + psd[:, 1:, :]) * df
    cum = np.concatenate(
        [np.zeros((W, 1, C), dtype=np.float64), np.cumsum(seg_area, axis=1)], axis=1
    )
    total = cum[:, -1:, :]
    target = float(q) * total  # (W, 1, C)

    out = np.zeros((W, C), dtype=np.float64)
    # Vectorized over C for each window (fast & exact)
    for w in range(W):
        tot_w = total[w, 0, :]
        for c in range(C):
            if tot_w[c] <= 1e-30:
                out[w, c] = 0.0
                continue
            out[w, c] = float(np.interp(target[w, 0, c], cum[w, :, c], freqs))
    return out


def extract_d3_features(
    windows: np.ndarray,
    fs: float,
    nperseg: int = 256,
    bands: dict[str, tuple[float, float]] | None = None,
) -> dict[str, Any]:
    """Extract vectorized Welch PSD spectral descriptors for (W, T, C) or (T, C) windows."""
    if fs <= 0:
        raise ValueError(f"Sampling rate fs must be positive, got {fs}")

    X, was_2d = _ensure_3d(windows)
    W, T, C = X.shape
    if T < 4:
        raise ValueError(f"Window length T must be >= 4, got {T}")

    eff_nperseg = max(4, min(T, int(nperseg)))
    eff_noverlap = eff_nperseg // 2
    freqs, psd = signal.welch(
        X,
        fs=float(fs),
        window="hann",
        nperseg=eff_nperseg,
        noverlap=eff_noverlap,
        detrend="constant",
        scaling="density",
        axis=1,
    )
    # psd shape: (W, F, C)
    nyq = 0.5 * float(fs)
    ttp = np.trapezoid(psd, freqs, axis=1)  # (W, C)

    # Discrete sum normalization for MNF and spectral entropy
    psd_sum = np.sum(psd, axis=1)  # (W, C)
    norm_p = np.divide(
        psd,
        psd_sum[:, None, :],
        out=np.zeros_like(psd),
        where=psd_sum[:, None, :] > 1e-30,
    )
    mnf = np.sum(freqs[None, :, None] * norm_p, axis=1)
    pkf = freqs[np.argmax(psd, axis=1)]
    pkf = np.where(psd_sum > 1e-30, pkf, 0.0)

    # Normalized spectral entropy in [0, 1]
    n_bins = max(2, len(freqs))
    raw_ent = -np.sum(np.where(norm_p > 0.0, norm_p * np.log(np.maximum(norm_p, 1e-30)), 0.0), axis=1)
    spectral_entropy = np.clip(raw_ent / np.log(float(n_bins)), 0.0, 1.0)

    mdf = _spectral_quantile_freq(freqs, psd, 0.50)
    sef90 = _spectral_quantile_freq(freqs, psd, 0.90)
    sef95 = _spectral_quantile_freq(freqs, psd, 0.95)

    band_defs = DEFAULT_BANDS if bands is None else bands
    band_ratios: dict[str, np.ndarray] = {}
    band_effective_bounds: dict[str, tuple[float, float] | None] = {}

    for bname, (flo, fhi) in band_defs.items():
        if flo >= nyq:
            band_ratios[f"band_ratio_{bname}"] = np.full((W, C), np.nan, dtype=np.float64)
            band_effective_bounds[bname] = None
            continue
        eff_hi = min(float(fhi), nyq)
        if eff_hi <= flo:
            band_ratios[f"band_ratio_{bname}"] = np.full((W, C), np.nan, dtype=np.float64)
            band_effective_bounds[bname] = None
            continue
        band_effective_bounds[bname] = (float(flo), float(eff_hi))
        mask = (freqs >= flo) & (freqs <= eff_hi)
        if np.sum(mask) < 2:
            # Interpolate power for ultra-coarse frequency grids
            f_sub = np.linspace(flo, eff_hi, 8)
            bp = np.zeros((W, C), dtype=np.float64)
            for w in range(W):
                for c in range(C):
                    bp[w, c] = float(np.trapezoid(np.interp(f_sub, freqs, psd[w, :, c]), f_sub))
        else:
            bp = np.trapezoid(psd[:, mask, :], freqs[mask], axis=1)
        band_ratios[f"band_ratio_{bname}"] = np.clip(
            np.divide(bp, ttp, out=np.zeros((W, C), dtype=np.float64), where=ttp > 1e-30),
            0.0,
            1.0,
        )

    feats: dict[str, np.ndarray] = {
        "mnf": mnf,
        "mdf": mdf,
        "pkf": pkf,
        "ttp": ttp,
        "spectral_entropy": spectral_entropy,
        "sef90": sef90,
        "sef95": sef95,
        **band_ratios,
    }
    if was_2d:
        feats = {k: v[0] for k, v in feats.items()}

    return {
        "features": feats,
        "metadata": {
            "fs_hz": float(fs),
            "nyquist_hz": nyq,
            "window_samples": T,
            "effective_nperseg": eff_nperseg,
            "effective_noverlap": eff_noverlap,
            "freq_resolution_hz": float(freqs[1] - freqs[0]) if len(freqs) > 1 else np.nan,
            "band_effective_bounds_hz": band_effective_bounds,
        },
    }


def verify_parseval_consistency(windows: np.ndarray, fs: float) -> dict[str, float]:
    """Verify Parseval's theorem on rectangular one-sided periodogram vs time-domain variance."""
    X, _ = _ensure_3d(windows)
    Xc = X - np.mean(X, axis=1, keepdims=True)
    time_var = np.mean(Xc * Xc, axis=1)  # (W, C)

    freqs, pxx = signal.periodogram(
        Xc, fs=float(fs), window="boxcar", detrend=False, scaling="density", axis=1
    )
    df = float(freqs[1] - freqs[0])
    # Exact discrete Parseval integral for one-sided periodogram density:
    # sum(pxx) * df matches time_var exactly (scipy periodogram scales interior bins by 2)
    freq_power = np.sum(pxx, axis=1) * df
    rel_err = np.divide(
        np.abs(freq_power - time_var),
        np.maximum(time_var, 1e-30),
    )
    return {
        "max_abs_error": float(np.max(np.abs(freq_power - time_var))),
        "max_rel_error": float(np.max(rel_err)),
        "mean_time_var": float(np.mean(time_var)),
        "mean_freq_power": float(np.mean(freq_power)),
    }


def flatten_d3_features(
    d3_out: dict[str, Any],
    feature_names: tuple[str, ...] = (
        "mnf",
        "mdf",
        "pkf",
        "ttp",
        "spectral_entropy",
        "sef90",
        "sef95",
        "band_ratio_low_lt20",
        "band_ratio_semg_20_150",
        "band_ratio_high_150_450",
    ),
) -> tuple[np.ndarray, list[str]]:
    feats = d3_out["features"]
    cols = []
    names = []
    for k in feature_names:
        v = np.asarray(feats[k], dtype=np.float64)
        if v.ndim == 1:
            v = v[None, :]
        cols.append(v)
        for c in range(v.shape[1]):
            names.append(f"d3_{k}_ch{c}")
    return np.hstack(cols), names
