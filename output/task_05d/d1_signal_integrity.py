"""D1 — Signal Integrity & Artifact-Sensitivity Features.

Implements causal/windowed per-channel and array-level signal integrity descriptors
following Task 05B & Task 05C scientific safeguards:
  - Digital endpoint occupancy & near-rail squared-energy share are computed ONLY when
    integer digital arrays are provided; float-stored releases explicitly yield NaN.
  - Digital endpoint occupancy reflects stored encoding limits, NOT hardware ADC proof.
  - Powerline hum (50/60 Hz + harmonics) and low-frequency drift ratios are strictly
    guarded by sampling-rate Nyquist limits.
"""

from __future__ import annotations

import json
import os
import sys
from pathlib import Path
from typing import Any

os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")

import numpy as np
import pandas as pd
from scipy import signal, stats

TASK_05D_DIR = Path(__file__).resolve().parent
REPO_ROOT = TASK_05D_DIR.parents[1]
TASK_05_METHODS_DIR = REPO_ROOT / "output" / "task_05_methods"
HYSER_SMOKE_STEM = REPO_ROOT / "output" / "benchmark" / "hyser_confirmation" / "smoke" / "1dof_raw_finger1_sample1"


def _ensure_3d(arr: np.ndarray) -> tuple[np.ndarray, bool]:
    a = np.asarray(arr, dtype=np.float64)
    if a.ndim == 1:
        return a[None, :, None], True
    if a.ndim == 2:
        return a[None, :, :], True
    if a.ndim == 3:
        return a, False
    raise ValueError(f"Expected 1D, 2D (T, C), or 3D (W, T, C) array, got shape {a.shape}")


def _longest_flatline_run_frac(diffs_abs: np.ndarray, tol: float) -> np.ndarray:
    """Compute longest consecutive flatline run fraction per window & channel.

    diffs_abs has shape (W, T-1, C). Returns shape (W, C) in [0, 1].
    """
    W, Tm1, C = diffs_abs.shape
    T = Tm1 + 1
    if Tm1 == 0:
        return np.zeros((W, C), dtype=np.float64)
    stuck = diffs_abs <= tol
    max_run = np.zeros((W, C), dtype=np.int64)
    cur_run = np.zeros((W, C), dtype=np.int64)
    for t in range(Tm1):
        cur_run = np.where(stuck[:, t, :], cur_run + 1, 0)
        max_run = np.maximum(max_run, cur_run)
    # A run of k zero-diffs corresponds to k+1 identical samples (0 if k==0)
    run_samples = np.where(max_run > 0, max_run + 1, 0)
    return run_samples.astype(np.float64) / float(T)


def _mains_band_ratio(
    freqs: np.ndarray,
    psd: np.ndarray,
    total_power: np.ndarray,
    f0: float,
    fs: float,
    half_bw: float = 1.5,
    max_harmonics: int = 3,
) -> np.ndarray:
    """Compute narrowband power ratio around f0 and its harmonics up to Nyquist."""
    nyq = 0.5 * float(fs)
    W, _, C = psd.shape
    if f0 >= nyq:
        return np.full((W, C), np.nan, dtype=np.float64)
    df = float(freqs[1] - freqs[0]) if len(freqs) > 1 else 1.0
    eff_bw = max(half_bw, 0.75 * df)
    mask = np.zeros(len(freqs), dtype=bool)
    for h in range(1, max_harmonics + 1):
        fh = h * f0
        if fh >= nyq - 1e-6:
            break
        mask |= (freqs >= max(0.0, fh - eff_bw)) & (freqs <= min(nyq, fh + eff_bw))
    if not np.any(mask):
        return np.full((W, C), np.nan, dtype=np.float64)
    # Integrate over selected bins using bin width approximation (exact on uniform Welch grid)
    hum_power = np.sum(psd[:, mask, :], axis=1) * df
    ratio = np.divide(
        hum_power,
        total_power,
        out=np.zeros((W, C), dtype=np.float64),
        where=total_power > 1e-30,
    )
    return np.clip(ratio, 0.0, 1.0)


def extract_d1_features(
    windows: np.ndarray,
    fs: float,
    digital_windows: np.ndarray | None = None,
    digital_near_rail_threshold: int = 32000,
    digital_exact_rails: tuple[int, int] = (-32767, 32767),
    flatline_tol: float = 1e-12,
    nperseg: int = 256,
) -> dict[str, Any]:
    """Extract vectorized D1 signal-integrity descriptors for (W, T, C) or (T, C) windows.

    Returns dict with:
      - per_channel: dict[str, np.ndarray] of shape (W, C) (or (C,) if 2D input)
      - array_level: dict[str, np.ndarray] of shape (W,) (or scalar float if 2D input)
      - metadata: explicit encoding, Nyquist, and interpretation documentation
    """
    if fs <= 0:
        raise ValueError(f"Sampling rate fs must be positive, got {fs}")

    X, was_2d = _ensure_3d(windows)
    W, T, C = X.shape
    if T < 4:
        raise ValueError(f"Window length T must be >= 4, got {T}")

    # 1. Digital endpoint occupancy & near-rail squared energy share (NaN for float signals)
    if digital_windows is not None:
        D, _ = _ensure_3d(digital_windows)
        if D.shape != X.shape:
            raise ValueError(f"digital_windows shape {D.shape} != windows shape {X.shape}")
        lo, hi = digital_exact_rails
        exact_mask = (D == lo) | (D == hi)
        near_mask = np.abs(D) >= float(digital_near_rail_threshold)
        digital_endpoint_occupancy = np.mean(exact_mask, axis=1)
        sumsq_tot = np.sum(X * X, axis=1)
        sumsq_near = np.sum(np.where(near_mask, X * X, 0.0), axis=1)
        near_rail_energy_share = np.divide(
            sumsq_near, sumsq_tot, out=np.zeros((W, C), dtype=np.float64), where=sumsq_tot > 1e-30
        )
        digital_known = True
    else:
        near_mask = None
        digital_endpoint_occupancy = np.full((W, C), np.nan, dtype=np.float64)
        near_rail_energy_share = np.full((W, C), np.nan, dtype=np.float64)
        digital_known = False

    # 2. Flatline / zero-variance run length & stuck-sample ratio
    diffs_abs = np.abs(np.diff(X, axis=1))
    stuck_sample_ratio = np.mean(diffs_abs <= flatline_tol, axis=1)
    max_flatline_run_frac = _longest_flatline_run_frac(diffs_abs, flatline_tol)
    ch_std = np.std(X, axis=1)
    zero_variance_flag = (ch_std <= flatline_tol).astype(np.float64)

    # 3. High-amplitude burst / impulsive spike indicators
    ch_rms = np.sqrt(np.mean(X * X, axis=1))
    ch_max_abs = np.max(np.abs(X), axis=1)
    crest_factor = np.divide(
        ch_max_abs, ch_rms, out=np.zeros((W, C), dtype=np.float64), where=ch_rms > 1e-15
    )

    med = np.median(X, axis=1, keepdims=True)
    abs_dev = np.abs(X - med)
    mad = np.median(abs_dev, axis=1)  # (W, C)
    robust_sigma = 1.4826 * mad
    mad_peak_ratio = np.divide(
        np.max(abs_dev, axis=1),
        robust_sigma,
        out=np.zeros((W, C), dtype=np.float64),
        where=robust_sigma > 1e-15,
    )

    # Excess kurtosis (safe for zero-variance channels -> 0.0)
    xc = X - np.mean(X, axis=1, keepdims=True)
    m2 = np.mean(xc * xc, axis=1)
    m4 = np.mean(xc**4, axis=1)
    kurtosis = np.divide(
        m4, m2 * m2, out=np.full((W, C), 3.0, dtype=np.float64), where=m2 > 1e-30
    ) - 3.0

    # Impulsive burst energy (> 5 robust_sigma) & non-rail burst energy share
    burst_sample_mask = abs_dev > (5.0 * robust_sigma[:, None, :])
    sumsq_tot_all = np.sum(X * X, axis=1)
    impulsive_burst_energy_ratio = np.divide(
        np.sum(np.where(burst_sample_mask, X * X, 0.0), axis=1),
        sumsq_tot_all,
        out=np.zeros((W, C), dtype=np.float64),
        where=sumsq_tot_all > 1e-30,
    )
    if near_mask is not None:
        non_rail_burst_mask = burst_sample_mask & (~near_mask)
        non_rail_burst_energy_ratio = np.divide(
            np.sum(np.where(non_rail_burst_mask, X * X, 0.0), axis=1),
            sumsq_tot_all,
            out=np.zeros((W, C), dtype=np.float64),
            where=sumsq_tot_all > 1e-30,
        )
    else:
        non_rail_burst_energy_ratio = np.full((W, C), np.nan, dtype=np.float64)

    # 4. Baseline drift (<20 Hz) & mains-hum (50/60 Hz + harmonics) ratios guarded by Nyquist
    eff_nperseg = max(4, min(T, int(nperseg)))
    freqs, psd = signal.welch(
        X, fs=float(fs), window="hann", nperseg=eff_nperseg, noverlap=eff_nperseg // 2, axis=1
    )
    # psd shape: (W, F, C)
    df = float(freqs[1] - freqs[0]) if len(freqs) > 1 else 1.0
    total_power = np.sum(psd, axis=1) * df
    nyq = 0.5 * float(fs)
    drift_mask = freqs < min(20.0, nyq)
    drift_power = np.sum(psd[:, drift_mask, :], axis=1) * df
    baseline_drift_ratio = np.clip(
        np.divide(
            drift_power,
            total_power,
            out=np.zeros((W, C), dtype=np.float64),
            where=total_power > 1e-30,
        ),
        0.0,
        1.0,
    )
    mains_hum_50hz_ratio = _mains_band_ratio(freqs, psd, total_power, 50.0, fs)
    mains_hum_60hz_ratio = _mains_band_ratio(freqs, psd, total_power, 60.0, fs)

    # 5. Channel dropout, cross-channel correlation collapse & spatial outlier channel score
    if C >= 2:
        med_rms = np.median(ch_rms, axis=1, keepdims=True)  # (W, 1)
        channel_dropout_flag = (
            (zero_variance_flag > 0.5) | (ch_rms < 0.05 * np.maximum(med_rms, 1e-12))
        ).astype(np.float64)

        log_rms = np.log10(np.maximum(ch_rms, 1e-12))
        med_lrms = np.median(log_rms, axis=1, keepdims=True)
        mad_lrms = 1.4826 * np.median(np.abs(log_rms - med_lrms), axis=1, keepdims=True)
        spatial_outlier_channel_score = np.abs(log_rms - med_lrms) / np.maximum(mad_lrms, 1e-6)

        mean_abs_corr = np.zeros((W, C), dtype=np.float64)
        for w in range(W):
            xw = xc[w]  # (T, C)
            norms = np.linalg.norm(xw, axis=0)
            valid_c = norms > 1e-15
            if np.sum(valid_c) >= 2:
                xn = np.zeros_like(xw)
                xn[:, valid_c] = xw[:, valid_c] / norms[valid_c]
                cmat = np.abs(xn.T @ xn)
                np.fill_diagonal(cmat, 0.0)
                mean_abs_corr[w] = np.sum(cmat, axis=1) / float(C - 1)
        corr_collapse_rate = np.mean(mean_abs_corr < 0.1, axis=1)
        array_mean_abs_corr = np.mean(mean_abs_corr, axis=1)
    else:
        channel_dropout_flag = zero_variance_flag.copy()
        spatial_outlier_channel_score = np.zeros((W, C), dtype=np.float64)
        mean_abs_corr = np.full((W, C), np.nan, dtype=np.float64)
        corr_collapse_rate = np.full((W,), np.nan, dtype=np.float64)
        array_mean_abs_corr = np.full((W,), np.nan, dtype=np.float64)

    per_channel = {
        "digital_endpoint_occupancy": digital_endpoint_occupancy,
        "near_rail_energy_share": near_rail_energy_share,
        "max_flatline_run_frac": max_flatline_run_frac,
        "stuck_sample_ratio": stuck_sample_ratio,
        "zero_variance_flag": zero_variance_flag,
        "kurtosis": kurtosis,
        "crest_factor": crest_factor,
        "mad_peak_ratio": mad_peak_ratio,
        "impulsive_burst_energy_ratio": impulsive_burst_energy_ratio,
        "non_rail_burst_energy_ratio": non_rail_burst_energy_ratio,
        "baseline_drift_ratio": baseline_drift_ratio,
        "mains_hum_50hz_ratio": mains_hum_50hz_ratio,
        "mains_hum_60hz_ratio": mains_hum_60hz_ratio,
        "channel_dropout_flag": channel_dropout_flag,
        "mean_abs_cross_channel_corr": mean_abs_corr,
        "spatial_outlier_channel_score": spatial_outlier_channel_score,
    }

    array_level = {
        "array_dropout_fraction": np.mean(channel_dropout_flag, axis=1),
        "array_max_flatline_run_frac": np.max(max_flatline_run_frac, axis=1),
        "array_mean_abs_cross_channel_corr": array_mean_abs_corr,
        "array_corr_collapse_rate": corr_collapse_rate,
        "array_max_spatial_outlier_score": np.max(spatial_outlier_channel_score, axis=1),
        "array_mean_mains_50hz_ratio": np.nanmean(mains_hum_50hz_ratio, axis=1)
        if 50.0 < nyq
        else np.full((W,), np.nan, dtype=np.float64),
        "array_mean_mains_60hz_ratio": np.nanmean(mains_hum_60hz_ratio, axis=1)
        if 60.0 < nyq
        else np.full((W,), np.nan, dtype=np.float64),
        "array_mean_baseline_drift_ratio": np.mean(baseline_drift_ratio, axis=1),
        "array_max_kurtosis": np.max(kurtosis, axis=1),
        "array_max_crest_factor": np.max(crest_factor, axis=1),
        "array_mean_endpoint_occupancy": np.mean(digital_endpoint_occupancy, axis=1)
        if digital_known
        else np.full((W,), np.nan, dtype=np.float64),
        "array_max_near_rail_energy_share": np.max(near_rail_energy_share, axis=1)
        if digital_known
        else np.full((W,), np.nan, dtype=np.float64),
    }

    if was_2d:
        per_channel = {k: v[0] for k, v in per_channel.items()}
        array_level = {k: float(v[0]) for k, v in array_level.items()}

    return {
        "per_channel": per_channel,
        "array_level": array_level,
        "metadata": {
            "fs_hz": float(fs),
            "nyquist_hz": nyq,
            "window_samples": T,
            "n_channels": C,
            "effective_nperseg": eff_nperseg,
            "digital_encoding_known": digital_known,
            "saturation_disclaimer": (
                "Digital endpoint occupancy reflects stored integer bounds only, "
                "not independently verified hardware ADC saturation."
            ),
        },
    }


def flatten_d1_array_features(d1_out: dict[str, Any]) -> tuple[np.ndarray, list[str]]:
    """Convert array_level D1 descriptors into a (W, K) feature matrix + names."""
    names = sorted(d1_out["array_level"].keys())
    cols = [np.atleast_1d(np.asarray(d1_out["array_level"][k], dtype=np.float64)) for k in names]
    return np.column_stack(cols), names


def run_synthetic_corruption_sensitivity(write_csv: bool = True) -> pd.DataFrame:
    """Audit monotonic/directional sensitivity of D1 metrics under controlled injected faults.

    Uses permitted training windows from:
      1. HySER 2.0.0 training subject 01 WFDB int16 (`smoke/1dof_raw_finger1_sample1`, 2048 Hz, 16 channels)
      2. ForceBand training float32 (`reader_samples/forceband_train.hdf5`, 1000 Hz, 8 channels)
    """
    if str(TASK_05_METHODS_DIR) not in sys.path:
        sys.path.insert(0, str(TASK_05_METHODS_DIR))
    import dataset_adapters as da

    # Load 10 clean training windows from HySER subject 01 (first 16 channels, 512 samples = 250ms)
    hyser_rec = da.read_wfdb(
        HYSER_SMOKE_STEM,
        "hyser",
        "s01_d1_f1_sample1",
        "s01_d1_f1_sample1",
        participant="01",
        session="1",
        start=0,
        count=5120,
    )
    h_phys = np.asarray(hyser_rec["signal"][:, :16], dtype=np.float64).reshape(10, 512, 16)
    h_dig = np.asarray(hyser_rec["digital"][:, :16], dtype=np.float64).reshape(10, 512, 16)
    h_gain = np.asarray(hyser_rec["metadata"]["gains"][:16], dtype=np.float64)
    h_base = np.asarray(hyser_rec["metadata"]["baselines"][:16], dtype=np.float64)
    fs_hyser = float(hyser_rec["metadata"]["sampling_rate_hz"])

    # Load 10 clean training windows from ForceBand (float32, 8 channels, 250 samples = 250ms)
    fb_rec = da.read_forceband(
        TASK_05_METHODS_DIR / "reader_samples/forceband_train.hdf5",
        "forceband_train",
        "forceband_train",
        start=10000,
        count=2500,
    )
    fb_phys = np.asarray(fb_rec["signal"], dtype=np.float64).reshape(10, 250, 8)
    fs_fb = float(fb_rec["metadata"]["sampling_rate_hz"])

    rng = np.random.default_rng(2026)
    severities = [0.0, 0.25, 0.5, 1.0]
    rows: list[dict[str, Any]] = []

    def _eval_scenario(
        dataset_name: str,
        fault_type: str,
        target_metric: str,
        expected_direction: str,
        base_phys: np.ndarray,
        base_dig: np.ndarray | None,
        fs: float,
        injector: Any,
    ) -> None:
        vals = []
        for sev in severities:
            p_inj, d_inj = injector(base_phys.copy(), None if base_dig is None else base_dig.copy(), sev)
            d1 = extract_d1_features(p_inj, fs=fs, digital_windows=d_inj)
            if target_metric in d1["array_level"]:
                m_val = float(np.nanmean(d1["array_level"][target_metric]))
            else:
                m_val = float(np.nanmean(d1["per_channel"][target_metric]))
            vals.append(m_val)
            rows.append(
                {
                    "dataset": dataset_name,
                    "fault_type": fault_type,
                    "severity": sev,
                    "target_metric": target_metric,
                    "expected_direction": expected_direction,
                    "metric_value": m_val,
                    "digital_encoding_known": base_dig is not None,
                    "endpoint_metric_is_nan": bool(
                        np.all(np.isnan(d1["per_channel"]["digital_endpoint_occupancy"]))
                    ),
                }
            )
        # Attach monotonicity summary to the severity=1.0 row
        sp = stats.spearmanr(severities, vals).statistic
        monotonic_ok = (sp >= 0.99) if expected_direction == "increasing" else (sp <= -0.99)
        for r in rows[-len(severities) :]:
            r["spearman_vs_severity"] = float(sp) if np.isfinite(sp) else np.nan
            r["monotonic_pass"] = bool(monotonic_ok)

    # Fault 1: Rail clipping (HySER int16)
    def inj_rail(p: np.ndarray, d: np.ndarray | None, sev: float) -> tuple[np.ndarray, np.ndarray | None]:
        assert d is not None
        if sev > 0:
            n_clip = max(1, int(round(0.20 * sev * d.shape[1])))
            d[:, :n_clip, :4] = 32767.0
            p = (d - h_base[None, None, :]) / h_gain[None, None, :]
        return p, d

    _eval_scenario("hyser_train_s01_int16", "rail_clipping", "digital_endpoint_occupancy", "increasing", h_phys, h_dig, fs_hyser, inj_rail)
    _eval_scenario("hyser_train_s01_int16", "rail_clipping_energy", "near_rail_energy_share", "increasing", h_phys, h_dig, fs_hyser, inj_rail)

    # Fault 2: Flatline dropout (both HySER int16 and ForceBand float32)
    def inj_flat(p: np.ndarray, d: np.ndarray | None, sev: float) -> tuple[np.ndarray, np.ndarray | None]:
        if sev > 0:
            n_flat = max(2, int(round(0.50 * sev * p.shape[1])))
            p[:, :n_flat, :2] = p[:, 0:1, :2]
            if d is not None:
                d[:, :n_flat, :2] = d[:, 0:1, :2]
        return p, d

    _eval_scenario("hyser_train_s01_int16", "flatline_dropout", "array_max_flatline_run_frac", "increasing", h_phys, h_dig, fs_hyser, inj_flat)
    _eval_scenario("forceband_train_float32", "flatline_dropout", "array_max_flatline_run_frac", "increasing", fb_phys, None, fs_fb, inj_flat)

    # Fault 3: 50 Hz and 60 Hz mains hum
    def make_hum_inj(f0: float, fs: float) -> Any:
        def _inj(p: np.ndarray, d: np.ndarray | None, sev: float) -> tuple[np.ndarray, np.ndarray | None]:
            if sev > 0:
                t = np.arange(p.shape[1], dtype=np.float64) / fs
                rms = np.sqrt(np.mean(p * p, axis=1, keepdims=True))
                hum = (
                    np.sin(2.0 * np.pi * f0 * t)
                    + 0.3 * np.sin(2.0 * np.pi * 2.0 * f0 * t)
                )[None, :, None]
                p = p + (3.0 * sev) * rms * hum
            return p, d
        return _inj

    _eval_scenario("hyser_train_s01_int16", "mains_hum_50hz", "array_mean_mains_50hz_ratio", "increasing", h_phys, h_dig, fs_hyser, make_hum_inj(50.0, fs_hyser))
    _eval_scenario("forceband_train_float32", "mains_hum_60hz", "array_mean_mains_60hz_ratio", "increasing", fb_phys, None, fs_fb, make_hum_inj(60.0, fs_fb))

    # Fault 4: Impulsive motion spikes (non-rail)
    def inj_spikes(p: np.ndarray, d: np.ndarray | None, sev: float) -> tuple[np.ndarray, np.ndarray | None]:
        if sev > 0:
            rms = np.sqrt(np.mean(p * p, axis=1, keepdims=True))
            # Inject 3 sparse spikes on channel 0
            p[:, [100, 200, 240], 0] += (25.0 * sev) * rms[:, 0, 0:1]
        return p, d

    _eval_scenario("hyser_train_s01_int16", "impulsive_motion_spikes", "array_max_crest_factor", "increasing", h_phys, h_dig, fs_hyser, inj_spikes)
    _eval_scenario("forceband_train_float32", "impulsive_motion_spikes", "array_max_kurtosis", "increasing", fb_phys, None, fs_fb, inj_spikes)

    # Fault 5: Uncorrelated Gaussian noise -> cross-channel correlation collapse
    def inj_noise(p: np.ndarray, d: np.ndarray | None, sev: float) -> tuple[np.ndarray, np.ndarray | None]:
        if sev > 0:
            rms = np.sqrt(np.mean(p * p, axis=1, keepdims=True))
            noise = rng.normal(0.0, 1.0, size=p.shape)
            p = p + (4.0 * sev) * rms * noise
        return p, d

    _eval_scenario("hyser_train_s01_int16", "gaussian_noise_decorrelation", "array_mean_abs_cross_channel_corr", "decreasing", h_phys, h_dig, fs_hyser, inj_noise)

    df = pd.DataFrame(rows)
    if write_csv:
        TASK_05D_DIR.mkdir(parents=True, exist_ok=True)
        df.to_csv(TASK_05D_DIR / "D1_Synthetic_Corruption_Sensitivity.csv", index=False)
    return df


if __name__ == "__main__":
    df = run_synthetic_corruption_sensitivity(write_csv=True)
    summary = (
        df.groupby(["dataset", "fault_type", "target_metric", "expected_direction"], as_index=False)
        .agg(
            val_sev0=("metric_value", "first"),
            val_sev1=("metric_value", "last"),
            spearman=("spearman_vs_severity", "first"),
            monotonic_pass=("monotonic_pass", "first"),
        )
    )
    print(summary.to_string(index=False))
