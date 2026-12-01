"""Deliverable 5: Cross-dataset real-data verification & HySER D1-D4 feature-block evaluation.

All feature extractors, deadbands, scalers, clippers, spatial filters, and Ridge
models are fit STRICTLY inside training folds (zero_val_leakage=True).
Uses permitted training/development splits only (never opens HySER confirmation
subjects 19-20 or protected reserve cohorts).
"""

from __future__ import annotations

import json
import os
import sys
import time
from pathlib import Path
from typing import Any

os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")

import h5py
import numpy as np
import pandas as pd
from scipy import signal
from sklearn.dummy import DummyRegressor
from sklearn.linear_model import Ridge
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

TASK_05D_DIR = Path(__file__).resolve().parent
REPO_ROOT = TASK_05D_DIR.parents[1]
TASK_05_METHODS_DIR = REPO_ROOT / "output" / "task_05_methods"
TASK_05B2_DIR = REPO_ROOT / "output" / "task_05b2"
TASK_05C_DIR = REPO_ROOT / "output" / "task_05c"
HYSER_DIR = REPO_ROOT / "output" / "benchmark" / "hyser_confirmation"

for p in (str(TASK_05D_DIR), str(TASK_05C_DIR), str(TASK_05_METHODS_DIR)):
    if p not in sys.path:
        sys.path.insert(0, p)

import dataset_adapters as da
import modality_adapters as ma
from conditioning_benchmark import (
    FixedSymClipper,
    TrainOnlyRegularizedSVD,
    select_alpha_inner_lopo,
)
from d1_signal_integrity import extract_d1_features, flatten_d1_array_features
from d2_time_domain import D2TimeDomainExtractor, extract_d2_features
from d3_spectral import extract_d3_features, flatten_d3_features, verify_parseval_consistency
from d4_spatial import (
    TrainOnlyConditionedSpatialFilter,
    extract_d4_intrinsic_features,
    flatten_d4_intrinsic_features,
)
from hyser_data import load_hyser_dev_dataset


def _slice_windows(
    sig: np.ndarray,
    window_samples: int,
    max_windows: int = 16,
    digital: np.ndarray | None = None,
    target: np.ndarray | None = None,
    valid_mask: np.ndarray | None = None,
) -> tuple[np.ndarray, np.ndarray | None, np.ndarray | None]:
    sig = np.asarray(sig, dtype=np.float64)
    n = len(sig)
    n_win = min(max_windows, n // window_samples)
    X_list, D_list, Y_list = [], [], []
    for i in range(n_win):
        s, e = i * window_samples, (i + 1) * window_samples
        chunk = sig[s:e]
        if not np.isfinite(chunk).all():
            continue
        if valid_mask is not None and not np.asarray(valid_mask[s:e], dtype=bool).all():
            continue
        if target is not None:
            t_chunk = np.asarray(target[s:e], dtype=np.float64)
            if not np.isfinite(t_chunk).all():
                continue
            Y_list.append(np.mean(t_chunk, axis=0))
        X_list.append(chunk)
        if digital is not None:
            D_list.append(np.asarray(digital[s:e], dtype=np.float64))
    X_out = np.stack(X_list, axis=0)
    D_out = np.stack(D_list, axis=0) if digital is not None else None
    Y_out = np.vstack(Y_list) if target is not None else None
    return X_out, D_out, Y_out


def _load_05b_representative_raw_windows() -> list[dict[str, Any]]:
    """Load bounded permitted training-only raw windows across all 12 accessible 05B datasets."""
    more = TASK_05_METHODS_DIR / "reader_samples" / "more"
    samples = TASK_05_METHODS_DIR / "reader_samples"
    items: list[dict[str, Any]] = []

    # 1. HySER 2.0.0 training smoke trial (WFDB int16, 2048 Hz, 256 ch -> 16 windows x 512)
    h_stem = HYSER_DIR / "smoke" / "1dof_raw_finger1_sample1"
    h_rec = da.read_wfdb(h_stem, "hyser", "s01_d1_f1_sample1", "s01_d1_f1_sample1", participant="01", session="1", start=0, count=8192)
    Xw, Dw, _ = _slice_windows(h_rec["signal"], 512, max_windows=16, digital=h_rec["digital"])
    items.append({"dataset": "HySER 2.0.0", "branch": "1dof_raw_s01", "source_file": str(h_stem.with_suffix(".hea").relative_to(REPO_ROOT)), "X": Xw, "D": Dw, "fs": 2048.0, "grid_shape": None})

    # 2. ForceBand training (float32, 1000 Hz, 8 ch -> 16 windows x 250)
    fb_path = samples / "forceband_train.hdf5"
    fb = da.read_forceband(fb_path, "2025-10-12-17-53-25", "2025-10-12-17-53-25", start=10000, count=6000)
    Xw, _, _ = _slice_windows(fb["signal"], 250, max_windows=16, valid_mask=fb["metadata"]["validity_masks"]["emg"])
    items.append({"dataset": "ForceBand", "branch": "train_wearable_8ch", "source_file": str(fb_path.relative_to(REPO_ROOT)), "X": Xw, "D": None, "fs": 1000.0, "grid_shape": None})

    # 3. emg2pose training (float32, 2000 Hz, 16 ch -> 16 windows x 500)
    e2p_path = samples / "emg2pose.hdf5"
    e2p = da.read_emg2pose(e2p_path, "train_clip", "train_clip", start=0, count=8000, include_target=False)
    Xw, _, _ = _slice_windows(e2p["signal"], 500, max_windows=16)
    items.append({"dataset": "emg2pose", "branch": "train_wrist_16ch", "source_file": str(e2p_path.relative_to(REPO_ROOT)), "X": Xw, "D": None, "fs": 2000.0, "grid_shape": None})

    # 4. EMG-1 3ch-ego extracted (float32, ~2132.2 Hz nominal, 6 ch bilateral -> 16 windows x 512)
    e1_3_path = more / "emg1_3ch-ego_extracted.hdf5"
    with h5py.File(e1_3_path, "r") as f:
        sig = np.concatenate([f["bands/left/emg/v"][:8192], f["bands/right/emg/v"][:8192]], axis=1)
    Xw, _, _ = _slice_windows(sig, 512, max_windows=16)
    items.append({"dataset": "EMG-1", "branch": "3ch-ego/extracted", "source_file": str(e1_3_path.relative_to(REPO_ROOT)), "X": Xw, "D": None, "fs": 2132.196, "grid_shape": None})

    # 5. EMG-1 8ch-mocap full (float32, 2000 Hz, 8 ch -> 16 windows x 500)
    e1_8_path = more / "emg1_8ch-mocap_full.hdf5"
    e1_8 = da.read_emg1(e1_8_path, "8ch-mocap/full", "OP-001/s003/01", "OP-001/s003/01", start=0, count=8000)
    Xw, _, _ = _slice_windows(e1_8["signal"], 500, max_windows=16)
    items.append({"dataset": "EMG-1", "branch": "8ch-mocap/full", "source_file": str(e1_8_path.relative_to(REPO_ROOT)), "X": Xw, "D": None, "fs": 2000.0, "grid_shape": None})

    # 6. Generic Neuromotor Wrist (float32, 2000 Hz, 16 ch -> 16 windows x 500)
    nm_path = more / "generic_neuromotor_wrist.hdf5"
    nm = da.read_neuromotor(nm_path, "wrist", "wrist_train", "wrist_train", start=100000, count=8000, include_target=False)
    Xw, _, _ = _slice_windows(nm["signal"], 500, max_windows=16)
    items.append({"dataset": "Generic Neuromotor", "branch": "wrist_train_16ch", "source_file": str(nm_path.relative_to(REPO_ROOT)), "X": Xw, "D": None, "fs": 2000.0, "grid_shape": None})

    # 7. putEMG training p03 (float64, 5120 Hz documented, 24 ch -> 16 windows x 1024 = 200ms)
    put_path = samples / "putemg.hdf5"
    put = da.read_putemg(put_path, "putemg_p03", "putemg_p03", participant="03", start=0, count=16384, include_target=False)
    Xw, _, _ = _slice_windows(put["signal"], 1024, max_windows=16)
    items.append({"dataset": "putEMG", "branch": "force_train_p03_24ch", "source_file": str(put_path.relative_to(REPO_ROOT)), "X": Xw, "D": None, "fs": 5120.0, "grid_shape": None})

    # 8. GRABMyo training s1 (WFDB int16, 2048 Hz, 28 active ch -> 16 windows x 512)
    gm_stem = more / "grabmyo_trial"
    gm = da.read_wfdb(gm_stem, "grabmyo", "s1_d1_g10_t1", "s1_d1_g10_t1", participant="1", session="1", start=0, count=8192)
    Xw, Dw, _ = _slice_windows(gm["signal"][:, :28], 512, max_windows=16, digital=gm["digital"][:, :28])
    items.append({"dataset": "GRABMyo", "branch": "train_s1_28ch", "source_file": str(gm_stem.with_suffix(".hea").relative_to(REPO_ROOT)), "X": Xw, "D": Dw, "fs": 2048.0, "grid_shape": None})

    # 9. NinaPro DB2 training s1 (zip MAT, 2000 Hz, 12 ch -> 16 windows x 500)
    db2_path = more / "ninapro_db2.zip"
    db2 = da.read_ninapro_archive(db2_path, "ninapro_db2", "S1_E1_A1.mat", "DB2_S1_E1", "DB2_S1_E1", participant="1", start=0, count=8000)
    Xw, _, _ = _slice_windows(db2["signal"], 500, max_windows=16)
    items.append({"dataset": "NinaPro DB2", "branch": "train_s1_e1_12ch", "source_file": str(db2_path.relative_to(REPO_ROOT)), "X": Xw, "D": None, "fs": float(db2["metadata"]["sampling_rate_hz"]), "grid_shape": None})

    # 10. NinaPro DB5 training s1 (zip MAT, 200 Hz -> Nyquist 100 Hz, 16 ch -> 16 windows x 50 = 250ms!)
    db5_path = more / "ninapro_db5.zip"
    db5 = da.read_ninapro_archive(db5_path, "ninapro_db5", "s1/S1_E1_A1.mat", "DB5_S1_E1", "DB5_S1_E1", participant="1", start=0, count=800)
    Xw, _, _ = _slice_windows(db5["signal"], 50, max_windows=16)
    items.append({"dataset": "NinaPro DB5", "branch": "train_s1_e1_16ch_200hz", "source_file": str(db5_path.relative_to(REPO_ROOT)), "X": Xw, "D": None, "fs": float(db5["metadata"]["sampling_rate_hz"]), "grid_shape": None})

    # 11. NinaPro DB6 training s1 (MAT, 2000 Hz, 16 ch -> 16 windows x 500)
    db6_path = more / "ninapro_db6_s1_d1_t1.mat"
    db6 = ma.ninapro_documented_mat(db6_path, "ninapro_db6", "emg", "train", start=0, count=8000, max_file_bytes=256 * 1024 * 1024, max_elements=70_000_000)
    Xw, _, _ = _slice_windows(db6["signal"], 500, max_windows=16)
    items.append({"dataset": "NinaPro DB6", "branch": "train_s1_d1_t1_16ch", "source_file": str(db6_path.relative_to(REPO_ROOT)), "X": Xw, "D": None, "fs": float(db6["metadata"]["sampling_rate_hz"]), "grid_shape": None})

    # 12. NinaPro DB7 training s1 (MAT, 2000 Hz, 12 ch -> 16 windows x 500)
    db7_path = more / "ninapro_db7_s1_e1_a1.mat"
    db7 = ma.ninapro_documented_mat(db7_path, "ninapro_db7", "emg", "train", start=0, count=8000, max_file_bytes=700 * 1024 * 1024, max_elements=70_000_000)
    Xw, _, _ = _slice_windows(db7["signal"], 500, max_windows=16)
    items.append({"dataset": "NinaPro DB7", "branch": "train_s1_e1_a1_12ch", "source_file": str(db7_path.relative_to(REPO_ROOT)), "X": Xw, "D": None, "fs": float(db7["metadata"]["sampling_rate_hz"]), "grid_shape": None})

    # 13. NinaPro DB8 training s1 (MAT, 2000 Hz, 16 ch -> 16 windows x 500)
    db8_path = more / "ninapro_db8_s1_e1_a1.mat"
    db8 = ma.ninapro_documented_mat(db8_path, "ninapro_db8", "emg", "train", start=0, count=8000, max_file_bytes=1024 * 1024 * 1024, max_elements=115_000_000)
    Xw, _, _ = _slice_windows(db8["signal"], 500, max_windows=16)
    items.append({"dataset": "NinaPro DB8", "branch": "train_s1_e1_a1_16ch", "source_file": str(db8_path.relative_to(REPO_ROOT)), "X": Xw, "D": None, "fs": float(db8["metadata"]["sampling_rate_hz"]), "grid_shape": None})

    return items


def run_cross_dataset_verification(write_csv: bool = True) -> pd.DataFrame:
    """Run D1-D4 extraction across all 13 representative 05B permitted training branches."""
    items = _load_05b_representative_raw_windows()
    rows: list[dict[str, Any]] = []

    for it in items:
        t0 = time.perf_counter()
        X, D, fs = it["X"], it["D"], float(it["fs"])
        W, T, C = X.shape
        half = max(2, W // 2)

        # D1
        d1 = extract_d1_features(X, fs=fs, digital_windows=D)
        nyq = 0.5 * fs
        # Expected NaNs in D1: digital metrics (3 per-channel + 2 array) when D is None; mains if f0>=nyq
        d1_exp_nan_keys = set()
        if D is None:
            d1_exp_nan_keys.update({"digital_endpoint_occupancy", "near_rail_energy_share", "non_rail_burst_energy_ratio"})
        if 50.0 >= nyq:
            d1_exp_nan_keys.add("mains_hum_50hz_ratio")
        if 60.0 >= nyq:
            d1_exp_nan_keys.add("mains_hum_60hz_ratio")

        d1_tot = 0
        d1_exp_nans = 0
        d1_unexp_nans = 0
        for k, arr in d1["per_channel"].items():
            a = np.asarray(arr, dtype=np.float64)
            n_nan = int(np.sum(~np.isfinite(a)))
            d1_tot += a.size
            if k in d1_exp_nan_keys:
                d1_exp_nans += n_nan
            else:
                d1_unexp_nans += n_nan

        # D2 (fit strictly on first half, transform second half -> zero leakage)
        d2_ext = D2TimeDomainExtractor(fs=fs).fit(X[:half])
        d2_mat = d2_ext.transform(X[half:])
        d2_unexp_nans = int(np.sum(~np.isfinite(d2_mat)))

        # D3 (with Nyquist & short-window guards + Parseval check)
        d3 = extract_d3_features(X, fs=fs)
        parseval = verify_parseval_consistency(X, fs=fs)
        d3_tot, d3_exp_nans, d3_unexp_nans = 0, 0, 0
        bounds_eff = d3["metadata"]["band_effective_bounds_hz"]
        for k, arr in d3["features"].items():
            a = np.asarray(arr, dtype=np.float64)
            n_nan = int(np.sum(~np.isfinite(a)))
            d3_tot += a.size
            if k.startswith("band_ratio_") and bounds_eff.get(k[len("band_ratio_") :]) is None:
                d3_exp_nans += n_nan
            else:
                d3_unexp_nans += n_nan

        # D4 (intrinsic spatial + train-fit conditioned spatial PCA)
        d4 = extract_d4_intrinsic_features(X, grid_shape=it["grid_shape"], geometry_verified=False)
        d4_mat, _ = flatten_d4_intrinsic_features(d4)
        d4_unexp_nans = int(np.sum(~np.isfinite(d4_mat)))
        sf = TrainOnlyConditionedSpatialFilter(mode="spatial_pca", variance_threshold=0.95).fit(X[:half])
        sf_out = sf.transform(X[half:])
        d4_unexp_nans += int(np.sum(~np.isfinite(sf_out)))

        elapsed = time.perf_counter() - t0
        status = "PASS" if (d1_unexp_nans == 0 and d2_unexp_nans == 0 and d3_unexp_nans == 0 and d4_unexp_nans == 0 and parseval["max_rel_error"] < 1e-10) else "CHECK"

        rows.append(
            {
                "dataset": it["dataset"],
                "branch": it["branch"],
                "source_file": it["source_file"],
                "n_windows": W,
                "window_samples": T,
                "n_channels": C,
                "fs_hz": fs,
                "nyquist_hz": nyq,
                "effective_nperseg": d3["metadata"]["effective_nperseg"],
                "digital_encoding_known": D is not None,
                "d1_total_values": d1_tot,
                "d1_expected_nan_count": d1_exp_nans,
                "d1_unexpected_nan_count": d1_unexp_nans,
                "d2_transformed_values": int(d2_mat.size),
                "d2_unexpected_nan_count": d2_unexp_nans,
                "d3_total_values": d3_tot,
                "d3_expected_nan_count": d3_exp_nans,
                "d3_unexpected_nan_count": d3_unexp_nans,
                "d4_intrinsic_values": int(d4_mat.size),
                "d4_pca95_rank": int(sf.n_components_),
                "d4_unexpected_nan_count": d4_unexp_nans,
                "mean_endpoint_occupancy": float(np.nanmean(d1["array_level"]["array_mean_endpoint_occupancy"])) if D is not None else np.nan,
                "mean_flatline_run_frac": float(np.mean(d1["array_level"]["array_max_flatline_run_frac"])),
                "mean_mains_50hz_ratio": float(np.nanmean(d1["array_level"]["array_mean_mains_50hz_ratio"])) if 50.0 < nyq else np.nan,
                "mean_mains_60hz_ratio": float(np.nanmean(d1["array_level"]["array_mean_mains_60hz_ratio"])) if 60.0 < nyq else np.nan,
                "mean_mnf_hz": float(np.mean(d3["features"]["mnf"])),
                "mean_mdf_hz": float(np.mean(d3["features"]["mdf"])),
                "mean_band_low_lt20": float(np.nanmean(d3["features"]["band_ratio_low_lt20"])),
                "mean_band_semg_20_150": float(np.nanmean(d3["features"]["band_ratio_semg_20_150"])),
                "mean_band_high_150_450": float(np.nanmean(d3["features"]["band_ratio_high_150_450"])) if 150.0 < nyq else np.nan,
                "mean_cov_participation_ratio": float(np.mean(d4["features"]["cov_participation_ratio"])),
                "mean_spatial_centroid_idx": float(np.mean(d4["features"]["spatial_centroid_index"])),
                "parseval_max_rel_err": parseval["max_rel_error"],
                "elapsed_seconds": elapsed,
                "status": status,
            }
        )

    df = pd.DataFrame(rows)
    if write_csv:
        TASK_05D_DIR.mkdir(parents=True, exist_ok=True)
        df.to_csv(TASK_05D_DIR / "D1_D4_Dataset_Verification.csv", index=False)
    return df


# --- Part B: HySER 8-fold LOPO (01-08) & Dev (01-08 -> 17-18) D1-D4 Feature-Block Benchmark ---

def _build_hyser_derived_feature_blocks(X_mav_rms: np.ndarray, meta: pd.DataFrame) -> dict[str, np.ndarray]:
    """Construct causal D1-D4 feature blocks from HySER's stored 250ms MAV/RMS envelopes.

    Note: The 100 permitted HySER trials store derived 512-dim MAV+RMS arrays
    (raw 2048 Hz waveforms were deleted after Task 03 derivation; raw-waveform D1-D4
    is verified separately on `smoke/1dof_raw_finger1_sample1` and on ForceBand/Neuromotor).
    All trial-level causal history features strictly stay inside each trial boundary.
    """
    N = len(X_mav_rms)
    mav = X_mav_rms[:, :256]
    rms = X_mav_rms[:, 256:]
    eps = 1e-12

    # D2 baseline (exact Task 05C 512 MAV+RMS) & D2 extended envelope descriptors
    d2_base = X_mav_rms.copy()
    crest_proxy = rms / np.maximum(mav, eps)
    log_mav = np.log1p(np.maximum(mav, 0.0) * 1000.0)
    log_rms = np.log1p(np.maximum(rms, 0.0) * 1000.0)

    # Causal trial-internal delta (window t minus window t-1; 0 at trial start)
    delta_mav = np.zeros_like(mav)
    for _, grp in meta.groupby(["split", "subject", "session", "task", "sample"], sort=False):
        ix = grp.sort_values("window").index.to_numpy()
        if len(ix) > 1:
            delta_mav[ix[1:]] = mav[ix[1:]] - mav[ix[:-1]]
    d2_extended = np.hstack([d2_base, log_mav, log_rms, crest_proxy, np.abs(delta_mav)])

    # D1 envelope-integrity descriptors (array-level & per-grid artifact/burst proxies)
    med_rms = np.median(rms, axis=1, keepdims=True)
    log_r = np.log10(np.maximum(rms, eps))
    med_lr = np.median(log_r, axis=1, keepdims=True)
    mad_lr = 1.4826 * np.median(np.abs(log_r - med_lr), axis=1, keepdims=True)
    spatial_outlier = np.abs(log_r - med_lr) / np.maximum(mad_lr, 1e-6)

    max_over_med = np.max(rms, axis=1, keepdims=True) / np.maximum(med_rms, eps)
    p95_over_med = np.quantile(rms, 0.95, axis=1, keepdims=True) / np.maximum(med_rms, eps)
    outlier_frac = np.mean(spatial_outlier > 5.0, axis=1, keepdims=True)
    dropout_frac = np.mean(rms < 0.05 * np.maximum(med_rms, eps), axis=1, keepdims=True)
    env_crest_med = np.median(crest_proxy, axis=1, keepdims=True)
    env_crest_max = np.max(crest_proxy, axis=1, keepdims=True)
    step_jump = np.mean(np.abs(delta_mav), axis=1, keepdims=True) / np.maximum(np.mean(mav, axis=1, keepdims=True), eps)
    # Cross-channel excess kurtosis of RMS envelope
    rc = rms - np.mean(rms, axis=1, keepdims=True)
    m2 = np.mean(rc * rc, axis=1, keepdims=True)
    m4 = np.mean(rc**4, axis=1, keepdims=True)
    env_kurt = np.divide(m4, m2 * m2, out=np.full_like(m2, 3.0), where=m2 > 1e-30) - 3.0
    d1_block = np.hstack([max_over_med, p95_over_med, outlier_frac, dropout_frac, env_crest_med, env_crest_max, step_jump, env_kurt])

    # D3 causal sliding envelope-modulation spectral features (4x64 grid means + global mean, 8-window = 2.0s causal buffer @ 4 Hz)
    grid_means = np.column_stack([np.mean(rms[:, g * 64 : (g + 1) * 64], axis=1) for g in range(4)] + [np.mean(rms, axis=1)])
    # 5 envelope channels x 4 spectral summaries (mnf, low_ratio <0.5Hz, mid_ratio 0.5-1.5Hz, spectral_entropy) = 20 features
    d3_block = np.zeros((N, 20), dtype=np.float64)
    fs_env = 4.0  # 250 ms windows -> 4 Hz envelope sampling rate
    for _, grp in meta.groupby(["split", "subject", "session", "task", "sample"], sort=False):
        ix = grp.sort_values("window").index.to_numpy()
        g_trial = grid_means[ix]  # (L, 5)
        for pos in range(len(ix)):
            start_pos = max(0, pos - 7)
            buf = g_trial[start_pos : pos + 1]  # causal buffer length 1..8
            if len(buf) < 4:
                # Pad causally by repeating earliest available causal sample inside trial
                pad = np.repeat(buf[0:1], 4 - len(buf), axis=0)
                buf = np.vstack([pad, buf])
            freqs, psd = signal.welch(buf, fs=fs_env, nperseg=len(buf), noverlap=0, axis=0)
            p_sum = np.sum(psd, axis=0)
            p_norm = np.divide(psd, p_sum[None, :], out=np.zeros_like(psd), where=p_sum[None, :] > 1e-30)
            mnf = np.sum(freqs[:, None] * p_norm, axis=0)
            low_r = np.sum(p_norm[freqs <= 0.5], axis=0)
            mid_r = np.sum(p_norm[(freqs > 0.5) & (freqs <= 1.5)], axis=0)
            ent = -np.sum(np.where(p_norm > 0, p_norm * np.log(np.maximum(p_norm, 1e-30)), 0.0), axis=0) / np.log(max(2, len(freqs)))
            d3_block[ix[pos]] = np.concatenate([mnf, low_r, mid_r, ent])

    # D4 spatial organization features across 4x(8x8) grids + global channel-index centroid/spread
    d4_cols = []
    tot_e = np.sum(rms * rms, axis=1, keepdims=True)
    w_all = np.divide(rms * rms, tot_e, out=np.full_like(rms, 1.0 / 256.0), where=tot_e > 1e-30)
    idx_u = np.linspace(0.0, 1.0, 256)[None, :]
    cent_all = np.sum(w_all * idx_u, axis=1, keepdims=True)
    spr_all = np.sqrt(np.maximum(np.sum(w_all * (idx_u - cent_all) ** 2, axis=1, keepdims=True), 0.0))
    d4_cols.extend([cent_all, spr_all])
    rr, cc = np.meshgrid(np.linspace(0.0, 1.0, 8), np.linspace(0.0, 1.0, 8), indexing="ij")
    rr_f, cc_f = rr.ravel()[None, :], cc.ravel()[None, :]
    grid_energy_shares = []
    for g in range(4):
        ge = rms[:, g * 64 : (g + 1) * 64] ** 2
        gs = np.sum(ge, axis=1, keepdims=True)
        grid_energy_shares.append(np.divide(gs, tot_e, out=np.full_like(gs, 0.25), where=tot_e > 1e-30))
        wg = np.divide(ge, gs, out=np.full_like(ge, 1.0 / 64.0), where=gs > 1e-30)
        cr = np.sum(wg * rr_f, axis=1, keepdims=True)
        cc_v = np.sum(wg * cc_f, axis=1, keepdims=True)
        sp2 = np.sqrt(np.maximum(np.sum(wg * ((rr_f - cr) ** 2 + (cc_f - cc_v) ** 2), axis=1, keepdims=True), 0.0))
        d4_cols.extend([cr, cc_v, sp2])
    d4_cols.extend(grid_energy_shares)
    d4_intrinsic = np.hstack(d4_cols)

    return {
        "D2_reconciled_mav_rms": d2_base,
        "D2_extended_envelope_td": d2_extended,
        "D1_envelope_integrity": d1_block,
        "D3_causal_envelope_spectral": d3_block,
        "D4_spatial_intrinsic": d4_intrinsic,
    }


def _fast_select_alpha_inner_lopo(
    X_train: np.ndarray,
    Y_train: np.ndarray,
    groups_train: np.ndarray,
    preproc_factory: Any,
    alphas: tuple[float, ...] = (10.0, 100.0, 1000.0, 10000.0),
    tasks_train: np.ndarray | None = None,
) -> float:
    """Identical inner group-disjoint CV, fitting preprocessing ONCE per inner fold across alphas."""
    unique_g = sorted(set(groups_train.tolist()))
    if len(unique_g) < 2:
        return float(alphas[-1])
    mae_sums = {float(a): 0.0 for a in alphas}
    for g in unique_g:
        vm = groups_train == g
        fm = ~vm
        pre = Pipeline(preproc_factory())
        Z_fm = pre.fit_transform(X_train[fm])
        Z_vm = pre.transform(X_train[vm])
        for a in alphas:
            reg = Ridge(alpha=float(a)).fit(Z_fm, Y_train[fm])
            pred = reg.predict(Z_vm)
            err = np.abs(pred - Y_train[vm])
            if tasks_train is not None:
                t_sub = tasks_train[vm] - 1
                mae_sums[float(a)] += float(err[np.arange(vm.sum()), t_sub].mean())
            else:
                mae_sums[float(a)] += float(err.mean())
    return min(alphas, key=lambda a: mae_sums[float(a)])


def _eval_conditioned_ridge(
    X_tr: np.ndarray,
    Y_tr: np.ndarray,
    X_ev: np.ndarray,
    Y_ev: np.ndarray,
    groups_tr: np.ndarray | None,
    tasks_tr: np.ndarray | None,
    tasks_ev: np.ndarray | None,
    use_spatial_whitening: bool = False,
    use_svd: bool = True,
) -> dict[str, float]:
    def preproc_factory() -> list[tuple[str, Any]]:
        if use_spatial_whitening:
            return [
                (
                    "spatial",
                    TrainOnlyConditionedSpatialFilter(
                        mode="whitened_pca",
                        n_components=min(24, X_tr.shape[1]),
                        pre_clip_z=5.0,
                    ),
                )
            ]
        steps: list[tuple[str, Any]] = [
            ("scaler", StandardScaler()),
            ("clip", FixedSymClipper(5.0)),
        ]
        if use_svd and X_tr.shape[1] > 12:
            steps.append(("svd", TrainOnlyRegularizedSVD(variance_threshold=0.95)))
        return steps

    if groups_tr is not None:
        alpha = _fast_select_alpha_inner_lopo(
            X_tr,
            Y_tr,
            groups_tr,
            preproc_factory,
            alphas=(10.0, 100.0, 1000.0, 10000.0),
            tasks_train=tasks_tr,
        )
    else:
        alpha = 1000.0

    pipe = Pipeline(preproc_factory() + [("reg", Ridge(alpha=alpha))])
    pipe.fit(X_tr, Y_tr)
    pred = pipe.predict(X_ev)
    if pred.ndim == 1:
        pred = pred[:, None]
    err_all = np.abs(pred - Y_ev)
    if tasks_ev is not None:
        t_ix = tasks_ev - 1
        p_p = pred[np.arange(len(Y_ev)), t_ix]
        y_p = Y_ev[np.arange(len(Y_ev)), t_ix]
        err_p = np.abs(p_p - y_p)
    else:
        p_p, y_p, err_p = pred.ravel(), Y_ev.ravel(), err_all.ravel()

    corr = float(np.corrcoef(p_p, y_p)[0, 1]) if (np.std(p_p) > 0 and np.std(y_p) > 0) else np.nan
    eff_dim = int(Pipeline(pipe.steps[:-1]).transform(X_tr[:2]).shape[1]) if len(pipe.steps) > 1 else X_tr.shape[1]
    return {
        "selected_alpha": float(alpha),
        "effective_dim": eff_dim,
        "mae_primary": float(np.mean(err_p)),
        "rmse_primary": float(np.sqrt(np.mean((p_p - y_p) ** 2))),
        "mae_all_targets": float(np.mean(err_all)),
        "corr_primary": corr,
    }


def run_hyser_and_raw_feature_block_benchmark(write_csv: bool = True) -> pd.DataFrame:
    """Evaluate D1-D4 feature blocks on HySER LOPO (01-08), HySER Dev (17-18), and raw ForceBand."""
    hyser = load_hyser_dev_dataset(splits=("train", "validation"), verify_hashes=True)
    X_all, Y_all, meta_all = hyser["X"], hyser["Y"], hyser["meta"]
    blocks = _build_hyser_derived_feature_blocks(X_all, meta_all)

    tr_mask = (meta_all["split"] == "train").to_numpy()
    va_mask = (meta_all["split"] == "validation").to_numpy()
    meta_tr = meta_all.loc[tr_mask].reset_index(drop=True)
    meta_va = meta_all.loc[va_mask].reset_index(drop=True)
    Y_tr, Y_va = Y_all[tr_mask], Y_all[va_mask]
    tasks_tr = meta_tr["task"].to_numpy(dtype=int)
    tasks_va = meta_va["task"].to_numpy(dtype=int)

    # Assemble named feature blocks (D4 spatial filter operates on 256-ch RMS + D4 intrinsic)
    block_configs: list[dict[str, Any]] = [
        {"name": "reference_training_mean", "family": "reference", "is_mean": True, "X": blocks["D2_reconciled_mav_rms"], "use_svd": False, "use_sw": False},
        {"name": "D1_envelope_integrity", "family": "D1", "is_mean": False, "X": blocks["D1_envelope_integrity"], "use_svd": False, "use_sw": False},
        {"name": "D2_reconciled_mav_rms", "family": "D2", "is_mean": False, "X": blocks["D2_reconciled_mav_rms"], "use_svd": True, "use_sw": False},
        {"name": "D2_extended_envelope_td", "family": "D2", "is_mean": False, "X": blocks["D2_extended_envelope_td"], "use_svd": True, "use_sw": False},
        {"name": "D3_causal_envelope_spectral", "family": "D3", "is_mean": False, "X": blocks["D3_causal_envelope_spectral"], "use_svd": False, "use_sw": False},
        {"name": "D4_spatial_intrinsic", "family": "D4", "is_mean": False, "X": blocks["D4_spatial_intrinsic"], "use_svd": False, "use_sw": False},
        {"name": "D4_whitened_spatial_pca24", "family": "D4", "is_mean": False, "X": X_all[:, 256:], "use_svd": False, "use_sw": True},
        {
            "name": "D1_D2_D3_D4_combined",
            "family": "D1+D2+D3+D4",
            "is_mean": False,
            "X": np.hstack(
                [
                    blocks["D1_envelope_integrity"],
                    blocks["D2_reconciled_mav_rms"],
                    blocks["D3_causal_envelope_spectral"],
                    blocks["D4_spatial_intrinsic"],
                ]
            ),
            "use_svd": True,
            "use_sw": False,
        },
    ]

    rows: list[dict[str, Any]] = []
    train_subjects = sorted(meta_tr["subject"].unique().tolist())

    for cfg in block_configs:
        Xf = cfg["X"]
        Xf_tr, Xf_va = Xf[tr_mask], Xf[va_mask]

        # 1. HySER exposure-clean 8-fold LOPO (01-08 only)
        fold_maes, fold_rmses, fold_all, fold_corrs, fold_dims = [], [], [], [], []
        for held in train_subjects:
            vm = (meta_tr["subject"] == held).to_numpy()
            fm = ~vm
            if cfg["is_mean"]:
                dummy = DummyRegressor(strategy="mean").fit(Xf_tr[fm], Y_tr[fm])
                p = dummy.predict(Xf_tr[vm])
                t_ix = tasks_tr[vm] - 1
                ep = np.abs(p[np.arange(vm.sum()), t_ix] - Y_tr[vm][np.arange(vm.sum()), t_ix])
                fold_maes.append(float(ep.mean()))
                fold_rmses.append(float(np.sqrt(np.mean((p[np.arange(vm.sum()), t_ix] - Y_tr[vm][np.arange(vm.sum()), t_ix]) ** 2))))
                fold_all.append(float(np.abs(p - Y_tr[vm]).mean()))
                fold_corrs.append(np.nan)
                fold_dims.append(0)
            else:
                ev = _eval_conditioned_ridge(
                    Xf_tr[fm],
                    Y_tr[fm],
                    Xf_tr[vm],
                    Y_tr[vm],
                    groups_tr=meta_tr.loc[fm, "subject"].to_numpy(),
                    tasks_tr=tasks_tr[fm],
                    tasks_ev=tasks_tr[vm],
                    use_spatial_whitening=cfg["use_sw"],
                    use_svd=cfg["use_svd"],
                )
                fold_maes.append(ev["mae_primary"])
                fold_rmses.append(ev["rmse_primary"])
                fold_all.append(ev["mae_all_targets"])
                fold_corrs.append(ev["corr_primary"])
                fold_dims.append(ev["effective_dim"])

        rows.append(
            {
                "dataset": "HySER 2.0.0",
                "protocol": "hyser_train_lopo_01_08",
                "feature_block": cfg["name"],
                "method_family": cfg["family"],
                "input_domain": "derived_250ms_mav_rms_envelopes",
                "raw_feature_dim": int(Xf.shape[1]),
                "effective_dim": float(np.mean(fold_dims)),
                "n_train": 6930,
                "n_eval": 7920,
                "mae_primary": float(np.mean(fold_maes)),
                "rmse_primary": float(np.mean(fold_rmses)),
                "mae_all_targets": float(np.mean(fold_all)),
                "corr_primary": float(np.nanmean(fold_corrs)) if any(np.isfinite(fold_corrs)) else np.nan,
                "worst_fold_mae": float(np.max(fold_maes)),
                "zero_val_leakage": True,
                "force_history": False,
                "task_label_input": False,
                "exposure_note": "train-only 8-fold LOPO (01-08); zero validation or confirmation exposure",
            }
        )

        # 2. HySER permitted dev holdout (01-08 -> 17-18)
        if cfg["is_mean"]:
            dummy = DummyRegressor(strategy="mean").fit(Xf_tr, Y_tr)
            p = dummy.predict(Xf_va)
            t_ix = tasks_va - 1
            ep = np.abs(p[np.arange(len(Y_va)), t_ix] - Y_va[np.arange(len(Y_va)), t_ix])
            dev_ev = {
                "effective_dim": 0,
                "mae_primary": float(ep.mean()),
                "rmse_primary": float(np.sqrt(np.mean((p[np.arange(len(Y_va)), t_ix] - Y_va[np.arange(len(Y_va)), t_ix]) ** 2))),
                "mae_all_targets": float(np.abs(p - Y_va).mean()),
                "corr_primary": np.nan,
            }
        else:
            dev_ev = _eval_conditioned_ridge(
                Xf_tr,
                Y_tr,
                Xf_va,
                Y_va,
                groups_tr=meta_tr["subject"].to_numpy(),
                tasks_tr=tasks_tr,
                tasks_ev=tasks_va,
                use_spatial_whitening=cfg["use_sw"],
                use_svd=cfg["use_svd"],
            )

        rows.append(
            {
                "dataset": "HySER 2.0.0",
                "protocol": "hyser_dev_01_08_to_17_18",
                "feature_block": cfg["name"],
                "method_family": cfg["family"],
                "input_domain": "derived_250ms_mav_rms_envelopes",
                "raw_feature_dim": int(Xf.shape[1]),
                "effective_dim": float(dev_ev["effective_dim"]),
                "n_train": int(len(Y_tr)),
                "n_eval": int(len(Y_va)),
                "mae_primary": dev_ev["mae_primary"],
                "rmse_primary": dev_ev["rmse_primary"],
                "mae_all_targets": dev_ev["mae_all_targets"],
                "corr_primary": dev_ev["corr_primary"],
                "worst_fold_mae": dev_ev["mae_primary"],
                "zero_val_leakage": True,
                "force_history": False,
                "task_label_input": False,
                "exposure_note": "previously exposed dev validation 17-18; fit strictly on train 01-08; not confirmation",
            }
        )

    # 3. Full Raw-Waveform D1-D4 End-to-End Predictive Check on Permitted ForceBand Training Recording (4 chronological blocks)
    fb_path = TASK_05_METHODS_DIR / "reader_samples" / "forceband_train.hdf5"
    with h5py.File(fb_path, "r") as f:
        g = f["forceband/timeseries"]
        emg = np.asarray(g["emg"][:], dtype=np.float64)
        frc = np.asarray(g["force"][:], dtype=np.float64)
        val = np.asarray(g["valid"][:], dtype=bool)
    X_fb_raw, _, Y_fb = _slice_windows(emg, window_samples=250, max_windows=400, target=frc, valid_mask=val)
    n_fb = len(X_fb_raw)
    fb_blocks = np.asarray([min(3, (i * 4) // n_fb) for i in range(n_fb)])

    # Precompute window-local stateless D1 array, D3 spectral, D4 intrinsic features
    d1_fb_mat, _ = flatten_d1_array_features(extract_d1_features(X_fb_raw, fs=1000.0))
    # Keep only finite D1 columns (drop float-NaN endpoint columns)
    d1_fb_mat = d1_fb_mat[:, np.all(np.isfinite(d1_fb_mat), axis=0)]
    d3_fb_mat, _ = flatten_d3_features(extract_d3_features(X_fb_raw, fs=1000.0))
    d4_fb_int, _ = flatten_d4_intrinsic_features(extract_d4_intrinsic_features(X_fb_raw))

    for fb_name, fb_family in [
        ("reference_training_mean", "reference"),
        ("D1_raw_integrity", "D1"),
        ("D2_raw_hudgins_phinyomark", "D2"),
        ("D3_raw_welch_spectral", "D3"),
        ("D4_raw_intrinsic_and_csp", "D4"),
        ("D1_D2_D3_D4_raw_combined", "D1+D2+D3+D4"),
    ]:
        f_maes, f_rmses, f_corrs, f_dims = [], [], [], []
        raw_dim = 0
        for b in range(4):
            vm = fb_blocks == b
            fm = ~vm
            if fb_name == "reference_training_mean":
                dummy = DummyRegressor(strategy="mean").fit(d1_fb_mat[fm], Y_fb[fm])
                p = dummy.predict(d1_fb_mat[vm])
                f_maes.append(float(np.abs(p - Y_fb[vm]).mean()))
                f_rmses.append(float(np.sqrt(np.mean((p - Y_fb[vm]) ** 2))))
                f_corrs.append(np.nan)
                f_dims.append(0)
                continue

            # Train-only D2 deadbands & D4 CSP fit strictly on fm!
            d2_ext = D2TimeDomainExtractor(fs=1000.0).fit(X_fb_raw[fm])
            d2_tr, d2_ev = d2_ext.transform(X_fb_raw[fm]), d2_ext.transform(X_fb_raw[vm])

            csp = TrainOnlyConditionedSpatialFilter(mode="supervised_csp", n_components=6).fit(X_fb_raw[fm], Y_fb[fm])
            csp_tr, csp_ev = csp.transform(X_fb_raw[fm]), csp.transform(X_fb_raw[vm])

            if fb_name == "D1_raw_integrity":
                Xtr_b, Xev_b = d1_fb_mat[fm], d1_fb_mat[vm]
            elif fb_name == "D2_raw_hudgins_phinyomark":
                Xtr_b, Xev_b = d2_tr, d2_ev
            elif fb_name == "D3_raw_welch_spectral":
                Xtr_b, Xev_b = d3_fb_mat[fm], d3_fb_mat[vm]
            elif fb_name == "D4_raw_intrinsic_and_csp":
                Xtr_b = np.hstack([d4_fb_int[fm], csp_tr])
                Xev_b = np.hstack([d4_fb_int[vm], csp_ev])
            else:
                Xtr_b = np.hstack([d1_fb_mat[fm], d2_tr, d3_fb_mat[fm], d4_fb_int[fm], csp_tr])
                Xev_b = np.hstack([d1_fb_mat[vm], d2_ev, d3_fb_mat[vm], d4_fb_int[vm], csp_ev])
            raw_dim = int(Xtr_b.shape[1])
            ev = _eval_conditioned_ridge(
                Xtr_b, Y_fb[fm], Xev_b, Y_fb[vm], groups_tr=fb_blocks[fm], tasks_tr=None, tasks_ev=None, use_svd=True
            )
            f_maes.append(ev["mae_primary"])
            f_rmses.append(ev["rmse_primary"])
            f_corrs.append(ev["corr_primary"])
            f_dims.append(ev["effective_dim"])

        rows.append(
            {
                "dataset": "ForceBand",
                "protocol": "forceband_train_raw_waveform_4block_cv",
                "feature_block": fb_name,
                "method_family": fb_family,
                "input_domain": "raw_1000hz_waveforms_250ms",
                "raw_feature_dim": raw_dim,
                "effective_dim": float(np.mean(f_dims)),
                "n_train": int(round(0.75 * n_fb)),
                "n_eval": int(n_fb),
                "mae_primary": float(np.mean(f_maes)),
                "rmse_primary": float(np.mean(f_rmses)),
                "mae_all_targets": float(np.mean(f_maes)),
                "corr_primary": float(np.nanmean(f_corrs)) if any(np.isfinite(f_corrs)) else np.nan,
                "worst_fold_mae": float(np.max(f_maes)),
                "zero_val_leakage": True,
                "force_history": False,
                "task_label_input": False,
                "exposure_note": "bounded ForceBand training recording; full raw-waveform D1-D4 end-to-end check",
            }
        )

    df = pd.DataFrame(rows)
    if write_csv:
        TASK_05D_DIR.mkdir(parents=True, exist_ok=True)
        df.to_csv(TASK_05D_DIR / "D1_D4_HySER_Dev_Summary.csv", index=False)
    return df


if __name__ == "__main__":
    v_df = run_cross_dataset_verification(write_csv=True)
    print("=== Cross-Dataset D1-D4 Verification (13 branches / 12 datasets) ===")
    print(
        v_df[
            [
                "dataset",
                "branch",
                "n_channels",
                "fs_hz",
                "effective_nperseg",
                "d1_expected_nan_count",
                "d1_unexpected_nan_count",
                "d3_expected_nan_count",
                "d3_unexpected_nan_count",
                "mean_mnf_hz",
                "mean_cov_participation_ratio",
                "status",
            ]
        ].to_string(index=False)
    )
    h_df = run_hyser_and_raw_feature_block_benchmark(write_csv=True)
    print("\n=== HySER LOPO / Dev & ForceBand Raw D1-D4 Feature-Block Summary ===")
    print(
        h_df[
            [
                "dataset",
                "protocol",
                "feature_block",
                "raw_feature_dim",
                "effective_dim",
                "mae_primary",
                "rmse_primary",
                "corr_primary",
            ]
        ].to_string(index=False)
    )
