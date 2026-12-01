"""Task 09 Backend — Live Causal Signal Inspection, Artifact Injection, Scoring & Repair.

Loads ONLY permitted training/development recordings (ForceBand, NinaPro DB5,
emg2pose, putEMG, and HySER 2.0.0 Dev subjects 17-18 — strictly refusing HySER
confirmation 19-20 and reserve cohorts). Runs Task 06's strictly causal
`DemonstrationQualityScorer`, `CausalNotchBandpassFilter`, and
`CausalSpatialChannelRepairer` in real time.
"""

from __future__ import annotations

import os
import sys
import time
import zipfile
from functools import lru_cache
from pathlib import Path
from typing import Any

os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")

import h5py
import numpy as np
from scipy import signal
from scipy.io import loadmat

TASK_09_DIR = Path(__file__).resolve().parent
REPO_ROOT = TASK_09_DIR.parents[1]
TASK_05_METHODS_DIR = REPO_ROOT / "output" / "task_05_methods"
TASK_05C_DIR = REPO_ROOT / "output" / "task_05c"
TASK_05D_DIR = REPO_ROOT / "output" / "task_05d"
TASK_05F_DIR = REPO_ROOT / "output" / "task_05f"
TASK_05G_DIR = REPO_ROOT / "output" / "task_05g"
TASK_05H_DIR = REPO_ROOT / "output" / "task_05h"
TASK_05I_DIR = REPO_ROOT / "output" / "task_05i"
TASK_06_DIR = REPO_ROOT / "output" / "task_06_artifacts"

for p in (
    str(TASK_09_DIR),
    str(TASK_06_DIR),
    str(TASK_05I_DIR),
    str(TASK_05H_DIR),
    str(TASK_05G_DIR),
    str(TASK_05F_DIR),
    str(TASK_05D_DIR),
    str(TASK_05C_DIR),
    str(TASK_05_METHODS_DIR),
):
    if p not in sys.path:
        sys.path.insert(0, p)

import dataset_adapters as da
from artifact_detector_suite import DemonstrationQualityScorer
from artifact_intervention import (
    CausalNotchBandpassFilter,
    CausalSpatialChannelRepairer,
    annotate_recording,
    apply_closed_loop_triage,
)
from controlled_artifact_injector import (
    ARTIFACT_TYPES,
    SEVERITY_TIERS,
    inject_envelope_feature_artifacts,
    inject_single_window_artifact,
)
from hyser_data import load_hyser_dev_dataset

PERMITTED_INSPECTOR_DATASETS: dict[str, dict[str, Any]] = {
    "ForceBand": {
        "label": "ForceBand (8-ch 1000 Hz, Permitted Train Block 3)",
        "fs": 1000.0,
        "mode": "waveform",
        "units": "native_emg_units",
    },
    "NinaPro_DB5": {
        "label": "NinaPro DB5 (16-ch 200 Hz, Permitted Train S1 Reps 5-6)",
        "fs": 200.0,
        "mode": "waveform",
        "units": "native_emg_units",
    },
    "emg2pose": {
        "label": "emg2pose (16-ch 2000 Hz, Permitted Train Clip)",
        "fs": 2000.0,
        "mode": "waveform",
        "units": "native_emg_units",
    },
    "putEMG": {
        "label": "putEMG (24-ch 5120 Hz, Permitted Train P03)",
        "fs": 5120.0,
        "mode": "waveform",
        "units": "native_emg_units",
    },
    "HySER_Dev_17_18": {
        "label": "HySER 2.0.0 Dev (64-ch MAV Envelope, Permitted Subjects 17-18 Only)",
        "fs": 10.0,
        "mode": "envelope",
        "units": "envelope_mav",
    },
}


def _generate_synthetic_demo_bundle(dataset_key: str) -> tuple[np.ndarray, np.ndarray]:
    """Generate deterministic, physically grounded synthetic sEMG demo signals when
    local third-party raw dataset archives are absent (e.g., on a clean public GitHub clone).

    Preserves exact sampling rate, channel count, spatial synergy correlation, and
    physiological 25-350 Hz bandlimited sEMG burst envelope dynamics.
    """
    specs: dict[str, tuple[int, int, int, float, str]] = {
        "ForceBand": (48, 250, 8, 1000.0, "waveform"),
        "NinaPro_DB5": (48, 100, 16, 200.0, "waveform"),
        "emg2pose": (48, 400, 16, 2000.0, "waveform"),
        "putEMG": (36, 512, 24, 5120.0, "waveform"),
        "HySER_Dev_17_18": (120, 1, 64, 10.0, "envelope"),
    }
    n_tot, T, C, fs, mode = specs[dataset_key]
    seed_map = {k: 900 + i * 17 for i, k in enumerate(specs.keys())}
    rng = np.random.default_rng(seed_map[dataset_key])

    if mode == "envelope":
        # Spatially correlated non-negative HD-EMG MAV envelopes (4 latent synergies)
        W_syn = np.abs(rng.normal(0.4, 0.25, size=(4, C))) + 0.05
        H = np.abs(rng.normal(0.0, 0.08, size=(n_tot, 4))) + 0.01
        X = H @ W_syn + rng.uniform(0.002, 0.015, size=(n_tot, C))
        n_tr = int(0.75 * n_tot)
        return X[:n_tr].astype(np.float64), X[n_tr:].astype(np.float64)

    nyq = 0.5 * fs
    lo = min(22.0, 0.22 * nyq)
    hi = min(350.0, 0.85 * nyq)
    sos = signal.butter(4, [lo, hi], btype="bandpass", fs=fs, output="sos")
    # Shared muscle-synergy mixing matrix for realistic inter-channel spatial correlation
    mix = rng.normal(0.0, 0.45, size=(max(3, C // 2), C))
    t_norm = np.linspace(0.0, 1.0, T)
    wins = []
    for wi in range(n_tot):
        # Smooth physiological contraction burst envelope modulated across channels
        center = float(rng.uniform(0.25, 0.75))
        width = float(rng.uniform(0.18, 0.35))
        burst = 0.35 + 1.25 * np.exp(-0.5 * ((t_norm - center) / width) ** 2)
        lat = rng.normal(0.0, 1.0, size=(T, mix.shape[0]))
        raw = (lat @ mix) + 0.35 * rng.normal(0.0, 1.0, size=(T, C))
        emg_w = signal.sosfilt(sos, raw, axis=0) * burst[:, None]
        wins.append(emg_w)
    X = np.stack(wins, axis=0).astype(np.float64)
    n_tr = int(0.75 * n_tot)
    return X[:n_tr], X[n_tr:]


@lru_cache(maxsize=12)
def _load_and_fit_dataset_bundle(dataset_key: str, force_demo: bool = False) -> dict[str, Any]:
    """Lazily load permitted train/eval slices (or deterministic synthetic demo fallback when
    local third-party archives are absent) and fit train-only Task 06 scorer & repairers.
    """
    if dataset_key not in PERMITTED_INSPECTOR_DATASETS:
        raise ValueError(f"Unsupported or non-permitted dataset_key={dataset_key!r}")

    samples = TASK_05_METHODS_DIR / "reader_samples"
    more = samples / "more"
    meta = PERMITTED_INSPECTOR_DATASETS[dataset_key]
    fs = float(meta["fs"])
    data_source = "local_permitted_recording"

    try:
        if force_demo:
            raise FileNotFoundError("EMG_APP_FORCE_DEMO_MODE=1")

        if dataset_key == "ForceBand":
            fb_path = samples / "forceband_train.hdf5"
            if not fb_path.is_file():
                raise FileNotFoundError(fb_path)
            with h5py.File(fb_path, "r") as f:
                g = f["forceband/timeseries"]
                emg = np.asarray(g["emg"][:], dtype=np.float64)
                val = np.asarray(g["valid"][:], dtype=bool)
            wins = [emg[i * 250 : (i + 1) * 250] for i in range(min(360, len(emg) // 250)) if val[i * 250 : (i + 1) * 250].all()]
            X = np.stack(wins, axis=0)
            n_tr = int(0.75 * len(X))
            X_tr, X_ev = X[:n_tr], X[n_tr:]

        elif dataset_key == "NinaPro_DB5":
            db5_path = more / "ninapro_db5.zip"
            if not db5_path.is_file():
                raise FileNotFoundError(db5_path)
            with zipfile.ZipFile(db5_path) as zf:
                with zf.open("s1/S1_E1_A1.mat") as f:
                    d = loadmat(f, variable_names=["emg", "restimulus", "rerepetition"])
            emg = np.asarray(d["emg"], dtype=np.float64)
            stim = np.asarray(d["restimulus"], dtype=int).ravel()
            rep = np.asarray(d["rerepetition"], dtype=int).ravel()
            tr_l, ev_l = [], []
            for idx in range(0, len(emg) - 100, 100):
                if stim[idx] > 0 and np.isfinite(emg[idx : idx + 100]).all():
                    if rep[idx] in (1, 2, 3, 4) and len(tr_l) < 160:
                        tr_l.append(emg[idx : idx + 100])
                    elif rep[idx] in (5, 6) and len(ev_l) < 60:
                        ev_l.append(emg[idx : idx + 100])
            X_tr, X_ev = np.stack(tr_l, axis=0), np.stack(ev_l, axis=0)

        elif dataset_key == "emg2pose":
            e2p_path = samples / "emg2pose.hdf5"
            if not e2p_path.is_file():
                raise FileNotFoundError(e2p_path)
            with h5py.File(e2p_path, "r") as f:
                ts = f["emg2pose/timeseries"]
                emg = np.asarray(ts["emg"][:40000], dtype=np.float64)
            W = len(emg) // 400
            X = emg[: W * 400].reshape(W, 400, emg.shape[1])
            X_tr, X_ev = X[: int(0.75 * W)], X[int(0.75 * W) :]

        elif dataset_key == "putEMG":
            put_path = samples / "putemg.hdf5"
            if not put_path.is_file():
                raise FileNotFoundError(put_path)
            put = da.read_putemg(put_path, "p03", "p03", participant="03", start=0, count=20480, include_target=False)
            emg = np.asarray(put["signal"], dtype=np.float64)
            X = emg[: 36 * 512].reshape(36, 512, 24)
            X_tr, X_ev = X[:27], X[27:]

        else:  # HySER_Dev_17_18 — strictly permitted train (01-08) & validation (17-18) ONLY
            hyser = load_hyser_dev_dataset(splits=("train", "validation"), verify_hashes=True)
            h_meta = hyser["meta"]
            ch_sel = np.arange(0, 256, 4)
            X_tr = np.asarray(hyser["X"][(h_meta["split"] == "train").to_numpy()][::8, ch_sel], dtype=np.float64)
            X_ev = np.asarray(hyser["X"][(h_meta["split"] == "validation").to_numpy()][::8, ch_sel], dtype=np.float64)
    except (FileNotFoundError, OSError):
        X_tr, X_ev = _generate_synthetic_demo_bundle(dataset_key)
        data_source = "synthetic_demo_fallback"

    is_wave = meta["mode"] == "waveform"
    scorer = DemonstrationQualityScorer(
        fs=fs if is_wave else None,
        mains_freq_hz=50.0,
        enable_d7=is_wave and X_tr.shape[-1] <= 16,
        enable_l4=True,
        enable_l6=False,
        l4_epochs=6,
        seed=42,
    ).fit(X_tr)

    flt = CausalNotchBandpassFilter(fs=fs, mains_freq_hz=50.0) if is_wave else None
    rep = CausalSpatialChannelRepairer().fit(X_tr)

    return {
        "dataset_key": dataset_key,
        "data_source": data_source,
        "meta": meta,
        "X_ev": X_ev,
        "tr_stds": np.maximum(np.std(X_tr, axis=(0, 1) if is_wave else 0), 1e-6),
        "tr_means": np.mean(X_tr, axis=(0, 1) if is_wave else 0),
        "tr_rails": np.quantile(np.abs(X_tr), 0.995, axis=(0, 1)) if is_wave else None,
        "scorer": scorer,
        "flt": flt,
        "rep": rep,
    }


def _compute_psd_payload(win_2d: np.ndarray, fs: float, max_ch: int = 4) -> dict[str, Any]:
    """Compute Welch PSD averaged across displayed channels for interactive frequency plot."""
    nperseg = max(16, min(128, len(win_2d)))
    freqs, psd = signal.welch(win_2d[:, :max_ch], fs=fs, nperseg=nperseg, axis=0)
    mean_psd_db = 10.0 * np.log10(np.maximum(np.mean(psd, axis=1), 1e-12))
    return {
        "freqs_hz": [round(float(f), 2) for f in freqs],
        "psd_db": [round(float(v), 3) for v in mean_psd_db],
    }


def run_live_inspection(
    dataset_key: str = "ForceBand",
    window_idx: int = 0,
    artifact_type: str = "none",
    severity_tier: str = "moderate",
    seed: int = 42,
    max_display_channels: int = 4,
) -> dict[str, Any]:
    """Execute live causal artifact injection, multi-signal quality scoring, and repair."""
    t0 = time.perf_counter()
    force_demo = os.environ.get("EMG_APP_FORCE_DEMO_MODE", "0") == "1"
    bundle = _load_and_fit_dataset_bundle(dataset_key, force_demo=force_demo)
    meta = bundle["meta"]
    X_ev = bundle["X_ev"]
    scorer: DemonstrationQualityScorer = bundle["scorer"]
    is_wave = meta["mode"] == "waveform"
    fs = float(meta["fs"])

    w_idx = max(0, min(len(X_ev) - 1, int(window_idx)))
    a_type = str(artifact_type)
    sev = str(severity_tier) if str(severity_tier) in SEVERITY_TIERS else "moderate"
    rng = np.random.default_rng(int(seed))

    if is_wave:
        clean_w = X_ev[w_idx].copy()  # (T, C)
        if a_type in ARTIFACT_TYPES:
            cor_w, _, mask_tc, ev = inject_single_window_artifact(
                clean_window=clean_w,
                fs=fs,
                artifact_type=a_type,
                severity_tier=sev,
                rng=rng,
                channel_stds=bundle["tr_stds"],
                channel_rail_limits=bundle["tr_rails"],
                mains_freq_hz=50.0,
                event_id=0,
                window_idx=w_idx,
            )
            ev_dict = ev.to_dict()
            ann_src = "controlled_synthetic_gt"
        else:
            cor_w = clean_w.copy()
            ev_dict = {"artifact_type": "none", "severity_tier": "none", "snr_db": 120.0, "affected_channels": []}
            ann_src = "natural_unverified_candidate"

        ass_clean = scorer.assess(clean_w[None, :, :])
        ass_cor = scorer.assess(cor_w[None, :, :])
        cl = apply_closed_loop_triage(
            cor_w[None, :, :], ass_cor, notch_bp_filter=bundle["flt"], spatial_repairer=bundle["rep"]
        )
        rep_w = cl["X_repaired"][0].copy()
        if "A_NOTCH_BP" in cl["actions_applied"][0]:
            # Restore AC baseline after causal t=0 initial-state subtraction (eliminates -A*sin(phi0) DC offset)
            rep_w = rep_w - np.mean(rep_w, axis=0, keepdims=True) + np.mean(cor_w, axis=0, keepdims=True)
        ass_rep = scorer.assess(rep_w[None, :, :])

        # Measure raw vs repaired RMSE relative to clean waveform
        rmse_cor = float(np.sqrt(np.mean((cor_w - clean_w) ** 2)))
        rmse_rep = float(np.sqrt(np.mean((rep_w - clean_w) ** 2)))
        rmse_red_pct = (100.0 * (rmse_cor - rmse_rep) / rmse_cor) if rmse_cor > 1e-9 else 0.0

        n_disp = min(int(max_display_channels), clean_w.shape[1])
        T = clean_w.shape[0]
        # Downsample display trace to <= 256 points if high sample rate (keeps JSON snappy)
        step = max(1, T // 256)
        t_axis = [round(float(i) / fs, 4) for i in range(0, T, step)]

        traces = []
        for ch in range(n_disp):
            traces.append(
                {
                    "channel": ch,
                    "clean": [round(float(v), 5) for v in clean_w[::step, ch]],
                    "corrupted": [round(float(v), 5) for v in cor_w[::step, ch]],
                    "repaired": [round(float(v), 5) for v in rep_w[::step, ch]],
                }
            )

        psd_payload = {
            "clean": _compute_psd_payload(clean_w, fs, n_disp),
            "corrupted": _compute_psd_payload(cor_w, fs, n_disp),
            "repaired": _compute_psd_payload(rep_w, fs, n_disp),
        }
        ann_rec = annotate_recording(
            ass_cor,
            recording_id=f"{dataset_key}_win{w_idx}",
            dataset_id=dataset_key,
            fs=fs,
            window_samples=T,
            annotation_source=ann_src,
            ground_truth_types=[a_type if a_type in ARTIFACT_TYPES else "clean"],
            ground_truth_severities=[sev if a_type in ARTIFACT_TYPES else "none"],
        )[0]
    else:
        # HySER 2.0.0 Dev envelope window (64 channels)
        clean_v = X_ev[w_idx : w_idx + 1].copy()
        if a_type in ARTIFACT_TYPES:
            cor_v, _, _, _, evs = inject_envelope_feature_artifacts(
                clean_v,
                corruption_fraction=1.0,
                artifact_types=(a_type,),
                severity_tiers=(sev,),
                seed=int(seed),
                train_feature_stds=bundle["tr_stds"],
                train_feature_means=bundle["tr_means"],
            )
            ev_dict = evs[0].to_dict()
            ann_src = "controlled_synthetic_gt"
        else:
            cor_v = clean_v.copy()
            ev_dict = {"artifact_type": "none", "severity_tier": "none", "snr_db": 120.0, "affected_channels": []}
            ann_src = "natural_unverified_candidate"

        ass_clean = scorer.assess(clean_v)
        ass_cor = scorer.assess(cor_v)
        cl = apply_closed_loop_triage(cor_v, ass_cor, notch_bp_filter=None, spatial_repairer=bundle["rep"])
        rep_v = cl["X_repaired"]
        ass_rep = scorer.assess(rep_v)

        rmse_cor = float(np.sqrt(np.mean((cor_v - clean_v) ** 2)))
        rmse_rep = float(np.sqrt(np.mean((rep_v - clean_v) ** 2)))
        rmse_red_pct = (100.0 * (rmse_cor - rmse_rep) / rmse_cor) if rmse_cor > 1e-9 else 0.0

        t_axis = [float(i) for i in range(clean_v.shape[1])]
        traces = [
            {
                "channel": 0,
                "clean": [round(float(v), 5) for v in clean_v[0]],
                "corrupted": [round(float(v), 5) for v in cor_v[0]],
                "repaired": [round(float(v), 5) for v in rep_v[0]],
            }
        ]
        psd_payload = None
        ann_rec = annotate_recording(
            ass_cor,
            recording_id=f"{dataset_key}_win{w_idx}",
            dataset_id=dataset_key,
            fs=fs,
            window_samples=1,
            annotation_source=ann_src,
            ground_truth_types=[a_type if a_type in ARTIFACT_TYPES else "clean"],
            ground_truth_severities=[sev if a_type in ARTIFACT_TYPES else "none"],
        )[0]

    return {
        "dataset_key": dataset_key,
        "data_source": bundle["data_source"],
        "dataset_label": meta["label"],
        "mode": meta["mode"],
        "fs": fs,
        "n_eval_windows": int(len(X_ev)),
        "window_idx": w_idx,
        "injection": ev_dict,
        "clean_quality_score": round(float(ass_clean.quality_score[0]), 4),
        "corrupted_quality_score": round(float(ass_cor.quality_score[0]), 4),
        "repaired_quality_score": round(float(ass_rep.quality_score[0]), 4),
        "triage_action": ass_cor.triage_actions[0],
        "intervention_applied": cl["actions_applied"][0],
        "dominant_failure_mode": ass_cor.dominant_failure_modes[0],
        "affected_channels": ass_cor.affected_channels[0],
        "component_scores": {k: round(float(v[0]), 4) for k, v in sorted(ass_cor.component_scores.items())},
        "rmse_corrupted": round(rmse_cor, 5),
        "rmse_repaired": round(rmse_rep, 5),
        "rmse_reduction_pct": round(rmse_red_pct, 2),
        "time_axis": t_axis,
        "traces": traces,
        "psd": psd_payload,
        "annotation_record": ann_rec,
        "total_latency_ms": round((time.perf_counter() - t0) * 1000.0, 2),
    }
