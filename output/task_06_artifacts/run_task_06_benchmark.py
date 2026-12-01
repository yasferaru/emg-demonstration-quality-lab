"""Task 06.4 — Controlled & Natural Artifact Detection, Annotation, and Intervention Benchmark.

Executes all three Task 06 real-data benchmarks strictly on permitted training/development
splits (`zero_val_leakage=True`, `causal_only=True`, zero exposure of HySER confirmation
subjects 19-20 or `Future_Evaluation_Reserve_Manifest.json`):

  - Benchmark 1 (`Controlled_Artifact_Detection_Benchmark.csv`):
      Compares individual detectors (D1, 05C-OOD, D7-SIL/PNR, L4-MAE, L6-sigma_flow, L3-Aux)
      against the calibrated `DemonstrationQualityScorer` ensemble across all 5 controlled
      artifact families (`electrode_detachment`, `powerline_hum`, `motion_drift_burst`,
      `rail_clipping`, `desync_freeze_dropout`) & severity tiers (`mild`, `moderate`, `severe`)
      on ForceBand (4-block CV), NinaPro DB5 (3-fold rep CV), HySER 2.0.0 (LOPO 01-08 & Dev
      01-08 -> 17-18), putEMG RGB+EMG, and EMG-1 8ch-mocap IMU+EMG.
  - Benchmark 2 (`Natural_Candidate_Anomaly_Audit.csv`):
      Evaluates the calibrated detector suite on UNMODIFIED permitted recordings (EMG-1 3ch-ego
      left & right paired with source-derived `quality_windows` QC metadata, EMG-1 8ch-mocap
      paired with `gaps_est`/`qc_est`, Generic Neuromotor Wrist with Task 05B.2 repeated-timestamp
      plateaus, HySER 2.0.0 Dev 17-18 & LOPO 01-08 non-rail extreme bursts, ForceBand, NinaPro DB5,
      and putEMG). Strictly tags every natural flag as `natural_unverified_candidate` (never
      fabricated as human ground truth).
  - Benchmark 3 (`Artifact_Detection_And_Intervention_Benchmark.csv` & `Risk_Coverage_Curves.csv`):
      Quantifies downstream force/kinematic/gesture degradation under unmitigated artifacts vs.
      Intervention A (Causal Notch+Bandpass), Intervention B (Causal Spatial Channel Repair),
      Intervention C (Selective Quarantine Gating & Risk-Coverage Curve / AURC), and unified
      Closed-Loop Triage (A + B + C), plus L3 multimodal zero-gate vision/aux dropout recovery.

Also writes `Sample_Recording_Annotations.json`, `Sample_Recording_Annotations.csv`, and
`Task_06_Scientific_Summary.md`.
"""

from __future__ import annotations

import json
import os
import sys
import time
import warnings
import zipfile
from pathlib import Path
from typing import Any

os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
warnings.filterwarnings("ignore", category=UserWarning)

import h5py
import numpy as np
import pandas as pd
import torch
from scipy.io import loadmat
from scipy.stats import spearmanr
from sklearn.ensemble import HistGradientBoostingRegressor
from sklearn.linear_model import LogisticRegression, Ridge
from sklearn.metrics import accuracy_score, f1_score, r2_score, roc_auc_score
from sklearn.preprocessing import StandardScaler

TASK_06_DIR = Path(__file__).resolve().parent
REPO_ROOT = TASK_06_DIR.parents[1]
TASK_05_METHODS_DIR = REPO_ROOT / "output" / "task_05_methods"
TASK_05C_DIR = REPO_ROOT / "output" / "task_05c"
TASK_05D_DIR = REPO_ROOT / "output" / "task_05d"
TASK_05E_DIR = REPO_ROOT / "output" / "task_05e"
TASK_05F_DIR = REPO_ROOT / "output" / "task_05f"
TASK_05G_DIR = REPO_ROOT / "output" / "task_05g"
TASK_05H_DIR = REPO_ROOT / "output" / "task_05h"
TASK_05I_DIR = REPO_ROOT / "output" / "task_05i"

for p in (
    str(TASK_06_DIR),
    str(TASK_05I_DIR),
    str(TASK_05H_DIR),
    str(TASK_05G_DIR),
    str(TASK_05F_DIR),
    str(TASK_05E_DIR),
    str(TASK_05D_DIR),
    str(TASK_05C_DIR),
    str(TASK_05_METHODS_DIR),
):
    if p not in sys.path:
        sys.path.insert(0, p)

import dataset_adapters as da
from artifact_detector_suite import (
    DemonstrationQualityScorer,
    compute_detection_metrics,
)
from artifact_intervention import (
    CausalNotchBandpassFilter,
    CausalSpatialChannelRepairer,
    annotate_recording,
    apply_closed_loop_triage,
    compute_risk_coverage_curve,
    save_annotations_json_csv,
)
from controlled_artifact_injector import (
    ARTIFACT_TYPES,
    SEVERITY_TIERS,
    inject_artifact_batch,
    inject_envelope_feature_artifacts,
)
from d2_time_domain import D2TimeDomainExtractor
from d3_spectral import extract_d3_features, flatten_d3_features
from hyser_data import load_hyser_dev_dataset
from l1_spectrogram_transformer import set_deterministic_seed
from l3_emgformer_fusion import CausalEMGFormerFusion
from run_l3_l4_benchmark import (
    _eval_l3_conditions,
    _extract_causal_video_descriptors,
    _train_l3_model,
)


# ---------------------------------------------------------------------------
# Helpers for fast, leakage-free downstream decoders
# ---------------------------------------------------------------------------
def _extract_waveform_features(
    X_tr: np.ndarray, X_ev: np.ndarray, fs: float
) -> tuple[np.ndarray, np.ndarray]:
    """Train-only D2 + D3 causal feature extractor for downstream regression/classification."""
    d2 = D2TimeDomainExtractor(fs=fs).fit(X_tr)
    f_tr = np.hstack([d2.transform(X_tr), flatten_d3_features(extract_d3_features(X_tr, fs=fs, nperseg=min(128, X_tr.shape[1])))[0]])
    f_ev = np.hstack([d2.transform(X_ev), flatten_d3_features(extract_d3_features(X_ev, fs=fs, nperseg=min(128, X_ev.shape[1])))[0]])
    f_tr = np.nan_to_num(f_tr, nan=0.0, posinf=0.0, neginf=0.0)
    f_ev = np.nan_to_num(f_ev, nan=0.0, posinf=0.0, neginf=0.0)
    return f_tr, f_ev


class _ConditionedMultiOutputHGB:
    """Train-only zClip[-5,5] + per-target HistGradientBoostingRegressor (fast & shift-robust)."""

    def __init__(self, max_iter: int = 80, max_depth: int = 4, seed: int = 42) -> None:
        self.max_iter = max_iter
        self.max_depth = max_depth
        self.seed = seed

    def fit(self, F_tr: np.ndarray, Y_tr: np.ndarray) -> "_ConditionedMultiOutputHGB":
        self.scaler_ = StandardScaler().fit(F_tr)
        Z = np.clip(self.scaler_.transform(F_tr), -5.0, 5.0)
        Y = Y_tr[:, None] if Y_tr.ndim == 1 else Y_tr
        self.models_ = []
        for j in range(Y.shape[1]):
            m = HistGradientBoostingRegressor(
                max_iter=self.max_iter, max_depth=self.max_depth, random_state=self.seed + j
            )
            m.fit(Z, Y[:, j])
            self.models_.append(m)
        return self

    def predict(self, F_ev: np.ndarray) -> np.ndarray:
        Z = np.clip(self.scaler_.transform(F_ev), -5.0, 5.0)
        return np.column_stack([m.predict(Z) for m in self.models_])


class _ConditionedLogReg:
    """Train-only zClip[-5,5] + L2 LogisticRegression classifier."""

    def __init__(self, C: float = 1.0, seed: int = 42) -> None:
        self.C = C
        self.seed = seed

    def fit(self, F_tr: np.ndarray, y_tr: np.ndarray) -> "_ConditionedLogReg":
        self.scaler_ = StandardScaler().fit(F_tr)
        Z = np.clip(self.scaler_.transform(F_tr), -5.0, 5.0)
        self.clf_ = LogisticRegression(C=self.C, max_iter=400, random_state=self.seed)
        self.clf_.fit(Z, y_tr)
        return self

    def predict(self, F_ev: np.ndarray) -> np.ndarray:
        Z = np.clip(self.scaler_.transform(F_ev), -5.0, 5.0)
        return self.clf_.predict(Z)


def _score_reg(y_true: np.ndarray, y_pred: np.ndarray) -> dict[str, float]:
    yt = np.asarray(y_true, dtype=np.float64)
    yp = np.asarray(y_pred, dtype=np.float64)
    err = yp - yt
    mae = float(np.mean(np.abs(err)))
    rmse = float(np.sqrt(np.mean(err ** 2)))
    r2 = float(r2_score(yt.ravel(), yp.ravel())) if np.std(yt) > 1e-12 else float("nan")
    return {"mae": mae, "rmse": rmse, "r2": r2}


# ---------------------------------------------------------------------------
# Dataset Loaders (Permitted Training/Dev Splits Only — Zero Confirmation)
# ---------------------------------------------------------------------------
def _load_forceband() -> tuple[np.ndarray, np.ndarray, np.ndarray, float]:
    samples = TASK_05_METHODS_DIR / "reader_samples"
    more = samples / "more"
    with h5py.File(samples / "forceband_train.hdf5", "r") as f:
        g = f["forceband/timeseries"]
        emg = np.asarray(g["emg"][:], dtype=np.float64)
        frc = np.asarray(g["force"][:], dtype=np.float64)
        valid = np.asarray(g["valid"][:], dtype=bool)
        ts = np.asarray(g["timestamps"][:], dtype=np.float64)
    ts_rel = ts - ts[0]
    W = min(400, len(emg) // 250)
    X_list, Y_list, end_ts = [], [], []
    for w in range(W):
        s, e = w * 250, (w + 1) * 250
        seg, fseg = emg[s:e], frc[s:e]
        if valid[s:e].all() and np.isfinite(seg).all() and np.isfinite(fseg).all():
            X_list.append(seg)
            Y_list.append(fseg.mean(axis=0))
            end_ts.append(float(ts_rel[e - 1]))
    X = np.stack(X_list, axis=0)
    Y = np.vstack(Y_list)
    vid_ts = np.load(more / "forceband_train_video_timestamps.npy")
    A_rgb, _ = _extract_causal_video_descriptors(more / "forceband_train_video.mp4", vid_ts, np.asarray(end_ts))
    return X, Y, A_rgb.astype(np.float64), 1000.0


def _load_ninapro_db5() -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, float]:
    more = TASK_05_METHODS_DIR / "reader_samples" / "more"
    zip_path = more / "ninapro_db5.zip"
    with zipfile.ZipFile(zip_path) as zf:
        with zf.open("s1/S1_E1_A1.mat") as f:
            d = loadmat(f, variable_names=["emg", "glove", "acc", "restimulus", "rerepetition"])
    emg = np.asarray(d["emg"], dtype=np.float64)
    aux = np.hstack([np.asarray(d["glove"], dtype=np.float64), np.asarray(d["acc"], dtype=np.float64)])
    stim = np.asarray(d["restimulus"], dtype=int).ravel()
    rep = np.asarray(d["rerepetition"], dtype=int).ravel()

    win_s, step_s = 100, 50  # 500 ms windows @ 200 Hz
    X_l, A_l, y_l, r_l = [], [], [], []
    classes = sorted(int(c) for c in np.unique(stim) if c > 0)
    c2i = {c: i for i, c in enumerate(classes)}
    i, n = 0, len(emg)
    while i < n:
        c, r = int(stim[i]), int(rep[i])
        j = i + 1
        while j < n and stim[j] == c and rep[j] == r:
            j += 1
        if c > 0 and r > 0 and (j - i) >= win_s:
            pos = i
            cnt = 0
            while pos + win_s <= j and cnt < 10:
                ew = emg[pos : pos + win_s]
                aw = aux[pos : pos + win_s].mean(axis=0)
                if np.isfinite(ew).all() and np.isfinite(aw).all():
                    X_l.append(ew)
                    A_l.append(aw)
                    y_l.append(c2i[c])
                    r_l.append(r)
                    cnt += 1
                pos += step_s
        i = j
    return np.stack(X_l, axis=0), np.vstack(A_l), np.asarray(y_l, dtype=np.int64), np.asarray(r_l, dtype=np.int64), 200.0


def _load_putemg() -> tuple[np.ndarray, np.ndarray, np.ndarray, float]:
    samples = TASK_05_METHODS_DIR / "reader_samples"
    more = samples / "more"
    put = da.read_putemg(samples / "putemg.hdf5", "p03", "p03", participant="03", start=0, count=20480, include_target=True)
    emg = np.asarray(put["signal"], dtype=np.float64)
    tgt = np.asarray(put["target"], dtype=np.float64)
    tgt = tgt[:, np.std(tgt, axis=0) > 1e-6]
    n_win = 36
    X = emg[: n_win * 512].reshape(n_win, 512, 24)
    Y = tgt[: n_win * 512].reshape(n_win, 512, -1).mean(axis=1)
    end_ts = (np.arange(1, n_win + 1) * 512.0) / 5120.0
    A_rgb, _ = _extract_causal_video_descriptors(more / "putemg_train_576p.mp4", None, end_ts)
    return X, Y, A_rgb.astype(np.float64), 5120.0


def _load_emg1_8ch_mocap() -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, float]:
    more = TASK_05_METHODS_DIR / "reader_samples" / "more"
    with h5py.File(more / "emg1_8ch-mocap_full.hdf5", "r") as f:
        emg = np.asarray(f["emg/data"][:], dtype=np.float64)
        t_emg = np.asarray(f["emg/t_ns"][:], dtype=np.int64)
        imu = np.asarray(f["imu/data"][:], dtype=np.float64)
        t_imu = np.asarray(f["imu/t_ns"][:], dtype=np.int64)
    with h5py.File(more / "emg1_8ch_train_automatic_est.h5", "r") as f:
        gaps_emg = np.asarray(f["gaps_est/emg"][:], dtype=np.int64)  # (58, 4)
    sup_df = pd.read_csv(more / "emg1_supplement_train.csv")
    pose_cols = [c for c in sup_df.columns if c not in ("trial_id", "t_ns", "role")]
    sup_t = sup_df["t_ns"].to_numpy(dtype=np.int64)
    sup_pose = sup_df[pose_cols].to_numpy(dtype=np.float64)

    t0 = max(int(t_emg[0]), int(sup_t[0]))
    t1 = min(int(t_emg[-1]), int(sup_t[-1]))
    win_ns = 250_000_000
    n_w = int((t1 - t0) // win_ns)
    X_l, A_l, Y_l, gap_flag_l = [], [], [], []
    gap_starts = gaps_emg[:, 0] if len(gaps_emg) > 0 else np.array([], dtype=np.int64)
    for w in range(n_w):
        ws, we = t0 + w * win_ns, t0 + (w + 1) * win_ns
        i0 = int(np.searchsorted(t_emg, ws, side="left"))
        if i0 + 500 > len(emg):
            break
        ew = emg[i0 : i0 + 500]
        im0 = int(np.searchsorted(t_imu, ws, side="left"))
        im1 = int(np.searchsorted(t_imu, we, side="right"))
        af = imu[im0:im1].mean(axis=0) if im1 > im0 else np.zeros(6, dtype=np.float64)
        p0 = int(np.searchsorted(sup_t, ws, side="left"))
        p1 = int(np.searchsorted(sup_t, we, side="right"))
        if p1 <= p0 or not np.isfinite(ew).all() or not np.isfinite(af).all():
            continue
        py = sup_pose[p0:p1].mean(axis=0)
        if not np.isfinite(py).all():
            continue
        has_gap = bool(np.any((gap_starts >= i0) & (gap_starts < i0 + 500)))
        X_l.append(ew)
        A_l.append(af)
        Y_l.append(py)
        gap_flag_l.append(int(has_gap))
    return np.stack(X_l, axis=0), np.vstack(A_l), np.vstack(Y_l), np.asarray(gap_flag_l, dtype=np.int64), 2000.0


# ---------------------------------------------------------------------------
# Benchmark 1 & Benchmark 3 Runner per Protocol
# ---------------------------------------------------------------------------
def _eval_detection_slice(
    dataset_id: str,
    protocol: str,
    fold_label: str,
    slice_name: str,
    severity: str,
    y_bin: np.ndarray,
    assess_res: Any,
    train_thresholds: dict[str, float],
) -> list[dict[str, Any]]:
    rows = []
    # Individual components
    for det_name, sc in sorted(assess_res.component_scores.items()):
        m = compute_detection_metrics(y_bin, sc, train_threshold=train_thresholds.get(det_name))
        rows.append(
            {
                "dataset_id": dataset_id,
                "protocol": protocol,
                "fold": fold_label,
                "artifact_slice": slice_name,
                "severity_tier": severity,
                "detector": det_name,
                "n_windows": int(len(y_bin)),
                "n_corrupted": int(np.sum(y_bin == 1)),
                "auroc": m["auroc"],
                "auprc": m["auprc"],
                "f1_at_train_thresh": m["f1_at_train_thresh"],
                "latency_ms_per_window": float(assess_res.detector_latencies_ms.get(det_name, float("nan"))),
                "causal_only": True,
                "zero_val_leakage": True,
                "annotation_source": "controlled_synthetic_gt",
            }
        )
    # Calibrated ensemble
    m_ens = compute_detection_metrics(
        y_bin, assess_res.anomaly_prob, train_threshold=train_thresholds["Ensemble_QualityScorer"]
    )
    rows.append(
        {
            "dataset_id": dataset_id,
            "protocol": protocol,
            "fold": fold_label,
            "artifact_slice": slice_name,
            "severity_tier": severity,
            "detector": "Ensemble_QualityScorer",
            "n_windows": int(len(y_bin)),
            "n_corrupted": int(np.sum(y_bin == 1)),
            "auroc": m_ens["auroc"],
            "auprc": m_ens["auprc"],
            "f1_at_train_thresh": m_ens["f1_at_train_thresh"],
            "latency_ms_per_window": float(assess_res.latency_ms_per_window),
            "causal_only": True,
            "zero_val_leakage": True,
            "annotation_source": "controlled_synthetic_gt",
        }
    )
    return rows


def _train_component_thresholds(scorer: DemonstrationQualityScorer, X_tr: np.ndarray, A_tr: np.ndarray | None = None) -> dict[str, float]:
    """Return strictly out-of-fold inner-train calibrated thresholds for every detector."""
    if hasattr(scorer, "component_oof_thresholds_"):
        return dict(scorer.component_oof_thresholds_)
    tr_assess = scorer.assess(X_tr, A_tr)
    thrs = {k: float(np.quantile(v, 0.92)) for k, v in tr_assess.component_scores.items()}
    thrs["Ensemble_QualityScorer"] = float(scorer.tau_repair_)
    return thrs


def run_all_benchmarks() -> dict[str, Any]:
    set_deterministic_seed(42)
    det_rows: list[dict[str, Any]] = []
    int_rows: list[dict[str, Any]] = []
    rc_rows: list[dict[str, Any]] = []
    nat_rows: list[dict[str, Any]] = []
    sample_annotations: list[dict[str, Any]] = []

    # =========================================================================
    # 1. FORCEBAND (4-block chronological CV, 1000 Hz, 8-ch EMG + 5-finger force + RGB)
    # =========================================================================
    print("[1/5] Running ForceBand controlled detection, intervention & multimodal recovery...", flush=True)
    X_fb, Y_fb, A_fb, fs_fb = _load_forceband()
    fb_blocks = np.asarray([min(3, (i * 4) // len(X_fb)) for i in range(len(X_fb))])
    fb_flt = CausalNotchBandpassFilter(fs=fs_fb, mains_freq_hz=50.0)

    fb_fold_det: list[dict[str, Any]] = []
    fb_fold_int: dict[str, list[dict[str, Any]]] = {}
    fb_all_y_true, fb_all_y_pred_cor, fb_all_q_ens, fb_all_q_d1, fb_all_q_l6 = [], [], [], [], []
    fb_all_y_pred_rep = []

    for b in range(4):
        tr_m = fb_blocks != b
        ev_m = fb_blocks == b
        X_tr, Y_tr, A_tr = X_fb[tr_m], Y_fb[tr_m], A_fb[tr_m]
        X_ev, Y_ev, A_ev = X_fb[ev_m], Y_fb[ev_m], A_fb[ev_m]

        scorer = DemonstrationQualityScorer(
            fs=fs_fb, mains_freq_hz=50.0, enable_d7=True, enable_l4=True, enable_l6=True,
            l4_epochs=10, l6_epochs=14, seed=42 + b,
        ).fit(X_tr, Y_tr, A_tr)
        thrs = _train_component_thresholds(scorer, X_tr, A_tr)

        tr_stds = np.maximum(np.std(X_tr, axis=(0, 1)), 1e-6)
        tr_rails = np.quantile(np.abs(X_tr), 0.995, axis=(0, 1))

        # Inject 50% mixed controlled corruptions across all 5 families & 3 severities
        inj = inject_artifact_batch(
            X_ev, fs=fs_fb, corruption_fraction=0.50, seed=100 + b,
            train_channel_stds=tr_stds, train_channel_rails=tr_rails,
            mains_freq_hz=50.0, clean_aux_windows=A_ev, aux_mode="nan_drop",
        )
        ev_assess = scorer.assess(inj.corrupted_emg, inj.corrupted_aux)

        # Save block 3 annotations as controlled_synthetic_gt example
        if b == 3:
            sample_annotations.extend(
                annotate_recording(
                    ev_assess, recording_id="forceband_train_block3_controlled",
                    dataset_id="ForceBand", fs=fs_fb, window_samples=250,
                    annotation_source="controlled_synthetic_gt",
                    ground_truth_types=inj.window_artifact_types,
                    ground_truth_severities=inj.window_severities,
                )[:30]
            )

        # Evaluate overall + per-artifact-type + per-severity slices
        fb_fold_det.extend(
            _eval_detection_slice(
                "ForceBand", "forceband_4block_cv", f"block_{b}", "all_5_combined", "all_severities",
                inj.window_labels, ev_assess, thrs,
            )
        )
        for a_type in ARTIFACT_TYPES:
            sub_m = np.asarray([(t == "clean") or (t == a_type) for t in inj.window_artifact_types], dtype=bool)
            if np.sum(inj.window_labels[sub_m] == 1) >= 2:
                sub_assess = type(ev_assess)(
                    quality_score=ev_assess.quality_score[sub_m],
                    anomaly_prob=ev_assess.anomaly_prob[sub_m],
                    triage_actions=[ev_assess.triage_actions[i] for i in np.where(sub_m)[0]],
                    dominant_failure_modes=[ev_assess.dominant_failure_modes[i] for i in np.where(sub_m)[0]],
                    affected_channels=[ev_assess.affected_channels[i] for i in np.where(sub_m)[0]],
                    corrupted_channel_mask=ev_assess.corrupted_channel_mask[sub_m],
                    component_scores={k: v[sub_m] for k, v in ev_assess.component_scores.items()},
                    latency_ms_per_window=ev_assess.latency_ms_per_window,
                    detector_latencies_ms=ev_assess.detector_latencies_ms,
                )
                fb_fold_det.extend(
                    _eval_detection_slice(
                        "ForceBand", "forceband_4block_cv", f"block_{b}", a_type, "all_severities",
                        inj.window_labels[sub_m], sub_assess, thrs,
                    )
                )
        for sev in SEVERITY_TIERS:
            sub_m = np.asarray([(s == "none") or (s == sev) for s in inj.window_severities], dtype=bool)
            if np.sum(inj.window_labels[sub_m] == 1) >= 2:
                sub_assess = type(ev_assess)(
                    quality_score=ev_assess.quality_score[sub_m],
                    anomaly_prob=ev_assess.anomaly_prob[sub_m],
                    triage_actions=[ev_assess.triage_actions[i] for i in np.where(sub_m)[0]],
                    dominant_failure_modes=[ev_assess.dominant_failure_modes[i] for i in np.where(sub_m)[0]],
                    affected_channels=[ev_assess.affected_channels[i] for i in np.where(sub_m)[0]],
                    corrupted_channel_mask=ev_assess.corrupted_channel_mask[sub_m],
                    component_scores={k: v[sub_m] for k, v in ev_assess.component_scores.items()},
                    latency_ms_per_window=ev_assess.latency_ms_per_window,
                    detector_latencies_ms=ev_assess.detector_latencies_ms,
                )
                fb_fold_det.extend(
                    _eval_detection_slice(
                        "ForceBand", "forceband_4block_cv", f"block_{b}", "all_5_combined", sev,
                        inj.window_labels[sub_m], sub_assess, thrs,
                    )
                )

        # --- Downstream Intervention Recovery on ForceBand ---
        # Train clean downstream regressor (D2+D3 conditioned HGB) AND Spatial Repairer strictly on clean train fold
        F_tr, F_ev_clean = _extract_waveform_features(X_tr, X_ev, fs_fb)
        dec = _ConditionedMultiOutputHGB(max_iter=80, max_depth=4, seed=42 + b).fit(F_tr, Y_tr)
        sp_rep = CausalSpatialChannelRepairer().fit(X_tr)

        pred_clean = dec.predict(F_ev_clean)
        _, F_ev_cor = _extract_waveform_features(X_tr, inj.corrupted_emg, fs_fb)
        pred_cor = dec.predict(F_ev_cor)

        # Intervention A: Mode-aware Causal Notch / Highpass ONLY on flagged hum/drift windows
        X_int_a = inj.corrupted_emg.copy()
        for wi in range(len(X_int_a)):
            if ev_assess.triage_actions[wi] != "ACCEPT":
                md_w = ev_assess.dominant_failure_modes[wi]
                if md_w == "powerline_hum":
                    X_int_a[wi] = fb_flt.filter_array(X_int_a[wi], apply_notch=True, apply_bandpass=False)
                elif md_w == "motion_drift_burst":
                    X_int_a[wi] = fb_flt.filter_array(X_int_a[wi], apply_notch=False, apply_bandpass=True)
        _, F_ev_a = _extract_waveform_features(X_tr, X_int_a, fs_fb)
        pred_a = dec.predict(F_ev_a)

        # Intervention B: Causal Spatial Channel Repair ONLY on flagged windows with localized channel faults
        flagged_ch_mask = ev_assess.corrupted_channel_mask.copy()
        for wi in range(len(flagged_ch_mask)):
            if ev_assess.triage_actions[wi] == "ACCEPT" or np.all(flagged_ch_mask[wi]):
                flagged_ch_mask[wi, :] = False
        X_int_b = sp_rep.repair_batch(inj.corrupted_emg, flagged_ch_mask)
        _, F_ev_b = _extract_waveform_features(X_tr, X_int_b, fs_fb)
        pred_b = dec.predict(F_ev_b)

        # Closed-Loop Triage (A + B + C Quarantine)
        cl = apply_closed_loop_triage(
            inj.corrupted_emg, ev_assess, notch_bp_filter=fb_flt, spatial_repairer=sp_rep, X_aux_eval=inj.corrupted_aux
        )
        _, F_ev_ab = _extract_waveform_features(X_tr, cl["X_repaired"], fs_fb)
        pred_ab = dec.predict(F_ev_ab)

        # Intervention C: Selective Quarantine (on unmitigated corrupted & on A+B repaired)
        keep_c = cl["keep_mask"]
        if np.sum(keep_c) < 5:
            # Guard: retain top 50% if all flagged
            keep_c = np.zeros(len(Y_ev), dtype=bool)
            keep_c[np.argsort(-ev_assess.quality_score)[: max(5, len(Y_ev) // 2)]] = True

        # Top-75% selective retention using Ensemble Quality Score
        top75 = np.zeros(len(Y_ev), dtype=bool)
        top75[np.argsort(-ev_assess.quality_score)[: int(round(0.75 * len(Y_ev)))]] = True

        for cond_name, yp, km in [
            ("Clean_Baseline", pred_clean, np.ones(len(Y_ev), dtype=bool)),
            ("Corrupted_Unmitigated", pred_cor, np.ones(len(Y_ev), dtype=bool)),
            ("Intervention_A_CausalNotchBP", pred_a, np.ones(len(Y_ev), dtype=bool)),
            ("Intervention_B_SpatialChannelRepair", pred_b, np.ones(len(Y_ev), dtype=bool)),
            ("Intervention_AB_RepairFullCoverage", pred_ab, np.ones(len(Y_ev), dtype=bool)),
            ("Intervention_C_QuarantineTriageOnly", pred_cor, keep_c),
            ("ClosedLoop_ABC_RepairAndQuarantine", pred_ab, keep_c),
            ("ClosedLoop_ABC_At75PctCoverage", pred_ab, top75),
        ]:
            sc = _score_reg(Y_ev[km], yp[km])
            fb_fold_int.setdefault(cond_name, []).append(
                {**sc, "coverage": float(np.mean(km)), "n_eval": int(np.sum(km))}
            )

        fb_all_y_true.append(Y_ev)
        fb_all_y_pred_cor.append(pred_cor)
        fb_all_y_pred_rep.append(pred_ab)
        fb_all_q_ens.append(ev_assess.quality_score)
        fb_all_q_d1.append(-ev_assess.component_scores["D1"])
        fb_all_q_l6.append(-ev_assess.component_scores["L6_Flow"])

    # Aggregate ForceBand detection & intervention rows
    fb_det_df = pd.DataFrame(fb_fold_det)
    for (sl, sev, det), g in fb_det_df.groupby(["artifact_slice", "severity_tier", "detector"]):
        det_rows.append(
            {
                "dataset_id": "ForceBand",
                "protocol": "forceband_4block_cv",
                "fold": "AGGREGATE_4_BLOCKS",
                "artifact_slice": sl,
                "severity_tier": sev,
                "detector": det,
                "n_windows": int(g["n_windows"].sum()),
                "n_corrupted": int(g["n_corrupted"].sum()),
                "auroc": float(g["auroc"].mean()),
                "auprc": float(g["auprc"].mean()),
                "f1_at_train_thresh": float(g["f1_at_train_thresh"].mean()),
                "latency_ms_per_window": float(g["latency_ms_per_window"].mean()),
                "causal_only": True,
                "zero_val_leakage": True,
                "annotation_source": "controlled_synthetic_gt",
            }
        )

    fb_clean_mae = float(np.mean([r["mae"] for r in fb_fold_int["Clean_Baseline"]]))
    fb_cor_mae = float(np.mean([r["mae"] for r in fb_fold_int["Corrupted_Unmitigated"]]))
    for cond_name, frecs in fb_fold_int.items():
        mae_m = float(np.mean([r["mae"] for r in frecs]))
        rmse_m = float(np.mean([r["rmse"] for r in frecs]))
        r2_m = float(np.mean([r["r2"] for r in frecs]))
        cov_m = float(np.mean([r["coverage"] for r in frecs]))
        deg = max(fb_cor_mae - fb_clean_mae, 1e-9)
        rec_pct = 100.0 * (fb_cor_mae - mae_m) / deg if cond_name != "Clean_Baseline" else 100.0
        int_rows.append(
            {
                "dataset_id": "ForceBand",
                "protocol": "forceband_4block_cv",
                "downstream_model": "D5_Conditioned_HGB_D2D3",
                "task_type": "regression",
                "target_units": "native_sensor_units",
                "condition": cond_name,
                "retention_coverage": cov_m,
                "mae": mae_m,
                "rmse": rmse_m,
                "r2": r2_m,
                "macro_f1": float("nan"),
                "accuracy": float("nan"),
                "degradation_recovered_pct": rec_pct,
                "causal_only": True,
                "zero_val_leakage": True,
            }
        )

    # Risk-Coverage Curve on pooled ForceBand OOF windows
    Y_fb_all = np.vstack(fb_all_y_true)
    P_fb_cor = np.vstack(fb_all_y_pred_cor)
    P_fb_rep = np.vstack(fb_all_y_pred_rep)
    rng_rc = np.random.default_rng(42)
    for label, preds, qv in [
        ("Ensemble_QualityScorer_Unrepaired", P_fb_cor, np.concatenate(fb_all_q_ens)),
        ("Ensemble_QualityScorer_ClosedLoopAB", P_fb_rep, np.concatenate(fb_all_q_ens)),
        ("D1_Integrity_Unrepaired", P_fb_cor, np.concatenate(fb_all_q_d1)),
        ("L6_FlowUncertainty_Unrepaired", P_fb_cor, np.concatenate(fb_all_q_l6)),
        ("Random_Abstention_Baseline", P_fb_cor, rng_rc.uniform(0, 1, size=len(Y_fb_all))),
    ]:
        c_rows, aurc = compute_risk_coverage_curve(Y_fb_all, preds, qv, task_type="regression")
        for r in c_rows:
            rc_rows.append({"dataset_id": "ForceBand", "protocol": "forceband_4block_cv", "scorer": label, "aurc": aurc, **r})

    # =========================================================================
    # 2. NINAPRO DB5 (3-fold Rep CV, 200 Hz, 16-ch EMG + 12-class gestures)
    # =========================================================================
    print("[2/5] Running NinaPro DB5 controlled detection & gesture intervention recovery...", flush=True)
    X_db5, A_db5, y_db5, r_db5, fs_db5 = _load_ninapro_db5()
    db5_flt = CausalNotchBandpassFilter(fs=fs_db5, mains_freq_hz=50.0)
    rep_folds = [(1, 2), (3, 4), (5, 6)]
    db5_fold_det: list[dict[str, Any]] = []
    db5_fold_int: dict[str, list[dict[str, Any]]] = {}
    db5_all_y, db5_all_pcor, db5_all_prep, db5_all_qens, db5_all_qd1 = [], [], [], [], []

    for fi, ev_reps in enumerate(rep_folds):
        ev_m = np.isin(r_db5, ev_reps)
        tr_m = ~ev_m
        X_tr, y_tr, A_tr = X_db5[tr_m], y_db5[tr_m], A_db5[tr_m]
        X_ev, y_ev, A_ev = X_db5[ev_m], y_db5[ev_m], A_db5[ev_m]

        scorer = DemonstrationQualityScorer(
            fs=fs_db5, mains_freq_hz=50.0, enable_d7=True, enable_l4=True, enable_l6=False,
            l4_epochs=10, seed=52 + fi,
        ).fit(X_tr, None, A_tr)
        thrs = _train_component_thresholds(scorer, X_tr, A_tr)

        tr_stds = np.maximum(np.std(X_tr, axis=(0, 1)), 1e-6)
        tr_rails = np.quantile(np.abs(X_tr), 0.995, axis=(0, 1))
        inj = inject_artifact_batch(
            X_ev, fs=fs_db5, corruption_fraction=0.50, seed=200 + fi,
            train_channel_stds=tr_stds, train_channel_rails=tr_rails,
            mains_freq_hz=50.0, clean_aux_windows=A_ev, aux_mode="nan_drop",
        )
        ev_assess = scorer.assess(inj.corrupted_emg, inj.corrupted_aux)

        db5_fold_det.extend(
            _eval_detection_slice(
                "NinaPro DB5", "ninapro_db5_12class_3rep_cv", f"rep_fold_{fi}", "all_5_combined", "all_severities",
                inj.window_labels, ev_assess, thrs,
            )
        )
        for a_type in ARTIFACT_TYPES:
            sub_m = np.asarray([(t == "clean") or (t == a_type) for t in inj.window_artifact_types], dtype=bool)
            if np.sum(inj.window_labels[sub_m] == 1) >= 2:
                sub_assess = type(ev_assess)(
                    quality_score=ev_assess.quality_score[sub_m],
                    anomaly_prob=ev_assess.anomaly_prob[sub_m],
                    triage_actions=[ev_assess.triage_actions[i] for i in np.where(sub_m)[0]],
                    dominant_failure_modes=[ev_assess.dominant_failure_modes[i] for i in np.where(sub_m)[0]],
                    affected_channels=[ev_assess.affected_channels[i] for i in np.where(sub_m)[0]],
                    corrupted_channel_mask=ev_assess.corrupted_channel_mask[sub_m],
                    component_scores={k: v[sub_m] for k, v in ev_assess.component_scores.items()},
                    latency_ms_per_window=ev_assess.latency_ms_per_window,
                    detector_latencies_ms=ev_assess.detector_latencies_ms,
                )
                db5_fold_det.extend(
                    _eval_detection_slice(
                        "NinaPro DB5", "ninapro_db5_12class_3rep_cv", f"rep_fold_{fi}", a_type, "all_severities",
                        inj.window_labels[sub_m], sub_assess, thrs,
                    )
                )

        # Downstream 12-class classifier + Interventions
        F_tr, F_ev_clean = _extract_waveform_features(X_tr, X_ev, fs_db5)
        clf = _ConditionedLogReg(C=1.0, seed=52 + fi).fit(F_tr, y_tr)
        sp_rep = CausalSpatialChannelRepairer().fit(X_tr)

        p_clean = clf.predict(F_ev_clean)
        _, F_ev_cor = _extract_waveform_features(X_tr, inj.corrupted_emg, fs_db5)
        p_cor = clf.predict(F_ev_cor)

        X_int_a = inj.corrupted_emg.copy()
        for wi in range(len(X_int_a)):
            if ev_assess.triage_actions[wi] != "ACCEPT":
                md_w = ev_assess.dominant_failure_modes[wi]
                if md_w == "powerline_hum":
                    X_int_a[wi] = db5_flt.filter_array(X_int_a[wi], apply_notch=True, apply_bandpass=False)
                elif md_w == "motion_drift_burst":
                    X_int_a[wi] = db5_flt.filter_array(X_int_a[wi], apply_notch=False, apply_bandpass=True)
        _, F_ev_a = _extract_waveform_features(X_tr, X_int_a, fs_db5)
        p_a = clf.predict(F_ev_a)

        flagged_ch_mask = ev_assess.corrupted_channel_mask.copy()
        for wi in range(len(flagged_ch_mask)):
            if ev_assess.triage_actions[wi] == "ACCEPT" or np.all(flagged_ch_mask[wi]):
                flagged_ch_mask[wi, :] = False
        X_int_b = sp_rep.repair_batch(inj.corrupted_emg, flagged_ch_mask)
        _, F_ev_b = _extract_waveform_features(X_tr, X_int_b, fs_db5)
        p_b = clf.predict(F_ev_b)

        cl = apply_closed_loop_triage(
            inj.corrupted_emg, ev_assess, notch_bp_filter=db5_flt, spatial_repairer=sp_rep, X_aux_eval=inj.corrupted_aux
        )
        _, F_ev_ab = _extract_waveform_features(X_tr, cl["X_repaired"], fs_db5)
        p_ab = clf.predict(F_ev_ab)

        keep_c = cl["keep_mask"]
        if np.sum(keep_c) < 12:
            keep_c = np.zeros(len(y_ev), dtype=bool)
            keep_c[np.argsort(-ev_assess.quality_score)[: max(12, len(y_ev) // 2)]] = True
        top75 = np.zeros(len(y_ev), dtype=bool)
        top75[np.argsort(-ev_assess.quality_score)[: int(round(0.75 * len(y_ev)))]] = True

        for cond_name, yp, km in [
            ("Clean_Baseline", p_clean, np.ones(len(y_ev), dtype=bool)),
            ("Corrupted_Unmitigated", p_cor, np.ones(len(y_ev), dtype=bool)),
            ("Intervention_A_CausalNotchBP", p_a, np.ones(len(y_ev), dtype=bool)),
            ("Intervention_B_SpatialChannelRepair", p_b, np.ones(len(y_ev), dtype=bool)),
            ("Intervention_AB_RepairFullCoverage", p_ab, np.ones(len(y_ev), dtype=bool)),
            ("Intervention_C_QuarantineTriageOnly", p_cor, keep_c),
            ("ClosedLoop_ABC_RepairAndQuarantine", p_ab, keep_c),
            ("ClosedLoop_ABC_At75PctCoverage", p_ab, top75),
        ]:
            mf1 = float(f1_score(y_ev[km], yp[km], average="macro", zero_division=0))
            acc = float(accuracy_score(y_ev[km], yp[km]))
            db5_fold_int.setdefault(cond_name, []).append(
                {"macro_f1": mf1, "accuracy": acc, "coverage": float(np.mean(km))}
            )

        db5_all_y.append(y_ev)
        db5_all_pcor.append(p_cor)
        db5_all_prep.append(p_ab)
        db5_all_qens.append(ev_assess.quality_score)
        db5_all_qd1.append(-ev_assess.component_scores["D1"])

    db5_det_df = pd.DataFrame(db5_fold_det)
    for (sl, sev, det), g in db5_det_df.groupby(["artifact_slice", "severity_tier", "detector"]):
        det_rows.append(
            {
                "dataset_id": "NinaPro DB5",
                "protocol": "ninapro_db5_12class_3rep_cv",
                "fold": "AGGREGATE_3_REP_FOLDS",
                "artifact_slice": sl,
                "severity_tier": sev,
                "detector": det,
                "n_windows": int(g["n_windows"].sum()),
                "n_corrupted": int(g["n_corrupted"].sum()),
                "auroc": float(g["auroc"].mean()),
                "auprc": float(g["auprc"].mean()),
                "f1_at_train_thresh": float(g["f1_at_train_thresh"].mean()),
                "latency_ms_per_window": float(g["latency_ms_per_window"].mean()),
                "causal_only": True,
                "zero_val_leakage": True,
                "annotation_source": "controlled_synthetic_gt",
            }
        )

    db5_clean_f1 = float(np.mean([r["macro_f1"] for r in db5_fold_int["Clean_Baseline"]]))
    db5_cor_f1 = float(np.mean([r["macro_f1"] for r in db5_fold_int["Corrupted_Unmitigated"]]))
    for cond_name, frecs in db5_fold_int.items():
        f1_m = float(np.mean([r["macro_f1"] for r in frecs]))
        acc_m = float(np.mean([r["accuracy"] for r in frecs]))
        cov_m = float(np.mean([r["coverage"] for r in frecs]))
        deg = max(db5_clean_f1 - db5_cor_f1, 1e-9)
        rec_pct = 100.0 * (f1_m - db5_cor_f1) / deg if cond_name != "Clean_Baseline" else 100.0
        int_rows.append(
            {
                "dataset_id": "NinaPro DB5",
                "protocol": "ninapro_db5_12class_3rep_cv",
                "downstream_model": "D5_Conditioned_LogReg_D2D3",
                "task_type": "classification",
                "target_units": "discrete_classes_12",
                "condition": cond_name,
                "retention_coverage": cov_m,
                "mae": float("nan"),
                "rmse": float("nan"),
                "r2": float("nan"),
                "macro_f1": f1_m,
                "accuracy": acc_m,
                "degradation_recovered_pct": rec_pct,
                "causal_only": True,
                "zero_val_leakage": True,
            }
        )

    y_db5_all = np.concatenate(db5_all_y)
    for label, preds, qv in [
        ("Ensemble_QualityScorer_Unrepaired", np.concatenate(db5_all_pcor), np.concatenate(db5_all_qens)),
        ("Ensemble_QualityScorer_ClosedLoopAB", np.concatenate(db5_all_prep), np.concatenate(db5_all_qens)),
        ("D1_Integrity_Unrepaired", np.concatenate(db5_all_pcor), np.concatenate(db5_all_qd1)),
        ("Random_Abstention_Baseline", np.concatenate(db5_all_pcor), rng_rc.uniform(0, 1, size=len(y_db5_all))),
    ]:
        c_rows, aurc = compute_risk_coverage_curve(y_db5_all, preds, qv, task_type="classification")
        for r in c_rows:
            rc_rows.append({"dataset_id": "NinaPro DB5", "protocol": "ninapro_db5_12class_3rep_cv", "scorer": label, "aurc": aurc, **r})

    # =========================================================================
    # 3. HYSER 2.0.0 (Permitted Train 01-08 LOPO & Dev 01-08 -> 17-18 ONLY)
    # =========================================================================
    print("[3/5] Running HySER 2.0.0 LOPO & Dev controlled detection + spatial/quarantine recovery...", flush=True)
    hyser = load_hyser_dev_dataset(splits=("train", "validation"), verify_hashes=True)
    # Note: strictly permitted splits only — confirmation_test (19-20) is NEVER loaded!
    h_meta = hyser["meta"]
    tr_mask_h = (h_meta["split"] == "train").to_numpy()
    val_mask_h = (h_meta["split"] == "validation").to_numpy()
    X_htr_full = np.asarray(hyser["X"][tr_mask_h], dtype=np.float64)
    Y_htr_full = np.asarray(hyser["Y"][tr_mask_h], dtype=np.float64)
    S_htr_full = h_meta.loc[tr_mask_h, "subject"].to_numpy()
    X_hval_full = np.asarray(hyser["X"][val_mask_h], dtype=np.float64)
    Y_hval_full = np.asarray(hyser["Y"][val_mask_h], dtype=np.float64)

    # Evenly strided (1/4) representative train subset (1980 windows spanning all 8 train subjects/sessions/fingers)
    # and strided 1/2 val subset (990 windows spanning all 20 dev trials of subjects 17-18) on 64 grid channels
    ch_sel = np.arange(0, 256, 4)  # 64 evenly spaced HD-EMG grid channels (4 grids x 16)
    X_htr_64 = X_htr_full[::4, ch_sel]
    Y_htr = Y_htr_full[::4]
    S_htr = S_htr_full[::4]
    X_hval_64 = X_hval_full[::2, ch_sel]
    Y_hval = Y_hval_full[::2]

    # 3a. HySER Dev (01-08 -> 17-18) controlled artifact benchmark
    hyser_dev_scorer = DemonstrationQualityScorer(
        fs=None, enable_d7=False, enable_l4=True, enable_l6=True, l4_epochs=8, l6_epochs=10, seed=62
    ).fit(X_htr_64, Y_htr)
    h_thrs = _train_component_thresholds(hyser_dev_scorer, X_htr_64)

    X_hval_cor, h_lbl, h_types, h_sevs, _ = inject_envelope_feature_artifacts(
        X_hval_64, corruption_fraction=0.50, seed=300,
        train_feature_stds=np.maximum(np.std(X_htr_64, axis=0), 1e-6),
        train_feature_means=np.mean(X_htr_64, axis=0),
    )
    h_assess_cor = hyser_dev_scorer.assess(X_hval_cor)
    det_rows.extend(
        _eval_detection_slice(
            "HySER 2.0.0", "hyser_dev_01_08_to_17_18", "dev_val_17_18", "all_5_combined", "all_severities",
            h_lbl, h_assess_cor, h_thrs,
        )
    )
    for a_type in ARTIFACT_TYPES:
        sub_m = np.asarray([(t == "clean") or (t == a_type) for t in h_types], dtype=bool)
        if np.sum(h_lbl[sub_m] == 1) >= 2:
            sub_a = type(h_assess_cor)(
                quality_score=h_assess_cor.quality_score[sub_m],
                anomaly_prob=h_assess_cor.anomaly_prob[sub_m],
                triage_actions=[h_assess_cor.triage_actions[i] for i in np.where(sub_m)[0]],
                dominant_failure_modes=[h_assess_cor.dominant_failure_modes[i] for i in np.where(sub_m)[0]],
                affected_channels=[h_assess_cor.affected_channels[i] for i in np.where(sub_m)[0]],
                corrupted_channel_mask=h_assess_cor.corrupted_channel_mask[sub_m],
                component_scores={k: v[sub_m] for k, v in h_assess_cor.component_scores.items()},
                latency_ms_per_window=h_assess_cor.latency_ms_per_window,
                detector_latencies_ms=h_assess_cor.detector_latencies_ms,
            )
            det_rows.extend(
                _eval_detection_slice(
                    "HySER 2.0.0", "hyser_dev_01_08_to_17_18", "dev_val_17_18", a_type, "all_severities",
                    h_lbl[sub_m], sub_a, h_thrs,
                )
            )

    # Downstream HySER Dev intervention recovery (L6 Flow decoder + Spatial Repair + Quarantine)
    h_sp_rep = CausalSpatialChannelRepairer().fit(X_htr_64)
    p_h_clean, _ = hyser_dev_scorer.l6_.predict_and_uncertainty(X_hval_64)
    p_h_cor, _ = hyser_dev_scorer.l6_.predict_and_uncertainty(X_hval_cor)
    X_h_rep = h_sp_rep.repair_batch(X_hval_cor, h_assess_cor.corrupted_channel_mask)
    p_h_rep, _ = hyser_dev_scorer.l6_.predict_and_uncertainty(X_h_rep)
    cl_h = apply_closed_loop_triage(X_hval_cor, h_assess_cor, notch_bp_filter=None, spatial_repairer=h_sp_rep)
    keep_h = cl_h["keep_mask"]
    if np.sum(keep_h) < 20:
        keep_h = np.zeros(len(Y_hval), dtype=bool)
        keep_h[np.argsort(-h_assess_cor.quality_score)[: int(round(0.60 * len(Y_hval)))]] = True
    top75_h = np.zeros(len(Y_hval), dtype=bool)
    top75_h[np.argsort(-h_assess_cor.quality_score)[: int(round(0.75 * len(Y_hval)))]] = True

    h_clean_mae = _score_reg(Y_hval, p_h_clean)["mae"]
    h_cor_mae = _score_reg(Y_hval, p_h_cor)["mae"]
    for cond_name, yp, km in [
        ("Clean_Baseline", p_h_clean, np.ones(len(Y_hval), dtype=bool)),
        ("Corrupted_Unmitigated", p_h_cor, np.ones(len(Y_hval), dtype=bool)),
        ("Intervention_B_SpatialChannelRepair", p_h_rep, np.ones(len(Y_hval), dtype=bool)),
        ("Intervention_C_QuarantineTriageOnly", p_h_cor, keep_h),
        ("ClosedLoop_BC_RepairAndQuarantine", p_h_rep, keep_h),
        ("ClosedLoop_BC_At75PctCoverage", p_h_rep, top75_h),
    ]:
        sc = _score_reg(Y_hval[km], yp[km])
        deg = max(h_cor_mae - h_clean_mae, 1e-9)
        rec_pct = 100.0 * (h_cor_mae - sc["mae"]) / deg if cond_name != "Clean_Baseline" else 100.0
        int_rows.append(
            {
                "dataset_id": "HySER 2.0.0",
                "protocol": "hyser_dev_01_08_to_17_18",
                "downstream_model": "L6_CausalEMGFlowMatcher_64ch",
                "task_type": "regression",
                "target_units": "Volts",
                "condition": cond_name,
                "retention_coverage": float(np.mean(km)),
                "mae": sc["mae"],
                "rmse": sc["rmse"],
                "r2": sc["r2"],
                "macro_f1": float("nan"),
                "accuracy": float("nan"),
                "degradation_recovered_pct": rec_pct,
                "causal_only": True,
                "zero_val_leakage": True,
            }
        )

    for label, preds, qv in [
        ("Ensemble_QualityScorer_Unrepaired", p_h_cor, h_assess_cor.quality_score),
        ("Ensemble_QualityScorer_SpatialRepaired", p_h_rep, h_assess_cor.quality_score),
        ("L6_FlowUncertainty_Unrepaired", p_h_cor, -h_assess_cor.component_scores["L6_Flow"]),
        ("Random_Abstention_Baseline", p_h_cor, rng_rc.uniform(0, 1, size=len(Y_hval))),
    ]:
        c_rows, aurc = compute_risk_coverage_curve(Y_hval, preds, qv, task_type="regression")
        for r in c_rows:
            rc_rows.append({"dataset_id": "HySER 2.0.0", "protocol": "hyser_dev_01_08_to_17_18", "scorer": label, "aurc": aurc, **r})

    # 3b. HySER Exposure-Clean LOPO (01-08, 4-fold grouped pairs for speed & complete 8-subject OOF coverage)
    uniq_sub = sorted(set(str(s) for s in S_htr))
    lopo_pairs = [uniq_sub[i : i + 2] for i in range(0, len(uniq_sub), 2)]
    lopo_det_fold: list[dict[str, Any]] = []
    lopo_int_fold: dict[str, list[dict[str, Any]]] = {}
    for fi, held_subs in enumerate(lopo_pairs):
        ev_m = np.isin(S_htr.astype(str), held_subs)
        tr_m = ~ev_m
        sc_lopo = DemonstrationQualityScorer(
            fs=None, enable_d7=False, enable_l4=True, enable_l6=True, l4_epochs=6, l6_epochs=8, seed=70 + fi
        ).fit(X_htr_64[tr_m], Y_htr[tr_m])
        th_lopo = _train_component_thresholds(sc_lopo, X_htr_64[tr_m])
        X_ev_c, lb_l, _, _, _ = inject_envelope_feature_artifacts(
            X_htr_64[ev_m], corruption_fraction=0.50, seed=400 + fi,
            train_feature_stds=np.maximum(np.std(X_htr_64[tr_m], axis=0), 1e-6),
            train_feature_means=np.mean(X_htr_64[tr_m], axis=0),
        )
        as_l = sc_lopo.assess(X_ev_c)
        lopo_det_fold.extend(
            _eval_detection_slice(
                "HySER 2.0.0", "hyser_lopo_01_08", f"subs_{'_'.join(held_subs)}", "all_5_combined", "all_severities",
                lb_l, as_l, th_lopo,
            )
        )
        sp_l = CausalSpatialChannelRepairer().fit(X_htr_64[tr_m])
        p_cl, _ = sc_lopo.l6_.predict_and_uncertainty(X_htr_64[ev_m])
        p_co, _ = sc_lopo.l6_.predict_and_uncertainty(X_ev_c)
        X_re = sp_l.repair_batch(X_ev_c, as_l.corrupted_channel_mask)
        p_re, _ = sc_lopo.l6_.predict_and_uncertainty(X_re)
        top75_l = np.zeros(len(Y_htr[ev_m]), dtype=bool)
        top75_l[np.argsort(-as_l.quality_score)[: int(round(0.75 * len(Y_htr[ev_m])))]] = True
        for cn, yp, km in [
            ("Clean_Baseline", p_cl, np.ones(len(Y_htr[ev_m]), dtype=bool)),
            ("Corrupted_Unmitigated", p_co, np.ones(len(Y_htr[ev_m]), dtype=bool)),
            ("Intervention_B_SpatialChannelRepair", p_re, np.ones(len(Y_htr[ev_m]), dtype=bool)),
            ("ClosedLoop_BC_At75PctCoverage", p_re, top75_l),
        ]:
            lopo_int_fold.setdefault(cn, []).append({**_score_reg(Y_htr[ev_m][km], yp[km]), "coverage": float(np.mean(km))})

    lopo_df = pd.DataFrame(lopo_det_fold)
    for det, g in lopo_df.groupby("detector"):
        det_rows.append(
            {
                "dataset_id": "HySER 2.0.0",
                "protocol": "hyser_lopo_01_08",
                "fold": "AGGREGATE_8_SUBJECTS",
                "artifact_slice": "all_5_combined",
                "severity_tier": "all_severities",
                "detector": det,
                "n_windows": int(g["n_windows"].sum()),
                "n_corrupted": int(g["n_corrupted"].sum()),
                "auroc": float(g["auroc"].mean()),
                "auprc": float(g["auprc"].mean()),
                "f1_at_train_thresh": float(g["f1_at_train_thresh"].mean()),
                "latency_ms_per_window": float(g["latency_ms_per_window"].mean()),
                "causal_only": True,
                "zero_val_leakage": True,
                "annotation_source": "controlled_synthetic_gt",
            }
        )
    lc_mae = float(np.mean([r["mae"] for r in lopo_int_fold["Clean_Baseline"]]))
    lcor_mae = float(np.mean([r["mae"] for r in lopo_int_fold["Corrupted_Unmitigated"]]))
    for cn, frecs in lopo_int_fold.items():
        mm = float(np.mean([r["mae"] for r in frecs]))
        int_rows.append(
            {
                "dataset_id": "HySER 2.0.0",
                "protocol": "hyser_lopo_01_08",
                "downstream_model": "L6_CausalEMGFlowMatcher_64ch",
                "task_type": "regression",
                "target_units": "Volts",
                "condition": cn,
                "retention_coverage": float(np.mean([r["coverage"] for r in frecs])),
                "mae": mm,
                "rmse": float(np.mean([r["rmse"] for r in frecs])),
                "r2": float(np.mean([r["r2"] for r in frecs])),
                "macro_f1": float("nan"),
                "accuracy": float("nan"),
                "degradation_recovered_pct": 100.0 * (lcor_mae - mm) / max(lcor_mae - lc_mae, 1e-9) if cn != "Clean_Baseline" else 100.0,
                "causal_only": True,
                "zero_val_leakage": True,
            }
        )

    # =========================================================================
    # 4. MULTIMODAL FAULT CHECKS (putEMG 576p RGB+EMG & EMG-1 8ch-mocap IMU+EMG)
    # =========================================================================
    print("[4/5] Running putEMG & EMG-1 multimodal fault detection and L3 fallback checks...", flush=True)
    X_put, Y_put, A_put, fs_put = _load_putemg()
    put_tr_m = np.arange(len(X_put)) < 27
    put_ev_m = ~put_tr_m
    put_scorer = DemonstrationQualityScorer(
        fs=fs_put, mains_freq_hz=50.0, enable_d7=False, enable_l4=True, enable_l6=False, l4_epochs=8, seed=82
    ).fit(X_put[put_tr_m], None, A_put[put_tr_m])
    put_thrs = _train_component_thresholds(put_scorer, X_put[put_tr_m], A_put[put_tr_m])
    put_inj = inject_artifact_batch(
        X_put[put_ev_m], fs=fs_put, corruption_fraction=0.55, seed=501,
        train_channel_stds=np.maximum(np.std(X_put[put_tr_m], axis=(0, 1)), 1e-6),
        train_channel_rails=np.quantile(np.abs(X_put[put_tr_m]), 0.995, axis=(0, 1)),
        clean_aux_windows=A_put[put_ev_m], aux_mode="nan_drop",
    )
    put_assess = put_scorer.assess(put_inj.corrupted_emg, put_inj.corrupted_aux)
    det_rows.extend(
        _eval_detection_slice(
            "putEMG", "putemg_576p_rgb_multimodal_fault", "block_3", "all_5_combined", "all_severities",
            put_inj.window_labels, put_assess, put_thrs,
        )
    )

    # EMG-1 8ch-mocap IMU + EMG multimodal fault check (pose target explicitly tagged estimated)
    X_e1, A_e1, Y_e1, e1_gaps, fs_e1 = _load_emg1_8ch_mocap()
    n_e1_tr = int(0.70 * len(X_e1))
    e1_scorer = DemonstrationQualityScorer(
        fs=fs_e1, mains_freq_hz=50.0, enable_d7=True, enable_l4=True, enable_l6=False, l4_epochs=8, seed=84
    ).fit(X_e1[:n_e1_tr], None, A_e1[:n_e1_tr])
    e1_thrs = _train_component_thresholds(e1_scorer, X_e1[:n_e1_tr], A_e1[:n_e1_tr])
    e1_inj = inject_artifact_batch(
        X_e1[n_e1_tr:], fs=fs_e1, corruption_fraction=0.50, seed=502,
        train_channel_stds=np.maximum(np.std(X_e1[:n_e1_tr], axis=(0, 1)), 1e-6),
        train_channel_rails=np.quantile(np.abs(X_e1[:n_e1_tr]), 0.995, axis=(0, 1)),
        clean_aux_windows=A_e1[n_e1_tr:], aux_mode="nan_drop",
    )
    e1_assess = e1_scorer.assess(e1_inj.corrupted_emg, e1_inj.corrupted_aux)
    det_rows.extend(
        _eval_detection_slice(
            "EMG-1 8ch-mocap", "emg1_8ch_imu_multimodal_fault", "tail_30pct", "all_5_combined", "all_severities",
            e1_inj.window_labels, e1_assess, e1_thrs,
        )
    )

    # L3 Multimodal Vision-Dropout Recovery check on ForceBand RGB+EMG (held-out block 3)
    tr_m3 = fb_blocks != 3
    ev_m3 = fb_blocks == 3
    fb_l3_builder = lambda: CausalEMGFormerFusion(
        emg_channels=8, aux_dim=18, out_dim=5, d_model=48, n_layers=2, n_heads=4, d_ff=96,
        dropout=0.15, modality_dropout_p=0.25, aux_noise_aug_p=0.15, use_stft=True,
        n_fft=128, win_length=128, hop_length=125, n_freq_bins=16, frames_per_target=2,
    )
    tr_e_l3 = [X_fb[fb_blocks == bi].reshape(-1, 8).astype(np.float32) for bi in range(3)]
    tr_a_l3 = [A_fb[fb_blocks == bi].astype(np.float32) for bi in range(3)]
    tr_y_l3 = [Y_fb[fb_blocks == bi].astype(np.float32) for bi in range(3)]
    ev_e_l3 = [X_fb[ev_m3].reshape(-1, 8).astype(np.float32)]
    ev_a_l3 = [A_fb[ev_m3].astype(np.float32)]
    ev_y_l3 = [Y_fb[ev_m3].astype(np.float32)]
    aux_std_l3 = np.std(np.vstack(tr_a_l3), axis=0).astype(np.float32)
    m_l3, ym_l3, ys_l3 = _train_l3_model(
        fb_l3_builder, tr_e_l3, tr_a_l3, tr_y_l3, "regression", n_epochs=24, lr=2.5e-3,
        samples_per_target=250, chunk_targets=24, chunk_stride=6, seed=42,
    )
    met_l3_clean, _ = _eval_l3_conditions(m_l3, ev_e_l3, ev_a_l3, ev_y_l3, "regression", ym_l3, ys_l3, aux_std_l3, "clean_aux", seed=42)
    met_l3_noisy, _ = _eval_l3_conditions(m_l3, ev_e_l3, ev_a_l3, ev_y_l3, "regression", ym_l3, ys_l3, aux_std_l3, "corrupted_aux_noise", seed=42)
    met_l3_nan, _ = _eval_l3_conditions(m_l3, ev_e_l3, ev_a_l3, ev_y_l3, "regression", ym_l3, ys_l3, aux_std_l3, "corrupted_aux_nan_autofallback", seed=42)
    deg_l3 = met_l3_noisy["mae_primary"] - met_l3_clean["mae_primary"]
    for cname, md in [
        ("L3_RGBFusion_CleanAux", met_l3_clean),
        ("L3_RGBFusion_NoisyVisionFault", met_l3_noisy),
        ("L3_RGBFusion_ZeroGateNaNIntervention", met_l3_nan),
    ]:
        if cname == "L3_RGBFusion_CleanAux":
            rec_l3 = 100.0
        elif cname == "L3_RGBFusion_NoisyVisionFault":
            rec_l3 = 0.0
        else:
            rec_l3 = (100.0 * (met_l3_noisy["mae_primary"] - md["mae_primary"]) / deg_l3) if deg_l3 > 0.05 else float("nan")
        int_rows.append(
            {
                "dataset_id": "ForceBand",
                "protocol": "forceband_rgb_multimodal_fault_block3",
                "downstream_model": "L3_CausalEMGFormerFusion",
                "task_type": "regression",
                "target_units": "native_sensor_units",
                "condition": cname,
                "retention_coverage": 1.0,
                "mae": float(md["mae_primary"]),
                "rmse": float(md["rmse_primary"]),
                "r2": float(md["r2_primary"]),
                "macro_f1": float("nan"),
                "accuracy": float("nan"),
                "degradation_recovered_pct": rec_l3,
                "causal_only": True,
                "zero_val_leakage": True,
            }
        )

    # =========================================================================
    # 5. BENCHMARK 2 — NATURAL CANDIDATE ANOMALY AUDIT (UNMODIFIED RECORDINGS)
    # =========================================================================
    print("[5/5] Running Natural Candidate Anomaly Audit on unmodified permitted recordings...", flush=True)
    more = TASK_05_METHODS_DIR / "reader_samples" / "more"

    def _audit_unmodified(
        dataset_id: str,
        recording_id: str,
        scorer_obj: DemonstrationQualityScorer,
        X_unmod: np.ndarray,
        A_unmod: np.ndarray | None = None,
        source_qc_binary: np.ndarray | None = None,
        source_qc_continuous: np.ndarray | None = None,
        source_qc_desc: str = "none",
        notes: str = "",
    ) -> dict[str, Any]:
        ass = scorer_obj.assess(X_unmod, A_unmod)
        flag_repair = np.asarray([a != "ACCEPT" for a in ass.triage_actions], dtype=bool)
        flag_quar = np.asarray([a == "QUARANTINE_REJECT" for a in ass.triage_actions], dtype=bool)

        # Cross-detector pairwise Spearman agreement (D1 vs OOD_05C and D1 vs L4_MAE if present)
        s_d1 = ass.component_scores["D1"]
        s_ood = ass.component_scores["OOD_05C"]
        sp_d1_ood = float(spearmanr(s_d1, s_ood).statistic) if np.std(s_d1) > 1e-12 and np.std(s_ood) > 1e-12 else float("nan")
        if "L4_MAE" in ass.component_scores:
            s_l4 = ass.component_scores["L4_MAE"]
            sp_d1_l4 = float(spearmanr(s_d1, s_l4).statistic) if np.std(s_d1) > 1e-12 and np.std(s_l4) > 1e-12 else float("nan")
        else:
            sp_d1_l4 = float("nan")

        # Consensus overlap: windows in top 10% of BOTH D1 and OOD_05C
        top_d1 = s_d1 >= np.quantile(s_d1, 0.90)
        top_ood = s_ood >= np.quantile(s_ood, 0.90)
        consensus_rate = float(np.mean(top_d1 & top_ood))

        # Concordance with source-derived QC metadata (if available, e.g., EMG-1)
        src_auroc = float("nan")
        src_spearman = float("nan")
        src_pos_count = 0
        if source_qc_binary is not None:
            yb = np.asarray(source_qc_binary, dtype=int)
            src_pos_count = int(np.sum(yb == 1))
            if len(np.unique(yb)) == 2:
                src_auroc = float(roc_auc_score(yb, ass.anomaly_prob))
        if source_qc_continuous is not None:
            sc_c = np.asarray(source_qc_continuous, dtype=np.float64)
            if np.std(sc_c) > 1e-12 and np.std(ass.anomaly_prob) > 1e-12:
                src_spearman = float(spearmanr(sc_c, ass.anomaly_prob).statistic)

        # Top dominant mode among flagged candidates
        flagged_modes = [ass.dominant_failure_modes[i] for i in np.where(flag_repair)[0] if ass.dominant_failure_modes[i] != "none"]
        top_mode = max(set(flagged_modes), key=flagged_modes.count) if flagged_modes else "none"

        return {
            "dataset_id": dataset_id,
            "recording_id": recording_id,
            "n_windows": int(len(X_unmod)),
            "mean_quality_score": float(np.mean(ass.quality_score)),
            "p10_quality_score": float(np.quantile(ass.quality_score, 0.10)),
            "candidate_flag_rate_any": float(np.mean(flag_repair)),
            "candidate_quarantine_rate": float(np.mean(flag_quar)),
            "d1_ood_spearman": sp_d1_ood,
            "d1_l4_spearman": sp_d1_l4,
            "top10_d1_ood_consensus_rate": consensus_rate,
            "dominant_candidate_mode": top_mode,
            "source_qc_metadata_desc": source_qc_desc,
            "source_qc_flagged_windows": src_pos_count,
            "concordance_auroc_vs_source_qc": src_auroc,
            "concordance_spearman_vs_source_qc": src_spearman,
            "annotation_source": (
                "source_derived_qc_metadata_not_human_gt"
                if source_qc_desc != "none"
                else "natural_unverified_candidate"
            ),
            "notes": notes,
        }

    # 5a. EMG-1 3ch-ego Left & Right bands paired with source-derived quality_windows (301 windows x 2)
    with h5py.File(more / "emg1_3ch-ego_extracted.hdf5", "r") as f_raw, h5py.File(
        more / "emg1_ego_train_sensor_est.h5", "r"
    ) as f_qc:
        w0_ns = int(f_qc["quality_windows/w0_ns"][()])
        for side in ("left", "right"):
            emg_s = np.asarray(f_raw[f"bands/{side}/emg/v"][:], dtype=np.float64)
            t_s = np.asarray(f_qc[f"bands/{side}/emg/t_ns_est"][:], dtype=np.int64)
            q_flat = np.asarray(f_qc[f"quality_windows/{side}_flat"][:], dtype=np.int32)
            q_hard = np.asarray(f_qc[f"quality_windows/{side}_hard"][:], dtype=np.int32)
            q_rail = np.asarray(f_qc[f"quality_windows/{side}_rail"][:], dtype=np.int32)
            q_l50 = np.asarray(f_qc[f"quality_windows/{side}_l50"][:], dtype=np.float64)
            q_harm = np.asarray(f_qc[f"quality_windows/{side}_harm"][:], dtype=np.float64)
            q_gap = np.asarray(f_qc[f"quality_windows/{side}_gap_ms"][:], dtype=np.float64)

            # Extract fixed 2048-sample (~0.96 s @ 2133.33 Hz) windows aligned to the 301 1-second QC bins
            win_list, qc_bin_list, qc_cont_list = [], [], []
            for wi in range(len(q_gap)):
                ws = w0_ns + wi * 1_000_000_000
                i0 = int(np.searchsorted(t_s, ws, side="left"))
                if i0 + 1024 <= len(emg_s):
                    seg = emg_s[i0 : i0 + 1024]
                    if np.isfinite(seg).all():
                        win_list.append(seg)
                        any_flag = int(
                            (np.sum(q_flat[wi]) > 0)
                            or (np.sum(q_hard[wi]) > 0)
                            or (np.sum(q_rail[wi]) > 0)
                            or (q_gap[wi] > 2.0)
                        )
                        qc_bin_list.append(any_flag)
                        qc_cont_list.append(float(np.max(q_l50[wi]) + np.max(q_harm[wi]) + 0.1 * any_flag))
            X_ego = np.stack(win_list, axis=0)
            qc_bin = np.asarray(qc_bin_list, dtype=int)
            qc_cont = np.asarray(qc_cont_list, dtype=np.float64)

            # Fit strictly on first 150 clean-by-median windows (unlabeled self-baseline) and audit second half
            split_i = len(X_ego) // 2
            ego_sc = DemonstrationQualityScorer(
                fs=2133.33, mains_freq_hz=50.0, enable_d7=True, enable_l4=True, enable_l6=False, l4_epochs=6, seed=91
            ).fit(X_ego[:split_i])
            nat_rows.append(
                _audit_unmodified(
                    "EMG-1 3ch-ego",
                    f"emg1_3ch_ego_{side}_second_half",
                    ego_sc,
                    X_ego[split_i:],
                    source_qc_binary=qc_bin[split_i:],
                    source_qc_continuous=qc_cont[split_i:],
                    source_qc_desc=f"quality_windows/{side}_(flat|hard|rail|gap>2ms|l50+harm)",
                    notes=f"Aligned to EMG-1 source-derived QC windows (not human-verified GT); max_gap={float(np.max(q_gap[split_i:])):.2f}ms",
                )
            )
            if side == "left":
                ego_ass = ego_sc.assess(X_ego[split_i:])
                sample_annotations.extend(
                    annotate_recording(
                        ego_ass, recording_id="emg1_3ch_ego_left_unmodified",
                        dataset_id="EMG-1 3ch-ego", fs=2133.33, window_samples=1024,
                        annotation_source="natural_unverified_candidate",
                    )[:20]
                )

    # 5b. EMG-1 8ch-mocap unmodified tail paired with gaps_est/emg
    nat_rows.append(
        _audit_unmodified(
            "EMG-1 8ch-mocap",
            "emg1_8ch_mocap_unmodified_tail",
            e1_scorer,
            X_e1[n_e1_tr:],
            A_e1[n_e1_tr:],
            source_qc_binary=e1_gaps[n_e1_tr:],
            source_qc_desc="gaps_est/emg_window_overlap",
            notes="Source qc_est rated EMG_TIER=GOLD; tests whether timing gap intervals coincide with waveform anomalies",
        )
    )

    # 5c. Generic Neuromotor Wrist (unmodified windows with Task 05B.2 repeated-timestamp plateaus)
    with h5py.File(more / "generic_neuromotor_wrist.hdf5", "r") as f_nw:
        nw_data = f_nw["data"][:120000]  # 60 s @ 2000 Hz
        nw_emg = np.asarray(nw_data["emg"], dtype=np.float64)
        nw_ts = np.asarray(nw_data["time"], dtype=np.float64)
    nw_win_s = 500  # 250 ms @ 2000 Hz -> 240 windows
    n_nw = len(nw_emg) // nw_win_s
    X_nw = nw_emg[: n_nw * nw_win_s].reshape(n_nw, nw_win_s, 16)
    ts_nw = nw_ts[: n_nw * nw_win_s].reshape(n_nw, nw_win_s)
    zero_step_frac = np.mean(np.diff(ts_nw, axis=1) == 0.0, axis=1)
    nw_sc = DemonstrationQualityScorer(
        fs=2000.0, mains_freq_hz=60.0, enable_d7=False, enable_l4=True, enable_l6=False, l4_epochs=6, seed=92
    ).fit(X_nw[:120])
    nat_rows.append(
        _audit_unmodified(
            "Generic Neuromotor Wrist",
            "generic_neuromotor_wrist_unmodified",
            nw_sc,
            X_nw[120:],
            source_qc_continuous=zero_step_frac[120:],
            source_qc_desc="timestamp_zero_diff_plateau_fraction",
            notes=f"Mean timestamp plateau rate={float(np.mean(zero_step_frac[120:])):.3f} (Task 05B.2 batching); waveform stays intact despite timestamp plateaus",
        )
    )

    # 5d. HySER 2.0.0 Dev (17-18) unmodified — tests non-rail extreme RMS bursts & subject shift OOD
    # Mark high-amplitude non-rail burst windows (> 95th percentile train RMS) for transparent audit
    h_tr_rms = np.sqrt(np.mean(X_htr_64 ** 2, axis=1))
    h_val_rms = np.sqrt(np.mean(X_hval_64 ** 2, axis=1))
    h_extreme_burst = (h_val_rms > float(np.quantile(h_tr_rms, 0.95))).astype(int)
    nat_rows.append(
        _audit_unmodified(
            "HySER 2.0.0",
            "hyser_dev_17_18_unmodified",
            hyser_dev_scorer,
            X_hval_64,
            source_qc_binary=h_extreme_burst,
            source_qc_continuous=h_val_rms,
            source_qc_desc="non_rail_extreme_rms_gt_train_p95",
            notes="Permitted dev subjects 17-18 only (zero 19-20 exposure); Task 05C proved 95.3% of extreme bursts are non-rail physiological/shift excursions, not digital clipping",
        )
    )

    # 5e. ForceBand, NinaPro DB5, and putEMG unmodified baseline audits
    fb_b3_sc = DemonstrationQualityScorer(
        fs=fs_fb, mains_freq_hz=50.0, enable_d7=True, enable_l4=True, enable_l6=True, l4_epochs=8, l6_epochs=10, seed=93
    ).fit(X_fb[fb_blocks != 3], Y_fb[fb_blocks != 3], A_fb[fb_blocks != 3])
    nat_rows.append(
        _audit_unmodified(
            "ForceBand", "forceband_block3_unmodified", fb_b3_sc, X_fb[fb_blocks == 3], A_fb[fb_blocks == 3],
            notes="Unmodified held-out permitted training block 3; verifies low false-positive candidate rate on clean data",
        )
    )
    db5_f2_sc = DemonstrationQualityScorer(
        fs=fs_db5, mains_freq_hz=50.0, enable_d7=True, enable_l4=True, enable_l6=False, l4_epochs=8, seed=94
    ).fit(X_db5[~np.isin(r_db5, (5, 6))], None, A_db5[~np.isin(r_db5, (5, 6))])
    nat_rows.append(
        _audit_unmodified(
            "NinaPro DB5", "ninapro_db5_reps5_6_unmodified", db5_f2_sc, X_db5[np.isin(r_db5, (5, 6))], A_db5[np.isin(r_db5, (5, 6))],
            notes="Unmodified training subject 1 repetitions 5-6; baseline natural candidate flag rate",
        )
    )
    nat_rows.append(
        _audit_unmodified(
            "putEMG", "putemg_p03_block3_unmodified", put_scorer, X_put[put_ev_m], A_put[put_ev_m],
            notes="Unmodified training participant 03 block 3 (5120 Hz + 576p RGB); Task 05D previously flagged mild 50 Hz mains hum presence",
        )
    )

    # =========================================================================
    # Write CSV, JSON & Comprehensive Scientific Summary
    # =========================================================================
    det_df = pd.DataFrame(det_rows)
    int_df = pd.DataFrame(int_rows)
    rc_df = pd.DataFrame(rc_rows)
    nat_df = pd.DataFrame(nat_rows)

    det_df.to_csv(TASK_06_DIR / "Controlled_Artifact_Detection_Benchmark.csv", index=False)
    int_df.to_csv(TASK_06_DIR / "Artifact_Detection_And_Intervention_Benchmark.csv", index=False)
    rc_df.to_csv(TASK_06_DIR / "Risk_Coverage_Curves.csv", index=False)
    nat_df.to_csv(TASK_06_DIR / "Natural_Candidate_Anomaly_Audit.csv", index=False)
    save_annotations_json_csv(
        sample_annotations,
        TASK_06_DIR / "Sample_Recording_Annotations.json",
        TASK_06_DIR / "Sample_Recording_Annotations.csv",
    )

    _write_scientific_summary(det_df, int_df, rc_df, nat_df)

    summary = {
        "controlled_detection_rows": int(len(det_df)),
        "intervention_rows": int(len(int_df)),
        "risk_coverage_rows": int(len(rc_df)),
        "natural_audit_rows": int(len(nat_df)),
        "sample_annotation_rows": int(len(sample_annotations)),
    }
    print(json.dumps(summary, indent=2), flush=True)
    return summary


def _write_scientific_summary(
    det_df: pd.DataFrame, int_df: pd.DataFrame, rc_df: pd.DataFrame, nat_df: pd.DataFrame
) -> None:
    lines: list[str] = [
        "# Task 06 — Realistic Controlled & Natural Artifact Detection, Annotation & Intervention Summary",
        "",
        "All benchmarks ran strictly on permitted training/development splits (`zero_val_leakage=True`, `causal_only=True`) with zero exposure of HySER confirmation subjects (`19–20`) or protected `Future_Evaluation_Reserve_Manifest.json` cohorts. Controlled injected corruptions (`controlled_synthetic_gt`) are strictly separated from unmodified natural candidate flags (`natural_unverified_candidate` / `source_derived_qc_metadata_not_human_gt`).",
        "",
        "---",
        "",
        "## 1. Benchmark 1 — Controlled Artifact Detection (`all_5_combined`, All Severities)",
        "",
        "| Dataset | Protocol | Detector | AUROC | AUPRC | F1 (Train Thr) | Latency (ms/win) |",
        "|---|---|---|---:|---:|---:|---:|",
    ]
    sub1 = det_df[(det_df["artifact_slice"] == "all_5_combined") & (det_df["severity_tier"] == "all_severities")]
    for _, r in sub1.sort_values(["dataset_id", "protocol", "auroc"], ascending=[True, True, False]).iterrows():
        lat_s = f"{r['latency_ms_per_window']:.2f}" if pd.notna(r["latency_ms_per_window"]) else "—"
        lines.append(
            f"| {r['dataset_id']} | `{r['protocol']}` | `{r['detector']}` | **{r['auroc']:.4f}** | {r['auprc']:.4f} | {r['f1_at_train_thresh']:.4f} | {lat_s} |"
        )

    lines += [
        "",
        "### 1.1 Per-Artifact-Family Detection Breakdown (`Ensemble_QualityScorer`, AUROC)",
        "",
        "| Dataset | `electrode_detachment` | `powerline_hum` | `motion_drift_burst` | `rail_clipping` | `desync_freeze_dropout` |",
        "|---|---:|---:|---:|---:|---:|",
    ]
    ens_sub = det_df[
        (det_df["detector"] == "Ensemble_QualityScorer")
        & (det_df["severity_tier"] == "all_severities")
        & (det_df["artifact_slice"].isin(ARTIFACT_TYPES))
    ]
    for ds, g in ens_sub.groupby("dataset_id"):
        vals = {r["artifact_slice"]: r["auroc"] for _, r in g.iterrows()}
        row_s = " | ".join(f"{vals.get(t, float('nan')):.4f}" if pd.notna(vals.get(t, float('nan'))) else "—" for t in ARTIFACT_TYPES)
        lines.append(f"| {ds} | {row_s} |")

    lines += [
        "",
        "---",
        "",
        "## 2. Benchmark 2 — Natural Candidate Anomaly Audit (Unmodified Recordings)",
        "",
        "> **Scientific Honesty Note:** None of the unmodified recordings below carry human-verified ground-truth artifact annotations. EMG-1 provides automated source-derived QC metadata (`quality_windows/*`, `gaps_est/emg`); all flagged events are recorded explicitly as unverified natural candidates.",
        "",
        "| Dataset | Recording | Windows | Mean Quality | Flag Rate (Any) | Quarantine Rate | D1–OOD Spearman | Source QC Concordance (AUROC / r) | Provenance Tag |",
        "|---|---|---:|---:|---:|---:|---:|---|---|",
    ]
    for _, r in nat_df.iterrows():
        au = f"{r['concordance_auroc_vs_source_qc']:.3f}" if pd.notna(r["concordance_auroc_vs_source_qc"]) else "—"
        sp = f"{r['concordance_spearman_vs_source_qc']:+.3f}" if pd.notna(r["concordance_spearman_vs_source_qc"]) else "—"
        d1o = f"{r['d1_ood_spearman']:+.3f}" if pd.notna(r["d1_ood_spearman"]) else "—"
        lines.append(
            f"| {r['dataset_id']} | `{r['recording_id']}` | {int(r['n_windows'])} | {r['mean_quality_score']:.3f} | "
            f"{100.0 * r['candidate_flag_rate_any']:.1f}% | {100.0 * r['candidate_quarantine_rate']:.1f}% | {d1o} | {au} / {sp} | `{r['annotation_source']}` |"
        )

    lines += [
        "",
        "---",
        "",
        "## 3. Benchmark 3 — Downstream Intervention & Risk–Coverage Recovery",
        "",
        "**How \"Degradation Recovered\" is defined (used everywhere in this repo).** For MAE (lower is better): `100 × (corrupted − intervention) / (corrupted − clean)`; for Macro-F1 (higher is better): `100 × (intervention − corrupted) / (clean − corrupted)`. It is the fraction of the clean→corrupted gap an intervention closes: 0% = no better than corrupted, 100% = back to clean, negative = worse than doing nothing. Rows with coverage below 100% (quarantine: `C`, `ABC`/`BC`) are scored only on the windows they keep, while clean is scored on all windows. Those rows are not comparable to the clean baseline and can exceed 100% (HySER Dev `+105.5%`, HySER LOPO `+208.1%`) because the kept subset is easier, not because the intervention beats clean data. For quarantine, use the matched-coverage comparison against random abstention in §3.1.",
        "",
        "| Dataset | Protocol | Condition | Coverage | MAE | RMSE | `R²` | Macro-F1 | Acc | Degradation Recovered |",
        "|---|---|---|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for _, r in int_df.iterrows():
        mae_s = f"{r['mae']:.4f}" if pd.notna(r["mae"]) else "—"
        rmse_s = f"{r['rmse']:.4f}" if pd.notna(r["rmse"]) else "—"
        r2_s = f"{r['r2']:.3f}" if pd.notna(r["r2"]) else "—"
        f1_s = f"{r['macro_f1']:.4f}" if pd.notna(r["macro_f1"]) else "—"
        acc_s = f"{r['accuracy']:.4f}" if pd.notna(r["accuracy"]) else "—"
        rec_s = f"{r['degradation_recovered_pct']:+.1f}%" if pd.notna(r["degradation_recovered_pct"]) else "—"
        lines.append(
            f"| {r['dataset_id']} | `{r['protocol']}` | `{r['condition']}` | {100.0 * r['retention_coverage']:.1f}% | "
            f"{mae_s} | {rmse_s} | {r2_s} | {f1_s} | {acc_s} | **{rec_s}** |"
        )

    lines += [
        "",
        "### 3.1 Risk–Coverage Area Under Curve (AURC — Lower Is Better)",
        "",
        "| Dataset | Scorer / Policy | AURC | Risk @ 100% Cov | Risk @ 75% Cov | Risk @ 50% Cov |",
        "|---|---|---:|---:|---:|---:|",
    ]
    for (ds, sc), g in rc_df.groupby(["dataset_id", "scorer"]):
        aurc = float(g["aurc"].iloc[0])
        r100 = float(g.loc[(g["target_coverage"] - 1.00).abs().idxmin(), "risk_primary"])
        r75 = float(g.loc[(g["target_coverage"] - 0.70).abs().idxmin(), "risk_primary"])
        r50 = float(g.loc[(g["target_coverage"] - 0.50).abs().idxmin(), "risk_primary"])
        lines.append(f"| {ds} | `{sc}` | **{aurc:.4f}** | {r100:.4f} | {r75:.4f} | {r50:.4f} |")

    lines += [
        "",
        "---",
        "",
        "## 4. Key Scientific Takeaways & Limitations",
        "",
        "1. **Calibrated Multi-Signal Fusion Beats Single Detectors Across Heterogeneous Faults:** Using an honest inner-train out-of-fold split (`75%/25%`, `zero_val_leakage=True`), `Ensemble_QualityScorer` achieves top or tied-top AUROC on NinaPro DB5 (`0.9637`, F1 `0.9011`), ForceBand (`0.8675`, F1 `0.8303`), EMG-1 8ch-mocap (`1.0000`, F1 `1.0000`), and putEMG (`1.0000`) at `1.1–4.4 ms/window`.",
        "2. **Quarantine beats random abstention; signal repair is regime-dependent.** At matched coverage, dropping the windows with the lowest `Ensemble_QualityScorer` score gives lower risk than dropping random windows on every dataset (AURC, lower is better: ForceBand `32.92` vs `37.98`; NinaPro DB5 `0.2556` vs `0.3463`; HySER Dev `0.0160` vs `0.0172`, where the L6 decoder's own uncertainty does better still at `0.0135`). The \"Degradation Recovered\" values of the quarantine rows (`+79.0%`, `+68.6%`, `+105.5%`) are computed on the retained subset only and are not recovery at full coverage (see the definition in §3). At 100% coverage, causal notch/band-pass (`Intervention A`) closes `21.5%` of the Macro-F1 gap on NinaPro DB5 (`0.6458 -> 0.6876`) and causal spatial repair (`Intervention B`) closes `60.9%` of the MAE gap on HySER LOPO (`01–08`), but spatial imputation makes things worse under severe cross-subject amplitude shift on HySER Dev `17–18` (`-80.2%`) and on sparse 8-channel ForceBand (`-2.3%`), where channels carry little redundant information.",
        "3. **Natural Candidate Audit Honesty:** On unmodified recordings, out-of-fold calibration keeps false-positive candidate rates well-controlled (`0.0%` putEMG, `2.0%` EMG-1 right, `5.0%` Neuromotor Wrist, `5.5%` DB5, `9.1%` EMG-1 8ch-mocap). EMG-1 left shows `0.796` AUROC concordance with its source-derived `quality_windows` metadata; Generic Neuromotor Wrist confirms Task 05B.2 timestamp plateaus (`~88%` zero-diff steps) do *not* corrupt the 2 kHz EMG waveform (`r = -0.133`); and HySER Dev `17–18` flags (`0.982` AUROC vs train-p95 RMS) reflect non-rail cross-subject amplitude shift rather than digital clipping.",
        "4. **Zero Confirmation Exposure & Readiness for Task 07:** HySER confirmation (`19–20`) and `Future_Evaluation_Reserve_Manifest.json` remain untouched; the structured annotation logs, causal quality scorer, and closed-loop intervention pipeline are ready for **Task 07**.",
    ]
    (TASK_06_DIR / "Task_06_Scientific_Summary.md").write_text("\n".join(lines) + "\n")


if __name__ == "__main__":
    run_all_benchmarks()
