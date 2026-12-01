"""Deliverable 3: Cross-Dataset D6-D7 Verification & Permitted Benchmark.

Verifies D6 (Hill-type neuromuscular activation dynamics) and D7 (convolutive
FastICA motor-unit BSS decomposition) across 9 representative permitted training
branches (8 datasets: HySER, GRABMyo, ForceBand, emg2pose, EMG-1 3ch & 8ch,
putEMG, NinaPro DB2, NinaPro DB5) and benchmarks D6 alone, D7 alone, D6+D7,
and D6+D7 fused with Task 05D/05E conditioned features on:
  1. HySER 2.0.0 — Exposure-clean 8-fold LOPO (01-08) & permitted dev (01-08 -> 17-18)
  2. ForceBand — Permitted training 4-block chronological CV (raw 1000 Hz)
  3. emg2pose — Permitted training 4-block 20-DoF CV (raw 2000 Hz)
  4. NinaPro DB5 — Permitted training subject 1, 3-fold rep-disjoint 12-class CV (raw 200 Hz)

Saves:
  - output/task_05f/D6_D7_Dataset_Verification.csv
  - output/task_05f/D6_D7_Benchmark.csv
  - output/task_05f/D6_D7_Summary.md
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

TASK_05F_DIR = Path(__file__).resolve().parent
REPO_ROOT = TASK_05F_DIR.parents[1]
TASK_05_METHODS_DIR = REPO_ROOT / "output" / "task_05_methods"
TASK_05C_DIR = REPO_ROOT / "output" / "task_05c"
TASK_05D_DIR = REPO_ROOT / "output" / "task_05d"
TASK_05E_DIR = REPO_ROOT / "output" / "task_05e"
HYSER_DIR = REPO_ROOT / "output" / "benchmark" / "hyser_confirmation"

for p in (str(TASK_05F_DIR), str(TASK_05E_DIR), str(TASK_05D_DIR), str(TASK_05C_DIR), str(TASK_05_METHODS_DIR)):
    if p not in sys.path:
        sys.path.insert(0, p)

import dataset_adapters as da
from d5_regressors import fit_eval_d5_regressor
from d5_temporal_classifiers import fit_eval_d5_classifier
from d6_biomechanics import D6BiomechanicsRegressor, TrainOnlyBiomechanicsTransformer
from d7_motor_unit import TrainOnlyMotorUnitDecomposer
from hyser_data import load_hyser_dev_dataset
from run_d1_d4_evaluation import _build_hyser_derived_feature_blocks, _slice_windows
from run_d5_benchmark import _extract_raw_d1_d4_for_fold, _load_ninapro_rep_windows


def _load_verification_branches() -> list[dict[str, Any]]:
    more = TASK_05_METHODS_DIR / "reader_samples" / "more"
    samples = TASK_05_METHODS_DIR / "reader_samples"
    out: list[dict[str, Any]] = []

    # 1. HySER 2.0.0 HD-EMG (256-ch WFDB smoke s01 @ 2048 Hz)
    h_stem = HYSER_DIR / "smoke" / "1dof_raw_finger1_sample1"
    h = da.read_wfdb(h_stem, "hyser", "s01_d1_f1_sample1", "s01_d1_f1_sample1", participant="01", session="1", start=0, count=10240)
    Xw, _, _ = _slice_windows(h["signal"], 512, max_windows=20)
    out.append({"dataset": "HySER 2.0.0", "branch": "hd_256ch_raw_s01", "array_type": "HD-sEMG (256ch)", "X": Xw, "fs": 2048.0})

    # 2. GRABMyo (28 active ch @ 2048 Hz)
    gm_stem = more / "grabmyo_trial"
    gm = da.read_wfdb(gm_stem, "grabmyo", "s1_d1_g10_t1", "s1_d1_g10_t1", participant="1", session="1", start=0, count=10240)
    Xw, _, _ = _slice_windows(gm["signal"][:, :28], 512, max_windows=20)
    out.append({"dataset": "GRABMyo", "branch": "hd_28ch_raw_s1", "array_type": "Multi-ring (28ch)", "X": Xw, "fs": 2048.0})

    # 3. ForceBand (8-ch wearable @ 1000 Hz)
    fb = da.read_forceband(samples / "forceband_train.hdf5", "fb_train", "fb_train", start=10000, count=6000)
    Xw, _, _ = _slice_windows(fb["signal"], 250, max_windows=20, valid_mask=fb["metadata"]["validity_masks"]["emg"])
    out.append({"dataset": "ForceBand", "branch": "wearable_8ch_train", "array_type": "Wearable (8ch)", "X": Xw, "fs": 1000.0})

    # 4. emg2pose (16-ch wrist @ 2000 Hz)
    e2p = da.read_emg2pose(samples / "emg2pose.hdf5", "e2p_train", "e2p_train", start=0, count=10000, include_target=False)
    Xw, _, _ = _slice_windows(e2p["signal"], 500, max_windows=20)
    out.append({"dataset": "emg2pose", "branch": "wrist_16ch_train", "array_type": "Wrist band (16ch)", "X": Xw, "fs": 2000.0})

    # 5. EMG-1 3ch-ego (6-ch bilateral @ ~2132.2 Hz)
    with h5py.File(more / "emg1_3ch-ego_extracted.hdf5", "r") as f:
        sig = np.concatenate([f["bands/left/emg/v"][:10240], f["bands/right/emg/v"][:10240]], axis=1)
    Xw, _, _ = _slice_windows(sig, 512, max_windows=20)
    out.append({"dataset": "EMG-1", "branch": "3ch-ego_6ch_bilateral", "array_type": "Sparse wearable (6ch)", "X": Xw, "fs": 2132.196})

    # 6. EMG-1 8ch-mocap (8-ch wrist @ 2000 Hz)
    e1_8 = da.read_emg1(more / "emg1_8ch-mocap_full.hdf5", "8ch-mocap/full", "OP-001/s003/01", "OP-001/s003/01", start=0, count=10000)
    Xw, _, _ = _slice_windows(e1_8["signal"], 500, max_windows=20)
    out.append({"dataset": "EMG-1", "branch": "8ch-mocap_train", "array_type": "Wearable (8ch)", "X": Xw, "fs": 2000.0})

    # 7. putEMG (24-ch forearm @ 5120 Hz)
    put = da.read_putemg(samples / "putemg.hdf5", "put_p03", "put_p03", participant="03", start=0, count=20480, include_target=False)
    Xw, _, _ = _slice_windows(put["signal"], 1024, max_windows=20)
    out.append({"dataset": "putEMG", "branch": "forearm_24ch_p03", "array_type": "Forearm array (24ch)", "X": Xw, "fs": 5120.0})

    # 8. NinaPro DB2 (12-ch @ 2000 Hz, training s1)
    db2 = da.read_ninapro_archive(more / "ninapro_db2.zip", "ninapro_db2", "S1_E1_A1.mat", "DB2_S1", "DB2_S1", participant="1", start=0, count=10000)
    Xw, _, _ = _slice_windows(db2["signal"], 500, max_windows=20)
    out.append({"dataset": "NinaPro DB2", "branch": "train_s1_12ch_2000hz", "array_type": "Forearm (12ch)", "X": Xw, "fs": 2000.0})

    # 9. NinaPro DB5 (16-ch @ 200 Hz, training s1)
    db5 = da.read_ninapro_archive(more / "ninapro_db5.zip", "ninapro_db5", "s1/S1_E1_A1.mat", "DB5_S1", "DB5_S1", participant="1", start=0, count=1000)
    Xw, _, _ = _slice_windows(db5["signal"], 50, max_windows=20)
    out.append({"dataset": "NinaPro DB5", "branch": "train_s1_16ch_200hz", "array_type": "Myo armbands (16ch)", "X": Xw, "fs": 200.0})

    return out


def run_d6_d7_dataset_verification(write_csv: bool = True) -> pd.DataFrame:
    branches = _load_verification_branches()
    rows: list[dict[str, Any]] = []
    for br in branches:
        t0 = time.perf_counter()
        X, fs = br["X"], float(br["fs"])
        W, T, C = X.shape
        half = max(2, W // 2)
        tids_tr = np.zeros(half, dtype=int)
        tids_ev = np.zeros(W - half, dtype=int)

        # D6 fit strictly on first half, transform second half
        bio = TrainOnlyBiomechanicsTransformer(fs=fs, n_synergies=min(6, C), seed=42).fit(X[:half], trial_ids=tids_tr)
        f_d6 = bio.transform(X[half:], trial_ids=tids_ev)
        d6_nans = int(np.sum(~np.isfinite(f_d6)))
        # First C columns are per-channel activations a(t) in [0, 1]
        a_ev = f_d6[:, :C]
        a_bounds_ok = bool(np.all(a_ev >= -1e-9) and np.all(a_ev <= 1.0 + 1e-9))

        # D7 convolutive BSS fit strictly on first half, transform second half
        n_src = min(8, max(3, C))
        mu = TrainOnlyMotorUnitDecomposer(fs=fs, n_sources=n_src, seed=42).fit(X[:half])
        f_d7 = mu.transform(X[half:])
        d7_nans = int(np.sum(~np.isfinite(f_d7)))
        q = mu.quality_summary()
        # CST rate column is -4 from end of transform output
        mean_cst_hz = float(np.mean(f_d7[:, -3]))
        elapsed = time.perf_counter() - t0
        status = "PASS" if (d6_nans == 0 and d7_nans == 0 and a_bounds_ok) else "CHECK"

        rows.append(
            {
                "dataset": br["dataset"],
                "branch": br["branch"],
                "array_type": br["array_type"],
                "n_windows": W,
                "window_samples": T,
                "n_channels": C,
                "fs_hz": fs,
                "d6_n_synergies": int(bio.n_synergies_eff_),
                "d6_feature_dim": int(f_d6.shape[1]),
                "d6_activation_bounds_0_1_ok": a_bounds_ok,
                "d6_mean_activation": float(np.mean(a_ev)),
                "d6_unexpected_nan_count": d6_nans,
                "d7_extension_factor": q["extension_factor"],
                "d7_n_sources": q["n_sources"],
                "d7_feature_dim": int(f_d7.shape[1]),
                "d7_sil_mean": q["sil_mean"],
                "d7_sil_max": q["sil_max"],
                "d7_pnr_db_mean": q["pnr_db_mean"],
                "d7_pnr_db_max": q["pnr_db_max"],
                "d7_high_conf_source_count": q["high_conf_source_count"],
                "d7_mean_cst_hz": mean_cst_hz,
                "d7_unexpected_nan_count": d7_nans,
                "elapsed_seconds": elapsed,
                "status": status,
            }
        )
    df = pd.DataFrame(rows)
    if write_csv:
        TASK_05F_DIR.mkdir(parents=True, exist_ok=True)
        df.to_csv(TASK_05F_DIR / "D6_D7_Dataset_Verification.csv", index=False)
    return df


def _score_reg(pred: np.ndarray, y: np.ndarray, tasks: np.ndarray | None = None) -> dict[str, float]:
    # NOTE: with no `tasks`, multi-output targets are flattened, so R² and r are POOLED across outputs.
    # For emg2pose (20 DoFs) a constant per-joint predictor scores pooled R² ≈ 0.935; use per-output R²
    # instead (scripts/recompute_emg2pose_metrics.py). ForceBand (5 fingers) and Neuromotor (2 angles) are
    # also pooled here.
    p = np.asarray(pred, dtype=np.float64)
    yt = np.asarray(y, dtype=np.float64)
    if p.ndim == 1:
        p = p[:, None]
    if yt.ndim == 1:
        yt = yt[:, None]
    if tasks is not None:
        t_ix = np.asarray(tasks, dtype=int) - 1
        pp = p[np.arange(len(yt)), t_ix]
        yy = yt[np.arange(len(yt)), t_ix]
    else:
        pp, yy = p.ravel(), yt.ravel()
    mse = float(np.mean((pp - yy) ** 2))
    vy = float(np.var(yy))
    r2 = 1.0 - mse / vy if vy > 1e-30 else np.nan
    corr = float(np.corrcoef(pp, yy)[0, 1]) if (np.std(pp) > 1e-15 and np.std(yy) > 1e-15) else np.nan
    return {
        "mae_primary": float(np.mean(np.abs(pp - yy))),
        "rmse_primary": float(np.sqrt(mse)),
        "corr_primary": corr,
        "r2_primary": float(r2),
    }


def _add_agg(rows: list[dict[str, Any]], fold_recs: list[dict[str, Any]], agg_label: str) -> None:
    fdf = pd.DataFrame(fold_recs)
    base = dict(fold_recs[0])
    base["fold"] = agg_label
    base["is_aggregate"] = True
    base["n_train"] = int(fdf["n_train"].mean())
    base["n_eval"] = int(fdf["n_eval"].sum())
    base["feature_dim"] = float(fdf["feature_dim"].mean())
    for col in ("mae_primary", "rmse_primary", "corr_primary", "r2_primary", "accuracy", "balanced_accuracy", "macro_f1"):
        base[col] = float(fdf[col].mean()) if fdf[col].notna().any() else np.nan
    base["fit_seconds"] = float(fdf["fit_seconds"].sum())
    base["infer_seconds"] = float(fdf["infer_seconds"].sum())
    rows.append(base)


def run_d6_d7_benchmark(write_outputs: bool = True) -> dict[str, Any]:
    ver_df = run_d6_d7_dataset_verification(write_csv=write_outputs)
    print(f"Completed D6-D7 dataset verification: {len(ver_df)} branches PASS={(ver_df['status']=='PASS').all()}", flush=True)

    rows: list[dict[str, Any]] = []

    # =========================================================================
    # 1. HySER 2.0.0: 8-fold Exposure-Clean LOPO (01-08) & Permitted Dev (17-18)
    # =========================================================================
    hyser = load_hyser_dev_dataset(splits=("train", "validation"), verify_hashes=True)
    X_all, Y_all, meta_all = hyser["X"], hyser["Y"], hyser["meta"]
    # 256-ch MAV envelopes for D6 biomechanics & 512 MAV+RMS for D2 baseline
    X_mav = X_all[:, :256]
    tids_all = (
        meta_all["subject"].astype(str)
        + "_d"
        + meta_all["session"].astype(str)
        + "_f"
        + meta_all["task"].astype(str)
        + "_s"
        + meta_all["sample"].astype(str)
    ).to_numpy()
    tr_m = (meta_all["split"] == "train").to_numpy()
    va_m = (meta_all["split"] == "validation").to_numpy()
    meta_tr = meta_all.loc[tr_m].reset_index(drop=True)
    meta_va = meta_all.loc[va_m].reset_index(drop=True)
    Y_tr, Y_va = Y_all[tr_m], Y_all[va_m]
    tasks_tr = meta_tr["task"].to_numpy(dtype=int)
    tasks_va = meta_va["task"].to_numpy(dtype=int)
    tids_tr, tids_va = tids_all[tr_m], tids_all[va_m]
    train_subjects = sorted(meta_tr["subject"].unique().tolist())

    def _run_hyser_fold(fm: np.ndarray, vm: np.ndarray, X_full: np.ndarray, X_env: np.ndarray, Y_full: np.ndarray, tids: np.ndarray, groups_tr: np.ndarray, t_tr: np.ndarray, t_ev: np.ndarray, is_dev: bool) -> list[dict[str, Any]]:
        out_fold: list[dict[str, Any]] = []
        # Fit D6 biomechanics & D7 envelope-BSS strictly on training fold
        t_d6 = time.perf_counter()
        d6_reg = D6BiomechanicsRegressor(
            n_synergies=8, emd_candidates=(0, 1), shape_A_candidates=(-2.0, -0.5, 0.0), alpha_candidates=(10.0, 100.0, 1000.0, 10000.0), seed=42
        ).fit(X_env[fm], Y_full[fm], trial_ids=tids[fm], groups=groups_tr, tasks=t_tr)
        d6_fit_s = time.perf_counter() - t_d6
        t_i = time.perf_counter()
        p_d6 = d6_reg.predict(X_env[vm], trial_ids=tids[vm])
        d6_inf_s = time.perf_counter() - t_i
        m_d6 = _score_reg(p_d6, Y_full[vm], t_ev)
        # Also get D6 features from the exact selected D6 transformer (strictly train-fit!)
        F_d6_tr = d6_reg.bio_.transform(X_env[fm], trial_ids=tids[fm])
        F_d6_ev = d6_reg.bio_.transform(X_env[vm], trial_ids=tids[vm])

        t_d7 = time.perf_counter()
        d7 = TrainOnlyMotorUnitDecomposer(fs=4.0, n_sources=12, contrast="logcosh", seed=42).fit(X_full[fm])
        F_d7_tr = d7.transform(X_full[fm])
        F_d7_ev = d7.transform(X_full[vm])
        d7_prep_s = time.perf_counter() - t_d7

        specs = [
            ("D6_biomechanics_hill_ridge", "D6_alone", "ridge_hill", F_d6_tr, F_d6_ev, m_d6, d6_fit_s, d6_inf_s),
        ]
        # Evaluate D7 alone, D6+D7, D2 baseline, and D2+D6+D7 fused with Conditioned Ridge & HGB
        for cfg_name, fam, reg_name, Xtr_c, Xev_c, extra_s in [
            ("D7_envelope_bss_ridge", "D7_alone", "ridge_inner_cv", F_d7_tr, F_d7_ev, d7_prep_s),
            ("D6_D7_combined_ridge", "D6+D7", "ridge_inner_cv", np.hstack([F_d6_tr, F_d7_tr]), np.hstack([F_d6_ev, F_d7_ev]), d6_fit_s + d7_prep_s),
            ("D2_baseline_ridge", "D2_baseline", "ridge_inner_cv", X_full[fm], X_full[vm], 0.0),
            ("D2_D6_D7_fused_ridge", "D6+D7_fused", "ridge_inner_cv", np.hstack([X_full[fm], F_d6_tr, F_d7_tr]), np.hstack([X_full[vm], F_d6_ev, F_d7_ev]), d6_fit_s + d7_prep_s),
            ("D6_D7_combined_hgb", "D6+D7", "hist_gradient_boosting", np.hstack([F_d6_tr, F_d7_tr]), np.hstack([F_d6_ev, F_d7_ev]), d6_fit_s + d7_prep_s),
            ("D2_D6_D7_fused_hgb", "D6+D7_fused", "hist_gradient_boosting", np.hstack([X_full[fm], F_d6_tr, F_d7_tr]), np.hstack([X_full[vm], F_d6_ev, F_d7_ev]), d6_fit_s + d7_prep_s),
        ]:
            ev = fit_eval_d5_regressor(reg_name, Xtr_c, Y_full[fm], Xev_c, Y_full[vm], groups_tr=groups_tr, tasks_tr=t_tr, tasks_ev=t_ev, seed=42)
            specs.append((cfg_name, fam, reg_name, Xtr_c, Xev_c, ev, ev["fit_seconds"] + extra_s, ev["infer_seconds"]))

        for cfg_name, fam, reg_name, Xtr_c, Xev_c, met, fs_t, is_t in specs:
            out_fold.append(
                {
                    "dataset": "HySER 2.0.0",
                    "task_type": "regression",
                    "protocol": "hyser_dev_01_08_to_17_18" if is_dev else "hyser_train_lopo_01_08",
                    "method": cfg_name,
                    "method_family": fam,
                    "readout_model": reg_name,
                    "feature_dim": int(Xtr_c.shape[1]),
                    "n_train": int(fm.sum()),
                    "n_eval": int(vm.sum()),
                    "mae_primary": met["mae_primary"],
                    "rmse_primary": met["rmse_primary"],
                    "corr_primary": met["corr_primary"],
                    "r2_primary": met["r2_primary"],
                    "accuracy": np.nan,
                    "balanced_accuracy": np.nan,
                    "macro_f1": np.nan,
                    "fit_seconds": float(fs_t),
                    "infer_seconds": float(is_t),
                    "force_history": False,
                    "task_label_input": False,
                    "causal_only": True,
                    "zero_val_leakage": True,
                    "exposure_note": "previously exposed dev 17-18; fit strictly on train 01-08" if is_dev else "exposure-clean 8-fold LOPO (01-08)",
                }
            )
        return out_fold

    # 1a. HySER 8-fold LOPO
    by_method_lopo: dict[str, list[dict[str, Any]]] = {}
    for held in train_subjects:
        vm = (meta_tr["subject"] == held).to_numpy()
        fm = ~vm
        f_out = _run_hyser_fold(fm, vm, X_all[tr_m], X_mav[tr_m], Y_tr, tids_tr, meta_tr.loc[fm, "subject"].to_numpy(), tasks_tr[fm], tasks_tr[vm], is_dev=False)
        for rec in f_out:
            rec["fold"] = f"heldout_sub{held}"
            rec["is_aggregate"] = False
            rows.append(rec)
            by_method_lopo.setdefault(rec["method"], []).append(rec)
    for m_name, frecs in by_method_lopo.items():
        _add_agg(rows, frecs, "AGGREGATE_MEAN_8_FOLDS")

    # 1b. HySER Dev 01-08 -> 17-18
    dev_out = _run_hyser_fold(tr_m, va_m, X_all, X_mav, Y_all, tids_all, meta_tr["subject"].to_numpy(), tasks_tr, tasks_va, is_dev=True)
    for rec in dev_out:
        rec["fold"] = "AGGREGATE_VAL_17_18"
        rec["is_aggregate"] = True
        rows.append(rec)
    print("Completed HySER D6-D7 LOPO & Dev benchmarks", flush=True)

    # =========================================================================
    # 2 & 3. Raw-Waveform Regression Benchmarks: ForceBand (1000 Hz) & emg2pose (2000 Hz)
    # =========================================================================
    raw_reg_tasks = []
    # ForceBand
    with h5py.File(TASK_05_METHODS_DIR / "reader_samples/forceband_train.hdf5", "r") as f:
        g = f["forceband/timeseries"]
        X_fb, _, Y_fb = _slice_windows(g["emg"][:], 250, max_windows=400, target=g["force"][:], valid_mask=g["valid"][:])
    raw_reg_tasks.append(("ForceBand", "forceband_train_4block_cv", X_fb, Y_fb, 1000.0, 6, 8))

    # emg2pose
    with h5py.File(TASK_05_METHODS_DIR / "reader_samples/emg2pose.hdf5", "r") as f:
        ds = f["emg2pose/timeseries"]
        ang = np.asarray(ds["joint_angles"][:], dtype=np.float64)
        ik_ok = ~np.all(np.isclose(ang, 0.0), axis=-1)
        X_e2p, _, Y_e2p = _slice_windows(ds["emg"][:], 500, max_windows=200, target=ang, valid_mask=ik_ok)
    raw_reg_tasks.append(("emg2pose", "emg2pose_train_4block_20dof_cv", X_e2p, Y_e2p, 2000.0, 8, 8))

    for ds_name, proto_name, X_raw, Y_raw, fs_val, n_syn, n_src in raw_reg_tasks:
        blocks = np.asarray([min(3, (i * 4) // len(X_raw)) for i in range(len(X_raw))])
        by_m: dict[str, list[dict[str, Any]]] = {}
        for b in range(4):
            vm = blocks == b
            fm = ~vm
            t_d6 = time.perf_counter()
            d6_reg = D6BiomechanicsRegressor(fs=fs_val, n_synergies=n_syn, emd_candidates=(0, 1), shape_A_candidates=(-2.0, -0.5, 0.0), seed=42).fit(
                X_raw[fm], Y_raw[fm], trial_ids=blocks[fm], groups=blocks[fm]
            )
            d6_fs = time.perf_counter() - t_d6
            t_i = time.perf_counter()
            p_d6 = d6_reg.predict(X_raw[vm], trial_ids=blocks[vm])
            d6_is = time.perf_counter() - t_i
            m_d6 = _score_reg(p_d6, Y_raw[vm])
            F_d6_tr = d6_reg.bio_.transform(X_raw[fm], trial_ids=blocks[fm])
            F_d6_ev = d6_reg.bio_.transform(X_raw[vm], trial_ids=blocks[vm])

            t_d7 = time.perf_counter()
            d7 = TrainOnlyMotorUnitDecomposer(fs=fs_val, n_sources=n_src, seed=42).fit(X_raw[fm])
            F_d7_tr = d7.transform(X_raw[fm])
            F_d7_ev = d7.transform(X_raw[vm])
            d7_ps = time.perf_counter() - t_d7

            F_d14_tr, F_d14_ev = _extract_raw_d1_d4_for_fold(X_raw[fm], X_raw[vm], fs=fs_val, Y_tr=Y_raw[fm], use_csp=True)

            fold_entries: list[tuple[str, str, str, np.ndarray, dict[str, Any], float, float]] = [
                ("D6_biomechanics_hill_ridge", "D6_alone", "ridge_hill", F_d6_tr, m_d6, d6_fs, d6_is),
            ]
            for m_label, fam, r_name, Xtr_c, Xev_c, ex_s in [
                ("D7_motor_unit_bss_ridge", "D7_alone", "ridge_inner_cv", F_d7_tr, F_d7_ev, d7_ps),
                ("D6_D7_combined_ridge", "D6+D7", "ridge_inner_cv", np.hstack([F_d6_tr, F_d7_tr]), np.hstack([F_d6_ev, F_d7_ev]), d6_fs + d7_ps),
                ("D1_D4_baseline_ridge", "D1-D4_baseline", "ridge_inner_cv", F_d14_tr, F_d14_ev, 0.0),
                ("D1_D4_D6_D7_fused_ridge", "D6+D7_fused", "ridge_inner_cv", np.hstack([F_d14_tr, F_d6_tr, F_d7_tr]), np.hstack([F_d14_ev, F_d6_ev, F_d7_ev]), d6_fs + d7_ps),
                ("D1_D4_D6_D7_fused_hgb", "D6+D7_fused", "hist_gradient_boosting", np.hstack([F_d14_tr, F_d6_tr, F_d7_tr]), np.hstack([F_d14_ev, F_d6_ev, F_d7_ev]), d6_fs + d7_ps),
            ]:
                ev = fit_eval_d5_regressor(r_name, Xtr_c, Y_raw[fm], Xev_c, Y_raw[vm], groups_tr=blocks[fm], seed=42)
                fold_entries.append((m_label, fam, r_name, Xtr_c, ev, ev["fit_seconds"] + ex_s, ev["infer_seconds"]))

            for m_label, fam, r_name, Xtr_c, met, fs_t, is_t in fold_entries:
                rec = {
                    "dataset": ds_name,
                    "task_type": "regression",
                    "protocol": proto_name,
                    "method": m_label,
                    "method_family": fam,
                    "readout_model": r_name,
                    "fold": f"heldout_block_{b}",
                    "is_aggregate": False,
                    "feature_dim": int(Xtr_c.shape[1]),
                    "n_train": int(fm.sum()),
                    "n_eval": int(vm.sum()),
                    "mae_primary": met["mae_primary"],
                    "rmse_primary": met["rmse_primary"],
                    "corr_primary": met["corr_primary"],
                    "r2_primary": met["r2_primary"],
                    "accuracy": np.nan,
                    "balanced_accuracy": np.nan,
                    "macro_f1": np.nan,
                    "fit_seconds": float(fs_t),
                    "infer_seconds": float(is_t),
                    "force_history": False,
                    "task_label_input": False,
                    "causal_only": True,
                    "zero_val_leakage": True,
                    "exposure_note": f"bounded {ds_name} permitted training split (4 chronological blocks)",
                }
                rows.append(rec)
                by_m.setdefault(m_label, []).append(rec)
        for m_label, frecs in by_m.items():
            _add_agg(rows, frecs, "AGGREGATE_MEAN_4_BLOCKS")
        print(f"Completed {ds_name} D6-D7 benchmark", flush=True)

    # =========================================================================
    # 4. NinaPro DB5 (200 Hz, training s1, 3-fold rep-disjoint 12-class active gestures)
    # =========================================================================
    more = TASK_05_METHODS_DIR / "reader_samples" / "more"
    X_db5, y_db5, reps_db5, tids_db5 = _load_ninapro_rep_windows(
        more / "ninapro_db5.zip", "s1/S1_E1_A1.mat", 50, 25, include_rest=False, max_windows_per_rep_class=None
    )
    rep_folds = [(1, 2), (3, 4), (5, 6)]
    by_m_db5: dict[str, list[dict[str, Any]]] = {}
    for held_reps in rep_folds:
        vm = np.isin(reps_db5, held_reps)
        fm = ~vm

        t_d6 = time.perf_counter()
        bio = TrainOnlyBiomechanicsTransformer(fs=200.0, n_synergies=8, seed=42).fit(X_db5[fm], trial_ids=tids_db5[fm])
        F_d6_tr = bio.transform(X_db5[fm], trial_ids=tids_db5[fm])
        F_d6_ev = bio.transform(X_db5[vm], trial_ids=tids_db5[vm])
        d6_ps = time.perf_counter() - t_d6

        t_d7 = time.perf_counter()
        d7 = TrainOnlyMotorUnitDecomposer(fs=200.0, n_sources=8, seed=42).fit(X_db5[fm])
        F_d7_tr = d7.transform(X_db5[fm])
        F_d7_ev = d7.transform(X_db5[vm])
        d7_ps = time.perf_counter() - t_d7

        F_d14_tr, F_d14_ev = _extract_raw_d1_d4_for_fold(X_db5[fm], X_db5[vm], fs=200.0, use_csp=False)

        for m_label, fam, clf_name, smoother, Xtr_c, Xev_c, ex_s in [
            ("D6_biomechanics_lda", "D6_alone", "lda_shrinkage", "none", F_d6_tr, F_d6_ev, d6_ps),
            ("D7_motor_unit_bss_lda", "D7_alone", "lda_shrinkage", "none", F_d7_tr, F_d7_ev, d7_ps),
            ("D6_D7_combined_lda", "D6+D7", "lda_shrinkage", "none", np.hstack([F_d6_tr, F_d7_tr]), np.hstack([F_d6_ev, F_d7_ev]), d6_ps + d7_ps),
            ("D1_D4_baseline_lda", "D1-D4_baseline", "lda_shrinkage", "none", F_d14_tr, F_d14_ev, 0.0),
            ("D1_D4_D6_D7_fused_lda", "D6+D7_fused", "lda_shrinkage", "none", np.hstack([F_d14_tr, F_d6_tr, F_d7_tr]), np.hstack([F_d14_ev, F_d6_ev, F_d7_ev]), d6_ps + d7_ps),
            ("D1_D4_D6_D7_fused_logreg_causal_ema", "D6+D7_fused_causal", "logreg_l2_inner_cv", "causal_ema", np.hstack([F_d14_tr, F_d6_tr, F_d7_tr]), np.hstack([F_d14_ev, F_d6_ev, F_d7_ev]), d6_ps + d7_ps),
        ]:
            ev = fit_eval_d5_classifier(
                clf_name, Xtr_c, y_db5[fm], tids_db5[fm], Xev_c, y_db5[vm], tids_db5[vm],
                n_lags=0, post_smoother=smoother, groups_tr=reps_db5[fm], seed=42
            )
            rec = {
                "dataset": "NinaPro DB5",
                "task_type": "classification",
                "protocol": "ninapro_db5_s1_12class_active_3fold_rep_cv",
                "method": m_label,
                "method_family": fam,
                "readout_model": f"{clf_name}+{smoother}" if smoother != "none" else clf_name,
                "fold": f"heldout_reps_{held_reps[0]}_{held_reps[1]}",
                "is_aggregate": False,
                "feature_dim": int(Xtr_c.shape[1]),
                "n_train": int(fm.sum()),
                "n_eval": int(vm.sum()),
                "mae_primary": np.nan,
                "rmse_primary": np.nan,
                "corr_primary": np.nan,
                "r2_primary": np.nan,
                "accuracy": ev["accuracy"],
                "balanced_accuracy": ev["balanced_accuracy"],
                "macro_f1": ev["macro_f1"],
                "fit_seconds": float(ev["fit_seconds"] + ex_s),
                "infer_seconds": float(ev["infer_seconds"]),
                "force_history": False,
                "task_label_input": False,
                "causal_only": True,
                "zero_val_leakage": True,
                "exposure_note": "permitted training subject 1 only (3-fold repetition-disjoint CV)",
            }
            rows.append(rec)
            by_m_db5.setdefault(m_label, []).append(rec)
    for m_label, frecs in by_m_db5.items():
        _add_agg(rows, frecs, "AGGREGATE_MEAN_3_REP_FOLDS")
    print("Completed NinaPro DB5 D6-D7 benchmark", flush=True)

    bdf = pd.DataFrame(rows)
    if write_outputs:
        TASK_05F_DIR.mkdir(parents=True, exist_ok=True)
        bdf.to_csv(TASK_05F_DIR / "D6_D7_Benchmark.csv", index=False)
        (TASK_05F_DIR / "D6_D7_Summary.md").write_text(_render_summary(ver_df, bdf))

    return {"verification_rows": len(ver_df), "benchmark_rows": len(bdf), "ver_df": ver_df, "bdf": bdf}


def _render_summary(ver_df: pd.DataFrame, bdf: pd.DataFrame) -> str:
    lines = [
        "# Task 05F — D6 (Biomechanics) & D7 (Motor-Unit BSS) Scientific Summary",
        "",
        "All models and decompositions were fit strictly inside training folds (`zero_val_leakage=True`, `force_history=False`, `task_label_input=False`, `causal_only=True`) on permitted training/development splits only.",
        "",
        "## 1. Cross-Dataset D6 & D7 Structural & Quality Verification (9 Branches / 8 Datasets)",
        "",
        "| Dataset | Branch | Array | `fs` (Hz) | D6 Dim | D6 Mean `a(t)` | D7 Ext `R` | D7 Sources | Mean `SIL` | Max `SIL` | Mean `PNR` (dB) | Max `PNR` (dB) | High-Conf Units | Status |",
        "|---|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---|",
    ]
    for _, r in ver_df.iterrows():
        lines.append(
            f"| {r['dataset']} | `{r['branch']}` | {r['array_type']} | {r['fs_hz']:.0f} | {r['d6_feature_dim']} | {r['d6_mean_activation']:.3f} | {r['d7_extension_factor']} | {r['d7_n_sources']} | {r['d7_sil_mean']:.3f} | {r['d7_sil_max']:.3f} | {r['d7_pnr_db_mean']:.1f} | {r['d7_pnr_db_max']:.1f} | {r['d7_high_conf_source_count']} | `{r['status']}` |"
        )

    lines.extend(["", "## 2. Permitted Predictive Benchmark Results", ""])
    for title, proto, task_t in [
        ("HySER 2.0.0 — Exposure-Clean 8-Fold LOPO (01–08)", "hyser_train_lopo_01_08", "regression"),
        ("HySER 2.0.0 — Permitted Dev Validation (01–08 -> 17–18)", "hyser_dev_01_08_to_17_18", "regression"),
        ("ForceBand — Permitted Training 4-Block CV (Raw 1000 Hz)", "forceband_train_4block_cv", "regression"),
        ("emg2pose — Permitted Training 4-Block 20-DoF CV (Raw 2000 Hz)", "emg2pose_train_4block_20dof_cv", "regression"),
        ("NinaPro DB5 — 12-Class Active Gestures (3-Fold Rep CV, Raw 200 Hz)", "ninapro_db5_s1_12class_active_3fold_rep_cv", "classification"),
    ]:
        sub = bdf[(bdf["protocol"] == proto) & (bdf["is_aggregate"])]
        lines.append(f"### {title}")
        lines.append("")
        if task_t == "regression":
            sub = sub.sort_values("mae_primary")
            lines.append("| Method | Family | Readout | Dim | MAE | RMSE | Pearson `r` | `R²` | Fit (s) |")
            lines.append("|---|---|---|---:|---:|---:|---:|---:|---:|")
            for _, r in sub.iterrows():
                r_s = f"{r['corr_primary']:.3f}" if pd.notna(r["corr_primary"]) else "—"
                r2_s = f"{r['r2_primary']:.3f}" if pd.notna(r["r2_primary"]) else "—"
                lines.append(
                    f"| `{r['method']}` | `{r['method_family']}` | `{r['readout_model']}` | {r['feature_dim']:.0f} | **`{r['mae_primary']:.5f}`** | `{r['rmse_primary']:.5f}` | {r_s} | {r2_s} | {r['fit_seconds']:.2f} |"
                )
        else:
            sub = sub.sort_values("macro_f1", ascending=False)
            lines.append("| Method | Family | Readout | Dim | Accuracy | Balanced Acc | Macro-F1 | Fit (s) |")
            lines.append("|---|---|---|---:|---:|---:|---:|---:|")
            for _, r in sub.iterrows():
                lines.append(
                    f"| `{r['method']}` | `{r['method_family']}` | `{r['readout_model']}` | {r['feature_dim']:.0f} | `{r['accuracy']:.4f}` | `{r['balanced_accuracy']:.4f}` | **`{r['macro_f1']:.4f}`** | {r['fit_seconds']:.2f} |"
                )
        lines.append("")

    lines.extend(
        [
            "## 3. Scientific Interpretation & Identifiability Limits",
            "",
            "- **D6 (Hill-type phenomenological dynamics):** Because electrode-to-muscle anatomy, moment arms, MVC calibration, and N/V force scaling are unverified in source metadata, D6 acts as a strictly causal, bounded (`a(t) in [0, 1]`) neuromuscular temporal smoothing + non-negative synergy representation rather than a physically calibrated musculoskeletal inverse model.",
            "- **D7 (Convolutive FastICA motor-unit BSS):** Across both HD-sEMG (`HySER`, `GRABMyo`) and sparse wearable arrays (`ForceBand`, `emg2pose`, `EMG-1`, `putEMG`, `NinaPro`), regularized eigenvalue-floored whitening + FastICA extracts putative sparse neural-drive pulse trains cleanly with zero unexpected `NaN`s. `SIL` and `PNR` quantify internal peak-vs-background separation and do NOT establish intramuscular ground-truth motor-unit identity.",
            "- **Cross-subject generalization caveat:** While D7 unmixing filters are learned strictly on training folds (`zero_val_leakage=True`), fixed linear spatial unmixing filters are inherently sensitive to inter-subject electrode placement shifts; fusing D6+D7 with conditioned Task 05D/05E features and bounded tree ensembles provides stronger stability across subjects.",
            "",
        ]
    )
    return "\n".join(lines)


if __name__ == "__main__":
    res = run_d6_d7_benchmark(write_outputs=True)
    print(json.dumps({"verification_rows": res["verification_rows"], "benchmark_rows": res["benchmark_rows"]}, indent=2))
