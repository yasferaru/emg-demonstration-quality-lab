"""Deliverable 3: Cross-Dataset Permitted D5 Classical & Causal Temporal Benchmark.

Evaluates D5 classical regressors, causal temporal lag regressors, and causal
discrete gesture classifiers under strict matched input privileges
(`force_history=False`, `task_label_input=False`, `causal_only=True`,
`zero_val_leakage=True`) across 6 permitted training/development benchmarks:
  1. HySER 2.0.0 — Exposure-clean 8-fold LOPO (01-08) & permitted dev (01-08 -> 17-18)
  2. ForceBand — 4-fold chronological blocks on permitted training recording (raw 1000 Hz)
  3. Generic Neuromotor Wrist — 2-fold cross-recording on 2 permitted training recordings (raw 2000 Hz)
  4. emg2pose — 4-fold chronological blocks on permitted training clip (raw 2000 Hz, 20-DoF)
  5. NinaPro DB5 — 3-fold repetition-disjoint CV (training subject 1, 200 Hz, 12 & 13 classes)
  6. NinaPro DB2 — 3-fold repetition-disjoint CV (training subject 1, 2000 Hz, 17 classes)

Saves:
  - output/task_05e/D5_Classical_Benchmark.csv
  - output/task_05e/D5_Model_Comparison_Summary.md
"""

from __future__ import annotations

import json
import os
import sys
import time
import zipfile
from pathlib import Path
from typing import Any

os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")

import h5py
import numpy as np
import pandas as pd
from scipy.io import loadmat

TASK_05E_DIR = Path(__file__).resolve().parent
REPO_ROOT = TASK_05E_DIR.parents[1]
TASK_05_METHODS_DIR = REPO_ROOT / "output" / "task_05_methods"
TASK_05B2_DIR = REPO_ROOT / "output" / "task_05b2"
TASK_05C_DIR = REPO_ROOT / "output" / "task_05c"
TASK_05D_DIR = REPO_ROOT / "output" / "task_05d"

for p in (str(TASK_05E_DIR), str(TASK_05D_DIR), str(TASK_05C_DIR), str(TASK_05_METHODS_DIR)):
    if p not in sys.path:
        sys.path.insert(0, p)

from d1_signal_integrity import extract_d1_features, flatten_d1_array_features
from d2_time_domain import D2TimeDomainExtractor
from d3_spectral import extract_d3_features, flatten_d3_features
from d4_spatial import (
    TrainOnlyConditionedSpatialFilter,
    extract_d4_intrinsic_features,
    flatten_d4_intrinsic_features,
)
from d5_regressors import (
    D5_REGRESSOR_FAMILIES,
    TrainOnlyConditionedPreprocessor,
    fit_eval_d5_regressor,
)
from d5_temporal_classifiers import (
    build_causal_lag_features,
    fit_eval_d5_classifier,
    verify_causal_lag_boundaries,
)
from hyser_data import load_hyser_dev_dataset
from run_d1_d4_evaluation import _build_hyser_derived_feature_blocks, _slice_windows


def _extract_raw_d1_d4_for_fold(
    X_raw_tr: np.ndarray,
    X_raw_ev: np.ndarray,
    fs: float,
    Y_tr: np.ndarray | None = None,
    use_csp: bool = False,
) -> tuple[np.ndarray, np.ndarray]:
    """Extract raw D1+D2+D3+D4 features fitting D2 deadbands & D4 CSP strictly on train fold."""
    # D1 array-level (keep float-NaN columns intact so TrainOnlyFiniteColumnImputer handles them!)
    d1_tr, _ = flatten_d1_array_features(extract_d1_features(X_raw_tr, fs=fs))
    d1_ev, _ = flatten_d1_array_features(extract_d1_features(X_raw_ev, fs=fs))

    # D2 train-fit deadbands
    d2_ext = D2TimeDomainExtractor(fs=fs).fit(X_raw_tr)
    d2_tr = d2_ext.transform(X_raw_tr)
    d2_ev = d2_ext.transform(X_raw_ev)

    # D3 Welch PSD (keep Nyquist-masked NaN columns intact for train-only imputer!)
    d3_tr, _ = flatten_d3_features(extract_d3_features(X_raw_tr, fs=fs))
    d3_ev, _ = flatten_d3_features(extract_d3_features(X_raw_ev, fs=fs))

    # D4 intrinsic spatial
    d4_tr, _ = flatten_d4_intrinsic_features(extract_d4_intrinsic_features(X_raw_tr))
    d4_ev, _ = flatten_d4_intrinsic_features(extract_d4_intrinsic_features(X_raw_ev))

    tr_parts = [d1_tr, d2_tr, d3_tr, d4_tr]
    ev_parts = [d1_ev, d2_ev, d3_ev, d4_ev]

    if use_csp and Y_tr is not None and X_raw_tr.shape[2] >= 4:
        csp = TrainOnlyConditionedSpatialFilter(
            mode="supervised_csp", n_components=min(6, X_raw_tr.shape[2])
        ).fit(X_raw_tr, Y_tr)
        tr_parts.append(csp.transform(X_raw_tr))
        ev_parts.append(csp.transform(X_raw_ev))

    return np.hstack(tr_parts), np.hstack(ev_parts)


def _eval_causal_lag_on_train_svd(
    base_model: str,
    X_tr: np.ndarray,
    Y_tr: np.ndarray,
    tids_tr: np.ndarray,
    X_ev: np.ndarray,
    Y_ev: np.ndarray,
    tids_ev: np.ndarray,
    n_lags: int = 3,
    groups_tr: np.ndarray | None = None,
    tasks_tr: np.ndarray | None = None,
    tasks_ev: np.ndarray | None = None,
    seed: int = 42,
) -> dict[str, Any]:
    """Fit single-window conditioned SVD strictly on train, stack causal lags within trials, then fit D5 regressor."""
    t0 = time.perf_counter()
    pre = TrainOnlyConditionedPreprocessor(
        clip_z=5.0, use_svd=True, svd_variance_threshold=0.95, svd_max_components=24
    ).fit(X_tr)
    Z_tr = pre.transform(X_tr)
    Z_ev = pre.transform(X_ev)
    Z_tr_lag = build_causal_lag_features(Z_tr, tids_tr, n_lags=n_lags, pad_mode="edge")
    Z_ev_lag = build_causal_lag_features(Z_ev, tids_ev, n_lags=n_lags, pad_mode="edge")
    prep_s = time.perf_counter() - t0

    res = fit_eval_d5_regressor(
        model_name=base_model,
        X_tr=Z_tr_lag,
        Y_tr=Y_tr,
        X_ev=Z_ev_lag,
        Y_ev=Y_ev,
        groups_tr=groups_tr,
        tasks_tr=tasks_tr,
        tasks_ev=tasks_ev,
        seed=seed,
    )
    res["fit_seconds"] = float(res["fit_seconds"] + prep_s)
    return res


def _append_reg_agg(
    rows: list[dict[str, Any]],
    fold_recs: list[dict[str, Any]],
    agg_label: str,
) -> None:
    fdf = pd.DataFrame(fold_recs)
    base = dict(fold_recs[0])
    base.update(
        {
            "fold": agg_label,
            "is_aggregate": True,
            "n_train": int(fdf["n_train"].mean()),
            "n_eval": int(fdf["n_eval"].sum()),
            "effective_dim": float(fdf["effective_dim"].mean()),
            "mae_primary": float(fdf["mae_primary"].mean()),
            "rmse_primary": float(fdf["rmse_primary"].mean()),
            "mae_all_targets": float(fdf["mae_all_targets"].mean()),
            "corr_primary": float(fdf["corr_primary"].mean()) if fdf["corr_primary"].notna().any() else np.nan,
            "r2_primary": float(fdf["r2_primary"].mean()) if fdf["r2_primary"].notna().any() else np.nan,
            "fit_seconds": float(fdf["fit_seconds"].sum()),
            "infer_seconds": float(fdf["infer_seconds"].sum()),
        }
    )
    rows.append(base)


def _append_clf_agg(
    rows: list[dict[str, Any]],
    fold_recs: list[dict[str, Any]],
    agg_label: str,
) -> None:
    fdf = pd.DataFrame(fold_recs)
    base = dict(fold_recs[0])
    base.update(
        {
            "fold": agg_label,
            "is_aggregate": True,
            "n_train": int(fdf["n_train"].mean()),
            "n_eval": int(fdf["n_eval"].sum()),
            "effective_dim": float(fdf["effective_dim"].mean()),
            "accuracy": float(fdf["accuracy"].mean()),
            "balanced_accuracy": float(fdf["balanced_accuracy"].mean()),
            "macro_f1": float(fdf["macro_f1"].mean()),
            "fit_seconds": float(fdf["fit_seconds"].sum()),
            "infer_seconds": float(fdf["infer_seconds"].sum()),
        }
    )
    rows.append(base)


def _load_ninapro_rep_windows(
    zip_path: Path,
    member: str,
    window_samples: int,
    step_samples: int,
    include_rest: bool,
    max_windows_per_rep_class: int | None = None,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Load repetition-labeled windows from permitted NinaPro training subject 1 MAT archive.

    Only retains windows whose samples all belong to a single constant (restimulus, rerepetition)
    segment so class boundaries and repetition splits are 100% pure.
    """
    with zipfile.ZipFile(zip_path) as z:
        with z.open(member) as f:
            d = loadmat(f, variable_names=["emg", "restimulus", "rerepetition"])
    emg = np.asarray(d["emg"], dtype=np.float64)
    stim = np.asarray(d["restimulus"], dtype=int).ravel()
    rep = np.asarray(d["rerepetition"], dtype=int).ravel()

    # Assign contiguous rest segments to their adjacent active repetition (1..6) for clean rep CV
    rep_filled = rep.copy()
    cur_r = 1
    for i in range(len(rep_filled)):
        if rep_filled[i] > 0:
            cur_r = int(rep_filled[i])
        else:
            rep_filled[i] = cur_r

    X_list, y_list, rep_list, tid_list = [], [], [], []
    counts: dict[tuple[int, int], int] = {}
    n = len(emg)
    # Track contiguous segment id for causal trial boundaries
    seg_id = 0
    prev_pair = (-1, -1)
    for s in range(0, n - window_samples + 1, step_samples):
        e = s + window_samples
        st_w = stim[s:e]
        rp_w = rep_filled[s:e]
        if st_w[0] != st_w[-1] or not np.all(st_w == st_w[0]):
            continue
        if rp_w[0] != rp_w[-1] or not np.all(rp_w == rp_w[0]):
            continue
        cls = int(st_w[0])
        r_id = int(rp_w[0])
        if not include_rest and cls == 0:
            continue
        if r_id < 1 or r_id > 6:
            continue
        if max_windows_per_rep_class is not None:
            c_cur = counts.get((r_id, cls), 0)
            if c_cur >= max_windows_per_rep_class:
                continue
            counts[(r_id, cls)] = c_cur + 1
        chunk = emg[s:e]
        if not np.isfinite(chunk).all():
            continue
        pair = (r_id, cls)
        if pair != prev_pair:
            seg_id += 1
            prev_pair = pair
        X_list.append(chunk)
        y_list.append(cls)
        rep_list.append(r_id)
        # Trial ID = (rep_id, seg_id) when active-only, or rep_id for continuous rest+gesture sequence!
        tid_list.append(r_id if include_rest else seg_id)

    return (
        np.stack(X_list, axis=0),
        np.asarray(y_list, dtype=int),
        np.asarray(rep_list, dtype=int),
        np.asarray(tid_list, dtype=int),
    )


def run_d5_benchmark(write_outputs: bool = True) -> dict[str, Any]:
    rows: list[dict[str, Any]] = []

    # =========================================================================
    # 1. HySER 2.0.0: 8-fold Exposure-Clean LOPO (01-08) & Dev (01-08 -> 17-18)
    # =========================================================================
    hyser = load_hyser_dev_dataset(splits=("train", "validation"), verify_hashes=True)
    X_all, Y_all, meta_all = hyser["X"], hyser["Y"], hyser["meta"]
    blocks = _build_hyser_derived_feature_blocks(X_all, meta_all)
    X_d2 = blocks["D2_reconciled_mav_rms"]
    X_d14 = np.hstack(
        [
            blocks["D1_envelope_integrity"],
            blocks["D2_reconciled_mav_rms"],
            blocks["D3_causal_envelope_spectral"],
            blocks["D4_spatial_intrinsic"],
        ]
    )
    tids_all = (
        meta_all["subject"].astype(str)
        + "_d"
        + meta_all["session"].astype(str)
        + "_f"
        + meta_all["task"].astype(str)
        + "_s"
        + meta_all["sample"].astype(str)
    ).to_numpy()

    # Verify causal lag boundary safety on HySER trial structure
    bcheck = verify_causal_lag_boundaries(X_d2[:300, :8], tids_all[:300], n_lags=3)
    assert bcheck["all_passed"], f"Causal lag boundary check failed: {bcheck}"

    tr_m = (meta_all["split"] == "train").to_numpy()
    va_m = (meta_all["split"] == "validation").to_numpy()
    meta_tr = meta_all.loc[tr_m].reset_index(drop=True)
    meta_va = meta_all.loc[va_m].reset_index(drop=True)
    Y_tr, Y_va = Y_all[tr_m], Y_all[va_m]
    tasks_tr = meta_tr["task"].to_numpy(dtype=int)
    tasks_va = meta_va["task"].to_numpy(dtype=int)
    tids_tr, tids_va = tids_all[tr_m], tids_all[va_m]
    train_subjects = sorted(meta_tr["subject"].unique().tolist())

    hyser_runs: list[tuple[str, np.ndarray, list[tuple[str, str, int]]]] = [
        (
            "D2_mav_rms",
            X_d2,
            [(m, fam, 0) for m, fam in D5_REGRESSOR_FAMILIES]
            + [
                ("ridge_inner_cv", "causal_temporal", 3),
                ("hist_gradient_boosting", "causal_temporal", 3),
            ],
        ),
        (
            "D1_D2_D3_D4_combined",
            X_d14,
            [
                ("ridge_inner_cv", "linear_regularized", 0),
                ("elastic_net_inner_cv", "linear_regularized", 0),
                ("pls_inner_cv", "latent_space", 0),
                ("svr_rbf_inner_cv", "kernel_regression", 0),
                ("extra_trees", "tree_ensemble", 0),
                ("hist_gradient_boosting", "tree_ensemble", 0),
                ("ridge_inner_cv", "causal_temporal", 3),
                ("hist_gradient_boosting", "causal_temporal", 3),
            ],
        ),
    ]

    for feat_label, Xf, model_list in hyser_runs:
        Xf_tr, Xf_va = Xf[tr_m], Xf[va_m]
        for model_name, fam, n_lags in model_list:
            disp_name = f"causal_lag{n_lags}_{model_name}" if n_lags > 0 else model_name
            # 1a. Exposure-clean 8-fold LOPO (01-08)
            fold_recs: list[dict[str, Any]] = []
            for held in train_subjects:
                vm = (meta_tr["subject"] == held).to_numpy()
                fm = ~vm
                if n_lags > 0:
                    ev = _eval_causal_lag_on_train_svd(
                        model_name,
                        Xf_tr[fm],
                        Y_tr[fm],
                        tids_tr[fm],
                        Xf_tr[vm],
                        Y_tr[vm],
                        tids_tr[vm],
                        n_lags=n_lags,
                        groups_tr=meta_tr.loc[fm, "subject"].to_numpy(),
                        tasks_tr=tasks_tr[fm],
                        tasks_ev=tasks_tr[vm],
                    )
                else:
                    ev = fit_eval_d5_regressor(
                        model_name,
                        Xf_tr[fm],
                        Y_tr[fm],
                        Xf_tr[vm],
                        Y_tr[vm],
                        groups_tr=meta_tr.loc[fm, "subject"].to_numpy(),
                        tasks_tr=tasks_tr[fm],
                        tasks_ev=tasks_tr[vm],
                    )
                rec = {
                    "dataset": "HySER 2.0.0",
                    "task_type": "regression",
                    "protocol": "hyser_train_lopo_01_08",
                    "feature_set": feat_label,
                    "model": disp_name,
                    "model_family": fam,
                    "n_lags": n_lags,
                    "fold": f"heldout_sub{held}",
                    "is_aggregate": False,
                    "n_train": int(fm.sum()),
                    "n_eval": int(vm.sum()),
                    "effective_dim": ev["effective_dim"],
                    "selected_params": ev["selected_params"],
                    "mae_primary": ev["mae_primary"],
                    "rmse_primary": ev["rmse_primary"],
                    "mae_all_targets": ev["mae_all_targets"],
                    "corr_primary": ev["corr_primary"],
                    "r2_primary": ev["r2_primary"],
                    "accuracy": np.nan,
                    "balanced_accuracy": np.nan,
                    "macro_f1": np.nan,
                    "fit_seconds": ev["fit_seconds"],
                    "infer_seconds": ev["infer_seconds"],
                    "force_history": False,
                    "task_label_input": False,
                    "causal_only": True,
                    "zero_val_leakage": True,
                    "exposure_note": "exposure-clean 8-fold LOPO on HySER train 01-08 only",
                }
                rows.append(rec)
                fold_recs.append(rec)
            _append_reg_agg(rows, fold_recs, "AGGREGATE_MEAN_8_FOLDS")

            # 1b. Permitted dev split (01-08 -> 17-18)
            if n_lags > 0:
                ev_dev = _eval_causal_lag_on_train_svd(
                    model_name,
                    Xf_tr,
                    Y_tr,
                    tids_tr,
                    Xf_va,
                    Y_va,
                    tids_va,
                    n_lags=n_lags,
                    groups_tr=meta_tr["subject"].to_numpy(),
                    tasks_tr=tasks_tr,
                    tasks_ev=tasks_va,
                )
            else:
                ev_dev = fit_eval_d5_regressor(
                    model_name,
                    Xf_tr,
                    Y_tr,
                    Xf_va,
                    Y_va,
                    groups_tr=meta_tr["subject"].to_numpy(),
                    tasks_tr=tasks_tr,
                    tasks_ev=tasks_va,
                )
            rows.append(
                {
                    "dataset": "HySER 2.0.0",
                    "task_type": "regression",
                    "protocol": "hyser_dev_01_08_to_17_18",
                    "feature_set": feat_label,
                    "model": disp_name,
                    "model_family": fam,
                    "n_lags": n_lags,
                    "fold": "AGGREGATE_VAL_17_18",
                    "is_aggregate": True,
                    "n_train": int(len(Y_tr)),
                    "n_eval": int(len(Y_va)),
                    "effective_dim": ev_dev["effective_dim"],
                    "selected_params": ev_dev["selected_params"],
                    "mae_primary": ev_dev["mae_primary"],
                    "rmse_primary": ev_dev["rmse_primary"],
                    "mae_all_targets": ev_dev["mae_all_targets"],
                    "corr_primary": ev_dev["corr_primary"],
                    "r2_primary": ev_dev["r2_primary"],
                    "accuracy": np.nan,
                    "balanced_accuracy": np.nan,
                    "macro_f1": np.nan,
                    "fit_seconds": ev_dev["fit_seconds"],
                    "infer_seconds": ev_dev["infer_seconds"],
                    "force_history": False,
                    "task_label_input": False,
                    "causal_only": True,
                    "zero_val_leakage": True,
                    "exposure_note": "previously exposed dev validation 17-18; fit strictly on train 01-08",
                }
            )
    print("Completed HySER 2.0.0 benchmarks", flush=True)

    # =========================================================================
    # 2. ForceBand (permitted training recording, 4 chronological blocks, raw 1000 Hz)
    # =========================================================================
    fb_path = TASK_05_METHODS_DIR / "reader_samples" / "forceband_train.hdf5"
    with h5py.File(fb_path, "r") as f:
        g = f["forceband/timeseries"]
        emg = np.asarray(g["emg"][:], dtype=np.float64)
        frc = np.asarray(g["force"][:], dtype=np.float64)
        val = np.asarray(g["valid"][:], dtype=bool)
    X_fb_raw, _, Y_fb = _slice_windows(emg, 250, max_windows=400, target=frc, valid_mask=val)
    fb_blocks = np.asarray([min(3, (i * 4) // len(X_fb_raw)) for i in range(len(X_fb_raw))])
    # Precompute fold-clean D1-D4 raw feature matrices for each of the 4 blocks
    fb_fold_feats = {
        b: _extract_raw_d1_d4_for_fold(X_fb_raw[fb_blocks != b], X_fb_raw[fb_blocks == b], fs=1000.0, Y_tr=Y_fb[fb_blocks != b], use_csp=True)
        for b in range(4)
    }
    fb_models = [(m, fam, 0) for m, fam in D5_REGRESSOR_FAMILIES] + [
        ("ridge_inner_cv", "causal_temporal", 3),
        ("hist_gradient_boosting", "causal_temporal", 3),
    ]
    for model_name, fam, n_lags in fb_models:
        disp_name = f"causal_lag{n_lags}_{model_name}" if n_lags > 0 else model_name
        fold_recs = []
        for b in range(4):
            vm = fb_blocks == b
            fm = ~vm
            Xtr_b, Xev_b = fb_fold_feats[b]
            if n_lags > 0:
                ev = _eval_causal_lag_on_train_svd(
                    model_name, Xtr_b, Y_fb[fm], fb_blocks[fm], Xev_b, Y_fb[vm], fb_blocks[vm], n_lags=n_lags, groups_tr=fb_blocks[fm]
                )
            else:
                ev = fit_eval_d5_regressor(model_name, Xtr_b, Y_fb[fm], Xev_b, Y_fb[vm], groups_tr=fb_blocks[fm])
            rec = {
                "dataset": "ForceBand",
                "task_type": "regression",
                "protocol": "forceband_train_4block_cv",
                "feature_set": "D1_D2_D3_D4_raw_1000hz",
                "model": disp_name,
                "model_family": fam,
                "n_lags": n_lags,
                "fold": f"heldout_block_{b}",
                "is_aggregate": False,
                "n_train": int(fm.sum()),
                "n_eval": int(vm.sum()),
                "effective_dim": ev["effective_dim"],
                "selected_params": ev["selected_params"],
                "mae_primary": ev["mae_primary"],
                "rmse_primary": ev["rmse_primary"],
                "mae_all_targets": ev["mae_all_targets"],
                "corr_primary": ev["corr_primary"],
                "r2_primary": ev["r2_primary"],
                "accuracy": np.nan,
                "balanced_accuracy": np.nan,
                "macro_f1": np.nan,
                "fit_seconds": ev["fit_seconds"],
                "infer_seconds": ev["infer_seconds"],
                "force_history": False,
                "task_label_input": False,
                "causal_only": True,
                "zero_val_leakage": True,
                "exposure_note": "bounded ForceBand training recording (4 chronological blocks); zero reserve exposure",
            }
            rows.append(rec)
            fold_recs.append(rec)
        _append_reg_agg(rows, fold_recs, "AGGREGATE_MEAN_4_BLOCKS")
    print("Completed ForceBand benchmarks", flush=True)

    # =========================================================================
    # 3. Generic Neuromotor Wrist (2 distinct permitted training recordings, 2000 Hz)
    # =========================================================================
    nm_files = [
        ("wrist_rec_a", TASK_05_METHODS_DIR / "reader_samples/more/generic_neuromotor_wrist.hdf5"),
        ("wrist_user_000", TASK_05B2_DIR / "wrist_user_000_dataset_000.hdf5.h5"),
    ]
    nm_X_parts, nm_Y_parts, nm_g_parts = [], [], []
    for rec_id, fp in nm_files:
        with h5py.File(fp, "r") as f:
            ds = f["data"]
            s0 = min(100000, max(0, len(ds) - 100000))
            sl = ds[s0 : s0 + 100000]
            Xw, _, Yw = _slice_windows(sl["emg"], 500, max_windows=200, target=sl["wrist_angles"])
        nm_X_parts.append(Xw)
        nm_Y_parts.append(Yw)
        nm_g_parts.extend([rec_id] * len(Xw))
    X_nm_raw = np.concatenate(nm_X_parts, axis=0)
    Y_nm = np.concatenate(nm_Y_parts, axis=0)
    nm_groups = np.asarray(nm_g_parts)
    nm_unique = sorted(set(nm_groups.tolist()))
    nm_fold_feats = {
        g_id: _extract_raw_d1_d4_for_fold(X_nm_raw[nm_groups != g_id], X_nm_raw[nm_groups == g_id], fs=2000.0, Y_tr=Y_nm[nm_groups != g_id], use_csp=True)
        for g_id in nm_unique
    }
    for model_name, fam, n_lags in fb_models:
        disp_name = f"causal_lag{n_lags}_{model_name}" if n_lags > 0 else model_name
        fold_recs = []
        for g_id in nm_unique:
            vm = nm_groups == g_id
            fm = ~vm
            Xtr_g, Xev_g = nm_fold_feats[g_id]
            if n_lags > 0:
                ev = _eval_causal_lag_on_train_svd(
                    model_name, Xtr_g, Y_nm[fm], nm_groups[fm], Xev_g, Y_nm[vm], nm_groups[vm], n_lags=n_lags, groups_tr=None
                )
            else:
                ev = fit_eval_d5_regressor(model_name, Xtr_g, Y_nm[fm], Xev_g, Y_nm[vm], groups_tr=None)
            rec = {
                "dataset": "Generic Neuromotor Wrist",
                "task_type": "regression",
                "protocol": "neuromotor_wrist_2rec_cross_recording_cv",
                "feature_set": "D1_D2_D3_D4_raw_2000hz",
                "model": disp_name,
                "model_family": fam,
                "n_lags": n_lags,
                "fold": f"heldout_{g_id}",
                "is_aggregate": False,
                "n_train": int(fm.sum()),
                "n_eval": int(vm.sum()),
                "effective_dim": ev["effective_dim"],
                "selected_params": ev["selected_params"],
                "mae_primary": ev["mae_primary"],
                "rmse_primary": ev["rmse_primary"],
                "mae_all_targets": ev["mae_all_targets"],
                "corr_primary": ev["corr_primary"],
                "r2_primary": ev["r2_primary"],
                "accuracy": np.nan,
                "balanced_accuracy": np.nan,
                "macro_f1": np.nan,
                "fit_seconds": ev["fit_seconds"],
                "infer_seconds": ev["infer_seconds"],
                "force_history": False,
                "task_label_input": False,
                "causal_only": True,
                "zero_val_leakage": True,
                "exposure_note": "2 verified training recordings (cross-recording); zero reserve exposure",
            }
            rows.append(rec)
            fold_recs.append(rec)
        _append_reg_agg(rows, fold_recs, "AGGREGATE_MEAN_2_RECORDINGS")
    print("Completed Generic Neuromotor Wrist benchmarks", flush=True)

    # =========================================================================
    # 4. emg2pose (permitted training clip, 4 chronological blocks, 20-DoF kinematics)
    # =========================================================================
    e2p_path = TASK_05_METHODS_DIR / "reader_samples" / "emg2pose.hdf5"
    with h5py.File(e2p_path, "r") as f:
        ds = f["emg2pose/timeseries"]
        emg = np.asarray(ds["emg"][:], dtype=np.float64)
        ang = np.asarray(ds["joint_angles"][:], dtype=np.float64)
    ik_ok = ~np.all(np.isclose(ang, 0.0), axis=-1)
    X_e2p_raw, _, Y_e2p = _slice_windows(emg, 500, max_windows=200, target=ang, valid_mask=ik_ok)
    e2p_blocks = np.asarray([min(3, (i * 4) // len(X_e2p_raw)) for i in range(len(X_e2p_raw))])
    e2p_fold_feats = {
        b: _extract_raw_d1_d4_for_fold(X_e2p_raw[e2p_blocks != b], X_e2p_raw[e2p_blocks == b], fs=2000.0, Y_tr=Y_e2p[e2p_blocks != b], use_csp=True)
        for b in range(4)
    }
    e2p_models = [
        ("training_mean", "reference_baseline", 0),
        ("training_median", "reference_baseline", 0),
        ("ridge_inner_cv", "linear_regularized", 0),
        ("elastic_net_inner_cv", "linear_regularized", 0),
        ("pls_inner_cv", "latent_space", 0),
        ("svr_linear_inner_cv", "kernel_regression", 0),
        ("random_forest", "tree_ensemble", 0),
        ("hist_gradient_boosting", "tree_ensemble", 0),
        ("ridge_inner_cv", "causal_temporal", 3),
    ]
    for model_name, fam, n_lags in e2p_models:
        disp_name = f"causal_lag{n_lags}_{model_name}" if n_lags > 0 else model_name
        fold_recs = []
        for b in range(4):
            vm = e2p_blocks == b
            fm = ~vm
            Xtr_b, Xev_b = e2p_fold_feats[b]
            if n_lags > 0:
                ev = _eval_causal_lag_on_train_svd(
                    model_name, Xtr_b, Y_e2p[fm], e2p_blocks[fm], Xev_b, Y_e2p[vm], e2p_blocks[vm], n_lags=n_lags, groups_tr=e2p_blocks[fm]
                )
            else:
                ev = fit_eval_d5_regressor(model_name, Xtr_b, Y_e2p[fm], Xev_b, Y_e2p[vm], groups_tr=e2p_blocks[fm])
            rec = {
                "dataset": "emg2pose",
                "task_type": "regression",
                "protocol": "emg2pose_train_4block_20dof_cv",
                "feature_set": "D1_D2_D3_D4_raw_2000hz",
                "model": disp_name,
                "model_family": fam,
                "n_lags": n_lags,
                "fold": f"heldout_block_{b}",
                "is_aggregate": False,
                "n_train": int(fm.sum()),
                "n_eval": int(vm.sum()),
                "effective_dim": ev["effective_dim"],
                "selected_params": ev["selected_params"],
                "mae_primary": ev["mae_primary"],
                "rmse_primary": ev["rmse_primary"],
                "mae_all_targets": ev["mae_all_targets"],
                "corr_primary": ev["corr_primary"],
                "r2_primary": ev["r2_primary"],
                "accuracy": np.nan,
                "balanced_accuracy": np.nan,
                "macro_f1": np.nan,
                "fit_seconds": ev["fit_seconds"],
                "infer_seconds": ev["infer_seconds"],
                "force_history": False,
                "task_label_input": False,
                "causal_only": True,
                "zero_val_leakage": True,
                "exposure_note": "bounded emg2pose training clip (20-DoF IK angles, 4 chronological blocks)",
            }
            rows.append(rec)
            fold_recs.append(rec)
        _append_reg_agg(rows, fold_recs, "AGGREGATE_MEAN_4_BLOCKS")
    print("Completed emg2pose benchmarks", flush=True)

    # =========================================================================
    # 5 & 6. NinaPro DB5 (200 Hz, 12-class active & 13-class rest+active) & DB2 (2000 Hz, 17-class)
    #        Strictly repetition-disjoint 3-fold CV on permitted training subject 1!
    # =========================================================================
    more = TASK_05_METHODS_DIR / "reader_samples" / "more"
    clf_specs: list[tuple[str, str, str, int, str]] = [
        ("majority_dummy", "majority_dummy", "reference_baseline", 0, "none"),
        ("logreg_l2_inner_cv", "logreg_l2_inner_cv", "linear_classifier", 0, "none"),
        ("lda_shrinkage", "lda_shrinkage", "linear_classifier", 0, "none"),
        ("random_forest_clf", "random_forest_clf", "tree_ensemble", 0, "none"),
        ("hist_gb_clf", "hist_gb_clf", "tree_ensemble", 0, "none"),
        ("causal_lag3_logreg", "logreg_l2_inner_cv", "causal_temporal_clf", 3, "none"),
        ("causal_lag3_lda", "lda_shrinkage", "causal_temporal_clf", 3, "none"),
        ("causal_lag3_hgb", "hist_gb_clf", "causal_temporal_clf", 3, "none"),
        ("logreg_causal_ema", "logreg_l2_inner_cv", "causal_post_smoothed", 0, "causal_ema"),
        ("logreg_causal_markov", "logreg_l2_inner_cv", "causal_post_smoothed", 0, "causal_markov"),
        ("lda_causal_markov", "lda_shrinkage", "causal_post_smoothed", 0, "causal_markov"),
    ]

    rep_folds = [(1, 2), (3, 4), (5, 6)]
    ninapro_tasks = [
        ("NinaPro DB5", "ninapro_db5_s1_12class_active_3fold_rep_cv", more / "ninapro_db5.zip", "s1/S1_E1_A1.mat", 200.0, 50, 25, False, None, "D1_D2_D3_D4_raw_200hz_nyquist_guarded"),
        ("NinaPro DB5", "ninapro_db5_s1_13class_phase_3fold_rep_cv", more / "ninapro_db5.zip", "s1/S1_E1_A1.mat", 200.0, 50, 25, True, 40, "D1_D2_D3_D4_raw_200hz_nyquist_guarded"),
        ("NinaPro DB2", "ninapro_db2_s1_17class_active_3fold_rep_cv", more / "ninapro_db2.zip", "S1_E1_A1.mat", 2000.0, 500, 500, False, 15, "D1_D2_D3_D4_raw_2000hz"),
    ]

    for ds_name, proto_name, zpath, member, fs_val, w_samp, step_samp, inc_rest, cap_per, feat_label in ninapro_tasks:
        Xn_raw, yn, reps, tids = _load_ninapro_rep_windows(
            zpath, member, w_samp, step_samp, include_rest=inc_rest, max_windows_per_rep_class=cap_per
        )
        # Precompute fold-clean D1-D4 raw features per repetition fold
        fold_feat_cache = {}
        for f_idx, held_reps in enumerate(rep_folds):
            vm = np.isin(reps, held_reps)
            fm = ~vm
            fold_feat_cache[f_idx] = _extract_raw_d1_d4_for_fold(
                Xn_raw[fm], Xn_raw[vm], fs=fs_val, use_csp=False
            )

        for disp_name, base_clf, fam, n_lags, smoother in clf_specs:
            fold_recs = []
            for f_idx, held_reps in enumerate(rep_folds):
                vm = np.isin(reps, held_reps)
                fm = ~vm
                Xtr_f, Xev_f = fold_feat_cache[f_idx]
                ev = fit_eval_d5_classifier(
                    model_name=base_clf,
                    X_tr=Xtr_f,
                    y_tr=yn[fm],
                    trial_ids_tr=tids[fm],
                    X_ev=Xev_f,
                    y_ev=yn[vm],
                    trial_ids_ev=tids[vm],
                    n_lags=n_lags,
                    post_smoother=smoother,
                    groups_tr=reps[fm],
                )
                rec = {
                    "dataset": ds_name,
                    "task_type": "classification",
                    "protocol": proto_name,
                    "feature_set": feat_label,
                    "model": disp_name,
                    "model_family": fam,
                    "n_lags": n_lags,
                    "fold": f"heldout_reps_{held_reps[0]}_{held_reps[1]}",
                    "is_aggregate": False,
                    "n_train": int(fm.sum()),
                    "n_eval": int(vm.sum()),
                    "effective_dim": ev["effective_dim"],
                    "selected_params": ev["selected_params"],
                    "mae_primary": np.nan,
                    "rmse_primary": np.nan,
                    "mae_all_targets": np.nan,
                    "corr_primary": np.nan,
                    "r2_primary": np.nan,
                    "accuracy": ev["accuracy"],
                    "balanced_accuracy": ev["balanced_accuracy"],
                    "macro_f1": ev["macro_f1"],
                    "fit_seconds": ev["fit_seconds"],
                    "infer_seconds": ev["infer_seconds"],
                    "force_history": False,
                    "task_label_input": False,
                    "causal_only": True,
                    "zero_val_leakage": True,
                    "exposure_note": f"permitted training subject 1 only (repetition-disjoint 3-fold CV); zero reserve exposure",
                }
                rows.append(rec)
                fold_recs.append(rec)
            _append_clf_agg(rows, fold_recs, "AGGREGATE_MEAN_3_REP_FOLDS")
        print(f"Completed {proto_name}", flush=True)

    df = pd.DataFrame(rows)
    if write_outputs:
        TASK_05E_DIR.mkdir(parents=True, exist_ok=True)
        df.to_csv(TASK_05E_DIR / "D5_Classical_Benchmark.csv", index=False)
        (TASK_05E_DIR / "D5_Model_Comparison_Summary.md").write_text(_render_summary_md(df))

    return {"total_rows": len(df), "protocols": sorted(df["protocol"].unique().tolist()), "df": df}


def _render_summary_md(df: pd.DataFrame) -> str:
    lines = [
        "# Task 05E — D5 Classical & Causal Temporal Model Comparison Summary",
        "",
        "All models were evaluated under strictly matched sensor-free input privileges (`force_history=False`, `task_label_input=False`, `causal_only=True`, `zero_val_leakage=True`) on permitted training/development partitions only. No HySER confirmation (`19–20`) or `Future_Evaluation_Reserve_Manifest.json` cohorts were opened.",
        "",
    ]

    reg_protos = [
        ("HySER 2.0.0 — Exposure-Clean 8-Fold LOPO (01–08)", "hyser_train_lopo_01_08"),
        ("HySER 2.0.0 — Permitted Dev Validation (01–08 -> 17–18)", "hyser_dev_01_08_to_17_18"),
        ("ForceBand — Permitted Training 4-Block CV (Raw 1000 Hz)", "forceband_train_4block_cv"),
        ("Generic Neuromotor Wrist — 2-Recording Cross-Recording CV (Raw 2000 Hz)", "neuromotor_wrist_2rec_cross_recording_cv"),
        ("emg2pose — Permitted Training 4-Block 20-DoF CV (Raw 2000 Hz)", "emg2pose_train_4block_20dof_cv"),
    ]
    lines.append("## Continuous Regression Benchmarks")
    lines.append("")
    for title, proto in reg_protos:
        sub = df[(df["protocol"] == proto) & (df["is_aggregate"])].sort_values("mae_primary")
        lines.append(f"### {title}")
        lines.append("")
        lines.append("| Feature Set | Model | Family | Eff. Dim | MAE | RMSE | Pearson `r` | `R²` | Fit (s) | Infer (s) |")
        lines.append("|---|---|---|---:|---:|---:|---:|---:|---:|---:|")
        for _, r in sub.iterrows():
            r_str = f"{r['corr_primary']:.3f}" if pd.notna(r["corr_primary"]) else "—"
            r2_str = f"{r['r2_primary']:.3f}" if pd.notna(r["r2_primary"]) else "—"
            lines.append(
                f"| `{r['feature_set']}` | `{r['model']}` | `{r['model_family']}` | {r['effective_dim']:.1f} | `{r['mae_primary']:.5f}` | `{r['rmse_primary']:.5f}` | {r_str} | {r2_str} | {r['fit_seconds']:.2f} | {r['infer_seconds']:.3f} |"
            )
        lines.append("")

    clf_protos = [
        ("NinaPro DB5 (200 Hz, Nyquist-Guarded) — 12-Class Active Gestures (3-Fold Rep CV)", "ninapro_db5_s1_12class_active_3fold_rep_cv"),
        ("NinaPro DB5 (200 Hz, Nyquist-Guarded) — 13-Class Rest+Gesture Phase (3-Fold Rep CV)", "ninapro_db5_s1_13class_phase_3fold_rep_cv"),
        ("NinaPro DB2 (2000 Hz) — 17-Class Active Gestures (3-Fold Rep CV)", "ninapro_db2_s1_17class_active_3fold_rep_cv"),
    ]
    lines.append("## Discrete & Causal Temporal Classification Benchmarks")
    lines.append("")
    for title, proto in clf_protos:
        sub = df[(df["protocol"] == proto) & (df["is_aggregate"])].sort_values("macro_f1", ascending=False)
        lines.append(f"### {title}")
        lines.append("")
        lines.append("| Model | Family | Eff. Dim | Accuracy | Balanced Acc | Macro-F1 | Fit (s) | Infer (s) |")
        lines.append("|---|---|---:|---:|---:|---:|---:|---:|")
        for _, r in sub.iterrows():
            lines.append(
                f"| `{r['model']}` | `{r['model_family']}` | {r['effective_dim']:.1f} | `{r['accuracy']:.4f}` | `{r['balanced_accuracy']:.4f}` | **`{r['macro_f1']:.4f}`** | {r['fit_seconds']:.2f} | {r['infer_seconds']:.3f} |"
            )
        lines.append("")

    return "\n".join(lines)


if __name__ == "__main__":
    res = run_d5_benchmark(write_outputs=True)
    print(json.dumps({"total_rows": res["total_rows"], "protocols": res["protocols"]}, indent=2))
