"""Recompute emg2pose metrics with per-DoF R² (correction to pooled R²).

Why: the original stage runners scored the 20-DoF emg2pose target with
``pred.ravel()`` vs ``y.ravel()``, i.e. R² and Pearson r pooled across joints.
Between-joint differences in mean angle dominate that variance, so a constant
per-joint predictor (training mean/median) already scores R² ≈ 0.935.

This script replays the emg2pose block of each stage runner with the same
calls, data windows, folds and seeds, captures the final held-out predictions,
and checks that the stored per-fold MAE is reproduced exactly before computing:

* ``r2_per_dof_mean``  — R² computed per joint (vs that joint's held-out mean),
                          averaged over joints with non-zero held-out variance.
* ``r2_delta_per_dof_mean`` — same, on window-to-window changes
                          (y[t] - y[t-1]) within the held-out block, i.e. does
                          the model track movement rather than posture offsets.

Per-fold values are averaged over the 4 blocks, matching how the stored
aggregate rows were formed. Requires the emg2pose reader sample
(``$EMG_DATA_ROOT/reader_samples/emg2pose.hdf5``).

Usage: python scripts/recompute_emg2pose_metrics.py [--stages D5,D6D7,L1L2,L6]
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

REPO = Path(__file__).resolve().parents[1]
OUT = REPO / "output"
for d in ("task_05i", "task_05h", "task_05g", "task_05f", "task_05e", "task_05d", "task_05c", "task_05_methods"):
    sys.path.insert(0, str(OUT / d))

import h5py  # noqa: E402

from data_requirements import READER_SAMPLES_DIR  # noqa: E402

E2P_PATH = READER_SAMPLES_DIR / "emg2pose.hdf5"
RESULT_CSV = OUT / "task_05_closure" / "emg2pose_per_dof_metrics.csv"
VAR_EPS = 1e-10


# ---------------------------------------------------------------- metrics
def per_dof_r2(pred: np.ndarray, y: np.ndarray) -> tuple[float, float, int]:
    p = np.asarray(pred, dtype=np.float64)
    t = np.asarray(y, dtype=np.float64)
    sst = ((t - t.mean(axis=0)) ** 2).sum(axis=0)
    sse = ((t - p) ** 2).sum(axis=0)
    ok = sst / len(t) > VAR_EPS
    r2 = 1.0 - sse[ok] / sst[ok]
    return float(np.mean(r2)), float(np.median(r2)), int(ok.sum())


def all_metrics(pred: np.ndarray, y: np.ndarray) -> dict[str, float]:
    p = np.asarray(pred, dtype=np.float64)
    t = np.asarray(y, dtype=np.float64)
    pp, yy = p.ravel(), t.ravel()
    r2_pooled = 1.0 - np.mean((pp - yy) ** 2) / np.var(yy)
    r2_mean, r2_med, n_dof = per_dof_r2(p, t)
    d_mean, d_med, _ = per_dof_r2(np.diff(p, axis=0), np.diff(t, axis=0))
    return {
        "mae": float(np.mean(np.abs(pp - yy))),
        "r2_pooled": float(r2_pooled),
        "r2_per_dof_mean": r2_mean,
        "r2_per_dof_median": r2_med,
        "n_dof_scored": n_dof,
        "r2_delta_per_dof_mean": d_mean,
        "r2_delta_per_dof_median": d_med,
        "n_eval": int(len(t)),
    }


class Capture:
    """Wraps a scorer; the last call holds the outer-fold predictions."""

    def __init__(self, module: Any, name: str) -> None:
        self.orig = getattr(module, name)
        self.calls: list[tuple[np.ndarray, np.ndarray]] = []

        def wrapper(pred, y, *a, **k):
            self.calls.append((np.array(pred, dtype=np.float64), np.array(y, dtype=np.float64)))
            return self.orig(pred, y, *a, **k)

        setattr(module, name, wrapper)

    def last(self) -> tuple[np.ndarray, np.ndarray]:
        return self.calls[-1]


def load_windows(slice_windows) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    with h5py.File(E2P_PATH, "r") as f:
        ds = f["emg2pose/timeseries"]
        emg = np.asarray(ds["emg"][:], dtype=np.float64)
        ang = np.asarray(ds["joint_angles"][:], dtype=np.float64)
    ik_ok = ~np.all(np.isclose(ang, 0.0), axis=-1)
    X, _, Y = slice_windows(emg, 500, max_windows=200, target=ang, valid_mask=ik_ok)
    blocks = np.asarray([min(3, (i * 4) // len(X)) for i in range(len(X))])
    return X, Y, blocks


# ---------------------------------------------------------------- stages
def stage_d5() -> list[dict[str, Any]]:
    import d5_regressors
    import run_d5_benchmark as rb

    cap = Capture(d5_regressors, "_score_regression")
    X, Y, blocks = load_windows(rb._slice_windows)
    feats = {
        b: rb._extract_raw_d1_d4_for_fold(X[blocks != b], X[blocks == b], fs=2000.0, Y_tr=Y[blocks != b], use_csp=True)
        for b in range(4)
    }
    models = [("training_mean", 0), ("training_median", 0), ("ridge_inner_cv", 0), ("elastic_net_inner_cv", 0),
              ("pls_inner_cv", 0), ("svr_linear_inner_cv", 0), ("random_forest", 0),
              ("hist_gradient_boosting", 0), ("ridge_inner_cv", 3)]
    out = []
    for name, lags in models:
        disp = f"causal_lag{lags}_{name}" if lags else name
        for b in range(4):
            vm, fm = blocks == b, blocks != b
            Xtr, Xev = feats[b]
            if lags:
                rb._eval_causal_lag_on_train_svd(name, Xtr, Y[fm], blocks[fm], Xev, Y[vm], blocks[vm],
                                                 n_lags=lags, groups_tr=blocks[fm])
            else:
                rb.fit_eval_d5_regressor(name, Xtr, Y[fm], Xev, Y[vm], groups_tr=blocks[fm])
            p, y = cap.last()
            out.append({"stage": "D5", "source_model": disp,
                        "model_name": f"{disp}__D1_D2_D3_D4_raw_2000hz", "fold": b, **all_metrics(p, y)})
    return out


def stage_d6d7() -> list[dict[str, Any]]:
    import d5_regressors
    import run_d6_d7_benchmark as r6

    cap = Capture(d5_regressors, "_score_regression")
    X, Y, blocks = load_windows(r6._slice_windows)
    out = []
    for b in range(4):
        vm, fm = blocks == b, blocks != b
        d6 = r6.D6BiomechanicsRegressor(fs=2000.0, n_synergies=8, emd_candidates=(0, 1),
                                        shape_A_candidates=(-2.0, -0.5, 0.0), seed=42).fit(
            X[fm], Y[fm], trial_ids=blocks[fm], groups=blocks[fm])
        p_d6 = d6.predict(X[vm], trial_ids=blocks[vm])
        out.append({"stage": "D6D7", "source_model": "D6_biomechanics_hill_ridge",
                    "model_name": "D6_biomechanics_hill_ridge", "fold": b, **all_metrics(p_d6, Y[vm])})
        F6tr = d6.bio_.transform(X[fm], trial_ids=blocks[fm])
        F6ev = d6.bio_.transform(X[vm], trial_ids=blocks[vm])
        d7 = r6.TrainOnlyMotorUnitDecomposer(fs=2000.0, n_sources=8, seed=42).fit(X[fm])
        F7tr, F7ev = d7.transform(X[fm]), d7.transform(X[vm])
        F14tr, F14ev = r6._extract_raw_d1_d4_for_fold(X[fm], X[vm], fs=2000.0, Y_tr=Y[fm], use_csp=True)
        for label, reg, Xtr, Xev in [
            ("D7_motor_unit_bss_ridge", "ridge_inner_cv", F7tr, F7ev),
            ("D6_D7_combined_ridge", "ridge_inner_cv", np.hstack([F6tr, F7tr]), np.hstack([F6ev, F7ev])),
            ("D1_D4_baseline_ridge", "ridge_inner_cv", F14tr, F14ev),
            ("D1_D4_D6_D7_fused_ridge", "ridge_inner_cv", np.hstack([F14tr, F6tr, F7tr]), np.hstack([F14ev, F6ev, F7ev])),
            ("D1_D4_D6_D7_fused_hgb", "hist_gradient_boosting", np.hstack([F14tr, F6tr, F7tr]), np.hstack([F14ev, F6ev, F7ev])),
        ]:
            r6.fit_eval_d5_regressor(reg, Xtr, Y[fm], Xev, Y[vm], groups_tr=blocks[fm], seed=42)
            p, y = cap.last()
            out.append({"stage": "D6D7", "source_model": label, "model_name": label, "fold": b, **all_metrics(p, y)})
    return out


def _e2p_blocks_float32(slice_windows):
    X, Y, blocks = load_windows(slice_windows)
    bx = [X[blocks == b].reshape(-1, 16).astype(np.float32) for b in range(4)]
    by = [Y[blocks == b].astype(np.float32) for b in range(4)]
    return bx, by


def stage_l1l2() -> list[dict[str, Any]]:
    import inspect
    import run_l1_l2_benchmark as rl

    # Re-use the exact model builders and TrainConfig from the runner source.
    src = inspect.getsource(rl.run_l1_l2_benchmark)
    start = src.index("    e2p_models: list[tuple[str, str, Callable[[], nn.Module]]] = [")
    end = src.index("    e2p_by_m: dict[str, list[dict[str, Any]]] = {}")
    ns: dict[str, Any] = dict(vars(rl))
    exec(compile("\n".join(l[4:] for l in src[start:end].splitlines()), "run_l1_l2_benchmark<e2p>", "exec"), ns)
    bx, by = _e2p_blocks_float32(rl._slice_windows)
    out = []
    for name, _fam, builder in ns["e2p_models"]:
        for b in range(4):
            tr = [i for i in range(4) if i != b]
            trainer = rl.LeakageSafeSequenceTrainer(builder, config=ns["e2p_cfg"], samples_per_target=500,
                                                    chunk_targets=16, chunk_stride=4).fit(
                [bx[i] for i in tr], [by[i] for i in tr], group_ids=tr)
            pred = trainer.predict([bx[b]])[0]
            out.append({"stage": "L1L2", "source_model": name, "model_name": name, "fold": b,
                        **all_metrics(pred, by[b])})
    return out


def stage_l6() -> list[dict[str, Any]]:
    import run_l5_l6_benchmark as r5

    cap = Capture(r5, "_score_regression")
    bx, by = _e2p_blocks_float32(r5._slice_windows)
    out = []
    for b in range(4):
        tr = [i for i in range(4) if i != b]
        model, ym, ys, _ = r5._train_l6_flow_matcher(
            lambda: r5.CausalEMGFlowMatcher(
                n_channels=16, out_dim=20, d_cond=48, d_vf=64, n_layers=2, n_heads=4, d_ff=96,
                dropout=0.2, use_stft=True, n_fft=256, win_length=256, hop_length=250,
                n_freq_bins=16, frames_per_target=2,
            ),
            [bx[i] for i in tr], [by[i] for i in tr], n_epochs=40, lr=2e-3, weight_decay=4e-2, batch_size=8,
            samples_per_target=500, chunk_targets=16, chunk_stride=4, seed=42 + b,
        )
        n0 = len(cap.calls)
        r5._eval_l6_flow_matcher(model, [bx[b]], [by[b]], ym, ys, n_samples=8, n_steps=8, seed=42 + b)
        (p_det, y), (p_ens, _) = cap.calls[n0], cap.calls[n0 + 1]
        out.append({"stage": "L6", "source_model": "L6_FlowMatch_Det_Heun8", "model_name": "L6_FlowMatch_Det_Heun8",
                    "fold": b, **all_metrics(p_det, y)})
        out.append({"stage": "L6", "source_model": "L6_FlowMatch_Ens8_Heun8", "model_name": "L6_FlowMatch_Ens8_Heun8",
                    "fold": b, **all_metrics(p_ens, y)})
    return out


# ---------------------------------------------------------------- reproduction check
STORED = {
    "D5": (OUT / "task_05e" / "D5_Classical_Benchmark.csv", "model", "emg2pose_train_4block_20dof_cv"),
    "D6D7": (OUT / "task_05f" / "D6_D7_Benchmark.csv", "method", "emg2pose_train_4block_20dof_cv"),
    "L1L2": (OUT / "task_05g" / "L1_L2_Benchmark.csv", "method", "emg2pose_train_4block_20dof_cv"),
    "L6": (OUT / "task_05i" / "L5_L6_Benchmark.csv", "method", "emg2pose_l6_4block_20dof_cv"),
}


def attach_stored(df: pd.DataFrame) -> pd.DataFrame:
    parts = []
    for stage, g in df.groupby("stage"):
        path, col, proto = STORED[stage]
        s = pd.read_csv(path)
        s = s[(s["protocol"] == proto) & (~s["is_aggregate"].astype(bool))].copy()
        s["fold"] = s["fold"].str.replace("heldout_block_", "").astype(int)
        s = s.rename(columns={col: "source_model", "mae_primary": "stored_mae", "r2_primary": "stored_r2_pooled"})
        parts.append(g.merge(s[["source_model", "fold", "stored_mae", "stored_r2_pooled"]],
                             on=["source_model", "fold"], how="left"))
    out = pd.concat(parts, ignore_index=True)
    out["mae_abs_diff_vs_stored"] = (out["mae"] - out["stored_mae"]).abs()
    return out


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--stages", default="D5,D6D7,L1L2,L6")
    ap.add_argument("--tol", type=float, default=1e-9, help="max |MAE - stored MAE| per fold")
    args = ap.parse_args()
    if not E2P_PATH.is_file():
        sys.exit(f"emg2pose sample not found at {E2P_PATH} (set EMG_DATA_ROOT)")
    fns = {"D5": stage_d5, "D6D7": stage_d6d7, "L1L2": stage_l1l2, "L6": stage_l6}
    rows: list[dict[str, Any]] = []
    for st in args.stages.split(","):
        print(f"[emg2pose] stage {st} ...", flush=True)
        rows += fns[st]()
    folds = attach_stored(pd.DataFrame(rows))
    worst = folds["mae_abs_diff_vs_stored"].max()
    print(folds.groupby("model_name")["mae_abs_diff_vs_stored"].max().to_string())
    if not np.isfinite(worst) or worst > args.tol:
        sys.exit(f"Reproduction check FAILED: max |MAE - stored| = {worst:.3g} > {args.tol:g}; not writing results.")
    metric_cols = ["mae", "r2_pooled", "r2_per_dof_mean", "r2_per_dof_median", "r2_delta_per_dof_mean",
                   "r2_delta_per_dof_median", "stored_mae", "stored_r2_pooled"]
    agg = folds.groupby(["stage", "model_name"], sort=False)[metric_cols].mean().reset_index()
    agg["fold"] = "AGGREGATE_MEAN_4_BLOCKS"
    agg["n_eval"] = folds.groupby(["stage", "model_name"], sort=False)["n_eval"].sum().values
    agg["n_dof_scored"] = folds.groupby(["stage", "model_name"], sort=False)["n_dof_scored"].min().values
    folds["fold"] = "heldout_block_" + folds["fold"].astype(str)
    cols = ["stage", "model_name", "fold", "n_eval", "n_dof_scored"] + metric_cols
    res = pd.concat([folds[cols], agg[cols]], ignore_index=True)
    if RESULT_CSV.exists() and set(args.stages.split(",")) != set(fns):
        old = pd.read_csv(RESULT_CSV)
        res = pd.concat([old[~old["stage"].isin(args.stages.split(","))], res], ignore_index=True)
    res.to_csv(RESULT_CSV, index=False)
    print(f"Reproduced stored MAE (max diff {worst:.2e}). Wrote {RESULT_CSV.relative_to(REPO)}")
    print(res[res["fold"] == "AGGREGATE_MEAN_4_BLOCKS"].sort_values("mae").to_string(index=False))


if __name__ == "__main__":
    main()
