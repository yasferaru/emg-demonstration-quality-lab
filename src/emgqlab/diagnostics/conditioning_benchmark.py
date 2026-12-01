"""Deliverable 3: Zero-leakage feature conditioning & dimensionality-reduction benchmark.

All scalers, Winsorization / z-score clipping bounds, PCA/SVD subspaces, and
nested inner-CV hyperparameters are fit STRICTLY inside each training fold.
Evaluated on permitted training/development partitions only (never opens
confirmation_test or protected reserve partitions).
"""

from __future__ import annotations

import json
import os
import time
from typing import Any

os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")

import numpy as np
import pandas as pd
from sklearn.base import BaseEstimator, RegressorMixin, TransformerMixin
from sklearn.dummy import DummyRegressor
from sklearn.linear_model import HuberRegressor, Ridge
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import RobustScaler, StandardScaler

from emgqlab.data.hyser_data import (
    load_hyser_dev_dataset,
    load_representative_training_datasets,
)
from emgqlab.paths import RESULTS_SHIFT, ensure_output_dirs


class TrainOnlyQuantileWinsorizer(BaseEstimator, TransformerMixin):
    """Per-feature Winsorization using quantiles fit strictly on training fold."""

    def __init__(self, low_q: float = 0.005, high_q: float = 0.995) -> None:
        if not (0.0 <= low_q < high_q <= 1.0):
            raise ValueError("Require 0 <= low_q < high_q <= 1")
        self.low_q = float(low_q)
        self.high_q = float(high_q)

    def fit(self, X: np.ndarray, y: np.ndarray | None = None) -> "TrainOnlyQuantileWinsorizer":
        arr = np.asarray(X, dtype=np.float64)
        self.lo_ = np.quantile(arr, self.low_q, axis=0)
        self.hi_ = np.quantile(arr, self.high_q, axis=0)
        return self

    def transform(self, X: np.ndarray) -> np.ndarray:
        arr = np.asarray(X, dtype=np.float64)
        return np.clip(arr, self.lo_, self.hi_)


class FixedSymClipper(BaseEstimator, TransformerMixin):
    """Deterministic symmetric clipping in standardized/scaled feature space."""

    def __init__(self, max_abs: float = 5.0) -> None:
        if max_abs <= 0:
            raise ValueError("max_abs must be positive")
        self.max_abs = float(max_abs)

    def fit(self, X: np.ndarray, y: np.ndarray | None = None) -> "FixedSymClipper":
        self.n_features_in_ = int(np.asarray(X).shape[1])
        return self

    def transform(self, X: np.ndarray) -> np.ndarray:
        return np.clip(np.asarray(X, dtype=np.float64), -self.max_abs, self.max_abs)


class TrainOnlyRegularizedSVD(BaseEstimator, TransformerMixin):
    """Deterministic full-SVD PCA projection fit strictly on training fold.

    Supports either explained-variance retention threshold (e.g. 0.90, 0.95, 0.99)
    or fixed maximum rank n_components. Never uses randomized SVD so outputs are
    100% deterministic across runs and platforms.
    """

    def __init__(
        self,
        variance_threshold: float | None = None,
        n_components: int | None = None,
    ) -> None:
        if (variance_threshold is None) == (n_components is None):
            raise ValueError("Specify exactly one of variance_threshold or n_components")
        self.variance_threshold = variance_threshold
        self.n_components = n_components

    def fit(self, X: np.ndarray, y: np.ndarray | None = None) -> "TrainOnlyRegularizedSVD":
        arr = np.asarray(X, dtype=np.float64)
        self.mean_ = np.mean(arr, axis=0)
        xc = arr - self.mean_
        _, svals, vt = np.linalg.svd(xc, full_matrices=False)
        total_energy = max(float(np.sum(svals**2)), 1e-30)
        evr = (svals**2) / total_energy

        if self.variance_threshold is not None:
            cum = np.cumsum(evr)
            k = int(np.searchsorted(cum, float(self.variance_threshold)) + 1)
            k = max(1, min(k, len(svals)))
        else:
            k = max(1, min(int(self.n_components), len(svals)))

        self.n_components_ = k
        self.components_ = vt[:k].copy()
        self.singular_values_ = svals[:k].copy()
        self.explained_variance_ratio_ = evr[:k].copy()
        self.train_cond_before_ = float(svals[0] / max(svals[-1], 1e-12))
        self.train_cond_after_ = float(svals[0] / max(svals[k - 1], 1e-12))
        return self

    def transform(self, X: np.ndarray) -> np.ndarray:
        arr = np.asarray(X, dtype=np.float64)
        return (arr - self.mean_) @ self.components_.T


class MultiOutputHuberRegressor(BaseEstimator, RegressorMixin):
    """Multi-output Huber regressor with L2 penalty fit strictly on training fold."""

    def __init__(
        self,
        alpha: float = 100.0,
        epsilon: float = 1.35,
        max_iter: int = 300,
    ) -> None:
        self.alpha = float(alpha)
        self.epsilon = float(epsilon)
        self.max_iter = int(max_iter)

    def fit(self, X: np.ndarray, y: np.ndarray) -> "MultiOutputHuberRegressor":
        X_arr = np.asarray(X, dtype=np.float64)
        Y_arr = np.asarray(y, dtype=np.float64)
        if Y_arr.ndim == 1:
            Y_arr = Y_arr[:, None]
        self.estimators_: list[HuberRegressor] = []
        coefs = []
        intercepts = []
        for j in range(Y_arr.shape[1]):
            est = HuberRegressor(
                alpha=self.alpha, epsilon=self.epsilon, max_iter=self.max_iter
            )
            est.fit(X_arr, Y_arr[:, j])
            self.estimators_.append(est)
            coefs.append(est.coef_)
            intercepts.append(est.intercept_)
        self.coef_ = np.vstack(coefs)
        self.intercept_ = np.asarray(intercepts, dtype=np.float64)
        return self

    def predict(self, X: np.ndarray) -> np.ndarray:
        X_arr = np.asarray(X, dtype=np.float64)
        return np.column_stack([est.predict(X_arr) for est in self.estimators_])


def select_alpha_inner_lopo(
    X_train: np.ndarray,
    Y_train: np.ndarray,
    groups_train: np.ndarray,
    preproc_factory: Any,
    alphas: tuple[float, ...] = (10.0, 100.0, 1000.0, 10000.0),
    tasks_train: np.ndarray | None = None,
) -> float:
    """Select Ridge alpha via inner group-disjoint CV strictly inside training fold."""
    unique_g = sorted(set(groups_train.tolist()))
    if len(unique_g) < 2:
        return float(alphas[-1])
    best_alpha = float(alphas[0])
    best_mae = float("inf")
    for alpha in alphas:
        fold_maes = []
        for g in unique_g:
            vm = groups_train == g
            fm = ~vm
            pipe = Pipeline(preproc_factory() + [("reg", Ridge(alpha=alpha))])
            pipe.fit(X_train[fm], Y_train[fm])
            pred = pipe.predict(X_train[vm])
            err = np.abs(pred - Y_train[vm])
            if tasks_train is not None:
                t_sub = tasks_train[vm] - 1
                mae = float(err[np.arange(vm.sum()), t_sub].mean())
            else:
                mae = float(err.mean())
            fold_maes.append(mae)
        mean_mae = float(np.mean(fold_maes))
        if mean_mae < best_mae:
            best_mae = mean_mae
            best_alpha = float(alpha)
    return best_alpha


def build_conditioning_strategies(n_features: int) -> list[dict[str, Any]]:
    """Return ordered list of principled train-only conditioning & linear strategies."""
    r16 = min(16, n_features)
    r32 = min(32, n_features)
    strategies: list[dict[str, Any]] = [
        {
            "method": "training_mean",
            "strategy_family": "reference_baseline",
            "params": "DummyRegressor(mean)",
            "preproc": lambda: [],
            "model": lambda alpha=None: DummyRegressor(strategy="mean"),
        },
        # 1. Standard z-score scaling (baseline)
        {
            "method": "standard_ridge_alpha10",
            "strategy_family": "standard_zscore",
            "params": "StandardScaler + Ridge(alpha=10)",
            "preproc": lambda: [("scaler", StandardScaler())],
            "model": lambda alpha=None: Ridge(alpha=10.0),
        },
        {
            "method": "standard_ridge_alpha1000",
            "strategy_family": "standard_zscore",
            "params": "StandardScaler + Ridge(alpha=1000)",
            "preproc": lambda: [("scaler", StandardScaler())],
            "model": lambda alpha=None: Ridge(alpha=1000.0),
        },
        {
            "method": "standard_ridge_inner_cv",
            "strategy_family": "standard_zscore",
            "params": "StandardScaler + Ridge(alpha=inner_lopo_cv)",
            "preproc": lambda: [("scaler", StandardScaler())],
            "inner_cv_alphas": (10.0, 100.0, 1000.0, 10000.0),
            "model": lambda alpha=1000.0: Ridge(alpha=float(alpha)),
        },
        # 2. Robust scaling (median / IQR)
        {
            "method": "robust_ridge_alpha10",
            "strategy_family": "robust_median_iqr",
            "params": "RobustScaler(IQR) + Ridge(alpha=10)",
            "preproc": lambda: [("scaler", RobustScaler())],
            "model": lambda alpha=None: Ridge(alpha=10.0),
        },
        {
            "method": "robust_ridge_alpha1000",
            "strategy_family": "robust_median_iqr",
            "params": "RobustScaler(IQR) + Ridge(alpha=1000)",
            "preproc": lambda: [("scaler", RobustScaler())],
            "model": lambda alpha=None: Ridge(alpha=1000.0),
        },
        # 3. Winsorization / z-score clipping (fit strictly on train)
        {
            "method": "quantile_winsor_0.5_99.5_ridge_alpha10",
            "strategy_family": "winsorization_clipping",
            "params": "QuantileClip[0.5%,99.5%] + StandardScaler + Ridge(alpha=10)",
            "preproc": lambda: [
                ("winsor", TrainOnlyQuantileWinsorizer(0.005, 0.995)),
                ("scaler", StandardScaler()),
            ],
            "model": lambda alpha=None: Ridge(alpha=10.0),
        },
        {
            "method": "quantile_winsor_0.5_99.5_ridge_alpha1000",
            "strategy_family": "winsorization_clipping",
            "params": "QuantileClip[0.5%,99.5%] + StandardScaler + Ridge(alpha=1000)",
            "preproc": lambda: [
                ("winsor", TrainOnlyQuantileWinsorizer(0.005, 0.995)),
                ("scaler", StandardScaler()),
            ],
            "model": lambda alpha=None: Ridge(alpha=1000.0),
        },
        {
            "method": "zscore_clip_3sd_ridge_alpha10",
            "strategy_family": "winsorization_clipping",
            "params": "StandardScaler + Clip[-3,3] + Ridge(alpha=10)",
            "preproc": lambda: [
                ("scaler", StandardScaler()),
                ("clip", FixedSymClipper(3.0)),
            ],
            "model": lambda alpha=None: Ridge(alpha=10.0),
        },
        {
            "method": "zscore_clip_5sd_ridge_alpha10",
            "strategy_family": "winsorization_clipping",
            "params": "StandardScaler + Clip[-5,5] + Ridge(alpha=10)",
            "preproc": lambda: [
                ("scaler", StandardScaler()),
                ("clip", FixedSymClipper(5.0)),
            ],
            "model": lambda alpha=None: Ridge(alpha=10.0),
        },
        {
            "method": "zscore_clip_5sd_ridge_alpha1000",
            "strategy_family": "winsorization_clipping",
            "params": "StandardScaler + Clip[-5,5] + Ridge(alpha=1000)",
            "preproc": lambda: [
                ("scaler", StandardScaler()),
                ("clip", FixedSymClipper(5.0)),
            ],
            "model": lambda alpha=None: Ridge(alpha=1000.0),
        },
        {
            "method": "robust_clip_5iqr_ridge_alpha1000",
            "strategy_family": "winsorization_clipping",
            "params": "RobustScaler + Clip[-5,5] + Ridge(alpha=1000)",
            "preproc": lambda: [
                ("scaler", RobustScaler()),
                ("clip", FixedSymClipper(5.0)),
            ],
            "model": lambda alpha=None: Ridge(alpha=1000.0),
        },
        # 4. Regularized PCA / SVD projection (variance-retention & rank thresholds)
        {
            "method": "pca_var90_ridge_alpha10",
            "strategy_family": "pca_svd_projection",
            "params": "StandardScaler + SVD(var=0.90) + Ridge(alpha=10)",
            "preproc": lambda: [
                ("scaler", StandardScaler()),
                ("svd", TrainOnlyRegularizedSVD(variance_threshold=0.90)),
            ],
            "model": lambda alpha=None: Ridge(alpha=10.0),
        },
        {
            "method": "pca_var95_ridge_alpha10",
            "strategy_family": "pca_svd_projection",
            "params": "StandardScaler + SVD(var=0.95) + Ridge(alpha=10)",
            "preproc": lambda: [
                ("scaler", StandardScaler()),
                ("svd", TrainOnlyRegularizedSVD(variance_threshold=0.95)),
            ],
            "model": lambda alpha=None: Ridge(alpha=10.0),
        },
        {
            "method": "pca_var99_ridge_alpha10",
            "strategy_family": "pca_svd_projection",
            "params": "StandardScaler + SVD(var=0.99) + Ridge(alpha=10)",
            "preproc": lambda: [
                ("scaler", StandardScaler()),
                ("svd", TrainOnlyRegularizedSVD(variance_threshold=0.99)),
            ],
            "model": lambda alpha=None: Ridge(alpha=10.0),
        },
        {
            "method": f"pca_rank{r16}_ridge_alpha10",
            "strategy_family": "pca_svd_projection",
            "params": f"StandardScaler + SVD(rank={r16}) + Ridge(alpha=10)",
            "preproc": lambda: [
                ("scaler", StandardScaler()),
                ("svd", TrainOnlyRegularizedSVD(n_components=r16)),
            ],
            "model": lambda alpha=None: Ridge(alpha=10.0),
        },
        {
            "method": f"pca_rank{r32}_ridge_alpha10",
            "strategy_family": "pca_svd_projection",
            "params": f"StandardScaler + SVD(rank={r32}) + Ridge(alpha=10)",
            "preproc": lambda: [
                ("scaler", StandardScaler()),
                ("svd", TrainOnlyRegularizedSVD(n_components=r32)),
            ],
            "model": lambda alpha=None: Ridge(alpha=10.0),
        },
        {
            "method": "zclip5_pca_var95_ridge_inner_cv",
            "strategy_family": "combined_clip_pca",
            "params": "StandardScaler + Clip[-5,5] + SVD(var=0.95) + Ridge(inner_cv)",
            "preproc": lambda: [
                ("scaler", StandardScaler()),
                ("clip", FixedSymClipper(5.0)),
                ("svd", TrainOnlyRegularizedSVD(variance_threshold=0.95)),
            ],
            "inner_cv_alphas": (10.0, 100.0, 1000.0, 10000.0),
            "model": lambda alpha=100.0: Ridge(alpha=float(alpha)),
        },
        # 5. Huber / L2-regularized linear baselines under matched input privileges
        {
            "method": "standard_huber_alpha100",
            "strategy_family": "huber_l2_linear",
            "params": "StandardScaler + HuberRegressor(alpha=100, eps=1.35)",
            "preproc": lambda: [("scaler", StandardScaler())],
            "model": lambda alpha=None: MultiOutputHuberRegressor(alpha=100.0, epsilon=1.35),
        },
        {
            "method": "zclip5_huber_alpha100",
            "strategy_family": "huber_l2_linear",
            "params": "StandardScaler + Clip[-5,5] + HuberRegressor(alpha=100, eps=1.35)",
            "preproc": lambda: [
                ("scaler", StandardScaler()),
                ("clip", FixedSymClipper(5.0)),
            ],
            "model": lambda alpha=None: MultiOutputHuberRegressor(alpha=100.0, epsilon=1.35),
        },
        {
            "method": f"pca_rank{r16}_huber_alpha10",
            "strategy_family": "huber_l2_linear",
            "params": f"StandardScaler + SVD(rank={r16}) + HuberRegressor(alpha=10, eps=1.35)",
            "preproc": lambda: [
                ("scaler", StandardScaler()),
                ("svd", TrainOnlyRegularizedSVD(n_components=r16)),
            ],
            "model": lambda alpha=None: MultiOutputHuberRegressor(alpha=10.0, epsilon=1.35),
        },
    ]
    return strategies


def _design_cond(X: np.ndarray) -> float:
    xc = np.asarray(X, dtype=np.float64)
    if xc.ndim != 2 or xc.shape[1] == 0:
        return np.nan
    s = np.linalg.svd(xc - np.mean(xc, axis=0), compute_uv=False)
    if len(s) == 0 or s[-1] <= 1e-12:
        return float("inf")
    return float(s[0] / s[-1])


def _evaluate_fold(
    spec: dict[str, Any],
    X_tr: np.ndarray,
    Y_tr: np.ndarray,
    X_ev: np.ndarray,
    Y_ev: np.ndarray,
    groups_tr: np.ndarray | None = None,
    tasks_tr: np.ndarray | None = None,
    tasks_ev: np.ndarray | None = None,
) -> dict[str, Any]:
    t0 = time.perf_counter()
    selected_alpha: float | None = None
    if "inner_cv_alphas" in spec and groups_tr is not None:
        selected_alpha = select_alpha_inner_lopo(
            X_tr, Y_tr, groups_tr, spec["preproc"], spec["inner_cv_alphas"], tasks_tr
        )

    pre_steps = spec["preproc"]()
    reg = spec["model"](selected_alpha)
    pipe = Pipeline(pre_steps + [("reg", reg)])
    pipe.fit(X_tr, Y_tr)
    fit_sec = time.perf_counter() - t0

    # Compute transformed training matrix conditioning & effective dim
    if pre_steps:
        pre_pipe = Pipeline(pipe.steps[:-1])
        Z_tr_eff = pre_pipe.transform(X_tr)
        eff_dim = int(Z_tr_eff.shape[1])
        cond_after = _design_cond(Z_tr_eff)
    else:
        eff_dim = 0
        cond_after = np.nan

    coef_norm = float(np.linalg.norm(reg.coef_)) if hasattr(reg, "coef_") else 0.0
    pred = pipe.predict(X_ev)
    if pred.ndim == 1:
        pred = pred[:, None]
    err_all = np.abs(pred - Y_ev)

    if tasks_ev is not None:
        t_ix = tasks_ev - 1
        p_prim = pred[np.arange(len(Y_ev)), t_ix]
        y_prim = Y_ev[np.arange(len(Y_ev)), t_ix]
        err_prim = np.abs(p_prim - y_prim)
    else:
        p_prim = pred.ravel()
        y_prim = Y_ev.ravel()
        err_prim = err_all.ravel()

    if np.std(p_prim) > 0 and np.std(y_prim) > 0:
        corr = float(np.corrcoef(p_prim, y_prim)[0, 1])
    else:
        corr = np.nan

    return {
        "selected_alpha": selected_alpha,
        "effective_dim": eff_dim,
        "train_cond_after": cond_after,
        "coef_l2_norm": coef_norm,
        "mae_primary": float(np.mean(err_prim)),
        "rmse_primary": float(np.sqrt(np.mean((p_prim - y_prim) ** 2))),
        "mae_all_targets": float(np.mean(err_all)),
        "p99_abs_err_primary": float(np.quantile(err_prim, 0.99)),
        "max_abs_err_primary": float(np.max(err_prim)),
        "corr_primary": corr,
        "prediction_sd": float(np.std(pred)),
        "target_sd": float(np.std(Y_ev)),
        "fit_seconds": float(fit_sec),
        "pred": pred,
    }


def run_conditioning_benchmark(write_outputs: bool = True) -> dict[str, Any]:
    """Run zero-leakage conditioning benchmark across permitted HySER and 05B folds."""
    hyser = load_hyser_dev_dataset(splits=("train", "validation"), verify_hashes=True)
    X, Y, meta = hyser["X"], hyser["Y"], hyser["meta"]
    tr = (meta["split"] == "train").to_numpy()
    va = (meta["split"] == "validation").to_numpy()
    X_tr, Y_tr = X[tr], Y[tr]
    X_va, Y_va = X[va], Y[va]
    meta_tr = meta.loc[tr].reset_index(drop=True)
    meta_va = meta.loc[va].reset_index(drop=True)

    strategies_hyser = build_conditioning_strategies(X_tr.shape[1])
    rows: list[dict[str, Any]] = []

    # --- Protocol 1: HySER Within-Training 8-Fold LOPO CV (subjects 01-08 ONLY) ---
    train_subjects = sorted(meta_tr["subject"].unique().tolist())
    # Precompute baseline standardized condition number per fold once
    lopo_cond_before: dict[str, float] = {}
    for held in train_subjects:
        fm = (meta_tr["subject"] != held).to_numpy()
        lopo_cond_before[held] = _design_cond(StandardScaler().fit_transform(X_tr[fm]))

    for spec in strategies_hyser:
        fold_records: list[dict[str, Any]] = []
        for held in train_subjects:
            vm = (meta_tr["subject"] == held).to_numpy()
            fm = ~vm
            ev = _evaluate_fold(
                spec,
                X_tr[fm],
                Y_tr[fm],
                X_tr[vm],
                Y_tr[vm],
                groups_tr=meta_tr.loc[fm, "subject"].to_numpy(),
                tasks_tr=meta_tr.loc[fm, "task"].to_numpy(dtype=int),
                tasks_ev=meta_tr.loc[vm, "task"].to_numpy(dtype=int),
            )
            rec = {
                "protocol": "hyser_train_lopo_01_08",
                "dataset": "HySER 2.0.0",
                "fold": f"heldout_sub{held}",
                "is_aggregate": False,
                "method": spec["method"],
                "strategy_family": spec["strategy_family"],
                "params": (
                    f"{spec['params']} [selected_alpha={ev['selected_alpha']}]"
                    if ev["selected_alpha"] is not None
                    else spec["params"]
                ),
                "n_train": int(fm.sum()),
                "n_eval": int(vm.sum()),
                "effective_dim": ev["effective_dim"],
                "train_cond_before": lopo_cond_before[held],
                "train_cond_after": ev["train_cond_after"],
                "coef_l2_norm": ev["coef_l2_norm"],
                "mae_primary": ev["mae_primary"],
                "rmse_primary": ev["rmse_primary"],
                "mae_all_targets": ev["mae_all_targets"],
                "p99_abs_err_primary": ev["p99_abs_err_primary"],
                "max_abs_err_primary": ev["max_abs_err_primary"],
                "corr_primary": ev["corr_primary"],
                "prediction_sd": ev["prediction_sd"],
                "target_sd": ev["target_sd"],
                "fit_seconds": ev["fit_seconds"],
                "force_history": False,
                "task_label_input": False,
                "zero_val_leakage": True,
                "exposure_note": "train-only 8-fold LOPO (01-08); zero validation or confirmation exposure",
            }
            rows.append(rec)
            fold_records.append(rec)

        fdf = pd.DataFrame(fold_records)
        rows.append(
            {
                "protocol": "hyser_train_lopo_01_08",
                "dataset": "HySER 2.0.0",
                "fold": "AGGREGATE_MEAN_8_FOLDS",
                "is_aggregate": True,
                "method": spec["method"],
                "strategy_family": spec["strategy_family"],
                "params": spec["params"],
                "n_train": int(fdf["n_train"].mean()),
                "n_eval": int(fdf["n_eval"].sum()),
                "effective_dim": float(fdf["effective_dim"].mean()),
                "train_cond_before": float(fdf["train_cond_before"].mean()),
                "train_cond_after": float(fdf["train_cond_after"].mean()),
                "coef_l2_norm": float(fdf["coef_l2_norm"].mean()),
                "mae_primary": float(fdf["mae_primary"].mean()),
                "rmse_primary": float(fdf["rmse_primary"].mean()),
                "mae_all_targets": float(fdf["mae_all_targets"].mean()),
                "p99_abs_err_primary": float(fdf["p99_abs_err_primary"].mean()),
                "max_abs_err_primary": float(fdf["max_abs_err_primary"].max()),
                "corr_primary": float(fdf["corr_primary"].mean()),
                "prediction_sd": float(fdf["prediction_sd"].mean()),
                "target_sd": float(fdf["target_sd"].mean()),
                "fit_seconds": float(fdf["fit_seconds"].sum()),
                "force_history": False,
                "task_label_input": False,
                "zero_val_leakage": True,
                "exposure_note": "train-only 8-fold LOPO aggregate (mean across 8 held-out subjects; max for worst error)",
            }
        )

    # --- Protocol 2: HySER Permitted Development Split (train 01-08 -> val 17-18) ---
    dev_cond_before = _design_cond(StandardScaler().fit_transform(X_tr))
    tasks_tr_all = meta_tr["task"].to_numpy(dtype=int)
    tasks_va_all = meta_va["task"].to_numpy(dtype=int)
    for spec in strategies_hyser:
        ev = _evaluate_fold(
            spec,
            X_tr,
            Y_tr,
            X_va,
            Y_va,
            groups_tr=meta_tr["subject"].to_numpy(),
            tasks_tr=tasks_tr_all,
            tasks_ev=tasks_va_all,
        )
        pred_va = ev["pred"]
        # Per validation participant-session breakdown
        for (sub, ses), grp in meta_va.groupby(["subject", "session"]):
            ix = grp.index.to_numpy()
            t_ix = tasks_va_all[ix] - 1
            p_s = pred_va[ix, t_ix]
            y_s = Y_va[ix, t_ix]
            e_s = np.abs(p_s - y_s)
            c_s = float(np.corrcoef(p_s, y_s)[0, 1]) if (np.std(p_s) > 0 and np.std(y_s) > 0) else np.nan
            rows.append(
                {
                    "protocol": "hyser_dev_01_08_to_17_18",
                    "dataset": "HySER 2.0.0",
                    "fold": f"val_sub{sub}_ses{ses}",
                    "is_aggregate": False,
                    "method": spec["method"],
                    "strategy_family": spec["strategy_family"],
                    "params": (
                        f"{spec['params']} [selected_alpha={ev['selected_alpha']}]"
                        if ev["selected_alpha"] is not None
                        else spec["params"]
                    ),
                    "n_train": int(len(X_tr)),
                    "n_eval": int(len(ix)),
                    "effective_dim": ev["effective_dim"],
                    "train_cond_before": dev_cond_before,
                    "train_cond_after": ev["train_cond_after"],
                    "coef_l2_norm": ev["coef_l2_norm"],
                    "mae_primary": float(e_s.mean()),
                    "rmse_primary": float(np.sqrt(np.mean((p_s - y_s) ** 2))),
                    "mae_all_targets": float(np.abs(pred_va[ix] - Y_va[ix]).mean()),
                    "p99_abs_err_primary": float(np.quantile(e_s, 0.99)),
                    "max_abs_err_primary": float(np.max(e_s)),
                    "corr_primary": c_s,
                    "prediction_sd": float(np.std(pred_va[ix])),
                    "target_sd": float(np.std(Y_va[ix])),
                    "fit_seconds": ev["fit_seconds"],
                    "force_history": False,
                    "task_label_input": False,
                    "zero_val_leakage": True,
                    "exposure_note": "previously exposed dev validation 17-18; fit strictly on train 01-08; not independent confirmation",
                }
            )
        rows.append(
            {
                "protocol": "hyser_dev_01_08_to_17_18",
                "dataset": "HySER 2.0.0",
                "fold": "AGGREGATE_VAL_17_18",
                "is_aggregate": True,
                "method": spec["method"],
                "strategy_family": spec["strategy_family"],
                "params": (
                    f"{spec['params']} [selected_alpha={ev['selected_alpha']}]"
                    if ev["selected_alpha"] is not None
                    else spec["params"]
                ),
                "n_train": int(len(X_tr)),
                "n_eval": int(len(X_va)),
                "effective_dim": ev["effective_dim"],
                "train_cond_before": dev_cond_before,
                "train_cond_after": ev["train_cond_after"],
                "coef_l2_norm": ev["coef_l2_norm"],
                "mae_primary": ev["mae_primary"],
                "rmse_primary": ev["rmse_primary"],
                "mae_all_targets": ev["mae_all_targets"],
                "p99_abs_err_primary": ev["p99_abs_err_primary"],
                "max_abs_err_primary": ev["max_abs_err_primary"],
                "corr_primary": ev["corr_primary"],
                "prediction_sd": ev["prediction_sd"],
                "target_sd": ev["target_sd"],
                "fit_seconds": ev["fit_seconds"],
                "force_history": False,
                "task_label_input": False,
                "zero_val_leakage": True,
                "exposure_note": "previously exposed dev validation 17-18 aggregate; fit strictly on train 01-08",
            }
        )

    # --- Protocol 3 & 4: Cross-Dataset Permitted Training Checks (Neuromotor Wrist & ForceBand) ---
    rep_datasets = load_representative_training_datasets()
    for ds_key, proto_name in [
        ("generic_neuromotor_wrist", "neuromotor_wrist_cross_recording_train"),
        ("forceband_train", "forceband_train_chronological_blocks"),
    ]:
        ds = rep_datasets[ds_key]
        Xr, Yr, groups = ds["X"], ds["Y"], ds["groups"]
        strats = build_conditioning_strategies(Xr.shape[1])
        # Keep representative subset covering all 5 strategy families + reference
        keep_families = {
            "reference_baseline",
            "standard_zscore",
            "robust_median_iqr",
            "winsorization_clipping",
            "pca_svd_projection",
            "huber_l2_linear",
        }
        # Deduplicate rank16/rank32 if n_features < 32
        seen_names: set[str] = set()
        unique_g = sorted(set(groups.tolist()))
        cond_b = {
            g: _design_cond(StandardScaler().fit_transform(Xr[groups != g]))
            for g in unique_g
        }
        for spec in strats:
            if spec["strategy_family"] not in keep_families:
                continue
            if spec["method"] in seen_names or "inner_cv_alphas" in spec:
                continue
            seen_names.add(spec["method"])
            f_recs: list[dict[str, Any]] = []
            for g in unique_g:
                vm = groups == g
                fm = ~vm
                ev = _evaluate_fold(spec, Xr[fm], Yr[fm], Xr[vm], Yr[vm])
                rec = {
                    "protocol": proto_name,
                    "dataset": ds_key,
                    "fold": f"heldout_{g}",
                    "is_aggregate": False,
                    "method": spec["method"],
                    "strategy_family": spec["strategy_family"],
                    "params": spec["params"],
                    "n_train": int(fm.sum()),
                    "n_eval": int(vm.sum()),
                    "effective_dim": ev["effective_dim"],
                    "train_cond_before": cond_b[g],
                    "train_cond_after": ev["train_cond_after"],
                    "coef_l2_norm": ev["coef_l2_norm"],
                    "mae_primary": ev["mae_primary"],
                    "rmse_primary": ev["rmse_primary"],
                    "mae_all_targets": ev["mae_all_targets"],
                    "p99_abs_err_primary": ev["p99_abs_err_primary"],
                    "max_abs_err_primary": ev["max_abs_err_primary"],
                    "corr_primary": ev["corr_primary"],
                    "prediction_sd": ev["prediction_sd"],
                    "target_sd": ev["target_sd"],
                    "fit_seconds": ev["fit_seconds"],
                    "force_history": False,
                    "task_label_input": False,
                    "zero_val_leakage": True,
                    "exposure_note": "bounded local training recordings verified in reader verification; zero reserve exposure",
                }
                rows.append(rec)
                f_recs.append(rec)
            fdf = pd.DataFrame(f_recs)
            rows.append(
                {
                    "protocol": proto_name,
                    "dataset": ds_key,
                    "fold": f"AGGREGATE_MEAN_{len(unique_g)}_FOLDS",
                    "is_aggregate": True,
                    "method": spec["method"],
                    "strategy_family": spec["strategy_family"],
                    "params": spec["params"],
                    "n_train": int(fdf["n_train"].mean()),
                    "n_eval": int(fdf["n_eval"].sum()),
                    "effective_dim": float(fdf["effective_dim"].mean()),
                    "train_cond_before": float(fdf["train_cond_before"].mean()),
                    "train_cond_after": float(fdf["train_cond_after"].mean()),
                    "coef_l2_norm": float(fdf["coef_l2_norm"].mean()),
                    "mae_primary": float(fdf["mae_primary"].mean()),
                    "rmse_primary": float(fdf["rmse_primary"].mean()),
                    "mae_all_targets": float(fdf["mae_all_targets"].mean()),
                    "p99_abs_err_primary": float(fdf["p99_abs_err_primary"].mean()),
                    "max_abs_err_primary": float(fdf["max_abs_err_primary"].max()),
                    "corr_primary": float(fdf["corr_primary"].mean()),
                    "prediction_sd": float(fdf["prediction_sd"].mean()),
                    "target_sd": float(fdf["target_sd"].mean()),
                    "fit_seconds": float(fdf["fit_seconds"].sum()),
                    "force_history": False,
                    "task_label_input": False,
                    "zero_val_leakage": True,
                    "exposure_note": "bounded local training recordings aggregate; zero reserve exposure",
                }
            )

    df = pd.DataFrame(rows)
    if write_outputs:
        ensure_output_dirs()
        df.to_csv(RESULTS_SHIFT / "Conditioning_Shift_Benchmark.csv", index=False)

    return {
        "total_rows": len(df),
        "protocols": sorted(df["protocol"].unique().tolist()),
        "methods_count": int(df["method"].nunique()),
        "df": df,
    }


if __name__ == "__main__":
    res = run_conditioning_benchmark(write_outputs=True)
    df = res["df"]
    print(
        json.dumps(
            {
                "total_rows": res["total_rows"],
                "protocols": res["protocols"],
                "methods_count": res["methods_count"],
            },
            indent=2,
        )
    )
    for proto in ["hyser_train_lopo_01_08", "hyser_dev_01_08_to_17_18"]:
        print(f"\n=== {proto} (Aggregate) ===")
        sub = df[(df["protocol"] == proto) & (df["is_aggregate"])].sort_values("mae_primary")
        print(
            sub[
                [
                    "method",
                    "strategy_family",
                    "effective_dim",
                    "mae_primary",
                    "rmse_primary",
                    "corr_primary",
                    "coef_l2_norm",
                ]
            ].to_string(index=False)
        )
