"""D5 — Classical Regressor Suite with Matched Input Privileges & Zero Leakage.

Wraps Task 05C/05D conditioning (`TrainOnlyFiniteColumnImputer -> StandardScaler
-> FixedSymClipper -> optional TrainOnlyRegularizedSVD`) across all classical
regression families:
  - Reference baselines: Training-Mean, Training-Median
  - Linear & Regularized: Ridge (inner-CV alpha), Elastic Net (inner-CV alpha, l1_ratio)
  - Latent-Space: Partial Least Squares (PLSRegression, inner-CV n_components)
  - Kernel: SVR (RBF inner-CV C/epsilon) and LinearSVR (inner-CV C)
  - Tree & Ensemble: Random Forest, Extra Trees, HistGradientBoosting (bounded depth/L2)

All imputers, scalers, clippers, SVD/PLS bases, and inner-CV hyperparameters
are fit STRICTLY inside training folds (`zero_val_leakage=True`).
"""

from __future__ import annotations

import os
import sys
import time
from pathlib import Path
from typing import Any

os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")

import numpy as np
from sklearn.base import BaseEstimator, RegressorMixin, TransformerMixin, clone
from sklearn.cross_decomposition import PLSRegression
from sklearn.dummy import DummyRegressor
from sklearn.ensemble import (
    ExtraTreesRegressor,
    HistGradientBoostingRegressor,
    RandomForestRegressor,
)
from sklearn.linear_model import ElasticNet, Ridge
from sklearn.preprocessing import StandardScaler
from sklearn.svm import LinearSVR, SVR

TASK_05E_DIR = Path(__file__).resolve().parent
REPO_ROOT = TASK_05E_DIR.parents[1]
TASK_05C_DIR = REPO_ROOT / "output" / "task_05c"
TASK_05D_DIR = REPO_ROOT / "output" / "task_05d"

for p in (str(TASK_05C_DIR), str(TASK_05D_DIR)):
    if p not in sys.path:
        sys.path.insert(0, p)

from conditioning_benchmark import FixedSymClipper, TrainOnlyRegularizedSVD


class TrainOnlyFiniteColumnImputer(BaseEstimator, TransformerMixin):
    """Drop all-NaN columns and median-impute partial NaNs strictly from X_train."""

    def fit(self, X: np.ndarray, y: np.ndarray | None = None) -> "TrainOnlyFiniteColumnImputer":
        arr = np.asarray(X, dtype=np.float64)
        if arr.ndim != 2:
            raise ValueError(f"Expected 2D array, got shape {arr.shape}")
        finite = np.isfinite(arr)
        self.keep_mask_ = np.any(finite, axis=0)
        if not np.any(self.keep_mask_):
            raise ValueError("All columns are non-finite in training fold")
        kept = arr[:, self.keep_mask_]
        meds = np.zeros(kept.shape[1], dtype=np.float64)
        for j in range(kept.shape[1]):
            col = kept[:, j]
            f = np.isfinite(col)
            meds[j] = float(np.median(col[f])) if np.any(f) else 0.0
        self.medians_ = meds
        self.n_features_in_ = arr.shape[1]
        self.n_features_kept_ = int(np.sum(self.keep_mask_))
        return self

    def transform(self, X: np.ndarray) -> np.ndarray:
        if not hasattr(self, "keep_mask_"):
            raise RuntimeError("TrainOnlyFiniteColumnImputer must be fit() before transform()")
        arr = np.asarray(X, dtype=np.float64)
        kept = arr[:, self.keep_mask_].copy()
        bad = ~np.isfinite(kept)
        if np.any(bad):
            rows, cols = np.where(bad)
            kept[rows, cols] = self.medians_[cols]
        return kept


class TrainOnlyConditionedPreprocessor(BaseEstimator, TransformerMixin):
    """Unified zero-leakage preprocessor: Impute -> StandardScaler -> zClip -> optional SVD."""

    def __init__(
        self,
        clip_z: float = 5.0,
        use_svd: bool = True,
        svd_variance_threshold: float | None = 0.95,
        svd_max_components: int | None = None,
    ) -> None:
        self.clip_z = float(clip_z)
        self.use_svd = bool(use_svd)
        self.svd_variance_threshold = svd_variance_threshold
        self.svd_max_components = svd_max_components

    def fit(self, X: np.ndarray, y: np.ndarray | None = None) -> "TrainOnlyConditionedPreprocessor":
        self.imputer_ = TrainOnlyFiniteColumnImputer().fit(X)
        X_imp = self.imputer_.transform(X)
        self.scaler_ = StandardScaler().fit(X_imp)
        self.clipper_ = FixedSymClipper(self.clip_z).fit(X_imp)
        Z = self.clipper_.transform(self.scaler_.transform(X_imp))

        self.svd_: TrainOnlyRegularizedSVD | None = None
        if self.use_svd and Z.shape[1] > 4:
            if self.svd_variance_threshold is not None:
                svd = TrainOnlyRegularizedSVD(variance_threshold=self.svd_variance_threshold).fit(Z)
                if self.svd_max_components is not None and svd.n_components_ > self.svd_max_components:
                    svd = TrainOnlyRegularizedSVD(n_components=min(self.svd_max_components, Z.shape[1])).fit(Z)
                self.svd_ = svd
            elif self.svd_max_components is not None:
                self.svd_ = TrainOnlyRegularizedSVD(
                    n_components=min(int(self.svd_max_components), Z.shape[1])
                ).fit(Z)
        self.n_features_out_ = self.svd_.n_components_ if self.svd_ is not None else Z.shape[1]
        return self

    def transform(self, X: np.ndarray) -> np.ndarray:
        if not hasattr(self, "imputer_"):
            raise RuntimeError("Preprocessor must be fit() before transform()")
        Z = self.clipper_.transform(self.scaler_.transform(self.imputer_.transform(X)))
        if self.svd_ is not None:
            return self.svd_.transform(Z)
        return Z


class MultiOutputRegressorAdapter(BaseEstimator, RegressorMixin):
    """Deterministic multi-output wrapper for 1D-target regressors (SVR, LinearSVR, HGB, etc.)."""

    def __init__(self, base_estimator: BaseEstimator) -> None:
        self.base_estimator = base_estimator

    def fit(self, X: np.ndarray, y: np.ndarray) -> "MultiOutputRegressorAdapter":
        X_arr = np.asarray(X, dtype=np.float64)
        Y_arr = np.asarray(y, dtype=np.float64)
        self.was_1d_ = Y_arr.ndim == 1
        if Y_arr.ndim == 1:
            Y_arr = Y_arr[:, None]
        self.estimators_ = []
        for j in range(Y_arr.shape[1]):
            est = clone(self.base_estimator)
            est.fit(X_arr, Y_arr[:, j])
            self.estimators_.append(est)
        return self

    def predict(self, X: np.ndarray) -> np.ndarray:
        X_arr = np.asarray(X, dtype=np.float64)
        preds = np.column_stack([est.predict(X_arr) for est in self.estimators_])
        return preds[:, 0] if self.was_1d_ else preds


def _score_regression(
    pred: np.ndarray,
    y_true: np.ndarray,
    tasks_eval: np.ndarray | None = None,
) -> dict[str, float]:
    # NOTE: with no `tasks`, multi-output targets are flattened, so R² and r are POOLED across outputs.
    # For emg2pose (20 DoFs) a constant per-joint predictor scores pooled R² ≈ 0.935; use per-output R²
    # instead (scripts/recompute_emg2pose_metrics.py). ForceBand (5 fingers) and Neuromotor (2 angles) are
    # also pooled here.
    p = np.asarray(pred, dtype=np.float64)
    y = np.asarray(y_true, dtype=np.float64)
    if p.ndim == 1:
        p = p[:, None]
    if y.ndim == 1:
        y = y[:, None]
    err_all = np.abs(p - y)
    if tasks_eval is not None:
        t_ix = np.asarray(tasks_eval, dtype=int) - 1
        p_prim = p[np.arange(len(y)), t_ix]
        y_prim = y[np.arange(len(y)), t_ix]
    else:
        p_prim = p.ravel()
        y_prim = y.ravel()

    err_prim = np.abs(p_prim - y_prim)
    mse = float(np.mean((p_prim - y_prim) ** 2))
    var_y = float(np.var(y_prim))
    r2 = 1.0 - (mse / var_y) if var_y > 1e-30 else np.nan
    corr = (
        float(np.corrcoef(p_prim, y_prim)[0, 1])
        if (np.std(p_prim) > 1e-15 and np.std(y_prim) > 1e-15)
        else np.nan
    )
    return {
        "mae_primary": float(np.mean(err_prim)),
        "rmse_primary": float(np.sqrt(mse)),
        "mae_all_targets": float(np.mean(err_all)),
        "corr_primary": corr,
        "r2_primary": float(r2),
    }


def _select_inner_cv_params(
    X_tr: np.ndarray,
    Y_tr: np.ndarray,
    groups_tr: np.ndarray | None,
    preproc_template: TrainOnlyConditionedPreprocessor,
    param_grid: list[dict[str, Any]],
    estimator_builder: Any,
    tasks_tr: np.ndarray | None = None,
    max_inner_samples: int | None = None,
    seed: int = 42,
) -> dict[str, Any]:
    """Select hyperparameters strictly inside training fold via group-disjoint inner CV."""
    if len(param_grid) == 1:
        return dict(param_grid[0])

    if groups_tr is None:
        # Deterministic 3-block chronological inner split inside training fold
        n = len(X_tr)
        groups_use = np.asarray([min(2, (i * 3) // max(1, n)) for i in range(n)])
    else:
        groups_use = np.asarray(groups_tr)

    unique_g = sorted(set(groups_use.tolist()))
    if len(unique_g) < 2:
        return dict(param_grid[0])

    # Cap inner CV folds to at most 4 deterministic folds for fast, bounded CPU runtime
    if len(unique_g) > 4:
        fold_assign = np.zeros(len(groups_use), dtype=int)
        for idx, g in enumerate(unique_g):
            fold_assign[groups_use == g] = idx % 4
        eval_folds = [0, 1, 2, 3]
    else:
        fold_assign = np.asarray([unique_g.index(g) for g in groups_use], dtype=int)
        eval_folds = list(range(len(unique_g)))

    rng = np.random.default_rng(seed)
    mae_sums = [0.0 for _ in param_grid]
    for f_id in eval_folds:
        vm = fold_assign == f_id
        fm = ~vm
        pre = clone(preproc_template).fit(X_tr[fm])
        Z_fm = pre.transform(X_tr[fm])
        Z_vm = pre.transform(X_tr[vm])
        Y_fm = Y_tr[fm]
        Y_vm = Y_tr[vm]
        t_vm = None if tasks_tr is None else tasks_tr[vm]

        # Optional deterministic subsampling inside inner CV only for expensive kernels (SVR RBF)
        if max_inner_samples is not None and len(Z_fm) > max_inner_samples:
            sub_idx = np.sort(rng.choice(len(Z_fm), size=max_inner_samples, replace=False))
            Z_fm_fit = Z_fm[sub_idx]
            Y_fm_fit = Y_fm[sub_idx]
        else:
            Z_fm_fit, Y_fm_fit = Z_fm, Y_fm

        for p_idx, params in enumerate(param_grid):
            est = estimator_builder(params, Z_fm_fit.shape[1], len(Z_fm_fit))
            est.fit(Z_fm_fit, Y_fm_fit)
            pred = est.predict(Z_vm)
            mae_sums[p_idx] += _score_regression(pred, Y_vm, t_vm)["mae_primary"]

    best_idx = int(np.argmin(mae_sums))
    return dict(param_grid[best_idx])


class ConditionedD5Regressor(BaseEstimator, RegressorMixin):
    """Unified zero-leakage D5 classical regressor with optional train-only inner-CV selection."""

    def __init__(
        self,
        model_name: str,
        seed: int = 42,
        clip_z: float = 5.0,
        svd_variance_threshold: float = 0.95,
        max_svr_train_samples: int = 2000,
    ) -> None:
        self.model_name = model_name
        self.seed = int(seed)
        self.clip_z = float(clip_z)
        self.svd_variance_threshold = float(svd_variance_threshold)
        self.max_svr_train_samples = int(max_svr_train_samples)

    def _get_spec(self) -> tuple[TrainOnlyConditionedPreprocessor, list[dict[str, Any]], Any, int | None]:
        name = self.model_name
        seed = self.seed
        if name == "training_mean":
            return (
                TrainOnlyConditionedPreprocessor(clip_z=self.clip_z, use_svd=False),
                [{}],
                lambda p, d, n: DummyRegressor(strategy="mean"),
                None,
            )
        if name == "training_median":
            return (
                TrainOnlyConditionedPreprocessor(clip_z=self.clip_z, use_svd=False),
                [{}],
                lambda p, d, n: DummyRegressor(strategy="median"),
                None,
            )
        if name == "ridge_inner_cv":
            return (
                TrainOnlyConditionedPreprocessor(
                    clip_z=self.clip_z, use_svd=True, svd_variance_threshold=self.svd_variance_threshold
                ),
                [{"alpha": a} for a in (10.0, 100.0, 1000.0, 10000.0)],
                lambda p, d, n: Ridge(alpha=p["alpha"]),
                None,
            )
        if name == "elastic_net_inner_cv":
            return (
                TrainOnlyConditionedPreprocessor(
                    clip_z=self.clip_z, use_svd=True, svd_variance_threshold=self.svd_variance_threshold, svd_max_components=32
                ),
                [
                    {"alpha": a, "l1_ratio": l1}
                    for a in (1e-3, 1e-2, 1e-1)
                    for l1 in (0.15, 0.5, 0.85)
                ],
                lambda p, d, n: ElasticNet(
                    alpha=p["alpha"], l1_ratio=p["l1_ratio"], max_iter=1500, random_state=seed
                ),
                None,
            )
        if name == "pls_inner_cv":
            return (
                TrainOnlyConditionedPreprocessor(clip_z=self.clip_z, use_svd=False),
                [{"n_components": k} for k in (4, 8, 16, 24)],
                lambda p, d, n: PLSRegression(
                    n_components=max(1, min(p["n_components"], d, n - 1)), scale=False
                ),
                None,
            )
        if name == "svr_linear_inner_cv":
            return (
                TrainOnlyConditionedPreprocessor(
                    clip_z=self.clip_z, use_svd=True, svd_variance_threshold=self.svd_variance_threshold, svd_max_components=32
                ),
                [{"C": c, "epsilon": 0.01} for c in (0.01, 0.1, 1.0)],
                lambda p, d, n: MultiOutputRegressorAdapter(
                    LinearSVR(
                        C=p["C"],
                        epsilon=p["epsilon"],
                        loss="squared_epsilon_insensitive",
                        dual=False,
                        tol=1e-3,
                        max_iter=1000,
                        random_state=seed,
                    )
                ),
                None,
            )
        if name == "svr_rbf_inner_cv":
            return (
                TrainOnlyConditionedPreprocessor(
                    clip_z=self.clip_z, use_svd=True, svd_variance_threshold=self.svd_variance_threshold, svd_max_components=24
                ),
                [{"C": c, "epsilon": 0.02} for c in (0.1, 1.0, 10.0)],
                lambda p, d, n: MultiOutputRegressorAdapter(
                    SVR(kernel="rbf", C=p["C"], epsilon=p["epsilon"], cache_size=256)
                ),
                min(1000, self.max_svr_train_samples),
            )
        if name == "random_forest":
            return (
                TrainOnlyConditionedPreprocessor(
                    clip_z=self.clip_z, use_svd=True, svd_variance_threshold=self.svd_variance_threshold, svd_max_components=32
                ),
                [{}],
                lambda p, d, n: RandomForestRegressor(
                    n_estimators=60,
                    max_depth=8,
                    min_samples_leaf=10,
                    max_features="sqrt",
                    random_state=seed,
                    n_jobs=1,
                ),
                None,
            )
        if name == "extra_trees":
            return (
                TrainOnlyConditionedPreprocessor(
                    clip_z=self.clip_z, use_svd=True, svd_variance_threshold=self.svd_variance_threshold, svd_max_components=32
                ),
                [{}],
                lambda p, d, n: ExtraTreesRegressor(
                    n_estimators=60,
                    max_depth=10,
                    min_samples_leaf=8,
                    max_features="sqrt",
                    random_state=seed,
                    n_jobs=1,
                ),
                None,
            )
        if name == "hist_gradient_boosting":
            return (
                TrainOnlyConditionedPreprocessor(
                    clip_z=self.clip_z, use_svd=True, svd_variance_threshold=self.svd_variance_threshold, svd_max_components=32
                ),
                [{}],
                lambda p, d, n: MultiOutputRegressorAdapter(
                    HistGradientBoostingRegressor(
                        max_iter=80,
                        max_depth=4,
                        learning_rate=0.05,
                        l2_regularization=10.0,
                        min_samples_leaf=20,
                        random_state=seed,
                    )
                ),
                None,
            )
        raise ValueError(f"Unknown D5 regressor model_name: {name}")

    def fit(
        self,
        X: np.ndarray,
        y: np.ndarray,
        groups: np.ndarray | None = None,
        tasks: np.ndarray | None = None,
    ) -> "ConditionedD5Regressor":
        X_arr = np.asarray(X, dtype=np.float64)
        Y_arr = np.asarray(y, dtype=np.float64)
        pre_tpl, grid, builder, max_inner = self._get_spec()

        best_params = _select_inner_cv_params(
            X_arr,
            Y_arr,
            groups,
            pre_tpl,
            grid,
            builder,
            tasks_tr=tasks,
            max_inner_samples=max_inner,
            seed=self.seed,
        )
        self.selected_params_ = best_params
        self.preproc_ = clone(pre_tpl).fit(X_arr)
        Z_tr = self.preproc_.transform(X_arr)

        # Deterministic bounded subsampling for RBF SVR final fit only when n_train > max_svr_train_samples
        if self.model_name == "svr_rbf_inner_cv" and len(Z_tr) > self.max_svr_train_samples:
            rng = np.random.default_rng(self.seed)
            idx = np.sort(rng.choice(len(Z_tr), size=self.max_svr_train_samples, replace=False))
            Z_fit, Y_fit = Z_tr[idx], Y_arr[idx]
        else:
            Z_fit, Y_fit = Z_tr, Y_arr

        self.estimator_ = builder(best_params, Z_fit.shape[1], len(Z_fit))
        self.estimator_.fit(Z_fit, Y_fit)
        self.effective_dim_ = int(self.preproc_.n_features_out_)
        return self

    def predict(self, X: np.ndarray) -> np.ndarray:
        if not hasattr(self, "estimator_"):
            raise RuntimeError("ConditionedD5Regressor must be fit() before predict()")
        Z = self.preproc_.transform(X)
        pred = np.asarray(self.estimator_.predict(Z), dtype=np.float64)
        return pred


D5_REGRESSOR_FAMILIES: list[tuple[str, str]] = [
    ("training_mean", "reference_baseline"),
    ("training_median", "reference_baseline"),
    ("ridge_inner_cv", "linear_regularized"),
    ("elastic_net_inner_cv", "linear_regularized"),
    ("pls_inner_cv", "latent_space"),
    ("svr_linear_inner_cv", "kernel_regression"),
    ("svr_rbf_inner_cv", "kernel_regression"),
    ("random_forest", "tree_ensemble"),
    ("extra_trees", "tree_ensemble"),
    ("hist_gradient_boosting", "tree_ensemble"),
]


def fit_eval_d5_regressor(
    model_name: str,
    X_tr: np.ndarray,
    Y_tr: np.ndarray,
    X_ev: np.ndarray,
    Y_ev: np.ndarray,
    groups_tr: np.ndarray | None = None,
    tasks_tr: np.ndarray | None = None,
    tasks_ev: np.ndarray | None = None,
    seed: int = 42,
) -> dict[str, Any]:
    """Fit and evaluate a single D5 regressor fold with timing and zero validation leakage."""
    t0 = time.perf_counter()
    model = ConditionedD5Regressor(model_name=model_name, seed=seed)
    model.fit(X_tr, Y_tr, groups=groups_tr, tasks=tasks_tr)
    fit_s = time.perf_counter() - t0

    t1 = time.perf_counter()
    pred = model.predict(X_ev)
    infer_s = time.perf_counter() - t1

    metrics = _score_regression(pred, Y_ev, tasks_eval=tasks_ev)
    metrics.update(
        {
            "effective_dim": int(model.effective_dim_),
            "selected_params": str(model.selected_params_),
            "fit_seconds": float(fit_s),
            "infer_seconds": float(infer_s),
        }
    )
    return metrics
