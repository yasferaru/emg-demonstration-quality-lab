"""D5 — Causal Temporal Stacking & Discrete Sequence Classifiers.

Implements:
  1. Strict boundary-safe causal temporal feature stacking `[t - L, ..., t]`
     that NEVER crosses trial/recording boundaries and NEVER reads future frames `t + k`.
  2. Boundary-safety verification utility (`verify_causal_lag_boundaries`).
  3. Causal temporal regressors (Ridge / HistGradientBoosting over causal lag histories).
  4. Classical discrete gesture classifiers (Majority Dummy, Regularized Logistic
     Regression, Shrinkage LDA, Random Forest, HistGradientBoosting) with train-only
     causal EMA probability smoothing and train-only causal forward Markov filtering.
"""

from __future__ import annotations

import os
import time
from typing import Any

os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")

import numpy as np
from sklearn.base import BaseEstimator, ClassifierMixin, clone
from sklearn.discriminant_analysis import LinearDiscriminantAnalysis
from sklearn.dummy import DummyClassifier
from sklearn.ensemble import HistGradientBoostingClassifier, RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, balanced_accuracy_score, f1_score

from emgqlab.methods.d5_regressors import (
    ConditionedD5Regressor,
    TrainOnlyConditionedPreprocessor,
    fit_eval_d5_regressor,
)


def build_causal_lag_features(
    X: np.ndarray,
    trial_ids: np.ndarray,
    n_lags: int = 3,
    pad_mode: str = "edge",
) -> np.ndarray:
    """Stack causal historical feature windows [X(t-L), ..., X(t)] within each trial_id.

    Guarantees:
      - Strictly causal: output row `t` depends ONLY on indices `<= t` within the same
        contiguous trial segment (`trial_ids[s] == trial_ids[t]`).
      - Zero cross-trial bleed: at trial start, missing past lags are padded using
        either the trial's first window (`pad_mode="edge"`) or zeros (`pad_mode="zero"`).
      - Zero future lookahead: modifying any row `> t` cannot change output row `t`.
    """
    arr = np.asarray(X, dtype=np.float64)
    if arr.ndim != 2:
        raise ValueError(f"Expected 2D feature array, got shape {arr.shape}")
    tids = np.asarray(trial_ids)
    if len(tids) != len(arr):
        raise ValueError("trial_ids length must match X rows")
    if n_lags < 0:
        raise ValueError("n_lags must be >= 0")
    if pad_mode not in ("edge", "zero"):
        raise ValueError("pad_mode must be 'edge' or 'zero'")
    if n_lags == 0:
        return arr.copy()

    N, D = arr.shape
    out = np.empty((N, D * (n_lags + 1)), dtype=np.float64)

    # Identify contiguous trial segments without reordering
    seg_start = 0
    while seg_start < N:
        seg_end = seg_start + 1
        while seg_end < N and tids[seg_end] == tids[seg_start]:
            seg_end += 1
        seg = arr[seg_start:seg_end]
        L_seg = seg_end - seg_start
        for lag_idx, lag in enumerate(range(n_lags, -1, -1)):
            col_lo = lag_idx * D
            col_hi = (lag_idx + 1) * D
            if lag == 0:
                out[seg_start:seg_end, col_lo:col_hi] = seg
            else:
                # For local index i: source is i - lag if i >= lag else padded
                if L_seg > lag:
                    out[seg_start + lag : seg_end, col_lo:col_hi] = seg[: L_seg - lag]
                n_pad = min(lag, L_seg)
                if pad_mode == "edge":
                    out[seg_start : seg_start + n_pad, col_lo:col_hi] = seg[0:1]
                else:
                    out[seg_start : seg_start + n_pad, col_lo:col_hi] = 0.0
        seg_start = seg_end

    return out


def verify_causal_lag_boundaries(
    X: np.ndarray,
    trial_ids: np.ndarray,
    n_lags: int = 3,
    pad_mode: str = "edge",
) -> dict[str, bool]:
    """Assert zero future-frame leakage and zero cross-trial lag bleed."""
    base = build_causal_lag_features(X, trial_ids, n_lags=n_lags, pad_mode=pad_mode)
    N = len(X)
    tids = np.asarray(trial_ids)

    # 1. Future-leakage test: poison second half of every trial and verify first sample unaffected
    X_fut = np.asarray(X, dtype=np.float64).copy()
    mid = N // 2
    if mid + 1 < N:
        X_fut[mid + 1 :] = 1e9
        out_fut = build_causal_lag_features(X_fut, tids, n_lags=n_lags, pad_mode=pad_mode)
        no_future_leak = bool(np.array_equal(base[: mid + 1], out_fut[: mid + 1]))
    else:
        no_future_leak = True

    # 2. Cross-trial bleed test: poison every sample of trial 0 and verify trial 1..end unchanged
    first_tid = tids[0]
    other_mask = tids != first_tid
    if np.any(other_mask):
        X_cross = np.asarray(X, dtype=np.float64).copy()
        X_cross[~other_mask] = -1e9
        out_cross = build_causal_lag_features(X_cross, tids, n_lags=n_lags, pad_mode=pad_mode)
        no_cross_trial_bleed = bool(np.array_equal(base[other_mask], out_cross[other_mask]))
    else:
        no_cross_trial_bleed = True

    return {
        "no_future_leak": no_future_leak,
        "no_cross_trial_bleed": no_cross_trial_bleed,
        "all_passed": no_future_leak and no_cross_trial_bleed,
    }


def fit_eval_causal_lag_regressor(
    base_model_name: str,
    X_tr: np.ndarray,
    Y_tr: np.ndarray,
    trial_ids_tr: np.ndarray,
    X_ev: np.ndarray,
    Y_ev: np.ndarray,
    trial_ids_ev: np.ndarray,
    n_lags: int = 3,
    groups_tr: np.ndarray | None = None,
    tasks_tr: np.ndarray | None = None,
    tasks_ev: np.ndarray | None = None,
    seed: int = 42,
) -> dict[str, Any]:
    """Build boundary-safe causal lags separately inside train and eval, then run D5 regressor."""
    X_tr_lag = build_causal_lag_features(X_tr, trial_ids_tr, n_lags=n_lags, pad_mode="edge")
    X_ev_lag = build_causal_lag_features(X_ev, trial_ids_ev, n_lags=n_lags, pad_mode="edge")
    return fit_eval_d5_regressor(
        model_name=base_model_name,
        X_tr=X_tr_lag,
        Y_tr=Y_tr,
        X_ev=X_ev_lag,
        Y_ev=Y_ev,
        groups_tr=groups_tr,
        tasks_tr=tasks_tr,
        tasks_ev=tasks_ev,
        seed=seed,
    )


class TrainOnlyCausalEMASmoother:
    """Strictly causal exponential moving average smoother over class probabilities.

    Resets cleanly at every trial_id boundary; gamma is selected on train only.
    """

    def __init__(self, gamma: float = 0.5) -> None:
        if not (0.0 < gamma <= 1.0):
            raise ValueError("gamma must be in (0, 1]")
        self.gamma = float(gamma)

    def smooth(self, probs: np.ndarray, trial_ids: np.ndarray) -> np.ndarray:
        P = np.asarray(probs, dtype=np.float64)
        tids = np.asarray(trial_ids)
        out = np.empty_like(P)
        g = self.gamma
        for i in range(len(P)):
            if i == 0 or tids[i] != tids[i - 1]:
                out[i] = P[i]
            else:
                out[i] = g * P[i] + (1.0 - g) * out[i - 1]
        return out


class TrainOnlyCausalMarkovFilter:
    """Strictly causal forward-only Markov filter fit on training class sequences only.

    Estimates initial prior pi and transition matrix T(j | i) within training
    trial_ids (never crossing trial boundaries), then runs forward-only filtering
    alpha_t(j) proportional to P_obs(j | x_t) * sum_i alpha_{t-1}(i) T(j | i).
    """

    def __init__(self, laplace_alpha: float = 1.0, obs_temp: float = 1.0) -> None:
        self.laplace_alpha = float(laplace_alpha)
        self.obs_temp = float(obs_temp)

    def fit(self, y_train: np.ndarray, trial_ids_train: np.ndarray, classes: np.ndarray) -> "TrainOnlyCausalMarkovFilter":
        y = np.asarray(y_train)
        tids = np.asarray(trial_ids_train)
        self.classes_ = np.asarray(classes)
        K = len(self.classes_)
        c2i = {c: idx for idx, c in enumerate(self.classes_)}
        yi = np.asarray([c2i[v] for v in y], dtype=int)

        trans = np.full((K, K), self.laplace_alpha, dtype=np.float64)
        init = np.full(K, self.laplace_alpha, dtype=np.float64)
        for i in range(len(yi)):
            if i == 0 or tids[i] != tids[i - 1]:
                init[yi[i]] += 1.0
            else:
                trans[yi[i - 1], yi[i]] += 1.0
        self.init_prior_ = init / np.sum(init)
        self.transition_ = trans / np.sum(trans, axis=1, keepdims=True)
        return self

    def filter(self, probs: np.ndarray, trial_ids: np.ndarray) -> np.ndarray:
        if not hasattr(self, "transition_"):
            raise RuntimeError("TrainOnlyCausalMarkovFilter must be fit() before filter()")
        P = np.clip(np.asarray(probs, dtype=np.float64), 1e-9, 1.0)
        if self.obs_temp != 1.0:
            P = P ** self.obs_temp
        tids = np.asarray(trial_ids)
        out = np.empty_like(P)
        T_mat = self.transition_
        for i in range(len(P)):
            if i == 0 or tids[i] != tids[i - 1]:
                a = self.init_prior_ * P[i]
            else:
                a = (out[i - 1] @ T_mat) * P[i]
            s = float(np.sum(a))
            out[i] = a / s if s > 1e-30 else P[i] / np.sum(P[i])
        return out


class ConditionedD5Classifier(BaseEstimator, ClassifierMixin):
    """Unified zero-leakage D5 discrete gesture classifier with optional causal smoothing."""

    def __init__(
        self,
        model_name: str,
        n_lags: int = 0,
        post_smoother: str = "none",
        seed: int = 42,
        clip_z: float = 5.0,
    ) -> None:
        if post_smoother not in ("none", "causal_ema", "causal_markov"):
            raise ValueError(f"Unsupported post_smoother: {post_smoother}")
        self.model_name = model_name
        self.n_lags = int(n_lags)
        self.post_smoother = post_smoother
        self.seed = int(seed)
        self.clip_z = float(clip_z)

    def _build_base(self) -> tuple[TrainOnlyConditionedPreprocessor, list[dict[str, Any]], Any]:
        name = self.model_name
        seed = self.seed
        if name == "majority_dummy":
            return (
                TrainOnlyConditionedPreprocessor(clip_z=self.clip_z, use_svd=False),
                [{}],
                lambda p: DummyClassifier(strategy="most_frequent"),
            )
        if name == "logreg_l2_inner_cv":
            return (
                TrainOnlyConditionedPreprocessor(clip_z=self.clip_z, use_svd=True, svd_variance_threshold=0.95),
                [{"C": c} for c in (0.01, 0.1, 1.0, 10.0)],
                lambda p: LogisticRegression(C=p["C"], max_iter=1000, random_state=seed),
            )
        if name == "lda_shrinkage":
            return (
                TrainOnlyConditionedPreprocessor(clip_z=self.clip_z, use_svd=False),
                [{}],
                lambda p: LinearDiscriminantAnalysis(solver="lsqr", shrinkage="auto"),
            )
        if name == "random_forest_clf":
            return (
                TrainOnlyConditionedPreprocessor(clip_z=self.clip_z, use_svd=True, svd_variance_threshold=0.95, svd_max_components=32),
                [{}],
                lambda p: RandomForestClassifier(
                    n_estimators=80, max_depth=10, min_samples_leaf=5, random_state=seed, n_jobs=1
                ),
            )
        if name == "hist_gb_clf":
            return (
                TrainOnlyConditionedPreprocessor(clip_z=self.clip_z, use_svd=True, svd_variance_threshold=0.95, svd_max_components=32),
                [{}],
                lambda p: HistGradientBoostingClassifier(
                    max_iter=80,
                    max_depth=4,
                    learning_rate=0.05,
                    l2_regularization=5.0,
                    min_samples_leaf=15,
                    random_state=seed,
                ),
            )
        raise ValueError(f"Unknown D5 classifier model_name: {name}")

    def fit(
        self,
        X: np.ndarray,
        y: np.ndarray,
        trial_ids: np.ndarray,
        groups: np.ndarray | None = None,
    ) -> "ConditionedD5Classifier":
        X_in = (
            build_causal_lag_features(X, trial_ids, n_lags=self.n_lags, pad_mode="edge")
            if self.n_lags > 0
            else np.asarray(X, dtype=np.float64)
        )
        y_arr = np.asarray(y)
        tids = np.asarray(trial_ids)
        pre_tpl, grid, builder = self._build_base()

        # Inner group-disjoint CV strictly inside training fold for C & EMA gamma
        if groups is None:
            n = len(X_in)
            g_use = np.asarray([min(2, (i * 3) // max(1, n)) for i in range(n)])
        else:
            g_use = np.asarray(groups)
        unique_g = sorted(set(g_use.tolist()))

        best_params = dict(grid[0])
        if len(grid) > 1 and len(unique_g) >= 2:
            scores = [0.0 for _ in grid]
            for g in unique_g:
                vm = g_use == g
                fm = ~vm
                if len(set(y_arr[fm].tolist())) < 2:
                    continue
                pre = clone(pre_tpl).fit(X_in[fm])
                Z_fm, Z_vm = pre.transform(X_in[fm]), pre.transform(X_in[vm])
                for pi, params in enumerate(grid):
                    clf = builder(params).fit(Z_fm, y_arr[fm])
                    scores[pi] += float(f1_score(y_arr[vm], clf.predict(Z_vm), average="macro", zero_division=0))
            best_params = dict(grid[int(np.argmax(scores))])

        self.selected_params_ = best_params
        self.preproc_ = clone(pre_tpl).fit(X_in)
        Z_tr = self.preproc_.transform(X_in)
        self.estimator_ = builder(best_params).fit(Z_tr, y_arr)
        self.classes_ = np.asarray(self.estimator_.classes_)
        self.effective_dim_ = int(self.preproc_.n_features_out_)

        # Fit train-only causal post-smoother
        self.ema_smoother_: TrainOnlyCausalEMASmoother | None = None
        self.markov_filter_: TrainOnlyCausalMarkovFilter | None = None
        if self.post_smoother == "causal_ema":
            best_gamma = 0.5
            if len(unique_g) >= 2:
                gamma_grid = (0.25, 0.5, 0.75, 1.0)
                g_scores = {gm: 0.0 for gm in gamma_grid}
                for g in unique_g:
                    vm = g_use == g
                    fm = ~vm
                    if len(set(y_arr[fm].tolist())) < 2:
                        continue
                    pre_g = clone(pre_tpl).fit(X_in[fm])
                    clf_g = builder(best_params).fit(pre_g.transform(X_in[fm]), y_arr[fm])
                    probs_vm = clf_g.predict_proba(pre_g.transform(X_in[vm]))
                    cls_g = np.asarray(clf_g.classes_)
                    for gm in gamma_grid:
                        sm = TrainOnlyCausalEMASmoother(gamma=gm).smooth(probs_vm, tids[vm])
                        yhat = cls_g[np.argmax(sm, axis=1)]
                        g_scores[gm] += float(f1_score(y_arr[vm], yhat, average="macro", zero_division=0))
                best_gamma = max(gamma_grid, key=lambda gm: g_scores[gm])
            self.ema_smoother_ = TrainOnlyCausalEMASmoother(gamma=best_gamma)
            self.selected_params_["ema_gamma"] = best_gamma
        elif self.post_smoother == "causal_markov":
            self.markov_filter_ = TrainOnlyCausalMarkovFilter(laplace_alpha=1.0).fit(
                y_arr, tids, self.classes_
            )
        return self

    def predict_proba(self, X: np.ndarray, trial_ids: np.ndarray) -> np.ndarray:
        X_in = (
            build_causal_lag_features(X, trial_ids, n_lags=self.n_lags, pad_mode="edge")
            if self.n_lags > 0
            else np.asarray(X, dtype=np.float64)
        )
        Z = self.preproc_.transform(X_in)
        probs = np.asarray(self.estimator_.predict_proba(Z), dtype=np.float64)
        if self.ema_smoother_ is not None:
            probs = self.ema_smoother_.smooth(probs, trial_ids)
        elif self.markov_filter_ is not None:
            probs = self.markov_filter_.filter(probs, trial_ids)
        return probs

    def predict(self, X: np.ndarray, trial_ids: np.ndarray) -> np.ndarray:
        probs = self.predict_proba(X, trial_ids)
        return self.classes_[np.argmax(probs, axis=1)]


def fit_eval_d5_classifier(
    model_name: str,
    X_tr: np.ndarray,
    y_tr: np.ndarray,
    trial_ids_tr: np.ndarray,
    X_ev: np.ndarray,
    y_ev: np.ndarray,
    trial_ids_ev: np.ndarray,
    n_lags: int = 0,
    post_smoother: str = "none",
    groups_tr: np.ndarray | None = None,
    seed: int = 42,
) -> dict[str, Any]:
    """Fit and evaluate a D5 discrete/causal classifier fold with exact timing."""
    t0 = time.perf_counter()
    clf = ConditionedD5Classifier(
        model_name=model_name, n_lags=n_lags, post_smoother=post_smoother, seed=seed
    )
    clf.fit(X_tr, y_tr, trial_ids=trial_ids_tr, groups=groups_tr)
    fit_s = time.perf_counter() - t0

    t1 = time.perf_counter()
    yhat = clf.predict(X_ev, trial_ids=trial_ids_ev)
    infer_s = time.perf_counter() - t1

    return {
        "accuracy": float(accuracy_score(y_ev, yhat)),
        "balanced_accuracy": float(balanced_accuracy_score(y_ev, yhat)),
        "macro_f1": float(f1_score(y_ev, yhat, average="macro", zero_division=0)),
        "effective_dim": int(clf.effective_dim_),
        "selected_params": str(clf.selected_params_),
        "fit_seconds": float(fit_s),
        "infer_seconds": float(infer_s),
    }
