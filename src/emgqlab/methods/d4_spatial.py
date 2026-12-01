"""D4 — Spatial, Inter-Channel & Manifold Features.

Implements:
  1. Intrinsic per-window multi-channel spatial organization descriptors
     (covariance/correlation eigenspectrum, participation ratio / effective rank,
     regularized log-determinant & condition number, spatial center-of-activity
     centroid & spread with explicit geometry_verified flag and C==1 fallback).
  2. Train-fit conditioned spatial filters (`TrainOnlyConditionedSpatialFilter`):
     - `spatial_pca`: train-fit regularized SVD spatial basis
     - `whitened_pca`: train-fit regularized whitened PCA subspace
     - `supervised_csp`: train-fit regularized Common Spatial Patterns
     All scalers, pre-clipping bounds, spatial bases, and post-projection clip
     bounds are fit STRICTLY on training folds (incorporating shift-diagnostics safeguards
     against out-of-support validation burst explosion).
"""

from __future__ import annotations

import os
from typing import Any

os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")

import numpy as np
from scipy import linalg
from sklearn.base import BaseEstimator, TransformerMixin
from sklearn.preprocessing import StandardScaler


def _ensure_3d(arr: np.ndarray) -> tuple[np.ndarray, bool]:
    a = np.asarray(arr, dtype=np.float64)
    if a.ndim == 1:
        return a[None, :, None], True
    if a.ndim == 2:
        return a[None, :, :], True
    if a.ndim == 3:
        return a, False
    raise ValueError(f"Expected 1D, 2D (T, C), or 3D (W, T, C) array, got shape {a.shape}")


def extract_d4_intrinsic_features(
    windows: np.ndarray,
    cov_reg: float = 1e-6,
    grid_shape: tuple[int, int] | None = None,
    geometry_verified: bool = False,
) -> dict[str, Any]:
    """Extract per-window multi-channel spatial organization descriptors.

    Gracefully handles C == 1 (returns finite scalar defaults and NaN for
    inter-channel off-diagonal statistics). Explicitly records `geometry_verified`
    so channel-index centroids are never misrepresented as verified anatomical maps.
    """
    X, was_2d = _ensure_3d(windows)
    W, T, C = X.shape
    if T < 2:
        raise ValueError(f"Window length T must be >= 2, got {T}")

    top1_ratio = np.zeros(W, dtype=np.float64)
    top3_ratio = np.zeros(W, dtype=np.float64)
    top5_ratio = np.zeros(W, dtype=np.float64)
    cov_part_ratio = np.zeros(W, dtype=np.float64)
    cov_logdet_reg = np.zeros(W, dtype=np.float64)
    cov_cond_reg = np.zeros(W, dtype=np.float64)
    corr_mean_abs = np.full(W, np.nan, dtype=np.float64)
    corr_eff_rank = np.full(W, np.nan, dtype=np.float64)

    # Spatial center-of-activity across normalized channel index u in [0, 1]
    ch_energy = np.mean(X * X, axis=1)  # (W, C)
    tot_energy = np.sum(ch_energy, axis=1, keepdims=True)
    weights = np.divide(
        ch_energy,
        tot_energy,
        out=np.full((W, C), 1.0 / float(C), dtype=np.float64),
        where=tot_energy > 1e-30,
    )
    if C >= 2:
        idx_norm = np.linspace(0.0, 1.0, C, dtype=np.float64)
        centroid_idx = np.sum(weights * idx_norm[None, :], axis=1)
        spread_idx = np.sqrt(
            np.maximum(np.sum(weights * (idx_norm[None, :] - centroid_idx[:, None]) ** 2, axis=1), 0.0)
        )
    else:
        centroid_idx = np.zeros(W, dtype=np.float64)
        spread_idx = np.zeros(W, dtype=np.float64)

    # Optional 2D grid centroid/spread if grid_shape matches C
    has_2d = grid_shape is not None and (grid_shape[0] * grid_shape[1] == C) and C >= 2
    centroid_row = np.full(W, np.nan, dtype=np.float64)
    centroid_col = np.full(W, np.nan, dtype=np.float64)
    spread_2d = np.full(W, np.nan, dtype=np.float64)
    if has_2d:
        assert grid_shape is not None
        R_g, C_g = grid_shape
        rr, cc = np.meshgrid(
            np.linspace(0.0, 1.0, R_g), np.linspace(0.0, 1.0, C_g), indexing="ij"
        )
        rr_f = rr.ravel()[None, :]
        cc_f = cc.ravel()[None, :]
        centroid_row = np.sum(weights * rr_f, axis=1)
        centroid_col = np.sum(weights * cc_f, axis=1)
        spread_2d = np.sqrt(
            np.maximum(
                np.sum(
                    weights
                    * (
                        (rr_f - centroid_row[:, None]) ** 2
                        + (cc_f - centroid_col[:, None]) ** 2
                    ),
                    axis=1,
                ),
                0.0,
            )
        )

    for w in range(W):
        xw = X[w] - np.mean(X[w], axis=0, keepdims=True)
        if C == 1:
            v = float(np.var(xw[:, 0]))
            top1_ratio[w] = 1.0
            top3_ratio[w] = 1.0
            top5_ratio[w] = 1.0
            cov_part_ratio[w] = 1.0
            cov_logdet_reg[w] = float(np.log(max(v + cov_reg, 1e-30)))
            cov_cond_reg[w] = 1.0
            continue

        cov = (xw.T @ xw) / float(max(1, T - 1))
        # Regularized trace-relative diagonal loading for numerical stability
        eigvals = np.linalg.eigvalsh(cov)[::-1]
        eigvals = np.maximum(eigvals, 0.0)
        s_eig = float(np.sum(eigvals))
        if s_eig > 1e-30:
            top1_ratio[w] = float(eigvals[0] / s_eig)
            top3_ratio[w] = float(np.sum(eigvals[: min(3, C)]) / s_eig)
            top5_ratio[w] = float(np.sum(eigvals[: min(5, C)]) / s_eig)
            cov_part_ratio[w] = float((s_eig**2) / max(float(np.sum(eigvals**2)), 1e-30))
        else:
            top1_ratio[w] = 1.0 / float(C)
            top3_ratio[w] = min(3, C) / float(C)
            top5_ratio[w] = min(5, C) / float(C)
            cov_part_ratio[w] = float(C)

        reg_eigs = eigvals + float(cov_reg)
        cov_logdet_reg[w] = float(np.sum(np.log(np.maximum(reg_eigs, 1e-30))))
        cov_cond_reg[w] = float(reg_eigs[0] / max(reg_eigs[-1], 1e-30))

        # Correlation matrix statistics
        std = np.sqrt(np.maximum(np.diag(cov), 0.0))
        active = std > 1e-15
        if np.sum(active) >= 2:
            denom = np.outer(std, std)
            cmat = np.divide(cov, denom, out=np.zeros_like(cov), where=denom > 1e-30)
            np.fill_diagonal(cmat, 1.0)
            abs_off = np.abs(cmat)
            np.fill_diagonal(abs_off, 0.0)
            corr_mean_abs[w] = float(np.sum(abs_off) / float(C * (C - 1)))
            ceigs = np.maximum(np.linalg.eigvalsh(cmat), 0.0)
            cs = float(np.sum(ceigs))
            corr_eff_rank[w] = float((cs**2) / max(float(np.sum(ceigs**2)), 1e-30)) if cs > 1e-30 else np.nan

    feats: dict[str, np.ndarray | float] = {
        "cov_top1_ratio": top1_ratio,
        "cov_top3_ratio": top3_ratio,
        "cov_top5_ratio": top5_ratio,
        "cov_participation_ratio": cov_part_ratio,
        "cov_logdet_reg": cov_logdet_reg,
        "cov_cond_reg": cov_cond_reg,
        "corr_mean_abs_offdiag": corr_mean_abs,
        "corr_effective_rank": corr_eff_rank,
        "spatial_centroid_index": centroid_idx,
        "spatial_spread_index": spread_idx,
    }
    if has_2d:
        feats["spatial_centroid_row"] = centroid_row
        feats["spatial_centroid_col"] = centroid_col
        feats["spatial_spread_2d"] = spread_2d

    if was_2d:
        feats = {k: float(np.asarray(v)[0]) for k, v in feats.items()}

    return {
        "features": feats,
        "metadata": {
            "n_channels": C,
            "window_samples": T,
            "single_channel_fallback": C == 1,
            "grid_shape": grid_shape if has_2d else None,
            "geometry_verified": bool(geometry_verified),
            "geometry_note": (
                "Physical electrode geometry verified by source metadata."
                if geometry_verified
                else "Physical electrode geometry unverified; spatial centroid/spread uses channel index order only."
            ),
        },
    }


def flatten_d4_intrinsic_features(d4_out: dict[str, Any]) -> tuple[np.ndarray, list[str]]:
    names = sorted(d4_out["features"].keys())
    cols = [np.atleast_1d(np.asarray(d4_out["features"][k], dtype=np.float64)) for k in names]
    return np.column_stack(cols), names


class TrainOnlyConditionedSpatialFilter(BaseEstimator, TransformerMixin):
    """Train-only conditioned Spatial PCA / Whitened PCA / CSP feature transformer.

    Accepts either:
      - 2D channel-feature matrices (W, D) (for `spatial_pca` / `whitened_pca`), OR
      - 3D raw waveform windows (W, T, C) (for `spatial_pca`, `whitened_pca`, or `supervised_csp`).

    Applies shift-diagnostics safeguards strictly inside `fit()`:
      1. `StandardScaler` fit strictly on training fold.
      2. Pre-projection symmetric z-clipping at `[-pre_clip_z, +pre_clip_z]`.
      3. Deterministic regularized SVD/PCA, whitened PCA, or regularized CSP basis.
      4. Post-projection train-quantile clipping `[q_lo, q_hi]` so out-of-support
         validation bursts cannot explode linear downstream models.
    """

    def __init__(
        self,
        mode: str = "spatial_pca",
        n_components: int | None = None,
        variance_threshold: float = 0.95,
        pre_clip_z: float = 5.0,
        post_clip_quantiles: tuple[float, float] = (0.005, 0.995),
        reg_lambda: float = 1e-2,
    ) -> None:
        if mode not in ("spatial_pca", "whitened_pca", "supervised_csp"):
            raise ValueError(f"Unsupported mode: {mode}")
        self.mode = mode
        self.n_components = n_components
        self.variance_threshold = float(variance_threshold)
        self.pre_clip_z = float(pre_clip_z)
        self.post_clip_quantiles = tuple(post_clip_quantiles)
        self.reg_lambda = float(reg_lambda)

    def _window_log_cov_features(self, X3: np.ndarray) -> np.ndarray:
        """Compute spatial RMS per channel from 3D windows (W, T, C) -> (W, C)."""
        return np.sqrt(np.mean(X3 * X3, axis=1))

    def fit(self, X: np.ndarray, y: np.ndarray | None = None) -> "TrainOnlyConditionedSpatialFilter":
        arr = np.asarray(X, dtype=np.float64)
        self.input_ndim_ = arr.ndim

        if self.mode == "supervised_csp":
            if arr.ndim != 3:
                raise ValueError("supervised_csp requires 3D raw windows (W, T, C)")
            if y is None:
                raise ValueError("supervised_csp requires training targets y")
            W, T, C = arr.shape
            y_arr = np.asarray(y, dtype=np.float64)
            y_mag = np.linalg.norm(y_arr, axis=1) if y_arr.ndim == 2 else np.abs(y_arr)
            # Split training windows into high-activity vs low-activity strictly on train median
            med_y = float(np.median(y_mag))
            hi_mask = y_mag >= med_y
            lo_mask = ~hi_mask
            if not np.any(hi_mask) or not np.any(lo_mask):
                hi_mask = np.arange(W) >= (W // 2)
                lo_mask = ~hi_mask

            # Per-channel scale fit strictly on training windows to prevent single-channel dominance
            flat_tr = arr.reshape(-1, C)
            self.ch_mean_ = np.mean(flat_tr, axis=0)
            self.ch_scale_ = np.maximum(np.std(flat_tr, axis=0), 1e-12)
            X_norm = np.clip((arr - self.ch_mean_) / self.ch_scale_, -self.pre_clip_z, self.pre_clip_z)

            def _mean_cov(sub: np.ndarray) -> np.ndarray:
                covs = np.einsum("wtc,wtd->wcd", sub, sub) / float(max(1, T - 1))
                # Trace-normalize each window covariance before averaging
                tr = np.maximum(np.trace(covs, axis1=1, axis2=2), 1e-12)
                return np.mean(covs / tr[:, None, None], axis=0)

            c_hi = _mean_cov(X_norm[hi_mask])
            c_lo = _mean_cov(X_norm[lo_mask])
            c_tot = c_hi + c_lo + self.reg_lambda * np.eye(C, dtype=np.float64)
            eigvals, eigvecs = linalg.eigh(c_hi, c_tot)
            # Select extreme pairs (largest and smallest generalized eigenvalues)
            k_req = min(C, 6 if self.n_components is None else int(self.n_components))
            n_top = (k_req + 1) // 2
            n_bot = k_req - n_top
            top_idx = np.arange(C - 1, C - 1 - n_top, -1)
            bot_idx = np.arange(0, n_bot)
            sel_idx = np.concatenate([top_idx, bot_idx])
            self.csp_filters_ = eigvecs[:, sel_idx].copy()  # (C, k)
            self.n_components_ = int(len(sel_idx))

            # Fit train-only post-projection standardization & quantile clip bounds
            proj_tr = self._apply_csp(arr)
            self.post_scaler_ = StandardScaler().fit(proj_tr)
            z_proj_tr = self.post_scaler_.transform(proj_tr)
            self.post_lo_ = np.quantile(z_proj_tr, self.post_clip_quantiles[0], axis=0)
            self.post_hi_ = np.quantile(z_proj_tr, self.post_clip_quantiles[1], axis=0)
            return self

        # spatial_pca or whitened_pca
        X2 = self._window_log_cov_features(arr) if arr.ndim == 3 else arr
        self.scaler_ = StandardScaler().fit(X2)
        Z = np.clip(self.scaler_.transform(X2), -self.pre_clip_z, self.pre_clip_z)
        self.z_mean_ = np.mean(Z, axis=0)
        Zc = Z - self.z_mean_
        _, svals, vt = np.linalg.svd(Zc, full_matrices=False)
        energy = svals**2
        evr = energy / max(float(np.sum(energy)), 1e-30)

        if self.n_components is not None:
            k = max(1, min(int(self.n_components), len(svals)))
        else:
            k = int(np.searchsorted(np.cumsum(evr), self.variance_threshold) + 1)
            k = max(1, min(k, len(svals)))

        self.n_components_ = k
        self.components_ = vt[:k].copy()
        self.singular_values_ = svals[:k].copy()
        self.explained_variance_ratio_ = evr[:k].copy()
        # Whitening scale per component: 1 / sqrt(var_k + reg_lambda)
        comp_var = (svals[:k] ** 2) / float(max(1, len(Z) - 1))
        self.whiten_scale_ = 1.0 / np.sqrt(comp_var + self.reg_lambda)

        proj_tr = self._apply_pca(X2)
        self.post_lo_ = np.quantile(proj_tr, self.post_clip_quantiles[0], axis=0)
        self.post_hi_ = np.quantile(proj_tr, self.post_clip_quantiles[1], axis=0)
        return self

    def _apply_csp(self, arr3: np.ndarray) -> np.ndarray:
        X_norm = np.clip(
            (arr3 - self.ch_mean_) / self.ch_scale_, -self.pre_clip_z, self.pre_clip_z
        )
        # Project (W, T, C) @ (C, k) -> (W, T, k), then log-variance per filter
        proj = np.einsum("wtc,ck->wtk", X_norm, self.csp_filters_)
        var = np.var(proj, axis=1) + 1e-12
        return np.log(var / np.sum(var, axis=1, keepdims=True))

    def _apply_pca(self, X2: np.ndarray) -> np.ndarray:
        Z = np.clip(self.scaler_.transform(X2), -self.pre_clip_z, self.pre_clip_z)
        proj = (Z - self.z_mean_) @ self.components_.T
        if self.mode == "whitened_pca":
            proj = proj * self.whiten_scale_[None, :]
        return proj

    def transform(self, X: np.ndarray) -> np.ndarray:
        arr = np.asarray(X, dtype=np.float64)
        if self.mode == "supervised_csp":
            if not hasattr(self, "csp_filters_"):
                raise RuntimeError("Filter must be fit() before transform()")
            proj = self._apply_csp(arr)
            z_proj = self.post_scaler_.transform(proj)
            return np.clip(z_proj, self.post_lo_, self.post_hi_)

        if not hasattr(self, "components_"):
            raise RuntimeError("Filter must be fit() before transform()")
        X2 = self._window_log_cov_features(arr) if arr.ndim == 3 else arr
        proj = self._apply_pca(X2)
        return np.clip(proj, self.post_lo_, self.post_hi_)
