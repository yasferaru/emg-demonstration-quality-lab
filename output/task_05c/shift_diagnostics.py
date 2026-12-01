"""Deliverable 2: Reusable distribution-shift, extrapolation, and rail-vs-burst diagnostics.

All shift statistics (scalers, covariance precision, leverage matrices, PCA
subspaces, kNN reference distributions) are fit STRICTLY on training folds
with zero validation leakage. Operates on permitted training/development splits
only (never opens confirmation_test or reserved evaluation cohorts).
"""

from __future__ import annotations

import json
import os
import sys
from pathlib import Path
from typing import Any

os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")

import numpy as np
import pandas as pd
from scipy import stats
from sklearn.linear_model import Ridge
from sklearn.neighbors import NearestNeighbors
from sklearn.preprocessing import StandardScaler

from hyser_data import (
    REPO_ROOT,
    TASK_04_DIR,
    TASK_05_METHODS_DIR,
    TASK_05C_DIR,
    load_hyser_dev_dataset,
    load_representative_training_datasets,
)


class FeatureShiftDiagnostics:
    """Train-only feature-space shift & extrapolation risk estimator.

    Computes:
      - Standardized z-score tail severity (percentiles, >5/>10/>20 SD rates)
      - Regularized Mahalanobis distance (ridge-shrunk covariance inverse)
      - Linear Ridge hat-matrix leverage at alpha=10 and alpha=1000
      - Off-manifold orthogonal residual norm (SPE / Q-statistic beyond train PCA-95%)
      - kNN out-of-support distance normalized by training in-fold median kNN distance
    """

    def __init__(
        self,
        cov_reg: float = 1e-2,
        knn_k: int = 10,
        pca_variance_threshold: float = 0.95,
        leverage_alphas: tuple[float, ...] = (10.0, 1000.0),
    ) -> None:
        self.cov_reg = float(cov_reg)
        self.knn_k = int(knn_k)
        self.pca_variance_threshold = float(pca_variance_threshold)
        self.leverage_alphas = tuple(float(a) for a in leverage_alphas)
        self.fitted_ = False

    def fit(self, X_train: np.ndarray) -> "FeatureShiftDiagnostics":
        X_tr = np.asarray(X_train, dtype=np.float64)
        if X_tr.ndim != 2 or len(X_tr) < 3:
            raise ValueError("X_train must be 2D with at least 3 samples")
        n, d = X_tr.shape

        self.scaler_ = StandardScaler(with_mean=True, with_std=True).fit(X_tr)
        # Guard zero-variance columns (StandardScaler sets scale_=1.0 for constant features)
        Z_tr = self.scaler_.transform(X_tr)

        # Regularized covariance precision: (Cov(Z_tr) + cov_reg * I)^{-1}
        gram = (Z_tr.T @ Z_tr) / max(1, n - 1)
        cov_reg_mat = gram + self.cov_reg * np.eye(d, dtype=np.float64)
        self.precision_ = np.linalg.inv(cov_reg_mat)

        # Exact Ridge leverage matrices: (Z_tr^T Z_tr + alpha * I)^{-1}
        ztz = Z_tr.T @ Z_tr
        self.leverage_inv_: dict[float, np.ndarray] = {}
        for alpha in self.leverage_alphas:
            self.leverage_inv_[alpha] = np.linalg.inv(
                ztz + alpha * np.eye(d, dtype=np.float64)
            )

        # Deterministic SVD for off-manifold orthogonal residual (SPE) & conditioning
        _, svals, vt = np.linalg.svd(Z_tr, full_matrices=False)
        ev = (svals**2) / max(1.0, float(np.sum(svals**2)))
        cum_ev = np.cumsum(ev)
        k_var = int(np.searchsorted(cum_ev, self.pca_variance_threshold) + 1)
        k_var = max(1, min(k_var, vt.shape[0]))
        self.pca_components_ = vt[:k_var].copy()
        self.pca_rank_ = k_var
        self.train_cond_number_ = float(
            svals[0] / max(svals[-1], 1e-12)
        )
        self.train_effective_rank_ = float(
            (np.sum(svals**2) ** 2) / max(float(np.sum(svals**4)), 1e-30)
        )

        # kNN reference fitted strictly on training fold
        eff_k = min(self.knn_k, max(1, n - 1))
        self.eff_k_ = eff_k
        self.knn_ = NearestNeighbors(n_neighbors=eff_k + 1, metric="euclidean")
        self.knn_.fit(Z_tr)
        tr_dists, _ = self.knn_.kneighbors(Z_tr, n_neighbors=eff_k + 1)
        # Drop self-distance at column 0
        tr_mean_knn = np.mean(tr_dists[:, 1:], axis=1)
        self.train_knn_median_ = float(max(np.median(tr_mean_knn), 1e-12))

        self.n_train_ = n
        self.n_features_ = d
        self.fitted_ = True
        return self

    def score(self, X_eval: np.ndarray) -> dict[str, np.ndarray]:
        if not self.fitted_:
            raise RuntimeError("FeatureShiftDiagnostics must be fit() before score()")
        X_ev = np.asarray(X_eval, dtype=np.float64)
        Z_ev = self.scaler_.transform(X_ev)
        abs_z = np.abs(Z_ev)

        # Regularized Mahalanobis distance
        maha_sq = np.einsum("ij,jk,ik->i", Z_ev, self.precision_, Z_ev)
        mahalanobis_reg = np.sqrt(np.maximum(maha_sq, 0.0))

        # Off-manifold orthogonal residual norm ||z - P z||_2
        proj = (Z_ev @ self.pca_components_.T) @ self.pca_components_
        pca_orth_residual = np.linalg.norm(Z_ev - proj, axis=1)

        # kNN out-of-support distance (to training fold)
        ev_dists, _ = self.knn_.kneighbors(Z_ev, n_neighbors=self.eff_k_)
        knn_dist_mean = np.mean(ev_dists, axis=1)
        knn_dist_ratio = knn_dist_mean / self.train_knn_median_

        out: dict[str, np.ndarray] = {
            "Z_eval": Z_ev,
            "max_abs_z": np.max(abs_z, axis=1),
            "p99_abs_z_per_window": np.quantile(abs_z, 0.99, axis=1),
            "l2_norm_z": np.linalg.norm(Z_ev, axis=1),
            "n_features_gt_5": np.sum(abs_z > 5.0, axis=1).astype(np.float64),
            "n_features_gt_10": np.sum(abs_z > 10.0, axis=1).astype(np.float64),
            "n_features_gt_20": np.sum(abs_z > 20.0, axis=1).astype(np.float64),
            "mahalanobis_reg": mahalanobis_reg,
            "pca_orth_residual": pca_orth_residual,
            "knn_dist_mean": knn_dist_mean,
            "knn_dist_ratio": knn_dist_ratio,
        }
        for alpha in self.leverage_alphas:
            key = f"leverage_alpha{int(alpha) if alpha.is_integer() else alpha}"
            inv_m = self.leverage_inv_[alpha]
            lev = np.einsum("ij,jk,ik->i", Z_ev, inv_m, Z_ev)
            out[key] = np.maximum(lev, 0.0)
        return out

    def summarize(self, scores: dict[str, np.ndarray]) -> dict[str, Any]:
        Z_ev = scores["Z_eval"]
        abs_z = np.abs(Z_ev)
        max_z = scores["max_abs_z"]
        summary: dict[str, Any] = {
            "n_train": self.n_train_,
            "n_eval": int(len(Z_ev)),
            "n_features": self.n_features_,
            "train_cond_number": self.train_cond_number_,
            "train_effective_rank": self.train_effective_rank_,
            "train_pca95_rank": self.pca_rank_,
            "abs_z_p50": float(np.quantile(abs_z, 0.50)),
            "abs_z_p95": float(np.quantile(abs_z, 0.95)),
            "abs_z_p99": float(np.quantile(abs_z, 0.99)),
            "abs_z_p999": float(np.quantile(abs_z, 0.999)),
            "abs_z_max": float(np.max(abs_z)),
            "entry_rate_gt_5sd": float(np.mean(abs_z > 5.0)),
            "entry_rate_gt_10sd": float(np.mean(abs_z > 10.0)),
            "entry_rate_gt_20sd": float(np.mean(abs_z > 20.0)),
            "window_rate_gt_5sd": float(np.mean(max_z > 5.0)),
            "window_rate_gt_10sd": float(np.mean(max_z > 10.0)),
            "window_rate_gt_20sd": float(np.mean(max_z > 20.0)),
            "windows_gt_10sd_count": int(np.sum(max_z > 10.0)),
            "mahalanobis_median": float(np.median(scores["mahalanobis_reg"])),
            "mahalanobis_p95": float(np.quantile(scores["mahalanobis_reg"], 0.95)),
            "mahalanobis_max": float(np.max(scores["mahalanobis_reg"])),
            "pca_orth_residual_median": float(np.median(scores["pca_orth_residual"])),
            "pca_orth_residual_p95": float(np.quantile(scores["pca_orth_residual"], 0.95)),
            "pca_orth_residual_max": float(np.max(scores["pca_orth_residual"])),
            "knn_ratio_median": float(np.median(scores["knn_dist_ratio"])),
            "knn_ratio_p95": float(np.quantile(scores["knn_dist_ratio"], 0.95)),
            "knn_ratio_max": float(np.max(scores["knn_dist_ratio"])),
        }
        for alpha in self.leverage_alphas:
            key = f"leverage_alpha{int(alpha) if alpha.is_integer() else alpha}"
            v = scores[key]
            summary[f"{key}_median"] = float(np.median(v))
            summary[f"{key}_p95"] = float(np.quantile(v, 0.95))
            summary[f"{key}_max"] = float(np.max(v))
        return summary


def correlate_shift_with_error(
    scores: dict[str, np.ndarray],
    window_error: np.ndarray,
    metrics: tuple[str, ...] = (
        "max_abs_z",
        "mahalanobis_reg",
        "leverage_alpha10",
        "leverage_alpha1000",
        "pca_orth_residual",
        "knn_dist_ratio",
    ),
) -> list[dict[str, Any]]:
    """Quantify correlation and tail error explosion between shift distances and linear error."""
    err = np.asarray(window_error, dtype=np.float64)
    rows: list[dict[str, Any]] = []
    for m in metrics:
        if m not in scores:
            continue
        dist = np.asarray(scores[m], dtype=np.float64)
        valid = np.isfinite(dist) & np.isfinite(err)
        d_v, e_v = dist[valid], err[valid]
        if len(d_v) < 5 or np.std(d_v) == 0.0 or np.std(e_v) == 0.0:
            spearman_r, spearman_p = np.nan, np.nan
            pearson_r, pearson_p = np.nan, np.nan
            log_pearson_r = np.nan
        else:
            sp = stats.spearmanr(d_v, e_v)
            pr = stats.pearsonr(d_v, e_v)
            lpr = stats.pearsonr(np.log10(1.0 + np.maximum(d_v, 0.0)), np.log10(1.0 + np.maximum(e_v, 0.0)))
            spearman_r, spearman_p = float(sp.statistic), float(sp.pvalue)
            pearson_r, pearson_p = float(pr.statistic), float(pr.pvalue)
            log_pearson_r = float(lpr.statistic)

        q50 = float(np.quantile(d_v, 0.50))
        q90 = float(np.quantile(d_v, 0.90))
        bot_err = float(np.mean(e_v[d_v <= q50])) if np.any(d_v <= q50) else np.nan
        top_err = float(np.mean(e_v[d_v >= q90])) if np.any(d_v >= q90) else np.nan
        ratio = float(top_err / max(bot_err, 1e-12)) if np.isfinite(bot_err) and np.isfinite(top_err) else np.nan

        rows.append(
            {
                "distance_metric": m,
                "n_windows": int(len(d_v)),
                "spearman_rho": spearman_r,
                "spearman_p": spearman_p,
                "pearson_r": pearson_r,
                "pearson_p": pearson_p,
                "log10_pearson_r": log_pearson_r,
                "bottom_50pct_dist_mean_err": bot_err,
                "top_10pct_dist_mean_err": top_err,
                "tail_error_explosion_ratio": ratio,
            }
        )
    return rows


def classify_endpoint_vs_burst(
    physical_signal: np.ndarray,
    digital_signal: np.ndarray | None = None,
    digital_near_rail_threshold: int = 32000,
    digital_exact_rails: tuple[int, int] = (-32767, 32767),
    burst_rms_multiplier: float = 5.0,
) -> dict[str, Any]:
    """Separate digital endpoint occupancy from non-rail extreme RMS bursts.

    Follows Task 05B signal_methods.py semantics:
      - If digital_signal is None (float-stored release with unknown ADC),
        digital endpoint occupancy is explicitly returned as None (unknown).
      - Digital endpoint occupancy is NOT claimed as hardware ADC saturation.
    """
    phys = np.asarray(physical_signal, dtype=np.float64)
    if phys.ndim == 1:
        phys = phys[:, None]
    ch_rms = np.sqrt(np.mean(phys * phys, axis=0))
    med_rms = float(max(np.median(ch_rms), 1e-12))
    burst_mask = ch_rms > (burst_rms_multiplier * med_rms)

    if digital_signal is None:
        return {
            "digital_encoding_known": False,
            "exact_endpoint_occupancy_rate": None,
            "near_rail_occupancy_rate": None,
            "near_rail_energy_share_median": None,
            "near_rail_energy_share_max": None,
            "n_channels": int(phys.shape[1]),
            "n_extreme_rms_burst_channels": int(np.sum(burst_mask)),
            "n_non_rail_extreme_rms_burst_channels": None,
            "max_over_median_rms_ratio": float(np.max(ch_rms) / med_rms),
            "interpretation": "Float storage; original ADC rails unknown so digital endpoint occupancy is None.",
        }

    dig = np.asarray(digital_signal, dtype=np.int64)
    if dig.ndim == 1:
        dig = dig[:, None]
    lo, hi = digital_exact_rails
    exact_mask = (dig == lo) | (dig == hi)
    near_mask = np.abs(dig) >= int(digital_near_rail_threshold)

    sumsq_total = np.sum(phys * phys, axis=0)
    sumsq_near = np.sum(np.where(near_mask, phys * phys, 0.0), axis=0)
    near_share = np.divide(
        sumsq_near,
        sumsq_total,
        out=np.zeros_like(sumsq_total),
        where=sumsq_total > 0,
    )
    non_rail_burst = burst_mask & (near_share < 0.05)
    rail_heavy_burst = burst_mask & (near_share >= 0.05)

    return {
        "digital_encoding_known": True,
        "exact_endpoint_occupancy_rate": float(np.mean(exact_mask)),
        "near_rail_occupancy_rate": float(np.mean(near_mask)),
        "near_rail_energy_share_median": float(np.median(near_share)),
        "near_rail_energy_share_max": float(np.max(near_share)),
        "n_channels": int(phys.shape[1]),
        "n_extreme_rms_burst_channels": int(np.sum(burst_mask)),
        "n_non_rail_extreme_rms_burst_channels": int(np.sum(non_rail_burst)),
        "n_rail_heavy_extreme_rms_burst_channels": int(np.sum(rail_heavy_burst)),
        "max_over_median_rms_ratio": float(np.max(ch_rms) / med_rms),
        "interpretation": (
            "Digital endpoint occupancy reflects stored integer bounds, not verified hardware ADC saturation; "
            "non-rail extreme RMS bursts are channels exceeding burst_rms_multiplier*median_rms with <5% near-rail energy share."
        ),
    }


def analyze_rail_vs_burst_across_datasets(
    rep_datasets: dict[str, dict[str, Any]],
) -> pd.DataFrame:
    """Quantify near-rail digital endpoint occupancy vs non-rail extreme RMS bursts."""
    rows: list[dict[str, Any]] = []

    # 1. HySER validation 17-18 complete 20-trial raw scan (Task 04 read-only table)
    val_raw_path = TASK_04_DIR / "validation_raw_channels.csv"
    raw_df = pd.read_csv(val_raw_path)
    med_rms = float(raw_df["physical_rms"].median())
    extreme_rms = raw_df["physical_rms"] > (5.0 * med_rms)
    non_rail_burst = extreme_rms & (raw_df["near_rail_sumsq_share"] < 0.05)
    rail_heavy_burst = extreme_rms & (raw_df["near_rail_sumsq_share"] >= 0.05)
    total_samples = len(raw_df) * 51200  # 5120 channel-trials x 51200 samples
    rows.append(
        {
            "dataset": "HySER 2.0.0 (val 17-18 raw scan)",
            "scope": "20 validation trials x 256 ch = 5120 channel-trials (WFDB fmt 16)",
            "digital_encoding_known": True,
            "channel_trials_touching_endpoints_rate": float(
                np.mean((raw_df["digital_min"] == -32767) | (raw_df["digital_max"] == 32767))
            ),
            "near_rail_sample_rate": float(raw_df["n_near_rail"].sum() / total_samples),
            "near_rail_energy_share_median": float(raw_df["near_rail_sumsq_share"].median()),
            "near_rail_energy_share_p95": float(raw_df["near_rail_sumsq_share"].quantile(0.95)),
            "near_rail_energy_share_max": float(raw_df["near_rail_sumsq_share"].max()),
            "extreme_rms_gt_5x_median_count": int(extreme_rms.sum()),
            "non_rail_extreme_rms_burst_count": int(non_rail_burst.sum()),
            "rail_heavy_extreme_rms_burst_count": int(rail_heavy_burst.sum()),
            "max_over_median_rms_ratio": float(raw_df["physical_rms"].max() / med_rms),
            "note": (
                "100% of channel-trials touch -32767/+32767 due to per-channel WFDB full-range rescaling, "
                f"yet median near-rail energy share is only {raw_df['near_rail_sumsq_share'].median() * 100:.2f}%. "
                f"Of {int(extreme_rms.sum())} extreme RMS (>5x median) channel-trials, {int(non_rail_burst.sum())} "
                f"({100.0 * non_rail_burst.sum() / max(1, extreme_rms.sum()):.1f}%) are non-rail bursts (<5% near-rail energy share), "
                "confirming shift is NOT reducible to digital rail clipping."
            ),
        }
    )

    # 2. HySER top-3 extreme windows audited at sample level in Task 04 raw_rail_audit.json
    rail_audit = json.loads((TASK_04_DIR / "raw_rail_audit.json").read_text())
    for item in rail_audit:
        rows.append(
            {
                "dataset": f"HySER 2.0.0 (s{item['subject']}_d{item['session']}_f{item['task']}_w{item['window']}_ch{item['channel_zero_based']})",
                "scope": f"Single extreme 512-sample window ({item['channel_name']}, WFDB fmt {item['fmt']})",
                "digital_encoding_known": True,
                "channel_trials_touching_endpoints_rate": float(
                    item["window_digital_min"] == -32767 or item["window_digital_max"] == 32767
                ),
                "near_rail_sample_rate": float(item["window_count_abs_ge_32000"] / 512.0),
                "near_rail_energy_share_median": float(item["near_rail_fraction_of_squared_amplitude"]),
                "near_rail_energy_share_p95": float(item["near_rail_fraction_of_squared_amplitude"]),
                "near_rail_energy_share_max": float(item["near_rail_fraction_of_squared_amplitude"]),
                "extreme_rms_gt_5x_median_count": 1,
                "non_rail_extreme_rms_burst_count": int(item["near_rail_fraction_of_squared_amplitude"] < 0.05),
                "rail_heavy_extreme_rms_burst_count": int(item["near_rail_fraction_of_squared_amplitude"] >= 0.05),
                "max_over_median_rms_ratio": float(item["window_rms"] / med_rms),
                "note": (
                    f"window_rms={item['window_rms']:.3f} V; counterfactual interpolated RMS={item['counterfactual_interpolated_rms']:.3f} V "
                    f"(near-rail energy share={item['near_rail_fraction_of_squared_amplitude']:.4f})."
                ),
            }
        )

    # 3. GRABMyo WFDB int16 training trial
    gm = rep_datasets["grabmyo_train_trial"]
    gm_rb = classify_endpoint_vs_burst(
        gm["physical_raw"],
        digital_signal=gm["digital_raw"],
        digital_near_rail_threshold=32000,
        digital_exact_rails=(-32767, 32767),
    )
    rows.append(
        {
            "dataset": "GRABMyo (train s1_d1_g10_t1)",
            "scope": "28 active forearm/wrist EMG channels x 10240 samples (WFDB fmt 16, adc_res=16)",
            "digital_encoding_known": True,
            "channel_trials_touching_endpoints_rate": float(
                np.mean((gm["digital_raw"].min(axis=0) == -32767) | (gm["digital_raw"].max(axis=0) == 32767))
            ),
            "near_rail_sample_rate": gm_rb["near_rail_occupancy_rate"],
            "near_rail_energy_share_median": gm_rb["near_rail_energy_share_median"],
            "near_rail_energy_share_p95": float(
                np.quantile(
                    np.sum(np.where(np.abs(gm["digital_raw"]) >= 32000, gm["physical_raw"] ** 2, 0.0), axis=0)
                    / np.maximum(np.sum(gm["physical_raw"] ** 2, axis=0), 1e-30),
                    0.95,
                )
            ),
            "near_rail_energy_share_max": gm_rb["near_rail_energy_share_max"],
            "extreme_rms_gt_5x_median_count": gm_rb["n_extreme_rms_burst_channels"],
            "non_rail_extreme_rms_burst_count": gm_rb["n_non_rail_extreme_rms_burst_channels"],
            "rail_heavy_extreme_rms_burst_count": gm_rb["n_rail_heavy_extreme_rms_burst_channels"],
            "max_over_median_rms_ratio": gm_rb["max_over_median_rms_ratio"],
            "note": gm_rb["interpretation"],
        }
    )

    # 4. EMG-1 3ch-ego source-derived rail flags (read via verified 05B modality_adapters)
    if str(TASK_05_METHODS_DIR) not in sys.path:
        sys.path.insert(0, str(TASK_05_METHODS_DIR))
    import modality_adapters as ma

    sensor_est_path = TASK_05_METHODS_DIR / "reader_samples/more/emg1_ego_train_sensor_est.h5"
    emg1_qc = ma.emg1_source_quality(
        sensor_est_path, "3ch-ego/extracted", "20260929_egox-005_060356_c7c94f56", count=2048
    )
    l_rail = np.asarray(emg1_qc["quality_windows"]["left_rail"], dtype=np.float64)
    r_rail = np.asarray(emg1_qc["quality_windows"]["right_rail"], dtype=np.float64)
    all_rail = np.concatenate([l_rail, r_rail], axis=1)
    rows.append(
        {
            "dataset": "EMG-1 3ch-ego (train egox-005_060356 source QC)",
            "scope": f"{all_rail.shape[0]} QC windows x 6 bilateral channels (source-derived rail flags)",
            "digital_encoding_known": False,
            "channel_trials_touching_endpoints_rate": float(np.mean(np.any(all_rail > 0, axis=0))),
            "near_rail_sample_rate": float(np.mean(all_rail > 0)),
            "near_rail_energy_share_median": np.nan,
            "near_rail_energy_share_p95": np.nan,
            "near_rail_energy_share_max": float(np.max(all_rail)),
            "extreme_rms_gt_5x_median_count": 0,
            "non_rail_extreme_rms_burst_count": 0,
            "rail_heavy_extreme_rms_burst_count": 0,
            "max_over_median_rms_ratio": np.nan,
            "note": "Source-derived QC rail fraction flags (NOT independent hardware ADC ground truth); float EMG ADC unknown.",
        }
    )

    # 5. Float-stored representative datasets (unknown original ADC rails -> None)
    for ds_name in ("forceband_train", "emg2pose_train", "generic_neuromotor_wrist", "putemg_train_p03"):
        ds = rep_datasets[ds_name]
        # RMS features are the second half of X
        rms_cols = ds["X"][:, ds["n_channels"] :]
        ch_rms = np.mean(rms_cols, axis=0)
        med = float(max(np.median(ch_rms), 1e-12))
        rows.append(
            {
                "dataset": ds_name,
                "scope": f"{len(ds['X'])} training windows x {ds['n_channels']} ch ({ds['encoding']})",
                "digital_encoding_known": False,
                "channel_trials_touching_endpoints_rate": np.nan,
                "near_rail_sample_rate": np.nan,
                "near_rail_energy_share_median": np.nan,
                "near_rail_energy_share_p95": np.nan,
                "near_rail_energy_share_max": np.nan,
                "extreme_rms_gt_5x_median_count": int(np.sum(ch_rms > 5.0 * med)),
                "non_rail_extreme_rms_burst_count": np.nan,
                "rail_heavy_extreme_rms_burst_count": np.nan,
                "max_over_median_rms_ratio": float(np.max(ch_rms) / med),
                "note": "Float storage with unknown original ADC rails; digital endpoint occupancy explicitly left NaN/None.",
            }
        )

    return pd.DataFrame(rows)


def run_shift_diagnostics(write_outputs: bool = True) -> dict[str, Any]:
    """Run comprehensive shift & extrapolation diagnostics across HySER and 05B datasets."""
    hyser = load_hyser_dev_dataset(splits=("train", "validation"), verify_hashes=True)
    X, Y, meta = hyser["X"], hyser["Y"], hyser["meta"]
    tr = (meta["split"] == "train").to_numpy()
    va = (meta["split"] == "validation").to_numpy()
    X_tr, Y_tr = X[tr], Y[tr]
    X_va, Y_va = X[va], Y[va]
    meta_tr = meta.loc[tr].reset_index(drop=True)
    meta_va = meta.loc[va].reset_index(drop=True)

    summary_rows: list[dict[str, Any]] = []
    corr_rows: list[dict[str, Any]] = []

    # --- A. HySER Train (01-08) -> Permitted Validation (17-18) ---
    diag_dev = FeatureShiftDiagnostics().fit(X_tr)
    scores_va = diag_dev.score(X_va)
    sc_dev = StandardScaler().fit(X_tr)
    rd10 = Ridge(alpha=10.0).fit(sc_dev.transform(X_tr), Y_tr)
    rd1000 = Ridge(alpha=1000.0).fit(sc_dev.transform(X_tr), Y_tr)
    pred10_va = rd10.predict(sc_dev.transform(X_va))
    pred1000_va = rd1000.predict(sc_dev.transform(X_va))
    tasks_va = meta_va["task"].to_numpy(dtype=int) - 1
    err10_va = np.abs(pred10_va - Y_va)[np.arange(len(Y_va)), tasks_va]
    err1000_va = np.abs(pred1000_va - Y_va)[np.arange(len(Y_va)), tasks_va]
    err10_all_va = np.mean(np.abs(pred10_va - Y_va), axis=1)

    s_all = diag_dev.summarize(scores_va)
    s_all.update(
        {
            "dataset": "HySER 2.0.0",
            "protocol": "dev_train_01_08_to_val_17_18",
            "fold_or_group": "all_val_17_18",
            "ridge_alpha10_mae": float(err10_va.mean()),
            "ridge_alpha1000_mae": float(err1000_va.mean()),
        }
    )
    summary_rows.append(s_all)

    for model_name, err_vec in [
        ("ridge_alpha10_instructed", err10_va),
        ("ridge_alpha10_all5ch", err10_all_va),
        ("ridge_alpha1000_instructed", err1000_va),
    ]:
        for cr in correlate_shift_with_error(scores_va, err_vec):
            cr.update(
                {
                    "dataset": "HySER 2.0.0",
                    "protocol": "dev_train_01_08_to_val_17_18",
                    "fold_or_group": "all_val_17_18",
                    "model": model_name,
                }
            )
            corr_rows.append(cr)

    # Per validation participant-session (17_d1, 17_d2, 18_d1, 18_d2)
    for (sub, ses), grp in meta_va.groupby(["subject", "session"]):
        ix = grp.index.to_numpy()
        sub_scores = {k: v[ix] for k, v in scores_va.items()}
        s_grp = diag_dev.summarize(sub_scores)
        s_grp.update(
            {
                "dataset": "HySER 2.0.0",
                "protocol": "dev_train_01_08_to_val_by_session",
                "fold_or_group": f"sub{sub}_ses{ses}",
                "ridge_alpha10_mae": float(err10_va[ix].mean()),
                "ridge_alpha1000_mae": float(err1000_va[ix].mean()),
            }
        )
        summary_rows.append(s_grp)

    # --- B. HySER Within-Training 8-Fold LOPO CV (01-08 only, zero val access) ---
    lopo_scores_all: dict[str, list[np.ndarray]] = {}
    lopo_err10_all: list[np.ndarray] = []
    lopo_err1000_all: list[np.ndarray] = []
    for held_sub in sorted(meta_tr["subject"].unique()):
        val_m = (meta_tr["subject"] == held_sub).to_numpy()
        fit_m = ~val_m
        d_fold = FeatureShiftDiagnostics().fit(X_tr[fit_m])
        sc_fold = d_fold.score(X_tr[val_m])

        scaler_f = StandardScaler().fit(X_tr[fit_m])
        r10_f = Ridge(alpha=10.0).fit(scaler_f.transform(X_tr[fit_m]), Y_tr[fit_m])
        r1000_f = Ridge(alpha=1000.0).fit(scaler_f.transform(X_tr[fit_m]), Y_tr[fit_m])
        p10_f = r10_f.predict(scaler_f.transform(X_tr[val_m]))
        p1000_f = r1000_f.predict(scaler_f.transform(X_tr[val_m]))
        t_f = meta_tr.loc[val_m, "task"].to_numpy(dtype=int) - 1
        e10_f = np.abs(p10_f - Y_tr[val_m])[np.arange(val_m.sum()), t_f]
        e1000_f = np.abs(p1000_f - Y_tr[val_m])[np.arange(val_m.sum()), t_f]

        s_f = d_fold.summarize(sc_fold)
        s_f.update(
            {
                "dataset": "HySER 2.0.0",
                "protocol": "train_only_lopo_01_08",
                "fold_or_group": f"heldout_sub{held_sub}",
                "ridge_alpha10_mae": float(e10_f.mean()),
                "ridge_alpha1000_mae": float(e1000_f.mean()),
            }
        )
        summary_rows.append(s_f)

        for k, v in sc_fold.items():
            if k != "Z_eval":
                lopo_scores_all.setdefault(k, []).append(v)
        lopo_err10_all.append(e10_f)
        lopo_err1000_all.append(e1000_f)

    pooled_lopo_scores = {k: np.concatenate(v) for k, v in lopo_scores_all.items()}
    pooled_lopo_e10 = np.concatenate(lopo_err10_all)
    pooled_lopo_e1000 = np.concatenate(lopo_err1000_all)
    for model_name, err_vec in [
        ("ridge_alpha10_instructed", pooled_lopo_e10),
        ("ridge_alpha1000_instructed", pooled_lopo_e1000),
    ]:
        for cr in correlate_shift_with_error(pooled_lopo_scores, err_vec):
            cr.update(
                {
                    "dataset": "HySER 2.0.0",
                    "protocol": "train_only_lopo_01_08",
                    "fold_or_group": "pooled_8_folds",
                    "model": model_name,
                }
            )
            corr_rows.append(cr)

    # --- C. HySER Within-Training Cross-Session (session 1 -> session 2 on 01-08) ---
    xs_scores_all: dict[str, list[np.ndarray]] = {}
    xs_err10_all: list[np.ndarray] = []
    for sub in sorted(meta_tr["subject"].unique()):
        s1 = ((meta_tr["subject"] == sub) & (meta_tr["session"] == "1")).to_numpy()
        s2 = ((meta_tr["subject"] == sub) & (meta_tr["session"] == "2")).to_numpy()
        d_xs = FeatureShiftDiagnostics().fit(X_tr[s1])
        sc_xs = d_xs.score(X_tr[s2])
        scaler_xs = StandardScaler().fit(X_tr[s1])
        r10_xs = Ridge(alpha=10.0).fit(scaler_xs.transform(X_tr[s1]), Y_tr[s1])
        r1000_xs = Ridge(alpha=1000.0).fit(scaler_xs.transform(X_tr[s1]), Y_tr[s1])
        t_s2 = meta_tr.loc[s2, "task"].to_numpy(dtype=int) - 1
        e10_xs = np.abs(r10_xs.predict(scaler_xs.transform(X_tr[s2])) - Y_tr[s2])[np.arange(s2.sum()), t_s2]
        e1000_xs = np.abs(r1000_xs.predict(scaler_xs.transform(X_tr[s2])) - Y_tr[s2])[np.arange(s2.sum()), t_s2]

        s_xs = d_xs.summarize(sc_xs)
        s_xs.update(
            {
                "dataset": "HySER 2.0.0",
                "protocol": "train_only_within_subject_s1_to_s2",
                "fold_or_group": f"sub{sub}_s1_to_s2",
                "ridge_alpha10_mae": float(e10_xs.mean()),
                "ridge_alpha1000_mae": float(e1000_xs.mean()),
            }
        )
        summary_rows.append(s_xs)
        for k, v in sc_xs.items():
            if k != "Z_eval":
                xs_scores_all.setdefault(k, []).append(v)
        xs_err10_all.append(e10_xs)

    pooled_xs_scores = {k: np.concatenate(v) for k, v in xs_scores_all.items()}
    for cr in correlate_shift_with_error(pooled_xs_scores, np.concatenate(xs_err10_all)):
        cr.update(
            {
                "dataset": "HySER 2.0.0",
                "protocol": "train_only_within_subject_s1_to_s2",
                "fold_or_group": "pooled_8_subjects",
                "model": "ridge_alpha10_instructed",
            }
        )
        corr_rows.append(cr)

    # --- D. Representative Accessible 05B Training Datasets ---
    rep_datasets = load_representative_training_datasets()
    for ds_name, ds in rep_datasets.items():
        Xr, Yr, groups = ds["X"], ds["Y"], ds["groups"]
        unique_g = sorted(set(groups.tolist()))
        ds_scores_pool: dict[str, list[np.ndarray]] = {}
        ds_err10_pool: list[np.ndarray] = []

        for g_held in unique_g:
            val_m = groups == g_held
            fit_m = ~val_m
            if fit_m.sum() < 5 or val_m.sum() < 5:
                continue
            d_r = FeatureShiftDiagnostics(knn_k=min(10, int(fit_m.sum()) - 1)).fit(Xr[fit_m])
            sc_r = d_r.score(Xr[val_m])
            s_r = d_r.summarize(sc_r)

            r10_mae, r1000_mae = np.nan, np.nan
            if Yr is not None:
                scaler_r = StandardScaler().fit(Xr[fit_m])
                m10 = Ridge(alpha=10.0).fit(scaler_r.transform(Xr[fit_m]), Yr[fit_m])
                m1000 = Ridge(alpha=1000.0).fit(scaler_r.transform(Xr[fit_m]), Yr[fit_m])
                e10 = np.mean(np.abs(m10.predict(scaler_r.transform(Xr[val_m])) - Yr[val_m]), axis=1)
                e1000 = np.mean(np.abs(m1000.predict(scaler_r.transform(Xr[val_m])) - Yr[val_m]), axis=1)
                r10_mae = float(e10.mean())
                r1000_mae = float(e1000.mean())
                ds_err10_pool.append(e10)
                for k, v in sc_r.items():
                    if k != "Z_eval":
                        ds_scores_pool.setdefault(k, []).append(v)

            s_r.update(
                {
                    "dataset": ds_name,
                    "protocol": ds["shift_axis"],
                    "fold_or_group": f"heldout_{g_held}",
                    "ridge_alpha10_mae": r10_mae,
                    "ridge_alpha1000_mae": r1000_mae,
                }
            )
            summary_rows.append(s_r)

        if Yr is not None and ds_err10_pool:
            pooled_ds_scores = {k: np.concatenate(v) for k, v in ds_scores_pool.items()}
            for cr in correlate_shift_with_error(pooled_ds_scores, np.concatenate(ds_err10_pool)):
                cr.update(
                    {
                        "dataset": ds_name,
                        "protocol": ds["shift_axis"],
                        "fold_or_group": "pooled_folds",
                        "model": "ridge_alpha10_all_targets",
                    }
                )
                corr_rows.append(cr)

    summary_df = pd.DataFrame(summary_rows)
    corr_df = pd.DataFrame(corr_rows)
    rail_df = analyze_rail_vs_burst_across_datasets(rep_datasets)

    if write_outputs:
        TASK_05C_DIR.mkdir(parents=True, exist_ok=True)
        summary_df.to_csv(TASK_05C_DIR / "Shift_Diagnostics_Summary.csv", index=False)
        corr_df.to_csv(TASK_05C_DIR / "HySER_Shift_Error_Correlation.csv", index=False)
        rail_df.to_csv(TASK_05C_DIR / "Rail_vs_Burst_Diagnostics.csv", index=False)

    return {
        "summary_rows": len(summary_df),
        "correlation_rows": len(corr_df),
        "rail_vs_burst_rows": len(rail_df),
        "datasets_analyzed": sorted(summary_df["dataset"].unique().tolist()),
        "summary_df": summary_df,
        "corr_df": corr_df,
        "rail_df": rail_df,
    }


if __name__ == "__main__":
    res = run_shift_diagnostics(write_outputs=True)
    print(
        json.dumps(
            {
                "summary_rows": res["summary_rows"],
                "correlation_rows": res["correlation_rows"],
                "rail_vs_burst_rows": res["rail_vs_burst_rows"],
                "datasets_analyzed": res["datasets_analyzed"],
            },
            indent=2,
        )
    )
    print("\n--- HySER Dev Shift-Error Correlations (alpha=10 instructed) ---")
    c_dev = res["corr_df"][
        (res["corr_df"]["dataset"] == "HySER 2.0.0")
        & (res["corr_df"]["protocol"] == "dev_train_01_08_to_val_17_18")
        & (res["corr_df"]["model"] == "ridge_alpha10_instructed")
    ]
    print(
        c_dev[
            [
                "distance_metric",
                "spearman_rho",
                "pearson_r",
                "log10_pearson_r",
                "tail_error_explosion_ratio",
            ]
        ].to_string(index=False)
    )
    print("\n--- HySER LOPO Shift-Error Correlations (01-08 only, alpha=10) ---")
    c_lopo = res["corr_df"][
        (res["corr_df"]["dataset"] == "HySER 2.0.0")
        & (res["corr_df"]["protocol"] == "train_only_lopo_01_08")
        & (res["corr_df"]["model"] == "ridge_alpha10_instructed")
    ]
    print(
        c_lopo[
            [
                "distance_metric",
                "spearman_rho",
                "pearson_r",
                "log10_pearson_r",
                "tail_error_explosion_ratio",
            ]
        ].to_string(index=False)
    )
