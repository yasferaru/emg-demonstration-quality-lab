"""D2 — Classic & Extended Time-Domain EMG Descriptors (Hudgins / Phinyomark).

All noise-deadband thresholds (ZC, SSC, WAMP) can be fit STRICTLY on training
folds via `D2TimeDomainExtractor.fit(X_train_windows)` (`zero_val_leakage=True`).
Includes explicit amplitude-scale and sampling-rate dependence documentation,
and verifies exact (<1e-14) MAV/RMS numerical equivalence with Task 05C HySER.
"""

from __future__ import annotations

import json
import os
import sys
from pathlib import Path
from typing import Any

os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")

import numpy as np
from sklearn.base import BaseEstimator, TransformerMixin

TASK_05D_DIR = Path(__file__).resolve().parent
REPO_ROOT = TASK_05D_DIR.parents[1]
TASK_05_METHODS_DIR = REPO_ROOT / "output" / "task_05_methods"
HYSER_DIR = REPO_ROOT / "output" / "benchmark" / "hyser_confirmation"

FEATURE_SCALING_METADATA: dict[str, dict[str, str]] = {
    "mav": {"amplitude_scaling": "linear (O(A))", "fs_scaling": "invariant (mean over T)"},
    "rms": {"amplitude_scaling": "linear (O(A))", "fs_scaling": "invariant (sqrt mean over T)"},
    "wl": {"amplitude_scaling": "linear (O(A))", "fs_scaling": "proportional to T (use wl_rate = wl / window_s for cross-fs)"},
    "zc": {"amplitude_scaling": "threshold-dependent (fit deadband on train)", "fs_scaling": "proportional to window_s"},
    "ssc": {"amplitude_scaling": "threshold-dependent (fit deadband on train)", "fs_scaling": "proportional to window_s"},
    "iemg": {"amplitude_scaling": "linear (O(A))", "fs_scaling": "time-integrated (sum(|x|)/fs, units: amplitude*s)"},
    "var": {"amplitude_scaling": "quadratic (O(A^2))", "fs_scaling": "invariant (variance over T)"},
    "log_det": {"amplitude_scaling": "linear (geometric mean of |x| + eps)", "fs_scaling": "invariant"},
    "wamp": {"amplitude_scaling": "threshold-dependent (fit threshold on train)", "fs_scaling": "proportional to window_s"},
    "perm_entropy": {"amplitude_scaling": "strictly scale-invariant in [0, 1]", "fs_scaling": "order-3 lag-1 local complexity"},
}


def _ensure_3d(arr: np.ndarray) -> tuple[np.ndarray, bool]:
    a = np.asarray(arr, dtype=np.float64)
    if a.ndim == 1:
        return a[None, :, None], True
    if a.ndim == 2:
        return a[None, :, :], True
    if a.ndim == 3:
        return a, False
    raise ValueError(f"Expected 1D, 2D (T, C), or 3D (W, T, C) array, got shape {a.shape}")


def _permutation_entropy_m3(X: np.ndarray) -> np.ndarray:
    """Vectorized normalized permutation entropy (order m=3, delay tau=1) on (W, T, C).

    Maps every contiguous triplet (x[t], x[t+1], x[t+2]) to one of 6 ordinal
    patterns (breaking exact ties deterministically by index order) and returns
    Shannon entropy divided by log(6) in [0, 1].
    """
    W, T, C = X.shape
    if T < 3:
        return np.zeros((W, C), dtype=np.float64)
    a = X[:, :-2, :]
    b = X[:, 1:-1, :]
    c = X[:, 2:, :]
    # 3 binary comparisons distinguish all 6 permutations of (a, b, c)
    # Use <= for deterministic tie-breaking (increasing index order)
    c0 = (a <= b).astype(np.int8)
    c1 = (b <= c).astype(np.int8)
    c2 = (a <= c).astype(np.int8)
    code = (c0 << 2) | (c1 << 1) | c2  # values in {0..7}; 6 reachable codes
    # Reachable codes for (c0=a<=b, c1=b<=c, c2=a<=c):
    # 0:(c<b<a), 2:(b<=c<a), 3:(b<a<=c), 4:(c<a<=b), 5:(a<=c<b), 7:(a<=b<=c)
    # Impossible by transitivity: 1 (a>b>c and a<=c) and 6 (a<=b<=c and a>c).
    valid_codes = (0, 2, 3, 4, 5, 7)
    n_triplets = float(T - 2)
    ent = np.zeros((W, C), dtype=np.float64)
    for k in valid_codes:
        p = np.sum(code == k, axis=1).astype(np.float64) / n_triplets
        ent -= np.where(p > 0.0, p * np.log(np.maximum(p, 1e-30)), 0.0)
    return np.clip(ent / np.log(6.0), 0.0, 1.0)


def extract_d2_features(
    windows: np.ndarray,
    fs: float,
    zc_threshold: float | np.ndarray = 0.0,
    ssc_threshold: float | np.ndarray = 0.0,
    wamp_threshold: float | np.ndarray = 0.0,
    log_eps: float = 1e-12,
) -> dict[str, Any]:
    """Extract classic & extended time-domain EMG features on (W, T, C) or (T, C) windows."""
    if fs <= 0:
        raise ValueError(f"Sampling rate fs must be positive, got {fs}")

    X, was_2d = _ensure_3d(windows)
    W, T, C = X.shape
    if T < 3:
        raise ValueError(f"Window length T must be >= 3, got {T}")

    zc_t = np.broadcast_to(np.asarray(zc_threshold, dtype=np.float64), (1, 1, C))
    ssc_t = np.broadcast_to(np.asarray(ssc_threshold, dtype=np.float64), (1, 1, C))
    wamp_t = np.broadcast_to(np.asarray(wamp_threshold, dtype=np.float64), (1, 1, C))

    abs_x = np.abs(X)
    mav = np.mean(abs_x, axis=1)
    rms = np.sqrt(np.mean(X * X, axis=1))
    iemg = np.sum(abs_x, axis=1) / float(fs)
    var = np.var(X, axis=1)
    log_det = np.exp(np.mean(np.log(abs_x + float(log_eps)), axis=1))

    dx = np.diff(X, axis=1)  # (W, T-1, C)
    abs_dx = np.abs(dx)
    wl = np.sum(abs_dx, axis=1)

    # Zero crossings with deadband threshold
    sign_change = (X[:, :-1, :] * X[:, 1:, :]) < 0.0
    zc = np.sum(sign_change & (abs_dx > zc_t), axis=1).astype(np.float64)

    # Slope sign changes with deadband threshold (product of adjacent slopes < 0)
    d1 = dx[:, :-1, :]
    d2 = dx[:, 1:, :]
    ssc = np.sum(
        ((d1 * d2) < 0.0) & ((np.abs(d1) > ssc_t) | (np.abs(d2) > ssc_t)),
        axis=1,
    ).astype(np.float64)

    # Willison amplitude
    wamp = np.sum(abs_dx > wamp_t, axis=1).astype(np.float64)

    # Permutation entropy (order m=3, normalized to [0, 1])
    perm_entropy = _permutation_entropy_m3(X)

    feats = {
        "mav": mav,
        "rms": rms,
        "wl": wl,
        "zc": zc,
        "ssc": ssc,
        "iemg": iemg,
        "var": var,
        "log_det": log_det,
        "wamp": wamp,
        "perm_entropy": perm_entropy,
    }
    if was_2d:
        feats = {k: v[0] for k, v in feats.items()}

    return {
        "features": feats,
        "metadata": {
            "fs_hz": float(fs),
            "window_samples": T,
            "window_seconds": float(T / fs),
            "n_channels": C,
            "scaling_documentation": FEATURE_SCALING_METADATA,
        },
    }


class D2TimeDomainExtractor(BaseEstimator, TransformerMixin):
    """Zero-leakage D2 feature extractor fitting ZC/SSC/WAMP deadbands on training fold only.

    Input X to fit/transform has shape (W, T, C).
    Deadbands are computed strictly from training-fold robust channel noise floor
    (median across training windows of 1.4826 * MAD(diff(x))).
    """

    def __init__(
        self,
        fs: float,
        zc_sigma_mult: float = 0.25,
        ssc_sigma_mult: float = 0.25,
        wamp_sigma_mult: float = 1.0,
        feature_names: tuple[str, ...] = (
            "mav",
            "rms",
            "wl",
            "zc",
            "ssc",
            "iemg",
            "var",
            "log_det",
            "wamp",
            "perm_entropy",
        ),
    ) -> None:
        self.fs = float(fs)
        self.zc_sigma_mult = float(zc_sigma_mult)
        self.ssc_sigma_mult = float(ssc_sigma_mult)
        self.wamp_sigma_mult = float(wamp_sigma_mult)
        self.feature_names = tuple(feature_names)

    def fit(self, X: np.ndarray, y: np.ndarray | None = None) -> "D2TimeDomainExtractor":
        arr, _ = _ensure_3d(X)
        # Robust per-channel step scale computed strictly on training windows
        dx = np.abs(np.diff(arr, axis=1))
        win_med_dx = np.median(dx, axis=1)  # (W, C)
        noise_scale = 1.4826 * np.median(win_med_dx, axis=0)  # (C,)
        self.noise_scale_ = np.asarray(noise_scale, dtype=np.float64)
        self.zc_threshold_ = self.zc_sigma_mult * self.noise_scale_
        self.ssc_threshold_ = self.ssc_sigma_mult * self.noise_scale_
        self.wamp_threshold_ = self.wamp_sigma_mult * self.noise_scale_
        self.n_channels_ = int(arr.shape[2])
        return self

    def transform(self, X: np.ndarray) -> np.ndarray:
        if not hasattr(self, "noise_scale_"):
            raise RuntimeError("D2TimeDomainExtractor must be fit() before transform()")
        arr, _ = _ensure_3d(X)
        out = extract_d2_features(
            arr,
            fs=self.fs,
            zc_threshold=self.zc_threshold_,
            ssc_threshold=self.ssc_threshold_,
            wamp_threshold=self.wamp_threshold_,
        )["features"]
        return np.hstack([out[name] for name in self.feature_names])

    def get_feature_names_out(self) -> list[str]:
        return [
            f"d2_{name}_ch{c}"
            for name in self.feature_names
            for c in range(self.n_channels_)
        ]


def verify_hyser_mav_rms_equivalence() -> dict[str, Any]:
    """Verify exact numerical equivalence between D2 MAV/RMS and Task 05C reconciled HySER derived NPZ."""
    if str(TASK_05_METHODS_DIR) not in sys.path:
        sys.path.insert(0, str(TASK_05_METHODS_DIR))
    import dataset_adapters as da

    smoke_stem = HYSER_DIR / "smoke" / "1dof_raw_finger1_sample1"
    derived_npz = HYSER_DIR / "derived" / "s01_d1_f1_sample1.npz"

    rec = da.read_wfdb(
        smoke_stem,
        "hyser",
        "s01_d1_f1_sample1",
        "s01_d1_f1_sample1",
        participant="01",
        session="1",
        start=0,
        count=51200,
    )
    windows = np.asarray(rec["signal"], dtype=np.float64).reshape(100, 512, 256)
    fs = float(rec["metadata"]["sampling_rate_hz"])
    d2 = extract_d2_features(windows, fs=fs)["features"]
    d2_mav_rms = np.hstack([d2["mav"], d2["rms"]])

    with np.load(derived_npz, allow_pickle=False) as a:
        valid = np.asarray(a["valid"], dtype=bool)
        ref_X = np.asarray(a["X"], dtype=np.float64)

    max_abs_diff_all = float(np.max(np.abs(d2_mav_rms - ref_X)))
    max_abs_diff_valid = float(np.max(np.abs(d2_mav_rms[valid] - ref_X[valid])))
    return {
        "trial": "s01_d1_f1_sample1",
        "n_windows": 100,
        "n_valid_windows": int(valid.sum()),
        "n_features": 512,
        "max_abs_diff_all_windows": max_abs_diff_all,
        "max_abs_diff_valid_windows": max_abs_diff_valid,
        "exact_match_lt_1e14": bool(max_abs_diff_all < 1e-14 and max_abs_diff_valid < 1e-14),
    }


if __name__ == "__main__":
    print(json.dumps(verify_hyser_mav_rms_equivalence(), indent=2))
