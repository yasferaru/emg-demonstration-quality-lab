"""Tactile-glove artifacts: controlled injectors and a train-only detector.

Windows are ``(W, F, R, C)`` arrays of raw taxel readings (frames x rows x cols, one hand), NaN = invalid.

Injected artifact families (each at severities mild / moderate / severe):
  dead_line       a broken thread: whole rows or columns stop responding (held at their window minimum)
  stuck_saturated taxels stuck at the ADC rail (1023)
  crosstalk       neighbouring threads leak into each other (row r picks up a fraction of row r+1)
  baseline_drift  slow additive ramp across the window, in units of the training noise level
  dropout_freeze  the stream freezes (frames repeat) or drops out (NaN) for part of the window

Everything a detector learns (per-line reference activity, feature medians/scales, the calibrator)
comes from training windows only. Calibration follows the EMG scorer: fit on the first 75% of the
training windows, calibrate a logistic combiner on the held-back 25% plus injected copies of it.
"""
from __future__ import annotations

import time
from dataclasses import dataclass

import numpy as np
from sklearn.linear_model import LogisticRegression

TACTILE_ARTIFACTS = ("dead_line", "stuck_saturated", "crosstalk", "baseline_drift", "dropout_freeze")
SEVERITIES = ("mild", "moderate", "severe")
RAIL = 1023.0
_SEV = {"mild": 0, "moderate": 1, "severe": 2}


@dataclass
class TactileInjection:
    windows: np.ndarray          # (W, F, R, C) corrupted copy
    is_corrupted: np.ndarray     # (W,) bool
    artifact: np.ndarray         # (W,) str, "none" for clean
    severity: np.ndarray         # (W,) str
    taxel_mask: np.ndarray       # (W, R, C) bool, taxels touched by the injection


def _inject_one(x: np.ndarray, kind: str, sev: str, rng: np.random.Generator, noise: float) -> tuple[np.ndarray, np.ndarray]:
    """Corrupt one (F, R, C) window. Returns (corrupted, taxel_mask)."""
    y = x.copy()
    F, R, C = y.shape
    s = _SEV[sev]
    mask = np.zeros((R, C), dtype=bool)
    if kind == "dead_line":
        n = (1, 3, 6)[s]
        for _ in range(n):
            if rng.random() < 0.5:
                r = rng.integers(R); y[:, r, :] = np.nanmin(x[:, r, :], axis=0, keepdims=True)[0]; mask[r, :] = True
            else:
                c = rng.integers(C); y[:, :, c] = np.nanmin(x[:, :, c], axis=0); mask[:, c] = True
    elif kind == "stuck_saturated":
        frac = (0.01, 0.04, 0.10)[s]
        k = max(1, int(round(frac * R * C)))
        idx = rng.choice(R * C, size=k, replace=False)
        rr, cc = np.unravel_index(idx, (R, C))
        y[:, rr, cc] = RAIL; mask[rr, cc] = True
    elif kind == "crosstalk":
        alpha = (0.3, 0.6, 0.9)[s]
        n = (4, 8, 16)[s]
        r0 = int(rng.integers(0, R - n))
        base = np.nanmedian(x, axis=0)
        for r in range(r0, r0 + n):
            src = (r + 1) % R
            y[:, r, :] = x[:, r, :] + alpha * (x[:, src, :] - base[src])
            mask[r, :] = True
    elif kind == "baseline_drift":
        amp = (2.0, 5.0, 10.0)[s] * noise
        ramp = np.linspace(0.0, amp, F)[:, None, None] * (1.0 if rng.random() < 0.5 else -1.0)
        y = x + ramp; mask[:] = True
    elif kind == "dropout_freeze":
        frac = (0.25, 0.5, 0.9)[s]
        start = int(round((1.0 - frac) * F))
        start = min(max(start, 1), F - 1)
        if rng.random() < 0.5:
            y[start:] = x[start - 1]
        else:
            y[start:] = np.nan
        mask[:] = True
    else:
        raise ValueError(kind)
    return y, mask


def inject_tactile_batch(windows: np.ndarray, corruption_fraction: float = 0.5, artifacts=TACTILE_ARTIFACTS,
                         severities=SEVERITIES, seed: int = 0, train_noise: float | None = None) -> TactileInjection:
    """Deterministically corrupt a fraction of windows. ``train_noise`` (from training data) scales drift."""
    X = np.asarray(windows, dtype=np.float64)
    rng = np.random.default_rng(seed)
    W = len(X)
    n_cor = int(round(corruption_fraction * W))
    cor_idx = np.sort(rng.choice(W, size=n_cor, replace=False)) if n_cor else np.array([], dtype=int)
    out = X.copy()
    is_cor = np.zeros(W, dtype=bool)
    art = np.array(["none"] * W, dtype=object)
    sev = np.array(["none"] * W, dtype=object)
    masks = np.zeros((W,) + X.shape[2:], dtype=bool)
    noise = float(train_noise) if train_noise else float(np.nanstd(np.diff(X, axis=1))) or 1.0
    for i in cor_idx:
        a = artifacts[int(rng.integers(len(artifacts)))]
        s = severities[int(rng.integers(len(severities)))]
        out[i], masks[i] = _inject_one(X[i], a, s, rng, noise)
        is_cor[i], art[i], sev[i] = True, a, s
    return TactileInjection(out, is_cor, art, sev, masks)


# --------------------------------------------------------------------------- detector
FEATURES = ("dead_line", "saturated", "crosstalk", "drift", "freeze_dropout")


def _features(X: np.ndarray, line_ref_rows: np.ndarray, line_ref_cols: np.ndarray) -> np.ndarray:
    """Per-window raw features (W, 5). Uses only the window itself plus train-only line references."""
    X = np.asarray(X, dtype=np.float64)
    W, F, R, C = X.shape
    out = np.zeros((W, len(FEATURES)))
    import warnings

    with np.errstate(all="ignore"), warnings.catch_warnings():
        warnings.simplefilter("ignore", RuntimeWarning)
        nan_frac = np.mean(~np.isfinite(X), axis=(1, 2, 3))
        Xf = np.where(np.isfinite(X), X, np.nan)
        # dead line: lines whose temporal variation collapsed relative to the training reference
        row_sd = np.nanmean(np.nanstd(Xf, axis=1), axis=2)              # (W, R)
        col_sd = np.nanmean(np.nanstd(Xf, axis=1), axis=1)              # (W, C)
        row_dead = np.nanmean((row_sd < 0.05 * line_ref_rows) & (line_ref_rows > 0), axis=1)
        col_dead = np.nanmean((col_sd < 0.05 * line_ref_cols) & (line_ref_cols > 0), axis=1)
        out[:, 0] = np.nan_to_num(np.maximum(row_dead, col_dead))
        # saturated taxels
        out[:, 1] = np.nanmean(Xf >= RAIL - 1.0, axis=(1, 2, 3))
        # crosstalk: correlation between adjacent row sums across frames
        rs = np.nansum(Xf, axis=3)                                       # (W, F, R)
        rs = rs - rs.mean(axis=1, keepdims=True)
        num = np.sum(rs[:, :, :-1] * rs[:, :, 1:], axis=1)
        den = np.sqrt(np.sum(rs[:, :, :-1] ** 2, axis=1) * np.sum(rs[:, :, 1:] ** 2, axis=1))
        out[:, 2] = np.nan_to_num(np.nanmean(np.where(den > 0, num / den, 0.0), axis=1))
        # drift: |slope| of the global mean, frames as x
        g = np.nanmean(Xf, axis=(2, 3))
        tt = np.arange(F) - (F - 1) / 2.0
        out[:, 3] = np.nan_to_num(np.abs(np.nansum((g - np.nanmean(g, axis=1, keepdims=True)) * tt, axis=1) / np.sum(tt ** 2)))
        # freeze / dropout: share of frames identical to the previous one, plus NaN share
        same = np.all(np.nan_to_num(np.diff(Xf, axis=1), nan=0.0) == 0.0, axis=(2, 3))
        out[:, 4] = same.mean(axis=1) + nan_frac
    return out


class TactileIntegrityDetector:
    """Train-only tactile artifact detector with inner out-of-fold logistic calibration."""

    def __init__(self, seed: int = 42) -> None:
        self.seed = int(seed)
        self.fitted_ = False

    def _raw(self, X: np.ndarray) -> np.ndarray:
        return _features(X, self.line_ref_rows_, self.line_ref_cols_)

    def _z(self, M: np.ndarray) -> np.ndarray:
        return np.clip((M - self.med_) / self.scale_, -3.0, 25.0)

    def fit(self, T_train_clean: np.ndarray) -> "TactileIntegrityDetector":
        X = np.asarray(T_train_clean, dtype=np.float64)
        n = len(X)
        n_in = max(8, int(round(0.75 * n))) if n >= 16 else n
        X_fit, X_cal = X[:n_in], X[n_in:] if n >= 16 else X
        sd = np.nanstd(X_fit, axis=1)                                    # (W, R, C)
        self.line_ref_rows_ = np.nanmedian(np.nanmean(sd, axis=2), axis=0)
        self.line_ref_cols_ = np.nanmedian(np.nanmean(sd, axis=1), axis=0)
        self.noise_ = float(np.nanmedian(np.abs(np.diff(X_fit, axis=1)))) * 1.4826 or 1.0
        M_fit = self._raw(X_fit)
        self.med_ = np.median(M_fit, axis=0)
        mad = np.median(np.abs(M_fit - self.med_), axis=0) * 1.4826
        self.scale_ = np.maximum(mad, np.maximum(1e-3 * np.abs(self.med_), 1e-6))
        inj = inject_tactile_batch(X_cal, corruption_fraction=1.0, seed=self.seed + 7, train_noise=self.noise_)
        Z = self._z(np.vstack([self._raw(X_cal), self._raw(inj.windows)]))
        y = np.r_[np.zeros(len(X_cal)), np.ones(len(X_cal))]
        self.calibrator_ = LogisticRegression(C=0.5, max_iter=1000, random_state=self.seed).fit(Z, y)
        p_clean = self.calibrator_.predict_proba(Z[: len(X_cal)])[:, 1]
        self.threshold_ = float(np.clip(np.quantile(p_clean, 0.95), 0.3, 0.9))
        self.fitted_ = True
        return self

    def score_detailed(self, T: np.ndarray) -> dict:
        t0 = time.perf_counter()
        Z = self._z(self._raw(T))
        p = self.calibrator_.predict_proba(Z)[:, 1]
        ms = (time.perf_counter() - t0) * 1000.0 / max(1, len(T))
        mode = np.array([FEATURES[i] if p[k] >= self.threshold_ else "none" for k, i in enumerate(np.argmax(Z, axis=1))], dtype=object)
        return {"prob": p, "z": Z, "mode": mode, "ms_per_window": ms}

    def score(self, T: np.ndarray) -> np.ndarray:
        return self.score_detailed(T)["prob"]


def verify_tactile_detector_causal(seed: int = 3) -> dict:
    """Scores of a window must not change when later windows change (per-window isolation)."""
    rng = np.random.default_rng(seed)
    X = 550 + rng.normal(0, 3, size=(80, 12, 32, 32))
    det = TactileIntegrityDetector(seed=seed).fit(X[:60])
    a = det.score(X[60:70])
    Y = X.copy(); Y[70:] += 500.0
    b = det.score(Y[60:70])
    return {"max_diff": float(np.max(np.abs(a - b))), "passed": bool(np.allclose(a, b))}
