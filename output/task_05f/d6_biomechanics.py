"""D6 — Biomechanical & Neuromuscular Activation Dynamics (Phenomenological Hill-Type).

Implements a strictly causal, zero-leakage EMG -> neural excitation -> nonlinear
muscle activation -> synergy / co-contraction -> force/kinematic readout pipeline:
  1. Causal rectification & low-pass twitch envelope + second-order discrete
     overdamped neural excitation recursion u(t) -> e(t) resetting cleanly at
     every trial boundary (BIBO-stable, unity DC gain, guaranteed e(t) in [0, 1]).
  2. Buchanan (2004) nonlinear muscle activation shaping e(t) -> a(t) in [0, 1]
     with shape factor A in (-3, 0).
  3. Train-fit NMF muscle synergies, agonist-antagonist co-contraction index (CCI),
     net directional drive, causal rate-of-activation a_dot(t), and causal
     electromechanical delay (EMD) lag selection fit strictly on training folds.
  4. Phenomenological Hill-type Ridge / non-negative linear readout under matched
     sensor-free input privileges (`force_history=False`, `task_label_input=False`).

Scientific honesty note: Electrode-to-muscle anatomical mapping, tendon/joint
moment arms, MVC calibration, and voltage-to-newton scaling are unverified in
most public releases and are NEVER fabricated; all D6 parameters are train-fit
phenomenological proxies.
"""

from __future__ import annotations

import os
import sys
import time
from pathlib import Path
from typing import Any

os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")

import numpy as np
from scipy import signal
from sklearn.base import BaseEstimator, RegressorMixin, TransformerMixin
from sklearn.decomposition import NMF
from sklearn.linear_model import Ridge
from sklearn.preprocessing import StandardScaler

TASK_05F_DIR = Path(__file__).resolve().parent
REPO_ROOT = TASK_05F_DIR.parents[1]
TASK_05C_DIR = REPO_ROOT / "output" / "task_05c"

if str(TASK_05C_DIR) not in sys.path:
    sys.path.insert(0, str(TASK_05C_DIR))

from conditioning_benchmark import FixedSymClipper

D6_IDENTIFIABILITY_LIMITATIONS = (
    "Physical electrode-to-muscle anatomy, tendon/joint moment arms, true MVC "
    "references, and physical force calibration (N/V) are unverified in source "
    "metadata; D6 fits phenomenological Hill-type activation & NMF synergy proxies "
    "strictly inside training folds without fabricating anatomical labels."
)


def causal_raw_to_envelope(
    windows: np.ndarray,
    fs: float,
    cutoff_hz: float = 6.0,
    order: int = 2,
) -> np.ndarray:
    """Compute causal rectified low-pass twitch envelope mean per window (W, T, C) -> (W, C)."""
    X = np.asarray(windows, dtype=np.float64)
    if X.ndim != 3:
        raise ValueError(f"Expected 3D raw windows (W, T, C), got shape {X.shape}")
    if fs <= 0:
        raise ValueError(f"fs must be positive, got {fs}")
    rect = np.abs(X)
    nyq = 0.5 * float(fs)
    eff_cut = min(float(cutoff_hz), 0.45 * nyq)
    if eff_cut <= 0.0 or X.shape[1] < 8:
        return np.mean(rect, axis=1)
    sos = signal.butter(order, eff_cut / nyq, btype="low", output="sos")
    # Causal forward-only filter per window (sosfilt, NEVER filtfilt!)
    env = signal.sosfilt(sos, rect, axis=1)
    return np.maximum(np.mean(env, axis=1), 0.0)


def apply_causal_emd_lag(
    U: np.ndarray,
    trial_ids: np.ndarray,
    emd_lag: int = 0,
) -> np.ndarray:
    """Shift normalized excitation U(t) -> U(t - emd_lag) causally within each trial_id."""
    arr = np.asarray(U, dtype=np.float64)
    tids = np.asarray(trial_ids)
    if emd_lag < 0:
        raise ValueError("emd_lag must be >= 0")
    if emd_lag == 0:
        return arr.copy()
    N = len(arr)
    out = np.empty_like(arr)
    s = 0
    while s < N:
        e = s + 1
        while e < N and tids[e] == tids[s]:
            e += 1
        seg = arr[s:e]
        L = e - s
        if L > emd_lag:
            out[s + emd_lag : e] = seg[: L - emd_lag]
        n_pad = min(emd_lag, L)
        out[s : s + n_pad] = seg[0:1]
        s = e
    return out


def causal_second_order_excitation(
    U: np.ndarray,
    trial_ids: np.ndarray,
    pole1: float = 0.45,
    pole2: float = 0.25,
    emd_lag: int = 0,
) -> np.ndarray:
    """Causal second-order overdamped twitch recursion u(t) -> e(t) resetting at trial_ids.

    Implemented as a cascade of two BIBO-stable unity-DC-gain first-order causal
    exponential filters with real poles pole1, pole2 in [0, 0.95):
      v[t] = (1 - p1) * u[t - d] + p1 * v[t - 1]
      e[t] = (1 - p2) * v[t]     + p2 * e[t - 1]
    Equivalent to e[t] = (1-p1)(1-p2) u[t-d] + (p1+p2) e[t-1] - (p1*p2) e[t-2].
    Guarantees:
      - Strictly causal (zero future lookahead)
      - Exact trial-boundary state reset (zero cross-trial bleed)
      - Exact range preservation: u in [0, 1] => e in [0, 1] with zero negative undershoot.
    """
    if not (0.0 <= pole1 < 0.99 and 0.0 <= pole2 < 0.99):
        raise ValueError("Poles must lie in [0, 0.99) for BIBO stability and non-negativity")
    u_del = apply_causal_emd_lag(U, trial_ids, emd_lag=emd_lag)
    tids = np.asarray(trial_ids)
    N = len(u_del)
    v = np.empty_like(u_del)
    e = np.empty_like(u_del)
    a1, a2 = 1.0 - float(pole1), 1.0 - float(pole2)
    for i in range(N):
        if i == 0 or tids[i] != tids[i - 1]:
            v[i] = u_del[i]
            e[i] = u_del[i]
        else:
            v[i] = a1 * u_del[i] + pole1 * v[i - 1]
            e[i] = a2 * v[i] + pole2 * e[i - 1]
    return np.clip(e, 0.0, 1.0)


def nonlinear_muscle_activation(
    e: np.ndarray,
    shape_A: float = -1.5,
) -> np.ndarray:
    """Buchanan (2004) nonlinear muscle activation shaping e(t) -> a(t) in [0, 1].

    a(e) = (exp(A * e) - 1) / (exp(A) - 1) for A in (-3, 0), smoothly approaching
    a(e) = e as A -> 0.
    """
    if not (-3.0 < shape_A <= 0.0):
        raise ValueError(f"Buchanan shape factor A must lie in (-3, 0], got {shape_A}")
    e_c = np.clip(np.asarray(e, dtype=np.float64), 0.0, 1.0)
    if abs(shape_A) < 1e-6:
        return e_c
    num = np.expm1(shape_A * e_c)
    den = np.expm1(shape_A)
    return np.clip(num / den, 0.0, 1.0)


def causal_activation_velocity(a: np.ndarray, trial_ids: np.ndarray) -> np.ndarray:
    """Strictly causal first-difference activation rate a_dot(t) = a(t) - a(t-1), 0 at trial start."""
    arr = np.asarray(a, dtype=np.float64)
    tids = np.asarray(trial_ids)
    out = np.zeros_like(arr)
    for i in range(1, len(arr)):
        if tids[i] == tids[i - 1]:
            out[i] = arr[i] - arr[i - 1]
    return out


class TrainOnlyBiomechanicsTransformer(BaseEstimator, TransformerMixin):
    """Zero-leakage D6 biomechanical feature transformer fit strictly on training folds.

    Accepts either:
      - 2D nonnegative envelope arrays (N, C) (e.g., HySER MAV/RMS envelopes), OR
      - 3D raw waveform windows (W, T, C) (converted via causal low-pass twitch filter).

    Outputs concatenated biomechanical feature matrix:
      [a(t) [or top-k synergy-projected activations], causal a_dot(t) summary,
       NMF synergy drives W(t), agonist-antagonist CCI(t), net directional drive, total drive]
    """

    def __init__(
        self,
        fs: float | None = None,
        n_synergies: int = 6,
        pole1: float = 0.45,
        pole2: float = 0.25,
        emd_lag: int = 0,
        shape_A: float = -1.5,
        mvc_quantile: float = 0.99,
        include_channel_activations: bool = True,
        seed: int = 42,
    ) -> None:
        self.fs = fs
        self.n_synergies = int(n_synergies)
        self.pole1 = float(pole1)
        self.pole2 = float(pole2)
        self.emd_lag = int(emd_lag)
        self.shape_A = float(shape_A)
        self.mvc_quantile = float(mvc_quantile)
        self.include_channel_activations = bool(include_channel_activations)
        self.seed = int(seed)

    def _to_envelope(self, X: np.ndarray) -> np.ndarray:
        arr = np.asarray(X, dtype=np.float64)
        if arr.ndim == 3:
            fs_use = 1000.0 if self.fs is None else float(self.fs)
            return causal_raw_to_envelope(arr, fs=fs_use)
        if arr.ndim == 2:
            return np.maximum(np.abs(arr), 0.0)
        raise ValueError(f"Expected 2D envelopes or 3D raw windows, got shape {arr.shape}")

    def _compute_activations(self, env: np.ndarray, trial_ids: np.ndarray) -> np.ndarray:
        u = np.clip(env / self.mvc_proxy_[None, :], 0.0, 1.0)
        e = causal_second_order_excitation(
            u, trial_ids, pole1=self.pole1, pole2=self.pole2, emd_lag=self.emd_lag
        )
        return nonlinear_muscle_activation(e, shape_A=self.shape_A)

    def _synergy_and_cci(self, a: np.ndarray, trial_ids: np.ndarray) -> np.ndarray:
        # Project activations onto frozen non-negative synergy basis H_
        w_syn = self.nmf_.transform(np.maximum(a, 0.0))  # (N, K)
        K = w_syn.shape[1]
        tot_drive = np.sum(w_syn, axis=1, keepdims=True)

        # Pairwise agonist-antagonist CCI and net directional drive over top synergy pairs
        cci_cols = []
        net_cols = []
        n_pairs = min(K // 2, 4)
        for p in range(n_pairs):
            w_ag = w_syn[:, 2 * p]
            w_ant = w_syn[:, 2 * p + 1]
            denom = w_ag + w_ant + 1e-12
            cci_ratio = (2.0 * np.minimum(w_ag, w_ant)) / denom
            cci_amp = (np.minimum(w_ag, w_ant) / (np.maximum(w_ag, w_ant) + 1e-12)) * (w_ag + w_ant)
            net_drive = w_ag - w_ant
            cci_cols.extend([cci_ratio[:, None], cci_amp[:, None]])
            net_cols.append(net_drive[:, None])

        # Causal rate-of-activation proxy on synergies (Hill velocity/dynamic drive proxy)
        w_dot = causal_activation_velocity(w_syn, trial_ids)

        parts = [w_syn, w_dot, tot_drive] + cci_cols + net_cols
        if self.include_channel_activations:
            # Also include per-channel nonlinear activations a(t)
            parts.insert(0, a)
        return np.hstack(parts)

    def fit(
        self,
        X: np.ndarray,
        y: np.ndarray | None = None,
        trial_ids: np.ndarray | None = None,
    ) -> "TrainOnlyBiomechanicsTransformer":
        env = self._to_envelope(X)
        N, C = env.shape
        tids = np.zeros(N, dtype=int) if trial_ids is None else np.asarray(trial_ids)

        # Train-only MVC proxy per channel (99th percentile, floored to prevent div-by-zero)
        q = np.quantile(env, self.mvc_quantile, axis=0)
        self.mvc_proxy_ = np.maximum(q, 1e-9)

        a_tr = self._compute_activations(env, tids)
        k_eff = max(2, min(self.n_synergies, C, N - 1)) if C >= 2 else 1
        self.n_synergies_eff_ = k_eff
        import warnings
        from sklearn.exceptions import ConvergenceWarning
        with warnings.catch_warnings():
            warnings.simplefilter("ignore", ConvergenceWarning)
            self.nmf_ = NMF(
                n_components=k_eff,
                init="nndsvda",
                max_iter=400,
                tol=1e-3,
                random_state=self.seed,
            ).fit(np.maximum(a_tr, 0.0))
        self.synergy_weights_ = self.nmf_.components_.copy()
        self.n_channels_ = C
        self.identifiability_note_ = D6_IDENTIFIABILITY_LIMITATIONS
        return self

    def transform(
        self,
        X: np.ndarray,
        trial_ids: np.ndarray | None = None,
    ) -> np.ndarray:
        if not hasattr(self, "nmf_"):
            raise RuntimeError("TrainOnlyBiomechanicsTransformer must be fit() before transform()")
        env = self._to_envelope(X)
        tids = np.zeros(len(env), dtype=int) if trial_ids is None else np.asarray(trial_ids)
        a = self._compute_activations(env, tids)
        return self._synergy_and_cci(a, tids)


class D6BiomechanicsRegressor(BaseEstimator, RegressorMixin):
    """Phenomenological Hill-type neuromuscular activation regressor with inner-CV EMD & shape A.

    Selects (emd_lag, shape_A, alpha) strictly inside the training fold via
    group-disjoint inner CV (`zero_val_leakage=True`, `force_history=False`,
    `causal_only=True`).
    """

    def __init__(
        self,
        fs: float | None = None,
        n_synergies: int = 8,
        emd_candidates: tuple[int, ...] = (0, 1),
        shape_A_candidates: tuple[float, ...] = (-2.0, -0.5, 0.0),
        alpha_candidates: tuple[float, ...] = (10.0, 100.0, 1000.0, 10000.0),
        non_negative_readout: bool = False,
        seed: int = 42,
    ) -> None:
        self.fs = fs
        self.n_synergies = int(n_synergies)
        self.emd_candidates = tuple(int(x) for x in emd_candidates)
        self.shape_A_candidates = tuple(float(x) for x in shape_A_candidates)
        self.alpha_candidates = tuple(float(x) for x in alpha_candidates)
        self.non_negative_readout = bool(non_negative_readout)
        self.seed = int(seed)

    def _fit_readout(self, F_tr: np.ndarray, Y_tr: np.ndarray, alpha: float) -> tuple[StandardScaler, FixedSymClipper, Ridge]:
        sc = StandardScaler().fit(F_tr)
        cl = FixedSymClipper(5.0).fit(F_tr)
        Z = cl.transform(sc.transform(F_tr))
        reg = Ridge(alpha=float(alpha), positive=self.non_negative_readout).fit(Z, Y_tr)
        return sc, cl, reg

    def fit(
        self,
        X: np.ndarray,
        Y: np.ndarray,
        trial_ids: np.ndarray,
        groups: np.ndarray | None = None,
        tasks: np.ndarray | None = None,
    ) -> "D6BiomechanicsRegressor":
        Y_arr = np.asarray(Y, dtype=np.float64)
        tids = np.asarray(trial_ids)
        if groups is None:
            n = len(Y_arr)
            g_use = np.asarray([min(2, (i * 3) // max(1, n)) for i in range(n)])
        else:
            g_use = np.asarray(groups)
        unique_g = sorted(set(g_use.tolist()))

        # Cap inner CV folds to 3 deterministic group-disjoint folds
        if len(unique_g) >= 2:
            n_folds = min(3, len(unique_g))
            fold_id = np.zeros(len(g_use), dtype=int)
            for idx, g in enumerate(unique_g):
                fold_id[g_use == g] = idx % n_folds

            best_score = float("inf")
            best_cfg = (self.emd_candidates[0], self.shape_A_candidates[0], self.alpha_candidates[0])
            for emd in self.emd_candidates:
                for sh_A in self.shape_A_candidates:
                    alpha_errs = {a: 0.0 for a in self.alpha_candidates}
                    for f in range(n_folds):
                        vm = fold_id == f
                        fm = ~vm
                        bio = TrainOnlyBiomechanicsTransformer(
                            fs=self.fs,
                            n_synergies=self.n_synergies,
                            emd_lag=emd,
                            shape_A=sh_A,
                            seed=self.seed,
                        ).fit(X[fm], trial_ids=tids[fm])
                        F_fm = bio.transform(X[fm], trial_ids=tids[fm])
                        F_vm = bio.transform(X[vm], trial_ids=tids[vm])
                        sc = StandardScaler().fit(F_fm)
                        cl = FixedSymClipper(5.0).fit(F_fm)
                        Z_fm = cl.transform(sc.transform(F_fm))
                        Z_vm = cl.transform(sc.transform(F_vm))
                        for a in self.alpha_candidates:
                            reg = Ridge(alpha=a, positive=self.non_negative_readout).fit(Z_fm, Y_arr[fm])
                            pred = reg.predict(Z_vm)
                            err = np.abs(pred - Y_arr[vm])
                            if tasks is not None:
                                t_sub = tasks[vm] - 1
                                alpha_errs[a] += float(err[np.arange(vm.sum()), t_sub].mean())
                            else:
                                alpha_errs[a] += float(err.mean())
                    for a, sc_val in alpha_errs.items():
                        if sc_val < best_score:
                            best_score = sc_val
                            best_cfg = (emd, sh_A, a)
        else:
            best_cfg = (self.emd_candidates[0], self.shape_A_candidates[0], self.alpha_candidates[-1])

        self.selected_emd_, self.selected_shape_A_, self.selected_alpha_ = best_cfg
        self.bio_ = TrainOnlyBiomechanicsTransformer(
            fs=self.fs,
            n_synergies=self.n_synergies,
            emd_lag=self.selected_emd_,
            shape_A=self.selected_shape_A_,
            seed=self.seed,
        ).fit(X, trial_ids=tids)
        F_tr = self.bio_.transform(X, trial_ids=tids)
        self.scaler_, self.clipper_, self.reg_ = self._fit_readout(F_tr, Y_arr, self.selected_alpha_)
        self.effective_dim_ = int(F_tr.shape[1])
        return self

    def predict(self, X: np.ndarray, trial_ids: np.ndarray) -> np.ndarray:
        F = self.bio_.transform(X, trial_ids=trial_ids)
        Z = self.clipper_.transform(self.scaler_.transform(F))
        return np.asarray(self.reg_.predict(Z), dtype=np.float64)
