"""ActionSense tri-modal analysis: EMG + tactile gloves + egocentric timing (Xsens hand motion as video fallback).

Stages (each writes to results/actionsense/):
  sync       per grasp event: EMG burst onset, tactile contact onset, hand-motion onset; pairwise lags
  tactile    controlled tactile-artifact benchmark (3 severities, cross-subject) + natural audit
  touch      EMG -> grip pressure / contact, cross-subject, with lead-time analysis
  curation   episode quality (EMG + tactile + sync) and matched-budget curation on activity recognition

Rules followed: every feature is causal (uses samples with time <= t), everything that is fit (scalers,
thresholds, detectors, models) is fit on training subjects only, evaluation is leave-one-subject-out,
and naive baselines are always reported. Label definitions (contact threshold, pressure baseline) use
only the first ``BASELINE_S`` seconds of each recording, i.e. the past.

Usage: EMG_DATA_ROOT="$HOME/Desktop/emg datasets" python -m emgqlab.experiments.actionsense_trimodal [stage ...]
"""
from __future__ import annotations

import csv
import sys
import time
from dataclasses import dataclass, field
from functools import lru_cache
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from emgqlab.data.actionsense import actionsense_root, load_recording, resample_zoh, subject_of, uniform_grid
from emgqlab.data.timestamp_integrity import analyze_timestamps
from emgqlab.paths import RESULTS_DIR

OUT = RESULTS_DIR / "actionsense"
BASELINE_S = 120.0          # label baselines use only the first 2 minutes of each recording
EMG_FS = 160.0              # uniform grid for EMG windows (Myo logs ~162 Hz)
TAC_FS = 6.0                # tactile frames ~6 Hz
WIN_S = 2.0
SEED = 7
MIN_ACTIVITY_S = 300.0


# =========================================================================== selection & loading
def eligible_files(root: Path | None = None) -> pd.DataFrame:
    """Files with both Myo arms and both tactile gloves (from modality_availability.csv)."""
    root = root or actionsense_root()
    if root is None:
        raise FileNotFoundError("EMG_DATA_ROOT/actionsense not found")
    av = pd.read_csv(root / "modality_availability.csv")
    need = ["myo_left_present", "myo_right_present", "tactile_glove_left_present", "tactile_glove_right_present"]
    for c in need + ["eye_world_video_timestamps_present", "activities_present"]:
        av[c] = av.get(c, False)
        av[c] = av[c].map(lambda v: str(v).strip().lower() == "true")
    ok = av[need].all(axis=1) & av["activities_present"] & (pd.to_numeric(av["myo_right_duration_s"], errors="coerce") > 60)
    sel = av[ok].copy()
    sel["path"] = [str(root / "wearables" / f) for f in sel["file"]]
    sel["has_world_video_timestamps"] = sel["eye_world_video_timestamps_present"].astype(bool)
    # Pre-stated rule: need >= MIN_ACTIVITY_S of labelled activity covered by all four EMG/tactile streams.
    sel["covered_activity_s"] = [covered_activity_seconds(_load(p)) for p in sel["path"]]
    sel["included"] = sel["covered_activity_s"] >= MIN_ACTIVITY_S
    sel["exclusion_reason"] = np.where(sel["included"], "", f"< {MIN_ACTIVITY_S:.0f} s labelled activity covered by EMG + both gloves")
    return sel.reset_index(drop=True)


def covered_activity_seconds(rec: dict[str, Any]) -> float:
    t0 = max(rec[k]["time_s"][0] for k in ("emg_left", "emg_right", "tactile_left", "tactile_right"))
    t1 = min(rec[k]["time_s"][-1] for k in ("emg_left", "emg_right", "tactile_left", "tactile_right"))
    return float(sum(max(0.0, min(s["stop_s"], t1) - max(s["start_s"], t0)) for s in rec["activities"] if s["valid"]))


@lru_cache(maxsize=16)
def _load(path: str) -> dict[str, Any]:
    return load_recording(Path(path))


# =========================================================================== causal signal helpers
def trailing_rms(t_src: np.ndarray, x: np.ndarray, t_query: np.ndarray, win_s: float) -> np.ndarray:
    """RMS of samples with t in (tq - win, tq], per channel. Causal by construction."""
    x = np.asarray(x, dtype=np.float64)
    c = np.vstack([np.zeros((1, x.shape[1])), np.cumsum(x ** 2, axis=0)])
    hi = np.searchsorted(t_src, t_query, side="right")
    lo = np.searchsorted(t_src, t_query - win_s, side="right")
    n = np.maximum(hi - lo, 1)
    return np.sqrt((c[hi] - c[lo]) / n[:, None])


def trailing_mean(t_src, x, t_query, win_s):
    x = np.asarray(x, dtype=np.float64)
    if x.ndim == 1:
        x = x[:, None]
    c = np.vstack([np.zeros((1, x.shape[1])), np.cumsum(np.nan_to_num(x), axis=0)])
    hi = np.searchsorted(t_src, t_query, side="right")
    lo = np.searchsorted(t_src, t_query - win_s, side="right")
    return (c[hi] - c[lo]) / np.maximum(hi - lo, 1)[:, None]


def tactile_pressure(rec: dict[str, Any], side: str = "right") -> tuple[np.ndarray, np.ndarray, float]:
    """Summed pressure above a per-taxel baseline (5th pct of the first BASELINE_S), and a contact threshold.

    Returns (time_s, pressure, threshold). Threshold = median + 6 MAD of the baseline-period pressure
    (floor 1% of the baseline-period 99th pct). Uses only the start of the recording (the past).
    """
    t = rec[f"tactile_{side}"]["time_s"]
    T = rec[f"tactile_{side}"]["data"]
    base_mask = t <= t[0] + BASELINE_S
    b = np.nanpercentile(T[base_mask], 5, axis=0)
    p = np.nansum(np.maximum(T - b, 0.0), axis=(1, 2))
    pb = p[base_mask]
    med = np.median(pb)
    mad = 1.4826 * np.median(np.abs(pb - med))
    thr = med + max(6.0 * mad, 0.01 * np.percentile(pb, 99) + 1.0)
    return t, p, float(thr)


def valid_mask(t: np.ndarray, segments: list[dict[str, Any]]) -> np.ndarray:
    m = np.zeros(len(t), dtype=bool)
    for s in segments:
        if s["valid"]:
            m |= (t >= s["start_s"]) & (t <= s["stop_s"])
    return m


def activity_at(t: np.ndarray, segments: list[dict[str, Any]]) -> np.ndarray:
    out = np.array(["none"] * len(t), dtype=object)
    for s in segments:
        if s["valid"]:
            out[(t >= s["start_s"]) & (t <= s["stop_s"])] = s["label"]
    return out


def emg_envelope_grid(rec, side: str, fs: float = 100.0, tau_s: float = 0.1) -> tuple[np.ndarray, np.ndarray]:
    """Causal envelope: channel-mean |EMG| on a uniform grid (ZOH by timestamp) then a one-pole EMA."""
    e = rec[f"emg_{side}"]
    grid = uniform_grid(e["time_s"][0], e["time_s"][-1], fs)
    x = np.abs(resample_zoh(e["time_s"], e["data"], grid, max_hold_s=0.5)).mean(axis=1)
    x = np.nan_to_num(x)
    a = 1.0 - np.exp(-1.0 / (fs * tau_s))
    y = np.empty_like(x); acc = x[0]
    for i, v in enumerate(x):
        acc += a * (v - acc); y[i] = acc
    return grid, y


# =========================================================================== 1. sync audit
def _onset_before(t, y, t_ref, lo, hi, quiet=(-2.5, -1.5), k=3.0):
    """Last upward threshold crossing of y in [t_ref+lo, t_ref+hi]; threshold from a quiet window before."""
    q = (t >= t_ref + quiet[0]) & (t < t_ref + quiet[1])
    if q.sum() < 3:
        return np.nan
    med = np.median(y[q]); mad = 1.4826 * np.median(np.abs(y[q] - med)) + 1e-9
    thr = med + k * mad
    w = (t >= t_ref + lo) & (t <= t_ref + hi)
    idx = np.flatnonzero(w)
    if len(idx) < 2:
        return np.nan
    above = y[idx] > thr
    ups = np.flatnonzero(~above[:-1] & above[1:]) + 1
    return float(t[idx[ups[-1]]]) if len(ups) else np.nan


def contact_onsets(t, p, thr, segments, min_quiet_s=1.0, refractory_s=2.0):
    above = p > thr
    ok = valid_mask(t, segments)
    out, last = [], -np.inf
    for i in range(1, len(t)):
        if above[i] and not above[i - 1] and ok[i] and t[i] - last >= refractory_s:
            q = (t >= t[i] - min_quiet_s) & (t < t[i])
            if q.any() and not above[q].any():
                out.append(float(t[i])); last = t[i]
    return np.array(out)


def run_sync_audit(files: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame]:
    ev_rows, rec_rows = [], []
    for _, f in files.iterrows():
        rec = _load(f["path"])
        tt, p, thr = tactile_pressure(rec, "right")
        onsets = contact_onsets(tt, p, thr, rec["activities"])
        tg, env = emg_envelope_grid(rec, "right")
        hs = rec.get("hand_speed")
        integ = {}
        for name, key in [("emg_right", "emg_right"), ("tactile_right", "tactile_right"), ("xsens", "hand_speed")]:
            if key in rec:
                a = analyze_timestamps(rec[key]["time_s"], unit="s")
                integ[f"{name}_gap_count"] = a.get("gap_count")
                integ[f"{name}_negative_steps"] = a.get("negative_steps")
                integ[f"{name}_zero_steps"] = a.get("zero_steps")
        for t0 in onsets:
            t_emg = _onset_before(tg, env, t0, -1.5, 0.5)
            t_mot = _onset_before(hs["time_s"], hs["data"][:, 1], t0, -1.5, 0.5) if hs is not None else np.nan
            ev_rows.append({"subject": f["subject"], "file": f["file"], "t_contact_s": t0,
                            "emg_minus_tactile_ms": 1000 * (t_emg - t0), "motion_minus_tactile_ms": 1000 * (t_mot - t0),
                            "emg_minus_motion_ms": 1000 * (t_emg - t_mot),
                            "motion_source": "xsens_right_hand_speed (world video not used)"})
        ev = pd.DataFrame([r for r in ev_rows if r["file"] == f["file"]])
        row = {"subject": f["subject"], "file": f["file"], "n_contact_events": len(onsets),
               "tactile_rate_hz": round((len(tt) - 1) / (tt[-1] - tt[0]), 3),
               "emg_right_rate_hz": round(float(rec["metadata"]["sampling_rate_hz"]["emg_right"]), 3),
               "xsens_rate_hz": round(float(rec["metadata"]["sampling_rate_hz"].get("hand_speed", np.nan)), 3), **integ}
        for col in ("emg_minus_tactile_ms", "motion_minus_tactile_ms", "emg_minus_motion_ms"):
            v = ev[col].dropna().to_numpy() if len(ev) else np.array([])
            row[f"{col}_n"] = len(v)
            row[f"{col}_median"] = float(np.median(v)) if len(v) else np.nan
            row[f"{col}_mad"] = float(1.4826 * np.median(np.abs(v - np.median(v)))) if len(v) else np.nan
        rec_rows.append(row)
    events, recs = pd.DataFrame(ev_rows), pd.DataFrame(rec_rows)
    # robust z across recordings of the per-recording median lag and jitter; flag |z| > 3.5
    flags = np.zeros(len(recs), dtype=bool)
    for col in ("emg_minus_tactile_ms", "motion_minus_tactile_ms"):
        for stat in ("median", "mad"):
            v = recs[f"{col}_{stat}"].to_numpy(dtype=float)
            med = np.nanmedian(v); mad = 1.4826 * np.nanmedian(np.abs(v - med)) + 1e-9
            z = (v - med) / mad
            recs[f"{col}_{stat}_robust_z"] = z
            flags |= np.abs(np.nan_to_num(z)) > 3.5
    recs["flag_abnormal_lag_or_jitter"] = flags
    return events, recs


# =========================================================================== windows
@dataclass
class Windows:
    emg: np.ndarray           # (W, EMG_FS*WIN_S, 16)  left 0-7, right 8-15
    tac_left: np.ndarray      # (W, TAC_FS*WIN_S, 32, 32)
    tac_right: np.ndarray
    t_end: np.ndarray
    subject: np.ndarray
    file: np.ndarray
    activity: np.ndarray
    episode: np.ndarray
    meta: dict = field(default_factory=dict)


def make_windows(files: pd.DataFrame, max_per_subject: int = 400, hop_s: float = 2.0, only_valid: bool = True,
                 seed: int = SEED) -> Windows:
    rng = np.random.default_rng(seed)
    parts = []
    for subj, g in files.groupby("subject"):
        rows = []
        for _, f in g.iterrows():
            rec = _load(f["path"])
            t0 = max(rec[k]["time_s"][0] for k in ("emg_left", "emg_right", "tactile_left", "tactile_right")) + WIN_S
            t1 = min(rec[k]["time_s"][-1] for k in ("emg_left", "emg_right", "tactile_left", "tactile_right"))
            ends = np.arange(t0, t1, hop_s)
            act = activity_at(ends, rec["activities"])
            ep = np.array([f"{f['file']}#{i}" for i in range(len(ends))], dtype=object)
            for i, s in enumerate(sorted([s for s in rec["activities"] if s["valid"]], key=lambda s: s["start_s"])):
                ep[(ends >= s["start_s"]) & (ends <= s["stop_s"])] = f"{f['file']}#ep{i}"
            keep = act != "none" if only_valid else np.ones(len(ends), bool)
            for e, a, epi in zip(ends[keep], act[keep], ep[keep]):
                rows.append((f["path"], f["file"], float(e), a, epi))
        if len(rows) > max_per_subject:
            idx = np.sort(rng.choice(len(rows), size=max_per_subject, replace=False))
            rows = [rows[i] for i in idx]
        parts.append((subj, rows))
    n_e, n_t = int(EMG_FS * WIN_S), int(TAC_FS * WIN_S)
    E, TL, TR, meta = [], [], [], []
    for subj, rows in parts:
        for path, fname, e, a, epi in rows:
            rec = _load(path)
            ge = e - WIN_S + (np.arange(n_e) + 1) / EMG_FS
            gt = e - WIN_S + (np.arange(n_t) + 1) / TAC_FS
            em = np.concatenate([resample_zoh(rec["emg_left"]["time_s"], rec["emg_left"]["data"], ge, 0.5),
                                 resample_zoh(rec["emg_right"]["time_s"], rec["emg_right"]["data"], ge, 0.5)], axis=1)
            if not np.isfinite(em).all():
                continue
            E.append(em)
            TL.append(resample_zoh(rec["tactile_left"]["time_s"], rec["tactile_left"]["data"], gt, 1.0))
            TR.append(resample_zoh(rec["tactile_right"]["time_s"], rec["tactile_right"]["data"], gt, 1.0))
            meta.append((subj, fname, e, a, epi))
    m = np.array(meta, dtype=object)
    return Windows(np.array(E), np.array(TL), np.array(TR), m[:, 2].astype(float), m[:, 0], m[:, 1], m[:, 3], m[:, 4])


def subset(w: Windows, mask: np.ndarray) -> Windows:
    return Windows(w.emg[mask], w.tac_left[mask], w.tac_right[mask], w.t_end[mask], w.subject[mask], w.file[mask],
                   w.activity[mask], w.episode[mask])


def write_csv(df: pd.DataFrame, name: str) -> Path:
    OUT.mkdir(parents=True, exist_ok=True)
    p = OUT / name
    df.to_csv(p, index=False, quoting=csv.QUOTE_MINIMAL)
    return p


# =========================================================================== 2. tactile artifacts
def _auroc_f1(y: np.ndarray, s: np.ndarray, thr: float) -> tuple[float, float]:
    from sklearn.metrics import f1_score, roc_auc_score

    if len(np.unique(y)) < 2:
        return np.nan, np.nan
    return float(roc_auc_score(y, s)), float(f1_score(y, s >= thr))


def run_tactile_benchmark(w: Windows, hand: str = "right") -> tuple[pd.DataFrame, pd.DataFrame]:
    """Leave-one-subject-out. Detectors are fit on training subjects' unmodified windows only."""
    from emgqlab.quality.detectors import DemonstrationQualityScorer
    from emgqlab.quality.tactile import SEVERITIES, TACTILE_ARTIFACTS, TactileIntegrityDetector, inject_tactile_batch

    T = w.tac_right if hand == "right" else w.tac_left
    rows, nat = [], []
    for k, subj in enumerate(sorted(set(w.subject))):
        tr, te = w.subject != subj, w.subject == subj
        det = TactileIntegrityDetector(seed=SEED).fit(T[tr])
        emg_only = DemonstrationQualityScorer(fs=EMG_FS, mains_freq_hz=60.0, enable_d7=False, enable_l4=False, seed=SEED).fit(w.emg[tr])
        fused = DemonstrationQualityScorer(fs=EMG_FS, mains_freq_hz=60.0, enable_d7=False, enable_l4=False, seed=SEED).fit(w.emg[tr], T_train_clean=T[tr])
        for ai, a in enumerate(TACTILE_ARTIFACTS):
            for si, sev in enumerate(SEVERITIES):
                inj = inject_tactile_batch(T[te], corruption_fraction=0.5, artifacts=(a,), severities=(sev,),
                                           seed=SEED + 1000 * k + 10 * ai + si, train_noise=det.noise_)
                y = inj.is_corrupted.astype(int)
                d = det.score_detailed(inj.windows)
                t0 = time.perf_counter(); q_e = emg_only.assess(w.emg[te]); ms_e = (time.perf_counter() - t0) * 1000 / te.sum()
                t0 = time.perf_counter(); q_f = fused.assess(w.emg[te], T_eval=inj.windows); ms_f = (time.perf_counter() - t0) * 1000 / te.sum()
                for name, score, thr, ms in [("Tactile_Integrity", d["prob"], det.threshold_, d["ms_per_window"]),
                                             ("QualityScorer_EMG_only", q_e.anomaly_prob, emg_only.tau_repair_, ms_e),
                                             ("QualityScorer_EMG+Tactile", q_f.anomaly_prob, fused.tau_repair_, ms_f)]:
                    au, f1 = _auroc_f1(y, score, thr)
                    rows.append({"heldout_subject": subj, "hand": hand, "detector": name, "artifact": a, "severity": sev,
                                 "n_windows": int(te.sum()), "n_corrupted": int(y.sum()), "auroc": au, "f1_at_train_threshold": f1,
                                 "ms_per_window": ms, "annotation_source": "controlled_synthetic_gt"})
        # natural audit on the held-out subject's unmodified windows, both hands
        for h, TT in (("right", w.tac_right), ("left", w.tac_left)):
            det_h = det if h == hand else TactileIntegrityDetector(seed=SEED).fit(TT[tr])
            d = det_h.score_detailed(TT[te])
            flagged = d["prob"] >= det_h.threshold_
            modes = pd.Series(d["mode"][flagged]).value_counts()
            nat.append({"subject": subj, "hand": h, "n_windows": int(te.sum()), "flag_rate": float(flagged.mean()),
                        "dominant_mode": modes.index[0] if len(modes) else "none",
                        "mode_counts": "; ".join(f"{m}={c}" for m, c in modes.items()),
                        "annotation_source": "natural_unverified_candidate"})
    df = pd.DataFrame(rows)
    agg = (df.groupby(["hand", "detector", "artifact", "severity"], as_index=False)
             .agg(n_folds=("auroc", "size"), auroc=("auroc", "mean"), f1_at_train_threshold=("f1_at_train_threshold", "mean"),
                  ms_per_window=("ms_per_window", "mean"), n_windows=("n_windows", "sum")))
    agg["heldout_subject"] = "MEAN_LOSO"
    return pd.concat([df, agg], ignore_index=True), pd.DataFrame(nat)


# =========================================================================== 3. EMG -> touch
LEADS_S = (0.0, 0.25, 0.5, 0.75, 1.0, 1.5)


def touch_samples(files: pd.DataFrame, max_per_subject: int = 2500, seed: int = SEED) -> pd.DataFrame:
    """One row per right-hand tactile frame inside a valid activity: causal EMG/motion features + targets."""
    rng = np.random.default_rng(seed)
    out = []
    for _, f in files.iterrows():
        rec = _load(f["path"])
        tt, p, thr = tactile_pressure(rec, "right")
        keep = valid_mask(tt, rec["activities"]) & (tt > tt[0] + BASELINE_S)
        tq = tt[keep]
        feats = {}
        for side in ("left", "right"):
            e = rec[f"emg_{side}"]
            for win in (0.2, 1.0):
                r = trailing_rms(e["time_s"], e["data"], tq, win)
                for c in range(r.shape[1]):
                    feats[f"emg_{side}{c}_rms{int(win * 1000)}"] = np.log1p(r[:, c])
        hs = rec.get("hand_speed")
        if hs is not None:
            for j, side in enumerate(("left", "right")):
                for win in (0.2, 1.0):
                    feats[f"motion_{side}_mean{int(win * 1000)}"] = trailing_mean(hs["time_s"], hs["data"][:, j], tq, win)[:, 0]
        df = pd.DataFrame(feats)
        df["subject"], df["file"], df["t"] = f["subject"], f["file"], tq
        for L in LEADS_S:
            idx = np.searchsorted(tt, tq + L, side="right") - 1
            df[f"pressure_lead{int(L * 1000)}"] = np.log1p(p[idx])
            df[f"contact_lead{int(L * 1000)}"] = (p[idx] > thr).astype(int)
        out.append(df)
    df = pd.concat(out, ignore_index=True)
    parts = []
    for _, g in df.groupby("subject"):
        parts.append(g.iloc[np.sort(rng.choice(len(g), size=min(len(g), max_per_subject), replace=False))])
    return pd.concat(parts, ignore_index=True)


def _fit_clf(X, y):
    from sklearn.linear_model import LogisticRegression
    from sklearn.pipeline import make_pipeline
    from sklearn.preprocessing import StandardScaler

    return make_pipeline(StandardScaler(), LogisticRegression(C=1.0, max_iter=2000, class_weight="balanced")).fit(X, y)


def _seq_models(files: pd.DataFrame, train_subj: list[str], test_subj: str, kind: str, epochs: int = 8):
    """L2 TCN (EMG) or L3 gated fusion (EMG + hand motion) on a 50 Hz causal envelope grid.

    Returns a function (file, query_times) -> (pressure_pred, contact_logit).
    """
    import torch

    from emgqlab.methods.l2_tcn_rnn import CausalEMGTCN
    from emgqlab.methods.l3_emgformer_fusion import CausalEMGFormerFusion

    fs = 50.0
    torch.manual_seed(SEED)

    def seq(path):
        rec = _load(path)
        t0 = max(rec[k]["time_s"][0] for k in ("emg_left", "emg_right", "tactile_right")) + 1.0
        t1 = min(rec[k]["time_s"][-1] for k in ("emg_left", "emg_right", "tactile_right"))
        g = uniform_grid(t0, t1, fs)
        x = np.concatenate([np.log1p(trailing_rms(rec[f"emg_{s}"]["time_s"], rec[f"emg_{s}"]["data"], g, 0.2)) for s in ("left", "right")], axis=1)
        hs = rec.get("hand_speed")
        a = (trailing_mean(hs["time_s"], hs["data"], g, 0.2) if hs is not None else np.full((len(g), 2), np.nan))
        tt, p, thr = tactile_pressure(rec, "right")
        idx = np.clip(np.searchsorted(tt, g, side="right") - 1, 0, None)
        y = np.c_[np.log1p(p[idx]), (p[idx] > thr).astype(float)]
        m = valid_mask(g, rec["activities"]) & (g > tt[0] + BASELINE_S)
        return g, x.astype(np.float32), a.astype(np.float32), y.astype(np.float32), m

    tr_paths = files[files.subject.isin(train_subj)].path.tolist()
    S = {p: seq(p) for p in files[files.subject.isin(train_subj + [test_subj])].path}
    if kind == "L2":
        net = CausalEMGTCN(n_channels=16, out_dim=2, hidden_channels=32, dropout=0.1)
        net.fit_normalizer([torch.from_numpy(S[p][1]) for p in tr_paths])
        fwd = lambda x, a: net.forward_frames(x)  # noqa: E731
    else:
        net = CausalEMGFormerFusion(emg_channels=16, aux_dim=2, out_dim=2, use_stft=False, d_model=32, n_layers=1)
        net.fit_normalizers([torch.from_numpy(S[p][1]) for p in tr_paths], [torch.from_numpy(np.nan_to_num(S[p][2])) for p in tr_paths])
        fwd = lambda x, a: net.forward_frames(x, a)  # noqa: E731
    # target scaling from training subjects only
    ytr = np.concatenate([S[p][3][S[p][4], 0] for p in tr_paths])
    mu, sd = float(ytr.mean()), float(ytr.std() + 1e-6)
    pos = np.concatenate([S[p][3][S[p][4], 1] for p in tr_paths]).mean()
    opt = torch.optim.AdamW(net.parameters(), lr=2e-3, weight_decay=1e-2)
    bce = torch.nn.BCEWithLogitsLoss(pos_weight=torch.tensor((1 - pos) / max(pos, 1e-3)), reduction="none")
    L = 500
    rng = np.random.default_rng(SEED)
    for _ in range(epochs):
        net.train()
        for p in rng.permutation(tr_paths):
            g, x, a, y, m = S[p]
            for s0 in rng.permutation(np.arange(0, max(1, len(g) - L), L))[:40]:
                xs = torch.from_numpy(x[s0:s0 + L][None]); as_ = torch.from_numpy(a[s0:s0 + L][None])
                ys = torch.from_numpy(y[s0:s0 + L][None]); ms = torch.from_numpy(m[s0:s0 + L][None].astype(np.float32))
                if ms.sum() < 10:
                    continue
                o = fwd(xs, as_)
                loss = (((o[..., 0] - (ys[..., 0] - mu) / sd) ** 2) * ms).sum() / ms.sum() + (bce(o[..., 1], ys[..., 1]) * ms).sum() / ms.sum()
                opt.zero_grad(); loss.backward(); torch.nn.utils.clip_grad_norm_(net.parameters(), 1.0); opt.step()
    net.eval()

    def predict(path, tq):
        # Chunked causal inference: each 500-frame chunk sees the 500 frames before it (as in training);
        # running attention over a whole recording at once is quadratic in length.
        g, x, a, _, _ = S[path]
        o = np.empty((len(g), 2), dtype=np.float32)
        with torch.no_grad():
            for s0 in range(0, len(g), L):
                c0 = max(0, s0 - L)
                out = fwd(torch.from_numpy(x[None, c0:s0 + L]), torch.from_numpy(a[None, c0:s0 + L]))[0].numpy()
                o[s0:s0 + L] = out[s0 - c0:]
        idx = np.clip(np.searchsorted(g, tq, side="right") - 1, 0, None)
        return o[idx, 0] * sd + mu, o[idx, 1]

    return predict


def run_emg_to_touch(files: pd.DataFrame, df: pd.DataFrame, seq_epochs: int = 8) -> tuple[pd.DataFrame, pd.DataFrame]:
    from sklearn.metrics import f1_score, mean_absolute_error, roc_auc_score

    from emgqlab.methods.d5_regressors import fit_eval_d5_regressor

    emg_cols = [c for c in df.columns if c.startswith("emg_")]
    mot_cols = [c for c in df.columns if c.startswith("motion_")]
    subjects = sorted(df.subject.unique())
    rows, curve = [], []
    for subj in subjects:
        tr, te = df.subject != subj, df.subject == subj
        ytr_p, yte_p = df.loc[tr, "pressure_lead0"].to_numpy(), df.loc[te, "pressure_lead0"].to_numpy()
        ytr_c, yte_c = df.loc[tr, "contact_lead0"].to_numpy(), df.loc[te, "contact_lead0"].to_numpy()
        if len(np.unique(ytr_c)) < 2:
            rows.append({"heldout_subject": subj, "model": "SKIPPED_single_class_training", "n_eval": int(te.sum())})
            continue
        res = {}
        # naive baselines (training subjects only)
        res["Naive_train_mean"] = (np.full(te.sum(), ytr_p.mean()), np.full(te.sum(), ytr_c.mean()))
        res["Naive_train_median"] = (np.full(te.sum(), np.median(ytr_p)), np.full(te.sum(), ytr_c.mean()))
        groups = df.loc[tr, "subject"].to_numpy()
        for name, cols in (("D5_ridge_logistic_EMG", emg_cols), ("D5_ridge_logistic_MotionOnly", mot_cols)):
            if not cols:
                continue
            Xtr, Xte = df.loc[tr, cols].to_numpy(), df.loc[te, cols].to_numpy()
            from emgqlab.methods.d5_regressors import ConditionedD5Regressor
            reg = ConditionedD5Regressor(model_name="ridge_inner_cv", seed=SEED).fit(Xtr, ytr_p, groups=groups)
            res[name] = (reg.predict(Xte), _fit_clf(Xtr, ytr_c).predict_proba(Xte)[:, 1])
        for kind in ("L2", "L3"):
            pred = _seq_models(files, [s for s in subjects if s != subj], subj, kind, epochs=seq_epochs)
            pp, pc = np.empty(te.sum()), np.empty(te.sum())
            sub = df.loc[te]
            for fname, g in sub.groupby("file"):
                path = files.loc[files.file == fname, "path"].iloc[0]
                a, b = pred(path, g["t"].to_numpy())
                pos = np.flatnonzero((sub["file"] == fname).to_numpy())
                pp[pos], pc[pos] = a, b
            res[{"L2": "L2_CausalTCN_EMG", "L3": "L3_GatedFusion_EMG+Motion"}[kind]] = (pp, pc)
        for name, (pp, pc) in res.items():
            thr = 0.5 if pc.min() >= 0 and pc.max() <= 1 else 0.0
            au = roc_auc_score(yte_c, pc) if len(np.unique(yte_c)) == 2 and np.ptp(pc) > 0 else 0.5
            rows.append({"heldout_subject": subj, "model": name, "n_eval": int(te.sum()), "contact_rate": float(yte_c.mean()),
                         "pressure_mae_log1p": float(mean_absolute_error(yte_p, pp)), "contact_auroc": float(au),
                         "contact_f1": float(f1_score(yte_c, pc >= thr)) if np.ptp(pc) > 0 else float(f1_score(yte_c, np.full_like(yte_c, int(ytr_c.mean() >= 0.5))))})
        # lead-time curve: features at t, contact at t + L
        for L in LEADS_S:
            y_tr, y_te = df.loc[tr, f"contact_lead{int(L * 1000)}"].to_numpy(), df.loc[te, f"contact_lead{int(L * 1000)}"].to_numpy()
            # "TactileNow" is a reference, not a competitor: it reads the current tactile pressure, so it shows
            # how much of a future-contact AUROC is explained by contact simply persisting.
            for name, cols in (("EMG", emg_cols), ("MotionOnly", mot_cols), ("TactileNow_reference", ["pressure_lead0"])):
                if not cols or len(np.unique(y_te)) < 2 or len(np.unique(y_tr)) < 2:
                    continue
                pr = _fit_clf(df.loc[tr, cols].to_numpy(), y_tr).predict_proba(df.loc[te, cols].to_numpy())[:, 1]
                curve.append({"heldout_subject": subj, "features": name, "lead_ms": int(L * 1000), "contact_auroc": float(roc_auc_score(y_te, pr))})
    rows_df, curve_df = pd.DataFrame(rows), pd.DataFrame(curve)
    mean_rows = rows_df.groupby("model", as_index=False)[["pressure_mae_log1p", "contact_auroc", "contact_f1"]].mean()
    mean_rows["heldout_subject"] = "MEAN_LOSO"
    mean_curve = curve_df.groupby(["features", "lead_ms"], as_index=False)["contact_auroc"].mean()
    mean_curve["heldout_subject"] = "MEAN_LOSO"
    return pd.concat([rows_df, mean_rows], ignore_index=True), pd.concat([curve_df, mean_curve], ignore_index=True)


def contact_lead_events(files: pd.DataFrame, df: pd.DataFrame) -> pd.DataFrame:
    """Per contact onset: how long before tactile contact does the EMG (or motion) classifier fire?

    Classifier (lead 0) and its threshold come from training subjects: threshold = probability exceeded by
    only 10% of training non-contact samples. Detection = start of the last continuous run above threshold
    that reaches the onset, looked for in [-2 s, onset]. Tactile frames are ~6 Hz, so onsets are only known
    to about +/-83 ms.
    """
    emg_cols = [c for c in df.columns if c.startswith("emg_")]
    mot_cols = [c for c in df.columns if c.startswith("motion_")]
    rows = []
    for subj in sorted(df.subject.unique()):
        tr = df.subject != subj
        models = {}
        for name, cols in (("EMG", emg_cols), ("MotionOnly", mot_cols)):
            if cols:
                clf = _fit_clf(df.loc[tr, cols].to_numpy(), df.loc[tr, "contact_lead0"].to_numpy())
                neg = df.loc[tr & (df.contact_lead0 == 0), cols].to_numpy()
                models[name] = (clf, cols, float(np.quantile(clf.predict_proba(neg)[:, 1], 0.90)))
        for _, f in files[files.subject == subj].iterrows():
            rec = _load(f["path"])
            tt, p, thr = tactile_pressure(rec, "right")
            on = contact_onsets(tt, p, thr, rec["activities"])
            on = on[on > tt[0] + BASELINE_S]
            for t0 in on:
                g = t0 + np.arange(-2.0, 0.0001, 0.02)
                feat = {}
                for side in ("left", "right"):
                    e = rec[f"emg_{side}"]
                    for win in (0.2, 1.0):
                        r = trailing_rms(e["time_s"], e["data"], g, win)
                        for c in range(r.shape[1]):
                            feat[f"emg_{side}{c}_rms{int(win * 1000)}"] = np.log1p(r[:, c])
                hs = rec.get("hand_speed")
                if hs is not None:
                    for j, side in enumerate(("left", "right")):
                        for win in (0.2, 1.0):
                            feat[f"motion_{side}_mean{int(win * 1000)}"] = trailing_mean(hs["time_s"], hs["data"][:, j], g, win)[:, 0]
                F = pd.DataFrame(feat)
                row = {"subject": subj, "file": f["file"], "t_contact_s": t0}
                for name, (clf, cols, th) in models.items():
                    pr = clf.predict_proba(F[cols].to_numpy())[:, 1]
                    above = pr >= th
                    if not above[-1]:
                        row[f"{name}_lead_ms"] = np.nan
                    else:
                        k = len(above) - 1
                        while k > 0 and above[k - 1]:
                            k -= 1
                        row[f"{name}_lead_ms"] = 1000.0 * (t0 - g[k])
                rows.append(row)
    return pd.DataFrame(rows)


# =========================================================================== 4. episode quality + curation
def _window_features(emg: np.ndarray, tl: np.ndarray, tr: np.ndarray) -> np.ndarray:
    """Per-window features used for activity recognition: per-channel MAV, RMS, WL (EMG) + tactile summaries."""
    mav = np.mean(np.abs(emg), axis=1); rms = np.sqrt(np.mean(emg ** 2, axis=1)); wl = np.mean(np.abs(np.diff(emg, axis=1)), axis=1)
    tac = []
    for T in (tl, tr):
        s = np.nansum(T, axis=(2, 3))
        tac += [np.nanmean(s, axis=1), np.nanstd(s, axis=1)]
    return np.nan_to_num(np.column_stack([np.log1p(mav), np.log1p(rms), np.log1p(wl)] + [np.log1p(np.abs(x)) for x in tac]))


def run_curation(w: Windows, sync_events: pd.DataFrame, budgets=(0.10, 0.25, 0.50, 0.75, 1.0), n_random: int = 5,
                 corrupt_fraction: float = 0.40) -> tuple[pd.DataFrame, pd.DataFrame]:
    from sklearn.linear_model import LogisticRegression
    from sklearn.metrics import f1_score
    from sklearn.pipeline import make_pipeline
    from sklearn.preprocessing import StandardScaler

    from emgqlab.curation.selection import select_quality_plus_diversity
    from emgqlab.quality.detectors import DemonstrationQualityScorer
    from emgqlab.quality.injector import inject_artifact_batch
    from emgqlab.quality.tactile import inject_tactile_batch

    # activities seen in every subject (cross-subject recognition needs shared classes)
    common = set.intersection(*[set(w.activity[w.subject == s]) for s in set(w.subject)])
    w = subset(w, np.isin(w.activity, sorted(common)))
    F_all = _window_features(w.emg, w.tac_left, w.tac_right)
    # sync score per recording: 1 if not flagged, else 0.5; per event lag z within recording
    rows, qrows = [], []
    for k, subj in enumerate(sorted(set(w.subject))):
        tr, te = w.subject != subj, w.subject == subj
        eps = np.array(sorted(set(w.episode[tr])))
        rng = np.random.default_rng(SEED + k)
        bad = set(rng.choice(eps, size=int(round(corrupt_fraction * len(eps))), replace=False))
        for regime in ("clean_pool", "corrupted_pool_40pct"):
            emg, tl, trr = w.emg.copy(), w.tac_left.copy(), w.tac_right.copy()
            if regime != "clean_pool":
                idx = np.flatnonzero(tr & np.isin(w.episode, list(bad)))
                stds = np.std(w.emg[tr & ~np.isin(w.episode, list(bad))], axis=(0, 1)) + 1e-6
                emg[idx[::2]] = inject_artifact_batch(w.emg[idx[::2]], fs=EMG_FS, corruption_fraction=1.0, seed=SEED + k,
                                                      train_channel_stds=stds, mains_freq_hz=60.0).corrupted_emg
                trr[idx[1::2]] = inject_tactile_batch(w.tac_right[idx[1::2]], corruption_fraction=1.0, seed=SEED + k).windows
            # Quality models fit on the training pool as the pipeline would see it (possibly corrupted):
            # EMG quality from the EMG-only scorer, tactile quality from the tactile detector.
            from emgqlab.quality.tactile import TactileIntegrityDetector

            sc = DemonstrationQualityScorer(fs=EMG_FS, mains_freq_hz=60.0, enable_d7=False, enable_l4=False, seed=SEED).fit(emg[tr])
            emg_q = sc.assess(emg[tr]).quality_score
            tac_q = 1.0 - TactileIntegrityDetector(seed=SEED).fit(trr[tr]).score(trr[tr])
            ep_tr = w.episode[tr]
            ep_list = np.array(sorted(set(ep_tr)))
            Fx = _window_features(emg, tl, trr)
            ep_feat = np.array([Fx[tr][ep_tr == e].mean(axis=0) for e in ep_list])
            sync_ok = {}
            if len(sync_events):
                for fname, g in sync_events.groupby("file"):
                    v = g["emg_minus_tactile_ms"].dropna()
                    sync_ok[fname] = float(np.mean(np.abs((v - v.median()) / (1.4826 * (v - v.median()).abs().median() + 1e-9)) <= 3.5)) if len(v) >= 3 else 1.0
            ep_file = np.array([e.split("#")[0] for e in ep_list])
            ep_q = np.array([np.mean([emg_q[ep_tr == e].mean(), tac_q[ep_tr == e].mean(), sync_ok.get(fe, 1.0)])
                             for e, fe in zip(ep_list, ep_file)])
            for e, q, fe in zip(ep_list, ep_q, ep_file):
                qrows.append({"heldout_subject": subj, "pool_regime": regime, "episode": e, "file": fe,
                              "episode_quality": float(q), "injected_corruption": bool(e in bad and regime != "clean_pool")})
            yte = w.activity[te]
            Xte = F_all[te]

            def evaluate(sel_eps):
                m = np.isin(ep_tr, sel_eps)
                ytr = w.activity[tr][m]
                if len(set(ytr)) < 2:
                    return np.nan, 0.0
                clf = make_pipeline(StandardScaler(), LogisticRegression(C=0.5, max_iter=3000)).fit(Fx[tr][m], ytr)
                return float(f1_score(yte, clf.predict(Xte), average="macro")), float(len(set(ytr)) / len(common))

            for b in budgets:
                kk = max(1, int(round(b * len(ep_list))))
                strategies = {"Quality_TopK": ep_list[np.argsort(-ep_q, kind="mergesort")[:kk]],
                              "Quality_Plus_Diversity": ep_list[select_quality_plus_diversity(ep_q, ep_feat, kk)]}
                for name, sel in strategies.items():
                    f1, cov = evaluate(sel)
                    rows.append({"heldout_subject": subj, "pool_regime": regime, "budget_fraction": b, "strategy": name,
                                 "macro_f1": f1, "class_coverage": cov, "clean_share": float(np.mean([e not in bad or regime == "clean_pool" for e in sel]))})
                r_f1, r_cov, r_clean = [], [], []
                for s in range(n_random):
                    sel = np.random.default_rng(1000 + s).choice(ep_list, size=kk, replace=False)
                    f1, cov = evaluate(sel)
                    r_f1.append(f1); r_cov.append(cov); r_clean.append(np.mean([e not in bad or regime == "clean_pool" for e in sel]))
                rows.append({"heldout_subject": subj, "pool_regime": regime, "budget_fraction": b, "strategy": "Random_Uniform",
                             "macro_f1": float(np.nanmean(r_f1)), "class_coverage": float(np.mean(r_cov)), "clean_share": float(np.mean(r_clean))})
    df = pd.DataFrame(rows)
    agg = df.groupby(["pool_regime", "budget_fraction", "strategy"], as_index=False)[["macro_f1", "class_coverage", "clean_share"]].mean()
    agg["heldout_subject"] = "MEAN_LOSO"
    return pd.concat([df, agg], ignore_index=True), pd.DataFrame(qrows)


# =========================================================================== CLI
def main(stages: list[str]) -> None:
    allf = eligible_files()
    write_csv(allf.drop(columns=["path"]), "eligible_files.csv")
    files = allf[allf["included"]].reset_index(drop=True)
    print(allf[["subject", "file", "covered_activity_s", "included"]].to_string(index=False), flush=True)
    stages = stages or ["sync", "tactile", "touch", "curation"]
    t0 = time.time()
    sync_ev = pd.DataFrame()
    if "sync" in stages or "curation" in stages:
        sync_ev, sync_rec = run_sync_audit(files)
        write_csv(sync_ev, "sync_events.csv"); write_csv(sync_rec, "sync_audit.csv")
        print(f"[sync] {len(sync_ev)} events, {int(sync_rec.flag_abnormal_lag_or_jitter.sum())} flagged recordings ({time.time() - t0:.0f}s)", flush=True)
    if "tactile" in stages or "curation" in stages:
        w = make_windows(files)
        print(f"[windows] {len(w.t_end)} windows over {len(set(w.subject))} subjects", flush=True)
    if "tactile" in stages:
        bench, nat = run_tactile_benchmark(w)
        write_csv(bench, "tactile_artifact_benchmark.csv"); write_csv(nat, "tactile_natural_audit.csv")
        print(f"[tactile] done ({time.time() - t0:.0f}s)", flush=True)
    if "touch" in stages:
        df = touch_samples(files)
        res, curve = run_emg_to_touch(files, df)
        write_csv(res, "emg_to_touch.csv"); write_csv(curve, "emg_lead_curve.csv")
        write_csv(contact_lead_events(files, df), "contact_lead_events.csv")
        print(f"[touch] done ({time.time() - t0:.0f}s)", flush=True)
    if "curation" in stages:
        cur, q = run_curation(w, sync_ev)
        write_csv(cur, "curation.csv"); write_csv(q, "episode_quality.csv")
        print(f"[curation] done ({time.time() - t0:.0f}s)", flush=True)


if __name__ == "__main__":
    main(sys.argv[1:])
