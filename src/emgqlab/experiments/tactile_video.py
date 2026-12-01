"""Tactile + egocentric video across three gloves: ActionSense (EMG), OpenTouch and EgoTouch (no EMG).

Stages (outputs in results/generalization/):
  tables     per-frame canonical tables (cached in $EMG_DATA_ROOT/_cache, never in the repo)
  schema     modality-availability table and canonical-region summary
  crossglove tactile fault detection trained on one glove, tested on the others (zero-shot and recalibrated)
  sync       video/pose motion onset vs tactile contact onset per episode
  misses     contact / pressure from video+pose only vs tactile history only vs both, with failure slices
  fusion     gated fusion (EMG as gated auxiliary) vs early concatenation; EMG truly absent on OpenTouch/EgoTouch
  curation   episode quality + matched-budget curation on a shared contact task, mixed-dataset training

Held-out units: ActionSense subject (leave-one-out), OpenTouch environment (leave-one-out; the release has no
participant IDs), EgoTouch split.json (train+val -> test_seen; test_unseen is not in the released Workbench folder).
Everything that is fit uses training units only; features use samples up to the prediction time.
"""
from __future__ import annotations

import pickle
import sys
import time
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from emgqlab.paths import EMG_DATA_ROOT, RESULTS_DIR

OUT = RESULTS_DIR / "generalization"
GRID_HZ = 10.0
SEED = 11
DATASETS = ("ActionSense", "OpenTouch", "EgoTouch")


def cache_dir() -> Path:
    if EMG_DATA_ROOT is None:
        raise FileNotFoundError("EMG_DATA_ROOT is not set")
    p = EMG_DATA_ROOT / "_cache"
    p.mkdir(exist_ok=True)
    return p


def write_csv(df: pd.DataFrame, name: str) -> Path:
    OUT.mkdir(parents=True, exist_ok=True)
    df.to_csv(OUT / name, index=False)
    return OUT / name


# =========================================================================== canonical tactile
REGIONS = ("palm", "thumb", "index", "middle", "ring", "little")


PRESSURE_MODE = {"OpenTouch": "abs_dev_from_median", "EgoTouch": "above_p5"}


def canonical(native: np.ndarray, baseline: np.ndarray, masks: dict[str, np.ndarray] | None,
              mode: str = "above_p5", pressure_mask: np.ndarray | None = None) -> dict[str, np.ndarray]:
    """Per-taxel pressure relative to a training baseline, summed over the glove and canonical regions.

    above_p5: max(x - baseline, 0) with baseline = per-taxel 5th percentile (EgoTouch processed grid).
    abs_dev_from_median: |x - baseline| with baseline = per-taxel median (OpenTouch; chosen because it separated the
    annotated onset..post windows best of the candidates on training environments, though only weakly, AUROC 0.526).
    """
    X = np.asarray(native, float)
    P = np.abs(X - baseline[None]) if mode == "abs_dev_from_median" else np.maximum(X - baseline[None], 0.0)
    if pressure_mask is not None:
        P = np.where(pressure_mask[None], P, np.nan)
    out = {"total": np.nansum(P, axis=(1, 2))}
    for r in REGIONS:
        for part in ("", "_tip", "_proximal"):
            name = r + part
            if r == "palm" and part:
                continue
            m = masks.get(name) if masks else None
            out[name] = np.nansum(P[:, m], axis=1) if m is not None and m.any() else np.full(len(P), np.nan)
    return out


def pose_features(pose: np.ndarray, t: np.ndarray) -> dict[str, np.ndarray]:
    """Wrist speed and grip aperture (mean fingertip-to-palm distance) from a (N, 21, 3) hand pose; causal differences."""
    pose = np.asarray(pose, float)
    wrist = pose[:, 0]
    palm = pose[:, [0, 5, 9, 13, 17]].mean(axis=1)
    tips = pose[:, [4, 8, 12, 16, 20]]
    ap = np.linalg.norm(tips - palm[:, None], axis=-1).mean(axis=1)
    dt = np.diff(t, prepend=np.nan)
    sp = np.r_[np.nan, np.linalg.norm(np.diff(wrist, axis=0), axis=1)] / dt
    aps = np.r_[np.nan, np.diff(ap)] / dt
    return {"wrist_speed": sp, "aperture": ap, "aperture_speed": aps}


# =========================================================================== per-dataset frame tables
def _actionsense_frames() -> pd.DataFrame:
    from emgqlab.experiments import actionsense_trimodal as X

    files = X.eligible_files()
    files = files[files["included"]]
    rows = []
    for _, f in files.iterrows():
        rec = X._load(f["path"])
        tt, p, thr = X.tactile_pressure(rec, "right")          # per-recording first-120 s baseline (continuous recordings)
        segs = [s for s in rec["activities"] if s["valid"]]
        for i, s in enumerate(segs):
            m = (tt >= s["start_s"]) & (tt <= s["stop_s"])
            if m.sum() < 12:
                continue
            t = tt[m]
            df = pd.DataFrame({"t": t - t[0], "total": p[m], "contact": (p[m] > thr).astype(int)})
            for r in REGIONS:
                df[r] = np.nan
            hs = rec["hand_speed"]
            df["wrist_speed"] = X.trailing_mean(hs["time_s"], hs["data"][:, 1], t, 0.1)[:, 0]
            df["aperture"] = np.nan; df["aperture_speed"] = np.nan; df["video_motion"] = np.nan
            for side in ("left", "right"):
                e = rec[f"emg_{side}"]
                r_ = X.trailing_rms(e["time_s"], e["data"], t, 0.2)
                for c in range(8):
                    df[f"emg_{side}{c}"] = np.log1p(r_[:, c])
            df["dataset"], df["episode"], df["group"] = "ActionSense", f"{f['file'][:19]}#{i}", f["subject"]
            df["label"] = s["label"]; df["occluded"] = 0
            rows.append(df)
    return pd.concat(rows, ignore_index=True)


def _opentouch_frames() -> pd.DataFrame:
    from emgqlab.data import opentouch as OT

    masks = OT.region_masks()
    recs = OT.list_recordings()
    # per-taxel baseline: 5th percentile over training-environment frames is fold-dependent; we store raw native
    # pressure summaries per region at the 5th percentile of *each recording's own first frames* is not possible
    # (clips start mid-grasp), so baselines are fit per fold later from the native-percentile cache below.
    rows, natives = [], {}
    for path in recs:
        for ep in OT.iter_episodes(path, with_images=True):
            P = ep["tactile"]["right"]
            vm = OT.video_motion(ep["jpeg"])
            pf = pose_features(ep["pose"]["right"], ep["time_s"])
            df = pd.DataFrame({"t": ep["time_s"], "video_motion": vm, **pf})
            df["dataset"], df["episode"], df["group"] = "OpenTouch", ep["episode"], ep["group"]
            a = ep["annotation"] or {}
            df["label"] = a.get("grip_type", ""); df["object"] = a.get("object_name", "")
            df["ann_onset_idx"] = a.get("onset_idx", np.nan); df["ann_post_idx"] = a.get("post_idx", np.nan)
            df["occluded"] = int(bool(ep["flags"]["hand_out_of_frame"]) or bool(ep["flags"]["low_light"]))
            df["frame"] = np.arange(len(df))
            natives[ep["episode"]] = P.astype(np.float32)
            rows.append(df)
    return pd.concat(rows, ignore_index=True), natives, masks


def _egotouch_frames() -> pd.DataFrame:
    from emgqlab.data import egotouch as EG

    masks = EG.region_masks("right")
    rows, natives = [], {}
    for p in EG.list_episodes():
        ep = EG.load_episode(p)
        if ep["group"] == "unlisted":
            continue
        vm = EG.video_motion(ep["video"])
        n = min(len(vm), ep["n_frames"])
        pf = pose_features(ep["pose"]["right"][:n], ep["time_s"][:n])
        df = pd.DataFrame({"t": ep["time_s"][:n], "video_motion": vm[:n], **pf})
        df["dataset"], df["episode"] = "EgoTouch", ep["episode"]
        df["group"] = "test_seen" if ep["group"] == "test_seen" else "train"
        df["label"] = ep["task"]; df["object"] = ep["task"]
        df["occluded"] = np.isnan(ep["pose"]["right"][:n]).any(axis=(1, 2)).astype(int)   # WiLoR found no right hand
        df["ann_contact"] = ep["contact_annotation"]["right"]
        df["frame"] = np.arange(n)
        natives[ep["episode"]] = ep["tactile"]["right"][:n].astype(np.float32)
        rows.append(df)
    return pd.concat(rows, ignore_index=True), natives, masks


def build_tables(force: bool = False) -> dict[str, Any]:
    p = cache_dir() / "tactile_video_tables.pkl"
    if p.is_file() and not force:
        return pickle.loads(p.read_bytes())
    t0 = time.time()
    a = _actionsense_frames()
    print(f"[tables] ActionSense {len(a)} frames ({time.time() - t0:.0f}s)", flush=True)
    o, on, om = _opentouch_frames()
    print(f"[tables] OpenTouch {len(o)} frames ({time.time() - t0:.0f}s)", flush=True)
    e, en, em = _egotouch_frames()
    print(f"[tables] EgoTouch {len(e)} frames ({time.time() - t0:.0f}s)", flush=True)
    out = {"ActionSense": a, "OpenTouch": o, "EgoTouch": e, "natives": {"OpenTouch": on, "EgoTouch": en},
           "masks": {"OpenTouch": om, "EgoTouch": em}}
    p.write_bytes(pickle.dumps(out, protocol=4))
    return out


# =========================================================================== baselines, canonical columns, contact
def runtime_masks(ds: str) -> tuple[dict[str, np.ndarray], np.ndarray]:
    if ds == "OpenTouch":
        from emgqlab.data import opentouch as OT

        return OT.region_masks(), OT.valid_mask()
    from emgqlab.data import egotouch as EG

    return EG.region_masks("right"), EG.pressure_mask("right")


def train_units(ds: str, df: pd.DataFrame, held_out: str | None = None) -> np.ndarray:
    if ds == "EgoTouch":
        return (df["group"] == "train").to_numpy()
    return (df["group"] != held_out).to_numpy() if held_out is not None else np.ones(len(df), bool)


def add_canonical(tab: dict[str, Any], ds: str, train_mask_episodes: set[str]) -> pd.DataFrame:
    """Fill total/region pressure and contact for a native-map dataset using a baseline fit on training episodes."""
    df = tab[ds].copy()
    nat = tab["natives"][ds]
    masks, pmask = runtime_masks(ds)
    mode = PRESSURE_MODE[ds]
    train_stack = np.concatenate([nat[e][::5] for e in train_mask_episodes if e in nat])
    base = np.nanmedian(train_stack, axis=0) if mode == "abs_dev_from_median" else np.nanpercentile(train_stack, 5, axis=0)
    cols = {k: np.empty(len(df)) for k in ["total"] + [r + s for r in REGIONS for s in ("", "_tip", "_proximal") if not (r == "palm" and s)]}
    pos = 0
    for e, g in df.groupby("episode", sort=False):
        c = canonical(nat[e][: len(g)], base, masks, mode, pmask)
        idx = g.index.to_numpy()
        for k in cols:
            cols[k][idx] = c[k]
        pos += len(g)
    for k, v in cols.items():
        df[k] = v
    # threshold from the training episodes' totals (computed from their native maps with the same baseline)
    tr = np.concatenate([canonical(nat[e][::5], base, None, mode, pmask)["total"] for e in train_mask_episodes if e in nat])
    low = tr[tr <= np.median(tr)]
    thr = np.median(low) + 6 * 1.4826 * np.median(np.abs(low - np.median(low))) + 0.02 * np.percentile(tr, 99)
    df["contact"] = (df["total"] > thr).astype(int)
    df.attrs["contact_threshold"] = float(thr)
    return df


def oof_canonical(tab: dict[str, Any]) -> dict[str, pd.DataFrame]:
    """Canonical pressure/contact for every frame, with baselines/thresholds fit only on that frame's training units."""
    out = {"ActionSense": tab["ActionSense"].copy()}
    o = tab["OpenTouch"]
    parts = []
    for env in sorted(o.group.unique()):
        train_eps = set(o.loc[o.group != env, "episode"])
        full = add_canonical({**tab, "OpenTouch": o[o.group == env].reset_index(drop=True)}, "OpenTouch", train_eps)
        parts.append(full)
    out["OpenTouch"] = pd.concat(parts, ignore_index=True)
    e = tab["EgoTouch"]
    out["EgoTouch"] = add_canonical(tab, "EgoTouch", set(e.loc[e.group == "train", "episode"]))
    return out


def folds(ds: str, df: pd.DataFrame) -> list[tuple[str, np.ndarray, np.ndarray]]:
    """(name, train_mask, test_mask) per held-out unit."""
    if ds == "EgoTouch":
        return [("test_seen", (df.group == "train").to_numpy(), (df.group == "test_seen").to_numpy())]
    return [(g, (df.group != g).to_numpy(), (df.group == g).to_numpy()) for g in sorted(df.group.unique())]


def trailing(df: pd.DataFrame, col: str, win: float, lag: float = 0.0, how: str = "mean") -> np.ndarray:
    """Per-episode trailing statistic of ``col`` over (t - lag - win, t - lag]; NaN if no samples. Causal."""
    out = np.full(len(df), np.nan)
    for _, g in df.groupby("episode", sort=False):
        t = g.t.to_numpy(); x = g[col].to_numpy(dtype=float); idx = g.index.to_numpy()
        c = np.r_[0, np.cumsum(np.nan_to_num(x))]; n = np.r_[0, np.cumsum(np.isfinite(x))]
        hi = np.searchsorted(t, t - lag, side="right"); lo = np.searchsorted(t, t - lag - win, side="right")
        cnt = n[hi] - n[lo]
        if how == "mean":
            val = np.where(cnt > 0, (c[hi] - c[lo]) / np.maximum(cnt, 1), np.nan)
        else:  # last value at or before t - lag
            val = np.where(hi > 0, x[np.clip(hi - 1, 0, None)], np.nan)
        out[idx] = val
    return out


# =========================================================================== schema / availability
def run_schema(can: dict[str, pd.DataFrame]) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    rows = []
    facts = {
        "ActionSense": dict(emg="Myo 2x8 ch", tactile_native="32x32 per hand (thread matrix)", hands="both (right used)",
                            regions="no (layout undocumented)", tip_proximal="no", video="world-camera timestamps only (video not downloaded)",
                            pose_or_motion="Xsens hand-segment speed", labels="activity start/stop", heldout_unit="subject (leave-one-out)"),
        "OpenTouch": dict(emg="none", tactile_native="16x16 right hand (FPC), 169 used", hands="right",
                          regions="yes (vendor 2D layout)", tip_proximal="yes", video="egocentric RGB 480x640",
                          pose_or_motion="21-joint hand pose (source not stated)", labels="object, action, grip type, onset/peak/post",
                          heldout_unit="environment (leave-one-out; no participant IDs)"),
        "EgoTouch": dict(emg="none", tactile_native="21x21 per hand (processed), 217 cells; raw 16x16", hands="both (right used)",
                         regions="yes (hand template)", tip_proximal="yes", video="chest + 2 wrist RGB 640x480 (Workbench only)",
                         pose_or_motion="WiLoR vision hand pose; Vive wrist trackers", labels="task, per-episode contact flags",
                         heldout_unit="split.json train+val -> test_seen"),
    }
    for ds, df in can.items():
        dt = df.groupby("episode").t.apply(lambda s: np.median(np.diff(s.to_numpy())) if len(s) > 1 else np.nan).median()
        rows.append({"dataset": ds, **facts[ds], "tactile_rate_hz": round(1 / dt, 2), "episodes": df.episode.nunique(),
                     "frames": len(df), "heldout_units": df.group.nunique(), "contact_frame_rate": round(float(df.contact.mean()), 4)})
    avail = pd.DataFrame(rows)
    reg = []
    for ds in ("OpenTouch", "EgoTouch"):
        df = can[ds]; c = df[df.contact == 1]
        for r in REGIONS:
            for part in ("", "_tip", "_proximal"):
                if r == "palm" and part:
                    continue
                share = (c[r + part] > 0.1 * c["total"]).mean()
                reg.append({"dataset": ds, "region": r + part, "share_of_contact_frames_active": round(float(share), 4)})
    # OpenTouch: agreement of our contact rule with the annotated onset..post window
    o = can["OpenTouch"]
    m = o.ann_onset_idx.notna() & o.ann_post_idx.notna()
    inside = ((o.frame >= o.ann_onset_idx) & (o.frame <= o.ann_post_idx))[m].astype(int)
    from sklearn.metrics import f1_score
    agree = pd.DataFrame([{"dataset": "OpenTouch", "frames": int(m.sum()), "annotated_contact_rate": round(float(inside.mean()), 4),
                           "rule_contact_rate": round(float(o.contact[m].mean()), 4),
                           "frame_agreement": round(float((inside == o.contact[m]).mean()), 4), "f1_vs_annotation": round(float(f1_score(inside, o.contact[m])), 4)}])
    e = can["EgoTouch"]; ep = e.groupby("episode").agg(ann=("ann_contact", "first"), any_contact=("contact", "max"))
    ep = ep[ep.ann.notna()]
    agree = pd.concat([agree, pd.DataFrame([{"dataset": "EgoTouch", "episodes_flagged_contact": int(ep.ann.astype(bool).sum()),
                                             "episodes": len(ep), "rule_any_contact_in_flagged": round(float(ep[ep.ann.astype(bool)].any_contact.mean()), 4),
                                             "rule_any_contact_in_unflagged": round(float(ep[~ep.ann.astype(bool)].any_contact.mean()), 4)}])])
    return avail, pd.DataFrame(reg), agree


# =========================================================================== cross-glove tactile quality
def glove_windows(tab: dict[str, Any], ds: str, units: set[str], n_max: int = 600, seed: int = SEED) -> tuple[np.ndarray, np.ndarray]:
    """(W, 12, R, C) 2-s windows sampled at ~6 Hz from native maps of episodes in ``units``; and the valid mask."""
    rng = np.random.default_rng(seed)
    if ds == "ActionSense":
        from emgqlab.experiments import actionsense_trimodal as X

        files = X.eligible_files(); files = files[files.included & files.subject.isin(units)]
        w = X.make_windows(files, max_per_subject=n_max // max(1, len(units)) + 1)
        T = w.tac_right
        return T[rng.permutation(len(T))[:n_max]], np.ones((32, 32), bool)
    nat = tab["natives"][ds]
    df = tab[ds]
    eps = sorted(set(df.loc[df.group.isin(units), "episode"]))
    wins = []
    for _ in range(10):                       # up to 10 passes, one random window per episode per pass
        for e in rng.permutation(eps):
            P = nat[e]
            if len(P) < 60:
                continue
            s0 = int(rng.integers(0, len(P) - 59))
            wins.append(P[s0:s0 + 60:5])
            if len(wins) >= n_max:
                break
        if len(wins) >= n_max:
            break
    valid = runtime_masks(ds)[1]
    W = np.array(wins, dtype=np.float64)
    W[:, :, ~valid] = np.nan
    return W, valid


CROSS_SPLITS = {"ActionSense": ({"S00", "S02", "S03"}, {"S04", "S05"}),
                "OpenTouch": (None, {"office", "sports"}), "EgoTouch": ({"train"}, {"test_seen"})}


def run_crossglove(tab: dict[str, Any]) -> pd.DataFrame:
    from sklearn.metrics import roc_auc_score

    from emgqlab.quality.tactile import GLOVE_ARTIFACTS, SEVERITIES, GloveAgnosticTactileDetector, inject_glove_batch

    data = {}
    for ds in DATASETS:
        tr_u, te_u = CROSS_SPLITS[ds]
        if tr_u is None:
            tr_u = set(tab[ds].group.unique()) - te_u
        Ttr, v = glove_windows(tab, ds, tr_u, seed=SEED)
        Tte, _ = glove_windows(tab, ds, te_u, n_max=300, seed=SEED + 1)
        data[ds] = (Ttr, Tte, v)
        print(f"[crossglove] {ds}: train {Ttr.shape}, test {Tte.shape}", flush=True)
    rows = []
    for src in DATASETS:
        det = GloveAgnosticTactileDetector(seed=SEED).fit(data[src][0], data[src][2])
        for tgt in DATASETS:
            Ttr_t, Tte_t, vt = data[tgt]
            for mode in ("zero_shot", "rescaled_40", "retrained_40_target_only") if src != tgt else ("in_glove",):
                d = det
                if mode == "rescaled_40":
                    d = GloveAgnosticTactileDetector(seed=SEED).fit(data[src][0], data[src][2]).rescale(Ttr_t[:40], vt)
                elif mode == "retrained_40_target_only":
                    d = GloveAgnosticTactileDetector(seed=SEED).fit(data[src][0], data[src][2]).recalibrate(Ttr_t[:40], vt)
                for ai, a in enumerate(GLOVE_ARTIFACTS):
                    for si, sev in enumerate(SEVERITIES):
                        inj = inject_glove_batch(Tte_t, vt, 0.5, artifacts=(a,), severities=(sev,), seed=SEED + 100 * ai + si)
                        sc = d.score(inj.windows, vt)
                        rows.append({"train_glove": src, "test_glove": tgt, "mode": mode, "artifact": a, "severity": sev,
                                     "n_windows": len(sc), "auroc": float(roc_auc_score(inj.is_corrupted, sc))})
    return pd.DataFrame(rows)


# =========================================================================== sync: motion onset vs tactile contact onset
def _episode_onsets(g: pd.DataFrame, quiet_s: float = 0.3) -> list[float]:
    t, c = g.t.to_numpy(), g.contact.to_numpy()
    out = []
    for k in range(1, len(t)):
        if c[k] and not c[k - 1]:
            q = ((t >= t[k] - quiet_s) & (t < t[k])) | ((np.arange(len(t)) >= k - 2) & (np.arange(len(t)) < k))  # >=2 frames at low rates
            if q.sum() >= 2 and not c[q].any():
                out.append(float(t[k]))
    return out


def _motion_onset(t, y, t_ref, lo=-1.5, hi=0.5, k=3.0):
    """Last upward crossing of y in [t_ref+lo, t_ref+hi]; threshold = median + k MAD of y before t_ref - 0.5 s."""
    q = (t < t_ref - 0.5) & np.isfinite(y)
    if q.sum() < 5:
        return np.nan
    med = np.median(y[q]); thr = med + k * 1.4826 * np.median(np.abs(y[q] - med)) + 1e-9
    w = np.flatnonzero((t >= t_ref + lo) & (t <= t_ref + hi) & np.isfinite(y))
    if len(w) < 2:
        return np.nan
    above = y[w] > thr
    ups = np.flatnonzero(~above[:-1] & above[1:]) + 1
    return float(t[w[ups[-1]]]) if len(ups) else np.nan


def run_sync(can: dict[str, pd.DataFrame]) -> tuple[pd.DataFrame, pd.DataFrame]:
    ev = []
    for ds, df in can.items():
        for e, g in df.groupby("episode", sort=False):
            t = g.t.to_numpy()
            for t0 in _episode_onsets(g):
                row = {"dataset": ds, "episode": e, "group": g.group.iloc[0], "t_contact_s": t0}
                for name, col in (("video", "video_motion"), ("pose", "wrist_speed")):
                    on = _motion_onset(t, g[col].to_numpy(dtype=float), t0) if g[col].notna().any() else np.nan
                    row[f"{name}_minus_tactile_ms"] = 1000 * (on - t0)
                ev.append(row)
    ev = pd.DataFrame(ev)
    rng = np.random.default_rng(SEED)
    summ = []
    for (ds, col), v in [((ds, col), ev.loc[ev.dataset == ds, col].dropna()) for ds in DATASETS for col in ("video_minus_tactile_ms", "pose_minus_tactile_ms")]:
        if len(v) == 0:
            continue
        boots = [np.median(rng.choice(v.to_numpy(), len(v))) for _ in range(2000)]
        med = float(v.median()); mad = float(1.4826 * np.median(np.abs(v - med)))
        summ.append({"dataset": ds, "lag": col, "n_events": int(ev.dataset.eq(ds).sum()), "n_with_onset": len(v), "median_ms": med,
                     "ci95_low_ms": float(np.percentile(boots, 2.5)), "ci95_high_ms": float(np.percentile(boots, 97.5)),
                     "q25_ms": float(v.quantile(0.25)), "q75_ms": float(v.quantile(0.75)), "mad_ms": mad,
                     "ci_excludes_zero": bool(np.percentile(boots, 2.5) > 0 or np.percentile(boots, 97.5) < 0)})
    summ = pd.DataFrame(summ)
    # flag episodes whose lag is far from their dataset's distribution (robust z > 3.5)
    ev["flag_abnormal_lag"] = False
    for (ds, col) in [(d, c) for d in DATASETS for c in ("video_minus_tactile_ms", "pose_minus_tactile_ms")]:
        m = (ev.dataset == ds) & ev[col].notna()
        if m.sum() < 5:
            continue
        v = ev.loc[m, col]; med = v.median(); mad = 1.4826 * (v - med).abs().median() + 1e-9
        ev.loc[m, "flag_abnormal_lag"] |= ((v - med).abs() / mad > 3.5)
    return ev, summ


# =========================================================================== what video misses
VIDEO_COLS = ("vm_05", "vm_15", "ws_05", "ws_15", "ap_last", "ap_d05", "aps_05")
TACT_COLS = ("tot_lag05", "tot_mean_lag", "contact_lag05")


def misses_features(df: pd.DataFrame, step_s: float = 1 / 3) -> pd.DataFrame:
    df = df.reset_index(drop=True).copy()
    df["vm_05"] = trailing(df, "video_motion", 0.5); df["vm_15"] = trailing(df, "video_motion", 1.5)
    df["ws_05"] = trailing(df, "wrist_speed", 0.5); df["ws_15"] = trailing(df, "wrist_speed", 1.5)
    df["ap_last"] = trailing(df, "aperture", 0.0, how="last")
    df["ap_d05"] = df["ap_last"] - trailing(df, "aperture", 0.0, lag=0.5, how="last")
    df["aps_05"] = trailing(df, "aperture_speed", 0.5)
    df["log_total"] = np.log1p(df["total"])
    df["tot_lag05"] = trailing(df, "log_total", 0.0, lag=0.5, how="last")
    df["tot_mean_lag"] = trailing(df, "log_total", 1.0, lag=0.5)
    df["contact_lag05"] = trailing(df, "contact", 0.0, lag=0.5, how="last")
    keep = (df.t >= 1.5) & ((df.t / step_s) % 1 < (1 / 30) / step_s * 1.01)   # ~3 Hz subsample, after 1.5 s of history
    return df[keep].reset_index(drop=True)


def run_misses(can: dict[str, pd.DataFrame]) -> pd.DataFrame:
    from sklearn.ensemble import HistGradientBoostingClassifier, HistGradientBoostingRegressor
    from sklearn.metrics import mean_absolute_error, roc_auc_score

    rows = []
    for ds in ("OpenTouch", "EgoTouch"):
        df = misses_features(can[ds])
        print(f"[misses] {ds}: {len(df)} samples", flush=True)
        for fold, tr, te in folds(ds, df):
            if te.sum() < 30 or df.contact[te].nunique() < 2:
                continue
            Dtr, Dte = df[tr], df[te]
            preds = {"Naive_prior": (np.full(te.sum(), Dtr.contact.mean()), np.full(te.sum(), Dtr.log_total.median()))}
            for name, cols in (("VideoPose_only", VIDEO_COLS), ("TactileHistory_only", TACT_COLS), ("VideoPose+TactileHistory", VIDEO_COLS + TACT_COLS)):
                clf = HistGradientBoostingClassifier(max_iter=200, learning_rate=0.08, random_state=SEED).fit(Dtr[list(cols)], Dtr.contact)
                reg = HistGradientBoostingRegressor(max_iter=200, learning_rate=0.08, random_state=SEED).fit(Dtr[list(cols)], Dtr.log_total)
                preds[name] = (clf.predict_proba(Dte[list(cols)])[:, 1], reg.predict(Dte[list(cols)]))
            # slices defined from training data
            ws_lo, vm_lo = np.nanpercentile(Dtr.ws_05, 25), np.nanpercentile(Dtr.vm_05, 50)
            static = ((Dte.ws_05 < ws_lo) | Dte.ws_05.isna()) & ((Dte.vm_05 < vm_lo) | Dte.vm_05.isna())
            hi_force = Dte.log_total > np.nanpercentile(Dtr.log_total[Dtr.contact == 1], 75) if (Dtr.contact == 1).any() else Dte.contact == 1
            slices = {"all": np.ones(len(Dte), bool), "static_low_motion": static.to_numpy(),
                      "occluded_or_hand_not_detected": (Dte.occluded == 1).to_numpy()}
            for name, (pc, pp) in preds.items():
                y = Dte.contact.to_numpy()
                for sl, m in slices.items():
                    if m.sum() < 20 or len(np.unique(y[m])) < 2:
                        continue
                    au = roc_auc_score(y[m], pc[m]) if np.ptp(pc[m]) > 0 else 0.5
                    rows.append({"dataset": ds, "fold": fold, "model": name, "slice": sl, "metric": "contact_auroc", "value": float(au), "n": int(m.sum())})
                rows.append({"dataset": ds, "fold": fold, "model": name, "slice": "all", "metric": "log_pressure_mae",
                             "value": float(mean_absolute_error(Dte.log_total, pp)), "n": int(te.sum())})
                # static high-force holds: share detected as contact (prob >= training contact rate)
                hold = (static & hi_force & (Dte.contact == 1)).to_numpy()
                if hold.sum() >= 10:
                    rows.append({"dataset": ds, "fold": fold, "model": name, "slice": "static_high_force_hold", "metric": "recall_at_prior",
                                 "value": float(np.mean(pc[hold] >= Dtr.contact.mean())), "n": int(hold.sum())})
                # light vs firm grasps of the same object: can predicted pressure rank firm above light?
                obj_au = []
                c1 = Dte[Dte.contact == 1]
                for ob, g in c1.groupby("object"):
                    if not isinstance(ob, str) or not ob or len(g) < 20:
                        continue
                    firm = (g.log_total >= g.log_total.median()).to_numpy()
                    if firm.all() or (~firm).all():
                        continue
                    pv = pp[np.flatnonzero(Dte.index.isin(g.index))]   # Dte positions, same order as g
                    obj_au.append(roc_auc_score(firm, pv) if np.ptp(pv) > 0 else 0.5)
                if obj_au:
                    rows.append({"dataset": ds, "fold": fold, "model": name, "slice": "light_vs_firm_same_object", "metric": "pressure_rank_auroc",
                                 "value": float(np.mean(obj_au)), "n": len(obj_au)})
    r = pd.DataFrame(rows)
    agg = r.groupby(["dataset", "model", "slice", "metric"], as_index=False).agg(value=("value", "mean"), n=("n", "sum"), n_folds=("fold", "nunique"))
    agg["fold"] = "MEAN_OVER_FOLDS"
    return pd.concat([r, agg], ignore_index=True)


# =========================================================================== fusion with EMG truly absent
def _seq_frames(df: pd.DataFrame, stats: dict[str, float], lead_steps: int = 5) -> list[dict[str, np.ndarray]]:
    seqs = []
    emg_cols = [c for c in df.columns if c.startswith("emg_")]
    for e, g in df.groupby("episode", sort=False):
        t = g.t.to_numpy()
        grid = np.arange(t[0], t[-1], 1 / GRID_HZ)
        if len(grid) < lead_steps + 5:
            continue
        idx = np.clip(np.searchsorted(t, grid, side="right") - 1, 0, None)
        tot = np.log1p(g.total.to_numpy()[idx] / stats["total_p95"])
        mot = np.nan_to_num(g.wrist_speed.to_numpy(dtype=float)[idx] / stats["motion_p95"])
        x = np.c_[tot, mot].astype(np.float32)
        emg = g[emg_cols].to_numpy(dtype=float)[idx].astype(np.float32) if emg_cols and g[emg_cols].notna().all().all() else None
        c = g.contact.to_numpy()[idx].astype(np.float32)
        y = np.r_[c[lead_steps:], np.full(lead_steps, np.nan)].astype(np.float32)
        seqs.append({"episode": e, "group": g.group.iloc[0], "x": x, "emg": emg, "y": y, "now": c})
    return seqs


def _scale_stats(df: pd.DataFrame) -> dict[str, float]:
    return {"total_p95": float(np.nanpercentile(df.total, 95) + 1e-9), "motion_p95": float(np.nanpercentile(df.wrist_speed, 95) + 1e-9)}


def _train_seq(kind: str, seqs: list[dict], epochs: int = 12):
    import torch

    from emgqlab.methods.l2_tcn_rnn import CausalEMGTCN
    from emgqlab.methods.l3_emgformer_fusion import CausalEMGFormerFusion

    torch.manual_seed(SEED)
    if kind == "L3_GatedFusion":
        net = CausalEMGFormerFusion(emg_channels=2, aux_dim=16, out_dim=1, use_stft=False, d_model=32, n_layers=1, modality_dropout_p=0.3)
        net.fit_normalizers([torch.from_numpy(s["x"]) for s in seqs], [torch.from_numpy(s["emg"]) for s in seqs])
        fwd = lambda x, e: net.forward_frames(x, e)  # noqa: E731
    else:  # early concatenation: one causal TCN over [tactile, motion, EMG]; missing EMG -> zeros
        net = CausalEMGTCN(n_channels=18, out_dim=1, hidden_channels=32, dropout=0.1)
        net.fit_normalizer([torch.from_numpy(np.c_[s["x"], s["emg"]]) for s in seqs])
        fwd = lambda x, e: net.forward_frames(torch.cat([x, e if e is not None else torch.zeros(x.shape[0], x.shape[1], 16)], -1))  # noqa: E731
    pos = np.nanmean(np.concatenate([s["y"] for s in seqs]))
    bce = torch.nn.BCEWithLogitsLoss(pos_weight=torch.tensor((1 - pos) / max(pos, 1e-3)), reduction="none")
    opt = torch.optim.AdamW(net.parameters(), lr=2e-3, weight_decay=1e-2)
    rng = np.random.default_rng(SEED)
    for _ in range(epochs):
        net.train()
        for k in rng.permutation(len(seqs)):
            s = seqs[k]
            for s0 in range(0, len(s["y"]), 300):
                y = torch.from_numpy(s["y"][s0:s0 + 300][None]); m = torch.isfinite(y)
                if m.sum() < 5:
                    continue
                o = fwd(torch.from_numpy(s["x"][s0:s0 + 300][None]), torch.from_numpy(s["emg"][s0:s0 + 300][None]))[..., 0]
                loss = (bce(o, torch.nan_to_num(y)) * m).sum() / m.sum()
                opt.zero_grad(); loss.backward(); torch.nn.utils.clip_grad_norm_(net.parameters(), 1.0); opt.step()
    net.eval()

    def predict(s, use_emg: bool = True):
        e = torch.from_numpy(s["emg"][None]) if (use_emg and s["emg"] is not None) else None
        with torch.no_grad():
            return fwd(torch.from_numpy(s["x"][None]), e)[0, :, 0].numpy()
    return predict


def run_fusion(can: dict[str, pd.DataFrame], epochs: int = 12) -> pd.DataFrame:
    from sklearn.metrics import roc_auc_score

    def score(seqs, pred, use_emg):
        y = np.concatenate([s["y"] for s in seqs]); p = np.concatenate([pred(s, use_emg) for s in seqs])
        m = np.isfinite(y)
        return float(roc_auc_score(y[m], p[m])) if len(np.unique(y[m])) == 2 else np.nan

    def persistence(seqs):
        y = np.concatenate([s["y"] for s in seqs]); p = np.concatenate([s["now"] for s in seqs]); m = np.isfinite(y)
        return float(roc_auc_score(y[m], p[m]))

    a = can["ActionSense"]
    rows = []
    for subj in sorted(a.group.unique()):
        tr = a[a.group != subj]; st = _scale_stats(tr)
        S_tr, S_te = _seq_frames(tr, st), _seq_frames(a[a.group == subj], st)
        for kind in ("L3_GatedFusion", "EarlyConcat_TCN"):
            pred = _train_seq(kind, S_tr, epochs)
            rows.append({"eval_dataset": "ActionSense", "heldout": subj, "model": kind, "emg": "present", "contact_auroc_t_plus_500ms": score(S_te, pred, True)})
            rows.append({"eval_dataset": "ActionSense", "heldout": subj, "model": kind, "emg": "removed (simulated)", "contact_auroc_t_plus_500ms": score(S_te, pred, False)})
        rows.append({"eval_dataset": "ActionSense", "heldout": subj, "model": "Persistence (contact now)", "emg": "n/a", "contact_auroc_t_plus_500ms": persistence(S_te)})
        print(f"[fusion] ActionSense held-out {subj} done", flush=True)
    # one model per kind on all ActionSense subjects, then datasets where EMG does not exist
    st_a = _scale_stats(a)
    S_all = _seq_frames(a, st_a)
    preds = {k: _train_seq(k, S_all, epochs) for k in ("L3_GatedFusion", "EarlyConcat_TCN")}
    for ds in ("OpenTouch", "EgoTouch"):
        d = can[ds]
        # Input scaling uses unlabeled statistics of training units only: EgoTouch train split; for OpenTouch,
        # each held-out environment is scaled with the other environments' statistics.
        if ds == "EgoTouch":
            S = _seq_frames(d[d.group == "test_seen"], _scale_stats(d[d.group == "train"]))
        else:
            S = [s for env in sorted(d.group.unique()) for s in _seq_frames(d[d.group == env], _scale_stats(d[d.group != env]))]
        for kind, pred in preds.items():
            rows.append({"eval_dataset": ds, "heldout": "test_seen" if ds == "EgoTouch" else "all (zero-shot dataset)", "model": kind,
                         "emg": "absent (no sensor)", "contact_auroc_t_plus_500ms": score(S, pred, False)})
        rows.append({"eval_dataset": ds, "heldout": "test_seen" if ds == "EgoTouch" else "all", "model": "Persistence (contact now)", "emg": "n/a",
                     "contact_auroc_t_plus_500ms": persistence(S)})
    r = pd.DataFrame(rows)
    m = r[r.eval_dataset == "ActionSense"].groupby(["model", "emg"], as_index=False)["contact_auroc_t_plus_500ms"].mean()
    m["eval_dataset"] = "ActionSense"; m["heldout"] = "MEAN_LOSO"
    return pd.concat([r, m], ignore_index=True)


# =========================================================================== cross-dataset curation
SHARED_COLS = ("ws_05", "ws_15", "vm_05", "vm_15", "ap_last", "ap_d05", "aps_05")
FAULTS = ("stuck_saturated", "dropout_freeze", "dead_cluster")


def _episode_windows(tab, can, ds: str) -> dict[str, list[np.ndarray]]:
    """Up to 3 native 2-s tactile windows (12 frames) per episode, for quality scoring."""
    out: dict[str, list[np.ndarray]] = {}
    if ds == "ActionSense":
        from emgqlab.experiments import actionsense_trimodal as X

        files = X.eligible_files(); files = files[files.included]
        w = X.make_windows(files, max_per_subject=10_000, hop_s=2.0)
        for k in range(len(w.t_end)):
            fname, epn = w.episode[k].split("#")
            if not epn.startswith("ep"):
                continue
            key = f"{fname[:19]}#{int(epn[2:])}"
            if len(out.setdefault(key, [])) < 3:
                out[key].append(w.tac_right[k])
        return out
    for e, P in tab["natives"][ds].items():
        if len(P) >= 60:
            out[e] = [P[s0:s0 + 60:5].astype(np.float64) for s0 in np.linspace(0, len(P) - 60, 3).astype(int)]
    return out


def run_curation(tab, can, sync_ev: pd.DataFrame, budgets=(0.10, 0.25, 0.50, 1.0), n_random: int = 5) -> tuple[pd.DataFrame, pd.DataFrame]:
    from sklearn.ensemble import HistGradientBoostingClassifier
    from sklearn.metrics import roc_auc_score

    from emgqlab.curation.selection import select_quality_plus_diversity
    from emgqlab.quality.tactile import GloveAgnosticTactileDetector, inject_glove_batch

    feats, ep_tabs, win, det, valid = {}, {}, {}, {}, {}
    for ds in DATASETS:
        df = misses_features(can[ds])
        tr_u, te_u = CROSS_SPLITS[ds]
        if tr_u is None:
            tr_u = set(df.group.unique()) - te_u
        df["split"] = np.where(df.group.isin(te_u), "test", np.where(df.group.isin(tr_u), "train", "other"))
        sc = {c: float(np.nanpercentile(np.abs(df.loc[df.split == "train", c]), 95) + 1e-9) for c in SHARED_COLS if df[c].notna().any()}
        for c in SHARED_COLS:
            df[c] = df[c] / sc[c] if c in sc else np.nan
        feats[ds] = df
        win[ds] = _episode_windows(tab, can, ds)
        some = next(iter(win[ds].values()))[0]
        valid[ds] = np.isfinite(some[0])
        train_w = [w for e, ws in win[ds].items() if e in set(df.loc[df.split == "train", "episode"]) for w in ws]
        det[ds] = GloveAgnosticTactileDetector(seed=SEED).fit(np.array(train_w[:600]), valid[ds])
        print(f"[curation] {ds}: {df.episode.nunique()} episodes, {len(train_w)} train windows", flush=True)
    flagged = set(sync_ev.loc[sync_ev.flag_abnormal_lag, "episode"]) if len(sync_ev) else set()
    rows, qrows = [], []
    scenarios = [("mix_all", DATASETS)] + [(f"heldout_{d}", tuple(x for x in DATASETS if x != d)) for d in DATASETS]
    for regime in ("clean_pool", "corrupted_pool_40pct"):
        rng = np.random.default_rng(SEED + (regime != "clean_pool"))
        pool = {}
        for ds in DATASETS:
            df = feats[ds]
            tr = df[df.split == "train"].copy()
            eps = sorted(tr.episode.unique())
            bad = set(rng.choice(eps, size=int(round(0.4 * len(eps))), replace=False)) if regime != "clean_pool" else set()
            q = {}
            for e in eps:
                g = tr.index[tr.episode == e]
                fault = FAULTS[int(rng.integers(3))] if e in bad else None
                if fault == "stuck_saturated":
                    tr.loc[g, "contact"] = 1
                elif fault == "dropout_freeze":
                    mid = g[len(g) // 2]; tr.loc[g[g >= mid], "contact"] = tr.loc[mid, "contact"]
                elif fault == "dead_cluster":
                    tr.loc[g, "contact"] = 0
                if fault and ds != "ActionSense":
                    tr.loc[g[len(g) // 2:], ["vm_05", "vm_15"]] = 0.0        # frozen video in the second half
                ws = win[ds].get(e, [])
                if ws:
                    W = np.array(ws)
                    if fault:
                        W = inject_glove_batch(W, valid[ds], 1.0, artifacts=(fault,), severities=("severe",), seed=SEED).windows
                    tq = float(1 - det[ds].score(W, valid[ds]).mean())
                else:
                    tq = np.nan
                vid = float(1 - np.mean(tr.loc[g, "vm_05"] == 0)) if ds != "ActionSense" else np.nan
                syn = 0.0 if e in flagged else 1.0
                parts = [x for x in (tq, vid, syn) if np.isfinite(x)]
                q[e] = float(np.mean(parts))
                qrows.append({"regime": regime, "dataset": ds, "episode": e, "tactile_quality": tq, "video_integrity": vid,
                              "sync_ok": syn, "episode_quality": q[e], "injected_fault": fault or "none"})
            pool[ds] = (tr, q)
        for scen, train_ds in scenarios:
            P = pd.concat([pool[d][0] for d in train_ds], ignore_index=True)
            Q = {e: v for d in train_ds for e, v in pool[d][1].items()}
            ep_list = np.array(sorted(Q)); qv = np.array([Q[e] for e in ep_list])
            ep_feat = P.groupby("episode")[list(SHARED_COLS)].mean().reindex(ep_list).fillna(0).to_numpy()
            tests = [d for d in DATASETS if scen == "mix_all" or scen == f"heldout_{d}"]

            def evaluate(sel):
                Dtr = P[P.episode.isin(set(sel))]
                if Dtr.contact.nunique() < 2:
                    return {d: np.nan for d in tests}
                clf = HistGradientBoostingClassifier(max_iter=150, learning_rate=0.08, random_state=SEED).fit(Dtr[list(SHARED_COLS)], Dtr.contact)
                res = {}
                for d in tests:
                    T = feats[d][feats[d].split == "test"]
                    res[d] = float(roc_auc_score(T.contact, clf.predict_proba(T[list(SHARED_COLS)])[:, 1])) if T.contact.nunique() == 2 else np.nan
                return res

            for b in budgets:
                k = max(2, int(round(b * len(ep_list))))
                strat = {"Quality_TopK": ep_list[np.argsort(-qv, kind="mergesort")[:k]],
                         "Quality_Plus_Diversity": ep_list[select_quality_plus_diversity(qv, ep_feat, k)]}
                for name, sel in strat.items():
                    for d, au in evaluate(sel).items():
                        rows.append({"regime": regime, "scenario": scen, "test_dataset": d, "budget_fraction": b, "strategy": name, "contact_auroc": au})
                rr = [evaluate(np.random.default_rng(500 + s).choice(ep_list, size=k, replace=False)) for s in range(n_random)]
                for d in tests:
                    rows.append({"regime": regime, "scenario": scen, "test_dataset": d, "budget_fraction": b, "strategy": "Random_Uniform",
                                 "contact_auroc": float(np.nanmean([r[d] for r in rr]))})
            print(f"[curation] {regime} {scen} done", flush=True)
    return pd.DataFrame(rows), pd.DataFrame(qrows)


def main(stages: list[str]) -> None:
    tab = build_tables(force="rebuild" in stages)
    stages = [s for s in stages if s != "rebuild"] or ["schema", "crossglove", "sync", "misses", "fusion", "curation"]
    can = oof_canonical(tab)
    for ds in DATASETS:
        print(ds, len(can[ds]), "frames", can[ds]["episode"].nunique(), "episodes", flush=True)
    t0 = time.time()
    if "schema" in stages:
        avail, reg, agree = run_schema(can)
        write_csv(avail, "modality_availability.csv"); write_csv(reg, "canonical_region_activity.csv"); write_csv(agree, "contact_rule_validation.csv")
        print(f"[schema] done ({time.time() - t0:.0f}s)", flush=True)
    if "crossglove" in stages:
        write_csv(run_crossglove(tab), "crossglove_tactile_auroc.csv"); print(f"[crossglove] done ({time.time() - t0:.0f}s)", flush=True)
    sync_ev = pd.DataFrame()
    if "sync" in stages or "curation" in stages:
        sync_ev, sync_sum = run_sync(can)
        write_csv(sync_ev, "sync_events.csv"); write_csv(sync_sum, "sync_summary.csv"); print(f"[sync] done ({time.time() - t0:.0f}s)", flush=True)
    if "misses" in stages:
        write_csv(run_misses(can), "video_vs_touch.csv"); print(f"[misses] done ({time.time() - t0:.0f}s)", flush=True)
    if "fusion" in stages:
        write_csv(run_fusion(can), "missing_emg_fusion.csv"); print(f"[fusion] done ({time.time() - t0:.0f}s)", flush=True)
    if "curation" in stages:
        cur, q = run_curation(tab, can, sync_ev)
        write_csv(cur, "curation.csv"); write_csv(q, "episode_quality.csv"); print(f"[curation] done ({time.time() - t0:.0f}s)", flush=True)


if __name__ == "__main__":
    main(sys.argv[1:])
