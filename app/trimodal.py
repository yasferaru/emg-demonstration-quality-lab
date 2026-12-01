"""Backend for the Tri-modal tab: synchronized EMG, tactile heatmaps, the matching world-video frame, quality verdict.

Uses ActionSense when ``EMG_DATA_ROOT/actionsense`` is present, otherwise a deterministic synthetic recording.
The quality scorer is fit on the first 60% of the recording's windows (the past) and only windows from the
remaining 40% can be inspected, so the verdict never uses the window it judges.
"""
from __future__ import annotations

import base64
from functools import lru_cache
from typing import Any

import numpy as np

from emgqlab.quality.detectors import DemonstrationQualityScorer
from emgqlab.quality.tactile import inject_tactile_batch

EMG_FS, TAC_FS, WIN_S = 160.0, 6.0, 2.0
N_E, N_T = int(EMG_FS * WIN_S), int(TAC_FS * WIN_S)


def _synthetic(n_windows: int = 60, seed: int = 5) -> dict[str, Any]:
    rng = np.random.default_rng(seed)
    E = rng.normal(0, 3, size=(n_windows, N_E, 16))
    T = 560 + rng.normal(0, 2, size=(n_windows, N_T, 2, 32, 32))
    yy, xx = np.mgrid[:32, :32]
    for i in range(n_windows):
        if i % 3 == 0:  # a grasp: EMG burst then a pressure blob
            E[i, N_E // 3:] *= 6
            cy, cx = rng.integers(8, 24, size=2)
            blob = 120 * np.exp(-((yy - cy) ** 2 + (xx - cx) ** 2) / 18.0)
            T[i, N_T // 2:, 1] += blob
    return {"source": "synthetic_demo_fallback", "label": "Synthetic tri-modal demo", "emg": E,
            "tac_left": T[:, :, 0], "tac_right": T[:, :, 1], "t_end": np.arange(n_windows) * WIN_S,
            "activity": np.array(["synthetic grasp" if i % 3 == 0 else "synthetic idle" for i in range(n_windows)]),
            "frame": [None] * n_windows, "frame_note": "synthetic data: no video"}


def _actionsense() -> dict[str, Any] | None:
    try:
        from emgqlab.experiments import actionsense_trimodal as X

        files = X.eligible_files()
        files = files[files["included"]]
        if not len(files):
            return None
        f = files.iloc[0]
        w = X.make_windows(files.iloc[[0]], max_per_subject=120, hop_s=4.0)
    except Exception:
        return None
    order = np.argsort(w.t_end)
    rec = X._load(f["path"])
    frame_idx = None
    if "world_frame_time_s" in rec:
        ft = rec["world_frame_time_s"]
        frame_idx = [int(np.searchsorted(ft, t, side="right") - 1) for t in w.t_end[order]]
    video = X.actionsense_root() / "eye_world" / f"{f['file'][:19]}_{f['subject']}_eye-tracking-video-world_frame.mp4"
    return {"source": "actionsense", "label": f"ActionSense {f['subject']} ({f['file'][:19]})", "video": str(video) if video.is_file() else None,
            "emg": w.emg[order], "tac_left": w.tac_left[order], "tac_right": w.tac_right[order],
            "t_end": w.t_end[order], "activity": w.activity[order], "frame_index": frame_idx,
            "frame_note": ("frame decoded at the recorded world-camera timestamp" if video.is_file() else
                           "world-camera video not downloaded; showing the frame index from the recorded timestamps")}


@lru_cache(maxsize=2)
def _bundle(force_demo: bool) -> dict[str, Any]:
    b = None if force_demo else _actionsense()
    b = b or _synthetic()
    n = len(b["t_end"])
    n_fit = int(0.6 * n)
    sc = DemonstrationQualityScorer(fs=EMG_FS, mains_freq_hz=60.0, enable_d7=False, enable_l4=False, seed=7)
    sc.fit(b["emg"][:n_fit], T_train_clean=b["tac_right"][:n_fit])
    b["scorer"], b["n_fit"] = sc, n_fit
    return b


DATASETS = ("actionsense", "opentouch", "egotouch")


@lru_cache(maxsize=2)
def _glove_bundle(name: str) -> dict[str, Any] | None:
    """OpenTouch / EgoTouch: 2-s tactile windows (12 frames at 6 Hz) + the video frame at each window end. No EMG."""
    import cv2

    from emgqlab.quality.tactile import GloveAgnosticTactileDetector

    wins, frames, labels = [], [], []
    try:
        if name == "opentouch":
            from emgqlab.data import opentouch as OT

            recs = OT.list_recordings()
            if not recs:
                return None
            valid = OT.valid_mask()
            for ep in OT.iter_episodes(recs[0], with_images=True):
                P = ep["tactile"]["right"]
                for s0 in range(0, len(P) - 59, 60):
                    wins.append(P[s0:s0 + 60:5]); labels.append(f"{ep['episode']} ({(ep['annotation'] or {}).get('object_name', '')})")
                    frames.append(bytes(ep["jpeg"][s0 + 59]))
                if len(wins) >= 120:
                    break
        else:
            from emgqlab.data import egotouch as EG

            eps = EG.list_episodes()
            if not eps:
                return None
            valid = EG.pressure_mask("right")
            for p in eps[:20]:
                ep = EG.load_episode(p)
                P = ep["tactile"]["right"]
                cap = cv2.VideoCapture(ep["video"])
                for s0 in range(0, len(P) - 59, 60):
                    wins.append(P[s0:s0 + 60:5]); labels.append(ep["episode"])
                    cap.set(cv2.CAP_PROP_POS_FRAMES, s0 + 59); ok, im = cap.read()
                    frames.append(cv2.imencode(".jpg", cv2.resize(im, (320, 240)))[1].tobytes() if ok else None)
                cap.release()
                if len(wins) >= 120:
                    break
    except Exception:
        return None
    W = np.array(wins, dtype=np.float64)
    W[:, :, ~valid] = np.nan
    n_fit = int(0.6 * len(W))
    det = GloveAgnosticTactileDetector(seed=7).fit(W[:n_fit], valid)
    return {"W": W, "frames": frames, "labels": labels, "valid": valid, "det": det, "n_fit": n_fit}


def inspect_glove_window(name: str, idx: int = 0, tactile_artifact: str = "none") -> dict[str, Any] | None:
    from emgqlab.quality.tactile import inject_glove_batch

    b = _glove_bundle(name)
    if b is None:
        return None
    eval_idx = np.arange(b["n_fit"], len(b["W"]))
    i = int(eval_idx[int(idx) % len(eval_idx)])
    w = b["W"][i]
    if tactile_artifact != "none":
        art = tactile_artifact if tactile_artifact != "dead_line" or name == "actionsense" else "dead_cluster"
        rail = float(np.nanpercentile(b["W"][: b["n_fit"]], 99.9))   # glove-level rail from the fit windows
        w = inject_glove_batch(w[None], b["valid"], 1.0, artifacts=(art,), severities=("severe",), seed=i, rail=rail).windows[0]
    p = float(b["det"].score(w[None], b["valid"])[0])
    thr = b["det"].threshold_
    verdict = "ACCEPT" if p < thr else ("QUARANTINE" if p >= max(0.9, thr + 0.3) else "REPAIR")
    base = np.nanpercentile(b["W"][: b["n_fit"]], 5, axis=(0, 1))
    heat = np.nan_to_num(np.nanmax(w, axis=0) - base)
    fr = b["frames"][i]
    return {"source": name, "label": f"{name}: {b['labels'][i]}", "window": int(idx) % len(eval_idx), "n_inspectable": int(len(eval_idx)),
            "t_end_s": None, "activity": b["labels"][i], "emg": [], "emg_note": "no EMG sensor in this dataset",
            "tactile_left": [], "tactile_right": np.round(heat, 3).tolist(),
            "frame": {"index": None, "image_jpeg_b64": base64.b64encode(fr).decode() if fr else None},
            "frame_note": "egocentric frame at the end of the window", "verdict": verdict, "quality_score": round(1 - p, 4),
            "failure_mode": "tactile fault suspected" if p >= thr else "none", "components": {"Tactile_glove_agnostic": round(p, 4)},
            "fit_note": "tactile-only verdict: glove-agnostic detector fit on the first 60% of windows (no EMG available)"}


def inspect_window(idx: int = 0, tactile_artifact: str = "none", force_demo: bool = False, dataset: str = "actionsense") -> dict[str, Any]:
    if dataset in ("opentouch", "egotouch") and not force_demo:
        out = inspect_glove_window(dataset, idx, tactile_artifact)
        if out is not None:
            return out
    b = _bundle(bool(force_demo))
    eval_idx = np.arange(b["n_fit"], len(b["t_end"]))
    i = int(eval_idx[int(idx) % len(eval_idx)])
    emg = b["emg"][i]
    tl, tr = b["tac_left"][i], b["tac_right"][i]
    if tactile_artifact != "none":
        tr = inject_tactile_batch(tr[None], corruption_fraction=1.0, artifacts=(tactile_artifact,), severities=("severe",),
                                  seed=i, train_noise=b["scorer"].tac_.noise_).windows[0]
    qa = b["scorer"].assess(emg[None], T_eval=tr[None])
    base_l = np.nanpercentile(b["tac_left"][: b["n_fit"]], 5, axis=(0, 1))
    base_r = np.nanpercentile(b["tac_right"][: b["n_fit"]], 5, axis=(0, 1))
    frame = None
    if b.get("frame_index") is not None:
        frame = {"index": b["frame_index"][i], "image_jpeg_b64": None}
        if b.get("video"):
            import cv2

            cap = cv2.VideoCapture(b["video"]); cap.set(cv2.CAP_PROP_POS_FRAMES, frame["index"]); ok, img = cap.read(); cap.release()
            if ok:
                frame["image_jpeg_b64"] = _jpeg_b64(cv2.resize(img, (320, 240)))
    return {
        "source": b["source"], "label": b["label"], "window": int(idx) % len(eval_idx), "n_inspectable": int(len(eval_idx)),
        "t_end_s": float(b["t_end"][i]), "activity": str(b["activity"][i]),
        "emg": np.round(emg[::2].T, 2).tolist(),  # 16 channels x 160 points (80 Hz display)
        "tactile_left": np.round(np.nan_to_num(np.nanmax(tl, axis=0) - base_l), 1).tolist(),
        "tactile_right": np.round(np.nan_to_num(np.nanmax(tr, axis=0) - base_r), 1).tolist(),
        "frame": frame, "frame_note": b["frame_note"],
        "emg_note": "",
        "verdict": {"ACCEPT": "ACCEPT", "REPAIR_INTERVENE": "REPAIR", "QUARANTINE_REJECT": "QUARANTINE"}[qa.triage_actions[0]],
        "quality_score": round(float(qa.quality_score[0]), 4),
        "failure_mode": qa.dominant_failure_modes[0],
        "components": {k: round(float(v[0]), 4) for k, v in qa.component_scores.items()},
        "fit_note": "scorer fit on the first 60% of windows of this recording; only later windows are inspectable",
    }


def _jpeg_b64(img: np.ndarray) -> str:  # kept for when world video is available locally
    import cv2

    ok, buf = cv2.imencode(".jpg", img)
    return base64.b64encode(buf.tobytes()).decode() if ok else ""
