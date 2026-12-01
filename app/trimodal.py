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


def inspect_window(idx: int = 0, tactile_artifact: str = "none", force_demo: bool = False) -> dict[str, Any]:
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
