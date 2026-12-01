"""EgoTouch reader: chest/wrist RGB video, two-hand pressure gloves, glove and vision hand pose, contact flags. No EMG.

Data: ``$EMG_DATA_ROOT/egotouch/<Scene>/<task>/<timestamp>/`` (see docs/datasets/egotouch.md). Facts checked on files:

- every stream is JSON lines (or npz) with ``frame_index`` and ``ts`` (seconds), ~30 Hz, one record per video frame
- ``pressure_grids.npz``: processed (N, 21, 21) per hand, 0-1 normalised, NaN outside a hand-shaped template
  (217 cells); also stores ``tactile_max`` and ``bend_max`` (so some cells may carry finger bend)
- ``jq_pressure.json``: raw 256 values per hand (16x16) plus glove IMU quaternions
- hand pose: ``rokoko_hands.json`` (glove mocap), ``wilor_hands.json`` / ``hamer_hands.json`` (vision estimates),
  ``vive_poses.json`` (wrist and chest trackers)
- ``manual_contact_annotation.json``: per-episode left/right contact booleans
- ``split.json`` lists train / val / test_seen / test_unseen by ``<Scene>/<task>/<timestamp>``; in the released
  Workbench folder none of the test_unseen episodes are present.
"""
from __future__ import annotations

import json
from functools import lru_cache
from pathlib import Path
from typing import Any, Iterator

import numpy as np

from emgqlab.paths import EMG_DATA_ROOT

REGIONS_FILE = Path(__file__).with_name("egotouch_tactile_regions.json")
SCENES = ("Home", "Office", "Outdoor", "Retail", "Workbench")


def egotouch_root() -> Path | None:
    if EMG_DATA_ROOT is None:
        return None
    p = EMG_DATA_ROOT / "egotouch"
    return p if (p / "split.json").is_file() else None


def episode_id(path: Path) -> str:
    p = Path(path)
    return f"{p.parent.parent.name}/{p.parent.name}/{p.name}"


def list_episodes(root: Path | None = None) -> list[Path]:
    root = root or egotouch_root()
    if root is None:
        return []
    return sorted(p.parent for s in SCENES for p in (root / s).glob("*/*/jq_pressure.json"))


@lru_cache(maxsize=1)
def split_of() -> dict[str, str]:
    """episode id -> split name, from split.json (paths there point at the authors' HDF5 files)."""
    root = egotouch_root()
    if root is None:
        return {}
    s = json.loads((root / "split.json").read_text())
    return {"/".join(p.split("/")[-3:]).removesuffix(".hdf5"): k for k, v in s.items() for p in v}


@lru_cache(maxsize=1)
def region_map() -> dict[str, Any]:
    return json.loads(REGIONS_FILE.read_text())


def region_masks(side: str) -> dict[str, np.ndarray]:
    out: dict[str, np.ndarray] = {}
    for k, v in region_map()["cells"][side].items():
        r, c = map(int, k.split("-"))
        for name in {v["region"], f"{v['region']}_{v['part']}"} - {"palm_palm"}:
            out.setdefault(name, np.zeros((21, 21), dtype=bool))[r, c] = True
    return out


def pressure_mask(side: str) -> np.ndarray:
    """Template cells that carry pressure (excludes the suspected bend-sensor blocks)."""
    m = np.zeros((21, 21), dtype=bool)
    for k, v in region_map()["cells"][side].items():
        if v["region"] != "bend_suspected":
            r, c = map(int, k.split("-"))
            m[r, c] = True
    return m


def valid_mask(side: str) -> np.ndarray:
    m = np.zeros((21, 21), dtype=bool)
    for k in region_map()["cells"][side]:
        r, c = map(int, k.split("-"))
        m[r, c] = True
    return m


def _jsonl(p: Path) -> list[dict[str, Any]]:
    with open(p) as f:
        return [json.loads(line) for line in f if line.strip()]


def _stack(values, shape: tuple[int, ...]) -> np.ndarray:
    """Stack per-frame lists; frames with a missing/short entry (e.g. no hand detected) become NaN."""
    out = np.full((len(values),) + shape, np.nan)
    for i, v in enumerate(values):
        try:
            a = np.asarray(v, dtype=np.float64)
        except (TypeError, ValueError):
            continue
        if a.shape == shape:
            out[i] = a
    return out


def load_episode(path: Path) -> dict[str, Any]:
    path = Path(path)
    eid = episode_id(path)
    z = np.load(path / "pressure_grids.npz")
    jq = _jsonl(path / "jq_pressure.json")
    ts = np.array([r["ts"] for r in jq], dtype=np.float64)
    tactile = {}
    for side in ("left", "right"):
        g = np.asarray(z[f"{side}_pressure_grid"], dtype=np.float64)
        g[:, ~valid_mask(side)] = np.nan
        tactile[side] = g
    raw = {s: _stack([r.get(f"sensor_{s}") for r in jq], (256,)).reshape(-1, 16, 16) for s in ("left", "right")}
    wil = _jsonl(path / "wilor_hands.json")
    pose = {s: _stack([r.get(f"{s}_pos") for r in wil], (21, 3)) for s in ("left", "right")}
    vive = _jsonl(path / "vive_poses.json")
    wrist = {s: _stack([(r.get("poses") or {}).get(f"{s}_wrist", {}).get("trans") for r in vive], (3,)) for s in ("left", "right")}
    ann_p = path / "manual_contact_annotation.json"
    ann = json.loads(ann_p.read_text()) if ann_p.is_file() else {}
    scene, task, _ = eid.split("/")
    return {
        "dataset": "EgoTouch", "recording": eid, "episode": eid, "group": split_of().get(eid, "unlisted"),
        "scene": scene, "task": task, "time_s": ts - ts[0], "t0_s": float(ts[0]),
        "tactile": tactile, "tactile_raw16": raw, "pose": pose, "pose_source": "WiLoR (vision estimate)",
        "wrist": wrist, "wrist_source": "Vive tracker",
        "contact_annotation": {"left": ann.get("left_contact"), "right": ann.get("right_contact")},
        "video": str(path / "chest.mp4"), "n_frames": int(len(ts)),
        "meta": {k: (z[k].item() if z[k].shape == () else None) for k in z.files if z[k].shape == ()},
    }


def iter_episodes(root: Path | None = None) -> Iterator[dict[str, Any]]:
    for p in list_episodes(root):
        yield load_episode(p)


def video_motion(mp4_path: str, scale: int = 4) -> np.ndarray:
    """Causal frame-difference energy of chest.mp4 at 1/scale resolution (0 for the first frame)."""
    import cv2

    cap = cv2.VideoCapture(mp4_path)
    out, prev = [], None
    while True:
        ok, im = cap.read()
        if not ok:
            break
        g = cv2.cvtColor(cv2.resize(im, None, fx=1 / scale, fy=1 / scale, interpolation=cv2.INTER_AREA), cv2.COLOR_BGR2GRAY).astype(np.float32)
        out.append(0.0 if prev is None else float(np.mean(np.abs(g - prev))))
        prev = g
    cap.release()
    return np.asarray(out)
