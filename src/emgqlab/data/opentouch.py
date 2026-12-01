"""OpenTouch reader: egocentric RGB timing, right-hand 16x16 tactile, hand pose, clip labels. No EMG.

Data: ``$EMG_DATA_ROOT/opentouch/data/<recording>.hdf5`` plus ``data/final_annotations/<recording>_merged.csv``
(see docs/datasets/opentouch.md). Facts checked on the files, not assumed:

- one HDF5 per recording, ``data/demo_XX`` clips; all streams in a clip share ``timestamps`` (int64 ns, ~30 Hz)
- ``right_pressure`` (N, 16, 16) float32; values *rise* with contact from a high resting level (~2,990 of a
  3,072 range): in 290 annotated clips the mean value at ``peak_idx`` exceeded the value at ``onset_idx`` in 98%
- 169 of 256 taxels are used; the rest are listed as erased in the vendor layout and set to NaN here
- ``right_hand_landmarks`` (N, 21, 3) are 3D world coordinates (source not stated in the release)
- ``labels`` per clip: ``low_light``, ``hand_out_of_frame`` flags; annotation CSV adds object, action, grip type,
  onset/peak/post indices. Recording names give the environment, not the participant.
"""
from __future__ import annotations

import json
import re
from functools import lru_cache
from pathlib import Path
from typing import Any, Iterator

import numpy as np

from emgqlab.paths import EMG_DATA_ROOT

REGIONS_FILE = Path(__file__).with_name("opentouch_tactile_regions.json")


def opentouch_root() -> Path | None:
    if EMG_DATA_ROOT is None:
        return None
    p = EMG_DATA_ROOT / "opentouch" / "data"
    return p if p.is_dir() else None


def list_recordings(root: Path | None = None) -> list[Path]:
    root = root or opentouch_root()
    return sorted(root.glob("*.hdf5")) if root else []


def environment_of(recording: str) -> str:
    """'hardware_homedepot_p3' -> 'hardware' (held-out unit; participant identity is not in the release)."""
    return re.split(r"_", Path(recording).stem)[0]


@lru_cache(maxsize=1)
def region_map() -> dict[str, Any]:
    return json.loads(REGIONS_FILE.read_text())


@lru_cache(maxsize=1)
def valid_mask() -> np.ndarray:
    m = np.zeros((16, 16), dtype=bool)
    for k in region_map()["taxels"]:
        r, c = map(int, k.split("-"))
        m[r, c] = True
    return m


def region_masks() -> dict[str, np.ndarray]:
    """{'palm': mask, 'thumb': ..., 'thumb_tip': ..., 'thumb_proximal': ...} over the 16x16 grid."""
    out: dict[str, np.ndarray] = {}
    for k, v in region_map()["taxels"].items():
        r, c = map(int, k.split("-"))
        for name in {v["region"], f"{v['region']}_{v['part']}"} - {"palm_palm"}:
            out.setdefault(name, np.zeros((16, 16), dtype=bool))[r, c] = True
    return out


def _annotations(root: Path, rec: str) -> dict[str, dict[str, Any]]:
    p = root / "final_annotations" / f"{rec}_merged.csv"
    if not p.is_file():
        return {}
    import pandas as pd

    a = pd.read_csv(p)
    return {str(r.clip_id).split("::")[1]: r._asdict() for r in a.itertuples(index=False)}


def iter_episodes(path: Path, with_images: bool = False) -> Iterator[dict[str, Any]]:
    """One dict per demo clip. Tactile values outside the vendor layout are NaN."""
    import h5py

    path = Path(path)
    rec = path.stem
    ann = _annotations(path.parent, rec)
    vm = valid_mask()
    with h5py.File(path, "r") as f:
        for key in f["data"]:
            g = f["data"][key]
            ts = np.asarray(g["timestamps"][:], dtype=np.int64)
            P = np.asarray(g["right_pressure"][:], dtype=np.float64)
            P[:, ~vm] = np.nan
            lab = g["labels"][0] if "labels" in g and g["labels"].shape[0] else None  # absent in 94 of 2,958 clips
            ep = {
                "dataset": "OpenTouch", "recording": rec, "episode": f"{rec}::{key}", "group": environment_of(rec),
                "time_s": (ts - ts[0]) / 1e9, "t0_ns": int(ts[0]),
                "tactile": {"right": P},
                "pose": {"right": np.asarray(g["right_hand_landmarks"][:], dtype=np.float64)},
                "wrist": {"right": np.asarray(g["right_wrist_pos"][:], dtype=np.float64)},
                "flags": {"low_light": bool(lab["low_light"]) if lab is not None else None,
                          "hand_out_of_frame": bool(lab["hand_out_of_frame"]) if lab is not None else None},
                "annotation": ann.get(key),
                "n_frames": int(len(ts)),
            }
            if with_images:
                ep["jpeg"] = g["rgb_images_jpeg"]  # lazy h5py dataset, valid only inside this generator step
            yield ep


def video_motion(jpeg_frames, scale: int = 4) -> np.ndarray:
    """Causal frame-difference energy: mean |gray_t - gray_{t-1}| at 1/scale resolution (0 for the first frame)."""
    import cv2

    flag = {2: cv2.IMREAD_REDUCED_GRAYSCALE_2, 4: cv2.IMREAD_REDUCED_GRAYSCALE_4, 8: cv2.IMREAD_REDUCED_GRAYSCALE_8}[scale]
    out = np.zeros(len(jpeg_frames))
    prev = None
    for i in range(len(jpeg_frames)):
        im = cv2.imdecode(np.frombuffer(jpeg_frames[i], np.uint8), flag)
        if im is None:
            out[i] = np.nan
            continue
        im = im.astype(np.float32)
        out[i] = 0.0 if prev is None or prev.shape != im.shape else float(np.mean(np.abs(im - prev)))
        prev = im
    return out
