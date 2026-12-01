"""ActionSense (MIT ActionNet) wearables reader: Myo EMG, tactile gloves, labels, eye-tracker and Xsens timing.

Source: https://action-net.csail.mit.edu (raw files are never redistributed). Files live under
``$EMG_DATA_ROOT/actionsense/wearables/*.hdf5``; nothing here hard-codes a path.

Layout of a wearables HDF5 (see docs/datasets/actionsense.md): ``<device>/<stream>/{data,time_s,time_str}``.
``time_s`` is the host receive time in Unix seconds, logged per sample. All alignment in this module
uses those recorded timestamps; nothing is aligned by sample count.

Facts checked on S00 (not assumed): Myo EMG is int8-range "Normalized" counts at ~162 Hz effective
(Myo nominal 200 Hz), tactile gloves are 32x32 float ADC readings at ~6 Hz with values >= 1024
invalid (the official ActionNet analysis zeroes them; we set NaN), world video ~30 Hz, Xsens 60 Hz.
"""
from __future__ import annotations

import json
import re
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np

from emgqlab.data.adapter_contract import metadata_contract
from emgqlab.paths import EMG_DATA_ROOT, REPO_ROOT

TACTILE_INVALID_MIN = 1024.0
# Xsens MVN segment order (23 segments): 10 = RightHand, 14 = LeftHand.
XSENS_RIGHT_HAND, XSENS_LEFT_HAND = 10, 14
LAYOUT_FILE = Path(__file__).with_name("actionsense_tactile_layout.json")


def actionsense_root() -> Path | None:
    """$EMG_DATA_ROOT/actionsense, or None when EMG_DATA_ROOT is unset/missing."""
    if EMG_DATA_ROOT is None:
        return None
    p = EMG_DATA_ROOT / "actionsense"
    return p if p.is_dir() else None


def list_wearables_files(root: Path | None = None) -> list[Path]:
    root = root if root is not None else actionsense_root()
    if root is None:
        return []
    return sorted((root / "wearables").glob("*_streamLog_actionNet-wearables_S*.hdf5"))


def subject_of(path: Path) -> str:
    m = re.search(r"_(S\d\d)\.hdf5$", Path(path).name)
    return m.group(1) if m else "unknown"


# --------------------------------------------------------------------------- tree / availability
def hdf5_tree(path: Path) -> list[dict[str, Any]]:
    """One row per device/stream/dataset with shape, dtype and time_s span (no data loaded)."""
    import h5py

    rows = []
    with h5py.File(path, "r") as f:
        for dev in f:
            for st in f[dev]:
                g = f[dev][st]
                if not hasattr(g, "keys"):
                    continue
                t = g["time_s"] if "time_s" in g else None
                n = int(t.shape[0]) if t is not None else 0
                t0 = float(t[0, 0]) if n else None
                t1 = float(t[n - 1, 0]) if n else None
                for k in g:
                    d = g[k]
                    rows.append({"device": dev, "stream": st, "dataset": k, "shape": tuple(d.shape),
                                 "dtype": str(d.dtype), "n": n, "duration_s": (t1 - t0) if n > 1 else None,
                                 "rate_hz": (n - 1) / (t1 - t0) if n > 1 and t1 > t0 else None})
    return rows


MODALITY_STREAMS = {
    "myo_left": ("myo-left", "emg"), "myo_right": ("myo-right", "emg"),
    "tactile_glove_left": ("tactile-glove-left", "tactile_data"),
    "tactile_glove_right": ("tactile-glove-right", "tactile_data"),
    "eye_tracking": ("eye-tracking-gaze", "position"),
    "eye_world_video_timestamps": ("eye-tracking-video-world", "frame_timestamp"),
    "xsens": ("xsens-segments", "velocity_cm_s"),
    "activities": ("experiment-activities", "activities"),
}


def modality_availability(path: Path) -> dict[str, Any]:
    """Per-file presence and duration of each stream. A stream with zero samples counts as absent."""
    import h5py

    out: dict[str, Any] = {"subject": subject_of(path), "file": Path(path).name}
    with h5py.File(path, "r") as f:
        manus = [d for d in f if d.lower().startswith("manus")]
        streams = dict(MODALITY_STREAMS)
        for d in manus:
            for st in f[d]:
                streams[f"manus:{d}/{st}"] = (d, st)
        for name, (dev, st) in streams.items():
            present, dur, n = False, 0.0, 0
            if dev in f and st in f[dev] and "time_s" in f[dev][st]:
                t = f[dev][st]["time_s"]
                n = int(t.shape[0])
                if n > 1:
                    present, dur = True, float(t[n - 1, 0] - t[0, 0])
            out[f"{name}_present"] = present
            out[f"{name}_n"] = n
            out[f"{name}_duration_s"] = round(dur, 2)
        out["manus_present"] = bool(manus)
    return out


# --------------------------------------------------------------------------- timeline
def resample_zoh(t_src: np.ndarray, x_src: np.ndarray, t_grid: np.ndarray, max_hold_s: float | None = None) -> np.ndarray:
    """Causal zero-order hold onto ``t_grid`` using recorded timestamps.

    Each grid time takes the most recent source sample with ``t_src <= t``; it never looks ahead
    (linear interpolation would use the next sample and leak the future). Grid times before the first
    sample, or more than ``max_hold_s`` after the last one, are NaN.
    """
    t_src = np.asarray(t_src, dtype=np.float64).ravel()
    x_src = np.asarray(x_src)
    order = np.argsort(t_src, kind="stable")
    t_src, x_src = t_src[order], x_src[order]
    idx = np.searchsorted(t_src, np.asarray(t_grid, dtype=np.float64), side="right") - 1
    out = np.full((len(t_grid),) + x_src.shape[1:], np.nan, dtype=np.float64)
    ok = idx >= 0
    if max_hold_s is not None:
        ok &= (np.asarray(t_grid) - t_src[np.clip(idx, 0, None)]) <= max_hold_s
    out[ok] = x_src[idx[ok]]
    return out


def uniform_grid(t_start: float, t_stop: float, rate_hz: float) -> np.ndarray:
    n = int(np.floor((t_stop - t_start) * rate_hz)) + 1
    return t_start + np.arange(n) / rate_hz


# --------------------------------------------------------------------------- tactile regions
@dataclass(frozen=True)
class TactileRegion:
    name: str
    rows: int
    cols: int
    row0: int | None
    col0: int | None

    @property
    def placed(self) -> bool:
        return self.row0 is not None and self.col0 is not None


def load_tactile_layout(path: Path = LAYOUT_FILE) -> dict[str, Any]:
    return json.loads(Path(path).read_text())


def tactile_regions(layout: dict[str, Any] | None = None) -> list[TactileRegion]:
    layout = layout or load_tactile_layout()
    return [TactileRegion(r["name"], r["rows"], r["cols"], r.get("row0"), r.get("col0")) for r in layout["regions"]]


def region_pressure(tactile: np.ndarray, layout: dict[str, Any] | None = None) -> dict[str, np.ndarray]:
    """Sum pressure per hand region. Refuses to run unless every region has a verified placement."""
    layout = layout or load_tactile_layout()
    regs = tactile_regions(layout)
    if not layout.get("placement_verified", False) or not all(r.placed for r in regs):
        raise ValueError("tactile region placement is not verified; supply row0/col0 from the glove "
                         "documentation in actionsense_tactile_layout.json (see docs/datasets/actionsense.md)")
    T = np.asarray(tactile, dtype=np.float64)
    return {r.name: np.nansum(T[..., r.row0:r.row0 + r.rows, r.col0:r.col0 + r.cols], axis=(-2, -1)) for r in regs}


# --------------------------------------------------------------------------- reader
def _ts(g) -> np.ndarray:
    return np.asarray(g["time_s"][:], dtype=np.float64).ravel()


def parse_activities(data: np.ndarray, time_s: np.ndarray) -> list[dict[str, Any]]:
    """Pair Start/Stop rows into segments. Unpaired rows and rows marked not 'Good' are kept with valid=False."""
    segs: list[dict[str, Any]] = []
    open_: dict[str, tuple[float, str]] = {}
    for row, t in zip(data, time_s):
        label, kind, valid = (x.decode() if isinstance(x, bytes) else str(x) for x in row[:3])
        if kind == "Start":
            open_[label] = (t, valid)
        elif kind == "Stop" and label in open_:
            t0, v0 = open_.pop(label)
            segs.append({"label": label, "start_s": float(t0), "stop_s": float(t),
                         "valid": v0 == "Good" and valid == "Good"})
    return sorted(segs, key=lambda s: s["start_s"])


def _read_impl(path, recording, parent, participant=None, session=None, streams=("emg", "tactile", "labels", "world", "xsens")):
    import h5py

    out: dict[str, Any] = {}
    avail = []
    with h5py.File(path, "r") as f:
        if "emg" in streams:
            for side in ("left", "right"):
                key = f"myo-{side}/emg"
                if key in f and f[key]["time_s"].shape[0] > 1:
                    out[f"emg_{side}"] = {"time_s": _ts(f[key]), "data": np.asarray(f[key]["data"][:], dtype=np.float64)}
                    avail.append(f"emg_{side}")
        if "tactile" in streams:
            for side in ("left", "right"):
                key = f"tactile-glove-{side}/tactile_data"
                if key in f and f[key]["time_s"].shape[0] > 1:
                    x = np.asarray(f[key]["data"][:], dtype=np.float64)
                    x[x >= TACTILE_INVALID_MIN] = np.nan
                    out[f"tactile_{side}"] = {"time_s": _ts(f[key]), "data": x}
                    avail.append(f"tactile_{side}")
        if "labels" in streams and "experiment-activities/activities" in f:
            g = f["experiment-activities/activities"]
            out["activities"] = parse_activities(np.asarray(g["data"][:]), _ts(g))
            avail.append("activities")
        if "world" in streams and "eye-tracking-video-world/frame_timestamp" in f:
            g = f["eye-tracking-video-world/frame_timestamp"]
            if g["time_s"].shape[0] > 1:
                out["world_frame_time_s"] = _ts(g)
                avail.append("world_video_timestamps")
        if "xsens" in streams and "xsens-segments/velocity_cm_s" in f:
            g = f["xsens-segments/velocity_cm_s"]
            if g["time_s"].shape[0] > 1:
                v = np.asarray(g["data"][:, [XSENS_RIGHT_HAND, XSENS_LEFT_HAND], :], dtype=np.float64)[:, ::-1, :]
                out["hand_speed"] = {"time_s": _ts(g), "data": np.linalg.norm(v, axis=-1)}  # (n, 2): left, right
                avail.append("xsens_hand_speed")
    out["metadata"] = {
        "dataset": "ActionSense", "participant": participant or subject_of(path),
        "modality_availability": avail,
        "units": {"emg": "Myo normalized int8 counts [-128, 127]", "tactile": "raw ADC (>=1024 invalid -> NaN)",
                  "hand_speed": "cm/s (Xsens hand segment velocity norm)"},
        "sampling_rate_hz": {k: (len(v["time_s"]) - 1) / (v["time_s"][-1] - v["time_s"][0])
                             for k, v in out.items() if isinstance(v, dict) and "time_s" in v},
        "timestamps": "host receive time, Unix seconds (time_s); alignment uses these, never sample counts",
        "synchronization_limitations": "streams share the host clock; per-device transport latency is not "
                                       "independently verified (see results/actionsense/sync_audit.csv)",
        "calibration_limitations": "tactile is uncalibrated ADC; Myo EMG is device-normalized, not volts",
    }
    return out


read_actionsense = metadata_contract(_read_impl, dataset_hint="ActionSense")


def load_recording(path: Path, **kw) -> dict[str, Any]:
    p = Path(path)
    return read_actionsense(p, p.stem, p.stem, participant=subject_of(p), **kw)


def common_timeline(rec: dict[str, Any], rate_hz: float = 50.0) -> dict[str, Any]:
    """Resample EMG (|x| not taken), tactile and hand speed onto one uniform grid by timestamp (causal ZOH)."""
    keys = [k for k in ("emg_left", "emg_right", "tactile_left", "tactile_right", "hand_speed") if k in rec]
    t0 = max(rec[k]["time_s"][0] for k in keys)
    t1 = min(rec[k]["time_s"][-1] for k in keys)
    grid = uniform_grid(t0, t1, rate_hz)
    out = {"time_s": grid}
    for k in keys:
        out[k] = resample_zoh(rec[k]["time_s"], rec[k]["data"], grid, max_hold_s=1.0)
    if "world_frame_time_s" in rec:
        ft = rec["world_frame_time_s"]
        idx = np.searchsorted(ft, grid, side="right") - 1
        out["world_frame_index"] = np.where(idx >= 0, idx, -1)
    return out


def repo_relative(p: Path) -> str:
    try:
        return str(Path(p).relative_to(REPO_ROOT))
    except ValueError:
        return Path(p).name
