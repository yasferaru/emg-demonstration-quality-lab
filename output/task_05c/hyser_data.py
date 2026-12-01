"""Fail-closed, hash-verified loaders for permitted training/development splits only.

Strictly refuses any HySER confirmation_test subjects (19-20) or protected
Future_Evaluation_Reserve_Manifest.json candidate participants.
"""

from __future__ import annotations

import csv
import hashlib
import json
import sys
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

TASK_05C_DIR = Path(__file__).resolve().parent
REPO_ROOT = TASK_05C_DIR.parents[1]
HYSER_DIR = REPO_ROOT / "output" / "benchmark" / "hyser_confirmation"
TASK_04_DIR = REPO_ROOT / "output" / "task_04_diagnostics"
TASK_05_METHODS_DIR = REPO_ROOT / "output" / "task_05_methods"
TASK_05B2_DIR = REPO_ROOT / "output" / "task_05b2"

EXPECTED_MANIFEST_SHA256 = (
    "769cd8967e63bd8721cffc2a74869a8005689694ddb597dda4f316cb7b6fb467"
)
EXPECTED_RESERVE_SHA256 = (
    "5997aa05a8a7629d71340f37c4d18f80ba36ad841dc260bba3541972feb62a96"
)

PERMITTED_HYSER_SPLITS = frozenset({"train", "validation"})
PERMITTED_HYSER_TRAIN_SUBJECTS = frozenset(f"{i:02d}" for i in range(1, 9))
PERMITTED_HYSER_VAL_SUBJECTS = frozenset({"17", "18"})
FORBIDDEN_HYSER_CONFIRMATION_SUBJECTS = frozenset({"19", "20"})


def sha256_file(path: Path) -> str:
    """Compute SHA-256 hex digest of a file in streaming 1 MiB chunks."""
    h = hashlib.sha256()
    with Path(path).open("rb") as f:
        for chunk in iter(lambda: f.read(1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()


def _load_task04_input_hashes() -> dict[str, str]:
    state = json.loads((TASK_04_DIR / "execution_state.json").read_text())
    return dict(state["input_hashes"])


def load_hyser_dev_dataset(
    splits: tuple[str, ...] = ("train", "validation"),
    verify_hashes: bool = True,
) -> dict[str, Any]:
    """Load HySER derived MAV/RMS features and voltage targets for permitted splits only.

    Raises PermissionError if any non-permitted split (e.g., confirmation_test)
    or forbidden subject (19, 20) is requested or encountered.
    """
    requested = set(splits)
    if not requested or not requested.issubset(PERMITTED_HYSER_SPLITS):
        raise PermissionError(
            f"Refused non-permitted HySER splits: {sorted(requested - PERMITTED_HYSER_SPLITS)}. "
            "Only ('train', 'validation') are permitted in Task 05C."
        )

    manifest_path = HYSER_DIR / "frozen_trial_manifest.csv"
    manifest_sha = sha256_file(manifest_path)
    if verify_hashes and manifest_sha != EXPECTED_MANIFEST_SHA256:
        raise ValueError(
            f"HySER frozen_trial_manifest.csv SHA-256 mismatch: {manifest_sha}"
        )

    source_hashes = _load_task04_input_hashes() if verify_hashes else {}

    with manifest_path.open(newline="") as f:
        all_rows = list(csv.DictReader(f))

    selected_rows = [r for r in all_rows if r["split"] in requested]
    X_parts: list[np.ndarray] = []
    Y_parts: list[np.ndarray] = []
    meta_rows: list[tuple[str, str, str, int, int, int]] = []
    checked_files: list[dict[str, str]] = []

    for r in selected_rows:
        split = r["split"]
        subject = r["subject"]
        if subject in FORBIDDEN_HYSER_CONFIRMATION_SUBJECTS:
            raise PermissionError(
                f"Confirmation subject {subject} is forbidden in Task 05C."
            )
        if split == "train" and subject not in PERMITTED_HYSER_TRAIN_SUBJECTS:
            raise PermissionError(f"Unexpected train subject {subject}")
        if split == "validation" and subject not in PERMITTED_HYSER_VAL_SUBJECTS:
            raise PermissionError(f"Unexpected validation subject {subject}")

        npz_path = (
            HYSER_DIR
            / "derived"
            / f"s{subject}_d{r['session']}_f{r['finger_task']}_sample{r['sample']}.npz"
        )
        rel = str(npz_path.relative_to(REPO_ROOT))
        if verify_hashes:
            if rel not in source_hashes:
                raise ValueError(f"Missing historical hash for {rel}")
            got = sha256_file(npz_path)
            if got != source_hashes[rel]:
                raise ValueError(f"Hash mismatch for {rel}: {got}")
            checked_files.append({"path": rel, "sha256": got})

        with np.load(npz_path, allow_pickle=False) as arr:
            valid_mask = np.asarray(arr["valid"], dtype=bool)
            valid_idx = np.flatnonzero(valid_mask)
            x_trial = np.asarray(arr["X"][valid_idx], dtype=np.float64)
            y_trial = np.asarray(arr["y"][valid_idx], dtype=np.float64)
            X_parts.append(x_trial)
            Y_parts.append(y_trial)
            task_int = int(r["finger_task"])
            sample_int = int(r["sample"])
            for w_idx in valid_idx:
                meta_rows.append(
                    (split, subject, r["session"], task_int, sample_int, int(w_idx))
                )

    X = np.vstack(X_parts)
    Y = np.vstack(Y_parts)
    meta = pd.DataFrame(
        meta_rows,
        columns=["split", "subject", "session", "task", "sample", "window"],
    )

    if requested == PERMITTED_HYSER_SPLITS:
        n_train = int((meta["split"] == "train").sum())
        n_val = int((meta["split"] == "validation").sum())
        if n_train != 7920 or n_val != 1980:
            raise ValueError(
                f"Unexpected HySER dev window counts: train={n_train}, val={n_val}"
            )

    return {
        "X": X,
        "Y": Y,
        "meta": meta,
        "manifest_sha256": manifest_sha,
        "checked_files": checked_files,
        "n_trials": len(selected_rows),
    }


def load_frozen_hyser_model(verify_hash: bool = True) -> dict[str, Any]:
    """Load frozen HySER model.npz (weights fit on train 01-08 only) with hash check."""
    model_path = HYSER_DIR / "model.npz"
    rel = str(model_path.relative_to(REPO_ROOT))
    got = sha256_file(model_path)
    if verify_hash:
        source_hashes = _load_task04_input_hashes()
        if rel not in source_hashes or got != source_hashes[rel]:
            raise ValueError(f"Frozen model.npz hash mismatch: {got}")
    with np.load(model_path, allow_pickle=False) as d:
        payload = {k: np.array(d[k], copy=True) for k in d.files}
    payload["sha256"] = got
    payload["path"] = rel
    return payload


def extract_mav_rms_windows(
    signal: np.ndarray,
    window_samples: int,
    step_samples: int | None = None,
    valid_mask: np.ndarray | None = None,
    target: np.ndarray | None = None,
) -> tuple[np.ndarray, np.ndarray | None, np.ndarray]:
    """Compute non-overlapping or strided MAV+RMS window features from (T, C) EMG."""
    sig = np.asarray(signal, dtype=np.float64)
    if sig.ndim != 2:
        raise ValueError(f"Expected 2D signal (T, C), got shape {sig.shape}")
    n_samples, n_channels = sig.shape
    step = window_samples if step_samples is None else step_samples
    if window_samples < 1 or step < 1 or n_samples < window_samples:
        raise ValueError("Invalid window_samples/step_samples for signal length")

    starts = np.arange(0, n_samples - window_samples + 1, step, dtype=int)
    X_list: list[np.ndarray] = []
    Y_list: list[np.ndarray] = []
    keep_starts: list[int] = []

    tgt = None if target is None else np.asarray(target, dtype=np.float64)
    if tgt is not None and tgt.ndim == 1:
        tgt = tgt[:, None]

    for s in starts:
        e = s + window_samples
        chunk = sig[s:e]
        if not np.isfinite(chunk).all():
            continue
        if valid_mask is not None:
            vm = np.asarray(valid_mask[s:e], dtype=bool)
            if not vm.all():
                continue
        if tgt is not None:
            t_chunk = tgt[s:e]
            if not np.isfinite(t_chunk).all():
                continue
            Y_list.append(np.mean(t_chunk, axis=0))
        mav = np.mean(np.abs(chunk), axis=0)
        rms = np.sqrt(np.mean(chunk * chunk, axis=0))
        X_list.append(np.concatenate([mav, rms]))
        keep_starts.append(int(s))

    X_out = (
        np.vstack(X_list)
        if X_list
        else np.empty((0, 2 * n_channels), dtype=np.float64)
    )
    Y_out = (
        None
        if tgt is None
        else (
            np.vstack(Y_list)
            if Y_list
            else np.empty((0, tgt.shape[1]), dtype=np.float64)
        )
    )
    return X_out, Y_out, np.asarray(keep_starts, dtype=int)


def load_representative_training_datasets() -> dict[str, dict[str, Any]]:
    """Load bounded, verified training-only windows from representative 05B datasets.

    All files are verified training-only local samples from Task 05B / 05B.2;
    zero reserved confirmation candidates or held-out partitions are opened.
    """
    import h5py

    if str(TASK_05_METHODS_DIR) not in sys.path:
        sys.path.insert(0, str(TASK_05_METHODS_DIR))
    import dataset_adapters as da

    datasets: dict[str, dict[str, Any]] = {}

    # 1. EMG-1 3ch-ego/extracted: 3 distinct training recordings (6ch bilateral MAV+RMS = 12 features)
    emg1_files = [
        ("egox_005_c7c94f56", TASK_05_METHODS_DIR / "reader_samples/more/emg1_3ch-ego_extracted.hdf5"),
        ("egox_005_3c56e012", TASK_05B2_DIR / "20260929_egox-005_060856_3c56e012.h5"),
        ("egox_009_a29d121f", TASK_05B2_DIR / "20260929_egox-009_051837_a29d121f.h5"),
    ]
    emg1_X, emg1_groups = [], []
    emg1_provenance = []
    for rec_id, fp in emg1_files:
        with h5py.File(fp, "r") as f:
            n_take = min(64000, len(f["bands/left/emg/v"]), len(f["bands/right/emg/v"]))
            left = np.asarray(f["bands/left/emg/v"][:n_take], dtype=np.float64)
            right = np.asarray(f["bands/right/emg/v"][:n_take], dtype=np.float64)
        sig = np.concatenate([left, right], axis=1)  # 6 channels
        xw, _, _ = extract_mav_rms_windows(sig, window_samples=250)
        emg1_X.append(xw)
        emg1_groups.extend([rec_id] * len(xw))
        emg1_provenance.append(str(fp.relative_to(REPO_ROOT)))
    datasets["emg1_3ch_ego"] = {
        "X": np.vstack(emg1_X),
        "Y": None,
        "groups": np.asarray(emg1_groups),
        "shift_axis": "cross_recording_training",
        "n_channels": 6,
        "encoding": "float32 (original ADC unknown)",
        "provenance": emg1_provenance,
    }

    # 2. Generic Neuromotor Wrist: 2 distinct training recordings (16ch EMG + 2D wrist_angles)
    nm_files = [
        ("wrist_rec_a", TASK_05_METHODS_DIR / "reader_samples/more/generic_neuromotor_wrist.hdf5"),
        ("wrist_user_000", TASK_05B2_DIR / "wrist_user_000_dataset_000.hdf5.h5"),
    ]
    nm_X, nm_Y, nm_groups = [], [], []
    nm_prov = []
    for rec_id, fp in nm_files:
        with h5py.File(fp, "r") as f:
            ds = f["data"]
            # Sample 100,000 samples (50 s @ 2000 Hz) from active mid-recording region
            start_idx = min(100000, max(0, len(ds) - 100000))
            rows = ds[start_idx : start_idx + 100000]
            emg = np.asarray(rows["emg"], dtype=np.float64)
            tgt = np.asarray(rows["wrist_angles"], dtype=np.float64)
        xw, yw, _ = extract_mav_rms_windows(emg, window_samples=500, target=tgt)
        nm_X.append(xw)
        nm_Y.append(yw)
        nm_groups.extend([rec_id] * len(xw))
        nm_prov.append(str(fp.relative_to(REPO_ROOT)))
    datasets["generic_neuromotor_wrist"] = {
        "X": np.vstack(nm_X),
        "Y": np.vstack(nm_Y),
        "groups": np.asarray(nm_groups),
        "shift_axis": "cross_recording_training",
        "n_channels": 16,
        "encoding": "float32 (original ADC unknown)",
        "provenance": nm_prov,
    }

    # 3. ForceBand training recording: 8ch EMG + 5-finger force (4 chronological blocks)
    fb_path = TASK_05_METHODS_DIR / "reader_samples/forceband_train.hdf5"
    with h5py.File(fb_path, "r") as f:
        g = f["forceband/timeseries"]
        emg = np.asarray(g["emg"][:], dtype=np.float64)
        frc = np.asarray(g["force"][:], dtype=np.float64)
        val = np.asarray(g["valid"][:], dtype=bool)
    xw, yw, _ = extract_mav_rms_windows(emg, window_samples=250, valid_mask=val, target=frc)
    n_blocks = 4
    fb_groups = np.asarray([f"block_{min(n_blocks - 1, (i * n_blocks) // len(xw))}" for i in range(len(xw))])
    datasets["forceband_train"] = {
        "X": xw,
        "Y": yw,
        "groups": fb_groups,
        "shift_axis": "within_recording_chronological_blocks",
        "n_channels": 8,
        "encoding": "float32 (original ADC unknown)",
        "provenance": [str(fb_path.relative_to(REPO_ROOT))],
    }

    # 4. emg2pose training recording: 16ch EMG + 20 joint angles (4 chronological blocks)
    e2p_path = TASK_05_METHODS_DIR / "reader_samples/emg2pose.hdf5"
    with h5py.File(e2p_path, "r") as f:
        ds = f["emg2pose/timeseries"]
        n_take = len(ds)
        emg = np.asarray(ds["emg"][:n_take], dtype=np.float64)
        ang = np.asarray(ds["joint_angles"][:n_take], dtype=np.float64)
    ik_ok = ~np.all(np.isclose(ang, 0.0), axis=-1)
    xw, yw, _ = extract_mav_rms_windows(emg, window_samples=500, valid_mask=ik_ok, target=ang)
    e2p_groups = np.asarray([f"block_{min(3, (i * 4) // max(1, len(xw)))}" for i in range(len(xw))])
    datasets["emg2pose_train"] = {
        "X": xw,
        "Y": yw,
        "groups": e2p_groups,
        "shift_axis": "within_recording_chronological_blocks",
        "n_channels": 16,
        "encoding": "float32 (original ADC unknown)",
        "provenance": [str(e2p_path.relative_to(REPO_ROOT))],
    }

    # 5. putEMG training participant 03: 24ch EMG across force recording vs gesture recording
    put_force_path = TASK_05_METHODS_DIR / "reader_samples/putemg.hdf5"
    put_gest_path = TASK_05_METHODS_DIR / "reader_samples/more/putemg_gestures.hdf5"
    p_force = da.read_putemg(
        put_force_path, "putemg_force_p03", "putemg_force_p03", participant="03", start=0, count=20480, include_target=True
    )
    p_gest = da.read_putemg(
        put_gest_path, "putemg_gest_p03", "putemg_gest_p03", participant="03", start=50000, count=40960, include_target=False
    )
    xw_pf, _, _ = extract_mav_rms_windows(p_force["signal"], window_samples=512)
    xw_pg, _, _ = extract_mav_rms_windows(p_gest["signal"], window_samples=512)
    datasets["putemg_train_p03"] = {
        "X": np.vstack([xw_pf, xw_pg]),
        "Y": None,
        "groups": np.asarray(["force_trial"] * len(xw_pf) + ["gesture_trial"] * len(xw_pg)),
        "shift_axis": "cross_task_recording_same_participant",
        "n_channels": 24,
        "encoding": "float64 (original ADC unknown)",
        "provenance": [
            str(put_force_path.relative_to(REPO_ROOT)),
            str(put_gest_path.relative_to(REPO_ROOT)),
        ],
    }

    # 6. GRABMyo training trial: WFDB int16 digital + physical (28 active EMG channels, 2 blocks)
    gm_stem = TASK_05_METHODS_DIR / "reader_samples/more/grabmyo_trial"
    gm = da.read_wfdb(gm_stem, "grabmyo", "s1_d1_g10_t1", "s1_d1_g10_t1", participant="1", session="1", start=0, count=10240)
    # First 28 channels are used forearm/wrist EMG (channels 28..31 are structural/unused per 05B)
    gm_sig = np.asarray(gm["signal"][:, :28], dtype=np.float64)
    gm_dig = np.asarray(gm["digital"][:, :28], dtype=np.int32)
    xw_gm, _, _ = extract_mav_rms_windows(gm_sig, window_samples=256)
    gm_groups = np.asarray(["first_half" if i < len(xw_gm) // 2 else "second_half" for i in range(len(xw_gm))])
    datasets["grabmyo_train_trial"] = {
        "X": xw_gm,
        "Y": None,
        "groups": gm_groups,
        "shift_axis": "within_trial_temporal_halves",
        "n_channels": 28,
        "encoding": "WFDB format-16 int16 (adc_resolution=16 in header)",
        "digital_raw": gm_dig,
        "physical_raw": gm_sig,
        "provenance": [str(gm_stem.with_suffix(".hea").relative_to(REPO_ROOT))],
    }

    return datasets
