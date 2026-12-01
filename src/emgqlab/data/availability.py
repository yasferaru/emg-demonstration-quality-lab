"""Which optional, non-redistributable inputs are present on this machine.

Tests that need third-party raw data, the private evaluation-reserve manifest, or
the original development workspace are skipped (not deleted) when those inputs are
absent, so a clean clone runs the self-contained suite and reports the rest as
skipped. See ``emgqlab.paths`` for the ``EMG_DATA_ROOT`` layout.
"""
from __future__ import annotations

import hashlib
from pathlib import Path

from emgqlab.paths import (
    EMG_DATA_ROOT,
    HYSER_DIR,
    LEGACY_OUTPUT_DIR,
    READER_SAMPLES_DIR,
    RESERVE_MANIFEST,
    RESERVE_SHA256_FILE,
    WORKSPACE_SNAPSHOT,
)

HAS_HYSER_RAW = (HYSER_DIR / "frozen_trial_manifest.csv").is_file()
HAS_HYSER_SMOKE = (HYSER_DIR / "smoke" / "1dof_raw_finger1_sample1.hea").is_file()
HAS_READER_SAMPLES = (READER_SAMPLES_DIR / "more" / "fetch_results.json").is_file()
HAS_RESERVE_MANIFEST = RESERVE_MANIFEST.is_file()
# ActionSense needs EMG_DATA_ROOT explicitly (no legacy default) plus modality_availability.csv.
HAS_ACTIONSENSE = EMG_DATA_ROOT is not None and (EMG_DATA_ROOT / "actionsense" / "modality_availability.csv").is_file()
HAS_OPENTOUCH = EMG_DATA_ROOT is not None and any((EMG_DATA_ROOT / "opentouch" / "data").glob("*.hdf5"))
HAS_EGOTOUCH = EMG_DATA_ROOT is not None and (EMG_DATA_ROOT / "egotouch" / "split.json").is_file()

# Development-workspace "preservation" checks hash the original agent workspace and the
# per-stage Completion_Gate ledgers (archived on the archive/dev-log branch). They are only
# meaningful on that workspace, so they skip everywhere else.
_GATE_LEDGERS = [
    LEGACY_OUTPUT_DIR / d / "Completion_Gate.json"
    for d in ("task_05c", "task_05d", "task_05e", "task_05f", "task_05g", "task_05h",
              "task_05i", "task_05_closure", "task_06_artifacts", "task_07_modality_ablations",
              "task_08_data_selection")
]
HAS_WORKSPACE_SNAPSHOT = (
    WORKSPACE_SNAPSHOT.is_file() and HAS_READER_SAMPLES and all(g.is_file() for g in _GATE_LEDGERS)
)

NEEDS_HYSER = "requires HySER raw data at $EMG_DATA_ROOT/hyser_confirmation"
NEEDS_HYSER_SMOKE = "requires HySER smoke recording at $EMG_DATA_ROOT/hyser_confirmation/smoke"
NEEDS_RESERVE = "requires the private evaluation-reserve manifest (not redistributed)"
NEEDS_READER_SAMPLES = "requires raw reader samples at $EMG_DATA_ROOT/reader_samples"
NEEDS_ACTIONSENSE = ("requires ActionSense wearables at $EMG_DATA_ROOT/actionsense/wearables and "
                     "modality_availability.csv (scripts/actionsense_modality_availability.py)")
NEEDS_OPENTOUCH = "requires OpenTouch HDF5 files at $EMG_DATA_ROOT/opentouch/data"
NEEDS_EGOTOUCH = "requires EgoTouch (split.json + at least one scene) at $EMG_DATA_ROOT/egotouch"
NEEDS_WORKSPACE = (
    "development-workspace preservation check: requires the original workspace snapshot "
    "and Completion_Gate ledgers (archived on archive/dev-log; not redistributed)"
)


def committed_reserve_sha256() -> str:
    """SHA-256 of the private reserve manifest, as committed to the repo."""
    return RESERVE_SHA256_FILE.read_text().split()[0].strip()


def sha256_of(path: Path) -> str:
    h = hashlib.sha256()
    with Path(path).open("rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def assert_reserve_manifest_unchanged(testcase) -> None:
    """The committed hash must match the pinned constant; the real manifest is
    checked against it only when it exists locally."""
    from emgqlab.data.hyser_data import EXPECTED_RESERVE_SHA256

    testcase.assertEqual(committed_reserve_sha256(), EXPECTED_RESERVE_SHA256)
    if HAS_RESERVE_MANIFEST:
        testcase.assertEqual(sha256_of(RESERVE_MANIFEST), EXPECTED_RESERVE_SHA256)
