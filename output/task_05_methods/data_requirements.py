"""Which optional, non-redistributable inputs are present on this machine.

Tests that need third-party raw data, the private evaluation-reserve manifest, or
the original development workspace are skipped (not deleted) when those inputs are
absent, so a clean clone runs the self-contained suite and reports the rest as
skipped.

Raw data location: set ``EMG_DATA_ROOT`` to a directory containing
``hyser_confirmation/`` and ``reader_samples/``. Without it, the legacy in-repo
locations (``output/benchmark/`` and ``output/task_05_methods/``) are used.
"""
from __future__ import annotations

import hashlib
import os
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[2]
_LEGACY_HYSER_PARENT = REPO_ROOT / "output" / "benchmark"
_LEGACY_SAMPLES_PARENT = REPO_ROOT / "output" / "task_05_methods"

_env_root = os.environ.get("EMG_DATA_ROOT")
EMG_DATA_ROOT = Path(_env_root).expanduser() if _env_root else None

HYSER_DIR = (EMG_DATA_ROOT or _LEGACY_HYSER_PARENT) / "hyser_confirmation"
READER_SAMPLES_DIR = (EMG_DATA_ROOT or _LEGACY_SAMPLES_PARENT) / "reader_samples"

RESERVE_MANIFEST = REPO_ROOT / "output" / "task_05_methods" / "Future_Evaluation_Reserve_Manifest.json"
RESERVE_SHA256_FILE = REPO_ROOT / "output" / "task_05_methods" / "reserve_manifest.sha256"
WORKSPACE_SNAPSHOT = REPO_ROOT / "output" / "task_04_diagnostics" / "current_original_output_snapshot.csv"

HAS_HYSER_RAW = (HYSER_DIR / "frozen_trial_manifest.csv").is_file()
HAS_HYSER_SMOKE = (HYSER_DIR / "smoke" / "1dof_raw_finger1_sample1.hea").is_file()
HAS_READER_SAMPLES = (READER_SAMPLES_DIR / "more" / "fetch_results.json").is_file()
HAS_RESERVE_MANIFEST = RESERVE_MANIFEST.is_file()
_GATE_LEDGERS = [
    REPO_ROOT / "output" / d / "Completion_Gate.json"
    for d in ("task_05c", "task_05d", "task_05e", "task_05f", "task_05g", "task_05h",
              "task_05i", "task_05_closure", "task_06_artifacts", "task_07_modality_ablations",
              "task_08_data_selection")
]
# Development-workspace "preservation" checks hash the original agent workspace and the
# per-stage Completion_Gate ledgers. They are only meaningful on that workspace.
HAS_WORKSPACE_SNAPSHOT = (
    WORKSPACE_SNAPSHOT.is_file() and HAS_READER_SAMPLES and all(g.is_file() for g in _GATE_LEDGERS)
)

NEEDS_HYSER = "requires HySER raw data at $EMG_DATA_ROOT/hyser_confirmation"
NEEDS_HYSER_SMOKE = "requires HySER smoke recording at $EMG_DATA_ROOT/hyser_confirmation/smoke"
NEEDS_RESERVE = "requires the private evaluation-reserve manifest (not redistributed)"
NEEDS_READER_SAMPLES = "requires raw reader samples at $EMG_DATA_ROOT/reader_samples"
NEEDS_WORKSPACE = (
    "development-workspace preservation check: requires the original workspace snapshot, "
    "raw reader samples and Completion_Gate ledgers (not redistributed)"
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
    from hyser_data import EXPECTED_RESERVE_SHA256  # noqa: WPS433 (path set by caller)

    testcase.assertEqual(committed_reserve_sha256(), EXPECTED_RESERVE_SHA256)
    if HAS_RESERVE_MANIFEST:
        testcase.assertEqual(sha256_of(RESERVE_MANIFEST), EXPECTED_RESERVE_SHA256)
