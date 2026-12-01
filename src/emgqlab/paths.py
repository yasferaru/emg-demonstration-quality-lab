"""Filesystem locations used across the package.

Committed outputs live in ``results/`` (tables) and ``reports/`` (write-ups).

Third-party raw data and private files are never committed. Point
``EMG_DATA_ROOT`` at a directory laid out as::

    $EMG_DATA_ROOT/
      hyser_confirmation/    HySER 2.0.0 derived trials + frozen manifest
      reader_samples/        bounded training samples (ForceBand, emg2pose, NinaPro, ...)
      timestamp_samples/     EMG-1 / Neuromotor files used for timestamp checks
      task_04_diagnostics/   historical HySER diagnostics (Ridge reconciliation)
      vendor/                vendored readers (e.g. pytables for putEMG)
      private/               Future_Evaluation_Reserve_Manifest.json (never shared)

Without ``EMG_DATA_ROOT`` the original development-workspace locations under
``output/`` (git-ignored) are used.
"""
from __future__ import annotations

import os
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[2]

RESULTS_DIR = REPO_ROOT / "results"
RESULTS_METHODS = RESULTS_DIR / "methods"
RESULTS_SHIFT = RESULTS_DIR / "shift"
RESULTS_QUALITY = RESULTS_DIR / "quality"
RESULTS_FUSION = RESULTS_DIR / "fusion"
RESULTS_CURATION = RESULTS_DIR / "curation"
RESULTS_DATA_AUDIT = RESULTS_DIR / "data_audit"
REPORTS_DIR = REPO_ROOT / "reports"

# Original development workspace (git-ignored; only present on the author's machine).
LEGACY_OUTPUT_DIR = REPO_ROOT / "output"

_env_root = os.environ.get("EMG_DATA_ROOT")
EMG_DATA_ROOT = Path(_env_root).expanduser() if _env_root else None


def _data(subdir: str, legacy: Path) -> Path:
    return EMG_DATA_ROOT / subdir if EMG_DATA_ROOT else legacy


HYSER_DIR = _data("hyser_confirmation", LEGACY_OUTPUT_DIR / "benchmark" / "hyser_confirmation")
READER_SAMPLES_DIR = _data("reader_samples", LEGACY_OUTPUT_DIR / "task_05_methods" / "reader_samples")
TIMESTAMP_SAMPLES_DIR = _data("timestamp_samples", LEGACY_OUTPUT_DIR / "task_05b2")
DEV_DIAGNOSTICS_DIR = _data("task_04_diagnostics", LEGACY_OUTPUT_DIR / "task_04_diagnostics")
VENDOR_DIR = _data("vendor", LEGACY_OUTPUT_DIR / "task_05_methods" / "vendor")
PRIVATE_DIR = _data("private", LEGACY_OUTPUT_DIR / "task_05_methods")

RESERVE_MANIFEST = PRIVATE_DIR / "Future_Evaluation_Reserve_Manifest.json"
RESERVE_SHA256_FILE = RESULTS_DATA_AUDIT / "reserve_manifest.sha256"
WORKSPACE_SNAPSHOT = DEV_DIAGNOSTICS_DIR / "current_original_output_snapshot.csv"


def ensure_output_dirs() -> None:
    """Create the results/ and reports/ folders that benchmark runners write into."""
    for d in (RESULTS_METHODS, RESULTS_SHIFT, RESULTS_QUALITY, RESULTS_FUSION, RESULTS_CURATION,
              RESULTS_DATA_AUDIT, REPORTS_DIR):
        d.mkdir(parents=True, exist_ok=True)
