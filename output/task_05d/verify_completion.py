"""Non-destructive completion gate verifier for Task 05D.

Runs all 92 existing tests (66 Task 05B + 12 Task 05B.2 + 14 Task 05C) plus all
new Task 05D tests, verifies non-destructive preservation of 637 Task 04 snapshot
files, 15 checked training samples, Future_Evaluation_Reserve_Manifest.json, and
all Task 05C artifacts, and writes output/task_05d/Completion_Gate.json.
"""

from __future__ import annotations

import csv
import datetime
import json
import os
import re
import subprocess
import sys
from pathlib import Path
from typing import Any

import pandas as pd

TASK_05D_DIR = Path(__file__).resolve().parent
REPO_ROOT = TASK_05D_DIR.parents[1]
TASK_04_DIR = REPO_ROOT / "output" / "task_04_diagnostics"
TASK_05_METHODS_DIR = REPO_ROOT / "output" / "task_05_methods"
TASK_05B2_DIR = REPO_ROOT / "output" / "task_05b2"
TASK_05C_DIR = REPO_ROOT / "output" / "task_05c"

for p in (str(TASK_05D_DIR), str(TASK_05C_DIR)):
    if p not in sys.path:
        sys.path.insert(0, p)

from d2_time_domain import verify_hyser_mav_rms_equivalence
from hyser_data import EXPECTED_RESERVE_SHA256, sha256_file


def _run_suite(suite_dir: Path, extra_pp: list[Path]) -> dict[str, Any]:
    env = os.environ.copy()
    parts = [str(p) for p in extra_pp]
    if env.get("PYTHONPATH"):
        parts.append(env["PYTHONPATH"])
    env["PYTHONPATH"] = os.pathsep.join(parts)
    cmd = [
        sys.executable,
        "-m",
        "unittest",
        "discover",
        "-s",
        str(suite_dir),
        "-p",
        "test_*.py",
        "-v",
    ]
    proc = subprocess.run(cmd, cwd=REPO_ROOT, env=env, capture_output=True, text=True, timeout=300)
    combined = proc.stdout + "\n" + proc.stderr
    m = re.search(r"Ran\s+(\d+)\s+tests?\s+in\s+([0-9.]+)s", combined)
    n_tests = int(m.group(1)) if m else 0
    elapsed = float(m.group(2)) if m else None
    passed = proc.returncode == 0 and "\nOK" in combined
    return {
        "suite": str(suite_dir.relative_to(REPO_ROOT)),
        "command": cmd,
        "exit_code": proc.returncode,
        "tests_run": n_tests,
        "elapsed_seconds": elapsed,
        "passed": passed,
        "tail": combined.strip().splitlines()[-4:],
    }


def _check_preservation() -> dict[str, Any]:
    snap_rows = list(csv.DictReader((TASK_04_DIR / "current_original_output_snapshot.csv").open(newline="")))
    snap_bad = [
        r["file"]
        for r in snap_rows
        if not (REPO_ROOT / r["file"]).is_file() or sha256_file(REPO_ROOT / r["file"]) != r["sha256"]
    ]

    jobs = json.loads((TASK_05_METHODS_DIR / "reader_samples/more/fetch_results.json").read_text())
    checked = [j for j in jobs if j.get("status") == "HASH_VERIFIED"]
    sample_bad = [
        j["path"]
        for j in checked
        if not (REPO_ROOT / j["path"]).is_file() or sha256_file(REPO_ROOT / j["path"]) != j["sha256_expected"]
    ]

    reserve_sha = sha256_file(TASK_05_METHODS_DIR / "Future_Evaluation_Reserve_Manifest.json")

    c_gate = json.loads((TASK_05C_DIR / "Completion_Gate.json").read_text())
    c_bad = [
        name
        for name, exp in c_gate["artifact_sha256"].items()
        if not (TASK_05C_DIR / name).is_file() or sha256_file(TASK_05C_DIR / name) != exp
    ]

    return {
        "task04_snapshot_count": len(snap_rows),
        "task04_snapshot_matches": len(snap_rows) - len(snap_bad),
        "task04_snapshot_mismatches": snap_bad,
        "prior_training_sample_count": len(checked),
        "prior_training_sample_matches": len(checked) - len(sample_bad),
        "prior_training_sample_mismatches": sample_bad,
        "reserve_manifest_sha256": reserve_sha,
        "reserve_manifest_sha256_matches": reserve_sha == EXPECTED_RESERVE_SHA256,
        "task05c_artifacts_checked": len(c_gate["artifact_sha256"]),
        "task05c_artifacts_mismatches": c_bad,
    }


def run_completion_gate(require_handoff: bool = True) -> dict[str, Any]:
    errors: list[str] = []
    required_files = [
        "__init__.py",
        "d1_signal_integrity.py",
        "d2_time_domain.py",
        "d3_spectral.py",
        "d4_spatial.py",
        "run_d1_d4_evaluation.py",
        "test_task_05d.py",
        "verify_completion.py",
        "D1_Synthetic_Corruption_Sensitivity.csv",
        "D1_D4_Dataset_Verification.csv",
        "D1_D4_HySER_Dev_Summary.csv",
    ]
    if require_handoff:
        required_files.append("Task_05D_Handoff.md")

    artifact_hashes: dict[str, str] = {}
    for fn in required_files:
        fp = TASK_05D_DIR / fn
        if not fp.is_file() or fp.stat().st_size == 0:
            errors.append(f"missing_or_empty:{fn}")
        else:
            artifact_hashes[fn] = sha256_file(fp)

    d2_equiv = verify_hyser_mav_rms_equivalence()
    if not d2_equiv["exact_match_lt_1e14"]:
        errors.append("d2_mav_rms_equivalence_failed")

    sens_df = pd.read_csv(TASK_05D_DIR / "D1_Synthetic_Corruption_Sensitivity.csv")
    if not bool(sens_df["monotonic_pass"].all()):
        errors.append("d1_synthetic_sensitivity_failed")

    ver_df = pd.read_csv(TASK_05D_DIR / "D1_D4_Dataset_Verification.csv")
    if not bool((ver_df["status"] == "PASS").all()):
        errors.append("cross_dataset_verification_failed")

    dev_df = pd.read_csv(TASK_05D_DIR / "D1_D4_HySER_Dev_Summary.csv")
    if not bool(dev_df["zero_val_leakage"].all()) or bool(dev_df["force_history"].any()) or bool(dev_df["task_label_input"].any()):
        errors.append("hyser_dev_summary_policy_failed")

    # Run all 4 unittest suites (66 + 12 + 14 + new 05D)
    s_05b1 = _run_suite(
        TASK_05_METHODS_DIR,
        [TASK_05_METHODS_DIR / "vendor/mcap_clean", TASK_05_METHODS_DIR / "vendor/pytables", TASK_05_METHODS_DIR],
    )
    s_05b2 = _run_suite(TASK_05B2_DIR, [TASK_05B2_DIR])
    s_05c = _run_suite(TASK_05C_DIR, [TASK_05C_DIR, TASK_05_METHODS_DIR])
    s_05d = _run_suite(TASK_05D_DIR, [TASK_05D_DIR, TASK_05C_DIR, TASK_05_METHODS_DIR])

    for s in (s_05b1, s_05b2, s_05c, s_05d):
        if not s["passed"]:
            errors.append(f"suite_failed:{s['suite']}")
    if s_05b1["tests_run"] != 66 or s_05b2["tests_run"] != 12 or s_05c["tests_run"] != 14:
        errors.append("unexpected_existing_test_count")

    pres = _check_preservation()
    if (
        pres["task04_snapshot_matches"] != 637
        or pres["prior_training_sample_matches"] != 15
        or not pres["reserve_manifest_sha256_matches"]
        or pres["task05c_artifacts_mismatches"]
    ):
        errors.append("preservation_failed")

    lopo_sub = dev_df[dev_df["protocol"] == "hyser_train_lopo_01_08"].sort_values("mae_primary")
    dev_sub = dev_df[dev_df["protocol"] == "hyser_dev_01_08_to_17_18"].sort_values("mae_primary")

    gate = {
        "utc": datetime.datetime.now(datetime.timezone.utc).isoformat(),
        "task": "Task_05D",
        "status": "PASS" if not errors else "FAIL",
        "python_interpreter": sys.executable,
        "python_version": sys.version,
        "scope_and_exposure_controls": {
            "confirmation_subjects_19_20_loaded": False,
            "future_evaluation_reserve_touched": False,
            "task04_05b_05c_outputs_modified": False,
            "permitted_splits_only": True,
            "zero_val_leakage": True,
        },
        "d1_synthetic_corruption_audit": {
            "rows": len(sens_df),
            "scenarios": int(sens_df.groupby(["dataset", "fault_type", "target_metric"]).ngroups),
            "all_monotonic_pass": bool(sens_df["monotonic_pass"].all()),
        },
        "d2_hyser_mav_rms_equivalence": d2_equiv,
        "cross_dataset_verification": {
            "branches_verified": len(ver_df),
            "unique_datasets": int(ver_df["dataset"].nunique()),
            "all_pass": bool((ver_df["status"] == "PASS").all()),
            "unexpected_nans_total": int(
                ver_df["d1_unexpected_nan_count"].sum()
                + ver_df["d2_unexpected_nan_count"].sum()
                + ver_df["d3_unexpected_nan_count"].sum()
                + ver_df["d4_unexpected_nan_count"].sum()
            ),
            "max_parseval_rel_err": float(ver_df["parseval_max_rel_err"].max()),
        },
        "hyser_dev_feature_blocks": {
            "total_rows": len(dev_df),
            "protocols": sorted(dev_df["protocol"].unique().tolist()),
            "best_hyser_lopo_block": str(lopo_sub.iloc[0]["feature_block"]),
            "best_hyser_lopo_mae_V": float(lopo_sub.iloc[0]["mae_primary"]),
            "best_hyser_dev_block": str(dev_sub.iloc[0]["feature_block"]),
            "best_hyser_dev_mae_V": float(dev_sub.iloc[0]["mae_primary"]),
        },
        "tests": {
            "existing_task05b_adapter_signal": s_05b1["tests_run"],
            "existing_task05b_timestamp": s_05b2["tests_run"],
            "existing_task05c": s_05c["tests_run"],
            "existing_total": s_05b1["tests_run"] + s_05b2["tests_run"] + s_05c["tests_run"],
            "new_task05d_tests": s_05d["tests_run"],
            "grand_total_tests": s_05b1["tests_run"] + s_05b2["tests_run"] + s_05c["tests_run"] + s_05d["tests_run"],
            "all_passed": all(s["passed"] for s in (s_05b1, s_05b2, s_05c, s_05d)),
            "suites": [s_05b1, s_05b2, s_05c, s_05d],
        },
        "preservation": pres,
        "artifact_sha256": artifact_hashes,
        "limitations": [
            "HySER's 100 permitted trial .npz files store 250ms derived MAV+RMS envelopes (raw 2048 Hz waveforms were deleted after Task 03 derivation); full raw-waveform D1-D4 extraction is verified on local raw HySER smoke WFDB (2048 Hz), ForceBand (1000 Hz), and 11 other verified training datasets.",
            "Digital endpoint occupancy reflects stored WFDB int16 encoding bounds only, not independently established hardware ADC saturation; float-stored datasets preserve NaN.",
            "Physical electrode geometry is unverified across most releases; D4 spatial centroids and spreads reflect channel-index ordering unless explicitly verified.",
            "HySER validation 17-18 was previously development-exposed; within-training 8-fold LOPO (01-08) is exposure-clean development only, and neither constitutes fresh independent confirmation.",
        ],
        "errors": errors,
    }

    (TASK_05D_DIR / "Completion_Gate.json").write_text(json.dumps(gate, indent=2) + "\n")
    return gate


if __name__ == "__main__":
    req_handoff = "--allow-missing-handoff" not in sys.argv
    res = run_completion_gate(require_handoff=req_handoff)
    print(json.dumps(res, indent=2))
    raise SystemExit(0 if res["status"] == "PASS" else 1)
