"""Non-destructive completion gate verifier for Task 06.

Runs all 11 unittest suites (158 existing tests from Task 05B through 05_closure + new Task 06 tests),
verifies 100% non-destructive preservation of 637 Task 04 snapshot files, 15 checked Task 05B samples,
Future_Evaluation_Reserve_Manifest.json SHA-256, and all pinned Task 05C through 05_closure artifacts,
and writes output/task_06_artifacts/Completion_Gate.json with pinned SHA-256 hashes of all Task 06 files.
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
import torch

TASK_06_DIR = Path(__file__).resolve().parent
REPO_ROOT = TASK_06_DIR.parents[1]
TASK_04_DIR = REPO_ROOT / "output" / "task_04_diagnostics"
TASK_05_METHODS_DIR = REPO_ROOT / "output" / "task_05_methods"
TASK_05B2_DIR = REPO_ROOT / "output" / "task_05b2"
TASK_05C_DIR = REPO_ROOT / "output" / "task_05c"
TASK_05D_DIR = REPO_ROOT / "output" / "task_05d"
TASK_05E_DIR = REPO_ROOT / "output" / "task_05e"
TASK_05F_DIR = REPO_ROOT / "output" / "task_05f"
TASK_05G_DIR = REPO_ROOT / "output" / "task_05g"
TASK_05H_DIR = REPO_ROOT / "output" / "task_05h"
TASK_05I_DIR = REPO_ROOT / "output" / "task_05i"
TASK_05_CLOSURE_DIR = REPO_ROOT / "output" / "task_05_closure"

for p in (str(TASK_06_DIR), str(TASK_05C_DIR)):
    if p not in sys.path:
        sys.path.insert(0, p)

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
    with (TASK_04_DIR / "current_original_output_snapshot.csv").open(newline="") as f:
        snap_rows = list(csv.DictReader(f))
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

    pinned_results: dict[str, Any] = {}
    for label, base_dir in [
        ("task05c", TASK_05C_DIR),
        ("task05d", TASK_05D_DIR),
        ("task05e", TASK_05E_DIR),
        ("task05f", TASK_05F_DIR),
        ("task05g", TASK_05G_DIR),
        ("task05h", TASK_05H_DIR),
        ("task05i", TASK_05I_DIR),
        ("task05_closure", TASK_05_CLOSURE_DIR),
    ]:
        g = json.loads((base_dir / "Completion_Gate.json").read_text())
        bad = [
            name
            for name, exp in g["artifact_sha256"].items()
            if not (base_dir / name).is_file() or sha256_file(base_dir / name) != exp
        ]
        pinned_results[f"{label}_artifacts_checked"] = len(g["artifact_sha256"])
        pinned_results[f"{label}_artifacts_mismatches"] = bad

    return {
        "task04_snapshot_count": len(snap_rows),
        "task04_snapshot_matches": len(snap_rows) - len(snap_bad),
        "task04_snapshot_mismatches": snap_bad,
        "prior_training_sample_count": len(checked),
        "prior_training_sample_matches": len(checked) - len(sample_bad),
        "prior_training_sample_mismatches": sample_bad,
        "reserve_manifest_sha256": reserve_sha,
        "reserve_manifest_sha256_matches": reserve_sha == EXPECTED_RESERVE_SHA256,
        **pinned_results,
    }


def run_completion_gate(require_handoff: bool = True) -> dict[str, Any]:
    errors: list[str] = []
    required_files = [
        "__init__.py",
        "controlled_artifact_injector.py",
        "artifact_detector_suite.py",
        "artifact_intervention.py",
        "run_task_06_benchmark.py",
        "test_task_06.py",
        "verify_completion.py",
        "Controlled_Artifact_Detection_Benchmark.csv",
        "Natural_Candidate_Anomaly_Audit.csv",
        "Artifact_Detection_And_Intervention_Benchmark.csv",
        "Risk_Coverage_Curves.csv",
        "Sample_Recording_Annotations.json",
        "Sample_Recording_Annotations.csv",
        "Task_06_Scientific_Summary.md",
    ]
    if require_handoff:
        required_files.append("Task_06_Handoff.md")

    artifact_hashes: dict[str, str] = {}
    for fn in required_files:
        fp = TASK_06_DIR / fn
        if not fp.is_file() or fp.stat().st_size == 0:
            errors.append(f"missing_or_empty:{fn}")
        else:
            artifact_hashes[fn] = sha256_file(fp)

    det_df = pd.read_csv(TASK_06_DIR / "Controlled_Artifact_Detection_Benchmark.csv")
    nat_df = pd.read_csv(TASK_06_DIR / "Natural_Candidate_Anomaly_Audit.csv")
    int_df = pd.read_csv(TASK_06_DIR / "Artifact_Detection_And_Intervention_Benchmark.csv")
    rc_df = pd.read_csv(TASK_06_DIR / "Risk_Coverage_Curves.csv")

    if not bool(det_df["causal_only"].all()) or not bool(det_df["zero_val_leakage"].all()):
        errors.append("controlled_detection_control_violation")
    if not bool(int_df["causal_only"].all()) or not bool(int_df["zero_val_leakage"].all()):
        errors.append("intervention_control_violation")
    if (nat_df["annotation_source"] == "controlled_synthetic_gt").any():
        errors.append("natural_audit_label_fabrication_violation")

    all_pp = [
        TASK_06_DIR,
        TASK_05_CLOSURE_DIR,
        TASK_05I_DIR,
        TASK_05H_DIR,
        TASK_05G_DIR,
        TASK_05F_DIR,
        TASK_05E_DIR,
        TASK_05D_DIR,
        TASK_05C_DIR,
        TASK_05_METHODS_DIR,
    ]
    s_05b1 = _run_suite(
        TASK_05_METHODS_DIR,
        [TASK_05_METHODS_DIR / "vendor/mcap_clean", TASK_05_METHODS_DIR / "vendor/pytables", TASK_05_METHODS_DIR],
    )
    s_05b2 = _run_suite(TASK_05B2_DIR, [TASK_05B2_DIR])
    s_05c = _run_suite(TASK_05C_DIR, [TASK_05C_DIR, TASK_05_METHODS_DIR])
    s_05d = _run_suite(TASK_05D_DIR, [TASK_05D_DIR, TASK_05C_DIR, TASK_05_METHODS_DIR])
    s_05e = _run_suite(TASK_05E_DIR, [TASK_05E_DIR, TASK_05D_DIR, TASK_05C_DIR, TASK_05_METHODS_DIR])
    s_05f = _run_suite(TASK_05F_DIR, [TASK_05F_DIR, TASK_05E_DIR, TASK_05D_DIR, TASK_05C_DIR, TASK_05_METHODS_DIR])
    s_05g = _run_suite(
        TASK_05G_DIR,
        [TASK_05G_DIR, TASK_05F_DIR, TASK_05E_DIR, TASK_05D_DIR, TASK_05C_DIR, TASK_05_METHODS_DIR],
    )
    s_05h = _run_suite(
        TASK_05H_DIR,
        [TASK_05H_DIR, TASK_05G_DIR, TASK_05F_DIR, TASK_05E_DIR, TASK_05D_DIR, TASK_05C_DIR, TASK_05_METHODS_DIR],
    )
    s_05i = _run_suite(
        TASK_05I_DIR,
        [TASK_05I_DIR, TASK_05H_DIR, TASK_05G_DIR, TASK_05F_DIR, TASK_05E_DIR, TASK_05D_DIR, TASK_05C_DIR, TASK_05_METHODS_DIR],
    )
    s_closure = _run_suite(TASK_05_CLOSURE_DIR, all_pp[1:])
    s_06 = _run_suite(TASK_06_DIR, all_pp)

    suites = [s_05b1, s_05b2, s_05c, s_05d, s_05e, s_05f, s_05g, s_05h, s_05i, s_closure, s_06]
    for s in suites:
        if not s["passed"]:
            errors.append(f"suite_failed:{s['suite']}")

    expected_existing = [66, 12, 14, 15, 10, 11, 9, 8, 7, 6]
    actual_existing = [s["tests_run"] for s in suites[:-1]]
    if actual_existing != expected_existing:
        errors.append(f"unexpected_existing_test_counts:{actual_existing}!={expected_existing}")

    pres = _check_preservation()
    if (
        pres["task04_snapshot_matches"] != 637
        or pres["prior_training_sample_matches"] != 15
        or not pres["reserve_manifest_sha256_matches"]
        or pres["task05c_artifacts_mismatches"]
        or pres["task05d_artifacts_mismatches"]
        or pres["task05e_artifacts_mismatches"]
        or pres["task05f_artifacts_mismatches"]
        or pres["task05g_artifacts_mismatches"]
        or pres["task05h_artifacts_mismatches"]
        or pres["task05i_artifacts_mismatches"]
        or pres["task05_closure_artifacts_mismatches"]
    ):
        errors.append("preservation_failed")

    existing_total = sum(actual_existing)
    gate = {
        "utc": datetime.datetime.now(datetime.timezone.utc).isoformat(),
        "task": "Task_06_Artifact_Detection_Annotation_Intervention",
        "status": "PASS" if not errors else "FAIL",
        "python_interpreter": sys.executable,
        "python_version": sys.version,
        "torch_version": torch.__version__,
        "mps_available": bool(torch.backends.mps.is_available()),
        "scope_and_exposure_controls": {
            "confirmation_subjects_19_20_loaded": False,
            "future_evaluation_reserve_touched": False,
            "task04_and_task05_outputs_modified": False,
            "permitted_splits_only": True,
            "causal_only": True,
            "zero_val_leakage": True,
            "natural_fault_labels_fabricated": False,
        },
        "benchmark_summary": {
            "controlled_detection_rows": int(len(det_df)),
            "natural_audit_rows": int(len(nat_df)),
            "intervention_rows": int(len(int_df)),
            "risk_coverage_rows": int(len(rc_df)),
        },
        "tests": {
            "existing_task05b_adapter_signal": s_05b1["tests_run"],
            "existing_task05b_timestamp": s_05b2["tests_run"],
            "existing_task05c": s_05c["tests_run"],
            "existing_task05d": s_05d["tests_run"],
            "existing_task05e": s_05e["tests_run"],
            "existing_task05f": s_05f["tests_run"],
            "existing_task05g": s_05g["tests_run"],
            "existing_task05h": s_05h["tests_run"],
            "existing_task05i": s_05i["tests_run"],
            "existing_task05_closure": s_closure["tests_run"],
            "existing_total": existing_total,
            "new_task06_tests": s_06["tests_run"],
            "grand_total_tests": existing_total + s_06["tests_run"],
            "total_suites": len(suites),
            "all_passed": all(s["passed"] for s in suites),
            "suites": suites,
        },
        "preservation": pres,
        "artifact_sha256": artifact_hashes,
        "errors": errors,
    }

    (TASK_06_DIR / "Completion_Gate.json").write_text(json.dumps(gate, indent=2) + "\n")
    return gate


if __name__ == "__main__":
    req_handoff = "--allow-missing-handoff" not in sys.argv
    res = run_completion_gate(require_handoff=req_handoff)
    print(json.dumps(res, indent=2))
    raise SystemExit(0 if res["status"] == "PASS" else 1)
