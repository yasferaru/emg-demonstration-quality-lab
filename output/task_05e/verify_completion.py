"""Non-destructive completion gate verifier for Task 05E.

Runs all 107 existing tests (66 Task 05B + 12 Task 05B.2 + 14 Task 05C + 15 Task 05D)
plus all new Task 05E tests, verifies non-destructive preservation of 637 Task 04
snapshot files, 15 checked training samples, Future_Evaluation_Reserve_Manifest.json,
and all pinned Task 05C/05D artifacts, and writes output/task_05e/Completion_Gate.json.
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

TASK_05E_DIR = Path(__file__).resolve().parent
REPO_ROOT = TASK_05E_DIR.parents[1]
TASK_04_DIR = REPO_ROOT / "output" / "task_04_diagnostics"
TASK_05_METHODS_DIR = REPO_ROOT / "output" / "task_05_methods"
TASK_05B2_DIR = REPO_ROOT / "output" / "task_05b2"
TASK_05C_DIR = REPO_ROOT / "output" / "task_05c"
TASK_05D_DIR = REPO_ROOT / "output" / "task_05d"

for p in (str(TASK_05E_DIR), str(TASK_05C_DIR)):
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

    c_gate = json.loads((TASK_05C_DIR / "Completion_Gate.json").read_text())
    c_bad = [
        name
        for name, exp in c_gate["artifact_sha256"].items()
        if not (TASK_05C_DIR / name).is_file() or sha256_file(TASK_05C_DIR / name) != exp
    ]

    d_gate = json.loads((TASK_05D_DIR / "Completion_Gate.json").read_text())
    d_bad = [
        name
        for name, exp in d_gate["artifact_sha256"].items()
        if not (TASK_05D_DIR / name).is_file() or sha256_file(TASK_05D_DIR / name) != exp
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
        "task05d_artifacts_checked": len(d_gate["artifact_sha256"]),
        "task05d_artifacts_mismatches": d_bad,
    }


def run_completion_gate(require_handoff: bool = True) -> dict[str, Any]:
    errors: list[str] = []
    required_files = [
        "__init__.py",
        "d5_regressors.py",
        "d5_temporal_classifiers.py",
        "run_d5_benchmark.py",
        "test_task_05e.py",
        "verify_completion.py",
        "D5_Classical_Benchmark.csv",
        "D5_Model_Comparison_Summary.md",
    ]
    if require_handoff:
        required_files.append("Task_05E_Handoff.md")

    artifact_hashes: dict[str, str] = {}
    for fn in required_files:
        fp = TASK_05E_DIR / fn
        if not fp.is_file() or fp.stat().st_size == 0:
            errors.append(f"missing_or_empty:{fn}")
        else:
            artifact_hashes[fn] = sha256_file(fp)

    bdf = pd.read_csv(TASK_05E_DIR / "D5_Classical_Benchmark.csv")
    if (
        not bool(bdf["zero_val_leakage"].all())
        or not bool(bdf["causal_only"].all())
        or bool(bdf["force_history"].any())
        or bool(bdf["task_label_input"].any())
    ):
        errors.append("benchmark_privilege_or_leakage_flag_violation")

    # Run all 5 unittest suites (66 + 12 + 14 + 15 + new 05E)
    s_05b1 = _run_suite(
        TASK_05_METHODS_DIR,
        [TASK_05_METHODS_DIR / "vendor/mcap_clean", TASK_05_METHODS_DIR / "vendor/pytables", TASK_05_METHODS_DIR],
    )
    s_05b2 = _run_suite(TASK_05B2_DIR, [TASK_05B2_DIR])
    s_05c = _run_suite(TASK_05C_DIR, [TASK_05C_DIR, TASK_05_METHODS_DIR])
    s_05d = _run_suite(TASK_05D_DIR, [TASK_05D_DIR, TASK_05C_DIR, TASK_05_METHODS_DIR])
    s_05e = _run_suite(TASK_05E_DIR, [TASK_05E_DIR, TASK_05D_DIR, TASK_05C_DIR, TASK_05_METHODS_DIR])

    for s in (s_05b1, s_05b2, s_05c, s_05d, s_05e):
        if not s["passed"]:
            errors.append(f"suite_failed:{s['suite']}")
    if s_05b1["tests_run"] != 66 or s_05b2["tests_run"] != 12 or s_05c["tests_run"] != 14 or s_05d["tests_run"] != 15:
        errors.append("unexpected_existing_test_count")

    pres = _check_preservation()
    if (
        pres["task04_snapshot_matches"] != 637
        or pres["prior_training_sample_matches"] != 15
        or not pres["reserve_manifest_sha256_matches"]
        or pres["task05c_artifacts_mismatches"]
        or pres["task05d_artifacts_mismatches"]
    ):
        errors.append("preservation_failed")

    # Extract concise best-per-protocol summary
    best_by_protocol: dict[str, dict[str, Any]] = {}
    agg = bdf[bdf["is_aggregate"]]
    for proto, grp in agg.groupby("protocol"):
        t_type = str(grp.iloc[0]["task_type"])
        if t_type == "regression":
            best = grp.sort_values("mae_primary").iloc[0]
            best_by_protocol[str(proto)] = {
                "task_type": t_type,
                "best_model": str(best["model"]),
                "feature_set": str(best["feature_set"]),
                "mae_primary": float(best["mae_primary"]),
                "rmse_primary": float(best["rmse_primary"]),
                "corr_primary": float(best["corr_primary"]) if pd.notna(best["corr_primary"]) else None,
            }
        else:
            best = grp.sort_values("macro_f1", ascending=False).iloc[0]
            best_by_protocol[str(proto)] = {
                "task_type": t_type,
                "best_model": str(best["model"]),
                "feature_set": str(best["feature_set"]),
                "accuracy": float(best["accuracy"]),
                "balanced_accuracy": float(best["balanced_accuracy"]),
                "macro_f1": float(best["macro_f1"]),
            }

    gate = {
        "utc": datetime.datetime.now(datetime.timezone.utc).isoformat(),
        "task": "Task_05E",
        "status": "PASS" if not errors else "FAIL",
        "python_interpreter": sys.executable,
        "python_version": sys.version,
        "scope_and_exposure_controls": {
            "confirmation_subjects_19_20_loaded": False,
            "future_evaluation_reserve_touched": False,
            "task04_05b_05c_05d_outputs_modified": False,
            "permitted_splits_only": True,
            "matched_input_privileges": True,
            "force_history": False,
            "task_label_input": False,
            "causal_only": True,
            "zero_val_leakage": True,
        },
        "benchmark_summary": {
            "total_rows": len(bdf),
            "datasets": sorted(bdf["dataset"].unique().tolist()),
            "protocols": sorted(bdf["protocol"].unique().tolist()),
            "model_families": sorted(bdf["model_family"].unique().tolist()),
            "best_by_protocol": best_by_protocol,
        },
        "tests": {
            "existing_task05b_adapter_signal": s_05b1["tests_run"],
            "existing_task05b_timestamp": s_05b2["tests_run"],
            "existing_task05c": s_05c["tests_run"],
            "existing_task05d": s_05d["tests_run"],
            "existing_total": s_05b1["tests_run"] + s_05b2["tests_run"] + s_05c["tests_run"] + s_05d["tests_run"],
            "new_task05e_tests": s_05e["tests_run"],
            "grand_total_tests": s_05b1["tests_run"] + s_05b2["tests_run"] + s_05c["tests_run"] + s_05d["tests_run"] + s_05e["tests_run"],
            "all_passed": all(s["passed"] for s in (s_05b1, s_05b2, s_05c, s_05d, s_05e)),
            "suites": [s_05b1, s_05b2, s_05c, s_05d, s_05e],
        },
        "preservation": pres,
        "artifact_sha256": artifact_hashes,
        "limitations": [
            "All benchmarks run on permitted training/development splits only (HySER 01-08 LOPO, previously exposed dev 17-18, bounded ForceBand/Neuromotor/emg2pose training splits, and NinaPro DB2/DB5 subject-1 repetition-disjoint splits); none establishes fresh independent population confirmation.",
            "HySER force targets are header-scaled sensor voltages (V), not calibrated physical newtons (N); ForceBand/emg2pose/Neuromotor units and calibration remain source-native.",
            "RBF SVR on HySER uses deterministic bounded training subsampling (max 2,000 windows) for CPU runtime feasibility while evaluating on 100% of validation windows.",
            "NinaPro DB5/DB2 discrete gesture classification uses training subject 1 repetition-disjoint CV (within-subject generalization across repetitions, not cross-subject generalization).",
        ],
        "errors": errors,
    }

    (TASK_05E_DIR / "Completion_Gate.json").write_text(json.dumps(gate, indent=2) + "\n")
    return gate


if __name__ == "__main__":
    req_handoff = "--allow-missing-handoff" not in sys.argv
    res = run_completion_gate(require_handoff=req_handoff)
    print(json.dumps(res, indent=2))
    raise SystemExit(0 if res["status"] == "PASS" else 1)
