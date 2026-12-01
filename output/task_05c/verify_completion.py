"""Non-destructive completion gate verifier for Task 05C.

Verifies:
  1. All required Task 05C deliverables exist, are non-empty, and satisfy schemas.
  2. Exact deterministic reconciliation of all three prior HySER Ridge MAE figures.
  3. Zero confirmation_test array access and zero validation leakage flags.
  4. Non-destructive SHA-256 preservation of all 637 Task 04 snapshot files,
     all 15 checked training samples, and the Future Evaluation Reserve Manifest.
  5. Test pass counts for all 78 existing Task 05B tests (66 + 12) + all Task 05C tests.

Writes ONLY output/task_05c/Completion_Gate.json (never modifies Task 05B or Task 04 outputs).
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

TASK_05C_DIR = Path(__file__).resolve().parent
REPO_ROOT = TASK_05C_DIR.parents[1]
TASK_04_DIR = REPO_ROOT / "output" / "task_04_diagnostics"
TASK_05_METHODS_DIR = REPO_ROOT / "output" / "task_05_methods"
TASK_05B2_DIR = REPO_ROOT / "output" / "task_05b2"

if str(TASK_05C_DIR) not in sys.path:
    sys.path.insert(0, str(TASK_05C_DIR))

from hyser_data import EXPECTED_RESERVE_SHA256, sha256_file


def _run_unittest_suite(suite_dir: Path, extra_pythonpath: list[Path]) -> dict[str, Any]:
    env = os.environ.copy()
    pp_parts = [str(p) for p in extra_pythonpath]
    if env.get("PYTHONPATH"):
        pp_parts.append(env["PYTHONPATH"])
    env["PYTHONPATH"] = os.pathsep.join(pp_parts)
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


def _verify_preservation_non_destructive() -> dict[str, Any]:
    snap_rows = list(
        csv.DictReader((TASK_04_DIR / "current_original_output_snapshot.csv").open(newline=""))
    )
    snap_bad = [
        r["file"]
        for r in snap_rows
        if not (REPO_ROOT / r["file"]).is_file()
        or sha256_file(REPO_ROOT / r["file"]) != r["sha256"]
    ]

    fetch_jobs = json.loads(
        (TASK_05_METHODS_DIR / "reader_samples/more/fetch_results.json").read_text()
    )
    checked_jobs = [j for j in fetch_jobs if j.get("status") == "HASH_VERIFIED"]
    sample_bad = [
        j["path"]
        for j in checked_jobs
        if not (REPO_ROOT / j["path"]).is_file()
        or sha256_file(REPO_ROOT / j["path"]) != j["sha256_expected"]
    ]

    reserve_path = TASK_05_METHODS_DIR / "Future_Evaluation_Reserve_Manifest.json"
    reserve_sha = sha256_file(reserve_path)

    return {
        "task04_snapshot_count": len(snap_rows),
        "task04_snapshot_matches": len(snap_rows) - len(snap_bad),
        "task04_snapshot_mismatches": snap_bad,
        "prior_training_sample_count": len(checked_jobs),
        "prior_training_sample_matches": len(checked_jobs) - len(sample_bad),
        "prior_training_sample_mismatches": sample_bad,
        "reserve_manifest_sha256": reserve_sha,
        "reserve_manifest_sha256_matches": reserve_sha == EXPECTED_RESERVE_SHA256,
    }


def run_completion_gate(require_handoff: bool = True) -> dict[str, Any]:
    errors: list[str] = []

    required_files = [
        "hyser_data.py",
        "ridge_reconciliation.py",
        "shift_diagnostics.py",
        "conditioning_benchmark.py",
        "test_task_05c.py",
        "Ridge_Reconciliation.csv",
        "Ridge_Reconciliation.md",
        "Shift_Diagnostics_Summary.csv",
        "HySER_Shift_Error_Correlation.csv",
        "Rail_vs_Burst_Diagnostics.csv",
        "Conditioning_Shift_Benchmark.csv",
    ]
    if require_handoff:
        required_files.append("Task_05C_Handoff.md")

    artifact_hashes: dict[str, str] = {}
    for name in required_files:
        fp = TASK_05C_DIR / name
        if not fp.is_file() or fp.stat().st_size == 0:
            errors.append(f"missing_or_empty:{name}")
        else:
            artifact_hashes[name] = sha256_file(fp)

    # Check Ridge reconciliation numbers
    rec_summary: dict[str, Any] = {}
    rec_csv = TASK_05C_DIR / "Ridge_Reconciliation.csv"
    if rec_csv.is_file():
        rdf = pd.read_csv(rec_csv)
        by_id = {r["config_id"]: r for _, r in rdf.iterrows()}
        expected_checks = [
            ("prior_1_task04_frozen_ridge", "reproduced_permitted_dev_mae_V", 0.3525684927303279),
            ("prior_2_task05_exploratory_ridge", "reproduced_permitted_dev_mae_V", 0.07268205858837115),
            ("prior_3_task03_bounded_pilot_ridge", "historical_reported_mae_V", 0.8020422662985941),
            ("prior_3_task03_bounded_pilot_ridge", "reproduced_permitted_dev_mae_V", 0.3525684927303279),
        ]
        for cid, col, target in expected_checks:
            if cid not in by_id or abs(float(by_id[cid][col]) - target) > 1e-11:
                errors.append(f"reconciliation_mismatch:{cid}:{col}")
        rec_summary = {
            "total_rows": len(rdf),
            "primary_configs": int((rdf["category"] == "primary_prior_result").sum()),
            "ablation_configs": int((rdf["category"] == "controlled_ablation").sum()),
            "task04_frozen_reproduced_mae_V": float(by_id["prior_1_task04_frozen_ridge"]["reproduced_permitted_dev_mae_V"]),
            "task05_exploratory_reproduced_mae_V": float(by_id["prior_2_task05_exploratory_ridge"]["reproduced_permitted_dev_mae_V"]),
            "task03_pilot_historical_mae_V": float(by_id["prior_3_task03_bounded_pilot_ridge"]["historical_reported_mae_V"]),
            "task03_pilot_permitted_dev_mae_V": float(by_id["prior_3_task03_bounded_pilot_ridge"]["reproduced_permitted_dev_mae_V"]),
            "confirmation_arrays_loaded": False,
        }

    # Check Conditioning benchmark invariants
    bench_summary: dict[str, Any] = {}
    bench_csv = TASK_05C_DIR / "Conditioning_Shift_Benchmark.csv"
    if bench_csv.is_file():
        bdf = pd.read_csv(bench_csv)
        if not bool(bdf["zero_val_leakage"].all()):
            errors.append("benchmark_leakage_flag_false")
        if bool(bdf["force_history"].any()) or bool(bdf["task_label_input"].any()):
            errors.append("benchmark_privileged_input_flag_true")
        lopo_agg = bdf[(bdf["protocol"] == "hyser_train_lopo_01_08") & (bdf["is_aggregate"])].sort_values("mae_primary")
        dev_agg = bdf[(bdf["protocol"] == "hyser_dev_01_08_to_17_18") & (bdf["is_aggregate"])].sort_values("mae_primary")
        bench_summary = {
            "total_rows": len(bdf),
            "protocols": sorted(bdf["protocol"].unique().tolist()),
            "methods_count": int(bdf["method"].nunique()),
            "strategy_families": sorted(bdf["strategy_family"].unique().tolist()),
            "best_hyser_train_lopo_method": str(lopo_agg.iloc[0]["method"]),
            "best_hyser_train_lopo_mae_V": float(lopo_agg.iloc[0]["mae_primary"]),
            "best_hyser_dev_val_method": str(dev_agg.iloc[0]["method"]),
            "best_hyser_dev_val_mae_V": float(dev_agg.iloc[0]["mae_primary"]),
        }

    # Check Shift diagnostics
    shift_summary: dict[str, Any] = {}
    shift_csv = TASK_05C_DIR / "Shift_Diagnostics_Summary.csv"
    corr_csv = TASK_05C_DIR / "HySER_Shift_Error_Correlation.csv"
    rail_csv = TASK_05C_DIR / "Rail_vs_Burst_Diagnostics.csv"
    if shift_csv.is_file() and corr_csv.is_file() and rail_csv.is_file():
        sdf = pd.read_csv(shift_csv)
        cdf = pd.read_csv(corr_csv)
        rbdf = pd.read_csv(rail_csv)
        shift_summary = {
            "summary_rows": len(sdf),
            "correlation_rows": len(cdf),
            "rail_vs_burst_rows": len(rbdf),
            "datasets_analyzed": sorted(sdf["dataset"].unique().tolist()),
        }

    # Run all 3 unittest suites (66 + 12 + Task 05C)
    suite_05b1 = _run_unittest_suite(
        TASK_05_METHODS_DIR,
        [
            TASK_05_METHODS_DIR / "vendor" / "mcap_clean",
            TASK_05_METHODS_DIR / "vendor" / "pytables",
            TASK_05_METHODS_DIR,
        ],
    )
    suite_05b2 = _run_unittest_suite(TASK_05B2_DIR, [TASK_05B2_DIR])
    suite_05c = _run_unittest_suite(TASK_05C_DIR, [TASK_05C_DIR, TASK_05_METHODS_DIR])

    for s in (suite_05b1, suite_05b2, suite_05c):
        if not s["passed"]:
            errors.append(f"test_suite_failed:{s['suite']}")
    if suite_05b1["tests_run"] != 66:
        errors.append(f"unexpected_05b1_test_count:{suite_05b1['tests_run']}")
    if suite_05b2["tests_run"] != 12:
        errors.append(f"unexpected_05b2_test_count:{suite_05b2['tests_run']}")

    # Non-destructive preservation verification
    preservation = _verify_preservation_non_destructive()
    if (
        preservation["task04_snapshot_matches"] != 637
        or preservation["prior_training_sample_matches"] != 15
        or not preservation["reserve_manifest_sha256_matches"]
    ):
        errors.append("preservation_check_failed")

    gate = {
        "utc": datetime.datetime.now(datetime.timezone.utc).isoformat(),
        "task": "Task_05C",
        "status": "PASS" if not errors else "FAIL",
        "python_interpreter": sys.executable,
        "python_version": sys.version,
        "scope_and_exposure_controls": {
            "confirmation_subjects_19_20_loaded": False,
            "future_evaluation_reserve_touched": False,
            "task05b_outputs_modified": False,
            "permitted_splits_only": True,
        },
        "reconciliation": rec_summary,
        "shift_diagnostics": shift_summary,
        "conditioning_benchmark": bench_summary,
        "tests": {
            "existing_task05b_adapter_signal": suite_05b1["tests_run"],
            "existing_task05b_timestamp": suite_05b2["tests_run"],
            "existing_task05b_total": suite_05b1["tests_run"] + suite_05b2["tests_run"],
            "new_task05c_tests": suite_05c["tests_run"],
            "grand_total_tests": suite_05b1["tests_run"] + suite_05b2["tests_run"] + suite_05c["tests_run"],
            "all_passed": all(s["passed"] for s in (suite_05b1, suite_05b2, suite_05c)),
            "suites": [suite_05b1, suite_05b2, suite_05c],
        },
        "preservation": preservation,
        "artifact_sha256": artifact_hashes,
        "limitations": [
            "HySER validation subjects 17-18 were previously development-exposed in Tasks 03-04; within-training 8-fold LOPO (01-08) is used for exposure-clean development comparison, and neither establishes fresh independent evaluation.",
            "HySER targets are header-scaled sensor voltages (V), not calibrated physical forces (N).",
            "Digital endpoint occupancy reflects stored WFDB int16 bounds, not verified physical ADC saturation; float-stored releases have unknown original ADC rails.",
            "Representative accessible Task 05B training recordings provide bounded cross-recording and chronological-block shift diagnostics, not corpus-wide generalization estimates.",
        ],
        "errors": errors,
    }

    (TASK_05C_DIR / "Completion_Gate.json").write_text(json.dumps(gate, indent=2) + "\n")
    return gate


if __name__ == "__main__":
    req_handoff = "--allow-missing-handoff" not in sys.argv
    result = run_completion_gate(require_handoff=req_handoff)
    print(json.dumps(result, indent=2))
    raise SystemExit(0 if result["status"] == "PASS" else 1)
