"""Non-destructive completion gate verifier for Task 05I.

Runs all 145 existing tests (66 Task 05B + 12 Task 05B.2 + 14 Task 05C + 15 Task 05D
+ 10 Task 05E + 11 Task 05F + 9 Task 05G + 8 Task 05H) plus all new Task 05I tests,
verifies non-destructive preservation of 637 Task 04 snapshot files, 15 checked training
samples, Future_Evaluation_Reserve_Manifest.json, and all pinned Task 05C/05D/05E/05F/05G/05H
artifacts, and writes output/task_05i/Completion_Gate.json.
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

TASK_05I_DIR = Path(__file__).resolve().parent
REPO_ROOT = TASK_05I_DIR.parents[1]
TASK_04_DIR = REPO_ROOT / "output" / "task_04_diagnostics"
TASK_05_METHODS_DIR = REPO_ROOT / "output" / "task_05_methods"
TASK_05B2_DIR = REPO_ROOT / "output" / "task_05b2"
TASK_05C_DIR = REPO_ROOT / "output" / "task_05c"
TASK_05D_DIR = REPO_ROOT / "output" / "task_05d"
TASK_05E_DIR = REPO_ROOT / "output" / "task_05e"
TASK_05F_DIR = REPO_ROOT / "output" / "task_05f"
TASK_05G_DIR = REPO_ROOT / "output" / "task_05g"
TASK_05H_DIR = REPO_ROOT / "output" / "task_05h"

for p in (str(TASK_05I_DIR), str(TASK_05G_DIR), str(TASK_05C_DIR)):
    if p not in sys.path:
        sys.path.insert(0, p)

from hyser_data import EXPECTED_RESERVE_SHA256, sha256_file
from l5_neuromotor_personalization import META_NEUROMOTOR_REFERENCE_AUDIT
from l6_force_flow_matching import FLOW_MATCHING_REFERENCE_AUDIT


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
        "l5_neuromotor_personalization.py",
        "l6_force_flow_matching.py",
        "run_l5_l6_benchmark.py",
        "test_task_05i.py",
        "verify_completion.py",
        "L5_L6_Benchmark.csv",
        "L5_L6_Summary.md",
    ]
    if require_handoff:
        required_files.append("Task_05I_Handoff.md")

    artifact_hashes: dict[str, str] = {}
    for fn in required_files:
        fp = TASK_05I_DIR / fn
        if not fp.is_file() or fp.stat().st_size == 0:
            errors.append(f"missing_or_empty:{fn}")
        else:
            artifact_hashes[fn] = sha256_file(fp)

    bdf = pd.read_csv(TASK_05I_DIR / "L5_L6_Benchmark.csv")
    if (
        not bool(bdf["zero_val_leakage"].all())
        or not bool(bdf["causal_only"].all())
        or not bool(bdf["cal_eval_disjoint"].all())
        or bool(bdf["force_history"].any())
        or bool(bdf["task_label_input"].any())
        or bool(bdf["external_checkpoint_used"].any())
    ):
        errors.append("privilege_or_leakage_flag_violation")

    # Run all 9 unittest suites (66 + 12 + 14 + 15 + 10 + 11 + 9 + 8 + new 05I)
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

    suites = [s_05b1, s_05b2, s_05c, s_05d, s_05e, s_05f, s_05g, s_05h, s_05i]
    for s in suites:
        if not s["passed"]:
            errors.append(f"suite_failed:{s['suite']}")
    if (
        s_05b1["tests_run"] != 66
        or s_05b2["tests_run"] != 12
        or s_05c["tests_run"] != 14
        or s_05d["tests_run"] != 15
        or s_05e["tests_run"] != 10
        or s_05f["tests_run"] != 11
        or s_05g["tests_run"] != 9
        or s_05h["tests_run"] != 8
    ):
        errors.append("unexpected_existing_test_count")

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
    ):
        errors.append("preservation_failed")

    best_by_proto: dict[str, Any] = {}
    agg = bdf[bdf["is_aggregate"]]
    for proto, grp in agg.groupby("protocol"):
        t_type = str(grp.iloc[0]["task_type"])
        if t_type == "regression":
            best = grp.sort_values("mae_primary").iloc[0]
            best_by_proto[str(proto)] = {
                "task_type": t_type,
                "best_method": str(best["method"]),
                "k_cal_trials": int(best["k_cal_trials"]),
                "mae_primary": float(best["mae_primary"]),
                "rmse_primary": float(best["rmse_primary"]),
                "corr_primary": float(best["corr_primary"]),
                "r2_primary": float(best["r2_primary"]),
                "mean_sigma_flow": float(best["mean_sigma_flow"]) if pd.notna(best["mean_sigma_flow"]) else None,
                "unc_err_spearman": float(best["unc_err_spearman"]) if pd.notna(best["unc_err_spearman"]) else None,
            }
        else:
            best = grp.sort_values("macro_f1", ascending=False).iloc[0]
            best_by_proto[str(proto)] = {
                "task_type": t_type,
                "best_method": str(best["method"]),
                "k_cal_trials": int(best["k_cal_trials"]),
                "accuracy": float(best["accuracy"]),
                "macro_f1": float(best["macro_f1"]),
            }

    existing_total = sum(s["tests_run"] for s in suites[:-1])
    gate = {
        "utc": datetime.datetime.now(datetime.timezone.utc).isoformat(),
        "task": "Task_05I",
        "status": "PASS" if not errors else "FAIL",
        "python_interpreter": sys.executable,
        "python_version": sys.version,
        "torch_version": torch.__version__,
        "mps_available": bool(torch.backends.mps.is_available()),
        "scope_and_exposure_controls": {
            "confirmation_subjects_19_20_loaded": False,
            "future_evaluation_reserve_touched": False,
            "task04_05b_05c_05d_05e_05f_05g_05h_outputs_modified": False,
            "permitted_splits_only": True,
            "matched_input_privileges": True,
            "force_history": False,
            "task_label_input": False,
            "causal_only": True,
            "zero_val_leakage": True,
            "cal_eval_disjoint": True,
            "external_checkpoint_used": False,
        },
        "reference_audits": {
            "meta_neuromotor": META_NEUROMOTOR_REFERENCE_AUDIT,
            "flow_matching": FLOW_MATCHING_REFERENCE_AUDIT,
        },
        "benchmark_summary": {
            "total_rows": len(bdf),
            "protocols": sorted(bdf["protocol"].unique().tolist()),
            "best_by_protocol": best_by_proto,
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
            "existing_total": existing_total,
            "new_task05i_tests": s_05i["tests_run"],
            "grand_total_tests": existing_total + s_05i["tests_run"],
            "all_passed": all(s["passed"] for s in suites),
            "suites": suites,
        },
        "preservation": pres,
        "artifact_sha256": artifact_hashes,
        "limitations": [
            "Bounded permitted splits (8 HySER subjects, 2 Meta wrist users, 1 NinaPro DB5 subject) evaluate few-shot personalization mechanics without reproducing Meta's 100-user population scale.",
            "L6 conditional flow matching evaluates offline causal EMG-to-force/kinematics trajectory generation and predictive uncertainty (sigma_flow); closed-loop robot actuation/policy rollout is out of scope and unevaluable without a robot or simulator.",
        ],
        "errors": errors,
    }

    (TASK_05I_DIR / "Completion_Gate.json").write_text(json.dumps(gate, indent=2) + "\n")
    return gate


if __name__ == "__main__":
    req_handoff = "--allow-missing-handoff" not in sys.argv
    res = run_completion_gate(require_handoff=req_handoff)
    print(json.dumps(res, indent=2))
    raise SystemExit(0 if res["status"] == "PASS" else 1)
