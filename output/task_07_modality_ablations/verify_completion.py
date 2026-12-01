"""Non-destructive completion gate verifier for Task 07 (Matched Modality-Utility Ablations).

Runs all 12 unittest suites (164 existing tests from 05B through 06 + new Task 07 tests),
verifies 100% preservation of 637 Task 04 snapshot files, 15 checked samples, reserve manifest
SHA-256, and all pinned Task 05C through Task 06 artifacts, and writes Completion_Gate.json.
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

TASK_07_DIR = Path(__file__).resolve().parent
REPO_ROOT = TASK_07_DIR.parents[1]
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
TASK_06_DIR = REPO_ROOT / "output" / "task_06_artifacts"

for p in (str(TASK_07_DIR), str(TASK_05C_DIR)):
    if p not in sys.path:
        sys.path.insert(0, p)

from hyser_data import EXPECTED_RESERVE_SHA256, sha256_file


def _run_suite(suite_dir: Path, extra_pp: list[Path]) -> dict[str, Any]:
    env = os.environ.copy()
    parts = [str(p) for p in extra_pp]
    if env.get("PYTHONPATH"):
        parts.append(env["PYTHONPATH"])
    env["PYTHONPATH"] = os.pathsep.join(parts)
    cmd = [sys.executable, "-m", "unittest", "discover", "-s", str(suite_dir), "-p", "test_*.py", "-v"]
    proc = subprocess.run(cmd, cwd=REPO_ROOT, env=env, capture_output=True, text=True, timeout=300)
    combined = proc.stdout + "\n" + proc.stderr
    m = re.search(r"Ran\s+(\d+)\s+tests?\s+in\s+([0-9.]+)s", combined)
    return {
        "suite": str(suite_dir.relative_to(REPO_ROOT)),
        "exit_code": proc.returncode,
        "tests_run": int(m.group(1)) if m else 0,
        "elapsed_seconds": float(m.group(2)) if m else None,
        "passed": proc.returncode == 0 and "\nOK" in combined,
        "tail": combined.strip().splitlines()[-4:],
    }


def _check_preservation() -> dict[str, Any]:
    with (TASK_04_DIR / "current_original_output_snapshot.csv").open(newline="") as f:
        snap_rows = list(csv.DictReader(f))
    snap_bad = [r["file"] for r in snap_rows if not (REPO_ROOT / r["file"]).is_file() or sha256_file(REPO_ROOT / r["file"]) != r["sha256"]]
    jobs = json.loads((TASK_05_METHODS_DIR / "reader_samples/more/fetch_results.json").read_text())
    checked = [j for j in jobs if j.get("status") == "HASH_VERIFIED"]
    sample_bad = [j["path"] for j in checked if not (REPO_ROOT / j["path"]).is_file() or sha256_file(REPO_ROOT / j["path"]) != j["sha256_expected"]]
    reserve_sha = sha256_file(TASK_05_METHODS_DIR / "Future_Evaluation_Reserve_Manifest.json")
    pinned: dict[str, Any] = {}
    for label, base_dir in [
        ("task05c", TASK_05C_DIR), ("task05d", TASK_05D_DIR), ("task05e", TASK_05E_DIR),
        ("task05f", TASK_05F_DIR), ("task05g", TASK_05G_DIR), ("task05h", TASK_05H_DIR),
        ("task05i", TASK_05I_DIR), ("task05_closure", TASK_05_CLOSURE_DIR), ("task06", TASK_06_DIR),
    ]:
        g = json.loads((base_dir / "Completion_Gate.json").read_text())
        bad = [n for n, exp in g["artifact_sha256"].items() if not (base_dir / n).is_file() or sha256_file(base_dir / n) != exp]
        pinned[f"{label}_artifacts_checked"] = len(g["artifact_sha256"])
        pinned[f"{label}_artifacts_mismatches"] = bad
    return {
        "task04_snapshot_matches": len(snap_rows) - len(snap_bad),
        "task04_snapshot_mismatches": snap_bad,
        "prior_training_sample_matches": len(checked) - len(sample_bad),
        "prior_training_sample_mismatches": sample_bad,
        "reserve_manifest_sha256": reserve_sha,
        "reserve_manifest_sha256_matches": reserve_sha == EXPECTED_RESERVE_SHA256,
        **pinned,
    }


def run_completion_gate(require_handoff: bool = True) -> dict[str, Any]:
    errors: list[str] = []
    req = [
        "__init__.py",
        "modality_ablation_runner.py",
        "test_task_07.py",
        "verify_completion.py",
        "Task_07_Modality_Ablations.csv",
        "Task_07_Modality_Summary.md",
    ]
    if require_handoff:
        req.append("Task_07_Handoff.md")

    hashes: dict[str, str] = {}
    for fn in req:
        fp = TASK_07_DIR / fn
        if not fp.is_file() or fp.stat().st_size == 0:
            errors.append(f"missing_or_empty:{fn}")
        else:
            hashes[fn] = sha256_file(fp)

    df = pd.read_csv(TASK_07_DIR / "Task_07_Modality_Ablations.csv")
    if bool(df["force_history"].any()) or bool(df["task_label_input"].any()) or not bool(df["causal_only"].all()) or not bool(df["zero_val_leakage"].all()):
        errors.append("privilege_or_leakage_violation")

    all_pp = [
        TASK_07_DIR, TASK_06_DIR, TASK_05_CLOSURE_DIR, TASK_05I_DIR, TASK_05H_DIR,
        TASK_05G_DIR, TASK_05F_DIR, TASK_05E_DIR, TASK_05D_DIR, TASK_05C_DIR, TASK_05_METHODS_DIR,
    ]
    suites = [
        _run_suite(TASK_05_METHODS_DIR, [TASK_05_METHODS_DIR / "vendor/mcap_clean", TASK_05_METHODS_DIR / "vendor/pytables", TASK_05_METHODS_DIR]),
        _run_suite(TASK_05B2_DIR, [TASK_05B2_DIR]),
        _run_suite(TASK_05C_DIR, [TASK_05C_DIR, TASK_05_METHODS_DIR]),
        _run_suite(TASK_05D_DIR, [TASK_05D_DIR, TASK_05C_DIR, TASK_05_METHODS_DIR]),
        _run_suite(TASK_05E_DIR, [TASK_05E_DIR, TASK_05D_DIR, TASK_05C_DIR, TASK_05_METHODS_DIR]),
        _run_suite(TASK_05F_DIR, [TASK_05F_DIR, TASK_05E_DIR, TASK_05D_DIR, TASK_05C_DIR, TASK_05_METHODS_DIR]),
        _run_suite(TASK_05G_DIR, [TASK_05G_DIR, TASK_05F_DIR, TASK_05E_DIR, TASK_05D_DIR, TASK_05C_DIR, TASK_05_METHODS_DIR]),
        _run_suite(TASK_05H_DIR, [TASK_05H_DIR, TASK_05G_DIR, TASK_05F_DIR, TASK_05E_DIR, TASK_05D_DIR, TASK_05C_DIR, TASK_05_METHODS_DIR]),
        _run_suite(TASK_05I_DIR, [TASK_05I_DIR, TASK_05H_DIR, TASK_05G_DIR, TASK_05F_DIR, TASK_05E_DIR, TASK_05D_DIR, TASK_05C_DIR, TASK_05_METHODS_DIR]),
        _run_suite(TASK_05_CLOSURE_DIR, all_pp[2:]),
        _run_suite(TASK_06_DIR, all_pp[1:]),
        _run_suite(TASK_07_DIR, all_pp),
    ]
    for s in suites:
        if not s["passed"]:
            errors.append(f"suite_failed:{s['suite']}")

    pres = _check_preservation()
    if (
        pres["task04_snapshot_matches"] != 637
        or pres["prior_training_sample_matches"] != 15
        or not pres["reserve_manifest_sha256_matches"]
        or any(pres[k] for k in pres if k.endswith("_mismatches"))
    ):
        errors.append("preservation_failed")

    existing_total = sum(s["tests_run"] for s in suites[:-1])
    gate = {
        "utc": datetime.datetime.now(datetime.timezone.utc).isoformat(),
        "task": "Task_07_Matched_Modality_Utility_Ablations",
        "status": "PASS" if not errors else "FAIL",
        "python_interpreter": sys.executable,
        "torch_version": torch.__version__,
        "mps_available": bool(torch.backends.mps.is_available()),
        "ablation_rows": int(len(df)),
        "datasets": sorted(df["dataset_id"].unique().tolist()),
        "stress_conditions": sorted(df["stress_condition"].unique().tolist()),
        "tests": {
            "existing_total": existing_total,
            "new_task07_tests": suites[-1]["tests_run"],
            "grand_total_tests": existing_total + suites[-1]["tests_run"],
            "total_suites": len(suites),
            "all_passed": all(s["passed"] for s in suites),
            "suites": suites,
        },
        "preservation": pres,
        "artifact_sha256": hashes,
        "errors": errors,
    }
    (TASK_07_DIR / "Completion_Gate.json").write_text(json.dumps(gate, indent=2) + "\n")
    return gate


if __name__ == "__main__":
    res = run_completion_gate(require_handoff="--allow-missing-handoff" not in sys.argv)
    print(json.dumps(res, indent=2))
    raise SystemExit(0 if res["status"] == "PASS" else 1)
