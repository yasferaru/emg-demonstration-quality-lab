"""Automated unit & integration tests for Task 08 (Training-Data Selection Under Matched Budgets).

Verifies:
  1. Selection primitives (`select_top_k_quality`, `select_quality_plus_diversity`) enforce
     exact budget cardinality, uniqueness, determinism, and corruption rejection.
  2. Benchmark CSV (`Task_08_Data_Selection_Benchmark.csv`) covers all 5 budgets
     (10%, 25%, 50%, 75%, 100%), both `clean_pool` and `corrupted_pool_40pct` regimes,
     >= 6 strategies (including 5-seed Random_Uniform, D1, OOD_05C, L4, L6, Task06 quality+diversity),
     strict `causal_only == True` and `zero_val_leakage == True`, and zero confirmation/reserve tokens.
  3. HySER confirmation split refusal (`PermissionError`) and reserve manifest immutability.
  4. 100% non-destructive preservation of 637 Task 04 snapshots, 15 checked Task 05B samples,
     and all pinned Task 05C through Task 07 artifacts.
"""

from __future__ import annotations

import csv
import json
import sys
import unittest
from pathlib import Path

import pandas as pd

TASK_08_DIR = Path(__file__).resolve().parent
REPO_ROOT = TASK_08_DIR.parents[1]
TASK_04_DIR = REPO_ROOT / "output" / "task_04_diagnostics"
TASK_05_METHODS_DIR = REPO_ROOT / "output" / "task_05_methods"
TASK_05C_DIR = REPO_ROOT / "output" / "task_05c"
TASK_05D_DIR = REPO_ROOT / "output" / "task_05d"
TASK_05E_DIR = REPO_ROOT / "output" / "task_05e"
TASK_05F_DIR = REPO_ROOT / "output" / "task_05f"
TASK_05G_DIR = REPO_ROOT / "output" / "task_05g"
TASK_05H_DIR = REPO_ROOT / "output" / "task_05h"
TASK_05I_DIR = REPO_ROOT / "output" / "task_05i"
TASK_05_CLOSURE_DIR = REPO_ROOT / "output" / "task_05_closure"
TASK_06_DIR = REPO_ROOT / "output" / "task_06_artifacts"
TASK_07_DIR = REPO_ROOT / "output" / "task_07_modality_ablations"

for p in (
    str(TASK_08_DIR),
    str(TASK_07_DIR),
    str(TASK_06_DIR),
    str(TASK_05_CLOSURE_DIR),
    str(TASK_05I_DIR),
    str(TASK_05H_DIR),
    str(TASK_05G_DIR),
    str(TASK_05F_DIR),
    str(TASK_05E_DIR),
    str(TASK_05D_DIR),
    str(TASK_05C_DIR),
    str(TASK_05_METHODS_DIR),
):
    if p not in sys.path:
        sys.path.insert(0, p)

from data_selection_benchmark import verify_selection_primitives
from hyser_data import EXPECTED_RESERVE_SHA256, load_hyser_dev_dataset, sha256_file
from data_requirements import (
    HAS_HYSER_RAW, HAS_HYSER_SMOKE, HAS_RESERVE_MANIFEST, HAS_WORKSPACE_SNAPSHOT, HAS_READER_SAMPLES,
    NEEDS_HYSER, NEEDS_HYSER_SMOKE, NEEDS_RESERVE, NEEDS_WORKSPACE, NEEDS_READER_SAMPLES,
    assert_reserve_manifest_unchanged,
)


class TestTask08DataSelection(unittest.TestCase):
    def test_01_selection_primitives_budget_and_purity(self) -> None:
        res = verify_selection_primitives(seed=808)
        self.assertTrue(res["passed"], msg=str(res))
        self.assertTrue(res["exact_budget_25"])
        self.assertTrue(res["deterministic_exact"])
        self.assertEqual(res["clean_purity_div"], 1.0)
        self.assertEqual(res["clean_purity_topk"], 1.0)

    def test_02_benchmark_csv_coverage_and_controls(self) -> None:
        csv_path = TASK_08_DIR / "Task_08_Data_Selection_Benchmark.csv"
        md_path = TASK_08_DIR / "Task_08_Data_Selection_Summary.md"
        self.assertTrue(csv_path.is_file() and csv_path.stat().st_size > 0)
        self.assertTrue(md_path.is_file() and md_path.stat().st_size > 0)

        df = pd.read_csv(csv_path)
        self.assertGreaterEqual(len(df), 200)
        self.assertTrue(bool(df["causal_only"].all()))
        self.assertTrue(bool(df["zero_val_leakage"].all()))
        self.assertEqual(set(df["pool_regime"].unique()), {"clean_pool", "corrupted_pool_40pct"})
        self.assertEqual(set(df["budget_fraction"].unique()), {0.10, 0.25, 0.50, 0.75, 1.00})
        self.assertEqual(set(df["dataset_id"].unique()), {"ForceBand", "NinaPro DB5", "HySER 2.0.0"})

        strategies = set(df["strategy"].unique())
        for req_s in (
            "Random_Uniform",
            "D1_Integrity_TopK",
            "OOD_05C_InDist_TopK",
            "L4_MaskedRecon_TopK",
            "L6_FlowUncertainty_TopK",
            "Task06_Quality_Plus_Diversity",
        ):
            self.assertIn(req_s, strategies)

        # Verify quality selectors achieve higher clean purity than Random on 40%-corrupted pool at 50% budget
        sub = df[(df["pool_regime"] == "corrupted_pool_40pct") & (df["budget_fraction"] == 0.50)]
        rand_pur = float(sub[sub["strategy"] == "Random_Uniform"]["clean_purity"].mean())
        t6_div_pur = float(sub[sub["strategy"] == "Task06_Quality_Plus_Diversity"]["clean_purity"].mean())
        t6_topk_pur = float(sub[sub["strategy"] == "Task06_Quality_TopK"]["clean_purity"].mean())
        self.assertGreater(t6_div_pur, rand_pur + 0.10)
        self.assertGreater(t6_topk_pur, rand_pur + 0.20)

        txt = csv_path.read_text().lower()
        for bad in ("confirmation_test", "sub19", "sub20", "future_evaluation_reserve"):
            self.assertNotIn(bad, txt)

    def test_03_hyser_confirmation_refusal_and_reserve_immutability(self) -> None:
        with self.assertRaises(PermissionError):
            load_hyser_dev_dataset(splits=("confirmation_test",), verify_hashes=False)
        assert_reserve_manifest_unchanged(self)

    @unittest.skipUnless(HAS_WORKSPACE_SNAPSHOT, NEEDS_WORKSPACE)
    def test_04_full_preservation_04_through_07(self) -> None:
        with (TASK_04_DIR / "current_original_output_snapshot.csv").open(newline="") as f:
            snap_rows = list(csv.DictReader(f))
        self.assertEqual(len(snap_rows), 637)
        self.assertEqual(
            [r["file"] for r in snap_rows if not (REPO_ROOT / r["file"]).is_file() or sha256_file(REPO_ROOT / r["file"]) != r["sha256"]],
            [],
        )
        jobs = json.loads((TASK_05_METHODS_DIR / "reader_samples/more/fetch_results.json").read_text())
        checked = [j for j in jobs if j.get("status") == "HASH_VERIFIED"]
        self.assertEqual(len(checked), 15)
        self.assertEqual(
            [j["path"] for j in checked if not (REPO_ROOT / j["path"]).is_file() or sha256_file(REPO_ROOT / j["path"]) != j["sha256_expected"]],
            [],
        )
        for label, base_dir in [
            ("05C", TASK_05C_DIR), ("05D", TASK_05D_DIR), ("05E", TASK_05E_DIR),
            ("05F", TASK_05F_DIR), ("05G", TASK_05G_DIR), ("05H", TASK_05H_DIR),
            ("05I", TASK_05I_DIR), ("05_closure", TASK_05_CLOSURE_DIR),
            ("06", TASK_06_DIR), ("07", TASK_07_DIR),
        ]:
            g = json.loads((base_dir / "Completion_Gate.json").read_text())
            bad = [
                n for n, exp in g["artifact_sha256"].items()
                if not (base_dir / n).is_file() or sha256_file(base_dir / n) != exp
            ]
            self.assertEqual(bad, [], msg=f"{label} preservation mismatch: {bad}")


if __name__ == "__main__":
    unittest.main(verbosity=2)
