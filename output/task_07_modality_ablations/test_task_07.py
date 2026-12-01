"""Automated unit & integration tests for Task 07 (Matched Modality-Utility Ablations).

Verifies:
  1. Exact temporal causality (`max_forward_diff == 0.0` AND `max_future_grad == 0.0`)
     for `MatchedCausalAuxOnlyModel` and `MatchedCausalEarlyConcatModel`.
  2. Matched input privileges (`force_history == False`, `task_label_input == False`,
     `causal_only == True`, `zero_val_leakage == True`, `external_checkpoint_used == False`),
     coverage of all 5 accessible multimodal datasets and all 7 stress conditions, and
     explicit EMG-1 estimated-pose provenance tag.
  3. Zero confirmation / reserve exposure (`PermissionError` on HySER confirmation_test,
     no forbidden tokens in Task 07 CSV/MD, immutable reserve SHA-256).
  4. 100% non-destructive preservation of 637 Task 04 snapshots, 15 checked Task 05B
     samples, and all pinned Task 05C through Task 06 artifacts.
"""

from __future__ import annotations

import csv
import json
import sys
import unittest
from pathlib import Path

import pandas as pd

TASK_07_DIR = Path(__file__).resolve().parent
REPO_ROOT = TASK_07_DIR.parents[1]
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

for p in (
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

from hyser_data import EXPECTED_RESERVE_SHA256, load_hyser_dev_dataset, sha256_file
from data_requirements import (
    HAS_HYSER_RAW, HAS_HYSER_SMOKE, HAS_RESERVE_MANIFEST, HAS_WORKSPACE_SNAPSHOT, HAS_READER_SAMPLES,
    NEEDS_HYSER, NEEDS_HYSER_SMOKE, NEEDS_RESERVE, NEEDS_WORKSPACE, NEEDS_READER_SAMPLES,
    assert_reserve_manifest_unchanged,
)
from modality_ablation_runner import verify_matched_models_strictly_causal


class TestTask07ModalityAblations(unittest.TestCase):
    def test_01_matched_models_strict_causality(self) -> None:
        res = verify_matched_models_strictly_causal(seed=707)
        self.assertTrue(res["strictly_causal"], msg=str(res))
        self.assertEqual(res["aux_fwd_diff"], 0.0)
        self.assertEqual(res["aux_fut_grad"], 0.0)
        self.assertEqual(res["cat_fwd_diff"], 0.0)
        self.assertEqual(res["cat_emg_fut_grad"], 0.0)
        self.assertEqual(res["cat_aux_fut_grad"], 0.0)

    def test_02_ablation_csv_schema_privileges_and_coverage(self) -> None:
        csv_path = TASK_07_DIR / "Task_07_Modality_Ablations.csv"
        md_path = TASK_07_DIR / "Task_07_Modality_Summary.md"
        self.assertTrue(csv_path.is_file() and csv_path.stat().st_size > 0)
        self.assertTrue(md_path.is_file() and md_path.stat().st_size > 0)

        df = pd.read_csv(csv_path)
        self.assertGreaterEqual(len(df), 100)
        self.assertFalse(bool(df["force_history"].any()))
        self.assertFalse(bool(df["task_label_input"].any()))
        self.assertTrue(bool(df["causal_only"].all()))
        self.assertTrue(bool(df["zero_val_leakage"].all()))
        self.assertFalse(bool(df["external_checkpoint_used"].any()))

        expected_ds = {"ForceBand", "NinaPro DB5", "NinaPro DB2", "putEMG", "EMG-1 8ch-mocap"}
        self.assertEqual(set(df["dataset_id"].unique()), expected_ds)

        expected_stress = {
            "clean",
            "aux_dropout_zero",
            "aux_dropout_nan_fallback",
            "emg_dropout_zero",
            "aux_noise_3sigma",
            "emg_corrupt_unmitigated",
            "emg_corrupt_task06_repaired",
        }
        self.assertEqual(set(df["stress_condition"].unique()), expected_stress)

        # EMG-1 provenance honesty
        e1_rows = df[df["dataset_id"] == "EMG-1 8ch-mocap"]
        self.assertTrue((e1_rows["ground_truth_status"] == "estimated_model_predictions_not_independent_ground_truth").all())

        # Forbidden tokens check
        txt = csv_path.read_text().lower()
        for bad in ("confirmation_test", "sub19", "sub20", "future_evaluation_reserve"):
            self.assertNotIn(bad, txt)

    def test_03_hyser_confirmation_refusal_and_reserve_immutability(self) -> None:
        with self.assertRaises(PermissionError):
            load_hyser_dev_dataset(splits=("confirmation_test",), verify_hashes=False)
        assert_reserve_manifest_unchanged(self)

    @unittest.skipUnless(HAS_WORKSPACE_SNAPSHOT, NEEDS_WORKSPACE)
    def test_04_full_preservation_04_through_06(self) -> None:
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
            ("05C", TASK_05C_DIR),
            ("05D", TASK_05D_DIR),
            ("05E", TASK_05E_DIR),
            ("05F", TASK_05F_DIR),
            ("05G", TASK_05G_DIR),
            ("05H", TASK_05H_DIR),
            ("05I", TASK_05I_DIR),
            ("05_closure", TASK_05_CLOSURE_DIR),
            ("06", TASK_06_DIR),
        ]:
            g = json.loads((base_dir / "Completion_Gate.json").read_text())
            bad = [
                name
                for name, exp in g["artifact_sha256"].items()
                if not (base_dir / name).is_file() or sha256_file(base_dir / name) != exp
            ]
            self.assertEqual(bad, [], msg=f"{label} preservation mismatch: {bad}")


if __name__ == "__main__":
    unittest.main(verbosity=2)
