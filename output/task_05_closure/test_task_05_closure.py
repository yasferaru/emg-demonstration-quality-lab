"""Automated unit & integration tests for Tasks 05J-05L (Task 05 Closure).

Verifies:
  1. Complete 13-family method registry (D1-D7, L1-L6) with verified module paths,
     causality guarantees, and leakage controls.
  2. Fail-closed 24-column schema validator rejecting missing columns, privilege
     violations, confirmation/reserve leakage tokens, and misconfigured K-shot flags.
  3. Master benchmark CSV (Task_05_Unified_Benchmark_Master.csv), Protocol Leaderboards
     (Task_05_Protocol_Leaderboards.csv), and Live 13-Family Verification CSV
     (Live_Cross_Method_Verification.csv) schema compliance, coverage, and regime separation.
  4. Live causality spot checks across all learned method families (L1-L6).
  5. HySER confirmation split refusal (PermissionError) and reserve manifest immutability.
  6. Full non-destructive preservation of 637 Task 04 snapshot files, 15 checked training
     samples, and all pinned Task 05C/05D/05E/05F/05G/05H/05I artifacts.
"""

from __future__ import annotations

import csv
import json
import sys
import unittest
from pathlib import Path

import pandas as pd

CLOSURE_DIR = Path(__file__).resolve().parent
REPO_ROOT = CLOSURE_DIR.parents[1]
TASK_04_DIR = REPO_ROOT / "output" / "task_04_diagnostics"
TASK_05_METHODS_DIR = REPO_ROOT / "output" / "task_05_methods"
TASK_05C_DIR = REPO_ROOT / "output" / "task_05c"
TASK_05D_DIR = REPO_ROOT / "output" / "task_05d"
TASK_05E_DIR = REPO_ROOT / "output" / "task_05e"
TASK_05F_DIR = REPO_ROOT / "output" / "task_05f"
TASK_05G_DIR = REPO_ROOT / "output" / "task_05g"
TASK_05H_DIR = REPO_ROOT / "output" / "task_05h"
TASK_05I_DIR = REPO_ROOT / "output" / "task_05i"

for p in (
    str(CLOSURE_DIR),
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
from l1_spectrogram_transformer import (
    CausalSpectrogramTransformer,
    set_deterministic_seed,
    verify_l1_strict_causality,
)
from l2_tcn_rnn import CausalEMGTCN, verify_l2_strict_causality
from l3_emgformer_fusion import CausalEMGFormerFusion, verify_l3_causality_and_modality_fallback
from l4_tinymyo_masked import verify_l4_causality_and_no_leakage
from l5_neuromotor_personalization import (
    CausalNeuromotorPersonalizer,
    verify_l5_causality_and_calibration_isolation,
)
from l6_force_flow_matching import CausalEMGFlowMatcher, verify_l6_causality_and_ode_determinism
from schema_validator import (
    ALL_13_METHOD_FAMILIES,
    REQUIRED_SCHEMA_COLUMNS,
    validate_benchmark_dataframe,
)
from run_unified_05k_synthesis import PER_DOF_COLUMNS
from unified_benchmark_harness import METHOD_REGISTRY, UnifiedBenchmarkHarness


def _valid_sample_row(family: str = "L6", cal_k: int = 0) -> dict:
    return {
        "task_id": "05I",
        "dataset_id": "ForceBand",
        "branch_id": "wearable_8ch_1000hz",
        "protocol": "forceband_4block_cv",
        "split_type": "permitted_train_cv",
        "method_family": family,
        "model_name": f"{family}_sample_model",
        "target_units": "native_sensor_units",
        "ground_truth_status": "native_sensor_uncalibrated",
        "force_history": False,
        "task_label_input": False,
        "causal_only": True,
        "zero_val_leakage": True,
        "external_checkpoint_used": False,
        "calibration_shots_k": cal_k,
        "mae": 21.85,
        "rmse": 48.62,
        "pearson_r": 0.775,
        "r2": 0.587,
        "macro_f1": None,
        "accuracy": None,
        "uncertainty_or_anomaly_metric": 0.731,
        "param_count": 87141,
        "runtime_sec": 6.34,
    }


class TestTask05Closure(unittest.TestCase):
    def test_01_registry_covers_all_13_families_and_existing_modules(self) -> None:
        harness = UnifiedBenchmarkHarness()
        registered = harness.list_methods()
        self.assertEqual(set(registered), set(ALL_13_METHOD_FAMILIES))
        self.assertEqual(len(METHOD_REGISTRY), 13)
        for fam in ALL_13_METHOD_FAMILIES:
            spec = METHOD_REGISTRY[fam]
            self.assertEqual(spec.family, fam)
            self.assertIn(spec.paradigm, {"mathematical", "learned"})
            self.assertTrue((REPO_ROOT / spec.module_path).is_file(), msg=f"Missing module {spec.module_path}")
            self.assertTrue(len(spec.causality_guarantee) > 10)
            self.assertTrue(len(spec.zero_leakage_mechanism) > 10)

    def test_02_schema_validator_fail_closed_controls(self) -> None:
        df_ok = pd.DataFrame([_valid_sample_row("L6", 0)])
        res_ok = validate_benchmark_dataframe(df_ok)
        self.assertTrue(res_ok["valid"], msg=str(res_ok))
        self.assertFalse(res_ok["all_13_families_covered"])

        # Missing required column must fail
        df_miss = df_ok.drop(columns=["causal_only"])
        self.assertFalse(validate_benchmark_dataframe(df_miss)["valid"])

        # Privilege / causality / leakage / checkpoint violations must fail
        for col, bad_val in [
            ("force_history", True),
            ("task_label_input", True),
            ("causal_only", False),
            ("zero_val_leakage", False),
            ("external_checkpoint_used", True),
        ]:
            df_bad = df_ok.copy()
            df_bad[col] = bad_val
            res = validate_benchmark_dataframe(df_bad)
            self.assertFalse(res["valid"], msg=f"Expected failure for {col}={bad_val}")

        # Nonzero calibration_shots_k allowed for L5, rejected for non-L5
        self.assertTrue(validate_benchmark_dataframe(pd.DataFrame([_valid_sample_row("L5", 5)]))["valid"])
        self.assertFalse(validate_benchmark_dataframe(pd.DataFrame([_valid_sample_row("L6", 5)]))["valid"])

        # Forbidden confirmation/reserve strings must fail
        for bad_token in ["confirmation_test", "sub19", "sub20", "future_evaluation_reserve"]:
            df_leak = df_ok.copy()
            df_leak["protocol"] = f"hyser_{bad_token}_eval"
            res = validate_benchmark_dataframe(df_leak)
            self.assertFalse(res["valid"], msg=f"Expected failure for forbidden token {bad_token}")

        # Full 13-family coverage check
        df_all13 = pd.DataFrame([_valid_sample_row(f, 0) for f in ALL_13_METHOD_FAMILIES])
        res_13 = validate_benchmark_dataframe(df_all13)
        self.assertTrue(res_13["valid"], msg=str(res_13))
        self.assertTrue(res_13["all_13_families_covered"])

    def test_03_master_leaderboard_and_live_csvs_valid_and_complete(self) -> None:
        master_path = CLOSURE_DIR / "Task_05_Unified_Benchmark_Master.csv"
        lb_path = CLOSURE_DIR / "Task_05_Protocol_Leaderboards.csv"
        live_path = CLOSURE_DIR / "Live_Cross_Method_Verification.csv"
        report_path = CLOSURE_DIR / "Task_05_Comprehensive_Scientific_Report.md"

        for fp in (master_path, lb_path, live_path, report_path):
            self.assertTrue(fp.is_file() and fp.stat().st_size > 0, msg=f"Missing/empty {fp.name}")

        master_df = pd.read_csv(master_path)
        # The 24 schema columns, plus the per-DoF R² correction columns (NaN outside emg2pose).
        self.assertEqual(tuple(master_df.columns), REQUIRED_SCHEMA_COLUMNS + PER_DOF_COLUMNS)
        e2p = master_df[master_df["protocol"] == "emg2pose_4block_20dof_cv"]
        self.assertEqual(len(e2p), 21)
        self.assertTrue(e2p["r2_per_dof_mean"].notna().all())
        self.assertTrue(master_df.loc[master_df["protocol"] != "emg2pose_4block_20dof_cv", "r2_per_dof_mean"].isna().all())
        v_master = validate_benchmark_dataframe(master_df)
        self.assertTrue(v_master["valid"], msg=str(v_master))
        self.assertTrue(v_master["all_13_families_covered"], msg=str(v_master))
        self.assertGreaterEqual(len(master_df), 300)
        self.assertEqual(set(master_df["task_id"].unique()), {"05C", "05D", "05E", "05F", "05G", "05H", "05I"})

        live_df = pd.read_csv(live_path)
        self.assertEqual(tuple(live_df.columns), REQUIRED_SCHEMA_COLUMNS)
        v_live = validate_benchmark_dataframe(live_df)
        self.assertTrue(v_live["valid"], msg=str(v_live))
        self.assertTrue(v_live["all_13_families_covered"], msg=str(v_live))
        self.assertEqual(len(live_df), 14)

        lb_df = pd.read_csv(lb_path)
        self.assertGreaterEqual(len(lb_df), 90)
        zs = lb_df[lb_df["regime"] == "zero_shot_K0"]
        fs = lb_df[lb_df["regime"] == "few_shot_K>0"]
        self.assertTrue((zs["calibration_shots_k"] == 0).all())
        self.assertTrue((fs["calibration_shots_k"] > 0).all())

    def test_04_live_causality_spot_checks_across_learned_families(self) -> None:
        # L1
        set_deterministic_seed(11)
        m1 = CausalSpectrogramTransformer(
            n_channels=8, out_dim=5, d_model=32, n_layers=1, n_heads=4,
            n_fft=64, win_length=64, hop_length=50, n_freq_bins=8, frames_per_target=5,
        )
        r1 = verify_l1_strict_causality(m1, seq_len=1000, cut_frame=9, seed=101)
        self.assertTrue(r1["strictly_causal"], msg=str(r1))

        # L2
        set_deterministic_seed(12)
        m2 = CausalEMGTCN(
            n_channels=8, out_dim=5, hidden_channels=24, kernel_size=3, dilations=(1, 2),
            downsample_strides=(), append_rectified=False, frames_per_target=1,
        )
        r2 = verify_l2_strict_causality(m2, seq_len=50, cut_frame=24, seed=102)
        self.assertTrue(r2["strictly_causal"], msg=str(r2))

        # L3
        set_deterministic_seed(13)
        m3 = CausalEMGFormerFusion(
            emg_channels=8, aux_dim=6, out_dim=5, d_model=32, n_layers=1, n_heads=4, d_ff=64,
            use_stft=False, frames_per_target=1,
        )
        r3 = verify_l3_causality_and_modality_fallback(m3, emg_seq_len=30, cut_frame=14, seed=103)
        self.assertTrue(r3["strictly_causal"] and r3["clean_modality_fallback"], msg=str(r3))

        # L4
        r4 = verify_l4_causality_and_no_leakage(n_channels=8, patch_size=1, seq_len=30, out_dim=5, seed=104)
        self.assertTrue(r4["strictly_causal"] and r4["weights_deterministic_no_leakage"], msg=str(r4))

        # L5
        set_deterministic_seed(15)
        m5 = CausalNeuromotorPersonalizer(
            n_channels=8, out_dim=5, d_model=32, n_layers=1, n_heads=4, d_ff=64, lora_rank=4, use_stft=False,
        )
        r5 = verify_l5_causality_and_calibration_isolation(m5, seq_len=30, cut_frame=14, seed=105)
        self.assertTrue(r5["strictly_causal"] and r5["isolation_verified"], msg=str(r5))

        # L6
        set_deterministic_seed(16)
        m6 = CausalEMGFlowMatcher(
            n_channels=8, out_dim=5, d_cond=32, d_vf=48, n_layers=1, n_heads=4, d_ff=64, use_stft=False,
        )
        r6 = verify_l6_causality_and_ode_determinism(m6, seq_len=30, cut_target=14, n_steps=4, n_samples=4, seed=106)
        self.assertTrue(r6["strictly_causal"] and r6["ode_deterministic"] and r6["uncertainty_nonzero"], msg=str(r6))

    def test_05_hyser_confirmation_refusal_and_reserve_immutability(self) -> None:
        with self.assertRaises(PermissionError):
            load_hyser_dev_dataset(splits=("confirmation_test",), verify_hashes=False)
        assert_reserve_manifest_unchanged(self)

    @unittest.skipUnless(HAS_WORKSPACE_SNAPSHOT, NEEDS_WORKSPACE)
    def test_06_full_nondestructive_preservation_04_through_05i(self) -> None:
        # 637 Task 04 snapshot files
        with (TASK_04_DIR / "current_original_output_snapshot.csv").open(newline="") as f:
            snap_rows = list(csv.DictReader(f))
        self.assertEqual(len(snap_rows), 637)
        snap_bad = [
            r["file"]
            for r in snap_rows
            if not (REPO_ROOT / r["file"]).is_file() or sha256_file(REPO_ROOT / r["file"]) != r["sha256"]
        ]
        self.assertEqual(snap_bad, [])

        # 15 checked Task 05B training samples
        jobs = json.loads((TASK_05_METHODS_DIR / "reader_samples/more/fetch_results.json").read_text())
        checked = [j for j in jobs if j.get("status") == "HASH_VERIFIED"]
        self.assertEqual(len(checked), 15)
        sample_bad = [
            j["path"]
            for j in checked
            if not (REPO_ROOT / j["path"]).is_file() or sha256_file(REPO_ROOT / j["path"]) != j["sha256_expected"]
        ]
        self.assertEqual(sample_bad, [])

        # All pinned 05C through 05I Completion_Gate.json artifacts
        for label, base_dir in [
            ("05C", TASK_05C_DIR),
            ("05D", TASK_05D_DIR),
            ("05E", TASK_05E_DIR),
            ("05F", TASK_05F_DIR),
            ("05G", TASK_05G_DIR),
            ("05H", TASK_05H_DIR),
            ("05I", TASK_05I_DIR),
        ]:
            g = json.loads((base_dir / "Completion_Gate.json").read_text())
            bad = [
                name
                for name, exp in g["artifact_sha256"].items()
                if not (base_dir / name).is_file() or sha256_file(base_dir / name) != exp
            ]
            self.assertEqual(bad, [], msg=f"{label} artifact preservation mismatch: {bad}")


if __name__ == "__main__":
    unittest.main(verbosity=2)
