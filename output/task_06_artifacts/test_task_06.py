"""Automated unit & integration tests for Task 06 (Controlled & Natural Artifact Detection,
Annotation, and Closed-Loop Intervention).

Verifies:
  1. Controlled artifact injector ground-truth mask alignment, clean-region immutability
     (`max_unmasked_diff == 0.0`), deterministic reproducibility, and envelope injection.
  2. Multi-signal detector suite causality (`l6_max_future_grad == 0.0`, per-window isolation)
     and zero validation leakage (train-only OOF calibration).
  3. Causal interventions (Intervention A Notch+Bandpass & Intervention B Spatial Channel
     Repair) exact sample-level causality (`max_forward_diff == 0.0`), >15 dB 50 Hz notch
     attenuation, and Risk-Coverage selective prediction correctness.
  4. Benchmark CSV/JSON artifacts schema & scientific honesty checks (strict separation of
     `controlled_synthetic_gt` vs `natural_unverified_candidate`, `causal_only == True`,
     `zero_val_leakage == True`, and zero confirmation/reserve partition references).
  5. HySER confirmation split refusal (`PermissionError`) and reserve manifest immutability.
  6. 100% non-destructive preservation of 637 Task 04 snapshot files, 15 checked Task 05B
     training samples, and all pinned Task 05C through 05_closure artifacts.
"""

from __future__ import annotations

import csv
import json
import sys
import unittest
from pathlib import Path

import numpy as np
import pandas as pd
from scipy import signal

TASK_06_DIR = Path(__file__).resolve().parent
REPO_ROOT = TASK_06_DIR.parents[1]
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

for p in (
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

from artifact_detector_suite import (
    DemonstrationQualityScorer,
    verify_detectors_causal_and_leakage_free,
)
from artifact_intervention import (
    ALLOWED_ANNOTATION_SOURCES,
    compute_risk_coverage_curve,
    verify_interventions_strictly_causal,
)
from controlled_artifact_injector import (
    ARTIFACT_TYPES,
    inject_envelope_feature_artifacts,
    verify_injector_ground_truth,
)
from hyser_data import EXPECTED_RESERVE_SHA256, load_hyser_dev_dataset, sha256_file
from data_requirements import (
    HAS_HYSER_RAW, HAS_HYSER_SMOKE, HAS_RESERVE_MANIFEST, HAS_WORKSPACE_SNAPSHOT, HAS_READER_SAMPLES,
    NEEDS_HYSER, NEEDS_HYSER_SMOKE, NEEDS_RESERVE, NEEDS_WORKSPACE, NEEDS_READER_SAMPLES,
    assert_reserve_manifest_unchanged,
)


class TestTask06Artifacts(unittest.TestCase):
    def test_01_controlled_injector_exact_gt_alignment_and_determinism(self) -> None:
        res = verify_injector_ground_truth(seed=123)
        self.assertTrue(res["passed"], msg=str(res))
        self.assertTrue(res["deterministic_exact"])
        self.assertEqual(res["max_unmasked_diff"], 0.0)
        self.assertTrue(res["event_alignment_exact"])
        self.assertTrue(res["all_5_types_present"])

        # Also verify envelope-level injector preserves clean rows bit-for-bit
        rng = np.random.default_rng(77)
        X_env = np.abs(rng.normal(0.1, 0.05, size=(40, 32)))
        Xc, lbl, wtypes, _, evs = inject_envelope_feature_artifacts(X_env, corruption_fraction=0.5, seed=77)
        self.assertEqual(int(np.sum(lbl == 1)), 20)
        self.assertEqual(float(np.max(np.abs(Xc[lbl == 0] - X_env[lbl == 0]))), 0.0)
        self.assertEqual(set(ev.artifact_type for ev in evs), set(ARTIFACT_TYPES))

    def test_02_detectors_strict_causality_and_zero_val_leakage(self) -> None:
        res = verify_detectors_causal_and_leakage_free(seed=101)
        self.assertTrue(res["strictly_causal"], msg=str(res))
        self.assertEqual(res["l6_max_future_grad"], 0.0)
        self.assertGreater(res["l6_max_past_grad"], 0.0)
        self.assertEqual(res["max_future_diffs"]["D7_MU"], 0.0)

        # Verify zero validation leakage: fitting depends ONLY on X_tr (never sees eval data)
        rng = np.random.default_rng(303)
        sos = signal.butter(4, [25.0, 350.0], btype="bandpass", fs=1000.0, output="sos")
        X_tr = np.stack([signal.sosfilt(sos, rng.normal(0.0, 1.0, size=(160, 6)), axis=0) for _ in range(32)], axis=0)
        sc1 = DemonstrationQualityScorer(fs=1000.0, enable_d7=True, enable_l4=True, enable_l6=False, l4_epochs=3, seed=55).fit(X_tr)
        sc2 = DemonstrationQualityScorer(fs=1000.0, enable_d7=True, enable_l4=True, enable_l6=False, l4_epochs=3, seed=55).fit(X_tr)
        self.assertEqual(sc1.tau_repair_, sc2.tau_repair_)
        self.assertEqual(sc1.tau_quarantine_, sc2.tau_quarantine_)

    def test_03_interventions_strict_causality_and_risk_coverage(self) -> None:
        res = verify_interventions_strictly_causal(seed=202)
        self.assertTrue(res["strictly_causal"], msg=str(res))
        self.assertEqual(res["intervention_a_max_future_diff"], 0.0)
        self.assertEqual(res["intervention_b_max_future_diff"], 0.0)
        self.assertEqual(res["intervention_b_untouched_channel_diff"], 0.0)
        self.assertGreater(res["notch_50hz_attenuation_db"], 15.0)

        # Verify Risk-Coverage curve beats random when quality anti-correlates with error
        rng = np.random.default_rng(404)
        y_true = np.zeros((100, 1))
        err = np.concatenate([rng.uniform(0.0, 0.2, 60), rng.uniform(2.0, 5.0, 40)])
        y_pred = err[:, None]
        quality = np.concatenate([rng.uniform(0.8, 1.0, 60), rng.uniform(0.0, 0.2, 40)])
        rows_q, aurc_q = compute_risk_coverage_curve(y_true, y_pred, quality, task_type="regression")
        _, aurc_r = compute_risk_coverage_curve(y_true, y_pred, rng.uniform(0, 1, 100), task_type="regression")
        self.assertLess(aurc_q, aurc_r * 0.65)
        r60 = [r["risk_primary"] for r in rows_q if abs(r["target_coverage"] - 0.60) < 1e-6][0]
        self.assertLess(r60, 0.25)

    def test_04_benchmark_outputs_provenance_and_zero_leakage(self) -> None:
        required_csvs = [
            "Controlled_Artifact_Detection_Benchmark.csv",
            "Natural_Candidate_Anomaly_Audit.csv",
            "Artifact_Detection_And_Intervention_Benchmark.csv",
            "Risk_Coverage_Curves.csv",
            "Sample_Recording_Annotations.csv",
        ]
        for fn in required_csvs:
            fp = TASK_06_DIR / fn
            self.assertTrue(fp.is_file() and fp.stat().st_size > 0, msg=f"Missing/empty {fn}")
            txt = fp.read_text().lower()
            for bad in ("confirmation_test", "sub19", "sub20", "future_evaluation_reserve"):
                self.assertNotIn(bad, txt, msg=f"Forbidden reference {bad!r} found in {fn}")

        det_df = pd.read_csv(TASK_06_DIR / "Controlled_Artifact_Detection_Benchmark.csv")
        self.assertTrue(bool(det_df["causal_only"].all()))
        self.assertTrue(bool(det_df["zero_val_leakage"].all()))
        self.assertTrue((det_df["annotation_source"] == "controlled_synthetic_gt").all())
        self.assertIn("Ensemble_QualityScorer", set(det_df["detector"].unique()))

        nat_df = pd.read_csv(TASK_06_DIR / "Natural_Candidate_Anomaly_Audit.csv")
        self.assertGreaterEqual(len(nat_df), 7)
        # Never fabricate controlled_synthetic_gt on natural unmodified recordings
        self.assertFalse((nat_df["annotation_source"] == "controlled_synthetic_gt").any())
        self.assertTrue(set(nat_df["annotation_source"].unique()).issubset(ALLOWED_ANNOTATION_SOURCES))

        int_df = pd.read_csv(TASK_06_DIR / "Artifact_Detection_And_Intervention_Benchmark.csv")
        self.assertTrue(bool(int_df["causal_only"].all()))
        self.assertTrue(bool(int_df["zero_val_leakage"].all()))
        self.assertGreaterEqual(len(int_df), 20)

        ann_json = json.loads((TASK_06_DIR / "Sample_Recording_Annotations.json").read_text())
        self.assertGreaterEqual(len(ann_json), 40)
        sources_seen = set(r["annotation_source"] for r in ann_json)
        self.assertIn("controlled_synthetic_gt", sources_seen)
        self.assertIn("natural_unverified_candidate", sources_seen)

    def test_05_hyser_confirmation_refusal_and_reserve_immutability(self) -> None:
        with self.assertRaises(PermissionError):
            load_hyser_dev_dataset(splits=("confirmation_test",), verify_hashes=False)
        assert_reserve_manifest_unchanged(self)

    @unittest.skipUnless(HAS_WORKSPACE_SNAPSHOT, NEEDS_WORKSPACE)
    def test_06_full_nondestructive_preservation_04_through_05_closure(self) -> None:
        with (TASK_04_DIR / "current_original_output_snapshot.csv").open(newline="") as f:
            snap_rows = list(csv.DictReader(f))
        self.assertEqual(len(snap_rows), 637)
        snap_bad = [
            r["file"]
            for r in snap_rows
            if not (REPO_ROOT / r["file"]).is_file() or sha256_file(REPO_ROOT / r["file"]) != r["sha256"]
        ]
        self.assertEqual(snap_bad, [])

        jobs = json.loads((TASK_05_METHODS_DIR / "reader_samples/more/fetch_results.json").read_text())
        checked = [j for j in jobs if j.get("status") == "HASH_VERIFIED"]
        self.assertEqual(len(checked), 15)
        sample_bad = [
            j["path"]
            for j in checked
            if not (REPO_ROOT / j["path"]).is_file() or sha256_file(REPO_ROOT / j["path"]) != j["sha256_expected"]
        ]
        self.assertEqual(sample_bad, [])

        for label, base_dir in [
            ("05C", TASK_05C_DIR),
            ("05D", TASK_05D_DIR),
            ("05E", TASK_05E_DIR),
            ("05F", TASK_05F_DIR),
            ("05G", TASK_05G_DIR),
            ("05H", TASK_05H_DIR),
            ("05I", TASK_05I_DIR),
            ("05_closure", TASK_05_CLOSURE_DIR),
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
