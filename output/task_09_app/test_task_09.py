"""Automated headless end-to-end verification tests for Task 09 Interactive Web App.

Verifies:
  1. Flask UI HTML rendering (all 4 tabs present, zero external http/https CDN links).
  2. Every read-only backend JSON endpoint (`/api/overview`, `/api/benchmarks`,
     `/api/artifacts-summary`, `/api/modality`, `/api/data-selection`) returns verified
     non-empty real-data artifacts with exact privilege flags and zero confirmation/reserve tokens.
  3. Live interactive `/api/inspect` endpoint executes controlled artifact injection,
     live multi-signal `DemonstrationQualityScorer` triage, and Task 06 causal repair
     on ForceBand, NinaPro DB5, and HySER Dev (17-18), AND rejects non-permitted dataset keys (HTTP 400).
  4. HySER confirmation split refusal (`PermissionError`) and reserve manifest immutability.
  5. 100% non-destructive preservation of 637 Task 04 snapshots, 15 checked Task 05B
     samples, and all pinned Task 05C through Task 08 artifacts.
"""

from __future__ import annotations

import csv
import json
import os
import sys
import unittest
from pathlib import Path
from unittest import mock

TASK_09_DIR = Path(__file__).resolve().parent
REPO_ROOT = TASK_09_DIR.parents[1]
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
TASK_08_DIR = REPO_ROOT / "output" / "task_08_data_selection"

for p in (
    str(TASK_09_DIR),
    str(TASK_08_DIR),
    str(TASK_07_DIR),
    str(TASK_06_DIR),
    str(TASK_05_CLOSURE_DIR),
    str(TASK_05C_DIR),
    str(TASK_05_METHODS_DIR),
):
    if p not in sys.path:
        sys.path.insert(0, p)

from app import create_app
from hyser_data import EXPECTED_RESERVE_SHA256, load_hyser_dev_dataset, sha256_file
from data_requirements import (
    HAS_HYSER_RAW, HAS_HYSER_SMOKE, HAS_RESERVE_MANIFEST, HAS_WORKSPACE_SNAPSHOT, HAS_READER_SAMPLES,
    NEEDS_HYSER, NEEDS_HYSER_SMOKE, NEEDS_RESERVE, NEEDS_WORKSPACE, NEEDS_READER_SAMPLES,
    assert_reserve_manifest_unchanged,
)


class TestTask09InteractiveApp(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        cls.flask_app = create_app()
        cls.flask_app.config["TESTING"] = True
        cls.client = cls.flask_app.test_client()

    def test_01_ui_html_renders_all_4_tabs_offline_zero_cdn(self) -> None:
        resp = self.client.get("/")
        self.assertEqual(resp.status_code, 200)
        html = resp.get_data(as_text=True)
        for tab_id in ("tab-overview", "tab-inspector", "tab-benchmarks", "tab-lab"):
            self.assertIn(tab_id, html)
        # Strictly local-only: zero external CDN links
        self.assertNotIn("https://", html)
        self.assertNotIn("http://", html)

    def test_02_readonly_api_endpoints_return_verified_artifacts(self) -> None:
        # 1. Overview & Reproducibility Ledger
        r_ov = self.client.get("/api/overview")
        self.assertEqual(r_ov.status_code, 200)
        ov = r_ov.get_json()
        self.assertTrue(ov["preservation"]["reserve_manifest_intact"])
        self.assertFalse(ov["preservation"]["hyser_confirmation_19_20_exposed"])
        self.assertGreaterEqual(len(ov["results"]), 20)
        self.assertTrue(all((REPO_ROOT / r["path"]).is_file() and r["rows"] > 0 for r in ov["results"]))
        self.assertEqual(ov["n_method_families"], 13)

        # 2. Cross-Method Benchmarks (filtered & unfiltered)
        r_bm = self.client.get("/api/benchmarks?regime=zero_shot_K0")
        self.assertEqual(r_bm.status_code, 200)
        bm = r_bm.get_json()
        self.assertEqual(bm["n_total_master"], 324)
        self.assertGreater(bm["n_filtered"], 250)
        self.assertTrue(all(row["calibration_shots_k"] == 0 for row in bm["rows"]))

        # 3. Task 06 Artifact Summary
        r_t6 = self.client.get("/api/artifacts-summary")
        self.assertEqual(r_t6.status_code, 200)
        t6 = r_t6.get_json()
        self.assertGreaterEqual(len(t6["controlled_detection"]), 20)
        self.assertGreaterEqual(len(t6["natural_audit"]), 7)

        # 4. Task 07 Modality Ablations
        r_t7 = self.client.get("/api/modality?dataset_id=ForceBand")
        self.assertEqual(r_t7.status_code, 200)
        t7 = r_t7.get_json()
        self.assertGreaterEqual(t7["n_rows"], 15)

        # 5. Task 08 Data Selection
        r_t8 = self.client.get("/api/data-selection?dataset_id=ForceBand&pool_regime=corrupted_pool_40pct")
        self.assertEqual(r_t8.status_code, 200)
        t8 = r_t8.get_json()
        self.assertGreaterEqual(len(t8["rows"]), 25)

    def test_03_live_inspector_injection_scoring_repair_and_guardrails(self) -> None:
        # Live ForceBand 50 Hz powerline hum injection -> scoring -> causal repair
        r1 = self.client.post(
            "/api/inspect",
            json={
                "dataset_key": "ForceBand",
                "window_idx": 5,
                "artifact_type": "powerline_hum",
                "severity_tier": "severe",
                "seed": 42,
            },
        )
        self.assertEqual(r1.status_code, 200)
        d1 = r1.get_json()
        self.assertIn(d1["triage_action"], {"REPAIR_INTERVENE", "QUARANTINE_REJECT"})
        self.assertGreater(d1["rmse_corrupted"], 0.0)
        self.assertGreater(d1["rmse_reduction_pct"], 0.0)
        self.assertEqual(d1["annotation_record"]["annotation_source"], "controlled_synthetic_gt")
        self.assertIsNotNone(d1["psd"])

        # Live NinaPro DB5 electrode detachment
        r2 = self.client.post(
            "/api/inspect",
            json={
                "dataset_key": "NinaPro_DB5",
                "window_idx": 2,
                "artifact_type": "electrode_detachment",
                "severity_tier": "moderate",
                "seed": 42,
            },
        )
        self.assertEqual(r2.status_code, 200)
        d2 = r2.get_json()
        self.assertEqual(d2["dataset_key"], "NinaPro_DB5")
        self.assertGreater(len(d2["traces"]), 0)

        # Live HySER Dev 17-18 (permitted) unmodified inspection
        r3 = self.client.post(
            "/api/inspect",
            json={
                "dataset_key": "HySER_Dev_17_18",
                "window_idx": 0,
                "artifact_type": "none",
                "severity_tier": "moderate",
                "seed": 42,
            },
        )
        self.assertEqual(r3.status_code, 200)
        self.assertEqual(r3.get_json()["annotation_record"]["annotation_source"], "natural_unverified_candidate")

        # Hard refusal of non-permitted / confirmation dataset key
        r_bad = self.client.post("/api/inspect", json={"dataset_key": "hyser_confirmation_19_20"})
        self.assertEqual(r_bad.status_code, 400)

    def test_04_hyser_confirmation_refusal_and_reserve_immutability(self) -> None:
        with self.assertRaises(PermissionError):
            load_hyser_dev_dataset(splits=("confirmation_test",), verify_hashes=False)
        assert_reserve_manifest_unchanged(self)

    @unittest.skipUnless(HAS_WORKSPACE_SNAPSHOT, NEEDS_WORKSPACE)
    def test_05_full_preservation_04_through_08(self) -> None:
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
            ("06", TASK_06_DIR), ("07", TASK_07_DIR), ("08", TASK_08_DIR),
        ]:
            g = json.loads((base_dir / "Completion_Gate.json").read_text())
            bad = [
                n for n, exp in g["artifact_sha256"].items()
                if not (base_dir / n).is_file() or sha256_file(base_dir / n) != exp
            ]
            self.assertEqual(bad, [], msg=f"{label} preservation mismatch: {bad}")

    def test_06_clean_clone_synthetic_demo_fallback_mode(self) -> None:
        """Verify the Task 09 app runs 100% cleanly on a public GitHub clone when
        third-party raw dataset archives and Future_Evaluation_Reserve_Manifest.json are absent.
        """
        with mock.patch.dict(os.environ, {"EMG_APP_FORCE_DEMO_MODE": "1"}):
            r_ov = self.client.get("/api/overview")
            self.assertEqual(r_ov.status_code, 200)
            ov = r_ov.get_json()
            self.assertEqual(ov["preservation"]["reserve_manifest_status"], "excluded_from_public_repo")
            self.assertTrue(ov["preservation"]["reserve_manifest_intact"])

            for ds_key, a_type in [
                ("ForceBand", "powerline_hum"),
                ("NinaPro_DB5", "electrode_detachment"),
                ("emg2pose", "motion_drift_burst"),
                ("putEMG", "rail_clipping"),
                ("HySER_Dev_17_18", "desync_freeze_dropout"),
            ]:
                r = self.client.post(
                    "/api/inspect",
                    json={
                        "dataset_key": ds_key,
                        "window_idx": 0,
                        "artifact_type": a_type,
                        "severity_tier": "moderate",
                        "seed": 42,
                    },
                )
                self.assertEqual(r.status_code, 200, msg=f"Demo fallback failed for {ds_key}")
                d = r.get_json()
                self.assertEqual(d["data_source"], "synthetic_demo_fallback")
                self.assertIn(d["triage_action"], {"ACCEPT", "REPAIR_INTERVENE", "QUARANTINE_REJECT"})
                self.assertGreater(len(d["traces"]), 0)


if __name__ == "__main__":
    unittest.main(verbosity=2)
