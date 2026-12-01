"""Comprehensive unit, invariant, fault-sensitivity, leakage, and preservation tests for D1–D4.

Run with:
  PYTHONPATH=output/task_05d:output/task_05c:output/task_05_methods python3 -m unittest discover -s output/task_05d -p 'test_*.py' -v
"""

from __future__ import annotations

import csv
import json
import sys
import unittest
from pathlib import Path

import numpy as np
import pandas as pd



from emgqlab.methods.d1_signal_integrity import extract_d1_features
from emgqlab.methods.d2_time_domain import (
    D2TimeDomainExtractor,
    extract_d2_features,
    verify_hyser_mav_rms_equivalence,
)
from emgqlab.methods.d3_spectral import extract_d3_features, verify_parseval_consistency
from emgqlab.methods.d4_spatial import TrainOnlyConditionedSpatialFilter, extract_d4_intrinsic_features
from emgqlab.data.hyser_data import EXPECTED_RESERVE_SHA256, sha256_file
from emgqlab.data.availability import (
    HAS_HYSER_RAW, HAS_HYSER_SMOKE, HAS_RESERVE_MANIFEST, HAS_WORKSPACE_SNAPSHOT, HAS_READER_SAMPLES,
    NEEDS_HYSER, NEEDS_HYSER_SMOKE, NEEDS_RESERVE, NEEDS_WORKSPACE, NEEDS_READER_SAMPLES,
    assert_reserve_manifest_unchanged,
)
from emgqlab.paths import DEV_DIAGNOSTICS_DIR, LEGACY_OUTPUT_DIR, READER_SAMPLES_DIR, REPO_ROOT, RESULTS_METHODS
# Legacy per-stage folders of the original development workspace (dev-workspace checks only).
TASK_05C_DIR = LEGACY_OUTPUT_DIR / "task_05c"
TASK_05D_DIR = LEGACY_OUTPUT_DIR / "task_05d"


class MathematicalInvariantsTests(unittest.TestCase):
    """Verify Parseval energy consistency, Nyquist/short-window guards, rail NaNs, and MAV/RMS equivalence."""

    def test_parseval_energy_consistency(self) -> None:
        rng = np.random.default_rng(123)
        fs = 2000.0
        t = np.arange(512, dtype=np.float64) / fs
        sig = (
            1.2 * np.sin(2.0 * np.pi * 65.0 * t)[:, None]
            + 0.4 * np.cos(2.0 * np.pi * 180.0 * t)[:, None]
            + 0.3 * rng.normal(size=(512, 6))
        )
        windows = np.stack([sig, 2.5 * sig], axis=0)
        res = verify_parseval_consistency(windows, fs=fs)
        self.assertLess(res["max_rel_error"], 1e-12)

    def test_d3_nyquist_guards_and_short_window_safety(self) -> None:
        rng = np.random.default_rng(42)
        # Low-rate signal (fs=200 Hz like NinaPro DB5 -> Nyquist=100 Hz) & short window T=32 < 256
        X_low = rng.normal(size=(4, 32, 5))
        d3 = extract_d3_features(X_low, fs=200.0, nperseg=256)
        meta = d3["metadata"]
        self.assertEqual(meta["nyquist_hz"], 100.0)
        self.assertEqual(meta["effective_nperseg"], 32)
        self.assertEqual(meta["band_effective_bounds_hz"]["semg_20_150"], (20.0, 100.0))
        self.assertIsNone(meta["band_effective_bounds_hz"]["high_150_450"])
        self.assertTrue(np.all(np.isnan(d3["features"]["band_ratio_high_150_450"])))
        self.assertTrue(np.all(np.isfinite(d3["features"]["band_ratio_semg_20_150"])))
        self.assertTrue(np.all(d3["features"]["mdf"] <= d3["features"]["sef90"] + 1e-9))
        self.assertTrue(np.all(d3["features"]["sef90"] <= d3["features"]["sef95"] + 1e-9))
        self.assertTrue(np.all(d3["features"]["sef95"] <= 100.0 + 1e-9))

        # Ultra-low fs=80 Hz -> D1 mains 50/60 Hz both exceed Nyquist=40 Hz and must be NaN
        d1_ultra = extract_d1_features(X_low, fs=80.0)
        self.assertTrue(np.all(np.isnan(d1_ultra["per_channel"]["mains_hum_50hz_ratio"])))
        self.assertTrue(np.all(np.isnan(d1_ultra["per_channel"]["mains_hum_60hz_ratio"])))

    def test_d1_float_vs_int16_rail_nan_behavior(self) -> None:
        rng = np.random.default_rng(7)
        X = rng.normal(scale=0.1, size=(3, 256, 4))
        d1_float = extract_d1_features(X, fs=1000.0, digital_windows=None)
        self.assertFalse(d1_float["metadata"]["digital_encoding_known"])
        for k in ("digital_endpoint_occupancy", "near_rail_energy_share", "non_rail_burst_energy_ratio"):
            self.assertTrue(np.all(np.isnan(d1_float["per_channel"][k])), f"{k} must be NaN for float signals")

        D = np.clip(np.round(X * 50000.0), -32767, 32767)
        D[:, :10, 0] = 32767
        d1_int = extract_d1_features(X, fs=1000.0, digital_windows=D)
        self.assertTrue(d1_int["metadata"]["digital_encoding_known"])
        self.assertTrue(np.all(np.isfinite(d1_int["per_channel"]["digital_endpoint_occupancy"])))
        self.assertGreater(float(np.mean(d1_int["per_channel"]["digital_endpoint_occupancy"][:, 0])), 0.03)

    @unittest.skipUnless(HAS_HYSER_SMOKE, NEEDS_HYSER_SMOKE)
    def test_d2_exact_equivalence_with_task05c_hyser_mav_rms(self) -> None:
        eq = verify_hyser_mav_rms_equivalence()
        self.assertTrue(eq["exact_match_lt_1e14"])
        self.assertLess(eq["max_abs_diff_all_windows"], 1e-14)
        self.assertLess(eq["max_abs_diff_valid_windows"], 1e-14)

    def test_d2_permutation_entropy_bounds_and_scale_invariance(self) -> None:
        rng = np.random.default_rng(99)
        ramp = np.linspace(0.0, 1.0, 256)[None, :, None]
        noise = rng.normal(size=(2, 256, 3))
        pe_ramp = extract_d2_features(ramp, fs=1000.0)["features"]["perm_entropy"]
        pe_noise = extract_d2_features(noise, fs=1000.0)["features"]["perm_entropy"]
        pe_scaled = extract_d2_features(1000.0 * noise, fs=1000.0)["features"]["perm_entropy"]
        self.assertAlmostEqual(float(pe_ramp[0, 0]), 0.0, places=12)
        self.assertTrue(np.all(pe_noise > 0.90))
        self.assertTrue(np.all(pe_noise <= 1.0))
        np.testing.assert_allclose(pe_noise, pe_scaled, atol=1e-12)

    def test_d4_single_channel_fallback_and_2d_grid(self) -> None:
        rng = np.random.default_rng(13)
        x1 = rng.normal(size=(3, 128, 1))
        d4_1 = extract_d4_intrinsic_features(x1, geometry_verified=False)
        self.assertTrue(d4_1["metadata"]["single_channel_fallback"])
        self.assertFalse(d4_1["metadata"]["geometry_verified"])
        np.testing.assert_allclose(d4_1["features"]["cov_top1_ratio"], 1.0)
        np.testing.assert_allclose(d4_1["features"]["cov_participation_ratio"], 1.0)
        self.assertTrue(np.all(np.isnan(d4_1["features"]["corr_mean_abs_offdiag"])))

        x64 = rng.normal(size=(2, 128, 64))
        d4_64 = extract_d4_intrinsic_features(x64, grid_shape=(8, 8), geometry_verified=False)
        self.assertEqual(d4_64["metadata"]["grid_shape"], (8, 8))
        self.assertTrue(np.all((d4_64["features"]["spatial_centroid_row"] >= 0.0) & (d4_64["features"]["spatial_centroid_row"] <= 1.0)))


class D1FaultSensitivityTests(unittest.TestCase):
    """Verify directional monotonic response of D1 descriptors under controlled faults."""

    def test_controlled_fault_monotonic_responses(self) -> None:
        rng = np.random.default_rng(5)
        fs = 2000.0
        t = np.arange(512, dtype=np.float64) / fs
        # Correlated base EMG-like array
        common = rng.normal(scale=0.5, size=(6, 512, 1))
        base = common + 0.2 * rng.normal(size=(6, 512, 8))

        # 50 Hz hum injection
        hum_vals = []
        for amp in (0.0, 1.0, 4.0):
            x = base + amp * np.sin(2.0 * np.pi * 50.0 * t)[None, :, None]
            hum_vals.append(float(np.mean(extract_d1_features(x, fs=fs)["array_level"]["array_mean_mains_50hz_ratio"])))
        self.assertLess(hum_vals[0], hum_vals[1])
        self.assertLess(hum_vals[1], hum_vals[2])

        # Flatline injection
        flat_vals = []
        for n_flat in (0, 64, 256):
            x = base.copy()
            if n_flat > 0:
                x[:, :n_flat, 0] = 0.0
            flat_vals.append(float(np.mean(extract_d1_features(x, fs=fs)["array_level"]["array_max_flatline_run_frac"])))
        self.assertLess(flat_vals[0], flat_vals[1])
        self.assertLess(flat_vals[1], flat_vals[2])

        # Impulsive spike injection
        spike_vals = []
        for amp in (0.0, 10.0, 40.0):
            x = base.copy()
            x[:, 100, 0] += amp
            spike_vals.append(float(np.mean(extract_d1_features(x, fs=fs)["array_level"]["array_max_crest_factor"])))
        self.assertLess(spike_vals[0], spike_vals[1])
        self.assertLess(spike_vals[1], spike_vals[2])

        # Uncorrelated Gaussian noise -> cross-channel correlation decreases
        corr_vals = []
        for amp in (0.0, 1.0, 5.0):
            x = base + amp * rng.normal(size=base.shape)
            corr_vals.append(float(np.mean(extract_d1_features(x, fs=fs)["array_level"]["array_mean_abs_cross_channel_corr"])))
        self.assertGreater(corr_vals[0], corr_vals[1])
        self.assertGreater(corr_vals[1], corr_vals[2])

    def test_synthetic_corruption_sensitivity_csv_passes_all(self) -> None:
        csv_path = RESULTS_METHODS / "D1_Synthetic_Corruption_Sensitivity.csv"
        self.assertTrue(csv_path.is_file() and csv_path.stat().st_size > 0)
        df = pd.read_csv(csv_path)
        self.assertTrue(df["monotonic_pass"].all())
        self.assertGreaterEqual(df["fault_type"].nunique(), 5)


class ZeroLeakageTests(unittest.TestCase):
    """Verify D2 deadbands and D4 spatial filters fit strictly on train folds and bound extreme bursts."""

    def setUp(self) -> None:
        rng = np.random.default_rng(77)
        self.X_tr = rng.normal(scale=0.5, size=(40, 128, 8))
        self.Y_tr = np.mean(np.abs(self.X_tr[:, :, :2]), axis=1) + 0.1 * rng.normal(size=(40, 2))
        self.X_clean = rng.normal(scale=0.5, size=(12, 128, 8))
        self.X_poison = self.X_clean.copy()
        self.X_poison[:4] = 1e9

    def test_d2_deadbands_immune_to_validation_poisoning(self) -> None:
        ext1 = D2TimeDomainExtractor(fs=1000.0).fit(self.X_tr)
        out1 = ext1.transform(self.X_clean)
        _ = ext1.transform(self.X_poison)
        out2 = ext1.transform(self.X_clean)
        np.testing.assert_array_equal(out1, out2)

        ext2 = D2TimeDomainExtractor(fs=1000.0).fit(self.X_tr)
        np.testing.assert_array_equal(ext1.zc_threshold_, ext2.zc_threshold_)
        np.testing.assert_array_equal(ext1.ssc_threshold_, ext2.ssc_threshold_)
        np.testing.assert_array_equal(ext1.wamp_threshold_, ext2.wamp_threshold_)

    def test_d4_spatial_filters_immune_to_poisoning_and_bound_bursts(self) -> None:
        for mode in ("spatial_pca", "whitened_pca", "supervised_csp"):
            f1 = TrainOnlyConditionedSpatialFilter(mode=mode, n_components=4).fit(self.X_tr, self.Y_tr)
            clean_1 = f1.transform(self.X_clean)
            poison_out = f1.transform(self.X_poison)
            clean_2 = f1.transform(self.X_clean)

            # Fitted state unaffected by validation poisoning
            np.testing.assert_array_equal(clean_1, clean_2)

            # Out-of-support 1e9 bursts strictly bounded inside train post-clip bounds
            self.assertTrue(np.all(np.isfinite(poison_out)))
            self.assertTrue(np.all(poison_out <= f1.post_hi_ + 1e-12))
            self.assertTrue(np.all(poison_out >= f1.post_lo_ - 1e-12))


class PreservationAndDeliverablesTests(unittest.TestCase):
    """Non-destructive preservation checks for original HySER diagnostics, reader verification, shift-diagnostics, and D1–D4 deliverables."""

    @unittest.skipUnless(HAS_WORKSPACE_SNAPSHOT, NEEDS_WORKSPACE)
    def test_637_task04_snapshot_files_preserved(self) -> None:
        with (DEV_DIAGNOSTICS_DIR / "current_original_output_snapshot.csv").open(newline="") as f:
            rows = list(csv.DictReader(f))
        self.assertEqual(len(rows), 637)
        bad = [
            r["file"]
            for r in rows
            if not (REPO_ROOT / r["file"]).is_file() or sha256_file(REPO_ROOT / r["file"]) != r["sha256"]
        ]
        self.assertEqual(bad, [], f"original HySER diagnostics snapshot mismatches: {bad[:5]}")

    @unittest.skipUnless(HAS_READER_SAMPLES, NEEDS_READER_SAMPLES)
    def test_15_checked_training_samples_preserved(self) -> None:
        jobs = json.loads((READER_SAMPLES_DIR / "more/fetch_results.json").read_text())
        checked = [j for j in jobs if j.get("status") == "HASH_VERIFIED"]
        self.assertEqual(len(checked), 15)
        bad = [
            j["path"]
            for j in checked
            if not (REPO_ROOT / j["path"]).is_file() or sha256_file(REPO_ROOT / j["path"]) != j["sha256_expected"]
        ]
        self.assertEqual(bad, [], f"Checked training sample mismatches: {bad}")

    def test_evaluation_reserve_manifest_sha256_preserved(self) -> None:
        assert_reserve_manifest_unchanged(self)

    @unittest.skipUnless(HAS_WORKSPACE_SNAPSHOT, NEEDS_WORKSPACE)
    def test_task05c_artifacts_unmodified(self) -> None:
        gate = json.loads((TASK_05C_DIR / "Completion_Gate.json").read_text())
        for name, expected_sha in gate["artifact_sha256"].items():
            self.assertEqual(sha256_file(TASK_05C_DIR / name), expected_sha, f"shift-diagnostics modified: {name}")

    def test_task05d_csv_deliverables_valid(self) -> None:
        for fn in (
            "D1_Synthetic_Corruption_Sensitivity.csv",
            "D1_D4_Dataset_Verification.csv",
            "D1_D4_HySER_Dev_Summary.csv",
        ):
            fp = RESULTS_METHODS / fn
            self.assertTrue(fp.is_file() and fp.stat().st_size > 0, f"Missing/empty {fn}")

        ver = pd.read_csv(RESULTS_METHODS / "D1_D4_Dataset_Verification.csv")
        self.assertGreaterEqual(len(ver), 12)
        self.assertTrue((ver["status"] == "PASS").all())
        self.assertEqual(int(ver["d1_unexpected_nan_count"].sum()), 0)
        self.assertEqual(int(ver["d2_unexpected_nan_count"].sum()), 0)
        self.assertEqual(int(ver["d3_unexpected_nan_count"].sum()), 0)
        self.assertEqual(int(ver["d4_unexpected_nan_count"].sum()), 0)

        dev = pd.read_csv(RESULTS_METHODS / "D1_D4_HySER_Dev_Summary.csv")
        self.assertTrue(dev["zero_val_leakage"].all())
        self.assertFalse(dev["force_history"].any())
        self.assertFalse(dev["task_label_input"].any())
        self.assertTrue({"D1", "D2", "D3", "D4", "D1+D2+D3+D4"}.issubset(set(dev["method_family"].unique())))


if __name__ == "__main__":
    unittest.main(verbosity=2)
