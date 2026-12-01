"""Automated unit, regression, leakage, determinism, and preservation tests for shift-diagnostics.

Run with:
  PYTHONPATH=output/task_05c:output/task_05_methods python3 -m unittest discover -s output/task_05c -p 'test_*.py' -v
"""

from __future__ import annotations

import csv
import json
import sys
import unittest
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.linear_model import Ridge
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import RobustScaler, StandardScaler



from emgqlab.data import split_validation as sv
from emgqlab.diagnostics.conditioning_benchmark import (
    FixedSymClipper,
    MultiOutputHuberRegressor,
    TrainOnlyQuantileWinsorizer,
    TrainOnlyRegularizedSVD,
    select_alpha_inner_lopo,
)
from emgqlab.data.hyser_data import (
    EXPECTED_RESERVE_SHA256,
    load_hyser_dev_dataset,
    sha256_file,
)
from emgqlab.data.availability import (
    HAS_HYSER_RAW, HAS_HYSER_SMOKE, HAS_RESERVE_MANIFEST, HAS_WORKSPACE_SNAPSHOT, HAS_READER_SAMPLES,
    NEEDS_HYSER, NEEDS_HYSER_SMOKE, NEEDS_RESERVE, NEEDS_WORKSPACE, NEEDS_READER_SAMPLES,
    assert_reserve_manifest_unchanged,
)
from emgqlab.diagnostics.ridge_reconciliation import run_ridge_reconciliation
from emgqlab.diagnostics.shift_diagnostics import (
    FeatureShiftDiagnostics,
    classify_endpoint_vs_burst,
    correlate_shift_with_error,
)
from emgqlab.paths import DEV_DIAGNOSTICS_DIR, LEGACY_OUTPUT_DIR, READER_SAMPLES_DIR, REPORTS_DIR, REPO_ROOT, RESULTS_SHIFT
# Legacy per-stage folders of the original development workspace (dev-workspace checks only).
TASK_05C_DIR = LEGACY_OUTPUT_DIR / "task_05c"


class ZeroLeakageTests(unittest.TestCase):
    """Verify scalers, clip bounds, PCA transforms, and models fit strictly on train folds."""

    def setUp(self) -> None:
        rng = np.random.default_rng(42)
        self.X_tr = rng.normal(loc=2.0, scale=0.5, size=(120, 12))
        w = rng.normal(size=(12, 2))
        self.Y_tr = self.X_tr @ w + rng.normal(scale=0.1, size=(120, 2))
        self.X_clean_eval = rng.normal(loc=2.0, scale=0.5, size=(30, 12))
        self.X_poison_eval = self.X_clean_eval.copy()
        self.X_poison_eval[:5] = 1e9
        self.X_poison_eval[5:10] = -1e9

    def test_conditioning_pipelines_immune_to_validation_poisoning(self) -> None:
        factories = [
            lambda: Pipeline([("sc", StandardScaler()), ("reg", Ridge(alpha=10.0))]),
            lambda: Pipeline([("sc", RobustScaler()), ("reg", Ridge(alpha=10.0))]),
            lambda: Pipeline(
                [
                    ("win", TrainOnlyQuantileWinsorizer(0.01, 0.99)),
                    ("sc", StandardScaler()),
                    ("reg", Ridge(alpha=10.0)),
                ]
            ),
            lambda: Pipeline(
                [
                    ("sc", StandardScaler()),
                    ("clip", FixedSymClipper(3.0)),
                    ("reg", Ridge(alpha=10.0)),
                ]
            ),
            lambda: Pipeline(
                [
                    ("sc", StandardScaler()),
                    ("svd", TrainOnlyRegularizedSVD(variance_threshold=0.90)),
                    ("reg", Ridge(alpha=10.0)),
                ]
            ),
            lambda: Pipeline(
                [
                    ("sc", StandardScaler()),
                    ("svd", TrainOnlyRegularizedSVD(n_components=6)),
                    ("reg", MultiOutputHuberRegressor(alpha=10.0)),
                ]
            ),
        ]
        for make_pipe in factories:
            p1 = make_pipe().fit(self.X_tr, self.Y_tr)
            pred_clean_1 = p1.predict(self.X_clean_eval)

            # Score poisoned eval first, then clean eval — fitted state must never drift
            _ = p1.predict(self.X_poison_eval)
            pred_clean_2 = p1.predict(self.X_clean_eval)
            np.testing.assert_array_equal(pred_clean_1, pred_clean_2)

            # Separate fresh fit on same X_tr must yield bit-for-bit identical parameters
            p2 = make_pipe().fit(self.X_tr, self.Y_tr)
            np.testing.assert_array_equal(p1.named_steps["reg"].coef_, p2.named_steps["reg"].coef_)
            np.testing.assert_array_equal(
                p1.named_steps["reg"].intercept_, p2.named_steps["reg"].intercept_
            )

    def test_winsorizer_bounds_match_train_quantiles_only(self) -> None:
        win = TrainOnlyQuantileWinsorizer(0.05, 0.95).fit(self.X_tr)
        np.testing.assert_allclose(win.lo_, np.quantile(self.X_tr, 0.05, axis=0))
        np.testing.assert_allclose(win.hi_, np.quantile(self.X_tr, 0.95, axis=0))
        clipped = win.transform(self.X_poison_eval)
        self.assertTrue(np.all(clipped <= win.hi_ + 1e-12))
        self.assertTrue(np.all(clipped >= win.lo_ - 1e-12))

    def test_svd_variance_threshold_fit_train_only_and_deterministic(self) -> None:
        svd1 = TrainOnlyRegularizedSVD(variance_threshold=0.85).fit(self.X_tr)
        svd2 = TrainOnlyRegularizedSVD(variance_threshold=0.85).fit(self.X_tr)
        self.assertEqual(svd1.n_components_, svd2.n_components_)
        np.testing.assert_array_equal(svd1.components_, svd2.components_)
        self.assertGreaterEqual(float(np.sum(svd1.explained_variance_ratio_)), 0.85)
        _ = svd1.transform(self.X_poison_eval)
        np.testing.assert_array_equal(svd1.components_, svd2.components_)

    def test_inner_lopo_cv_deterministic_and_train_only(self) -> None:
        groups = np.repeat(np.arange(4), 30)
        a1 = select_alpha_inner_lopo(
            self.X_tr, self.Y_tr, groups, lambda: [("sc", StandardScaler())], (1.0, 10.0, 100.0)
        )
        a2 = select_alpha_inner_lopo(
            self.X_tr, self.Y_tr, groups, lambda: [("sc", StandardScaler())], (1.0, 10.0, 100.0)
        )
        self.assertEqual(a1, a2)
        self.assertIn(a1, (1.0, 10.0, 100.0))

    def test_shift_diagnostics_fit_strictly_on_train(self) -> None:
        d = FeatureShiftDiagnostics(knn_k=5).fit(self.X_tr)
        prec_before = d.precision_.copy()
        knn_med_before = d.train_knn_median_
        s_clean = d.score(self.X_clean_eval)
        s_poison = d.score(self.X_poison_eval)
        np.testing.assert_array_equal(d.precision_, prec_before)
        self.assertEqual(d.train_knn_median_, knn_med_before)
        self.assertGreater(float(np.max(s_poison["max_abs_z"])), float(np.max(s_clean["max_abs_z"])))

    @unittest.skipUnless(HAS_HYSER_RAW, NEEDS_HYSER)
    def test_hyser_loader_refuses_confirmation_and_enforces_disjoint_splits(self) -> None:
        with self.assertRaises(PermissionError):
            load_hyser_dev_dataset(splits=("confirmation_test",))
        with self.assertRaises(PermissionError):
            load_hyser_dev_dataset(splits=("train", "confirmation_test"))

        ds = load_hyser_dev_dataset(splits=("train", "validation"), verify_hashes=True)
        meta = ds["meta"]
        self.assertFalse(meta["subject"].isin(["19", "20"]).any())
        self.assertEqual(set(meta["split"].unique()), {"train", "validation"})

        # Verify zero participant/session/parent overlap using split-validation setup split_validation.py
        records = [
            {
                "dataset": "hyser",
                "split": r.split,
                "participant": r.subject,
                "session": f"{r.subject}_d{r.session}",
                "parent_recording": f"{r.subject}_d{r.session}_f{r.task}_s{r.sample}",
                "derivative": f"{r.subject}_d{r.session}_f{r.task}_s{r.sample}_w{r.window}",
            }
            for r in meta.itertuples(index=False)
        ]
        sv.validate(records, require_participant_disjoint=True)


class RidgeReconciliationTests(unittest.TestCase):
    """Verify exact deterministic reproduction of all three reconciled HySER Ridge results."""

    @unittest.skipUnless(HAS_HYSER_RAW, NEEDS_HYSER)
    def test_exact_reproduction_of_three_prior_ridge_numbers(self) -> None:
        res1 = run_ridge_reconciliation(write_outputs=False)
        res2 = run_ridge_reconciliation(write_outputs=False)

        # Exact deterministic repeatability
        self.assertEqual(
            res1["reproduced_task04_frozen_mae_V"],
            res2["reproduced_task04_frozen_mae_V"],
        )
        self.assertEqual(
            res1["reproduced_task05_exploratory_mae_V"],
            res2["reproduced_task05_exploratory_mae_V"],
        )

        # Confirmation derived arrays were never opened
        self.assertFalse(res1["confirmation_arrays_loaded"])

        # 1. original HySER diagnostics frozen ridge (0.35257 V)
        self.assertAlmostEqual(
            res1["reproduced_task04_frozen_mae_V"], 0.3525684927303279, places=12
        )
        self.assertAlmostEqual(
            res1["published_validation_equal_participant_mae_V"],
            res1["reproduced_task04_frozen_mae_V"],
            places=12,
        )
        self.assertLess(res1["scaler_mean_max_abs_diff_vs_frozen"], 1e-12)
        self.assertLess(res1["scaler_scale_max_abs_diff_vs_frozen"], 1e-12)
        self.assertLess(res1["coef_max_abs_diff_vs_frozen"], 1e-12)
        self.assertLess(res1["intercept_max_abs_diff_vs_frozen"], 1e-12)
        self.assertLess(res1["pred_max_abs_diff_frozen_vs_fresh"], 1e-12)

        # 2. Earlier method-benchmark exploratory ridge (0.07268 V)
        self.assertAlmostEqual(
            res1["reproduced_task05_exploratory_mae_V"], 0.07268205858837115, places=12
        )

        # 3. pilot bounded pilot confirmation ridge (0.802042 V from published summary CSV)
        self.assertAlmostEqual(
            res1["published_confirmation_equal_participant_mae_V"],
            0.8020422662985941,
            places=12,
        )

        # Verify hierarchical vs window MAE equivalence in reconciliation table
        df = res1["table"]
        prim = df[df["category"] == "primary_prior_result"]
        self.assertEqual(len(prim), 3)
        for _, row in prim.iterrows():
            self.assertAlmostEqual(
                float(row["reproduced_permitted_dev_mae_V"]),
                float(row["reproduced_hierarchical_mae_V"]),
                places=12,
            )


class ShiftDiagnosticsTests(unittest.TestCase):
    """Verify out-of-support distance metrics, error correlation, and rail-vs-burst separation."""

    def test_shift_metrics_monotonic_under_controlled_shift(self) -> None:
        rng = np.random.default_rng(7)
        # Low-rank correlated training cloud in R^10 (rank ~2 + tiny noise)
        z_latent = rng.normal(size=(200, 2))
        basis = rng.normal(size=(2, 10))
        X_tr = z_latent @ basis + rng.normal(scale=0.05, size=(200, 10))

        X_in = rng.normal(size=(50, 2)) @ basis + rng.normal(scale=0.05, size=(50, 10))
        X_shift = X_in.copy()
        X_shift[:, 0] += 15.0 * np.std(X_tr[:, 0])
        X_shift[:, 5] -= 15.0 * np.std(X_tr[:, 5])

        diag = FeatureShiftDiagnostics(knn_k=5, pca_variance_threshold=0.95).fit(X_tr)
        s_in = diag.score(X_in)
        s_sh = diag.score(X_shift)

        for key in (
            "max_abs_z",
            "mahalanobis_reg",
            "leverage_alpha10",
            "leverage_alpha1000",
            "pca_orth_residual",
            "knn_dist_ratio",
        ):
            self.assertGreater(
                float(np.median(s_sh[key])),
                float(np.median(s_in[key])) * 2.0,
                msg=f"Expected {key} to increase sharply under shift",
            )

    def test_correlation_detects_extrapolation_error_explosion(self) -> None:
        rng = np.random.default_rng(11)
        u = rng.normal(size=(300, 2))
        B = np.vstack([np.ones(8), np.linspace(-1, 1, 8)])
        X_tr = u @ B + rng.normal(scale=0.02, size=(300, 8))
        Y_tr = u[:, 0] * 2.0 + rng.normal(scale=0.05, size=300)

        sc = StandardScaler().fit(X_tr)
        rd = Ridge(alpha=0.01).fit(sc.transform(X_tr), Y_tr)

        # Eval with progressively larger off-manifold perturbations
        scales = np.linspace(0.0, 25.0, 100)
        X_ev = rng.normal(size=(100, 2)) @ B + rng.normal(scale=0.02, size=(100, 8))
        Y_ev = rng.normal(scale=0.1, size=100)
        X_ev[:, 3] += scales * np.std(X_tr[:, 3])
        err = np.abs(rd.predict(sc.transform(X_ev)) - Y_ev)

        diag = FeatureShiftDiagnostics(knn_k=5).fit(X_tr)
        scores = diag.score(X_ev)
        corrs = {r["distance_metric"]: r for r in correlate_shift_with_error(scores, err)}
        self.assertGreater(corrs["mahalanobis_reg"]["spearman_rho"], 0.7)
        self.assertGreater(corrs["mahalanobis_reg"]["tail_error_explosion_ratio"], 2.0)

    def test_classify_endpoint_vs_burst_and_float_unknown_adc(self) -> None:
        # 5 channels, 500 samples: ch0-ch2 normal, ch3 non-rail burst, ch4 rail-heavy burst
        t = np.linspace(0, 10, 500)
        dig = np.zeros((500, 5), dtype=np.int32)
        phys = np.zeros((500, 5), dtype=np.float64)
        for c in range(3):
            dig[:, c] = (1000 * np.sin(2 * np.pi * (c + 1) * t)).astype(np.int32)
            phys[:, c] = dig[:, c] / 10000.0
        # ch3: non-rail extreme RMS burst (stays strictly inside +/- 20000 digital, low gain -> huge V)
        dig[:, 3] = (18000 * np.sin(2 * np.pi * 5 * t)).astype(np.int32)
        phys[:, 3] = dig[:, 3] / 1000.0
        # ch4: rail-heavy extreme RMS burst (hits +/- 32767 for 60% of samples)
        dig[:, 4] = np.where(np.sin(2 * np.pi * 5 * t) >= 0, 32767, -32767)
        phys[:, 4] = dig[:, 4] / 1000.0

        rb = classify_endpoint_vs_burst(phys, digital_signal=dig)
        self.assertTrue(rb["digital_encoding_known"])
        self.assertEqual(rb["n_extreme_rms_burst_channels"], 2)
        self.assertEqual(rb["n_non_rail_extreme_rms_burst_channels"], 1)
        self.assertEqual(rb["n_rail_heavy_extreme_rms_burst_channels"], 1)

        # Float signal with unknown ADC must return None for endpoint occupancy
        rb_float = classify_endpoint_vs_burst(phys, digital_signal=None)
        self.assertFalse(rb_float["digital_encoding_known"])
        self.assertIsNone(rb_float["exact_endpoint_occupancy_rate"])
        self.assertIsNone(rb_float["near_rail_occupancy_rate"])


class PreservationAndDeliverablesTests(unittest.TestCase):
    """Non-destructive verification of original HySER diagnostics snapshot, 15 training samples, reserve hash, and 05C artifacts."""

    @unittest.skipUnless(HAS_WORKSPACE_SNAPSHOT, NEEDS_WORKSPACE)
    def test_637_task04_snapshot_files_preserved(self) -> None:
        snap_path = DEV_DIAGNOSTICS_DIR / "current_original_output_snapshot.csv"
        with snap_path.open(newline="") as f:
            rows = list(csv.DictReader(f))
        self.assertEqual(len(rows), 637)
        mismatches = []
        for row in rows:
            fp = REPO_ROOT / row["file"]
            if not fp.is_file() or sha256_file(fp) != row["sha256"]:
                mismatches.append(row["file"])
        self.assertEqual(mismatches, [], f"original HySER diagnostics snapshot mismatches: {mismatches[:5]}")

    @unittest.skipUnless(HAS_READER_SAMPLES, NEEDS_READER_SAMPLES)
    def test_15_checked_training_samples_preserved(self) -> None:
        fetch_path = READER_SAMPLES_DIR / "more" / "fetch_results.json"
        jobs = json.loads(fetch_path.read_text())
        checked = [j for j in jobs if j.get("status") == "HASH_VERIFIED"]
        self.assertEqual(len(checked), 15)
        bad = []
        for j in checked:
            fp = REPO_ROOT / j["path"]
            if not fp.is_file() or sha256_file(fp) != j["sha256_expected"]:
                bad.append(j["path"])
        self.assertEqual(bad, [], f"Training sample mismatches: {bad}")

    def test_evaluation_reserve_manifest_sha256_preserved(self) -> None:
        assert_reserve_manifest_unchanged(self)

    def test_required_task05c_deliverables_exist_and_schema_valid(self) -> None:
        for fname in (
            "Ridge_Reconciliation.csv",
            "Ridge_Reconciliation.md",
            "Shift_Diagnostics_Summary.csv",
            "HySER_Shift_Error_Correlation.csv",
            "Rail_vs_Burst_Diagnostics.csv",
            "Conditioning_Shift_Benchmark.csv",
        ):
            fp = (REPORTS_DIR if fname.endswith(".md") else RESULTS_SHIFT) / fname
            self.assertTrue(fp.is_file() and fp.stat().st_size > 0, f"Missing/empty {fname}")

        bench = pd.read_csv(RESULTS_SHIFT / "Conditioning_Shift_Benchmark.csv")
        self.assertTrue(bench["zero_val_leakage"].all())
        self.assertFalse(bench["force_history"].any())
        self.assertFalse(bench["task_label_input"].any())
        expected_families = {
            "reference_baseline",
            "standard_zscore",
            "robust_median_iqr",
            "winsorization_clipping",
            "pca_svd_projection",
            "huber_l2_linear",
        }
        self.assertTrue(expected_families.issubset(set(bench["strategy_family"].unique())))


if __name__ == "__main__":
    unittest.main(verbosity=2)
