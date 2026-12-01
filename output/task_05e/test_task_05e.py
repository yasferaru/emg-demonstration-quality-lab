"""Comprehensive unit, leakage, causality, determinism, and preservation tests for Task 05E.

Run with:
  PYTHONPATH=output/task_05e:output/task_05d:output/task_05c:output/task_05_methods python3 -m unittest discover -s output/task_05e -p 'test_*.py' -v
"""

from __future__ import annotations

import csv
import json
import sys
import unittest
from pathlib import Path

import numpy as np
import pandas as pd

TASK_05E_DIR = Path(__file__).resolve().parent
REPO_ROOT = TASK_05E_DIR.parents[1]
TASK_04_DIR = REPO_ROOT / "output" / "task_04_diagnostics"
TASK_05_METHODS_DIR = REPO_ROOT / "output" / "task_05_methods"
TASK_05C_DIR = REPO_ROOT / "output" / "task_05c"
TASK_05D_DIR = REPO_ROOT / "output" / "task_05d"

for p in (str(TASK_05E_DIR), str(TASK_05D_DIR), str(TASK_05C_DIR), str(TASK_05_METHODS_DIR)):
    if p not in sys.path:
        sys.path.insert(0, p)

from d5_regressors import (
    ConditionedD5Regressor,
    D5_REGRESSOR_FAMILIES,
    TrainOnlyConditionedPreprocessor,
    TrainOnlyFiniteColumnImputer,
)
from d5_temporal_classifiers import (
    ConditionedD5Classifier,
    TrainOnlyCausalEMASmoother,
    TrainOnlyCausalMarkovFilter,
    build_causal_lag_features,
    verify_causal_lag_boundaries,
)
from hyser_data import EXPECTED_RESERVE_SHA256, sha256_file
from data_requirements import (
    HAS_HYSER_RAW, HAS_HYSER_SMOKE, HAS_RESERVE_MANIFEST, HAS_WORKSPACE_SNAPSHOT, HAS_READER_SAMPLES,
    NEEDS_HYSER, NEEDS_HYSER_SMOKE, NEEDS_RESERVE, NEEDS_WORKSPACE, NEEDS_READER_SAMPLES,
    assert_reserve_manifest_unchanged,
)


class ZeroLeakageAndNaNSafetyTests(unittest.TestCase):
    """Verify zero validation leakage across D5 imputers, scalers, PLS, inner-CV, and classifiers."""

    def setUp(self) -> None:
        rng = np.random.default_rng(42)
        self.X_tr = rng.normal(loc=1.0, scale=0.5, size=(90, 12))
        # Inject an all-NaN column (e.g. float-rail or Nyquist-masked column) and a sparse NaN
        self.X_tr[:, 3] = np.nan
        self.X_tr[5, 7] = np.nan
        W = rng.normal(size=(12, 2))
        W[3, :] = 0.0
        X_clean_fill = np.nan_to_num(self.X_tr, nan=1.0)
        self.Y_tr = X_clean_fill @ W + rng.normal(scale=0.1, size=(90, 2))
        self.groups_tr = np.repeat(np.arange(3), 30)

        self.X_ev_clean = rng.normal(loc=1.0, scale=0.5, size=(30, 12))
        self.X_ev_clean[:, 3] = np.nan
        self.X_ev_clean[2, 7] = np.nan
        self.X_ev_poison = self.X_ev_clean.copy()
        self.X_ev_poison[:5, :3] = 1e9
        self.X_ev_poison[5:10, 4:6] = -1e9

        # Classification synthetic targets & trial IDs
        self.y_cls_tr = (self.Y_tr[:, 0] > np.median(self.Y_tr[:, 0])).astype(int)
        self.tids_tr = np.repeat(np.arange(3), 30)
        self.tids_ev = np.repeat(np.arange(2), 15)

    def test_finite_column_imputer_drops_all_nan_and_uses_train_medians_only(self) -> None:
        imp = TrainOnlyFiniteColumnImputer().fit(self.X_tr)
        self.assertEqual(imp.n_features_kept_, 11)
        self.assertFalse(imp.keep_mask_[3])
        med_before = imp.medians_.copy()
        out_clean_1 = imp.transform(self.X_ev_clean)
        _ = imp.transform(self.X_ev_poison)
        out_clean_2 = imp.transform(self.X_ev_clean)
        self.assertTrue(np.all(np.isfinite(out_clean_1)))
        np.testing.assert_array_equal(out_clean_1, out_clean_2)
        np.testing.assert_array_equal(imp.medians_, med_before)

    def test_all_d5_regressors_immune_to_validation_poisoning_and_deterministic(self) -> None:
        for model_name, _ in D5_REGRESSOR_FAMILIES:
            m1 = ConditionedD5Regressor(model_name=model_name, seed=42).fit(
                self.X_tr, self.Y_tr, groups=self.groups_tr
            )
            p1 = m1.predict(self.X_ev_clean)
            p_poison = m1.predict(self.X_ev_poison)
            p1_after = m1.predict(self.X_ev_clean)

            self.assertTrue(np.all(np.isfinite(p1)), f"Non-finite clean pred for {model_name}")
            self.assertTrue(np.all(np.isfinite(p_poison)), f"Non-finite poison pred for {model_name}")
            np.testing.assert_array_equal(p1, p1_after)

            # Exact deterministic reproducibility across fresh run with same seed
            m2 = ConditionedD5Regressor(model_name=model_name, seed=42).fit(
                self.X_tr, self.Y_tr, groups=self.groups_tr
            )
            p2 = m2.predict(self.X_ev_clean)
            np.testing.assert_allclose(p1, p2, atol=1e-12, err_msg=f"Non-deterministic {model_name}")

    def test_all_d5_classifiers_and_smoothers_zero_leakage_and_deterministic(self) -> None:
        configs = [
            ("majority_dummy", 0, "none"),
            ("logreg_l2_inner_cv", 0, "none"),
            ("lda_shrinkage", 0, "none"),
            ("random_forest_clf", 0, "none"),
            ("hist_gb_clf", 0, "none"),
            ("logreg_l2_inner_cv", 3, "none"),
            ("logreg_l2_inner_cv", 0, "causal_ema"),
            ("lda_shrinkage", 0, "causal_markov"),
        ]
        for name, lags, smoother in configs:
            c1 = ConditionedD5Classifier(
                model_name=name, n_lags=lags, post_smoother=smoother, seed=42
            ).fit(self.X_tr, self.y_cls_tr, trial_ids=self.tids_tr, groups=self.groups_tr)
            p1 = c1.predict_proba(self.X_ev_clean, trial_ids=self.tids_ev)
            _ = c1.predict_proba(self.X_ev_poison, trial_ids=self.tids_ev)
            p1_after = c1.predict_proba(self.X_ev_clean, trial_ids=self.tids_ev)
            np.testing.assert_array_equal(p1, p1_after)

            c2 = ConditionedD5Classifier(
                model_name=name, n_lags=lags, post_smoother=smoother, seed=42
            ).fit(self.X_tr, self.y_cls_tr, trial_ids=self.tids_tr, groups=self.groups_tr)
            p2 = c2.predict_proba(self.X_ev_clean, trial_ids=self.tids_ev)
            np.testing.assert_allclose(p1, p2, atol=1e-12)


class CausalBoundaryTests(unittest.TestCase):
    """Verify strict causality: zero future-frame leakage and zero cross-trial bleed."""

    def test_causal_lag_builder_strict_boundaries(self) -> None:
        rng = np.random.default_rng(17)
        X = rng.normal(size=(30, 4))
        tids = np.array([0] * 10 + [1] * 10 + [2] * 10)

        for pad_mode in ("edge", "zero"):
            res = verify_causal_lag_boundaries(X, tids, n_lags=3, pad_mode=pad_mode)
            self.assertTrue(res["no_future_leak"])
            self.assertTrue(res["no_cross_trial_bleed"])
            self.assertTrue(res["all_passed"])

        # Explicit check: first row of trial 1 (index 10) with edge padding must repeat X[10], never X[9]!
        lagged = build_causal_lag_features(X, tids, n_lags=3, pad_mode="edge")
        expected_row10 = np.concatenate([X[10], X[10], X[10], X[10]])
        np.testing.assert_array_equal(lagged[10], expected_row10)

        # Explicit check: row 12 of trial 1 has lags [X[10], X[10], X[11], X[12]]
        expected_row12 = np.concatenate([X[10], X[10], X[11], X[12]])
        np.testing.assert_array_equal(lagged[12], expected_row12)

    def test_causal_ema_and_markov_reset_at_trial_boundaries_and_no_future_leak(self) -> None:
        probs = np.array(
            [
                [0.9, 0.1],
                [0.8, 0.2],
                [0.2, 0.8],
                [0.1, 0.9],
                [0.7, 0.3],
                [0.6, 0.4],
            ],
            dtype=np.float64,
        )
        tids = np.array([0, 0, 0, 1, 1, 1])

        ema = TrainOnlyCausalEMASmoother(gamma=0.5)
        sm = ema.smooth(probs, tids)
        # Trial 1 start (index 3) must equal raw probs[3] (reset at trial boundary!)
        np.testing.assert_array_equal(sm[3], probs[3])
        # Poisoning future index 5 must not affect indices 0..4
        probs_fut = probs.copy()
        probs_fut[5] = [0.01, 0.99]
        sm_fut = ema.smooth(probs_fut, tids)
        np.testing.assert_array_equal(sm[:5], sm_fut[:5])

        # Markov forward filter resets cleanly at trial boundary and never looks ahead
        mk = TrainOnlyCausalMarkovFilter(laplace_alpha=1.0).fit(
            np.array([0, 0, 1, 1, 0, 0]), tids, np.array([0, 1])
        )
        f1 = mk.filter(probs, tids)
        f_fut = mk.filter(probs_fut, tids)
        np.testing.assert_array_equal(f1[:5], f_fut[:5])
        # Poisoning trial 0 must not affect trial 1
        probs_cross = probs.copy()
        probs_cross[:3] = [0.001, 0.999]
        f_cross = mk.filter(probs_cross, tids)
        np.testing.assert_array_equal(f1[3:], f_cross[3:])


class PreservationAndDeliverablesTests(unittest.TestCase):
    """Verify non-destructive preservation of Task 04/05B/05C/05D and validity of Task 05E outputs."""

    @unittest.skipUnless(HAS_WORKSPACE_SNAPSHOT, NEEDS_WORKSPACE)
    def test_637_task04_snapshot_files_preserved(self) -> None:
        with (TASK_04_DIR / "current_original_output_snapshot.csv").open(newline="") as f:
            rows = list(csv.DictReader(f))
        self.assertEqual(len(rows), 637)
        bad = [
            r["file"]
            for r in rows
            if not (REPO_ROOT / r["file"]).is_file() or sha256_file(REPO_ROOT / r["file"]) != r["sha256"]
        ]
        self.assertEqual(bad, [], f"Task 04 snapshot mismatches: {bad[:5]}")

    @unittest.skipUnless(HAS_READER_SAMPLES, NEEDS_READER_SAMPLES)
    def test_15_checked_training_samples_preserved(self) -> None:
        jobs = json.loads((TASK_05_METHODS_DIR / "reader_samples/more/fetch_results.json").read_text())
        checked = [j for j in jobs if j.get("status") == "HASH_VERIFIED"]
        self.assertEqual(len(checked), 15)
        bad = [
            j["path"]
            for j in checked
            if not (REPO_ROOT / j["path"]).is_file() or sha256_file(REPO_ROOT / j["path"]) != j["sha256_expected"]
        ]
        self.assertEqual(bad, [], f"Training sample mismatches: {bad}")

    def test_evaluation_reserve_manifest_sha256_preserved(self) -> None:
        assert_reserve_manifest_unchanged(self)

    @unittest.skipUnless(HAS_WORKSPACE_SNAPSHOT, NEEDS_WORKSPACE)
    def test_task05c_and_task05d_pinned_artifacts_unmodified(self) -> None:
        for gate_path, base_dir in [
            (TASK_05C_DIR / "Completion_Gate.json", TASK_05C_DIR),
            (TASK_05D_DIR / "Completion_Gate.json", TASK_05D_DIR),
        ]:
            gate = json.loads(gate_path.read_text())
            for name, exp_sha in gate["artifact_sha256"].items():
                self.assertEqual(sha256_file(base_dir / name), exp_sha, f"Modified {base_dir.name}/{name}")

    def test_task05e_benchmark_deliverables_valid(self) -> None:
        csv_path = TASK_05E_DIR / "D5_Classical_Benchmark.csv"
        md_path = TASK_05E_DIR / "D5_Model_Comparison_Summary.md"
        self.assertTrue(csv_path.is_file() and csv_path.stat().st_size > 0)
        self.assertTrue(md_path.is_file() and md_path.stat().st_size > 0)

        df = pd.read_csv(csv_path)
        self.assertTrue(df["zero_val_leakage"].all())
        self.assertTrue(df["causal_only"].all())
        self.assertFalse(df["force_history"].any())
        self.assertFalse(df["task_label_input"].any())
        self.assertTrue({"regression", "classification"}.issubset(set(df["task_type"].unique())))
        self.assertGreaterEqual(df["dataset"].nunique(), 5)
        expected_reg_fams = {
            "reference_baseline",
            "linear_regularized",
            "latent_space",
            "kernel_regression",
            "tree_ensemble",
            "causal_temporal",
        }
        self.assertTrue(expected_reg_fams.issubset(set(df["model_family"].unique())))


if __name__ == "__main__":
    unittest.main(verbosity=2)
