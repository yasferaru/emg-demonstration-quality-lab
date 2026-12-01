"""Comprehensive unit, physiological, synthetic MU recovery, leakage, and preservation tests for D6–D7.

Run with:
  PYTHONPATH=output/task_05f:output/task_05e:output/task_05d:output/task_05c:output/task_05_methods python3 -m unittest discover -s output/task_05f -p 'test_*.py' -v
"""

from __future__ import annotations

import csv
import json
import sys
import unittest
from pathlib import Path

import numpy as np
import pandas as pd



from emgqlab.methods.d6_biomechanics import (
    D6BiomechanicsRegressor,
    TrainOnlyBiomechanicsTransformer,
    causal_activation_velocity,
    causal_second_order_excitation,
    nonlinear_muscle_activation,
)
from emgqlab.methods.d7_motor_unit import (
    TrainOnlyMotorUnitDecomposer,
    causal_spatiotemporal_extend,
)
from emgqlab.data.hyser_data import EXPECTED_RESERVE_SHA256, sha256_file
from emgqlab.data.availability import (
    HAS_HYSER_RAW, HAS_HYSER_SMOKE, HAS_RESERVE_MANIFEST, HAS_WORKSPACE_SNAPSHOT, HAS_READER_SAMPLES,
    NEEDS_HYSER, NEEDS_HYSER_SMOKE, NEEDS_RESERVE, NEEDS_WORKSPACE, NEEDS_READER_SAMPLES,
    assert_reserve_manifest_unchanged,
)
from emgqlab.paths import DEV_DIAGNOSTICS_DIR, LEGACY_OUTPUT_DIR, READER_SAMPLES_DIR, REPORTS_DIR, REPO_ROOT, RESULTS_METHODS
# Legacy per-stage folders of the original development workspace (dev-workspace checks only).
TASK_05C_DIR = LEGACY_OUTPUT_DIR / "task_05c"
TASK_05D_DIR = LEGACY_OUTPUT_DIR / "task_05d"
TASK_05E_DIR = LEGACY_OUTPUT_DIR / "task_05e"
TASK_05F_DIR = LEGACY_OUTPUT_DIR / "task_05f"


class D6BiomechanicsTests(unittest.TestCase):
    """Verify causal twitch recursion stability, trial resets, activation bounds, and zero leakage."""

    def test_causal_twitch_stability_trial_reset_and_zero_future_leak(self) -> None:
        # Constant step u=0.6 -> steady-state e must stay exactly 0.6 (unity DC gain)
        u_const = np.full((20, 4), 0.6, dtype=np.float64)
        tids_single = np.zeros(20, dtype=int)
        e_const = causal_second_order_excitation(u_const, tids_single, pole1=0.5, pole2=0.3, emd_lag=1)
        np.testing.assert_allclose(e_const, 0.6, atol=1e-12)

        # Two trials: verify trial-boundary reset & zero future lookahead
        rng = np.random.default_rng(7)
        u = rng.uniform(0.0, 1.0, size=(30, 4))
        tids = np.array([0] * 15 + [1] * 15)
        e_base = causal_second_order_excitation(u, tids, pole1=0.6, pole2=0.4, emd_lag=2)
        self.assertTrue(np.all((e_base >= 0.0) & (e_base <= 1.0)))

        # Poison trial 0 -> trial 1 must remain bit-for-bit identical
        u_cross = u.copy()
        u_cross[:15] = 1.0
        e_cross = causal_second_order_excitation(u_cross, tids, pole1=0.6, pole2=0.4, emd_lag=2)
        np.testing.assert_array_equal(e_base[15:], e_cross[15:])

        # Poison future frames 20..29 -> frames 0..19 must remain bit-for-bit identical
        u_fut = u.copy()
        u_fut[20:] = 0.0
        e_fut = causal_second_order_excitation(u_fut, tids, pole1=0.6, pole2=0.4, emd_lag=2)
        np.testing.assert_array_equal(e_base[:20], e_fut[:20])

        # Velocity a_dot resets to 0.0 at trial boundary index 15
        adot = causal_activation_velocity(e_base, tids)
        np.testing.assert_array_equal(adot[0], np.zeros(4))
        np.testing.assert_array_equal(adot[15], np.zeros(4))

    def test_nonlinear_activation_bounds_and_monotonicity(self) -> None:
        grid = np.linspace(0.0, 1.0, 101)
        for sh_A in (-2.9, -2.0, -1.0, -0.1, 0.0):
            a = nonlinear_muscle_activation(grid, shape_A=sh_A)
            self.assertAlmostEqual(float(a[0]), 0.0, places=12)
            self.assertAlmostEqual(float(a[-1]), 1.0, places=12)
            self.assertTrue(np.all((a >= 0.0) & (a <= 1.0)))
            self.assertTrue(np.all(np.diff(a) >= -1e-12))

    def test_d6_zero_leakage_and_burst_bounding(self) -> None:
        rng = np.random.default_rng(42)
        X_tr = np.abs(rng.normal(scale=0.5, size=(60, 10)))
        Y_tr = X_tr[:, :2] * 2.0 + 0.05 * rng.normal(size=(60, 2))
        tids_tr = np.repeat(np.arange(3), 20)
        groups_tr = tids_tr.copy()

        X_ev_clean = np.abs(rng.normal(scale=0.5, size=(20, 10)))
        X_ev_poison = X_ev_clean.copy()
        X_ev_poison[:5] = 1e9
        tids_ev = np.zeros(20, dtype=int)

        bio = TrainOnlyBiomechanicsTransformer(n_synergies=4, seed=42).fit(X_tr, trial_ids=tids_tr)
        f_clean_1 = bio.transform(X_ev_clean, trial_ids=tids_ev)
        f_poison = bio.transform(X_ev_poison, trial_ids=tids_ev)
        f_clean_2 = bio.transform(X_ev_clean, trial_ids=tids_ev)

        np.testing.assert_array_equal(f_clean_1, f_clean_2)
        # First 10 columns are activations a(t) — must remain strictly in [0, 1] even for 1e9 bursts!
        self.assertTrue(np.all(np.isfinite(f_poison)))
        self.assertTrue(np.all((f_poison[:, :10] >= 0.0) & (f_poison[:, :10] <= 1.0)))

        reg = D6BiomechanicsRegressor(n_synergies=4, emd_candidates=(0, 1), shape_A_candidates=(-1.5, 0.0), seed=42)
        reg.fit(X_tr, Y_tr, trial_ids=tids_tr, groups=groups_tr)
        p1 = reg.predict(X_ev_clean, trial_ids=tids_ev)
        p_pois = reg.predict(X_ev_poison, trial_ids=tids_ev)
        p2 = reg.predict(X_ev_clean, trial_ids=tids_ev)
        np.testing.assert_array_equal(p1, p2)
        self.assertTrue(np.all(np.isfinite(p_pois)))


class D7MotorUnitBSSTests(unittest.TestCase):
    """Verify synthetic MU spike-train recovery, causal extension, and zero validation leakage."""

    def test_synthetic_motor_unit_spike_train_recovery(self) -> None:
        """Simulate 3 sparse motor-unit pulse trains mixed across 12 surface EMG channels."""
        rng = np.random.default_rng(101)
        fs = 2000.0
        W, T, C, n_mu = 24, 500, 12, 3
        total_T = W * T

        # Generate 3 sparse, distinct firing-rate modulated spike trains (refractory >= 25ms)
        spikes = np.zeros((total_T, n_mu), dtype=np.float64)
        true_rates = np.zeros((W, n_mu), dtype=np.float64)
        for m in range(n_mu):
            # Modulate firing rate sinusoidally across windows so true rate varies
            for w in range(W):
                n_sp = int(round(3 + 5 * (0.5 + 0.5 * np.sin(2.0 * np.pi * (w + 3 * m) / W))))
                # Place spikes spaced by at least 40 samples (20 ms)
                grid = np.linspace(25, T - 25, n_sp, dtype=int)
                jitter = rng.integers(-5, 6, size=len(grid))
                pos = np.clip(grid + jitter, 10, T - 10)
                spikes[w * T + pos, m] = 1.0
                true_rates[w, m] = float(len(pos)) / (T / fs)

        # Convolve each MU with a short 9-sample biphasic MUAP template and mix spatially across 12 channels
        t_ap = np.linspace(-1.0, 1.0, 9)
        templates = [
            np.exp(-4 * t_ap**2) - 0.5 * np.exp(-4 * (t_ap - 0.5) ** 2),
            np.exp(-5 * (t_ap + 0.2) ** 2) - 0.6 * np.exp(-5 * (t_ap - 0.4) ** 2),
            np.exp(-3 * t_ap**2) * np.cos(2.5 * t_ap),
        ]
        # Well-conditioned spatial mixing matrix (n_mu x C)
        A_mix = np.linalg.qr(rng.normal(size=(C, n_mu)))[0].T  # (n_mu, C) orthonormal rows
        emg_clean = np.zeros((total_T, C), dtype=np.float64)
        for m in range(n_mu):
            ap_sig = np.convolve(spikes[:, m], templates[m], mode="same")
            emg_clean += ap_sig[:, None] * A_mix[m : m + 1, :]
        emg_obs = emg_clean + 0.03 * rng.normal(size=(total_T, C))
        windows = emg_obs.reshape(W, T, C)

        # Fit strictly on first 14 windows, evaluate on held-out 10 windows
        mu = TrainOnlyMotorUnitDecomposer(
            fs=fs, n_sources=4, extension_factor=3, contrast="cube", seed=42
        ).fit(windows[:14])
        q = mu.quality_summary()

        # Verify high SIL & PNR separation on recovered sparse sources
        self.assertGreaterEqual(q["sil_max"], 0.85, f"Expected SIL >= 0.85, got {q}")
        self.assertGreaterEqual(q["pnr_db_max"], 20.0, f"Expected PNR >= 20 dB, got {q}")
        self.assertGreaterEqual(q["high_conf_source_count"], 2, f"Expected >=2 high-conf units, got {q}")

        # Verify held-out window firing rates correlate strongly with true simulated firing rates
        F_ev = mu.transform(windows[14:])
        rec_rates = F_ev[:, :4]  # first K columns are per-source firing rates
        true_ev = true_rates[14:]
        best_corrs = []
        for m in range(n_mu):
            corrs = [
                abs(float(np.corrcoef(rec_rates[:, k], true_ev[:, m])[0, 1]))
                if np.std(rec_rates[:, k]) > 1e-12 and np.std(true_ev[:, m]) > 1e-12
                else 0.0
                for k in range(4)
            ]
            best_corrs.append(max(corrs))
        self.assertGreater(max(best_corrs), 0.70, f"Expected strong firing-rate correlation, got {best_corrs}")

    def test_causal_extension_zero_future_leak(self) -> None:
        rng = np.random.default_rng(19)
        X = rng.normal(size=(3, 40, 5))
        ext_base = causal_spatiotemporal_extend(X, extension_factor=4)
        X_fut = X.copy()
        X_fut[:, 20:, :] = 1e9
        ext_fut = causal_spatiotemporal_extend(X_fut, extension_factor=4)
        np.testing.assert_array_equal(ext_base[:, :20, :], ext_fut[:, :20, :])

    def test_d7_zero_leakage_and_burst_bounded_transform(self) -> None:
        rng = np.random.default_rng(55)
        X_tr = rng.normal(size=(12, 200, 8))
        X_ev = rng.normal(size=(6, 200, 8))
        X_pois = X_ev.copy()
        X_pois[:2] = 1e9

        mu = TrainOnlyMotorUnitDecomposer(fs=1000.0, n_sources=4, seed=42).fit(X_tr)
        W_before = mu.whiten_mat_.copy()
        B_before = mu.unmix_mat_.copy()
        th_before = mu.peak_thresholds_.copy()

        f1 = mu.transform(X_ev)
        f_pois = mu.transform(X_pois)
        f2 = mu.transform(X_ev)

        np.testing.assert_array_equal(f1, f2)
        np.testing.assert_array_equal(mu.whiten_mat_, W_before)
        np.testing.assert_array_equal(mu.unmix_mat_, B_before)
        np.testing.assert_array_equal(mu.peak_thresholds_, th_before)
        self.assertTrue(np.all(np.isfinite(f_pois)))


class PreservationAndDeliverablesTests(unittest.TestCase):
    """Verify preservation of original HySER diagnostics/05B/05C/05D/05E and validity of D6–D7 outputs."""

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
        self.assertEqual(bad, [], f"Training sample mismatches: {bad}")

    def test_evaluation_reserve_manifest_sha256_preserved(self) -> None:
        assert_reserve_manifest_unchanged(self)

    @unittest.skipUnless(HAS_WORKSPACE_SNAPSHOT, NEEDS_WORKSPACE)
    def test_task05c_05d_05e_pinned_artifacts_unmodified(self) -> None:
        for base_dir in (TASK_05C_DIR, TASK_05D_DIR, TASK_05E_DIR):
            gate = json.loads((base_dir / "Completion_Gate.json").read_text())
            for name, exp_sha in gate["artifact_sha256"].items():
                self.assertEqual(sha256_file(base_dir / name), exp_sha, f"Modified {base_dir.name}/{name}")

    def test_task05f_deliverables_valid(self) -> None:
        for fn in ("D6_D7_Dataset_Verification.csv", "D6_D7_Benchmark.csv", "D6_D7_Summary.md"):
            fp = (REPORTS_DIR if fn.endswith(".md") else RESULTS_METHODS) / fn
            self.assertTrue(fp.is_file() and fp.stat().st_size > 0, f"Missing/empty {fn}")

        vdf = pd.read_csv(RESULTS_METHODS / "D6_D7_Dataset_Verification.csv")
        self.assertTrue((vdf["status"] == "PASS").all())
        self.assertEqual(int(vdf["d6_unexpected_nan_count"].sum()), 0)
        self.assertEqual(int(vdf["d7_unexpected_nan_count"].sum()), 0)
        self.assertTrue(vdf["d6_activation_bounds_0_1_ok"].all())

        bdf = pd.read_csv(RESULTS_METHODS / "D6_D7_Benchmark.csv")
        self.assertTrue(bdf["zero_val_leakage"].all())
        self.assertTrue(bdf["causal_only"].all())
        self.assertFalse(bdf["force_history"].any())
        self.assertFalse(bdf["task_label_input"].any())
        self.assertTrue({"D6_alone", "D7_alone", "D6+D7", "D6+D7_fused"}.issubset(set(bdf["method_family"].unique())))


if __name__ == "__main__":
    unittest.main(verbosity=2)
