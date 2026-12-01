"""ActionSense tri-modal: adapter, timeline, tactile artifacts, scorer tactile branch, app tab.

Synthetic tests always run; tests that need the real recordings skip unless EMG_DATA_ROOT has them.
"""
import os
import sys
import unittest

import numpy as np

from emgqlab.data import actionsense as A
from emgqlab.data.availability import HAS_ACTIONSENSE, NEEDS_ACTIONSENSE
from emgqlab.experiments.actionsense_trimodal import contact_onsets, trailing_rms
from emgqlab.paths import REPO_ROOT
from emgqlab.quality.detectors import DemonstrationQualityScorer
from emgqlab.quality.tactile import (
    SEVERITIES, TACTILE_ARTIFACTS, TactileIntegrityDetector, inject_tactile_batch, verify_tactile_detector_causal,
)


def _tactile(n, seed=0):
    rng = np.random.default_rng(seed)
    T = 555 + rng.normal(0, 2.0, size=(n, 12, 32, 32))
    yy, xx = np.mgrid[:32, :32]
    for i in range(n):  # moving contact blobs so lines vary over time
        cy, cx = rng.integers(4, 28, size=2)
        T[i] += (40 * np.exp(-((yy - cy) ** 2 + (xx - cx) ** 2) / 20.0))[None] * np.linspace(0, 1, 12)[:, None, None]
    return T


class TestTimeline(unittest.TestCase):
    def test_zoh_uses_timestamps_and_is_causal(self):
        t = np.array([0.0, 0.013, 0.021, 0.5, 0.51])          # irregular sampling
        x = np.arange(5.0)[:, None]
        g = np.array([-0.1, 0.0, 0.02, 0.3, 0.505, 2.0])
        y = A.resample_zoh(t, x, g, max_hold_s=1.0)[:, 0]
        np.testing.assert_array_equal(np.isnan(y), [True, False, False, False, False, True])
        np.testing.assert_array_equal(y[1:5], [0.0, 1.0, 2.0, 3.0])
        x2 = x.copy(); x2[3:] += 100.0                          # change the future only
        np.testing.assert_array_equal(A.resample_zoh(t, x2, g[:4], 1.0), A.resample_zoh(t, x, g[:4], 1.0))

    def test_trailing_rms_is_causal(self):
        t = np.linspace(0, 10, 1001); x = np.random.default_rng(1).normal(size=(1001, 3))
        q = np.array([2.0, 5.0])
        a = trailing_rms(t, x, q, 1.0)
        x2 = x.copy(); x2[t > 5.0] *= 50
        np.testing.assert_allclose(a, trailing_rms(t, x2, q, 1.0))

    def test_activity_pairing_and_validity(self):
        rows = np.array([[b"Peel", b"Start", b"Good", b""], [b"Peel", b"Stop", b"Good", b""],
                         [b"Slice", b"Start", b"Bad", b""], [b"Slice", b"Stop", b"Good", b""]])
        segs = A.parse_activities(rows, np.array([1.0, 3.0, 4.0, 6.0]))
        self.assertEqual([(s["label"], s["valid"]) for s in segs], [("Peel", True), ("Slice", False)])

    def test_region_layout_refuses_unverified_placement(self):
        with self.assertRaises(ValueError):
            A.region_pressure(np.zeros((2, 32, 32)))
        lay = A.load_tactile_layout()
        self.assertEqual([(r["rows"], r["cols"]) for r in lay["regions"]][:2], [(23, 19), (5, 9)])
        lay = dict(lay, placement_verified=True, regions=[dict(r, row0=0, col0=0) for r in lay["regions"]])
        out = A.region_pressure(np.ones((2, 32, 32)), lay)
        self.assertEqual(out["palm"].tolist(), [23 * 19, 23 * 19])

    def test_contact_onsets_need_quiet_before(self):
        t = np.arange(0, 20, 1 / 6)
        p = np.zeros_like(t); p[(t > 5) & (t < 6)] = 10; p[(t > 6.3) & (t < 7)] = 10; p[(t > 12) & (t < 13)] = 10
        on = contact_onsets(t, p, 5.0, [{"start_s": 0, "stop_s": 20, "valid": True}])
        self.assertEqual(len(on), 2)


class TestTactileArtifacts(unittest.TestCase):
    def test_injection_is_deterministic_and_leaves_clean_windows(self):
        T = _tactile(40)
        a = inject_tactile_batch(T, 0.5, seed=3); b = inject_tactile_batch(T, 0.5, seed=3)
        np.testing.assert_array_equal(np.nan_to_num(a.windows), np.nan_to_num(b.windows))
        np.testing.assert_array_equal(a.windows[~a.is_corrupted], T[~a.is_corrupted])
        self.assertEqual(int(a.is_corrupted.sum()), 20)

    def test_each_artifact_changes_only_masked_taxels(self):
        T = _tactile(6)
        for art in TACTILE_ARTIFACTS:
            for sev in SEVERITIES:
                inj = inject_tactile_batch(T, 1.0, artifacts=(art,), severities=(sev,), seed=1)
                changed = np.any(np.nan_to_num(inj.windows, nan=-1) != T, axis=1)
                self.assertTrue(np.all(~changed | inj.taxel_mask), f"{art}/{sev} changed unmasked taxels")
                self.assertTrue(changed.any(), f"{art}/{sev} changed nothing")

    def test_detector_finds_severe_faults_and_is_per_window(self):
        from sklearn.metrics import roc_auc_score

        det = TactileIntegrityDetector(seed=0).fit(_tactile(120, seed=1))
        ev = _tactile(60, seed=2)
        for art in ("dead_line", "stuck_saturated", "dropout_freeze"):
            inj = inject_tactile_batch(ev, 0.5, artifacts=(art,), severities=("severe",), seed=4, train_noise=det.noise_)
            self.assertGreater(roc_auc_score(inj.is_corrupted, det.score(inj.windows)), 0.9, art)
        self.assertTrue(verify_tactile_detector_causal()["passed"])

    def test_scorer_tactile_branch_is_opt_in(self):
        rng = np.random.default_rng(0)
        X = rng.normal(0, 10, size=(100, 320, 8)); E = rng.normal(0, 10, size=(10, 320, 8))
        kw = dict(fs=160.0, mains_freq_hz=60.0, enable_d7=False, enable_l4=False, seed=1)
        plain = DemonstrationQualityScorer(**kw).fit(X)
        self.assertNotIn("Tactile", plain.assess(E).component_scores)
        fused = DemonstrationQualityScorer(**kw).fit(X, T_train_clean=_tactile(100))
        with self.assertRaises(ValueError):
            fused.assess(E)
        T = _tactile(10, seed=9); T[5:, :, 7, :] = T[5:, :1, 7, :]; T[5:, :, :, 3] = T[5:, :1, :, 3]
        qa = fused.assess(E, T_eval=T)
        self.assertIn("Tactile", qa.component_scores)
        self.assertGreater(qa.component_scores["Tactile"][5:].mean(), qa.component_scores["Tactile"][:5].mean())


class TestTrimodalApp(unittest.TestCase):
    def test_synthetic_fallback_endpoint(self):
        os.environ["EMG_APP_FORCE_DEMO_MODE"] = "1"
        try:
            sys.path.insert(0, str(REPO_ROOT / "app"))
            from app import create_app

            c = create_app().test_client()
            d = c.get("/api/trimodal?window=0").get_json()
            self.assertEqual(d["source"], "synthetic_demo_fallback")
            self.assertIn(d["verdict"], {"ACCEPT", "REPAIR", "QUARANTINE"})
            self.assertEqual((len(d["emg"]), len(d["tactile_left"]), len(d["tactile_right"][0])), (16, 32, 32))
            self.assertIn(b"tab-trimodal", c.get("/").data)
        finally:
            os.environ.pop("EMG_APP_FORCE_DEMO_MODE", None)


@unittest.skipUnless(HAS_ACTIONSENSE, NEEDS_ACTIONSENSE)
class TestActionSenseData(unittest.TestCase):
    def test_eligible_subjects_have_emg_and_both_gloves(self):
        from emgqlab.experiments.actionsense_trimodal import eligible_files

        f = eligible_files()
        inc = f[f["included"]]
        self.assertGreaterEqual(inc["subject"].nunique(), 2)
        rec = A.load_recording(inc["path"].iloc[0])
        for k in ("emg_left", "emg_right", "tactile_left", "tactile_right", "activities"):
            self.assertIn(k, rec)
        self.assertEqual(rec["emg_left"]["data"].shape[1], 8)
        self.assertEqual(rec["tactile_right"]["data"].shape[1:], (32, 32))
        self.assertGreater(rec["metadata"]["sampling_rate_hz"]["emg_left"], 100)


if __name__ == "__main__":
    unittest.main()
