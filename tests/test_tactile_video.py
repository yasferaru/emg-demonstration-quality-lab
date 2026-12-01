"""OpenTouch / EgoTouch adapters, common tactile schema, cross-glove detector, and the no-EMG app path.

Synthetic tests always run; tests needing the real files skip unless EMG_DATA_ROOT has them.
"""
import json
import unittest

import numpy as np
import pandas as pd

from emgqlab.data import egotouch as EG
from emgqlab.data import opentouch as OT
from emgqlab.data.availability import HAS_EGOTOUCH, HAS_OPENTOUCH, NEEDS_EGOTOUCH, NEEDS_OPENTOUCH
from emgqlab.experiments import tactile_video as TV
from emgqlab.quality.tactile import GLOVE_ARTIFACTS, SEVERITIES, GloveAgnosticTactileDetector, inject_glove_batch


class TestRegionMaps(unittest.TestCase):
    def test_opentouch_map_covers_169_taxels_and_six_regions(self):
        m = OT.region_masks()
        self.assertEqual(int(OT.valid_mask().sum()), 169)
        self.assertEqual(sum(int(m[r].sum()) for r in TV.REGIONS), 169)        # every used taxel in exactly one region
        for r in ("thumb", "index", "middle", "ring", "little"):
            self.assertEqual(int(m[f"{r}_tip"].sum()) + int(m[f"{r}_proximal"].sum()), int(m[r].sum()))

    def test_egotouch_map_excludes_bend_blocks_and_mirrors_hands(self):
        for side in ("left", "right"):
            self.assertEqual(int(EG.valid_mask(side).sum()), 217)
            pm = EG.pressure_mask(side)
            self.assertEqual(int(pm.sum()), 217 - 4 * 15 - 6)                   # finger and thumb bend blocks removed
            self.assertFalse(pm[7:12, 9:12].any())                              # middle-finger proximal block = bend
        r, l = EG.region_masks("right"), EG.region_masks("left")
        for reg in ("thumb", "index", "little", "palm"):
            np.testing.assert_array_equal(r[reg][:, ::-1], l[reg])           # column c mirrors to 20 - c
        self.assertEqual(json.loads(EG.REGIONS_FILE.read_text())["verified_by_authors"], False)


class TestCanonical(unittest.TestCase):
    def test_canonical_sums_regions_and_respects_pressure_mask(self):
        nat = np.full((3, 16, 16), 10.0); nat[:, 0, 9] = 30.0                     # index tip taxel pressed
        masks = OT.region_masks()
        c = TV.canonical(nat, np.full((16, 16), 10.0), masks, "above_p5", OT.valid_mask())
        np.testing.assert_allclose(c["total"], 20.0)
        np.testing.assert_allclose(c["index_tip"], 20.0)
        np.testing.assert_allclose(c["thumb"], 0.0)
        d = TV.canonical(nat - 25.0, np.full((16, 16), -15.0), masks, "abs_dev_from_median", OT.valid_mask())
        self.assertGreater(d["total"][0], 0)

    def test_pose_features_and_trailing_are_causal(self):
        t = np.arange(50) / 30.0
        pose = np.random.default_rng(0).normal(size=(50, 21, 3))
        a = TV.pose_features(pose, t)
        pose2 = pose.copy(); pose2[30:] += 5
        b = TV.pose_features(pose2, t)
        for k in a:
            np.testing.assert_allclose(a[k][:30], b[k][:30])
        df = pd.DataFrame({"episode": "e", "t": t, "x": np.arange(50.0)})
        x1 = TV.trailing(df, "x", 0.5, lag=0.5)
        df2 = df.copy(); df2.loc[40:, "x"] = 1e6
        np.testing.assert_allclose(x1[:40 + 15], TV.trailing(df2, "x", 0.5, lag=0.5)[:40 + 15])  # lag 0.5 s = 15 frames

    def test_onsets_work_at_low_and_high_rates(self):
        for hz in (6.0, 30.0):
            t = np.arange(0, 10, 1 / hz)
            c = ((t > 4) & (t < 6)).astype(int)
            self.assertEqual(len(TV._episode_onsets(pd.DataFrame({"t": t, "contact": c}))), 1)


class TestCrossGlove(unittest.TestCase):
    def test_injection_only_touches_valid_taxels(self):
        valid = np.zeros((16, 16), bool); valid[2:12, 3:13] = True
        X = 100 + np.random.default_rng(1).normal(0, 2, size=(30, 12, 16, 16)); X[:, :, ~valid] = np.nan
        for art in GLOVE_ARTIFACTS:
            for sev in SEVERITIES:
                inj = inject_glove_batch(X, valid, 1.0, artifacts=(art,), severities=(sev,), seed=2)
                self.assertFalse(inj.taxel_mask[:, ~valid].any(), f"{art}/{sev}")
                np.testing.assert_array_equal(np.isnan(inj.windows[:, :, ~valid]), True)

    def test_agnostic_detector_transfers_between_synthetic_gloves(self):
        from sklearn.metrics import roc_auc_score

        rng = np.random.default_rng(0)

        def glove(n, R, C, base, sc, valid):
            X = base + rng.normal(0, sc, (n, 12, R, C)); yy, xx = np.mgrid[:R, :C]
            for i in range(n):
                cy, cx = rng.integers(0, R), rng.integers(0, C)
                X[i] += (10 * sc * np.exp(-((yy - cy) ** 2 + (xx - cx) ** 2) / 8))[None] * np.linspace(0, 1, 12)[:, None, None]
            X[:, :, ~valid] = np.nan
            return X

        vA = np.ones((32, 32), bool); vB = np.zeros((16, 16), bool); vB[:9, ::3] = True; vB[9:] = True
        A, B = glove(150, 32, 32, 550, 3, vA), glove(150, 16, 16, 2950, 8, vB)
        det = GloveAgnosticTactileDetector(0).fit(A[:100], vA)
        inj = inject_glove_batch(B[50:], vB, 0.5, seed=3)
        self.assertGreater(roc_auc_score(inj.is_corrupted, det.score(inj.windows, vB)), 0.8)


@unittest.skipUnless(HAS_OPENTOUCH, NEEDS_OPENTOUCH)
class TestOpenTouchData(unittest.TestCase):
    def test_episode_shapes_and_erased_taxels(self):
        ep = next(OT.iter_episodes(OT.list_recordings()[0]))
        P = ep["tactile"]["right"]
        self.assertEqual(P.shape[1:], (16, 16))
        self.assertEqual(int(np.isfinite(P[0]).sum()), 169)
        self.assertEqual(ep["pose"]["right"].shape[1:], (21, 3))
        self.assertAlmostEqual(float(np.median(np.diff(ep["time_s"]))), 1 / 30, places=2)


@unittest.skipUnless(HAS_EGOTOUCH, NEEDS_EGOTOUCH)
class TestEgoTouchData(unittest.TestCase):
    def test_episode_shapes_and_split(self):
        p = EG.list_episodes()[0]
        ep = EG.load_episode(p)
        self.assertEqual(ep["tactile"]["right"].shape[1:], (21, 21))
        self.assertEqual(ep["tactile_raw16"]["right"].shape[1:], (16, 16))
        self.assertEqual(ep["pose"]["right"].shape[1:], (21, 3))
        self.assertIn(ep["group"], {"train", "val", "test_seen", "test_unseen", "unlisted"})


class TestAppDatasetSelector(unittest.TestCase):
    def test_unknown_dataset_rejected_and_demo_still_works(self):
        import os
        import sys

        from emgqlab.paths import REPO_ROOT

        sys.path.insert(0, str(REPO_ROOT / "app"))
        from app import create_app

        os.environ["EMG_APP_FORCE_DEMO_MODE"] = "1"
        try:
            c = create_app().test_client()
            self.assertEqual(c.get("/api/trimodal?dataset=bogus").status_code, 400)
            d = c.get("/api/trimodal?dataset=opentouch").get_json()   # forced demo -> synthetic fallback
            self.assertEqual(d["source"], "synthetic_demo_fallback")
            self.assertIn(b"tm-ds", c.get("/").data)
        finally:
            os.environ.pop("EMG_APP_FORCE_DEMO_MODE", None)


if __name__ == "__main__":
    unittest.main()
