"""Automated unit & regression tests for Task 05I (Learned Methods L5-L6).

Verifies:
  1. Strict temporal causality (forward max_diff == 0.0 AND autograd max_future_grad == 0.0)
     for L5 `CausalNeuromotorPersonalizer` (before & after adaptation) and L6 `CausalEMGFlowMatcher`
     (both z=0 deterministic ODE path and M-sample posterior ensemble).
  2. Strict calibration/evaluation trial disjointness, zero-shot identity equivalence,
     frozen population backbone, and zero validation leakage in L5 few-shot adaptation.
  3. Exact deterministic ODE sampling reproducibility (Euler & Heun) and valid positive
     predictive uncertainty spread (sigma_flow > 0 for M > 1) in L6.
  4. Provenance honesty & offline scope controls (no external checkpoints, no robot actuation).
  5. Non-destructive preservation of 637 Task 04 snapshot files, 15 checked training samples,
     Future_Evaluation_Reserve_Manifest.json SHA-256, and pinned Task 05C/05D/05E/05F/05G/05H artifacts.
"""

from __future__ import annotations

import csv
import json
import sys
import unittest
from pathlib import Path

import numpy as np
import pandas as pd
import torch

TASK_05I_DIR = Path(__file__).resolve().parent
REPO_ROOT = TASK_05I_DIR.parents[1]
TASK_04_DIR = REPO_ROOT / "output" / "task_04_diagnostics"
TASK_05_METHODS_DIR = REPO_ROOT / "output" / "task_05_methods"
TASK_05C_DIR = REPO_ROOT / "output" / "task_05c"
TASK_05D_DIR = REPO_ROOT / "output" / "task_05d"
TASK_05E_DIR = REPO_ROOT / "output" / "task_05e"
TASK_05F_DIR = REPO_ROOT / "output" / "task_05f"
TASK_05G_DIR = REPO_ROOT / "output" / "task_05g"
TASK_05H_DIR = REPO_ROOT / "output" / "task_05h"

for p in (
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
from l1_spectrogram_transformer import set_deterministic_seed
from l5_neuromotor_personalization import (
    META_NEUROMOTOR_REFERENCE_AUDIT,
    CausalNeuromotorPersonalizer,
    adapt_to_subject,
    verify_l5_causality_and_calibration_isolation,
)
from l6_force_flow_matching import (
    FLOW_MATCHING_REFERENCE_AUDIT,
    CausalEMGFlowMatcher,
    verify_l6_causality_and_ode_determinism,
)


class TestTask05I(unittest.TestCase):
    def test_01_l5_strict_causality_zeroshot_identity_and_frozen_backbone(self) -> None:
        set_deterministic_seed(11)
        m_seq = CausalNeuromotorPersonalizer(
            n_channels=16, out_dim=5, d_model=32, n_layers=2, n_heads=4, d_ff=64,
            lora_rank=4, use_stft=False, frames_per_target=1,
        )
        r_seq = verify_l5_causality_and_calibration_isolation(m_seq, seq_len=50, cut_frame=24, seed=101)
        self.assertTrue(r_seq["strictly_causal"], msg=str(r_seq))
        self.assertTrue(r_seq["isolation_verified"], msg=str(r_seq))
        self.assertGreater(r_seq["max_past_grad"], 0.0)

        set_deterministic_seed(12)
        m_raw = CausalNeuromotorPersonalizer(
            n_channels=8, out_dim=2, d_model=32, n_layers=2, n_heads=4, d_ff=64,
            lora_rank=4, use_stft=True, n_fft=64, win_length=64, hop_length=50,
            n_freq_bins=8, frames_per_target=5,
        )
        r_raw = verify_l5_causality_and_calibration_isolation(m_raw, seq_len=1000, cut_frame=9, seed=102)
        self.assertTrue(r_raw["strictly_causal"], msg=str(r_raw))
        self.assertTrue(r_raw["isolation_verified"], msg=str(r_raw))
        self.assertGreater(r_raw["max_past_grad"], 0.0)

    def test_02_l5_zero_shot_k0_and_calibration_isolation(self) -> None:
        set_deterministic_seed(21)
        pop = CausalNeuromotorPersonalizer(n_channels=8, out_dim=3, d_model=24, n_layers=1, n_heads=4, d_ff=48, use_stft=False)
        pop.eval()
        gen = torch.Generator().manual_seed(22)
        x_ev = torch.randn(1, 30, 8, generator=gen)

        ad_k0 = adapt_to_subject(pop, [], [], task_type="regression", cal_trial_ids=[], eval_trial_ids=["e0"])
        with torch.no_grad():
            y_pop = pop(x_ev, use_adapter=False)
            y_k0 = ad_k0(x_ev, use_adapter=True)
        self.assertTrue(torch.equal(y_pop, y_k0))

        # Overlap between cal and eval IDs must fail closed with ValueError
        cal_x = [torch.randn(30, 8, generator=gen).numpy()]
        cal_y = [torch.randn(30, 3, generator=gen).numpy()]
        with self.assertRaises(ValueError):
            adapt_to_subject(pop, cal_x, cal_y, task_type="regression", cal_trial_ids=["s1_f1"], eval_trial_ids=["s1_f1", "s2_f1"])

        # Deterministic repeatability of few-shot adaptation
        a1 = adapt_to_subject(pop, cal_x, cal_y, task_type="regression", cal_trial_ids=["s1_f1"], eval_trial_ids=["s2_f1"], n_steps=10, seed=77)
        a2 = adapt_to_subject(pop, cal_x, cal_y, task_type="regression", cal_trial_ids=["s1_f1"], eval_trial_ids=["s2_f1"], n_steps=10, seed=77)
        with torch.no_grad():
            self.assertTrue(torch.equal(a1(x_ev), a2(x_ev)))

    def test_03_l6_strict_causality_and_ode_determinism(self) -> None:
        set_deterministic_seed(31)
        m_raw = CausalEMGFlowMatcher(
            n_channels=8, out_dim=5, d_cond=32, d_vf=48, n_layers=2, n_heads=4, d_ff=64,
            use_stft=True, n_fft=64, win_length=64, hop_length=50, n_freq_bins=8, frames_per_target=5,
        )
        r_raw = verify_l6_causality_and_ode_determinism(m_raw, seq_len=1000, cut_target=1, n_steps=8, n_samples=6, seed=301)
        self.assertTrue(r_raw["strictly_causal"], msg=str(r_raw))
        self.assertTrue(r_raw["ode_deterministic"], msg=str(r_raw))
        self.assertTrue(r_raw["uncertainty_nonzero"], msg=str(r_raw))
        self.assertGreater(r_raw["max_past_grad"], 0.0)

        set_deterministic_seed(32)
        m_seq = CausalEMGFlowMatcher(
            n_channels=12, out_dim=4, d_cond=32, d_vf=48, n_layers=2, n_heads=4, d_ff=64,
            use_stft=False, frames_per_target=1,
        )
        r_seq = verify_l6_causality_and_ode_determinism(m_seq, seq_len=40, cut_target=19, n_steps=8, n_samples=6, seed=302)
        self.assertTrue(r_seq["strictly_causal"], msg=str(r_seq))
        self.assertTrue(r_seq["ode_deterministic"], msg=str(r_seq))
        self.assertTrue(r_seq["uncertainty_nonzero"], msg=str(r_seq))

    def test_04_l6_flow_training_convergence_and_ensemble_spread(self) -> None:
        set_deterministic_seed(41)
        rng = np.random.default_rng(41)
        tr_x = [rng.normal(0.0, 1.0, size=(24, 6)).astype(np.float32) for _ in range(12)]
        tr_y = [np.tanh(0.8 * x[:, :2]).astype(np.float32) for x in tr_x]
        ev_x = torch.as_tensor(rng.normal(0.0, 1.0, size=(2, 24, 6)).astype(np.float32))
        ev_y = torch.as_tensor(np.tanh(0.8 * ev_x.numpy()[:, :, :2]))

        m = CausalEMGFlowMatcher(n_channels=6, out_dim=2, d_cond=32, d_vf=48, n_layers=1, n_heads=4, d_ff=64, use_stft=False)
        m.fit_normalizer([torch.as_tensor(x) for x in tr_x])
        opt = torch.optim.AdamW(m.parameters(), lr=4e-3)
        fgen = torch.Generator().manual_seed(42)
        xb = torch.stack([torch.as_tensor(x) for x in tr_x], dim=0)
        yb = torch.stack([torch.as_tensor(y) for y in tr_y], dim=0)

        losses = []
        for _ in range(25):
            m.train()
            opt.zero_grad(set_to_none=True)
            loss, _ = m.flow_matching_loss(xb, yb, generator=fgen)
            loss.backward()
            opt.step()
            losses.append(float(loss.item()))
        self.assertLess(losses[-1], losses[0])

        m.eval()
        with torch.no_grad():
            res = m.sample_ensemble(ev_x, n_samples=8, n_steps=8, solver="heun", seed=42)
        mae = float((res["det"] - ev_y).abs().mean().item())
        zero_mae = float(ev_y.abs().mean().item())
        self.assertLess(mae, zero_mae)
        self.assertTrue(torch.isfinite(res["std"]).all())
        self.assertGreater(float(res["std"].mean().item()), 0.0)

    def test_05_provenance_scope_and_benchmark_controls(self) -> None:
        self.assertFalse(META_NEUROMOTOR_REFERENCE_AUDIT["external_checkpoint_used"])
        self.assertTrue(META_NEUROMOTOR_REFERENCE_AUDIT["enforced_controls"]["strict_calibration_eval_disjointness"])
        self.assertFalse(FLOW_MATCHING_REFERENCE_AUDIT["external_checkpoint_used"])
        self.assertFalse(FLOW_MATCHING_REFERENCE_AUDIT["robot_actuation_or_policy_rollout_claimed"])

        bench_csv = TASK_05I_DIR / "L5_L6_Benchmark.csv"
        if bench_csv.is_file():
            df = pd.read_csv(bench_csv)
            self.assertGreater(len(df), 0)
            self.assertTrue(bool(df["zero_val_leakage"].all()))
            self.assertTrue(bool(df["causal_only"].all()))
            self.assertTrue(bool(df["cal_eval_disjoint"].all()))
            self.assertFalse(bool(df["force_history"].any()))
            self.assertFalse(bool(df["task_label_input"].any()))
            self.assertFalse(bool(df["external_checkpoint_used"].any()))

    def test_06_hyser_confirmation_refusal_and_reserve_hash(self) -> None:
        with self.assertRaises(PermissionError):
            load_hyser_dev_dataset(splits=("confirmation_test",), verify_hashes=False)
        assert_reserve_manifest_unchanged(self)

    @unittest.skipUnless(HAS_WORKSPACE_SNAPSHOT, NEEDS_WORKSPACE)
    def test_07_preservation_of_all_prior_tasks_04_through_05h(self) -> None:
        with (TASK_04_DIR / "current_original_output_snapshot.csv").open(newline="") as f:
            snap_rows = list(csv.DictReader(f))
        self.assertEqual(len(snap_rows), 637)
        for r in snap_rows:
            fp = REPO_ROOT / r["file"]
            self.assertTrue(fp.is_file(), msg=f"Missing snapshot file: {r['file']}")
            self.assertEqual(sha256_file(fp), r["sha256"], msg=f"Modified snapshot file: {r['file']}")

        jobs = json.loads((TASK_05_METHODS_DIR / "reader_samples/more/fetch_results.json").read_text())
        checked = [j for j in jobs if j.get("status") == "HASH_VERIFIED"]
        self.assertEqual(len(checked), 15)
        for j in checked:
            fp = REPO_ROOT / j["path"]
            self.assertTrue(fp.is_file(), msg=f"Missing sample: {j['path']}")
            self.assertEqual(sha256_file(fp), j["sha256_expected"], msg=f"Modified sample: {j['path']}")

        for label, d in [
            ("05C", TASK_05C_DIR),
            ("05D", TASK_05D_DIR),
            ("05E", TASK_05E_DIR),
            ("05F", TASK_05F_DIR),
            ("05G", TASK_05G_DIR),
            ("05H", TASK_05H_DIR),
        ]:
            gate = json.loads((d / "Completion_Gate.json").read_text())
            for name, exp in gate["artifact_sha256"].items():
                fp = d / name
                self.assertTrue(fp.is_file(), msg=f"Missing Task {label} artifact: {name}")
                self.assertEqual(sha256_file(fp), exp, msg=f"Modified Task {label} artifact: {name}")


if __name__ == "__main__":
    unittest.main(verbosity=2)
