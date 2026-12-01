"""Automated unit & regression tests for Task 05H (Learned Methods L3-L4).

Verifies:
  1. Strict temporal causality (forward max_diff == 0.0 AND autograd max_future_grad == 0.0)
     for L3 `CausalEMGFormerFusion` (both EMG and auxiliary streams) and L4 `CausalTinyMyoPredictor`.
  2. Missing-modality and NaN-corrupted auxiliary fallback for L3 (exact zero-gate EMG-only
     equivalence, zero NaNs, and partial per-timestep mask gating).
  3. Zero validation leakage during L3 normalization and L4 self-supervised masked pretraining
     + deterministic reproducibility.
  4. L4 masked-reconstruction anomaly scoring determinism and clean-vs-corrupt separation.
  5. Access-blocker compliance (`BLOCKED_EXTERNAL` for EgoEMG/Kaiwu), checkpoint provenance
     honesty (`external_checkpoint_used == False`), and EMG-1 estimated-pose label honesty.
  6. Non-destructive preservation of 637 Task 04 snapshot files, 15 checked training samples,
     Future_Evaluation_Reserve_Manifest.json SHA-256, and pinned Task 05C/05D/05E/05F/05G artifacts.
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
from sklearn.metrics import roc_auc_score

TASK_05H_DIR = Path(__file__).resolve().parent
REPO_ROOT = TASK_05H_DIR.parents[1]
TASK_04_DIR = REPO_ROOT / "output" / "task_04_diagnostics"
TASK_05_METHODS_DIR = REPO_ROOT / "output" / "task_05_methods"
TASK_05C_DIR = REPO_ROOT / "output" / "task_05c"
TASK_05D_DIR = REPO_ROOT / "output" / "task_05d"
TASK_05E_DIR = REPO_ROOT / "output" / "task_05e"
TASK_05F_DIR = REPO_ROOT / "output" / "task_05f"
TASK_05G_DIR = REPO_ROOT / "output" / "task_05g"

for p in (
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
from l3_emgformer_fusion import (
    EGOEMG_REFERENCE_AUDIT,
    CausalEMGFormerFusion,
    verify_l3_causality_and_modality_fallback,
)
from l4_tinymyo_masked import (
    TINYMYO_REFERENCE_AUDIT,
    CausalTinyMyoPredictor,
    pretrain_tinymyo_mae,
    verify_l4_causality_and_no_leakage,
)


class TestTask05H(unittest.TestCase):
    def test_01_l3_strict_causality_raw_and_sequence(self) -> None:
        set_deterministic_seed(11)
        m_raw = CausalEMGFormerFusion(
            emg_channels=8, aux_dim=18, out_dim=5, d_model=32, n_layers=2, n_heads=4, d_ff=64,
            use_stft=True, n_fft=64, win_length=64, hop_length=50, n_freq_bins=8, frames_per_target=5,
        )
        r_raw = verify_l3_causality_and_modality_fallback(m_raw, emg_seq_len=1000, cut_frame=9, seed=101)
        self.assertTrue(r_raw["strictly_causal"], msg=str(r_raw))
        self.assertTrue(r_raw["clean_modality_fallback"], msg=str(r_raw))
        self.assertGreater(r_raw["max_emg_past_grad"], 0.0)

        set_deterministic_seed(12)
        m_seq = CausalEMGFormerFusion(
            emg_channels=16, aux_dim=12, out_dim=6, d_model=32, n_layers=2, n_heads=4, d_ff=64,
            use_stft=False, frames_per_target=1,
        )
        r_seq = verify_l3_causality_and_modality_fallback(m_seq, emg_seq_len=40, cut_frame=19, seed=102)
        self.assertTrue(r_seq["strictly_causal"], msg=str(r_seq))
        self.assertTrue(r_seq["clean_modality_fallback"], msg=str(r_seq))

    def test_02_l3_partial_timestep_missing_modality_and_inf_safety(self) -> None:
        set_deterministic_seed(21)
        m = CausalEMGFormerFusion(
            emg_channels=6, aux_dim=10, out_dim=4, d_model=32, n_layers=1, n_heads=4, d_ff=64,
            use_stft=False, frames_per_target=1,
        )
        m.eval()
        gen = torch.Generator().manual_seed(22)
        xe = torch.randn(2, 24, 6, generator=gen)
        xa = torch.randn(2, 24, 10, generator=gen)
        mask = torch.ones((2, 24), dtype=torch.bool)
        mask[:, 10:16] = False
        xa_corrupt = xa.clone()
        xa_corrupt[:, 10:16, :] = float("inf")

        with torch.no_grad():
            y_out, gate = m.forward_frames(xe, x_aux=xa_corrupt, aux_mask=mask, return_gate=True)
            y_emg_only = m.forward_frames(xe, x_aux=None)

        self.assertTrue(torch.isfinite(y_out).all())
        # At masked frames 10..15, residual gate must be strictly 0.0 and output must match EMG-only
        self.assertEqual(float(gate[:, 10:16, :].abs().max().item()), 0.0)
        self.assertEqual(float((y_out[:, 10:16, :] - y_emg_only[:, 10:16, :]).abs().max().item()), 0.0)

    def test_03_l3_zero_val_leakage_normalizer_and_zclip(self) -> None:
        set_deterministic_seed(31)
        m1 = CausalEMGFormerFusion(emg_channels=4, aux_dim=6, out_dim=2, d_model=16, n_layers=1, n_heads=2, d_ff=32, use_stft=False, z_clip=5.0)
        gen = torch.Generator().manual_seed(32)
        tr_e = [torch.randn(30, 4, generator=gen) for _ in range(3)]
        tr_a = [torch.randn(30, 6, generator=gen) for _ in range(3)]
        m1.fit_normalizers(tr_e, tr_a)

        m1.eval()
        x_ext_e = torch.full((1, 10, 4), 1e7)
        x_ext_a = torch.full((1, 10, 6), -1e7)
        with torch.no_grad():
            ne = m1.emg_frontend(x_ext_e)
            na = m1.aux_encoder.normalizer(x_ext_a)
            y_ext = m1(x_ext_e, x_aux=x_ext_a)
        self.assertLessEqual(float(ne.abs().max().item()), 5.0 + 1e-6)
        self.assertLessEqual(float(na.abs().max().item()), 5.0 + 1e-6)
        self.assertTrue(torch.isfinite(y_ext).all())

    def test_04_l4_tinymyo_strict_causality_and_zero_leakage_pretrain(self) -> None:
        r_raw = verify_l4_causality_and_no_leakage(n_channels=8, patch_size=25, seq_len=250, out_dim=5, seed=401)
        self.assertTrue(r_raw["strictly_causal"], msg=str(r_raw))
        self.assertTrue(r_raw["weights_deterministic_no_leakage"])
        self.assertEqual(r_raw["max_forward_diff"], 0.0)
        self.assertEqual(r_raw["max_future_grad"], 0.0)
        self.assertGreater(r_raw["max_past_grad"], 0.0)

        r_seq = verify_l4_causality_and_no_leakage(n_channels=16, patch_size=1, seq_len=40, out_dim=5, seed=402)
        self.assertTrue(r_seq["strictly_causal"], msg=str(r_seq))
        self.assertTrue(r_seq["weights_deterministic_no_leakage"])
        self.assertEqual(r_seq["max_forward_diff"], 0.0)
        self.assertEqual(r_seq["max_future_grad"], 0.0)

    def test_05_l4_masked_reconstruction_anomaly_determinism_and_separation(self) -> None:
        rng = np.random.default_rng(505)
        # Clean synthetic structured 4-ch low-freq neuromuscular envelopes (60 train, 30 eval)
        t = np.linspace(0.0, 2.0 * np.pi, 100, dtype=np.float32)
        def _make_clean(n: int) -> np.ndarray:
            arr = []
            for _ in range(n):
                ph = rng.uniform(0, 2 * np.pi)
                base = np.sin(2.0 * t + ph)[:, None] * np.array([[1.0, 0.8, -0.7, 0.5]], dtype=np.float32)
                arr.append(base + rng.normal(0.0, 0.1, size=(100, 4)).astype(np.float32))
            return np.stack(arr, axis=0)

        tr_w = _make_clean(48)
        ev_clean = _make_clean(24)
        ev_corrupt = ev_clean + rng.normal(0.0, 3.5, size=ev_clean.shape).astype(np.float32)

        mae, _ = pretrain_tinymyo_mae(
            [torch.as_tensor(w) for w in tr_w],
            n_channels=4, patch_size=10, d_model=32, d_chan=8, n_layers=2, n_heads=4,
            d_ff=64, n_epochs=15, lr=4e-3, batch_size=16, seed=42,
        )
        s_clean_1 = mae.compute_anomaly_score(torch.as_tensor(ev_clean)).numpy()
        s_clean_2 = mae.compute_anomaly_score(torch.as_tensor(ev_clean)).numpy()
        self.assertTrue(np.array_equal(s_clean_1, s_clean_2))

        s_corrupt = mae.compute_anomaly_score(torch.as_tensor(ev_corrupt)).numpy()
        auroc = float(roc_auc_score(
            np.concatenate([np.zeros(len(s_clean_1)), np.ones(len(s_corrupt))]),
            np.concatenate([s_clean_1, s_corrupt]),
        ))
        sep = float(np.mean(s_corrupt) / max(1e-9, float(np.mean(s_clean_1))))
        self.assertGreater(auroc, 0.95)
        self.assertGreater(sep, 2.0)

    def test_06_provenance_access_blockers_and_benchmark_controls(self) -> None:
        self.assertEqual(EGOEMG_REFERENCE_AUDIT["raw_egoemg_access_status"], "BLOCKED_EXTERNAL")
        self.assertEqual(EGOEMG_REFERENCE_AUDIT["raw_kaiwu_access_status"], "BLOCKED_EXTERNAL")
        self.assertFalse(EGOEMG_REFERENCE_AUDIT["external_acquisition_attempted"])
        self.assertFalse(EGOEMG_REFERENCE_AUDIT["external_checkpoint_used"])
        self.assertFalse(TINYMYO_REFERENCE_AUDIT["external_checkpoint_used"])

        bench_csv = TASK_05H_DIR / "L3_L4_Benchmark.csv"
        if bench_csv.is_file():
            df = pd.read_csv(bench_csv)
            self.assertGreater(len(df), 0)
            self.assertTrue(bool(df["zero_val_leakage"].all()))
            self.assertTrue(bool(df["causal_only"].all()))
            self.assertFalse(bool(df["force_history"].any()))
            self.assertFalse(bool(df["task_label_input"].any()))
            self.assertFalse(bool(df["external_checkpoint_used"].any()))
            e1_rows = df[df["dataset"] == "EMG-1 8ch-mocap"]
            if len(e1_rows) > 0:
                self.assertTrue(
                    bool((e1_rows["target_provenance"] == "estimated_model_predictions_not_independent_ground_truth").all())
                )

    def test_07_hyser_confirmation_refusal_and_reserve_hash(self) -> None:
        with self.assertRaises(PermissionError):
            load_hyser_dev_dataset(splits=("confirmation_test",), verify_hashes=False)
        assert_reserve_manifest_unchanged(self)

    @unittest.skipUnless(HAS_WORKSPACE_SNAPSHOT, NEEDS_WORKSPACE)
    def test_08_preservation_of_all_prior_tasks_04_through_05g(self) -> None:
        # 637 Task 04 snapshot files
        with (TASK_04_DIR / "current_original_output_snapshot.csv").open(newline="") as f:
            snap_rows = list(csv.DictReader(f))
        self.assertEqual(len(snap_rows), 637)
        for r in snap_rows:
            fp = REPO_ROOT / r["file"]
            self.assertTrue(fp.is_file(), msg=f"Missing snapshot file: {r['file']}")
            self.assertEqual(sha256_file(fp), r["sha256"], msg=f"Modified snapshot file: {r['file']}")

        # 15 checked training samples
        jobs = json.loads((TASK_05_METHODS_DIR / "reader_samples/more/fetch_results.json").read_text())
        checked = [j for j in jobs if j.get("status") == "HASH_VERIFIED"]
        self.assertEqual(len(checked), 15)
        for j in checked:
            fp = REPO_ROOT / j["path"]
            self.assertTrue(fp.is_file(), msg=f"Missing sample: {j['path']}")
            self.assertEqual(sha256_file(fp), j["sha256_expected"], msg=f"Modified sample: {j['path']}")

        # Pinned Task 05C, 05D, 05E, 05F, 05G artifacts
        for label, d in [
            ("05C", TASK_05C_DIR),
            ("05D", TASK_05D_DIR),
            ("05E", TASK_05E_DIR),
            ("05F", TASK_05F_DIR),
            ("05G", TASK_05G_DIR),
        ]:
            gate = json.loads((d / "Completion_Gate.json").read_text())
            for name, exp in gate["artifact_sha256"].items():
                fp = d / name
                self.assertTrue(fp.is_file(), msg=f"Missing Task {label} artifact: {name}")
                self.assertEqual(sha256_file(fp), exp, msg=f"Modified Task {label} artifact: {name}")


if __name__ == "__main__":
    unittest.main(verbosity=2)
