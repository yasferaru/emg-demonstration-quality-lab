"""Automated unit & regression tests for Task 05G (Learned Methods L1-L2).

Verifies:
  1. Strict mathematical causality (forward perturbation max_diff == 0.0 AND
     autograd future-gradient max_grad == 0.0) for L1 Spectrogram Transformer,
     L2a Causal Dilated TCN (LayerNorm & GroupNorm), and L2b Causal RNN (GRU & LSTM).
  2. Exact trial-boundary hidden-state / receptive-field resets (zero bleed).
  3. Zero validation leakage & extreme outlier z-clipping immunity in train-only
     normalizers and LeakageSafeSequenceTrainer.
  4. Deterministic weight initialization, training, and inference reproducibility.
  5. Checkpoint provenance honesty & matched input privilege flags.
  6. Non-destructive preservation of 637 Task 04 snapshot files, 15 checked
     training samples, Future_Evaluation_Reserve_Manifest.json SHA-256, and
     pinned Task 05C, 05D, 05E, and 05F artifacts.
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

TASK_05G_DIR = Path(__file__).resolve().parent
REPO_ROOT = TASK_05G_DIR.parents[1]
TASK_04_DIR = REPO_ROOT / "output" / "task_04_diagnostics"
TASK_05_METHODS_DIR = REPO_ROOT / "output" / "task_05_methods"
TASK_05C_DIR = REPO_ROOT / "output" / "task_05c"
TASK_05D_DIR = REPO_ROOT / "output" / "task_05d"
TASK_05E_DIR = REPO_ROOT / "output" / "task_05e"
TASK_05F_DIR = REPO_ROOT / "output" / "task_05f"

for p in (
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
from l1_spectrogram_transformer import (
    FORCEBAND_REFERENCE_AUDIT,
    CausalSpectrogramTransformer,
    set_deterministic_seed,
    verify_l1_strict_causality,
)
from l2_tcn_rnn import (
    EMG2POSE_REFERENCE_AUDIT,
    CausalEMGRNN,
    CausalEMGTCN,
    verify_l2_strict_causality,
    verify_trial_boundary_reset,
)
from run_l1_l2_benchmark import LeakageSafeSequenceTrainer, TrainConfig


class TestTask05G(unittest.TestCase):
    def test_01_l1_strict_causality_raw_and_window_pooled(self) -> None:
        set_deterministic_seed(11)
        m_raw = CausalSpectrogramTransformer(
            n_channels=8,
            out_dim=5,
            d_model=32,
            n_layers=2,
            n_heads=4,
            n_fft=64,
            win_length=64,
            hop_length=50,
            n_freq_bins=8,
            causal_align="window_end",
            frames_per_target=5,
        )
        res_raw = verify_l1_strict_causality(m_raw, seq_len=1000, cut_frame=9, seed=101)
        self.assertTrue(res_raw["strictly_causal"], msg=str(res_raw))
        self.assertEqual(res_raw["max_forward_diff"], 0.0)
        self.assertEqual(res_raw["max_future_grad"], 0.0)
        self.assertGreater(res_raw["max_past_grad"], 0.0)

        # Also check window-pooled forward(x): perturbing window 2..3 must not alter window 0..1
        m_raw.eval()
        gen = torch.Generator().manual_seed(55)
        x = torch.randn(2, 1000, 8, generator=gen)  # 4 windows x 250 samples
        x_pert = x.clone()
        x_pert[:, 500:, :] += 100.0
        with torch.no_grad():
            y0 = m_raw(x)
            y1 = m_raw(x_pert)
        self.assertEqual(tuple(y0.shape), (2, 4, 5))
        self.assertEqual(float((y0[:, :2, :] - y1[:, :2, :]).abs().max().item()), 0.0)

    def test_02_l1_strict_causality_sequence_modulation_mode(self) -> None:
        set_deterministic_seed(12)
        m_seq = CausalSpectrogramTransformer(
            n_channels=16,
            out_dim=5,
            d_model=32,
            n_layers=2,
            n_heads=4,
            n_fft=8,
            win_length=8,
            hop_length=1,
            n_freq_bins=5,
            causal_align="sample_end",
            include_causal_rms=True,
            include_raw_last=True,
            frames_per_target=1,
        )
        res = verify_l1_strict_causality(m_seq, seq_len=50, cut_frame=24, seed=202)
        self.assertTrue(res["strictly_causal"], msg=str(res))
        self.assertEqual(res["max_forward_diff"], 0.0)
        self.assertEqual(res["max_future_grad"], 0.0)
        self.assertGreater(res["max_past_grad"], 0.0)

    def test_03_l2a_tcn_strict_causality_and_trial_resets(self) -> None:
        set_deterministic_seed(21)
        m_raw_ln = CausalEMGTCN(
            n_channels=8,
            out_dim=5,
            hidden_channels=32,
            kernel_size=3,
            dilations=(1, 2, 4, 8),
            norm_type="layernorm",
            activation="gelu",
            downsample_strides=(5, 5, 5),
            frames_per_target=2,
        )
        res_raw = verify_l2_strict_causality(m_raw_ln, seq_len=1000, cut_frame=3, seed=301)
        self.assertTrue(res_raw["strictly_causal"], msg=str(res_raw))
        self.assertEqual(res_raw["max_forward_diff"], 0.0)
        self.assertEqual(res_raw["max_future_grad"], 0.0)
        self.assertGreater(res_raw["max_past_grad"], 0.0)

        m_seq_gn = CausalEMGTCN(
            n_channels=12,
            out_dim=5,
            hidden_channels=32,
            kernel_size=3,
            dilations=(1, 2, 4),
            norm_type="groupnorm",
            activation="silu",
            downsample_strides=(),
            append_rectified=False,
            frames_per_target=1,
        )
        res_seq = verify_l2_strict_causality(m_seq_gn, seq_len=48, cut_frame=20, seed=302)
        self.assertTrue(res_seq["strictly_causal"], msg=str(res_seq))
        self.assertEqual(res_seq["max_forward_diff"], 0.0)
        self.assertEqual(res_seq["max_future_grad"], 0.0)

        rst = verify_trial_boundary_reset(m_seq_gn, seg_len=24, seed=303)
        self.assertTrue(rst["boundary_reset_exact"], msg=str(rst))
        self.assertEqual(rst["max_trial1_diff"], 0.0)

    def test_04_l2b_rnn_gru_and_lstm_causality_and_trial_resets(self) -> None:
        for rnn_type in ("gru", "lstm"):
            set_deterministic_seed(31)
            m_raw = CausalEMGRNN(
                n_channels=8,
                out_dim=5,
                hidden_size=32,
                num_layers=2,
                rnn_type=rnn_type,
                downsample_strides=(5, 5, 5),
                frames_per_target=2,
            )
            self.assertFalse(m_raw.rnn.bidirectional)
            res_raw = verify_l2_strict_causality(m_raw, seq_len=1000, cut_frame=3, seed=401)
            self.assertTrue(res_raw["strictly_causal"], msg=f"{rnn_type}: {res_raw}")
            self.assertEqual(res_raw["max_forward_diff"], 0.0)
            self.assertEqual(res_raw["max_future_grad"], 0.0)
            self.assertGreater(res_raw["max_past_grad"], 0.0)

            m_seq = CausalEMGRNN(
                n_channels=10,
                out_dim=4,
                hidden_size=32,
                num_layers=2,
                rnn_type=rnn_type,
                downsample_strides=(),
                append_rectified=False,
                frames_per_target=1,
            )
            res_seq = verify_l2_strict_causality(m_seq, seq_len=48, cut_frame=22, seed=402)
            self.assertTrue(res_seq["strictly_causal"], msg=f"{rnn_type}: {res_seq}")
            self.assertEqual(res_seq["max_forward_diff"], 0.0)
            self.assertEqual(res_seq["max_future_grad"], 0.0)

            rst = verify_trial_boundary_reset(m_seq, seg_len=24, seed=403)
            self.assertTrue(rst["boundary_reset_exact"], msg=f"{rnn_type}: {rst}")
            self.assertEqual(rst["max_trial1_diff"], 0.0)

    def test_05_zero_val_leakage_and_zclip_outlier_bounding(self) -> None:
        rng = np.random.default_rng(7)
        tr_x = [rng.normal(0.0, 1.0, size=(32, 6)).astype(np.float32) for _ in range(4)]
        tr_y = [
            np.tanh(0.5 * x[:, :3]).astype(np.float32) for x in tr_x
        ]
        ev_clean = [rng.normal(0.0, 1.0, size=(32, 6)).astype(np.float32)]
        ev_poison = [np.full((32, 6), 1e7, dtype=np.float32)]

        cfg = TrainConfig(
            max_epochs=6,
            min_epochs=2,
            lr=3e-3,
            loss_type="smooth_l1",
            scheduler_type="cosine",
            batch_size=2,
            seed=42,
            use_inner_early_stopping=True,
        )

        builders = [
            lambda: CausalSpectrogramTransformer(
                n_channels=6, out_dim=3, d_model=16, n_layers=1, n_heads=2,
                n_fft=4, win_length=4, hop_length=1, n_freq_bins=3,
                causal_align="sample_end", include_raw_last=True, z_clip=5.0,
            ),
            lambda: CausalEMGTCN(
                n_channels=6, out_dim=3, hidden_channels=16, dilations=(1, 2),
                downsample_strides=(), append_rectified=False, z_clip=5.0,
            ),
            lambda: CausalEMGRNN(
                n_channels=6, out_dim=3, hidden_size=16, num_layers=1,
                rnn_type="gru", downsample_strides=(), append_rectified=False, z_clip=5.0,
            ),
        ]

        for builder in builders:
            tr1 = LeakageSafeSequenceTrainer(builder, config=cfg).fit(
                tr_x, tr_y, group_ids=[0, 1, 2, 3]
            )
            tr2 = LeakageSafeSequenceTrainer(builder, config=cfg).fit(
                tr_x, tr_y, group_ids=[0, 1, 2, 3]
            )
            # Predict on poisoned eval first on tr1, clean eval only on tr2
            p_poison = tr1.predict(ev_poison)[0]
            self.assertTrue(np.isfinite(p_poison).all())
            p1_clean = tr1.predict(ev_clean)[0]
            p2_clean = tr2.predict(ev_clean)[0]
            self.assertEqual(float(np.max(np.abs(p1_clean - p2_clean))), 0.0)

            # Check frontend z-clip strictly caps extreme 1e7 outlier inputs at [-5, +5]
            x_ext = torch.as_tensor(ev_poison[0]).unsqueeze(0)
            if isinstance(tr1.model_, CausalSpectrogramTransformer):
                normed = tr1.model_.frontend(x_ext)
            else:
                normed = tr1.model_.stem.normalizer(x_ext)
            self.assertLessEqual(float(normed.abs().max().item()), 5.0 + 1e-6)

    def test_06_deterministic_init_and_training_reproducibility(self) -> None:
        rng = np.random.default_rng(19)
        tr_x = [rng.normal(0.0, 1.0, size=(20, 4)).astype(np.float32) for _ in range(3)]
        tr_y = [rng.normal(0.0, 1.0, size=(20, 2)).astype(np.float32) for _ in range(3)]
        ev_x = [rng.normal(0.0, 1.0, size=(20, 4)).astype(np.float32)]

        for loss_t, sched_t in [("huber", "cosine"), ("mse", "step")]:
            cfg = TrainConfig(
                max_epochs=5,
                min_epochs=2,
                lr=2e-3,
                loss_type=loss_t,
                scheduler_type=sched_t,
                batch_size=2,
                seed=99,
                use_inner_early_stopping=True,
            )
            builder = lambda: CausalEMGRNN(
                n_channels=4, out_dim=2, hidden_size=16, num_layers=2,
                rnn_type="lstm", downsample_strides=(), append_rectified=False,
            )
            t1 = LeakageSafeSequenceTrainer(builder, config=cfg).fit(tr_x, tr_y, group_ids=[0, 1, 2])
            t2 = LeakageSafeSequenceTrainer(builder, config=cfg).fit(tr_x, tr_y, group_ids=[0, 1, 2])
            for (k1, v1), (k2, v2) in zip(
                t1.model_.state_dict().items(), t2.model_.state_dict().items()
            ):
                self.assertEqual(k1, k2)
                self.assertTrue(torch.equal(v1, v2), msg=f"Weight mismatch on {k1}")
            p1 = t1.predict(ev_x)[0]
            p2 = t2.predict(ev_x)[0]
            self.assertTrue(np.array_equal(p1, p2))

    def test_07_provenance_audit_and_benchmark_controls(self) -> None:
        self.assertFalse(FORCEBAND_REFERENCE_AUDIT["external_checkpoint_used"])
        self.assertFalse(FORCEBAND_REFERENCE_AUDIT["enforced_controls"]["force_history"])
        self.assertFalse(FORCEBAND_REFERENCE_AUDIT["enforced_controls"]["task_label_input"])
        self.assertTrue(FORCEBAND_REFERENCE_AUDIT["enforced_controls"]["causal_only"])
        self.assertTrue(FORCEBAND_REFERENCE_AUDIT["enforced_controls"]["zero_val_leakage"])

        self.assertFalse(EMG2POSE_REFERENCE_AUDIT["external_checkpoint_used"])
        self.assertEqual(EMG2POSE_REFERENCE_AUDIT["enforced_controls"]["right_context"], 0)

        bench_csv = TASK_05G_DIR / "L1_L2_Benchmark.csv"
        if bench_csv.is_file():
            df = pd.read_csv(bench_csv)
            self.assertGreater(len(df), 0)
            self.assertTrue(bool(df["zero_val_leakage"].all()))
            self.assertTrue(bool(df["causal_only"].all()))
            self.assertFalse(bool(df["force_history"].any()))
            self.assertFalse(bool(df["task_label_input"].any()))
            self.assertFalse(bool(df["external_checkpoint_used"].any()))
            for col in ("mae_primary", "rmse_primary", "corr_primary", "r2_primary"):
                self.assertTrue(np.isfinite(df[col].to_numpy()).all(), msg=f"Non-finite in {col}")

    def test_08_hyser_confirmation_refusal_and_reserve_hash(self) -> None:
        with self.assertRaises(PermissionError):
            load_hyser_dev_dataset(splits=("confirmation_test",), verify_hashes=False)
        assert_reserve_manifest_unchanged(self)

    @unittest.skipUnless(HAS_WORKSPACE_SNAPSHOT, NEEDS_WORKSPACE)
    def test_09_preservation_of_all_prior_artifacts(self) -> None:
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

        # Pinned Task 05C, 05D, 05E, 05F artifacts
        for label, d in [
            ("05C", TASK_05C_DIR),
            ("05D", TASK_05D_DIR),
            ("05E", TASK_05E_DIR),
            ("05F", TASK_05F_DIR),
        ]:
            gate = json.loads((d / "Completion_Gate.json").read_text())
            for name, exp in gate["artifact_sha256"].items():
                fp = d / name
                self.assertTrue(fp.is_file(), msg=f"Missing Task {label} artifact: {name}")
                self.assertEqual(sha256_file(fp), exp, msg=f"Modified Task {label} artifact: {name}")


if __name__ == "__main__":
    unittest.main(verbosity=2)
