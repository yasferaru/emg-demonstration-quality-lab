"""Task 05J — Unified Benchmark Harness & 13-Family Method Registry (D1-D7, L1-L6).

Wraps every mathematical (D1-D7) and learned (L1-L6) method implemented across
Tasks 05C-05I behind a single schema-validated registry and executable runner.
Every live invocation strictly enforces:
  - `force_history = False`, `task_label_input = False`, `causal_only = True`
  - `zero_val_leakage = True`, `external_checkpoint_used = False`
  - Canonical 24-column output verified via `schema_validator.validate_benchmark_record`.
"""

from __future__ import annotations

import os
import sys
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Callable

os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")

import h5py
import numpy as np
import pandas as pd
import torch
from sklearn.metrics import roc_auc_score

CLOSURE_DIR = Path(__file__).resolve().parent
REPO_ROOT = CLOSURE_DIR.parents[1]
TASK_05_METHODS_DIR = REPO_ROOT / "output" / "task_05_methods"
TASK_05B2_DIR = REPO_ROOT / "output" / "task_05b2"
TASK_05C_DIR = REPO_ROOT / "output" / "task_05c"
TASK_05D_DIR = REPO_ROOT / "output" / "task_05d"
TASK_05E_DIR = REPO_ROOT / "output" / "task_05e"
TASK_05F_DIR = REPO_ROOT / "output" / "task_05f"
TASK_05G_DIR = REPO_ROOT / "output" / "task_05g"
TASK_05H_DIR = REPO_ROOT / "output" / "task_05h"
TASK_05I_DIR = REPO_ROOT / "output" / "task_05i"

for p in (
    str(CLOSURE_DIR),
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

from d1_signal_integrity import extract_d1_features, flatten_d1_array_features
from d2_time_domain import D2TimeDomainExtractor
from d3_spectral import extract_d3_features, flatten_d3_features
from d4_spatial import TrainOnlyConditionedSpatialFilter, extract_d4_intrinsic_features, flatten_d4_intrinsic_features
from d5_regressors import fit_eval_d5_regressor
from d6_biomechanics import D6BiomechanicsRegressor
from d7_motor_unit import TrainOnlyMotorUnitDecomposer
from l1_spectrogram_transformer import CausalSpectrogramTransformer, set_deterministic_seed
from l2_tcn_rnn import CausalEMGRNN, CausalEMGTCN
from l3_emgformer_fusion import CausalEMGFormerFusion
from l4_tinymyo_masked import CausalTinyMyoPredictor, pretrain_tinymyo_mae
from l5_neuromotor_personalization import CausalNeuromotorPersonalizer, adapt_to_subject
from l6_force_flow_matching import CausalEMGFlowMatcher
from run_d1_d4_evaluation import _slice_windows
from run_l1_l2_benchmark import (
    LeakageSafeSequenceTrainer,
    TrainConfig,
    _condition_hyser_trials_train_only,
    _load_hyser_trials,
    _score_regression,
)
from run_l3_l4_benchmark import (
    _eval_l3_conditions,
    _extract_causal_video_descriptors,
    _load_ninapro_multimodal_trials,
    _train_eval_l4_predictor,
    _train_l3_model,
)
from run_l5_l6_benchmark import (
    _eval_l5_model,
    _eval_l6_flow_matcher,
    _train_l5_population,
    _train_l6_flow_matcher,
)
from schema_validator import (
    ALL_13_METHOD_FAMILIES,
    REQUIRED_SCHEMA_COLUMNS,
    validate_benchmark_record,
)


@dataclass(frozen=True)
class MethodSpec:
    family: str
    name: str
    paradigm: str  # "mathematical" | "learned"
    origin_task: str
    module_path: str
    entry_symbol: str
    causality_guarantee: str
    zero_leakage_mechanism: str


METHOD_REGISTRY: dict[str, MethodSpec] = {
    "D1": MethodSpec(
        family="D1",
        name="Signal Integrity & Artifact-Sensitivity Features",
        paradigm="mathematical",
        origin_task="05D",
        module_path="output/task_05d/d1_signal_integrity.py",
        entry_symbol="extract_d1_features",
        causality_guarantee="Per-window causal statistics; float-rail NaN guard; zero future window access",
        zero_leakage_mechanism="Train-only conditioned Ridge/imputer readout",
    ),
    "D2": MethodSpec(
        family="D2",
        name="Time-Domain Hudgins/Phinyomark Descriptors",
        paradigm="mathematical",
        origin_task="05D",
        module_path="output/task_05d/d2_time_domain.py",
        entry_symbol="D2TimeDomainExtractor",
        causality_guarantee="Per-window causal waveform statistics; exact match (<1e-14) to HySER MAV/RMS",
        zero_leakage_mechanism="Train-only MAD noise-deadband thresholds (ZC/SSC/WAMP)",
    ),
    "D3": MethodSpec(
        family="D3",
        name="Nyquist-Guarded Welch Spectral & Sub-Band Features",
        paradigm="mathematical",
        origin_task="05D",
        module_path="output/task_05d/d3_spectral.py",
        entry_symbol="extract_d3_features",
        causality_guarantee="Per-window Hann-windowed Welch PSD with Nyquist guard (<5.1e-15 Parseval err)",
        zero_leakage_mechanism="Train-only imputer + conditioned readout",
    ),
    "D4": MethodSpec(
        family="D4",
        name="Spatial Organization & Conditioned Manifold Filters",
        paradigm="mathematical",
        origin_task="05D",
        module_path="output/task_05d/d4_spatial.py",
        entry_symbol="TrainOnlyConditionedSpatialFilter",
        causality_guarantee="Per-window spatial covariance/correlation + train-fit spatial projections",
        zero_leakage_mechanism="Train-only zClip[-5,5] -> PCA/Whitened-PCA/CSP -> train quantile clip",
    ),
    "D5": MethodSpec(
        family="D5",
        name="Classical Regressors & Causal Temporal Lag/Markov Classifiers",
        paradigm="mathematical",
        origin_task="05E",
        module_path="output/task_05e/d5_regressors.py",
        entry_symbol="fit_eval_d5_regressor",
        causality_guarantee="Strictly causal within-trial lags [t-L..t] and trial-reset EMA/Markov filters",
        zero_leakage_mechanism="Train-only imputer/scaler/zClip/SVD + group-disjoint inner-CV selection",
    ),
    "D6": MethodSpec(
        family="D6",
        name="Phenomenological Hill-Type Neuromuscular Activation Dynamics",
        paradigm="mathematical",
        origin_task="05F",
        module_path="output/task_05f/d6_biomechanics.py",
        entry_symbol="D6BiomechanicsRegressor",
        causality_guarantee="Causal 2nd-order discrete Zajac/Buchanan recursion + trial-boundary resets",
        zero_leakage_mechanism="Train-only MVC proxy quantiles, NMF synergies, and inner-CV shape/EMD",
    ),
    "D7": MethodSpec(
        family="D7",
        name="Convolutive/Spatial FastICA Motor-Unit BSS Proxy",
        paradigm="mathematical",
        origin_task="05F",
        module_path="output/task_05f/d7_motor_unit.py",
        entry_symbol="TrainOnlyMotorUnitDecomposer",
        causality_guarantee="Strictly causal delayed extension [t..t-R] (zero future lookahead)",
        zero_leakage_mechanism="Train-only regularized whitening, FastICA unmixing, and 2-means peak thresholds",
    ),
    "L1": MethodSpec(
        family="L1",
        name="Causal EMG2Force Spectrogram Transformer",
        paradigm="learned",
        origin_task="05G",
        module_path="output/task_05g/l1_spectrogram_transformer.py",
        entry_symbol="CausalSpectrogramTransformer",
        causality_guarantee="Left-padded causal STFT + explicit upper-triangular mask (max_diff == 0.0)",
        zero_leakage_mechanism="Train-only spectrogram normalizer + zClip[-5,5] + inner-fold early stopping",
    ),
    "L2": MethodSpec(
        family="L2",
        name="Causal Dilated TCN & Unidirectional GRU/LSTM",
        paradigm="learned",
        origin_task="05G",
        module_path="output/task_05g/l2_tcn_rnn.py",
        entry_symbol="CausalEMGTCN / CausalEMGRNN",
        causality_guarantee="Left-padded dilated convs + per-timestep norm / unidirectional RNN + trial resets",
        zero_leakage_mechanism="Train-only normalizer + zClip[-5,5] + inner-fold early stopping",
    ),
    "L3": MethodSpec(
        family="L3",
        name="Causal EMGFormer Residual Multimodal / Vision Fusion",
        paradigm="learned",
        origin_task="05H",
        module_path="output/task_05h/l3_emgformer_fusion.py",
        entry_symbol="CausalEMGFormerFusion",
        causality_guarantee="Causal self- & cross-attention + exact zero-gate EMG-only fallback on NaN/drop",
        zero_leakage_mechanism="Train-only EMG & aux normalizers + modality dropout (p=0.25)",
    ),
    "L4": MethodSpec(
        family="L4",
        name="TinyMyo Masked EMG Autoencoder & Causal Downstream Transfer",
        paradigm="learned",
        origin_task="05H",
        module_path="output/task_05h/l4_tinymyo_masked.py",
        entry_symbol="TinyMyoMaskedAutoencoder / CausalTinyMyoPredictor",
        causality_guarantee="RoPE Transformer with enforced upper-triangular causal mask in downstream inference",
        zero_leakage_mechanism="Self-supervised MAE pretrained strictly on unlabeled training-fold EMG",
    ),
    "L5": MethodSpec(
        family="L5",
        name="Causal Neuromotor Population Backbone & FiLM+LoRA Personalizer",
        paradigm="learned",
        origin_task="05I",
        module_path="output/task_05i/l5_neuromotor_personalization.py",
        entry_symbol="CausalNeuromotorPersonalizer",
        causality_guarantee="Causal conv + upper-triangular Transformer; exact K=0 zero-shot identity",
        zero_leakage_mechanism="Frozen population backbone + fail-closed cal/eval trial-ID disjointness",
    ),
    "L6": MethodSpec(
        family="L6",
        name="Causal Force-Aware Optimal-Transport Conditional Flow Matcher",
        paradigm="learned",
        origin_task="05I",
        module_path="output/task_05i/l6_force_flow_matching.py",
        entry_symbol="CausalEMGFlowMatcher",
        causality_guarantee="Causal conditioner + left-padded causal vector field + deterministic Heun/Euler ODE",
        zero_leakage_mechanism="Train-only normalizers & target scalers; offline trajectory decoding only",
    ),
}


class UnifiedBenchmarkHarness:
    """Unified executable interface across all 13 Task 05 method families (D1-D7, L1-L6)."""

    def __init__(self) -> None:
        self.registry = dict(METHOD_REGISTRY)

    def list_methods(self) -> list[str]:
        return [m for m in ALL_13_METHOD_FAMILIES if m in self.registry]

    def get_spec(self, family: str) -> MethodSpec:
        if family not in self.registry:
            raise KeyError(f"Unknown method family: {family}")
        return self.registry[family]

    @staticmethod
    def build_validated_record(**kwargs: Any) -> dict[str, Any]:
        rec = {c: kwargs.get(c, np.nan) for c in REQUIRED_SCHEMA_COLUMNS}
        errs = validate_benchmark_record(rec)
        if errs:
            raise ValueError(f"Unified record failed schema validation: {errs}")
        return rec

    def run_live_cross_method_verification(self, seed: int = 42) -> list[dict[str, Any]]:
        """Execute a live, deterministic head-to-head verification of all 13 families (D1-D7, L1-L6)
        across representative permitted training/development splits with identical split indices.
        """
        records: list[dict[str, Any]] = []
        samples = TASK_05_METHODS_DIR / "reader_samples"
        more = samples / "more"

        # ------------------------------------------------------------------
        # 1. ForceBand (Permitted training block 3 held out, blocks 0-2 train)
        #    Exercises D1, D2, D3, D4, D5, D6, D7, L1, L2, L3 (RGB), L4 (anomaly), L6!
        # ------------------------------------------------------------------
        with h5py.File(samples / "forceband_train.hdf5", "r") as f:
            g = f["forceband/timeseries"]
            fb_emg = np.asarray(g["emg"][:], dtype=np.float32)
            fb_frc = np.asarray(g["force"][:], dtype=np.float32)
            fb_val = np.asarray(g["valid"][:], dtype=bool)
            fb_ts = np.asarray(g["timestamps"][:], dtype=np.float64)
            fb_ts_rel = fb_ts - fb_ts[0]

        X_fb_l, Y_fb_l, fb_end_ts = [], [], []
        for i in range(min(400, len(fb_emg) // 250)):
            s, e = i * 250, (i + 1) * 250
            ec, fc = fb_emg[s:e], fb_frc[s:e]
            if fb_val[s:e].all() and np.isfinite(ec).all() and np.isfinite(fc).all():
                X_fb_l.append(ec)
                Y_fb_l.append(fc.mean(axis=0))
                fb_end_ts.append(float(fb_ts_rel[e - 1]))
        X_fb = np.stack(X_fb_l, axis=0)  # (359, 250, 8)
        Y_fb = np.vstack(Y_fb_l).astype(np.float32)  # (359, 5)
        fb_blocks = np.asarray([min(3, (i * 4) // len(X_fb)) for i in range(len(X_fb))])
        fm = fb_blocks != 3
        vm = fb_blocks == 3
        X_tr, Y_tr, X_ev, Y_ev = X_fb[fm], Y_fb[fm], X_fb[vm], Y_fb[vm]
        g_tr = fb_blocks[fm]

        # D1, D2, D3, D4, D5 on identical ForceBand fold (block 3 held out)
        t0 = time.perf_counter()
        f_d1_tr, _ = flatten_d1_array_features(extract_d1_features(X_tr, fs=1000.0))
        f_d1_ev, _ = flatten_d1_array_features(extract_d1_features(X_ev, fs=1000.0))
        r_d1 = fit_eval_d5_regressor("ridge_inner_cv", f_d1_tr, Y_tr, f_d1_ev, Y_ev, groups_tr=g_tr, seed=seed)
        records.append(self.build_validated_record(
            task_id="05K_live", dataset_id="ForceBand", branch_id="wearable_8ch_1000hz",
            protocol="forceband_live_verify_block3", split_type="permitted_train_cv",
            method_family="D1", model_name="D1_signal_integrity_ridge",
            target_units="native_sensor_units", ground_truth_status="native_sensor_uncalibrated",
            force_history=False, task_label_input=False, causal_only=True, zero_val_leakage=True,
            external_checkpoint_used=False, calibration_shots_k=0,
            mae=r_d1["mae_primary"], rmse=r_d1["rmse_primary"], pearson_r=r_d1["corr_primary"],
            r2=r_d1["r2_primary"], param_count=f_d1_tr.shape[1] * 5, runtime_sec=time.perf_counter() - t0,
        ))

        t0 = time.perf_counter()
        d2_ext = D2TimeDomainExtractor(fs=1000.0).fit(X_tr)
        f_d2_tr, f_d2_ev = d2_ext.transform(X_tr), d2_ext.transform(X_ev)
        r_d2 = fit_eval_d5_regressor("ridge_inner_cv", f_d2_tr, Y_tr, f_d2_ev, Y_ev, groups_tr=g_tr, seed=seed)
        records.append(self.build_validated_record(
            task_id="05K_live", dataset_id="ForceBand", branch_id="wearable_8ch_1000hz",
            protocol="forceband_live_verify_block3", split_type="permitted_train_cv",
            method_family="D2", model_name="D2_time_domain_ridge",
            target_units="native_sensor_units", ground_truth_status="native_sensor_uncalibrated",
            force_history=False, task_label_input=False, causal_only=True, zero_val_leakage=True,
            external_checkpoint_used=False, calibration_shots_k=0,
            mae=r_d2["mae_primary"], rmse=r_d2["rmse_primary"], pearson_r=r_d2["corr_primary"],
            r2=r_d2["r2_primary"], param_count=f_d2_tr.shape[1] * 5, runtime_sec=time.perf_counter() - t0,
        ))

        t0 = time.perf_counter()
        f_d3_tr, _ = flatten_d3_features(extract_d3_features(X_tr, fs=1000.0))
        f_d3_ev, _ = flatten_d3_features(extract_d3_features(X_ev, fs=1000.0))
        r_d3 = fit_eval_d5_regressor("ridge_inner_cv", f_d3_tr, Y_tr, f_d3_ev, Y_ev, groups_tr=g_tr, seed=seed)
        records.append(self.build_validated_record(
            task_id="05K_live", dataset_id="ForceBand", branch_id="wearable_8ch_1000hz",
            protocol="forceband_live_verify_block3", split_type="permitted_train_cv",
            method_family="D3", model_name="D3_welch_spectral_ridge",
            target_units="native_sensor_units", ground_truth_status="native_sensor_uncalibrated",
            force_history=False, task_label_input=False, causal_only=True, zero_val_leakage=True,
            external_checkpoint_used=False, calibration_shots_k=0,
            mae=r_d3["mae_primary"], rmse=r_d3["rmse_primary"], pearson_r=r_d3["corr_primary"],
            r2=r_d3["r2_primary"], param_count=f_d3_tr.shape[1] * 5, runtime_sec=time.perf_counter() - t0,
        ))

        t0 = time.perf_counter()
        f_d4i_tr, _ = flatten_d4_intrinsic_features(extract_d4_intrinsic_features(X_tr))
        f_d4i_ev, _ = flatten_d4_intrinsic_features(extract_d4_intrinsic_features(X_ev))
        csp = TrainOnlyConditionedSpatialFilter(mode="supervised_csp", n_components=6).fit(X_tr, Y_tr)
        f_d4_tr = np.hstack([f_d4i_tr, csp.transform(X_tr)])
        f_d4_ev = np.hstack([f_d4i_ev, csp.transform(X_ev)])
        r_d4 = fit_eval_d5_regressor("ridge_inner_cv", f_d4_tr, Y_tr, f_d4_ev, Y_ev, groups_tr=g_tr, seed=seed)
        records.append(self.build_validated_record(
            task_id="05K_live", dataset_id="ForceBand", branch_id="wearable_8ch_1000hz",
            protocol="forceband_live_verify_block3", split_type="permitted_train_cv",
            method_family="D4", model_name="D4_spatial_csp_ridge",
            target_units="native_sensor_units", ground_truth_status="native_sensor_uncalibrated",
            force_history=False, task_label_input=False, causal_only=True, zero_val_leakage=True,
            external_checkpoint_used=False, calibration_shots_k=0,
            mae=r_d4["mae_primary"], rmse=r_d4["rmse_primary"], pearson_r=r_d4["corr_primary"],
            r2=r_d4["r2_primary"], param_count=f_d4_tr.shape[1] * 5, runtime_sec=time.perf_counter() - t0,
        ))

        # D5: HGB on combined D1-D4
        t0 = time.perf_counter()
        f_d14_tr = np.hstack([f_d1_tr, f_d2_tr, f_d3_tr, f_d4_tr])
        f_d14_ev = np.hstack([f_d1_ev, f_d2_ev, f_d3_ev, f_d4_ev])
        r_d5 = fit_eval_d5_regressor("hist_gradient_boosting", f_d14_tr, Y_tr, f_d14_ev, Y_ev, groups_tr=g_tr, seed=seed)
        records.append(self.build_validated_record(
            task_id="05K_live", dataset_id="ForceBand", branch_id="wearable_8ch_1000hz",
            protocol="forceband_live_verify_block3", split_type="permitted_train_cv",
            method_family="D5", model_name="D5_hist_gradient_boosting_D1_D4",
            target_units="native_sensor_units", ground_truth_status="native_sensor_uncalibrated",
            force_history=False, task_label_input=False, causal_only=True, zero_val_leakage=True,
            external_checkpoint_used=False, calibration_shots_k=0,
            mae=r_d5["mae_primary"], rmse=r_d5["rmse_primary"], pearson_r=r_d5["corr_primary"],
            r2=r_d5["r2_primary"], param_count=np.nan, runtime_sec=time.perf_counter() - t0,
        ))

        # D6: Biomechanics Hill-type dynamics
        t0 = time.perf_counter()
        d6 = D6BiomechanicsRegressor(fs=1000.0, n_synergies=6, emd_candidates=(0, 1), shape_A_candidates=(-2.0, -0.5, 0.0), seed=seed).fit(
            X_tr, Y_tr, trial_ids=g_tr, groups=g_tr
        )
        m_d6 = _score_regression(d6.predict(X_ev, trial_ids=fb_blocks[vm]), Y_ev)
        records.append(self.build_validated_record(
            task_id="05K_live", dataset_id="ForceBand", branch_id="wearable_8ch_1000hz",
            protocol="forceband_live_verify_block3", split_type="permitted_train_cv",
            method_family="D6", model_name="D6_biomechanics_hill_ridge",
            target_units="native_sensor_units", ground_truth_status="native_sensor_uncalibrated",
            force_history=False, task_label_input=False, causal_only=True, zero_val_leakage=True,
            external_checkpoint_used=False, calibration_shots_k=0,
            mae=m_d6["mae_primary"], rmse=m_d6["rmse_primary"], pearson_r=m_d6["corr_primary"],
            r2=m_d6["r2_primary"], param_count=150, runtime_sec=time.perf_counter() - t0,
        ))

        # D7: Convolutive FastICA motor-unit BSS proxy
        t0 = time.perf_counter()
        d7 = TrainOnlyMotorUnitDecomposer(fs=1000.0, n_sources=8, seed=seed).fit(X_tr)
        f_d7_tr, f_d7_ev = d7.transform(X_tr), d7.transform(X_ev)
        r_d7 = fit_eval_d5_regressor("ridge_inner_cv", f_d7_tr, Y_tr, f_d7_ev, Y_ev, groups_tr=g_tr, seed=seed)
        q_d7 = d7.quality_summary()
        records.append(self.build_validated_record(
            task_id="05K_live", dataset_id="ForceBand", branch_id="wearable_8ch_1000hz",
            protocol="forceband_live_verify_block3", split_type="permitted_train_cv",
            method_family="D7", model_name="D7_convolutive_fastica_ridge",
            target_units="native_sensor_units", ground_truth_status="native_sensor_uncalibrated",
            force_history=False, task_label_input=False, causal_only=True, zero_val_leakage=True,
            external_checkpoint_used=False, calibration_shots_k=0,
            mae=r_d7["mae_primary"], rmse=r_d7["rmse_primary"], pearson_r=r_d7["corr_primary"],
            r2=r_d7["r2_primary"], uncertainty_or_anomaly_metric=q_d7["sil_mean"],
            param_count=f_d7_tr.shape[1] * 5, runtime_sec=time.perf_counter() - t0,
        ))

        # Sequence tensors for ForceBand blocks 0-2 -> block 3
        fb_bx = [X_fb[fb_blocks == b].reshape(-1, 8).astype(np.float32) for b in range(4)]
        fb_by = [Y_fb[fb_blocks == b].astype(np.float32) for b in range(4)]
        tr_seq_x, tr_seq_y = fb_bx[:3], fb_by[:3]
        ev_seq_x, ev_seq_y = [fb_bx[3]], [fb_by[3]]

        # L1: Causal Spectrogram Transformer
        t0 = time.perf_counter()
        tr_l1 = LeakageSafeSequenceTrainer(
            lambda: CausalSpectrogramTransformer(
                n_channels=8, out_dim=5, d_model=48, n_layers=2, n_heads=4, d_ff=96,
                n_fft=128, win_length=128, hop_length=125, n_freq_bins=16, frames_per_target=2,
            ),
            config=TrainConfig(max_epochs=20, min_epochs=6, lr=2.5e-3, batch_size=8, seed=seed, use_inner_early_stopping=True),
            samples_per_target=250, chunk_targets=24, chunk_stride=6,
        ).fit(tr_seq_x, tr_seq_y, group_ids=[0, 1, 2])
        m_l1 = _score_regression(tr_l1.predict(ev_seq_x)[0], ev_seq_y[0])
        records.append(self.build_validated_record(
            task_id="05K_live", dataset_id="ForceBand", branch_id="wearable_8ch_1000hz",
            protocol="forceband_live_verify_block3", split_type="permitted_train_cv",
            method_family="L1", model_name="L1_CausalSpectrogramTransformer",
            target_units="native_sensor_units", ground_truth_status="native_sensor_uncalibrated",
            force_history=False, task_label_input=False, causal_only=True, zero_val_leakage=True,
            external_checkpoint_used=False, calibration_shots_k=0,
            mae=m_l1["mae_primary"], rmse=m_l1["rmse_primary"], pearson_r=m_l1["corr_primary"],
            r2=m_l1["r2_primary"], param_count=tr_l1.n_params_, runtime_sec=time.perf_counter() - t0,
        ))

        # L2: Causal Dilated TCN
        t0 = time.perf_counter()
        tr_l2 = LeakageSafeSequenceTrainer(
            lambda: CausalEMGTCN(
                n_channels=8, out_dim=5, hidden_channels=48, kernel_size=3,
                dilations=(1, 2, 4, 8), downsample_strides=(5, 5, 5), frames_per_target=2,
            ),
            config=TrainConfig(max_epochs=18, min_epochs=6, lr=2.5e-3, batch_size=8, seed=seed, use_inner_early_stopping=True),
            samples_per_target=250, chunk_targets=24, chunk_stride=6,
        ).fit(tr_seq_x, tr_seq_y, group_ids=[0, 1, 2])
        m_l2 = _score_regression(tr_l2.predict(ev_seq_x)[0], ev_seq_y[0])
        records.append(self.build_validated_record(
            task_id="05K_live", dataset_id="ForceBand", branch_id="wearable_8ch_1000hz",
            protocol="forceband_live_verify_block3", split_type="permitted_train_cv",
            method_family="L2", model_name="L2a_CausalEMGTCN",
            target_units="native_sensor_units", ground_truth_status="native_sensor_uncalibrated",
            force_history=False, task_label_input=False, causal_only=True, zero_val_leakage=True,
            external_checkpoint_used=False, calibration_shots_k=0,
            mae=m_l2["mae_primary"], rmse=m_l2["rmse_primary"], pearson_r=m_l2["corr_primary"],
            r2=m_l2["r2_primary"], param_count=tr_l2.n_params_, runtime_sec=time.perf_counter() - t0,
        ))

        # L3: Causal EMGFormer RGB Fusion (ForceBand 30Hz RGB + EMG)
        t0 = time.perf_counter()
        vid_ts_fb = np.load(more / "forceband_train_video_timestamps.npy")
        A_fb_rgb, _ = _extract_causal_video_descriptors(
            more / "forceband_train_video.mp4", vid_ts_fb, np.asarray(fb_end_ts)
        )
        fb_ba = [A_fb_rgb[fb_blocks == b].astype(np.float32) for b in range(4)]
        m_l3, ym3, ys3 = _train_l3_model(
            lambda: CausalEMGFormerFusion(
                emg_channels=8, aux_dim=18, out_dim=5, d_model=48, n_layers=2, n_heads=4,
                d_ff=96, use_stft=True, n_fft=128, win_length=128, hop_length=125, n_freq_bins=16, frames_per_target=2,
            ),
            tr_seq_x, fb_ba[:3], tr_seq_y, "regression", n_epochs=20, lr=2.5e-3,
            samples_per_target=250, chunk_targets=24, chunk_stride=6, seed=seed,
        )
        met_l3, _ = _eval_l3_conditions(m_l3, ev_seq_x, [fb_ba[3]], ev_seq_y, "regression", ym3, ys3, None, "clean_aux", seed=seed)
        records.append(self.build_validated_record(
            task_id="05K_live", dataset_id="ForceBand", branch_id="wearable_8ch_rgb_1000hz",
            protocol="forceband_live_verify_block3", split_type="permitted_train_cv",
            method_family="L3", model_name="L3_CausalEMGFormerFusion_RGB",
            target_units="native_sensor_units", ground_truth_status="native_sensor_uncalibrated",
            force_history=False, task_label_input=False, causal_only=True, zero_val_leakage=True,
            external_checkpoint_used=False, calibration_shots_k=0,
            mae=met_l3["mae_primary"], rmse=met_l3["rmse_primary"], pearson_r=met_l3["corr_primary"],
            r2=met_l3["r2_primary"], param_count=m_l3.count_parameters(), runtime_sec=time.perf_counter() - t0,
        ))

        # L4: TinyMyo Masked Autoencoder + Anomaly AUROC + Causal Transfer
        t0 = time.perf_counter()
        mae_l4, _ = pretrain_tinymyo_mae(
            [torch.as_tensor(w, dtype=torch.float32) for w in X_tr],
            n_channels=8, patch_size=25, d_model=48, d_chan=12, n_layers=2, n_heads=4,
            d_ff=96, n_epochs=15, lr=3e-3, batch_size=32, seed=seed,
        )
        s_clean = mae_l4.compute_anomaly_score(torch.as_tensor(X_ev, dtype=torch.float32)).numpy()
        ch_std = np.where(np.std(X_tr.reshape(-1, 8), axis=0) < 1e-6, 1.0, np.std(X_tr.reshape(-1, 8), axis=0)).astype(np.float32)
        rng_a = np.random.default_rng(seed)
        s_corr = mae_l4.compute_anomaly_score(
            torch.as_tensor(X_ev + rng_a.normal(0.0, 3.0, size=X_ev.shape).astype(np.float32) * ch_std)
        ).numpy()
        l4_auroc = float(roc_auc_score(
            np.concatenate([np.zeros(len(s_clean)), np.ones(len(s_corr))]),
            np.concatenate([s_clean, s_corr]),
        ))
        records.append(self.build_validated_record(
            task_id="05K_live", dataset_id="ForceBand", branch_id="wearable_8ch_1000hz",
            protocol="forceband_live_verify_block3", split_type="permitted_train_cv",
            method_family="L4", model_name="L4_TinyMyo_MaskedReconAnomaly",
            target_units="reconstruction_error_auroc", ground_truth_status="synthetic_corruption_intervention",
            force_history=False, task_label_input=False, causal_only=True, zero_val_leakage=True,
            external_checkpoint_used=False, calibration_shots_k=0,
            uncertainty_or_anomaly_metric=l4_auroc, param_count=mae_l4.count_parameters(),
            runtime_sec=time.perf_counter() - t0,
        ))

        # L6: Causal Force-Aware Flow Matching on ForceBand block 3
        t0 = time.perf_counter()
        m_l6, ym6, ys6, _ = _train_l6_flow_matcher(
            lambda: CausalEMGFlowMatcher(
                n_channels=8, out_dim=5, d_cond=48, d_vf=64, n_layers=2, n_heads=4,
                d_ff=96, use_stft=True, n_fft=128, win_length=128, hop_length=125, n_freq_bins=16, frames_per_target=2,
            ),
            tr_seq_x, tr_seq_y, n_epochs=25, lr=2.5e-3, batch_size=8,
            samples_per_target=250, chunk_targets=24, chunk_stride=6, seed=seed,
        )
        m_l6_det, _, _ = _eval_l6_flow_matcher(m_l6, ev_seq_x, ev_seq_y, ym6, ys6, n_samples=8, n_steps=8, seed=seed)
        records.append(self.build_validated_record(
            task_id="05K_live", dataset_id="ForceBand", branch_id="wearable_8ch_1000hz",
            protocol="forceband_live_verify_block3", split_type="permitted_train_cv",
            method_family="L6", model_name="L6_CausalEMGFlowMatcher_Heun8",
            target_units="native_sensor_units", ground_truth_status="native_sensor_uncalibrated",
            force_history=False, task_label_input=False, causal_only=True, zero_val_leakage=True,
            external_checkpoint_used=False, calibration_shots_k=0,
            mae=m_l6_det["mae_primary"], rmse=m_l6_det["rmse_primary"], pearson_r=m_l6_det["corr_primary"],
            r2=m_l6_det["r2_primary"], uncertainty_or_anomaly_metric=m_l6_det["unc_err_spearman"],
            param_count=m_l6.count_parameters(), runtime_sec=time.perf_counter() - t0,
        ))

        # ------------------------------------------------------------------
        # 2. HySER 2.0.0 Dev (01-08 -> 17-18) Live Check for L5 (K=0) & L6
        # ------------------------------------------------------------------
        hyser_trials = _load_hyser_trials()["trials"]
        h_tr = [t for t in hyser_trials if t["split"] == "train"]
        h_va = [t for t in hyser_trials if t["split"] == "validation"]
        hx_tr, hx_va, d_eff = _condition_hyser_trials_train_only(h_tr, h_va, max_components=32)
        hy_tr = [t["Y"].astype(np.float32) for t in h_tr]
        hy_va = [t["Y"].astype(np.float32) for t in h_va]
        h_tasks_va = np.concatenate([t["tasks"] for t in h_va], axis=0)

        t0 = time.perf_counter()
        pop_l5, ym5, ys5, _ = _train_l5_population(
            lambda: CausalNeuromotorPersonalizer(
                n_channels=d_eff, out_dim=5, d_model=48, n_layers=2, n_heads=4, d_ff=96,
                lora_rank=8, dropout=0.2, use_stft=False,
            ),
            hx_tr, hy_tr, "regression", n_epochs=25, lr=1.5e-3, weight_decay=5e-2, batch_size=16, seed=seed,
        )
        met_l5, _ = _eval_l5_model(pop_l5, hx_va, hy_va, "regression", ym5, ys5, h_tasks_va)
        records.append(self.build_validated_record(
            task_id="05K_live", dataset_id="HySER 2.0.0", branch_id="1dof_256ch_derived_env",
            protocol="hyser_dev_01_08_to_17_18_live_verify", split_type="permitted_dev_val",
            method_family="L5", model_name="L5_CausalNeuromotorPersonalizer_K0",
            target_units="Volts", ground_truth_status="uncalibrated_force_voltage",
            force_history=False, task_label_input=False, causal_only=True, zero_val_leakage=True,
            external_checkpoint_used=False, calibration_shots_k=0,
            mae=met_l5["mae_primary"], rmse=met_l5["rmse_primary"], pearson_r=met_l5["corr_primary"],
            r2=met_l5["r2_primary"], param_count=pop_l5.count_parameters(), runtime_sec=time.perf_counter() - t0,
        ))

        t0 = time.perf_counter()
        m_l6h, ym6h, ys6h, _ = _train_l6_flow_matcher(
            lambda: CausalEMGFlowMatcher(
                n_channels=d_eff, out_dim=5, d_cond=48, d_vf=64, n_layers=2, n_heads=4, d_ff=96,
                dropout=0.2, use_stft=False,
            ),
            hx_tr, hy_tr, n_epochs=25, lr=1.8e-3, weight_decay=4e-2, batch_size=16, seed=seed,
        )
        m_l6h_det, _, _ = _eval_l6_flow_matcher(m_l6h, hx_va, hy_va, ym6h, ys6h, ev_tasks=h_tasks_va, n_samples=8, n_steps=8, seed=seed)
        records.append(self.build_validated_record(
            task_id="05K_live", dataset_id="HySER 2.0.0", branch_id="1dof_256ch_derived_env",
            protocol="hyser_dev_01_08_to_17_18_live_verify", split_type="permitted_dev_val",
            method_family="L6", model_name="L6_CausalEMGFlowMatcher_Heun8",
            target_units="Volts", ground_truth_status="uncalibrated_force_voltage",
            force_history=False, task_label_input=False, causal_only=True, zero_val_leakage=True,
            external_checkpoint_used=False, calibration_shots_k=0,
            mae=m_l6h_det["mae_primary"], rmse=m_l6h_det["rmse_primary"], pearson_r=m_l6h_det["corr_primary"],
            r2=m_l6h_det["r2_primary"], uncertainty_or_anomaly_metric=m_l6h_det["unc_err_spearman"],
            param_count=m_l6h.count_parameters(), runtime_sec=time.perf_counter() - t0,
        ))

        return records
