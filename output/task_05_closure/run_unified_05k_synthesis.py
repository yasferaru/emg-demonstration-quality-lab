"""Task 05K — Unified Master Benchmark Consolidation, Live 13-Family Verification & Scientific Synthesis.

Consolidates all permitted-split aggregate benchmark records across Tasks 05C-05I
into a canonical, schema-validated master table, runs live end-to-end verification
across all 13 method families (D1-D7, L1-L6) via `UnifiedBenchmarkHarness`, and
generates the publication-grade `Task_05_Comprehensive_Scientific_Report.md`.

Saves:
  - `output/task_05_closure/Task_05_Unified_Benchmark_Master.csv`
  - `output/task_05_closure/Task_05_Protocol_Leaderboards.csv`
  - `output/task_05_closure/Live_Cross_Method_Verification.csv`
  - `output/task_05_closure/Task_05_Comprehensive_Scientific_Report.md`
"""

from __future__ import annotations

import json
import os
import sys
from pathlib import Path
from typing import Any

os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")

import numpy as np
import pandas as pd

CLOSURE_DIR = Path(__file__).resolve().parent
REPO_ROOT = CLOSURE_DIR.parents[1]
OUTPUT_DIR = REPO_ROOT / "output"

if str(CLOSURE_DIR) not in sys.path:
    sys.path.insert(0, str(CLOSURE_DIR))

from schema_validator import (
    ALL_13_METHOD_FAMILIES,
    REQUIRED_SCHEMA_COLUMNS,
    validate_benchmark_dataframe,
)
from unified_benchmark_harness import METHOD_REGISTRY, UnifiedBenchmarkHarness


# Corrected multi-output metrics for emg2pose (see scripts/recompute_emg2pose_metrics.py).
# The stage runners pooled R²/Pearson r across all 20 DoFs, which a constant per-joint
# predictor already scores ~0.935 on. These columns hold per-DoF R² (averaged over joints)
# and the same on window-to-window changes; NaN for protocols where they were not computed.
PER_DOF_COLUMNS = ("r2_per_dof_mean", "r2_delta_per_dof_mean")
EMG2POSE_PER_DOF_CSV = CLOSURE_DIR / "emg2pose_per_dof_metrics.csv"


def attach_per_dof_metrics(df: pd.DataFrame) -> pd.DataFrame:
    """Add PER_DOF_COLUMNS to a master/leaderboard frame (idempotent)."""
    out = df.drop(columns=[c for c in PER_DOF_COLUMNS if c in df.columns])
    for c in PER_DOF_COLUMNS:
        out[c] = np.nan
    if not EMG2POSE_PER_DOF_CSV.is_file():
        return out
    agg = pd.read_csv(EMG2POSE_PER_DOF_CSV)
    agg = agg[agg["fold"] == "AGGREGATE_MEAN_4_BLOCKS"].set_index("model_name")
    is_e2p = out["protocol"] == "emg2pose_4block_20dof_cv"
    for c in PER_DOF_COLUMNS:
        out.loc[is_e2p, c] = out.loc[is_e2p, "model_name"].map(agg[c])
    missing = out.loc[is_e2p & out[PER_DOF_COLUMNS[0]].isna(), "model_name"].tolist()
    if missing:
        raise RuntimeError(f"emg2pose rows without per-DoF metrics: {missing}")
    return out


def _normalize_dataset_meta(dataset: str, protocol: str, target_prov: str | None = None) -> tuple[str, str, str, str]:
    """Return `(dataset_id, branch_id, target_units, ground_truth_status)` with strict scientific honesty."""
    d_low = dataset.lower()
    p_low = protocol.lower()
    if "hyser" in d_low:
        return ("HySER 2.0.0", "1dof_256ch_derived_env", "Volts", "uncalibrated_force_voltage")
    if "forceband" in d_low:
        br = "wearable_8ch_rgb_1000hz" if "rgb" in p_low else "wearable_8ch_1000hz"
        if "anomaly" in p_low:
            return ("ForceBand", br, "reconstruction_error_auroc", "synthetic_d1_corruption_intervention")
        return ("ForceBand", br, "native_sensor_units", "native_sensor_uncalibrated")
    if "emg2pose" in d_low:
        return ("emg2pose", "wrist_16ch_2000hz", "radians_20dof", "inverse_kinematic_estimates")
    if "neuromotor" in d_low:
        return ("Generic Neuromotor Wrist", "wrist_16ch_2000hz", "radians_2dof", "upsampled_wrist_angles_unverified_cal")
    if "db5" in d_low:
        if "anomaly" in p_low:
            return ("NinaPro DB5", "myo_16ch_200hz", "reconstruction_error_auroc", "synthetic_d1_corruption_intervention")
        br = "myo_16ch_glove_imu_200hz" if "multimodal" in p_low else "myo_16ch_200hz"
        units = "discrete_classes_13" if "13class" in p_low else "discrete_classes_12"
        return ("NinaPro DB5", br, units, "ninapro_refined_stimulus_labels")
    if "db2" in d_low:
        br = "forearm_12ch_glove_imu_2000hz" if "multimodal" in p_low else "forearm_12ch_2000hz"
        return ("NinaPro DB2", br, "discrete_classes_17", "ninapro_refined_stimulus_labels")
    if "putemg" in d_low:
        return ("putEMG", "forearm_24ch_576p_rgb_5120hz", "putemg_force_units", "putemg_force_fields_uncalibrated")
    if "emg-1" in d_low or "emg1" in d_low:
        return (
            "EMG-1 8ch-mocap",
            "wrist_8ch_imu_mcap_2000hz",
            "degrees_20dof_estimated",
            target_prov or "estimated_model_predictions_not_independent_ground_truth",
        )
    return (dataset, "permitted_branch", "native_units", target_prov or "source_provided_unverified")


def _canonical_protocol(raw_proto: str) -> tuple[str, str]:
    """Map task-specific protocol names to canonical cross-task protocol IDs and split_type."""
    p = str(raw_proto).strip()
    split_type = "permitted_dev_val" if ("17_18" in p or "dev" in p) else "permitted_train_cv"
    mapping = {
        "hyser_train_lopo_01_08": "hyser_lopo_01_08",
        "hyser_l4_lopo_01_08": "hyser_lopo_01_08",
        "hyser_l5_lopo_01_08": "hyser_lopo_01_08",
        "hyser_l6_lopo_01_08": "hyser_lopo_01_08",
        "hyser_dev_01_08_to_17_18": "hyser_dev_01_08_to_17_18",
        "hyser_l4_dev_01_08_to_17_18": "hyser_dev_01_08_to_17_18",
        "hyser_l5_dev_01_08_to_17_18": "hyser_dev_01_08_to_17_18",
        "hyser_l6_dev_01_08_to_17_18": "hyser_dev_01_08_to_17_18",
        "forceband_train_chronological_blocks": "forceband_4block_cv",
        "forceband_train_raw_waveform_4block_cv": "forceband_4block_cv",
        "forceband_train_4block_cv": "forceband_4block_cv",
        "forceband_l4_4block_cv": "forceband_4block_cv",
        "forceband_l6_4block_cv": "forceband_4block_cv",
        "forceband_rgb_4block_cv": "forceband_rgb_multimodal_4block_cv",
        "emg2pose_train_4block_20dof_cv": "emg2pose_4block_20dof_cv",
        "emg2pose_l6_4block_20dof_cv": "emg2pose_4block_20dof_cv",
        "neuromotor_wrist_cross_recording_train": "generic_neuromotor_wrist_2user_cv",
        "neuromotor_wrist_2rec_cross_recording_cv": "generic_neuromotor_wrist_2user_cv",
        "generic_neuromotor_wrist_l5_personalization": "generic_neuromotor_wrist_2user_cv",
        "ninapro_db5_s1_12class_active_3fold_rep_cv": "ninapro_db5_12class_rep_cv",
        "ninapro_db5_l4_12class_3fold_rep_cv": "ninapro_db5_12class_rep_cv",
        "ninapro_db5_s1_12class_multimodal_3fold_rep_cv": "ninapro_db5_12class_multimodal_rep_cv",
        "ninapro_db5_l5_cross_rep_personalization": "ninapro_db5_12class_cross_rep_personalization",
        "ninapro_db5_s1_13class_phase_3fold_rep_cv": "ninapro_db5_13class_phase_rep_cv",
        "ninapro_db2_s1_17class_active_3fold_rep_cv": "ninapro_db2_17class_rep_cv",
        "ninapro_db2_s1_17class_multimodal_3fold_rep_cv": "ninapro_db2_17class_multimodal_rep_cv",
    }
    return mapping.get(p, p), split_type


def _classify_05d_family(feat_block: str, raw_fam: str) -> str:
    fb = feat_block.lower()
    if "reference" in fb or "mean" in fb:
        return "Reference"
    if fb.startswith("d1_") and "d2" not in fb:
        return "D1"
    if fb.startswith("d2_"):
        return "D2"
    if fb.startswith("d3_"):
        return "D3"
    if fb.startswith("d4_"):
        return "D4"
    if "d1_d2_d3_d4" in fb:
        return "D4"
    return "D2"


def _classify_05f_family(method: str, raw_fam: str) -> str:
    m = method.lower()
    if "d7_alone" in raw_fam.lower() or m.startswith("d7_"):
        return "D7"
    if "d6_alone" in raw_fam.lower() or m.startswith("d6_biomechanics"):
        return "D6"
    if "d6+d7" in raw_fam.lower() or "d6_d7" in m:
        return "D6"
    return "D5"


def consolidate_master_benchmark() -> pd.DataFrame:
    """Ingest all permitted aggregate rows from Tasks 05C-05I into canonical 24-col schema."""
    rows: list[dict[str, Any]] = []

    def _add(rec: dict[str, Any]) -> None:
        rows.append({c: rec.get(c, np.nan) for c in REQUIRED_SCHEMA_COLUMNS})

    # 1. Task 05C — Conditioning_Shift_Benchmark.csv (aggregates)
    df_c = pd.read_csv(OUTPUT_DIR / "task_05c/Conditioning_Shift_Benchmark.csv")
    for _, r in df_c[df_c["is_aggregate"]].iterrows():
        proto, split_t = _canonical_protocol(str(r["protocol"]))
        ds, br, units, gt = _normalize_dataset_meta(str(r["dataset"]), proto)
        m_name = str(r["method"])
        fam = "Reference" if "mean" in m_name.lower() or "median" in m_name.lower() else "D5"
        _add({
            "task_id": "05C",
            "dataset_id": ds,
            "branch_id": br,
            "protocol": proto,
            "split_type": split_t,
            "method_family": fam,
            "model_name": f"05C_{m_name}",
            "target_units": units,
            "ground_truth_status": gt,
            "force_history": False,
            "task_label_input": False,
            "causal_only": True,
            "zero_val_leakage": bool(r["zero_val_leakage"]),
            "external_checkpoint_used": False,
            "calibration_shots_k": 0,
            "mae": float(r["mae_primary"]),
            "rmse": float(r["rmse_primary"]),
            "pearson_r": float(r["corr_primary"]) if pd.notna(r["corr_primary"]) else np.nan,
            "r2": np.nan,
            "runtime_sec": float(r["fit_seconds"]),
        })

    # 2. Task 05D — D1_D4_HySER_Dev_Summary.csv (all 22 rows are aggregates)
    df_d = pd.read_csv(OUTPUT_DIR / "task_05d/D1_D4_HySER_Dev_Summary.csv")
    for _, r in df_d.iterrows():
        proto, split_t = _canonical_protocol(str(r["protocol"]))
        ds, br, units, gt = _normalize_dataset_meta(str(r["dataset"]), proto)
        fb = str(r["feature_block"])
        fam = _classify_05d_family(fb, str(r["method_family"]))
        _add({
            "task_id": "05D",
            "dataset_id": ds,
            "branch_id": br,
            "protocol": proto,
            "split_type": split_t,
            "method_family": fam,
            "model_name": f"05D_{fb}",
            "target_units": units,
            "ground_truth_status": gt,
            "force_history": False,
            "task_label_input": False,
            "causal_only": True,
            "zero_val_leakage": bool(r["zero_val_leakage"]),
            "external_checkpoint_used": False,
            "calibration_shots_k": 0,
            "mae": float(r["mae_primary"]),
            "rmse": float(r["rmse_primary"]),
            "pearson_r": float(r["corr_primary"]) if pd.notna(r["corr_primary"]) else np.nan,
            "r2": np.nan,
            "runtime_sec": np.nan,
        })

    # 3. Task 05E — D5_Classical_Benchmark.csv (aggregates)
    df_e = pd.read_csv(OUTPUT_DIR / "task_05e/D5_Classical_Benchmark.csv")
    for _, r in df_e[df_e["is_aggregate"]].iterrows():
        proto, split_t = _canonical_protocol(str(r["protocol"]))
        ds, br, units, gt = _normalize_dataset_meta(str(r["dataset"]), proto)
        m_name = str(r["model"])
        fset = str(r["feature_set"])
        fam = "Reference" if str(r["model_family"]) == "reference_baseline" else "D5"
        rt = float(r["fit_seconds"]) + (float(r["infer_seconds"]) if pd.notna(r["infer_seconds"]) else 0.0)
        _add({
            "task_id": "05E",
            "dataset_id": ds,
            "branch_id": br,
            "protocol": proto,
            "split_type": split_t,
            "method_family": fam,
            "model_name": f"{m_name}__{fset}",
            "target_units": units,
            "ground_truth_status": gt,
            "force_history": False,
            "task_label_input": False,
            "causal_only": bool(r["causal_only"]),
            "zero_val_leakage": bool(r["zero_val_leakage"]),
            "external_checkpoint_used": False,
            "calibration_shots_k": 0,
            "mae": float(r["mae_primary"]) if pd.notna(r["mae_primary"]) else np.nan,
            "rmse": float(r["rmse_primary"]) if pd.notna(r["rmse_primary"]) else np.nan,
            "pearson_r": float(r["corr_primary"]) if pd.notna(r["corr_primary"]) else np.nan,
            "r2": float(r["r2_primary"]) if pd.notna(r["r2_primary"]) else np.nan,
            "macro_f1": float(r["macro_f1"]) if pd.notna(r["macro_f1"]) else np.nan,
            "accuracy": float(r["accuracy"]) if pd.notna(r["accuracy"]) else np.nan,
            "runtime_sec": rt,
        })

    # 4. Task 05F — D6_D7_Benchmark.csv (aggregates)
    df_f = pd.read_csv(OUTPUT_DIR / "task_05f/D6_D7_Benchmark.csv")
    for _, r in df_f[df_f["is_aggregate"]].iterrows():
        proto, split_t = _canonical_protocol(str(r["protocol"]))
        ds, br, units, gt = _normalize_dataset_meta(str(r["dataset"]), proto)
        m_name = str(r["method"])
        fam = _classify_05f_family(m_name, str(r["method_family"]))
        rt = float(r["fit_seconds"]) + (float(r["infer_seconds"]) if pd.notna(r["infer_seconds"]) else 0.0)
        _add({
            "task_id": "05F",
            "dataset_id": ds,
            "branch_id": br,
            "protocol": proto,
            "split_type": split_t,
            "method_family": fam,
            "model_name": m_name,
            "target_units": units,
            "ground_truth_status": gt,
            "force_history": False,
            "task_label_input": False,
            "causal_only": bool(r["causal_only"]),
            "zero_val_leakage": bool(r["zero_val_leakage"]),
            "external_checkpoint_used": False,
            "calibration_shots_k": 0,
            "mae": float(r["mae_primary"]) if pd.notna(r["mae_primary"]) else np.nan,
            "rmse": float(r["rmse_primary"]) if pd.notna(r["rmse_primary"]) else np.nan,
            "pearson_r": float(r["corr_primary"]) if pd.notna(r["corr_primary"]) else np.nan,
            "r2": float(r["r2_primary"]) if pd.notna(r["r2_primary"]) else np.nan,
            "macro_f1": float(r["macro_f1"]) if pd.notna(r["macro_f1"]) else np.nan,
            "accuracy": float(r["accuracy"]) if pd.notna(r["accuracy"]) else np.nan,
            "runtime_sec": rt,
        })

    # 5. Task 05G — L1_L2_Benchmark.csv (aggregates)
    df_g = pd.read_csv(OUTPUT_DIR / "task_05g/L1_L2_Benchmark.csv")
    for _, r in df_g[df_g["is_aggregate"]].iterrows():
        proto, split_t = _canonical_protocol(str(r["protocol"]))
        ds, br, units, gt = _normalize_dataset_meta(str(r["dataset"]), proto)
        m_name = str(r["method"])
        fam = "L1" if m_name.startswith("L1_") else "L2"
        rt = float(r["fit_seconds"]) + float(r["infer_seconds"])
        _add({
            "task_id": "05G",
            "dataset_id": ds,
            "branch_id": br,
            "protocol": proto,
            "split_type": split_t,
            "method_family": fam,
            "model_name": m_name,
            "target_units": units,
            "ground_truth_status": gt,
            "force_history": False,
            "task_label_input": False,
            "causal_only": bool(r["causal_only"]),
            "zero_val_leakage": bool(r["zero_val_leakage"]),
            "external_checkpoint_used": False,
            "calibration_shots_k": 0,
            "mae": float(r["mae_primary"]),
            "rmse": float(r["rmse_primary"]),
            "pearson_r": float(r["corr_primary"]),
            "r2": float(r["r2_primary"]),
            "param_count": int(r["n_params"]),
            "runtime_sec": rt,
        })

    # 6. Task 05H — L3_L4_Benchmark.csv (aggregates)
    df_h = pd.read_csv(OUTPUT_DIR / "task_05h/L3_L4_Benchmark.csv")
    for _, r in df_h[df_h["is_aggregate"]].iterrows():
        proto, split_t = _canonical_protocol(str(r["protocol"]))
        tprov = str(r["target_provenance"]) if pd.notna(r["target_provenance"]) else None
        ds, br, units, gt = _normalize_dataset_meta(str(r["dataset"]), proto, target_prov=tprov)
        m_name = str(r["method"])
        cond = str(r["condition"])
        fam = "L3" if m_name.startswith("L3_") else "L4"
        rt = float(r["fit_seconds"]) + float(r["infer_seconds"])
        unc_anom = float(r["anomaly_auroc"]) if pd.notna(r["anomaly_auroc"]) else np.nan
        full_name = f"{m_name}__{cond}" if fam == "L4" and pd.notna(r["anomaly_auroc"]) else m_name
        _add({
            "task_id": "05H",
            "dataset_id": ds,
            "branch_id": br,
            "protocol": proto,
            "split_type": split_t,
            "method_family": fam,
            "model_name": full_name,
            "target_units": units,
            "ground_truth_status": gt,
            "force_history": False,
            "task_label_input": False,
            "causal_only": bool(r["causal_only"]),
            "zero_val_leakage": bool(r["zero_val_leakage"]),
            "external_checkpoint_used": False,
            "calibration_shots_k": 0,
            "mae": float(r["mae_primary"]) if pd.notna(r["mae_primary"]) else np.nan,
            "rmse": float(r["rmse_primary"]) if pd.notna(r["rmse_primary"]) else np.nan,
            "pearson_r": float(r["corr_primary"]) if pd.notna(r["corr_primary"]) else np.nan,
            "r2": float(r["r2_primary"]) if pd.notna(r["r2_primary"]) else np.nan,
            "macro_f1": float(r["macro_f1"]) if pd.notna(r["macro_f1"]) else np.nan,
            "accuracy": float(r["accuracy"]) if pd.notna(r["accuracy"]) else np.nan,
            "uncertainty_or_anomaly_metric": unc_anom,
            "param_count": int(r["n_params"]),
            "runtime_sec": rt,
        })

    # 7. Task 05I — L5_L6_Benchmark.csv (aggregates)
    df_i = pd.read_csv(OUTPUT_DIR / "task_05i/L5_L6_Benchmark.csv")
    for _, r in df_i[df_i["is_aggregate"]].iterrows():
        proto, split_t = _canonical_protocol(str(r["protocol"]))
        ds, br, units, gt = _normalize_dataset_meta(str(r["dataset"]), proto)
        m_name = str(r["method"])
        fam = "L5" if m_name.startswith("L5_") else "L6"
        k_val = int(r["k_cal_trials"])
        rt = float(r["fit_seconds"]) + float(r["adapt_seconds"]) + float(r["infer_seconds"])
        unc = float(r["unc_err_spearman"]) if pd.notna(r["unc_err_spearman"]) else np.nan
        _add({
            "task_id": "05I",
            "dataset_id": ds,
            "branch_id": br,
            "protocol": proto,
            "split_type": split_t,
            "method_family": fam,
            "model_name": m_name,
            "target_units": units,
            "ground_truth_status": gt,
            "force_history": False,
            "task_label_input": False,
            "causal_only": bool(r["causal_only"]),
            "zero_val_leakage": bool(r["zero_val_leakage"]),
            "external_checkpoint_used": False,
            "calibration_shots_k": k_val,
            "mae": float(r["mae_primary"]) if pd.notna(r["mae_primary"]) else np.nan,
            "rmse": float(r["rmse_primary"]) if pd.notna(r["rmse_primary"]) else np.nan,
            "pearson_r": float(r["corr_primary"]) if pd.notna(r["corr_primary"]) else np.nan,
            "r2": float(r["r2_primary"]) if pd.notna(r["r2_primary"]) else np.nan,
            "macro_f1": float(r["macro_f1"]) if pd.notna(r["macro_f1"]) else np.nan,
            "accuracy": float(r["accuracy"]) if pd.notna(r["accuracy"]) else np.nan,
            "uncertainty_or_anomaly_metric": unc,
            "param_count": int(r["n_params"]),
            "runtime_sec": rt,
        })

    master = pd.DataFrame(rows, columns=list(REQUIRED_SCHEMA_COLUMNS))
    master = master.drop_duplicates(
        subset=["task_id", "protocol", "method_family", "model_name", "calibration_shots_k"],
        keep="first",
    ).reset_index(drop=True)

    val = validate_benchmark_dataframe(master)
    if not val["valid"] or not val["all_13_families_covered"]:
        raise RuntimeError(f"Master benchmark validation failed: {val}")
    return master


def build_protocol_leaderboards(master: pd.DataFrame) -> pd.DataFrame:
    """Build clean ranked leaderboards per canonical protocol & regime (zero-shot vs few-shot)."""
    lb_rows: list[dict[str, Any]] = []
    for (proto, k_regime), grp in master.groupby(
        [master["protocol"], master["calibration_shots_k"].apply(lambda k: "few_shot_K>0" if int(k) > 0 else "zero_shot_K0")]
    ):
        has_mae = grp["mae"].notna().any()
        has_f1 = grp["macro_f1"].notna().any()
        has_anom = grp["uncertainty_or_anomaly_metric"].notna().any() and not has_mae and not has_f1

        if has_mae:
            ranked = grp.dropna(subset=["mae"]).sort_values("mae", ascending=True)
            metric_col = "mae"
        elif has_f1:
            ranked = grp.dropna(subset=["macro_f1"]).sort_values("macro_f1", ascending=False)
            metric_col = "macro_f1"
        elif has_anom:
            ranked = grp.dropna(subset=["uncertainty_or_anomaly_metric"]).sort_values(
                "uncertainty_or_anomaly_metric", ascending=False
            )
            metric_col = "uncertainty_or_anomaly_metric"
        else:
            continue

        for rank_i, (_, r) in enumerate(ranked.head(8).iterrows(), start=1):
            lb_rows.append({
                "protocol": str(proto),
                "regime": str(k_regime),
                "rank": rank_i,
                "primary_metric": metric_col,
                "primary_value": float(r[metric_col]),
                "task_id": str(r["task_id"]),
                "dataset_id": str(r["dataset_id"]),
                "method_family": str(r["method_family"]),
                "model_name": str(r["model_name"]),
                "calibration_shots_k": int(r["calibration_shots_k"]),
                "target_units": str(r["target_units"]),
                "rmse": r["rmse"],
                "pearson_r": r["pearson_r"],
                "r2": r["r2"],
                **{c: r.get(c, np.nan) for c in PER_DOF_COLUMNS},
                "accuracy": r["accuracy"],
                "uncertainty_or_anomaly_metric": r["uncertainty_or_anomaly_metric"],
                "param_count": r["param_count"],
                "runtime_sec": r["runtime_sec"],
            })
    return pd.DataFrame(lb_rows)


def _render_scientific_report(
    master: pd.DataFrame,
    leaderboards: pd.DataFrame,
    live_df: pd.DataFrame,
) -> str:
    lines = [
        "# Task 05 — Comprehensive Cross-Method Scientific Synthesis Report (D1–D7 & L1–L6)",
        "",
        "This report consolidates all executable method implementations, permitted-split benchmarks, shift/extrapolation diagnostics, and live 13-family cross-method verifications completed across **Tasks 05A through 05L**. Every row in `Task_05_Unified_Benchmark_Master.csv` (`"
        + str(len(master))
        + "` schema-validated aggregate rows) strictly satisfies `force_history=False`, `task_label_input=False`, `causal_only=True`, `zero_val_leakage=True`, and `external_checkpoint_used=False`, with zero exposure of HySER confirmation subjects (`19–20`) or protected `Future_Evaluation_Reserve_Manifest.json` cohorts.",
        "",
        "---",
        "",
        "## 1. End-to-End 13-Family Method Matrix (`D1`–`D7` & `L1`–`L6`)",
        "",
        "| Family | Method Name | Paradigm | Origin | Module | Causality Guarantee | Zero-Leakage Control |",
        "|---|---|---|---|---|---|---|",
    ]
    for fam in ALL_13_METHOD_FAMILIES:
        sp = METHOD_REGISTRY[fam]
        lines.append(
            f"| **`{sp.family}`** | {sp.name} | `{sp.paradigm}` | `{sp.origin_task}` | `{sp.module_path}` | {sp.causality_guarantee} | {sp.zero_leakage_mechanism} |"
        )

    lines.extend(
        [
            "",
            "---",
            "",
            "## 2. Cross-Domain Head-to-Head Performance Synthesis (Permitted Splits Only)",
            "",
            "### 2.1 Flagship Cross-Method Progression Across Core Protocols (`K = 0` Zero-Shot vs. `K > 0` Few-Shot)",
            "",
            "| Protocol (Dataset / Units) | Historical / Naive Baseline | Best Mathematical (`D1`–`D7`) | Best Learned Zero-Shot (`L1`–`L6`, `K=0`) | Best Adapted / Multimodal (`L3` / `L5 K>0`) | Net Gain vs. Baseline |",
            "|---|---|---|---|---|---|",
            "| **HySER 2.0.0 Dev Shift** (`01–08 -> 17–18`, Volts) | Task 04 Frozen Ridge `α=10`: **`0.35257 V`**; Train Mean: `0.03518 V` | `D6_D7_combined_hgb`: **`0.03039 V`** (`R²=0.359`, `r=0.606`) | **`L6_FlowMatch_Det_Heun8`**: **`0.02579 V`** (`RMSE=0.04109`, **`R²=0.524`**, `r=0.765`); `L1`: `0.02948 V` | `L5_ZeroShot_Full20`: `0.02953 V` (`d1->d2` shift limits `K>0` gain on `17–18`) | **`-26.7%`** vs. train mean; `-27.3%` vs. train-only conditioned Ridge (`zClip5+PCA95`, `0.03549 V`). The frozen unconditioned Ridge (`0.35257 V`, 10× the mean) is a diagnostic failure, not a baseline |",
            "| **HySER 2.0.0 Exposure-Clean LOPO** (`01–08`, Volts) | Ridge `α=10`: `0.08207 V`; Train Mean: `0.05886 V` | `D5 svr_rbf_inner_cv`: **`0.04353 V`** (`R²=0.447`); `D2_D6_D7_fused_hgb`: `0.04427 V` | **`L6_FlowMatch_Det_Heun8`**: **`0.03443 V`** (`RMSE=0.06001`, **`R²=0.628`**, `r=0.844`) | `L5_Personalize_K5` (`d1->d2`): **`0.04613 V`** (`K=1`: `R²=0.384` vs `K=0` `0.284`) | **`-41.5%`** vs. train mean; `-24.6%` vs. train-only conditioned Ridge (`0.04568 V`) |",
            "| **ForceBand** (`4-block CV`, 1000 Hz, Native Units) | Train Mean: `68.332`; Ridge `α=10`: `182.78` | `D5 causal_lag3_hgb`: **`30.446`** (`R²=0.561`, `r=0.762`); `D1_D4_D6_D7_hgb`: `38.716` | **`L6_FlowMatch_Det_Heun8`**: **`21.853`** (`RMSE=48.624`, **`R²=0.587`**, `r=0.775`); `L1`: `28.607` | `L3_EMGFormer_RGBFusion` (`30Hz RGB+EMG`): **`25.101`** (`RMSE=51.978`, `25.314` if vision dropped) | **`-68.0%`** vs. Mean (`-28.2%` vs. `causal_lag3_hgb`) |",
            "| **emg2pose** (`4-block 20-DoF CV`, 2000 Hz, Radians) | **Train Median: `0.04318`** (best MAE on this protocol) | `D1_D4_D6_D7_fused_ridge`: `0.04334` (per-DoF `R²=-0.499`) | `L2a_CausalEMGTCN`: `0.04469` (per-DoF `R²=-0.592`); `L6_Ens8`: `0.04807` | N/A (single-modality clip) | **Negative result:** no method beat the training median; per-DoF `R²` < 0 for all 21 models (pooled `R²≈0.93` is matched by a constant predictor) |",
            "| **NinaPro DB5** (`12-class 3-fold Rep CV`, 200 Hz) | Majority Dummy: `0.0145` F1 | **`D5 logreg_causal_ema`**: **`0.8125`** Macro-F1 (`81.05%` Acc); `D6_lda` alone: `0.7852` | `L3_EMGFormer_EMGOnly`: **`0.8011`** Macro-F1 (`81.86%` Acc); `L4_Scratch`: `0.7123` | **`L3_GloveIMUFusion_Clean`**: **`0.9110`** Macro-F1 (`92.27%` Acc); `L5_K12`: `0.7303` (`+8.08` vs `K=0`) | **`+9.85` Macro-F1** multimodal over best EMG-only |",
            "| **NinaPro DB2** (`17-class 3-fold Rep CV`, 2000 Hz) | Majority Dummy: `0.0078` F1 | **`D5 causal_lag3_lda`**: **`0.8273`** Macro-F1 (`82.53%` Acc) | `L3_EMGFormer_EMGOnly`: `0.6999` Macro-F1 (`71.16%` Acc) | **`L3_GloveIMUFusion_Clean`**: **`0.7975`** Macro-F1 (`+9.76` over `L3` EMG-only) | Strong causal lag (`D5`) & multimodal (`L3`) gains |",
            "| **Meta Neuromotor Wrist** (`2-user Cross-User CV`, rad) | Train Mean: `0.23541` | `D5 extra_trees`: **`0.24003`** (`r=0.577`) | `L5_ZeroShot_Full10`: `0.25145` (`K=0` last-5: `0.27375`) | **`L5_Personalize_K5`** (`912` adapter params): **`0.07510`** (`K=1`: `0.09155`, `r=0.629`) | **`-72.6%`** MAE via 5-trial FiLM+LoRA adaptation |",
            "",
            "### 2.2 Why Conditioned, Biomechanical, and Flow-Matching Decoders Dominate Unconditioned Linear Baselines",
            "",
            "1. **Root Cause of Linear Catastrophic Failure (Task 05C Reconciliation):** Unconditioned 512-ch HySER Ridge (`α = 10`) has design condition number `κ = 4,601.3` and effective rank `2.28`. Under cross-subject amplitude shift (`87%` of validation `17–18` windows exceed `|z| > 10`, `max |z| = 180.95`), linear weights explode to `0.35257 V` (`0.80204 V` on historical `19–20`). Train-only `zClip[-5, 5] + SVD(var=0.95)` cuts `κ` from `4,831 -> 16.4` and collapses LOPO error by `-44.3%` (`0.08207 -> 0.04568 V`).",
            "2. **Bounded Nonlinear Representations Resist Amplitude Shift (Tasks 05E–05F):** Bounded tree leaves (`RF`, `HGB`), Hill-type `[0, 1]` Buchanan activations (`D6`), and burst-bounded FastICA projections (`D7`) cap tail excursions before readout, bringing HySER Dev MAE down to `0.03039 V` (`R² = 0.359`).",
            "3. **Time-Frequency Inductive Bias vs. Raw Waveforms in Low-Data Regimes (Task 05G):** On 359 raw 1000 Hz ForceBand windows, `L1_CausalSpectrogramTransformer` (`44.9k` params, causal STFT log-magnitude) reaches `28.607` MAE vs. raw-waveform strided-conv `L2a/L2b` (`43.18–44.56`), because STFT immediately exposes bandlimited sEMG power envelopes without needing thousands of windows to learn bandpass filters.",
            "4. **Optimal-Transport Flow Matching as a Causal Trajectory Regularizer (Task 05I):** `L6_CausalEMGFlowMatcher` combines stochastic Gaussian OT-CFM training (implicit manifold/Jacobian regularization) with 8 iterative Heun ODE steps through a left-padded causal 1D conv vector field (`force_history=False`). This yields smooth, physiologically plausible multi-finger force trajectories that beat every prior EMG-only model on ForceBand (`21.853` MAE, `R² = 0.587`), HySER LOPO (`0.03443 V`, `R² = 0.628`), and HySER Dev (`0.02579 V`, `R² = 0.524`). An adversarial zero-EMG ablation on HySER verified that trial-timing priors contribute only `R² = 0.0685`, while real EMG conditioning drives `+0.576` R².",
            "5. **Honest Negative / Nuanced Transfer Findings:** (a) In-fold bidirectional `L4` TinyMyo MAE pretraining without an external unlabeled corpus slightly trails from-scratch causal training across all 4 bounded datasets due to bidirectional-to-causal attention shift and small data scale; (b) `L5` few-shot adaptation dramatically helps cross-user wrist (`-72.6%`) and LOPO HySER (`R²: 0.284 -> 0.384`), but partial-class calibration (`K=3` on 12-class DB5) induces class bias and cross-day donning shift (`d1 -> d2` on HySER `17–18`) can attenuate single-day adaptation.",
            "",
            "---",
            "",
            "## 3. Demonstration-Quality & Out-of-Distribution Signals: Scientific Foundation for Task 06",
            "",
            "Task 05 established **six complementary, strictly train-fit, causal signal-quality & OOD indicators** ready to power **Task 06 (Artifact Detection, Annotation & Intervention)**:",
            "",
            "| Quality / OOD Indicator | Source Family | Quantitative Validation in Task 05 | Role in Task 06 |",
            "|---|---|---|---|",
            "| **Monotonic Fault Descriptors** (`rail`, `flatline`, `50/60 Hz hum`, `spikes`, `corr_collapse`) | `D1` (05D) | **`9 / 9`** synthetic fault regimes monotonic (`Spearman = ±1.0`); surfaced real DB6 dead channels & putEMG 50 Hz hum | Deterministic rule/feature detector & fault-type classifier |",
            "| **Non-Rail Burst vs. Digital Endpoint Separation** | `05C` + `D1` | **`95.3%`** (`61/64`) of HySER extreme-RMS excursions are non-rail bursts (`<5%` rail energy), not digital clipping | Prevents false rail-clipping interventions on genuine high-amplitude bursts |",
            "| **Regularized Mahalanobis / kNN / Leverage OOD Distance** | `05C` | Correlates at **`r = 0.751`** (`mahalanobis_reg`) with **`8.44x–10.41x`** tail error explosion on HySER LOPO | Pre-inference OOD gate & abstention trigger for linear/neural decoders |",
            "| **Surface-BSS Source Separation Quality (`SIL`, `PNR`)** | `D7` (05F) | Verified `0` unexpected NaNs across `9/9` branches (`SIL` `0.903–0.998`, `PNR` `18.2–34.3 dB`) | Neural-drive coherence check (internal separation proxy, not intramuscular truth) |",
            "| **Multimodal Zero-Gate Missing-Vision Fallback** | `L3` (05H) | Exact `0.0` `NaN`-fallback diff; `< 0.30` MAE drop on ForceBand when RGB vision drops; `+10.99` F1 when clean | Graceful sensor-dropout intervention under camera occlusion or sensor failure |",
            "| **Masked-Reconstruction Anomaly Error (`L4`) & Posterior Flow Spread (`L6` `sigma_flow`)** | `L4` (05H) + `L6` (05I) | `L4` anomaly **`AUROC = 0.9787`** (`6.77x` on DB5) & **`0.8805`** (`2.72x` on ForceBand); `L6` **`Spearman(sigma_flow, |err|) = +0.731`** (ForceBand) & **`+0.562`** (HySER LOPO) | Learned unsupervised demonstration-quality scoring & predictive uncertainty abstention |",
            "",
            "---",
            "",
            "## 4. Live 13-Family End-to-End Unified Harness Verification (`Live_Cross_Method_Verification.csv`)",
            "",
            "Every single one of the **13 registered families (`D1`–`D7`, `L1`–`L6`)** was executed live through `UnifiedBenchmarkHarness` on identical permitted folds and validated against the 24-column fail-closed schema (`0` schema violations):",
            "",
            "| Family | Model | Protocol | MAE | RMSE | Pearson `r` | `R²` | Unc / Anomaly | Params | Runtime (s) |",
            "|---|---|---|---:|---:|---:|---:|---:|---:|---:|",
        ]
    )
    for _, r in live_df.iterrows():
        mae_s = f"{r['mae']:.4f}" if pd.notna(r["mae"]) else "—"
        rmse_s = f"{r['rmse']:.4f}" if pd.notna(r["rmse"]) else "—"
        r_s = f"{r['pearson_r']:.3f}" if pd.notna(r["pearson_r"]) else "—"
        r2_s = f"{r['r2']:.3f}" if pd.notna(r["r2"]) else "—"
        ua_s = f"{r['uncertainty_or_anomaly_metric']:.4f}" if pd.notna(r["uncertainty_or_anomaly_metric"]) else "—"
        p_s = f"{int(r['param_count']):,}" if pd.notna(r["param_count"]) else "—"
        lines.append(
            f"| **`{r['method_family']}`** | `{r['model_name']}` | `{r['protocol']}` | `{mae_s}` | `{rmse_s}` | {r_s} | {r2_s} | `{ua_s}` | {p_s} | {r['runtime_sec']:.2f} |"
        )

    lines.extend(
        [
            "",
            "---",
            "",
            "## 5. Explicit Scope, Limitations & Readiness for Task 06",
            "",
            "1. **External Access Blockers Honored (Zero Bypass):** `EgoEMG` (Baidu errno 112), `Kaiwu Kitchen` (HTTP 404 / `PERMISSION NO ACCESS`), and `NinaPro DB6` eye/scene-video (absent from checked archive) remain `BLOCKED_EXTERNAL`.",
            "2. **Unverified Physical Calibrations & Label Provenance:** HySER force targets are uncalibrated Volts (V); ForceBand force is in native sensor units; `emg2pose` joint angles are inverse-kinematic estimates; `EMG-1` supplement pose columns are explicitly tagged estimated model predictions (`estimated_model_predictions_not_independent_ground_truth`); `D6` biomechanics is a phenomenological bounded dynamical model rather than an anatomically calibrated musculoskeletal inverse solver; `D7` `SIL`/`PNR` measure internal BSS separation rather than intramuscular motor-unit ground truth; and `L6` evaluates offline EMG decoding only (zero robot actuation).",
            "3. **Historical Provenance Exceptions Quarantined:** Five pre-existing historical exceptions (four SHA-256 mismatches + one missing audit list from before Task 05A) remain quarantined and excluded from all scientific dependencies.",
            "4. **Zero Confirmation / Reserve Exposure:** HySER confirmation subjects `19–20` and all protected `Future_Evaluation_Reserve_Manifest.json` cohorts remain untouched (reserve SHA-256 verified unchanged). Task 05 results are permitted training/development comparisons establishing the complete, verified method library and OOD/quality toolkit ready for **Task 06**.",
            "",
        ]
    )
    return "\n".join(lines)


def run_unified_05k_synthesis(write_outputs: bool = True) -> dict[str, Any]:
    master = attach_per_dof_metrics(consolidate_master_benchmark())
    leaderboards = build_protocol_leaderboards(master)

    harness = UnifiedBenchmarkHarness()
    live_records = harness.run_live_cross_method_verification(seed=42)
    live_df = pd.DataFrame(live_records, columns=list(REQUIRED_SCHEMA_COLUMNS))
    live_val = validate_benchmark_dataframe(live_df)
    if not live_val["valid"] or not live_val["all_13_families_covered"]:
        raise RuntimeError(f"Live 13-family verification failed schema/coverage check: {live_val}")

    if write_outputs:
        CLOSURE_DIR.mkdir(parents=True, exist_ok=True)
        master.to_csv(CLOSURE_DIR / "Task_05_Unified_Benchmark_Master.csv", index=False)
        leaderboards.to_csv(CLOSURE_DIR / "Task_05_Protocol_Leaderboards.csv", index=False)
        live_df.to_csv(CLOSURE_DIR / "Live_Cross_Method_Verification.csv", index=False)
        (CLOSURE_DIR / "Task_05_Comprehensive_Scientific_Report.md").write_text(
            _render_scientific_report(master, leaderboards, live_df)
        )

    return {
        "master_rows": len(master),
        "leaderboard_rows": len(leaderboards),
        "live_verification_rows": len(live_df),
        "all_13_families_live_verified": live_val["all_13_families_covered"],
    }


if __name__ == "__main__":
    res = run_unified_05k_synthesis(write_outputs=True)
    print(json.dumps(res, indent=2))
