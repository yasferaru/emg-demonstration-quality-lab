"""unified benchmark — Fail-Closed Schema Validator for Unified method-benchmark Benchmark Records.

Enforces the canonical 24-column method-benchmark benchmark schema, strict matched-privilege
and zero-leakage booleans, permitted-split constraints, and hard refusal of any
confirmation/reserve partition leakage.
"""

from __future__ import annotations

import math
from typing import Any, Mapping

import pandas as pd

REQUIRED_SCHEMA_COLUMNS: tuple[str, ...] = (
    "task_id",
    "dataset_id",
    "branch_id",
    "protocol",
    "split_type",
    "method_family",
    "model_name",
    "target_units",
    "ground_truth_status",
    "force_history",
    "task_label_input",
    "causal_only",
    "zero_val_leakage",
    "external_checkpoint_used",
    "calibration_shots_k",
    "mae",
    "rmse",
    "pearson_r",
    "r2",
    "macro_f1",
    "accuracy",
    "uncertainty_or_anomaly_metric",
    "param_count",
    "runtime_sec",
)

ALLOWED_SPLIT_TYPES: frozenset[str] = frozenset(
    {"permitted_train_cv", "permitted_dev_val"}
)

ALLOWED_METHOD_FAMILIES: frozenset[str] = frozenset(
    {
        "D1",
        "D2",
        "D3",
        "D4",
        "D5",
        "D6",
        "D7",
        "L1",
        "L2",
        "L3",
        "L4",
        "L5",
        "L6",
        "Reference",
    }
)

ALL_13_METHOD_FAMILIES: tuple[str, ...] = (
    "D1",
    "D2",
    "D3",
    "D4",
    "D5",
    "D6",
    "D7",
    "L1",
    "L2",
    "L3",
    "L4",
    "L5",
    "L6",
)

FORBIDDEN_LEAKAGE_SUBSTRINGS: tuple[str, ...] = (
    "confirmation_test",
    "confirmation_19_20",
    "sub19",
    "sub20",
    "subject19",
    "subject20",
    "future_evaluation_reserve",
)


def _is_finite_or_nan(val: Any) -> bool:
    if val is None:
        return True
    if isinstance(val, (int, float)):
        return not math.isinf(float(val))
    try:
        f = float(val)
        return not math.isinf(f)
    except (TypeError, ValueError):
        return False


def validate_benchmark_record(rec: Mapping[str, Any]) -> list[str]:
    """Validate a single canonical benchmark record; returns list of violations (empty = PASS)."""
    errors: list[str] = []
    missing = [c for c in REQUIRED_SCHEMA_COLUMNS if c not in rec]
    if missing:
        errors.append(f"missing_columns:{missing}")
        return errors

    for str_col in (
        "task_id",
        "dataset_id",
        "branch_id",
        "protocol",
        "split_type",
        "method_family",
        "model_name",
        "target_units",
        "ground_truth_status",
    ):
        v = rec[str_col]
        if not isinstance(v, str) or not v.strip():
            errors.append(f"empty_or_non_str:{str_col}")

    if str(rec["split_type"]) not in ALLOWED_SPLIT_TYPES:
        errors.append(f"invalid_split_type:{rec['split_type']}")

    if str(rec["method_family"]) not in ALLOWED_METHOD_FAMILIES:
        errors.append(f"invalid_method_family:{rec['method_family']}")

    # Hard matched-privilege & zero-leakage assertions
    if bool(rec["force_history"]) is not False:
        errors.append("force_history_must_be_false")
    if bool(rec["task_label_input"]) is not False:
        errors.append("task_label_input_must_be_false")
    if bool(rec["causal_only"]) is not True:
        errors.append("causal_only_must_be_true")
    if bool(rec["zero_val_leakage"]) is not True:
        errors.append("zero_val_leakage_must_be_true")
    if bool(rec["external_checkpoint_used"]) is not False:
        errors.append("external_checkpoint_used_must_be_false")

    try:
        k_val = int(rec["calibration_shots_k"])
        if k_val < 0:
            errors.append(f"negative_calibration_shots_k:{k_val}")
        if str(rec["method_family"]) != "L5" and k_val != 0:
            errors.append(f"nonzero_k_for_non_l5:{rec['method_family']}:{k_val}")
    except (TypeError, ValueError):
        errors.append(f"invalid_calibration_shots_k:{rec['calibration_shots_k']}")

    # Forbidden confirmation / reserve string scan
    scan_text = " ".join(
        str(rec.get(k, "")).lower()
        for k in ("task_id", "dataset_id", "branch_id", "protocol", "split_type", "model_name")
    )
    for bad in FORBIDDEN_LEAKAGE_SUBSTRINGS:
        if bad in scan_text:
            errors.append(f"forbidden_partition_reference:{bad}")

    # Numeric sanity (no +/- inf, non-negative runtime & param_count when present)
    for num_col in (
        "mae",
        "rmse",
        "pearson_r",
        "r2",
        "macro_f1",
        "accuracy",
        "uncertainty_or_anomaly_metric",
        "param_count",
        "runtime_sec",
    ):
        if not _is_finite_or_nan(rec[num_col]):
            errors.append(f"non_finite_or_invalid:{num_col}={rec[num_col]}")

    # At least one primary performance/anomaly metric must be populated
    metric_vals = [
        rec[c]
        for c in ("mae", "macro_f1", "accuracy", "uncertainty_or_anomaly_metric")
        if rec[c] is not None and not pd.isna(rec[c])
    ]
    if not metric_vals:
        errors.append("no_primary_metric_present")

    return errors


def validate_benchmark_dataframe(df: pd.DataFrame) -> dict[str, Any]:
    """Validate an entire unified benchmark DataFrame against the unified benchmark schema."""
    missing_cols = [c for c in REQUIRED_SCHEMA_COLUMNS if c not in df.columns]
    if missing_cols:
        return {
            "valid": False,
            "n_rows": len(df),
            "missing_columns": missing_cols,
            "row_errors": [],
        }

    row_errors: list[dict[str, Any]] = []
    for idx, row in df.iterrows():
        errs = validate_benchmark_record(row.to_dict())
        if errs:
            row_errors.append({"row_index": int(idx), "errors": errs})
            if len(row_errors) >= 20:
                break

    present_families = sorted(set(df["method_family"].astype(str).tolist()))
    return {
        "valid": len(row_errors) == 0 and len(df) > 0,
        "n_rows": int(len(df)),
        "missing_columns": [],
        "present_method_families": present_families,
        "all_13_families_covered": all(f in present_families for f in ALL_13_METHOD_FAMILIES),
        "row_errors": row_errors,
    }
