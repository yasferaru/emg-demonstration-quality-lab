"""Recompute every number quoted in README.md and docs/RESULTS.md from the committed tables.

For each claim: read the source table, select the row, format the value exactly
as it is written in the doc, and check that the doc contains that text. Also
checks that every number appearing in README.md is covered by a claim (or is a
listed non-result such as a port number). Writes docs/CLAIMS.md.

Usage: python scripts/check_claims.py          (exit code 1 on any mismatch)
"""
from __future__ import annotations

import re
import sys
from dataclasses import dataclass, field
from functools import lru_cache
from typing import Callable

import pandas as pd

from emgqlab.paths import REPO_ROOT

README = REPO_ROOT / "README.md"
TRIMODAL = REPO_ROOT / "reports" / "actionsense_trimodal.md"
GENERAL = REPO_ROOT / "reports" / "tactile_video_generalization.md"
RESULTS = REPO_ROOT / "docs" / "RESULTS.md"
CLAIMS_MD = REPO_ROOT / "docs" / "CLAIMS.md"

MASTER = "results/methods/Unified_Benchmark_Master.csv"
E2P = "results/methods/emg2pose_per_dof_metrics.csv"
COND = "results/shift/Conditioning_Shift_Benchmark.csv"
SHIFT = "results/shift/Shift_Diagnostics_Summary.csv"
CORR = "results/shift/HySER_Shift_Error_Correlation.csv"
RAIL = "results/shift/Rail_vs_Burst_Diagnostics.csv"
DET = "results/quality/Controlled_Artifact_Detection_Benchmark.csv"
NAT = "results/quality/Natural_Candidate_Anomaly_Audit.csv"
RC = "results/quality/Risk_Coverage_Curves.csv"
INT = "results/quality/Artifact_Detection_And_Intervention_Benchmark.csv"
FUS = "results/fusion/Modality_Ablations.csv"
CUR = "results/curation/Data_Selection_Benchmark.csv"
AS = "results/actionsense/"
GV = "results/generalization/"


@lru_cache(maxsize=None)
def _table(path: str) -> pd.DataFrame:
    return pd.read_csv(REPO_ROOT / path)


def cell(path: str, col: str, **flt) -> float:
    d = _table(path)
    for k, v in flt.items():
        d = d[d[k] == v]
    if len(d) != 1:
        raise ValueError(f"{path} {flt}: expected 1 row, got {len(d)}")
    return float(d[col].iloc[0])


def where(**flt) -> str:
    return ", ".join(f"{k}={v}" for k, v in flt.items())


# ------------------------------------------------------------------ formatters
def f(n: int) -> Callable[[float], str]:
    return lambda v: f"{v:.{n}f}".replace("-", "−")


def comma(n: int) -> Callable[[float], str]:
    return lambda v: f"{v:,.{n}f}"


def pct(n: int) -> Callable[[float], str]:  # value is a fraction
    return lambda v: f"{100 * v:.{n}f}%".replace("-", "−")


def pctv(n: int) -> Callable[[float], str]:  # value already in percent
    return lambda v: f"{v:.{n}f}%".replace("-", "−")


@dataclass
class Claim:
    shown: str               # text as written in the doc
    value: float
    fmt: Callable[[float], str]
    source: str
    row: str
    column: str
    docs: tuple = ("RESULTS",)
    errors: list = field(default_factory=list)


CLAIMS: list[Claim] = []
CHECKS: list[tuple[str, bool, str]] = []  # qualitative statements: (text, holds, how checked)


def C(shown, value, fmt, source, row, column, docs=("RESULTS",)):
    CLAIMS.append(Claim(shown, value, fmt, source, row, column, tuple(docs)))
    return value


def lower_pct(x: float, base: float) -> float:
    return 100 * (base - x) / base


def build() -> None:
    R, B = ("RESULTS",), ("README", "RESULTS")
    # ---------------------------------------------------------------- 1. shift
    dev = dict(protocol="dev_train_01_08_to_val_17_18", fold_or_group="all_val_17_18")
    C("4,601.3", cell(SHIFT, "train_cond_number", **dev), comma(1), SHIFT, where(**dev), "train_cond_number")
    C("2.28", cell(SHIFT, "train_effective_rank", **dev), f(2), SHIFT, where(**dev), "train_effective_rank")
    C("87.0%", cell(SHIFT, "window_rate_gt_10sd", **dev), pct(1), SHIFT, where(**dev), "window_rate_gt_10sd")
    C("180.95", cell(SHIFT, "abs_z_max", **dev), f(2), SHIFT, where(**dev), "abs_z_max")
    agg = lambda p, m: dict(protocol=p, method=m, is_aggregate=True)  # noqa: E731
    DEVP, LOPOP = "hyser_dev_01_08_to_17_18", "hyser_train_lopo_01_08"
    unc_dev = C("0.35257", cell(COND, "mae_primary", **agg(DEVP, "standard_ridge_alpha10")), f(5), COND, where(**agg(DEVP, "standard_ridge_alpha10")), "mae_primary", B)
    naive_dev = C("0.03500", cell(MASTER, "mae", protocol=DEVP, model_name="training_median__D2_mav_rms"), f(5), MASTER, "protocol=hyser_dev_01_08_to_17_18, model_name=training_median__D2_mav_rms", "mae", B)
    CHECKS.append(("unconditioned Ridge is about ten times the naive baseline on Dev", 9.5 <= unc_dev / naive_dev <= 10.5, f"ratio = {unc_dev / naive_dev:.2f}"))
    C("61", cell(RAIL, "non_rail_extreme_rms_burst_count", scope=_table(RAIL)["scope"].iloc[0]), f(0), RAIL, "row 0 (HySER val 17-18 raw scan)", "non_rail_extreme_rms_burst_count")
    C("64", cell(RAIL, "extreme_rms_gt_5x_median_count", scope=_table(RAIL)["scope"].iloc[0]), f(0), RAIL, "row 0", "extreme_rms_gt_5x_median_count")
    C("95.3%", 61 / 64, pct(1), RAIL, "row 0", "non_rail / extreme count")
    C("4,831.2", cell(COND, "train_cond_before", **agg(LOPOP, "zclip5_pca_var95_ridge_inner_cv")), comma(1), COND, where(**agg(LOPOP, "zclip5_pca_var95_ridge_inner_cv")), "train_cond_before")
    C("16.4", cell(COND, "train_cond_after", **agg(LOPOP, "zclip5_pca_var95_ridge_inner_cv")), f(1), COND, where(**agg(LOPOP, "zclip5_pca_var95_ridge_inner_cv")), "train_cond_after")
    C("0.08207", cell(COND, "mae_primary", **agg(LOPOP, "standard_ridge_alpha10")), f(5), COND, where(**agg(LOPOP, "standard_ridge_alpha10")), "mae_primary")
    cr_lopo = C("0.04568", cell(COND, "mae_primary", **agg(LOPOP, "zclip5_pca_var95_ridge_inner_cv")), f(5), COND, where(**agg(LOPOP, "zclip5_pca_var95_ridge_inner_cv")), "mae_primary")
    cr_dev = C("0.03549", cell(COND, "mae_primary", **agg(DEVP, "zclip5_pca_var95_ridge_inner_cv")), f(5), COND, where(**agg(DEVP, "zclip5_pca_var95_ridge_inner_cv")), "mae_primary", B)
    cm = lambda m: dict(distance_metric=m, protocol="train_only_lopo_01_08", fold_or_group="pooled_8_folds", model="ridge_alpha10_instructed")  # noqa: E731
    C("0.751", cell(CORR, "pearson_r", **cm("mahalanobis_reg")), f(3), CORR, where(**cm("mahalanobis_reg")), "pearson_r")
    C("8.44×", cell(CORR, "tail_error_explosion_ratio", **cm("mahalanobis_reg")), lambda v: f"{v:.2f}×", CORR, where(**cm("mahalanobis_reg")), "tail_error_explosion_ratio")
    C("10.41×", cell(CORR, "tail_error_explosion_ratio", **cm("knn_dist_ratio")), lambda v: f"{v:.2f}×", CORR, where(**cm("knn_dist_ratio")), "tail_error_explosion_ratio")

    # ---------------------------------------------------------------- 2. benchmark table
    def m(proto, model, col="mae", fmt=f(5), docs=R):
        return C(fmt(cell(MASTER, col, protocol=proto, model_name=model)), cell(MASTER, col, protocol=proto, model_name=model), fmt, MASTER, f"protocol={proto}, model_name={model}", col, docs)
    LOPO = "hyser_lopo_01_08"
    d_dev = m(DEVP, "D6_D7_combined_hgb")
    l6_dev = m(DEVP, "L6_FlowMatch_Det_Heun8")
    naive_lopo = m(LOPO, "training_median__D2_mav_rms")
    m(LOPO, "svr_rbf_inner_cv__D2_mav_rms")
    l6_lopo = m(LOPO, "L6_FlowMatch_Det_Heun8")
    FB = "forceband_4block_cv"
    naive_fb = m(FB, "training_median__D1_D2_D3_D4_raw_1000hz", fmt=f(3))
    m(FB, "causal_lag3_hist_gradient_boosting__D1_D2_D3_D4_raw_1000hz", fmt=f(3))
    l6_fb = m(FB, "L6_FlowMatch_Det_Heun8", fmt=f(3))
    EP = "emg2pose_4block_20dof_cv"
    m(EP, "training_median__D1_D2_D3_D4_raw_2000hz", docs=B)
    m(EP, "D1_D4_D6_D7_fused_ridge", docs=B)
    m(EP, "L2a_CausalEMGTCN")
    m("ninapro_db5_12class_rep_cv", "majority_dummy__D1_D2_D3_D4_raw_200hz_nyquist_guarded", "macro_f1", f(4))
    m("ninapro_db5_12class_rep_cv", "logreg_causal_ema__D1_D2_D3_D4_raw_200hz_nyquist_guarded", "macro_f1", f(4))
    m("ninapro_db5_12class_rep_cv", "L4_TinyMyo_Scratch", "macro_f1", f(4))
    m("ninapro_db2_17class_rep_cv", "majority_dummy__D1_D2_D3_D4_raw_2000hz", "macro_f1", f(4))
    m("ninapro_db2_17class_rep_cv", "causal_lag3_lda__D1_D2_D3_D4_raw_2000hz", "macro_f1", f(4))
    NM = "generic_neuromotor_wrist_2user_cv"
    naive_nm = m(NM, "05C_training_mean")
    m(NM, "05C_robust_clip_5iqr_ridge_alpha1000")
    m(NM, "L5_ZeroShot_Full10")
    k5 = m(NM, "L5_Personalize_K5")
    for name, x, base, docs in [("L6 vs naive, Dev", l6_dev, naive_dev, B), ("L6 vs naive, LOPO", l6_lopo, naive_lopo, R),
                                ("L6 vs naive, ForceBand", l6_fb, naive_fb, R), ("L6 vs conditioned Ridge, Dev", l6_dev, cr_dev, B),
                                ("L6 vs conditioned Ridge, LOPO", l6_lopo, cr_lopo, R), ("L5 K=5 vs naive, Neuromotor", k5, naive_nm, R)]:
        C(pctv(1)(lower_pct(x, base)), lower_pct(x, base), pctv(1), MASTER + " / " + COND, name, "100 × (baseline − x) / baseline", docs)
    # best zero-shot per family vs naive (the "none beat the baseline" statements)
    mm = _table(MASTER)
    for proto, naive in [(EP, "training_median__D1_D2_D3_D4_raw_2000hz"), (NM, "05C_training_mean")]:
        g = mm[(mm["protocol"] == proto) & (mm["calibration_shots_k"] == 0) & mm["mae"].notna()]
        best = g[~g["model_name"].str.contains("training_mean|training_median|reference", case=False)]["mae"].min()
        CHECKS.append((f"{proto}: no zero-shot model beats {naive}", best > g[g["model_name"] == naive]["mae"].iloc[0], f"best other MAE {best:.5f}"))
    CHECKS.append(("D6_D7_combined_hgb is the best zero-shot D model on HySER Dev", abs(d_dev - mm[(mm.protocol == DEVP) & mm.method_family.str.startswith("D") & (mm.calibration_shots_k == 0)].mae.min()) < 1e-12, "min over D families"))

    # emg2pose per-DoF
    e = _table(E2P)
    ea = e[e["fold"] == "AGGREGATE_MEAN_4_BLOCKS"]
    med = dict(fold="AGGREGATE_MEAN_4_BLOCKS", model_name="training_median__D1_D2_D3_D4_raw_2000hz")
    C("0.935", cell(E2P, "r2_pooled", **med), f(3), E2P, where(**med), "r2_pooled", B)
    C("−0.530", cell(E2P, "r2_per_dof_mean", **med), f(3), E2P, where(**med), "r2_per_dof_mean", B)
    nonref = ea[~ea["model_name"].str.startswith("training_")]
    C("−0.483", nonref["r2_per_dof_mean"].max(), f(3), E2P, "aggregate rows, excluding training_mean/median", "max r2_per_dof_mean", B)
    C("−0.002", ea["r2_delta_per_dof_mean"].max(), f(3), E2P, "aggregate rows, all models", "max r2_delta_per_dof_mean")
    C("21", len(ea), f(0), E2P, "aggregate rows", "row count", B)
    C("125", float(ea["n_eval"].iloc[0]), f(0), E2P, "aggregate rows", "n_eval")
    CHECKS.append(("per-DoF R² < 0 for all 21 emg2pose models", bool((ea["r2_per_dof_mean"] < 0).all()), "all aggregate rows"))
    C("0.07510", k5, f(5), MASTER, f"protocol={NM}, model_name=L5_Personalize_K5", "mae")

    # ---------------------------------------------------------------- 3. quality
    for ds, proto, n_show, k_show, au in [("NinaPro DB5", "ninapro_db5_12class_3rep_cv", "706", "353", "0.964"),
                                          ("ForceBand", "forceband_4block_cv", "359", "179", "0.868"),
                                          ("HySER 2.0.0", "hyser_lopo_01_08", "1980", "992", "0.824"),
                                          ("HySER 2.0.0", "hyser_dev_01_08_to_17_18", "990", "495", "0.715"),
                                          ("EMG-1 8ch-mocap", "emg1_8ch_imu_multimodal_fault", "33", "16", "1.000"),
                                          ("putEMG", "putemg_576p_rgb_multimodal_fault", "9", "5", "1.000")]:
        q = dict(protocol=proto, artifact_slice="all_5_combined", severity_tier="all_severities", detector="Ensemble_QualityScorer")
        docs = B if ds in ("NinaPro DB5", "ForceBand", "HySER 2.0.0") and proto != "hyser_lopo_01_08" else R
        C(au, cell(DET, "auroc", **q), f(3), DET, where(**q), "auroc", docs)
        C(n_show, cell(DET, "n_windows", **q), f(0), DET, where(**q), "n_windows")
        C(k_show, cell(DET, "n_corrupted", **q), f(0), DET, where(**q), "n_corrupted")
    for rec, show in [("putemg_p03_block3_unmodified", "0.0%"), ("emg1_3ch_ego_right_second_half", "2.0%"),
                      ("generic_neuromotor_wrist_unmodified", "5.0%"), ("ninapro_db5_reps5_6_unmodified", "5.5%"),
                      ("forceband_block3_unmodified", "28.1%"), ("hyser_dev_17_18_unmodified", "77.6%")]:
        C(show, cell(NAT, "candidate_flag_rate_any", recording_id=rec), pct(1), NAT, f"recording_id={rec}", "candidate_flag_rate_any")
    rcq = lambda p, s: cell(RC, "aurc", protocol=p, scorer=s, target_coverage=1.0)  # noqa: E731
    for p, s, show, fm, docs in [("forceband_4block_cv", "Ensemble_QualityScorer_Unrepaired", "32.92", f(2), B),
                                 ("forceband_4block_cv", "Random_Abstention_Baseline", "37.98", f(2), B),
                                 ("ninapro_db5_12class_3rep_cv", "Ensemble_QualityScorer_Unrepaired", "0.2556", f(4), B),
                                 ("ninapro_db5_12class_3rep_cv", "Random_Abstention_Baseline", "0.3463", f(4), B),
                                 ("hyser_dev_01_08_to_17_18", "Ensemble_QualityScorer_Unrepaired", "0.0160", f(4), R),
                                 ("hyser_dev_01_08_to_17_18", "Random_Abstention_Baseline", "0.0172", f(4), R),
                                 ("hyser_dev_01_08_to_17_18", "L6_FlowUncertainty_Unrepaired", "0.0135", f(4), R)]:
        C(show, rcq(p, s), fm, RC, f"protocol={p}, scorer={s} (any coverage row)", "aurc", docs)
    for p, cond, show in [("ninapro_db5_12class_3rep_cv", "Intervention_A_CausalNotchBP", "21.5%"),
                          ("hyser_lopo_01_08", "Intervention_B_SpatialChannelRepair", "60.9%"),
                          ("hyser_dev_01_08_to_17_18", "Intervention_B_SpatialChannelRepair", "−80.2%"),
                          ("forceband_4block_cv", "Intervention_B_SpatialChannelRepair", "−2.3%")]:
        C(show, cell(INT, "degradation_recovered_pct", protocol=p, condition=cond), pctv(1), INT, f"protocol={p}, condition={cond}", "degradation_recovered_pct")

    # ---------------------------------------------------------------- 4. fusion
    def fu(ds, cfg, cond, col, fm, docs=R):
        v = cell(FUS, col, dataset_id=ds, modality_config=cfg, stress_condition=cond)
        return C(fm(v), v, fm, FUS, f"dataset_id={ds}, modality_config={cfg}, stress_condition={cond}", col, docs)
    fu("ForceBand", "Aux_Only_RGB", "clean", "mae", f(2), B)
    fu("ForceBand", "EMG_Only", "clean", "mae", f(2), B)
    fu("ForceBand", "L3_GatedResidual_EMG+RGB", "clean", "mae", f(2), B)
    for ds, aux in [("NinaPro DB5", "EMG+Glove+IMU"), ("NinaPro DB2", "EMG+Glove+IMU")]:
        fu(ds, f"Early_Concat_{aux}", "clean", "macro_f1", f(4), B if ds == "NinaPro DB5" else R)
        fu(ds, f"Early_Concat_{aux}", "aux_dropout_nan_fallback", "macro_f1", f(4), B if ds == "NinaPro DB5" else R)
        fu(ds, f"L3_GatedResidual_{aux}", "aux_dropout_nan_fallback", "macro_f1", f(4), B if ds == "NinaPro DB5" else R)
        fu(ds, "EMG_Only", "clean", "macro_f1", f(4))
    fu("ForceBand", "Early_Concat_EMG+RGB", "clean", "mae", f(2))
    fu("ForceBand", "Early_Concat_EMG+RGB", "aux_dropout_nan_fallback", "mae", f(2))
    fu("ForceBand", "L3_GatedResidual_EMG+RGB", "aux_dropout_nan_fallback", "mae", f(2))

    # ---------------------------------------------------------------- 5. curation
    def cu(proto, regime, b, strat, col, fm, docs=R):
        v = cell(CUR, col, protocol=proto, pool_regime=regime, budget_fraction=b, strategy=strat)
        return C(fm(v), v, fm, CUR, f"protocol={proto}, pool_regime={regime}, budget={b}, strategy={strat}", col, docs)
    FBc, DB5c, CORR40 = "forceband_4block_cv", "ninapro_db5_12class_3rep_cv", "corrupted_pool_40pct"
    q = cu(FBc, CORR40, 0.5, "Quality_TopK", "mae", f(2), B)
    rnd = cu(FBc, CORR40, 0.5, "Random_Uniform", "mae", f(2), B)
    qd = cu(FBc, CORR40, 0.5, "Quality_Plus_Diversity", "mae", f(2))
    C(pctv(1)(lower_pct(q, rnd)), lower_pct(q, rnd), pctv(1), CUR, "ForceBand, corrupted pool, 50%: Quality_TopK vs Random", "100 × (random − x) / random", B)
    C(pctv(1)(lower_pct(qd, rnd)), lower_pct(qd, rnd), pctv(1), CUR, "ForceBand, corrupted pool, 50%: Quality_Plus_Diversity vs Random", "100 × (random − x) / random")
    a = cu(DB5c, CORR40, 0.5, "Quality_Plus_Diversity", "macro_f1", f(4))
    b = cu(DB5c, CORR40, 0.5, "Random_Uniform", "macro_f1", f(4))
    C(f"+{a - b:.3f}", a - b, lambda v: f"+{v:.3f}", CUR, "DB5, corrupted pool, 50%: Q+D − Random", "macro_f1 difference")
    cu(DB5c, "clean_pool", 0.1, "Quality_TopK", "group_coverage_frac", pct(0), B)
    cu(DB5c, "clean_pool", 0.1, "L4_MaskedRecon_TopK", "group_coverage_frac", pct(0))
    cu(DB5c, "clean_pool", 0.1, "Quality_Plus_Diversity", "group_coverage_frac", pct(0), B)
    cu(DB5c, "clean_pool", 0.25, "Random_Uniform", "macro_f1", f(4), B)
    cu(DB5c, "clean_pool", 0.25, "Quality_Plus_Diversity", "macro_f1", f(4), B)
    c = _table(CUR)
    fb = c[(c.protocol == FBc) & (c.pool_regime == "clean_pool")].pivot(index="budget_fraction", columns="strategy", values="mae")
    ok = all(fb.loc[x, "Random_Uniform"] < min(fb.loc[x, "Quality_TopK"], fb.loc[x, "Quality_Plus_Diversity"]) for x in (0.1, 0.25, 0.5))
    CHECKS.append(("ForceBand clean pool: random beats quality-only and quality+diversity at 10/25/50% budgets", ok, "pivot of mae"))


def build_trimodal() -> None:
    """Numbers in reports/actionsense_trimodal.md (and the README's ActionSense finding)."""
    T, BT = ("TRIMODAL",), ("README", "TRIMODAL")
    el = _table(AS + "eligible_files.csv")
    inc = el[el["included"]]
    C("5", inc["subject"].nunique(), f(0), AS + "eligible_files.csv", "included == True", "distinct subject", T)
    C("8", len(inc), f(0), AS + "eligible_files.csv", "included == True", "row count", T)
    C("22", float(el.loc[el.subject == "S01", "covered_activity_s"].iloc[0]), f(0), AS + "eligible_files.csv", "subject=S01", "covered_activity_s", T)
    sa = _table(AS + "sync_audit.csv")
    for shown, v, col in [("157.1", sa.emg_right_rate_hz.min(), "min emg_right_rate_hz"), ("162.7", sa.emg_right_rate_hz.max(), "max emg_right_rate_hz"),
                          ("5.86", sa.tactile_rate_hz.min(), "min tactile_rate_hz"), ("6.15", sa.tactile_rate_hz.max(), "max tactile_rate_hz"),
                          ("60.0", sa.xsens_rate_hz.min(), "min xsens_rate_hz")]:
        C(shown, v, f(len(shown.split(".")[1])), AS + "sync_audit.csv", "all rows", col, T)
    C("437", sa.emg_minus_tactile_ms_mad.min(), f(0), AS + "sync_audit.csv", "all rows", "min emg_minus_tactile_ms_mad", T)
    C("941", sa.emg_minus_tactile_ms_mad.max(), f(0), AS + "sync_audit.csv", "all rows", "max emg_minus_tactile_ms_mad", T)
    CHECKS.append(("no recording flagged for abnormal lag/jitter", not sa.flag_abnormal_lag_or_jitter.any(), "sync_audit.csv"))
    ev = _table(AS + "sync_events.csv")
    lag = ev.emg_minus_tactile_ms.dropna()
    C("442", len(ev), f(0), AS + "sync_events.csv", "all rows", "row count", T)
    C("253", len(lag), f(0), AS + "sync_events.csv", "emg_minus_tactile_ms not null", "count", T)
    C("251", ev.motion_minus_tactile_ms.notna().sum(), f(0), AS + "sync_events.csv", "motion_minus_tactile_ms not null", "count", T)
    C("−27", lag.median(), f(0), AS + "sync_events.csv", "all rows", "median emg_minus_tactile_ms", T)
    C("−502", lag.quantile(0.25), f(0), AS + "sync_events.csv", "all rows", "25th pct emg_minus_tactile_ms", T)
    C("348", lag.quantile(0.75), f(0), AS + "sync_events.csv", "all rows", "75th pct emg_minus_tactile_ms", T)

    tb = _table(AS + "tactile_artifact_benchmark.csv")
    tm = tb[(tb.heldout_subject == "MEAN_LOSO") & (tb.hand == "right")]
    for det, au, ms in [("QualityScorer_EMG_only", "0.501", "1.124"), ("Tactile_Integrity", "0.896", "0.105"), ("QualityScorer_EMG+Tactile", "0.875", "1.269")]:
        d = tm[tm.detector == det]
        C(au, d.auroc.mean(), f(3), AS + "tactile_artifact_benchmark.csv", f"MEAN_LOSO, right, detector={det}", "mean auroc over 15 cells", T)
        C(ms, d.ms_per_window.mean(), f(3), AS + "tactile_artifact_benchmark.csv", f"MEAN_LOSO, right, detector={det}", "mean ms_per_window", T)
    ti = tm[tm.detector == "Tactile_Integrity"].set_index(["artifact", "severity"]).auroc
    C("1.000", ti.loc["dead_line"].min(), f(3), AS + "tactile_artifact_benchmark.csv", "Tactile_Integrity, dead_line", "min auroc over severities", T)
    for shown, v, col in [("0.986", ti.loc["stuck_saturated"].min(), "stuck_saturated min"), ("0.990", ti.loc["stuck_saturated"].max(), "stuck_saturated max"),
                          ("0.928", ti.loc["baseline_drift"].min(), "baseline_drift min"), ("0.983", ti.loc["baseline_drift"].max(), "baseline_drift max"),
                          ("0.540", ti.loc[("crosstalk", "mild")], "crosstalk mild"), ("0.613", ti.loc[("crosstalk", "moderate")], "crosstalk moderate"),
                          ("0.705", ti.loc[("crosstalk", "severe")], "crosstalk severe")]:
        C(shown, v, f(3), AS + "tactile_artifact_benchmark.csv", "Tactile_Integrity, MEAN_LOSO", col, T)
    na = _table(AS + "tactile_natural_audit.csv")
    C("1.8%", na.flag_rate.min(), pct(1), AS + "tactile_natural_audit.csv", "all rows", "min flag_rate", T)
    C("16.0%", na.flag_rate.max(), pct(1), AS + "tactile_natural_audit.csv", "all rows", "max flag_rate", T)

    et = _table(AS + "emg_to_touch.csv")
    folds = et[(et.heldout_subject != "MEAN_LOSO") & et.contact_rate.notna()]
    C("3.8%", folds.groupby("heldout_subject").contact_rate.first().min(), pct(1), AS + "emg_to_touch.csv", "per held-out subject", "min contact_rate", T)
    C("33.3%", folds.groupby("heldout_subject").contact_rate.first().max(), pct(1), AS + "emg_to_touch.csv", "per held-out subject", "max contact_rate", T)
    em = et[et.heldout_subject == "MEAN_LOSO"].set_index("model")
    for model, au, mae, docs in [("Naive_train_mean", "0.500", "0.487", BT), ("D5_ridge_logistic_MotionOnly", "0.773", "0.491", BT),
                                 ("D5_ridge_logistic_EMG", "0.886", "0.422", BT), ("L2_CausalTCN_EMG", "0.873", "0.457", T),
                                 ("L3_GatedFusion_EMG+Motion", "0.901", "0.376", BT)]:
        C(au, em.loc[model, "contact_auroc"], f(3), AS + "emg_to_touch.csv", f"MEAN_LOSO, model={model}", "contact_auroc", docs)
        C(mae, em.loc[model, "pressure_mae_log1p"], f(3), AS + "emg_to_touch.csv", f"MEAN_LOSO, model={model}", "pressure_mae_log1p", T)
    pv = folds.pivot_table(index="heldout_subject", columns="model", values="contact_auroc")
    CHECKS.append(("EMG (D5) beats hand motion for contact AUROC in every held-out subject",
                   bool((pv["D5_ridge_logistic_EMG"] > pv["D5_ridge_logistic_MotionOnly"]).all()), "emg_to_touch.csv per fold"))
    lc = _table(AS + "emg_lead_curve.csv")
    lm = lc[lc.heldout_subject == "MEAN_LOSO"].set_index(["features", "lead_ms"]).contact_auroc
    C("0.863", lm.loc[("EMG", 1500)], f(3), AS + "emg_lead_curve.csv", "MEAN_LOSO, EMG, lead 1500 ms", "contact_auroc", T)
    C("0.936", lm.loc[("TactileNow_reference", 1500)], f(3), AS + "emg_lead_curve.csv", "MEAN_LOSO, TactileNow_reference, lead 1500 ms", "contact_auroc", BT)
    cl = _table(AS + "contact_lead_events.csv")
    v = cl.EMG_lead_ms.dropna()
    C("154", len(v), f(0), AS + "contact_lead_events.csv", "EMG_lead_ms not null", "count", T)
    C("520", v.median(), f(0), AS + "contact_lead_events.csv", "all rows", "median EMG_lead_ms", T)
    C("200", v.quantile(0.25), f(0), AS + "contact_lead_events.csv", "all rows", "25th pct EMG_lead_ms", T)
    C("1600", v.quantile(0.75), f(0), AS + "contact_lead_events.csv", "all rows", "75th pct EMG_lead_ms", T)
    C("93", cl.MotionOnly_lead_ms.notna().sum(), f(0), AS + "contact_lead_events.csv", "MotionOnly_lead_ms not null", "count", T)

    from sklearn.metrics import roc_auc_score
    cu = _table(AS + "curation.csv")
    cm = cu[cu.heldout_subject == "MEAN_LOSO"].set_index(["pool_regime", "budget_fraction", "strategy"])
    eq = _table(AS + "episode_quality.csv")
    eqc = eq[eq.pool_regime != "clean_pool"]
    C("0.976", roc_auc_score(eqc.injected_corruption, -eqc.episode_quality), f(3), AS + "episode_quality.csv",
      "corrupted pool, all folds", "AUROC(injected_corruption, -episode_quality)", T)
    n_cls = 17
    C("0.059", 1 / n_cls, f(3), AS + "curation.csv", "17 shared activities (eligible files)", "1 / n_classes", T)
    for key, col, shown, fm in [(("corrupted_pool_40pct", 0.1, "Quality_TopK"), "clean_share", "99%", pct(0)),
                                (("corrupted_pool_40pct", 0.1, "Random_Uniform"), "clean_share", "61%", pct(0)),
                                (("clean_pool", 1.0, "Random_Uniform"), "macro_f1", "0.201", f(3)),
                                (("corrupted_pool_40pct", 1.0, "Random_Uniform"), "macro_f1", "0.206", f(3)),
                                (("clean_pool", 0.1, "Random_Uniform"), "macro_f1", "0.086", f(3)),
                                (("clean_pool", 0.1, "Quality_Plus_Diversity"), "macro_f1", "0.051", f(3)),
                                (("clean_pool", 0.1, "Quality_Plus_Diversity"), "class_coverage", "39%", pct(0)),
                                (("clean_pool", 0.1, "Random_Uniform"), "class_coverage", "58%", pct(0))]:
        C(shown, cm.loc[key, col], fm, AS + "curation.csv", f"MEAN_LOSO, {key}", col, T)



def build_generalization() -> None:
    """Numbers in reports/tactile_video_generalization.md (and the README finding)."""
    G, BG = ("GENERAL",), ("README", "GENERAL")
    av = _table(GV + "modality_availability.csv").set_index("dataset")
    for ds, ep, cr in [("ActionSense", "299", "19.3%"), ("OpenTouch", "2,958", "31.0%"), ("EgoTouch", "308", "40.1%")]:
        C(ep, av.loc[ds, "episodes"], comma(0), GV + "modality_availability.csv", f"dataset={ds}", "episodes", G)
        C(cr, av.loc[ds, "contact_frame_rate"], pct(1), GV + "modality_availability.csv", f"dataset={ds}", "contact_frame_rate", G)
    reg = _table(GV + "canonical_region_activity.csv").set_index(["dataset", "region"]).share_of_contact_frames_active
    for ds, r, shown in [("OpenTouch", "thumb", "91.2%"), ("OpenTouch", "index", "88.9%"), ("OpenTouch", "little", "2.6%"), ("EgoTouch", "palm", "94.2%")]:
        C(shown, reg.loc[(ds, r)], pct(1), GV + "canonical_region_activity.csv", f"dataset={ds}, region={r}", "share_of_contact_frames_active", G)
    cv = _table(GV + "contact_rule_validation.csv")
    C("0.414", cv.loc[cv.dataset == "OpenTouch", "f1_vs_annotation"].iloc[0], f(3), GV + "contact_rule_validation.csv", "dataset=OpenTouch", "f1_vs_annotation", G)

    cg = _table(GV + "crossglove_tactile_auroc.csv")
    per = cg.groupby(["mode", "train_glove", "test_glove"]).auroc.mean().reset_index()
    for mode, mean_s, lo_s, hi_s, docs in [("in_glove", "0.840", "0.784", "0.927", BG), ("zero_shot", "0.491", "0.259", "0.734", BG),
                                           ("rescaled_40", "0.489", "0.361", "0.566", G), ("retrained_40_target_only", "0.755", "0.689", "0.881", BG)]:
        v = per[per["mode"] == mode].auroc
        src = GV + "crossglove_tactile_auroc.csv"
        C(mean_s, v.mean(), f(3), src, f"mode={mode}, per direction mean over faults x severities", "mean over directions", docs)
        C(lo_s, v.min(), f(3), src, f"mode={mode}", "min over directions", G)
        C(hi_s, v.max(), f(3), src, f"mode={mode}", "max over directions", G)
    ig = cg[cg["mode"] == "in_glove"].groupby(["test_glove", "artifact"]).auroc.mean()
    for (g, a), shown in [(("ActionSense", "dead_line"), "1.000"), (("OpenTouch", "dead_cluster"), "0.566"), (("OpenTouch", "stuck_saturated"), "0.418")]:
        C(shown, ig.loc[(g, a)], f(3), GV + "crossglove_tactile_auroc.csv", f"in_glove, glove={g}, artifact={a}", "mean auroc over severities", G)
    C("300", cg.n_windows.max(), f(0), GV + "crossglove_tactile_auroc.csv", "all rows", "max n_windows", G)

    ss = _table(GV + "sync_summary.csv").set_index(["dataset", "lag"])
    for ds, lag, vals, docs in [("ActionSense", "pose_minus_tactile_ms", ("−318", "−472", "−158"), G),
                                ("OpenTouch", "video_minus_tactile_ms", ("+67", "33", "100"), G), ("OpenTouch", "pose_minus_tactile_ms", ("+133", "100", "167"), G),
                                ("EgoTouch", "video_minus_tactile_ms", ("+267", "217", "267"), G), ("EgoTouch", "pose_minus_tactile_ms", ("+367", "367", "400"), G)]:
        r = ss.loc[(ds, lag)]
        sgn = (lambda v: (f"+{v:.0f}" if v > 0 else f"{v:.0f}".replace("-", "−"))) if vals[0][0] in "+−" else f(0)
        C(vals[0], r.median_ms, sgn, GV + "sync_summary.csv", f"dataset={ds}, lag={lag}", "median_ms", docs)
        C(vals[1], r.ci95_low_ms, f(0), GV + "sync_summary.csv", f"dataset={ds}, lag={lag}", "ci95_low_ms", G)
        C(vals[2], r.ci95_high_ms, f(0), GV + "sync_summary.csv", f"dataset={ds}, lag={lag}", "ci95_high_ms", G)
    se = _table(GV + "sync_events.csv")
    for ds, nflag, nev in [("ActionSense", "0", "833"), ("OpenTouch", "31", "2,918"), ("EgoTouch", "339", "2,107")]:
        g = se[se.dataset == ds]
        C(nflag, g.flag_abnormal_lag.sum(), f(0), GV + "sync_events.csv", f"dataset={ds}", "sum flag_abnormal_lag", G)
        C(nev, len(g), comma(0), GV + "sync_events.csv", f"dataset={ds}", "row count", G)

    vt = _table(GV + "video_vs_touch.csv")
    vm = vt[vt.fold == "MEAN_OVER_FOLDS"].set_index(["dataset", "model", "slice", "metric"]).value
    models = ("VideoPose_only", "TactileHistory_only", "VideoPose+TactileHistory")
    table = {"OpenTouch": {"all": ("0.793", "0.854", "0.924"), "static_low_motion": ("0.749", "0.855", "0.921"),
                           "occluded_or_hand_not_detected": ("0.761", "0.877", "0.938"), "light_vs_firm_same_object": ("0.612", "0.712", "0.724"),
                           "mae": ("0.533", "0.484", "0.335"), "naive_mae": "0.726"},
             "EgoTouch": {"all": ("0.740", "0.918", "0.930"), "static_low_motion": ("0.630", "0.914", "0.924"),
                          "occluded_or_hand_not_detected": ("0.713", "0.945", "0.954"), "light_vs_firm_same_object": ("0.519", "0.516", "0.560"),
                          "mae": ("0.558", "0.317", "0.300"), "naive_mae": "0.689"}}
    for ds, rows in table.items():
        for sl, vals in rows.items():
            if sl == "naive_mae":
                C(vals, vm.loc[(ds, "Naive_prior", "all", "log_pressure_mae")], f(3), GV + "video_vs_touch.csv", f"{ds}, Naive_prior, all", "log_pressure_mae", G)
                continue
            for m, shown in zip(models, vals):
                key = (ds, m, "all", "log_pressure_mae") if sl == "mae" else (ds, m, sl, "pressure_rank_auroc" if sl.startswith("light") else "contact_auroc")
                docs = G
                C(shown, vm.loc[key], f(3), GV + "video_vs_touch.csv", f"MEAN_OVER_FOLDS, {key}", "value", docs)

    fu = _table(GV + "missing_emg_fusion.csv")
    def fv(ds, model, emg, held):
        r = fu[(fu.eval_dataset == ds) & (fu.model == model) & (fu.heldout == held) & ((fu.emg == emg) if emg else True)]
        return float(r.contact_auroc_t_plus_500ms.iloc[0])
    for shown, args, docs in [("0.945", ("ActionSense", "EarlyConcat_TCN", "present", "MEAN_LOSO"), G), ("0.933", ("ActionSense", "L3_GatedFusion", "present", "MEAN_LOSO"), G),
                              ("0.935", ("ActionSense", "EarlyConcat_TCN", "removed (simulated)", "MEAN_LOSO"), G), ("0.958", ("ActionSense", "L3_GatedFusion", "removed (simulated)", "MEAN_LOSO"), G),
                              ("0.865", ("ActionSense", "Persistence (contact now)", None, "MEAN_LOSO"), G),
                              ("0.740", ("OpenTouch", "EarlyConcat_TCN", "absent (no sensor)", "all (zero-shot dataset)"), G),
                              ("0.819", ("OpenTouch", "L3_GatedFusion", "absent (no sensor)", "all (zero-shot dataset)"), G),
                              ("0.756", ("OpenTouch", "Persistence (contact now)", None, "all"), G),
                              ("0.896", ("EgoTouch", "EarlyConcat_TCN", "absent (no sensor)", "test_seen"), G),
                              ("0.848", ("EgoTouch", "L3_GatedFusion", "absent (no sensor)", "test_seen"), G),
                              ("0.828", ("EgoTouch", "Persistence (contact now)", None, "test_seen"), G)]:
        C(shown, fv(*args), f(3), GV + "missing_emg_fusion.csv", ", ".join(str(a) for a in args), "contact_auroc_t_plus_500ms", docs)

    from sklearn.metrics import roc_auc_score
    eq = _table(GV + "episode_quality.csv"); eq = eq[eq.regime != "clean_pool"]
    for ds, shown in [("ActionSense", "1.000"), ("OpenTouch", "0.994"), ("EgoTouch", "0.875")]:
        g = eq[eq.dataset == ds]
        C(shown, roc_auc_score(g.injected_fault != "none", -g.episode_quality), f(3), GV + "episode_quality.csv", f"corrupted pool, dataset={ds}", "AUROC(fault, -episode_quality)", G)
    g = eq[eq.dataset == "OpenTouch"]
    C("0.610", roc_auc_score(g.injected_fault != "none", -g.tactile_quality.fillna(1)), f(3), GV + "episode_quality.csv", "corrupted pool, OpenTouch", "AUROC(fault, -tactile_quality)", G)
    cu = _table(GV + "curation.csv").set_index(["regime", "scenario", "test_dataset", "budget_fraction", "strategy"]).contact_auroc
    for key, shown in [(("clean_pool", "heldout_ActionSense", "ActionSense", 1.0, "Random_Uniform"), "0.293"),
                       (("clean_pool", "mix_all", "OpenTouch", 1.0, "Random_Uniform"), "0.781"),
                       (("corrupted_pool_40pct", "mix_all", "OpenTouch", 1.0, "Random_Uniform"), "0.785")]:
        C(shown, cu.loc[key], f(3), GV + "curation.csv", str(key), "contact_auroc", G)


def retag_for_three_findings() -> None:
    """2026-12-01: the README was cut back to three findings (cross-glove recalibration, video missing grip force,
    quality + diversity curation). Numbers that left the README stay checked in RESULTS / the reports; the new
    finding-2 numbers are now also checked in the README."""
    moved = {"0.03549", "26.3%", "27.3%", "0.964", "0.868", "0.715", "32.92", "37.98", "0.2556", "0.3463", "34.72",
             "0.9374", "0.1854", "0.8049", "0.500", "0.773", "0.886", "0.901", "0.936"}
    added = {"0.612", "0.519", "0.749", "0.630", "0.855", "0.914"}
    for c in CLAIMS:
        if "README" in c.docs and c.shown in moved:
            c.docs = tuple("RESULTS" if d == "README" else d for d in c.docs)
            c.docs = tuple(dict.fromkeys(c.docs))
        elif c.shown in added and c.source.endswith("video_vs_touch.csv") and "README" not in c.docs:
            c.docs = c.docs + ("README",)


# Numbers in README.md that are not results (ports, versions, counts of things in the repo).
README_NON_RESULTS = {
    "8059", "3.11", "60",                       # port, Python version, "60 seconds"
    "10", "25", "40", "50",                      # budgets / corruption share (experiment settings)
    "2", "8", "19", "20", "21",                  # subject ids/counts, joint count, model count
    "174", "11", "15",                           # test counts: verified by scripts/run_tests.sh, not a results table
    "1.5", "5",                                  # ActionSense prediction horizon (s), subject count (registered in the report)
}
# Numbers in reports/actionsense_trimodal.md that are settings or definitions, not results.
GENERAL_NON_RESULTS = {
    "0", "1", "2", "3", "4", "5", "6", "7", "8", "9", "10", "12", "16", "17", "21", "32", "40", "50", "88.51", "9.64",
    "169", "500", "1500", "3.5", "0.5", "0.500", "2D", "3", "95",
}
TRIMODAL_NON_RESULTS = {
    "0", "1", "2", "3", "4", "6", "8", "9", "10", "15", "17", "20", "32", "40", "50", "83", "100", "120", "167",
    "300", "500", "1500", "2,500", "3.5", "5", "1",
}


def main() -> int:
    build()
    if (REPO_ROOT / AS / "sync_audit.csv").is_file():
        build_trimodal()
    if (REPO_ROOT / GV / "sync_summary.csv").is_file():
        build_generalization()
    retag_for_three_findings()
    texts = {"README": README.read_text(), "RESULTS": RESULTS.read_text(),
             "TRIMODAL": TRIMODAL.read_text() if TRIMODAL.is_file() else "",
             "GENERAL": GENERAL.read_text() if GENERAL.is_file() else ""}
    bad = []
    for c in CLAIMS:
        got = c.fmt(c.value)
        if got != c.shown:
            bad.append(f"value mismatch: shown {c.shown!r}, recomputed {got!r} ({c.source}: {c.row})")
        for d in c.docs:
            if c.shown not in texts[d]:
                bad.append(f"{c.shown!r} not found in {d}")
    for text, holds, how in CHECKS:
        if not holds:
            bad.append(f"statement false: {text} ({how})")
    for doc, nonres in (("README", README_NON_RESULTS), ("TRIMODAL", TRIMODAL_NON_RESULTS), ("GENERAL", GENERAL_NON_RESULTS)):
        if not texts[doc]:
            continue
        doc_claims = {c.shown for c in CLAIMS if doc in c.docs}
        body = re.sub(r"```.*?```", "", texts[doc], flags=re.S)
        body = re.sub(r"\(([^)]*\.(?:md|png|gif|svg|yml|csv)|https?://[^)]*)\)", "", body)
        body = re.sub(r"`[^`]*`", "", body) if doc in ("TRIMODAL", "GENERAL") else body
        body = re.sub(r"<!--.*?-->", "", body, flags=re.S)
        body = re.sub(r"\b[DL][1-7](?:[–-][DL]?[1-7])?\b", "", body)
        body = re.sub(r"\bDB\d+|\b\d+\.\d+\.\d+\b|EMG-1|\bS\d\d\b|32×32|\bint8\b|8-bit", "", body)  # names, versions, ids
        for tok in re.findall(r"[−+]?\d[\d,]*(?:\.\d+)?[%×]?", body):
            tok = tok.rstrip(",")
            if tok in doc_claims or tok.strip("−+%×") in nonres:
                continue
            if any(tok in s for s in doc_claims):
                continue
            bad.append(f"{doc} number {tok!r} is not a registered claim")

    lines = ["# Claims", "",
             "Every number quoted in [`README.md`](../README.md), [`RESULTS.md`](RESULTS.md) and",
             "[`reports/actionsense_trimodal.md`](../reports/actionsense_trimodal.md) and",
             "[`reports/tactile_video_generalization.md`](../reports/tactile_video_generalization.md), where it comes from,",
             "and the value recomputed from that file. Generated by `python scripts/check_claims.py`,",
             "which fails if any shown value no longer matches its source. Percentages follow the",
             "convention in RESULTS.md: `100 × (baseline − x) / baseline` for lower-is-better metrics.", "",
             "| Shown | In | Source file | Row | Column / formula |", "|---|---|---|---|---|"]
    for c in CLAIMS:
        lines.append(f"| {c.shown} | {', '.join(c.docs)} | `{c.source}` | {c.row} | `{c.column}` |")
    lines += ["", "## Qualitative statements checked", "", "| Statement | Holds | How |", "|---|---|---|"]
    lines += [f"| {t} | {'yes' if h else '**NO**'} | {how} |" for t, h, how in CHECKS]
    CLAIMS_MD.write_text("\n".join(lines) + "\n")

    print(f"{len(CLAIMS)} claims, {len(CHECKS)} statements checked; wrote {CLAIMS_MD.relative_to(REPO_ROOT)}")
    if bad:
        print("\n".join(bad))
        return 1
    print("all claims match their sources")
    return 0


if __name__ == "__main__":
    sys.exit(main())
