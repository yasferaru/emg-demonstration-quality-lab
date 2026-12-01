"""Generate the three README figures from the committed result tables.

Reads only files in results/ (no raw data needed) and writes PNGs to docs/figures/:
  curation_budget.png    quality + diversity vs quality-only vs random, NinaPro DB5
  fusion_dropout.png     gated residual vs early concatenation when an auxiliary sensor drops out
  forceband_force.png    isometric finger force: RGB-only vs EMG-only vs EMG+RGB

Usage: python scripts/make_figures.py
"""
from __future__ import annotations

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

from emgqlab.paths import REPO_ROOT, RESULTS_CURATION, RESULTS_DIR, RESULTS_FUSION  # noqa: E402

AS = RESULTS_DIR / "actionsense"
GEN = RESULTS_DIR / "generalization"
GLOVES = ("ActionSense", "OpenTouch", "EgoTouch")

OUT = REPO_ROOT / "docs" / "figures"

# Validated categorical slots (light surface); every series is also direct-labelled.
BLUE, ORANGE, AQUA = "#257de0", "#f47230", "#00b894"
INK, INK2, GRID = "#191919", "#666666", "#e6e6e6"

plt.rcParams.update({
    "font.size": 10, "axes.edgecolor": INK2, "axes.labelcolor": INK, "xtick.color": INK2,
    "ytick.color": INK2, "axes.spines.top": False, "axes.spines.right": False,
    "axes.grid": True, "grid.color": GRID, "grid.linewidth": 0.8, "axes.axisbelow": True,
    "figure.facecolor": "white", "axes.facecolor": "white", "savefig.dpi": 200,
})


def _label_end(ax, x, y, text, color, dy=0.0):
    ax.annotate(text, (x, y), xytext=(6, dy), textcoords="offset points", va="center",
                fontsize=9, color=INK)
    ax.plot([x], [y], marker="o", ms=6, color=color, mec="white", mew=1.5, zorder=4)


def curation_figure() -> None:
    c = pd.read_csv(RESULTS_CURATION / "Data_Selection_Benchmark.csv")
    c = c[c["protocol"] == "ninapro_db5_12class_3rep_cv"]
    series = [("Random_Uniform", "Random (mean of 5 seeds)", INK2, "--"),
              ("Quality_TopK", "Quality only", ORANGE, "-"),
              ("Quality_Plus_Diversity", "Quality + diversity", BLUE, "-")]
    fig, axes = plt.subplots(2, 2, figsize=(9.6, 6.2), sharex=True)
    for col, (regime, title) in enumerate([("clean_pool", "Clean pool"),
                                           ("corrupted_pool_40pct", "Pool with 40% corrupted recordings")]):
        for row, (metric, ylabel) in enumerate([("macro_f1", "Gesture macro-F1 (higher is better)"),
                                                ("group_coverage_frac", "Share of gesture classes kept")]):
            ax = axes[row, col]
            for strat, label, color, ls in series:
                d = c[(c["pool_regime"] == regime) & (c["strategy"] == strat)].sort_values("budget_fraction")
                x, y = d["budget_fraction"] * 100, d[metric]
                ax.plot(x, y, color=color, lw=2, ls=ls, marker="o", ms=5, mec="white", mew=1.2)
            ax.set_ylim(0, 1.02)
            if col == 0:
                ax.set_ylabel(ylabel)
            if row == 0:
                ax.set_title(title, loc="left", fontsize=10.5, color=INK)
            if row == 1:
                ax.set_xlabel("Training budget (% of pool kept)")
                ax.set_xticks([10, 25, 50, 75, 100])
    handles = [plt.Line2D([], [], color=col_, lw=2, ls=ls) for _, _, col_, ls in series]
    fig.legend(handles, [s[1] for s in series], loc="upper center", ncol=3, frameon=False,
               bbox_to_anchor=(0.5, 1.0))
    fig.suptitle("NinaPro DB5: ranking by quality alone drops whole gesture classes at small budgets.\n"
                 "Adding diversity restores coverage; in a clean pool random selection is still hard to beat.",
                 y=1.08, fontsize=11, color=INK, x=0.02, ha="left")
    fig.tight_layout()
    fig.savefig(OUT / "curation_budget.png", bbox_inches="tight")
    plt.close(fig)


def fusion_figure() -> None:
    f = pd.read_csv(RESULTS_FUSION / "Modality_Ablations.csv")
    panels = [("NinaPro DB5", "EMG+Glove+IMU", "macro_f1", "Macro-F1 (higher is better)"),
              ("NinaPro DB2", "EMG+Glove+IMU", "macro_f1", "Macro-F1 (higher is better)"),
              ("ForceBand", "EMG+RGB", "mae", "Force MAE, sensor units (lower is better)")]
    fig, axes = plt.subplots(1, 3, figsize=(11, 3.9))
    w = 0.36
    for ax, (ds, aux, metric, ylabel) in zip(axes, panels):
        d = f[f["dataset_id"] == ds]
        get = lambda cfg, cond: float(d[(d["modality_config"] == cfg) & (d["stress_condition"] == cond)][metric].iloc[0])  # noqa: E731
        conds = [("clean", "All sensors"), ("aux_dropout_nan_fallback", "Aux sensor dropped")]
        for i, (cfg, label, color) in enumerate([(f"Early_Concat_{aux}", "Early concat", ORANGE),
                                                 (f"L3_GatedResidual_{aux}", "Gated residual", BLUE)]):
            xs = [j + (i - 0.5) * (w + 0.03) for j in range(len(conds))]
            ys = [get(cfg, c) for c, _ in conds]
            ax.bar(xs, ys, width=w, color=color, label=label)
            for x, y in zip(xs, ys):
                ax.annotate(f"{y:.2f}" if metric == "macro_f1" else f"{y:.1f}", (x, y), xytext=(0, 3),
                            textcoords="offset points", ha="center", fontsize=8, color=INK)
        emg = get("EMG_Only", "clean")
        ax.axhline(emg, color=INK2, lw=1.2, ls="--")
        ax.annotate(f"EMG only\n{emg:.2f}" if metric == "macro_f1" else f"EMG only\n{emg:.1f}",
                    (0.5, emg), xytext=(0, 4), textcoords="offset points", ha="center", va="bottom", fontsize=8, color=INK2)
        ax.set_xticks(range(len(conds)), [c[1] for c in conds])
        ax.set_title(f"{ds} ({aux})", loc="left", fontsize=10, color=INK)
        ax.set_ylabel(ylabel, fontsize=9)
        ax.grid(axis="x", visible=False)
        if metric == "macro_f1":
            ax.set_ylim(0, 1.05)
    axes[0].legend(frameon=False, loc="upper right", fontsize=8.5)
    fig.suptitle("When the auxiliary sensor drops out, early concatenation collapses; the gated residual falls back to EMG",
                 fontsize=11, color=INK, x=0.01, ha="left")
    fig.tight_layout()
    fig.savefig(OUT / "fusion_dropout.png", bbox_inches="tight")
    plt.close(fig)


def forceband_figure() -> None:
    f = pd.read_csv(RESULTS_FUSION / "Modality_Ablations.csv")
    d = f[(f["protocol"] == "forceband_emg_vs_rgb_4block_cv") & (f["stress_condition"] == "clean")]
    rows = [("Aux_Only_RGB", "RGB video only"), ("EMG_Only", "EMG only"),
            ("L3_GatedResidual_EMG+RGB", "EMG + RGB (gated residual)")]
    vals = [float(d[d["modality_config"] == k]["mae"].iloc[0]) for k, _ in rows]
    fig, ax = plt.subplots(figsize=(7.2, 2.6))
    ys = list(range(len(rows)))[::-1]
    ax.barh(ys, vals, height=0.55, color=BLUE)
    for y, v in zip(ys, vals):
        ax.annotate(f"{v:.1f}", (v, y), xytext=(4, 0), textcoords="offset points", va="center", fontsize=9, color=INK)
    ax.set_yticks(ys, [r[1] for r in rows])
    ax.set_xlabel("Finger-force MAE, sensor units (lower is better)")
    ax.grid(axis="y", visible=False)
    ax.set_xlim(0, max(vals) * 1.15)
    ax.set_title("ForceBand isometric finger presses: RGB video alone vs EMG",
                 loc="left", fontsize=10.5, color=INK)
    fig.tight_layout()
    fig.savefig(OUT / "forceband_force.png", bbox_inches="tight")
    plt.close(fig)


def actionsense_sync_figure() -> None:
    ev = pd.read_csv(AS / "sync_events.csv")
    subs = sorted(ev["subject"].unique())
    fig, axes = plt.subplots(1, 2, figsize=(10, 3.6), sharey=True)
    for ax, (col, title, color) in zip(axes, [("emg_minus_tactile_ms", "EMG burst onset − tactile contact onset", BLUE),
                                              ("motion_minus_tactile_ms", "Hand-motion onset − tactile contact onset", ORANGE)]):
        data = [ev.loc[ev.subject == s, col].dropna().to_numpy() for s in subs]
        horiz = {"orientation": "horizontal"} if tuple(int(x) for x in matplotlib.__version__.split(".")[:2]) >= (3, 10) else {"vert": False}
        ax.boxplot(data, widths=0.5, showfliers=False, medianprops={"color": INK}, **horiz)
        for i, d in enumerate(data):
            ax.scatter(d, i + 1 + (np.random.default_rng(i).random(len(d)) - 0.5) * 0.3, s=8, color=color, alpha=0.6, lw=0)
            ax.annotate(f"n={len(d)}", (1.0, i + 1), xycoords=("axes fraction", "data"), xytext=(4, 0),
                        textcoords="offset points", va="center", fontsize=8, color=INK2)
        ax.axvline(0, color=INK2, lw=1, ls="--")
        ax.axvspan(-1500, 500, color=GRID, alpha=0.35, zorder=0)
        ax.set_yticks(range(1, len(subs) + 1), subs)
        ax.set_xlabel("lag, ms (negative = earlier than contact)")
        ax.set_title(title, loc="left", fontsize=10, color=INK)
        ax.grid(axis="y", visible=False)
    fig.suptitle("ActionSense: onset lags around each detected grasp (right hand). Onsets are searched in −1500…+500 ms\n"
                 "(shaded), so points piled at +500 are edge hits, not a lag mode.", x=0.01, ha="left", fontsize=10, color=INK)
    fig.tight_layout()
    fig.savefig(OUT / "actionsense_sync_lags.png", bbox_inches="tight")
    plt.close(fig)


def actionsense_tactile_figure() -> None:
    b = pd.read_csv(AS / "tactile_artifact_benchmark.csv")
    b = b[(b.heldout_subject == "MEAN_LOSO") & (b.hand == "right")]
    arts = ["dead_line", "stuck_saturated", "crosstalk", "baseline_drift", "dropout_freeze"]
    dets = [("QualityScorer_EMG_only", "EMG-only quality scorer", INK2), ("Tactile_Integrity", "Tactile detector", ORANGE),
            ("QualityScorer_EMG+Tactile", "Scorer with tactile branch", BLUE)]
    fig, axes = plt.subplots(1, 3, figsize=(11, 3.6), sharey=True)
    w = 0.26
    for ax, sev in zip(axes, ["mild", "moderate", "severe"]):
        for i, (d, label, color) in enumerate(dets):
            ys = [float(b[(b.detector == d) & (b.artifact == a) & (b.severity == sev)]["auroc"].iloc[0]) for a in arts]
            ax.bar(np.arange(len(arts)) + (i - 1) * (w + 0.02), ys, width=w, color=color, label=label)
        ax.axhline(0.5, color=INK2, lw=1, ls="--")
        ax.set_xticks(range(len(arts)), [a.replace("_", "\n") for a in arts], fontsize=8)
        ax.set_ylim(0, 1.05)
        ax.set_title(f"{sev} severity", loc="left", fontsize=10, color=INK)
        ax.grid(axis="x", visible=False)
    axes[0].set_ylabel("AUROC (held-out subject, mean)")
    h, l = axes[0].get_legend_handles_labels()
    fig.legend(h, l, loc="upper center", ncol=3, frameon=False, fontsize=8.5, bbox_to_anchor=(0.5, 0.98))
    fig.suptitle("ActionSense: injected tactile-glove faults, leave-one-subject-out", x=0.01, y=1.06, ha="left", fontsize=11, color=INK)
    fig.tight_layout()
    fig.savefig(OUT / "actionsense_tactile_auroc.png", bbox_inches="tight")
    plt.close(fig)


def actionsense_lead_figure() -> None:
    c = pd.read_csv(AS / "emg_lead_curve.csv")
    fig, ax = plt.subplots(figsize=(6.6, 3.8))
    ref = c[(c.features == "TactileNow_reference") & (c.heldout_subject == "MEAN_LOSO")].sort_values("lead_ms")
    if len(ref):
        ax.plot(ref.lead_ms, ref.contact_auroc, color=INK2, lw=1.5, ls="--", marker="s", ms=4,
                label="Current tactile pressure (persistence reference)")
    for feat, label, color in [("EMG", "EMG features", BLUE), ("MotionOnly", "Hand-motion features (Xsens)", ORANGE)]:
        per = c[(c.features == feat) & (c.heldout_subject != "MEAN_LOSO")]
        for s, g in per.groupby("heldout_subject"):
            ax.plot(g.lead_ms, g.contact_auroc, color=color, lw=0.8, alpha=0.35)
        m = c[(c.features == feat) & (c.heldout_subject == "MEAN_LOSO")].sort_values("lead_ms")
        ax.plot(m.lead_ms, m.contact_auroc, color=color, lw=2.2, marker="o", ms=5, mec="white", label=f"{label} (mean)")
    ax.axhline(0.5, color=INK2, lw=1, ls="--")
    ax.annotate("chance", (1500, 0.5), xytext=(0, 3), textcoords="offset points", fontsize=8, color=INK2, ha="right")
    ax.set_xlabel("Prediction horizon: contact at t + lead, features up to t (ms)")
    ax.set_ylabel("Contact AUROC (held-out subject)")
    ax.legend(frameon=False, fontsize=8, loc="lower left")
    ax.set_title("ActionSense: predicting tactile contact at t + lead from EMG up to t\n"
                 "(grips last seconds, so the flat curves mostly reflect contact persisting)", loc="left", fontsize=10, color=INK)
    fig.tight_layout()
    fig.savefig(OUT / "actionsense_emg_lead.png", bbox_inches="tight")
    plt.close(fig)


def gen_crossglove_figure() -> None:
    c = pd.read_csv(GEN / "crossglove_tactile_auroc.csv")
    m = c.groupby(["mode", "train_glove", "test_glove"]).auroc.mean()
    modes = [("zero_shot", "Zero-shot"), ("rescaled_40", "Source detector, rescaled\non 40 clean target windows"),
             ("retrained_40_target_only", "Retrained on 40 clean\ntarget windows only")]
    fig, axes = plt.subplots(1, 3, figsize=(12, 4.2))
    from matplotlib.colors import LinearSegmentedColormap

    cmap = LinearSegmentedColormap.from_list("rb", ["#ec4647", "#f5f5f5", "#257de0"])
    for ax, (mode, title) in zip(axes, modes):
        M = np.full((3, 3), np.nan)
        for i, src in enumerate(GLOVES):
            for j, tgt in enumerate(GLOVES):
                key = ("in_glove", src, tgt) if src == tgt else (mode, src, tgt)
                M[i, j] = m.get(key, np.nan)
        ax.imshow(M, cmap=cmap, vmin=0.0, vmax=1.0)
        for i in range(3):
            for j in range(3):
                ax.text(j, i, f"{M[i, j]:.2f}" + ("\n(in-glove)" if i == j else ""), ha="center", va="center", fontsize=9, color=INK)
        ax.set_xticks(range(3), GLOVES, fontsize=8.5); ax.set_yticks(range(3), GLOVES, fontsize=8.5)
        ax.set_xlabel("tested on"); ax.set_title(title, loc="left", fontsize=9.5, color=INK)
        ax.grid(False)
    axes[0].set_ylabel("detector trained on")
    fig.suptitle("Tactile fault detection across gloves (AUROC, mean over 6 faults x 3 severities; 0.5 = chance)",
                 x=0.01, ha="left", fontsize=11, color=INK)
    fig.tight_layout()
    fig.savefig(OUT / "generalization_crossglove.png", bbox_inches="tight")
    plt.close(fig)


def gen_sync_figure() -> None:
    ev = pd.read_csv(GEN / "sync_events.csv")
    series = [("ActionSense", "pose_minus_tactile_ms", "ActionSense: Xsens hand motion"),
              ("OpenTouch", "video_minus_tactile_ms", "OpenTouch: video motion"), ("OpenTouch", "pose_minus_tactile_ms", "OpenTouch: hand pose"),
              ("EgoTouch", "video_minus_tactile_ms", "EgoTouch: video motion"), ("EgoTouch", "pose_minus_tactile_ms", "EgoTouch: hand pose (WiLoR)")]
    data = [ev.loc[ev.dataset == d, c].dropna().to_numpy() for d, c, _ in series]
    fig, ax = plt.subplots(figsize=(8.5, 3.8))
    horiz = {"orientation": "horizontal"} if tuple(int(x) for x in matplotlib.__version__.split(".")[:2]) >= (3, 10) else {"vert": False}
    ax.boxplot(data, widths=0.5, showfliers=False, medianprops={"color": INK}, **horiz)
    for i, d in enumerate(data):
        ax.annotate(f"median {np.median(d):+.0f} ms, n={len(d)}", (1.0, i + 1), xycoords=("axes fraction", "data"), xytext=(4, 0),
                    textcoords="offset points", va="center", fontsize=8, color=INK2)
    ax.axvspan(-1500, 500, color=GRID, alpha=0.35, zorder=0)
    ax.axvline(0, color=INK2, lw=1, ls="--")
    ax.set_yticks(range(1, len(series) + 1), [s[2] for s in series], fontsize=8.5)
    ax.set_xlabel("motion onset − tactile contact onset, ms (negative = motion first)")
    ax.set_title("Motion vs touch onset per grasp (search window shaded)", loc="left", fontsize=10.5, color=INK)
    ax.grid(axis="y", visible=False)
    fig.tight_layout()
    fig.savefig(OUT / "generalization_sync_lags.png", bbox_inches="tight")
    plt.close(fig)


def gen_misses_figure() -> None:
    v = pd.read_csv(GEN / "video_vs_touch.csv")
    v = v[v.fold == "MEAN_OVER_FOLDS"]
    models = [("VideoPose_only", "Video + pose only", ORANGE), ("TactileHistory_only", "Tactile history only (up to t − 0.5 s)", INK2),
              ("VideoPose+TactileHistory", "Both", BLUE)]
    slices = [("all", "contact_auroc", "All frames"), ("static_low_motion", "contact_auroc", "Static, low motion"),
              ("occluded_or_hand_not_detected", "contact_auroc", "Hand occluded /\nnot detected"),
              ("light_vs_firm_same_object", "pressure_rank_auroc", "Firm vs light grip,\nsame object")]
    fig, axes = plt.subplots(1, 2, figsize=(11, 3.9), sharey=True)
    w = 0.26
    for ax, ds in zip(axes, ("OpenTouch", "EgoTouch")):
        for i, (m, label, color) in enumerate(models):
            ys = [float(v[(v.dataset == ds) & (v.model == m) & (v.slice == sl) & (v.metric == me)].value.iloc[0]) for sl, me, _ in slices]
            xs = np.arange(len(slices)) + (i - 1) * (w + 0.02)
            ax.bar(xs, ys, width=w, color=color, label=label)
            for x, y in zip(xs, ys):
                ax.annotate(f"{y:.2f}", (x, y), xytext=(0, 2), textcoords="offset points", ha="center", fontsize=7, color=INK)
        ax.axhline(0.5, color=INK2, lw=1, ls="--")
        ax.set_xticks(range(len(slices)), [s[2] for s in slices], fontsize=8)
        ax.set_ylim(0, 1.08); ax.set_title(ds, loc="left", fontsize=10.5, color=INK); ax.grid(axis="x", visible=False)
    axes[0].set_ylabel("AUROC (held-out)")
    h, l = axes[0].get_legend_handles_labels()
    fig.legend(h, l, loc="upper center", ncol=3, frameon=False, fontsize=8.5, bbox_to_anchor=(0.5, 1.02))
    fig.suptitle("What egocentric video misses about touch", x=0.01, y=1.09, ha="left", fontsize=11, color=INK)
    fig.tight_layout()
    fig.savefig(OUT / "generalization_video_misses.png", bbox_inches="tight")
    plt.close(fig)


def gen_fusion_figure() -> None:
    f = pd.read_csv(GEN / "missing_emg_fusion.csv")
    def get(ds, model, emg, held):
        r = f[(f.eval_dataset == ds) & (f.model == model) & (f.emg == emg) & (f.heldout == held)]
        return float(r.contact_auroc_t_plus_500ms.iloc[0])
    settings = [("ActionSense", "present", "MEAN_LOSO", "ActionSense\nEMG present"), ("ActionSense", "removed (simulated)", "MEAN_LOSO", "ActionSense\nEMG removed"),
                ("OpenTouch", "absent (no sensor)", "all (zero-shot dataset)", "OpenTouch\nno EMG sensor"), ("EgoTouch", "absent (no sensor)", "test_seen", "EgoTouch\nno EMG sensor")]
    pers = {"ActionSense": ("MEAN_LOSO", "n/a"), "OpenTouch": ("all", None), "EgoTouch": ("test_seen", None)}
    fig, ax = plt.subplots(figsize=(8.5, 3.8))
    w = 0.36
    for i, (model, label, color) in enumerate([("EarlyConcat_TCN", "Early concatenation (TCN)", ORANGE), ("L3_GatedFusion", "Gated fusion, EMG as gated auxiliary (L3)", BLUE)]):
        ys = [get(ds, model, emg, held) for ds, emg, held, _ in settings]
        xs = np.arange(len(settings)) + (i - 0.5) * (w + 0.03)
        ax.bar(xs, ys, width=w, color=color, label=label)
        for x, y in zip(xs, ys):
            ax.annotate(f"{y:.2f}", (x, y), xytext=(0, 2), textcoords="offset points", ha="center", fontsize=8, color=INK)
    for k, (ds, _, _, _) in enumerate(settings):
        held = pers[ds][0]
        p = f[(f.eval_dataset == ds) & (f.model == "Persistence (contact now)") & (f.heldout == held)].contact_auroc_t_plus_500ms.iloc[0]
        ax.plot([k - 0.45, k + 0.45], [p, p], color=INK2, lw=1.4, ls="--", label="Persistence (contact now)" if k == 0 else None)
    ax.set_xticks(range(len(settings)), [s[3] for s in settings], fontsize=8.5)
    ax.set_ylim(0.5, 1.02); ax.set_ylabel("contact AUROC, t + 500 ms")
    ax.legend(frameon=False, fontsize=8, loc="lower left")
    ax.set_title("Trained on ActionSense (EMG + tactile + hand motion); EMG truly absent on OpenTouch / EgoTouch", loc="left", fontsize=10, color=INK)
    ax.grid(axis="x", visible=False)
    fig.tight_layout()
    fig.savefig(OUT / "generalization_missing_emg.png", bbox_inches="tight")
    plt.close(fig)


def main() -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    curation_figure()
    fusion_figure()
    forceband_figure()
    if (AS / "sync_events.csv").is_file():
        actionsense_sync_figure()
    if (AS / "tactile_artifact_benchmark.csv").is_file():
        actionsense_tactile_figure()
    if (AS / "emg_lead_curve.csv").is_file():
        actionsense_lead_figure()
    for name, fn in [("crossglove_tactile_auroc.csv", gen_crossglove_figure), ("sync_events.csv", gen_sync_figure),
                     ("video_vs_touch.csv", gen_misses_figure), ("missing_emg_fusion.csv", gen_fusion_figure)]:
        if (GEN / name).is_file():
            fn()
    print(f"wrote {', '.join(p.name for p in sorted(OUT.glob('*.png')))} to {OUT.relative_to(REPO_ROOT)}")


if __name__ == "__main__":
    main()
