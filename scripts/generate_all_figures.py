"""
Generate Publication-Grade Figures (Figs. 2-8) for the GPS Solutions Manuscript
===============================================================================
Reads strictly from the verified summary CSVs in ./results/ and ./results/marsim_core/
and writes 300-DPI PNG figures (plus PDF with --save-pdf) into ./figures/.
"""

import argparse
from pathlib import Path
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.gridspec import GridSpec
from sklearn.metrics import f1_score

ROOT = Path(__file__).resolve().parent.parent
RES = ROOT / "results" / "marsim_core"
EXT = ROOT / "results"
OUT = ROOT / "figures"
SAVE_PDF = False


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Regenerate publication figures (Figs. 2-8) directly from verified CSVs in ./results/."
    )
    parser.add_argument("--results-dir", type=Path, default=ROOT / "results", help="Path to results/ directory.")
    parser.add_argument("--core-dir", type=Path, default=None, help="Path to results/marsim_core/ directory.")
    parser.add_argument("--out-dir", type=Path, default=ROOT / "figures", help="Output directory for figures.")
    parser.add_argument("--save-pdf", action="store_true", help="Also save vector PDF alongside 300-DPI PNG.")
    return parser.parse_args()


def _save_fig(fig: plt.Figure, stem: str) -> None:
    fig.savefig(OUT / f"{stem}.png")
    if SAVE_PDF:
        fig.savefig(OUT / f"{stem}.pdf")
    plt.close(fig)

plt.rcParams.update({
    "font.family": "serif",
    "font.size": 8.5,
    "axes.titlesize": 9.5,
    "axes.labelsize": 8.5,
    "xtick.labelsize": 7.8,
    "ytick.labelsize": 7.8,
    "legend.fontsize": 7.3,
    "figure.dpi": 300,
    "savefig.dpi": 300,
    "savefig.bbox": "tight",
})


def make_fig2_cross_scenario():
    """Two-panel MARSIM cross-scenario F1: (a) LGBM vs MANA vs Gate, (b) all 5 model families."""
    configs = ["baseline", "heldout_scenario_A1", "heldout_scenario_A2", "heldout_scenario_A3"]
    labels = ["In-dist.", "A1 unseen", "A2 unseen", "A3 unseen"]

    ood = pd.read_csv(EXT / "marsim_ood_baselines.csv")
    mana_f1 = []
    models_all = ("RF", "XGB", "LGBM", "Deep-MLP", "RBF-SVM")
    per_pure = {m: [] for m in models_all}
    per_gate = {m: [] for m in models_all}

    for cfg in configs:
        sub = ood[ood["config"] == cfg]
        mana_f1.append(float(sub["mana_f1"].iloc[0]))
        for m in models_all:
            row = sub[sub["model"] == m].iloc[0]
            per_pure[m].append(float(row["pure_f1"]))
            per_gate[m].append(float(row["gate_f1"]))

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(7.5, 3.35), sharey=True)
    x = np.arange(len(configs))
    w = 0.25

    # Panel (a)
    b1 = ax1.bar(x - w, per_pure["LGBM"], w, label="Pure LGBM", color="#C62828")
    b2 = ax1.bar(x, mana_f1, w, label="MANA rules", color="#757575")
    b3 = ax1.bar(x + w, per_gate["LGBM"], w, label="LGBM + gate (ours)", color="#2E7D32")
    for bars in (b1, b2, b3):
        for bar in bars:
            h = bar.get_height()
            ax1.text(bar.get_x() + bar.get_width() / 2, h + 0.015,
                     f"{h:.4f}" if h > 0 else "0.0000",
                     ha="center", va="bottom", fontsize=5.7, rotation=90 if h > 0.1 else 0)
    ax1.set_title("(a) Pure LGBM vs. MANA vs. Monitoring Gate", pad=22, fontsize=8.8)
    ax1.set_xticks(x)
    ax1.set_xticklabels(labels)
    ax1.set_ylabel("F1 score")
    ax1.set_ylim(0.0, 1.24)
    ax1.grid(axis="y", linestyle="--", alpha=0.3)
    ax1.spines["top"].set_visible(False)
    ax1.spines["right"].set_visible(False)
    ax1.legend(loc="lower center", bbox_to_anchor=(0.5, 1.01), frameon=False, ncol=3, fontsize=6.6)

    # Panel (b): unseen A3 & A1 across all 5 model families (Pure ML vs Monitoring Gate)
    x5 = np.arange(len(models_all))
    w5 = 0.34
    a3_pure = [per_pure[m][3] for m in models_all]
    a3_gate = [per_gate[m][3] for m in models_all]
    bp = ax2.bar(x5 - w5 / 2, a3_pure, w5, label="Pure model (A3 unseen)", color="#C62828")
    bg = ax2.bar(x5 + w5 / 2, a3_gate, w5, label="Model + gate (A3 unseen)", color="#2E7D32")
    for bar in bp:
        h = bar.get_height()
        ax2.text(bar.get_x() + bar.get_width() / 2, h + 0.018, f"{h:.3f}",
                 ha="center", va="bottom", fontsize=6.0)
    for bar in bg:
        h = bar.get_height()
        ax2.text(bar.get_x() + bar.get_width() / 2, h + 0.018, f"{h:.3f}",
                 ha="center", va="bottom", fontsize=6.0)
    ax2.set_title("(b) Unseen A3 Recovery Across All 5 Model Families", pad=22, fontsize=8.8)
    ax2.set_xticks(x5)
    ax2.set_xticklabels(["RF", "XGB", "LGBM", "Deep\nMLP", "RBF\nSVM"], fontsize=7.5)
    ax2.grid(axis="y", linestyle="--", alpha=0.3)
    ax2.spines["top"].set_visible(False)
    ax2.spines["right"].set_visible(False)
    ax2.legend(loc="lower center", bbox_to_anchor=(0.5, 1.01), frameon=False, ncol=2, fontsize=6.6)

    fig.tight_layout()
    _save_fig(fig, "fig2_cross_scenario")


def make_fig3_a3_cells():
    """361-cell A3 heatmap with dedicated colorbar axis (no overlap)."""
    df = pd.read_csv(RES / "a3_param_grid.csv")
    pure = df.pivot_table(index="angle", columns="speed", values="pure").to_numpy()
    gate = df.pivot_table(index="angle", columns="speed", values="gate").to_numpy()
    angles = sorted(df["angle"].unique())
    speeds = sorted(df["speed"].unique())

    fig = plt.figure(figsize=(7.2, 3.1))
    gs = GridSpec(1, 3, width_ratios=[1.0, 1.0, 0.045], wspace=0.14)
    ax1 = fig.add_subplot(gs[0, 0])
    ax2 = fig.add_subplot(gs[0, 1], sharey=ax1)
    cax = fig.add_subplot(gs[0, 2])

    ax1.imshow(pure, aspect="auto", cmap="RdYlGn", vmin=0.0, vmax=1.0)
    im2 = ax2.imshow(gate, aspect="auto", cmap="RdYlGn", vmin=0.0, vmax=1.0)

    tick_idx = np.arange(0, len(speeds), 3)
    for ax, title in [(ax1, "Pure LGBM (unseen A3: all 0.000)"),
                      (ax2, "LGBM + monitoring gate (0.65–1.00)")]:
        ax.set_title(title, fontsize=9)
        ax.set_xlabel("Shift speed (m/s)")
        ax.set_xticks(tick_idx)
        ax.set_xticklabels([f"{speeds[i]:.0f}" for i in tick_idx])

    ax1.set_ylabel("Shift angle (deg)")
    ax1.set_yticks(tick_idx)
    ax1.set_yticklabels([f"{angles[i]:.0f}" for i in tick_idx])
    plt.setp(ax2.get_yticklabels(), visible=False)

    cbar = fig.colorbar(im2, cax=cax)
    cbar.set_label("Cell F1 score")

    fig.suptitle("F1 Across All 361 Attack-Parameter Cells of Unseen Scenario A3", y=1.03, fontsize=9.8)
    _save_fig(fig, "fig3_a3_cells")


def make_fig4_gating_ablation():
    """Gating strategies on collapsed scenario A3 across all 5 model families."""
    ph = pd.read_csv(RES / "posthoc_hybrid.csv")
    mon = pd.read_csv(RES / "monitor_gate.csv")
    a3_ph = ph[ph["config"] == "heldout_scenario_A3"]
    mon_a3 = mon[(mon["config"] == "heldout_scenario_A3") & (mon["delta"] == 0.3)]

    a3_extra_summary = EXT / "marsim_extra_a3_gating.csv"
    a3_extra_preds = EXT / "preds" / "heldout_scenario_A3_extra_preds.csv"

    def gate_tau(prob, mana, tau):
        ml = (prob >= 0.5).astype(int)
        return np.where(np.abs(prob - 0.5) >= tau, ml, mana)

    labels = ["Pure ML", r"$\tau=0.20$", r"$\tau=0.35$", r"$\tau=0.50$", r"Monitor ($\delta=0.30$)"]
    styles = {
        "RF": ("-o", "#1E88E5"),
        "XGB": ("--s", "#FB8C00"),
        "LGBM": (":^", "#2E7D32"),
        "Deep-MLP": ("-.D", "#8E24AA"),
        "RBF-SVM": ("-v", "#6D4C41"),
    }

    fig, ax = plt.subplots(figsize=(4.8, 3.0))
    for mdl in ("RF", "XGB", "LGBM"):
        sub = a3_ph[a3_ph["model"] == mdl]
        vals = [
            float(sub[sub["mode"] == "pureML"]["f1"].iloc[0]),
            float(sub[(sub["mode"] == "mana") & (sub["tau"] == 0.2)]["f1"].iloc[0]),
            float(sub[(sub["mode"] == "mana") & (sub["tau"] == 0.35)]["f1"].iloc[0]),
            float(sub[(sub["mode"] == "mana") & (sub["tau"] == 0.5)]["f1"].iloc[0]),
            float(mon_a3[mon_a3["model"] == mdl]["f1"].iloc[0]),
        ]
        ls, col = styles[mdl]
        ax.plot(np.arange(len(labels)), vals, ls, color=col, linewidth=1.7, markersize=5.0, label=mdl)

    if a3_extra_summary.exists():
        ext_g = pd.read_csv(a3_extra_summary)
        order = ["pureML", "tau_0.20", "tau_0.35", "tau_0.50", "monitor_0.30"]
        for mdl in ("Deep-MLP", "RBF-SVM"):
            sub = ext_g[ext_g["model"] == mdl].set_index("strategy")
            vals = [float(sub.loc[s, "f1"]) for s in order]
            ls, col = styles[mdl]
            ax.plot(np.arange(len(labels)), vals, ls, color=col, linewidth=1.7, markersize=5.0, label=mdl)
    else:
        a3_ext = pd.read_csv(a3_extra_preds)
        y_e = a3_ext["y"].to_numpy()
        m_e = a3_ext["mana_pred"].to_numpy().astype(int)
        for mdl, col_name in [("Deep-MLP", "MLP_prob"), ("RBF-SVM", "SVM_prob")]:
            p = a3_ext[col_name].to_numpy()
            vals = [
                f1_score(y_e, p >= 0.5, zero_division=0),
                f1_score(y_e, gate_tau(p, m_e, 0.20), zero_division=0),
                f1_score(y_e, gate_tau(p, m_e, 0.35), zero_division=0),
                f1_score(y_e, gate_tau(p, m_e, 0.50), zero_division=0),
                f1_score(y_e, m_e, zero_division=0),
            ]
            ls, col = styles[mdl]
            ax.plot(np.arange(len(labels)), vals, ls, color=col, linewidth=1.7, markersize=5.0, label=mdl)

    ax.set_xticks(np.arange(len(labels)))
    ax.set_xticklabels(labels, fontsize=7.5)
    ax.set_ylabel("F1 score on unseen A3")
    ax.set_ylim(-0.05, 1.08)
    ax.set_title("Gating Strategies on Collapsed Scenario A3 (5 Models)")
    ax.grid(True, linestyle="--", alpha=0.3)
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    ax.legend(loc="upper left", frameon=True, ncol=2, fontsize=7.0)

    fig.tight_layout()
    _save_fig(fig, "fig4_gating_a3")


def make_fig5_tau_delta_grid():
    """Two-panel (delta, tau) grid: (a) worst-case F1 across 4 settings, (b) A1 transition."""
    df = pd.read_csv(RES / "tau_delta_grid.csv")
    worst = df.pivot_table(index="tau", columns="delta", values="f1", aggfunc="min")
    a1 = df[df["config"] == "heldout_scenario_A1"].pivot_table(index="tau", columns="delta", values="f1")

    deltas = list(worst.columns)
    taus = list(worst.index)

    fig = plt.figure(figsize=(7.2, 3.0))
    gs = GridSpec(1, 3, width_ratios=[1.0, 1.0, 0.045], wspace=0.22)
    ax1 = fig.add_subplot(gs[0, 0])
    ax2 = fig.add_subplot(gs[0, 1], sharey=ax1)
    cax = fig.add_subplot(gs[0, 2])

    ax1.imshow(worst.to_numpy(), aspect="auto", cmap="RdYlGn", vmin=0.85, vmax=1.0)
    im2 = ax2.imshow(a1.to_numpy(), aspect="auto", cmap="RdYlGn", vmin=0.85, vmax=1.0)

    for ax, grid_df, title in [(ax1, worst, "(a) Worst-Case F1 Across All 4 Splits"),
                               (ax2, a1, "(b) Mild-Shift A1 Unseen F1")]:
        arr = grid_df.to_numpy()
        ax.set_title(title, fontsize=9)
        ax.set_xlabel(r"Divergence threshold $\delta$")
        ax.set_xticks(np.arange(len(deltas)))
        ax.set_xticklabels([f"{d:.2f}" for d in deltas], fontsize=7)
        for i in range(arr.shape[0]):
            for j in range(arr.shape[1]):
                ax.text(j, i, f"{arr[i, j]:.3f}", ha="center", va="center", fontsize=5.3, color="black")

    ax1.set_ylabel(r"Confidence margin $\tau$")
    ax1.set_yticks(np.arange(len(taus)))
    ax1.set_yticklabels([f"{t:.2f}" for t in taus], fontsize=7)
    plt.setp(ax2.get_yticklabels(), visible=False)

    cbar = fig.colorbar(im2, cax=cax)
    cbar.set_label("F1 score")

    fig.suptitle(r"Joint Hyperparameter Sensitivity Over 56 $(\delta, \tau)$ Grid Points (LGBM)", y=1.03, fontsize=9.6)
    _save_fig(fig, "fig5_tau_delta_grid")


def make_fig6_online_window():
    """Online sliding-window F1 (mean +/- std over 5 random stream permutations)."""
    df = pd.read_csv(RES / "online_gate.csv")
    stats = df.groupby(["config", "W"])["f1"].agg(["mean", "std"]).reset_index()

    meta = [
        ("baseline", "In-dist. (0.9992)", "-o", "#1E88E5", 5.2),
        ("heldout_scenario_A2", "A2 unseen (0.9998)", "--s", "#2E7D32", 4.4),
        ("heldout_scenario_A1", "A1 unseen (0.9512)", "-^", "#FB8C00", 5.0),
        ("heldout_scenario_A3", "A3 unseen (collapsed)", "-D", "#C62828", 5.0),
    ]

    fig, ax = plt.subplots(figsize=(4.8, 3.0))
    for cfg, label, style, color, ms in meta:
        sub = stats[stats["config"] == cfg].sort_values("W")
        ax.errorbar(sub["W"], sub["mean"], yerr=sub["std"], fmt=style, color=color,
                    markersize=ms, linewidth=1.6, capsize=2.5, label=label, alpha=0.92)

    ax.axvline(50, color="#555555", linestyle=":", linewidth=1.1)
    ax.annotate(r"$W=50$: A3 F1 = 0.8985", xy=(50, 0.8985), xytext=(75, 0.922),
                arrowprops=dict(arrowstyle="->", color="#444444", lw=0.9),
                fontsize=7.6, color="#222222",
                bbox=dict(boxstyle="round,pad=0.2", fc="white", ec="none", alpha=0.85))

    ax.set_xscale("log")
    ax.set_xticks([50, 100, 200, 500, 1000, 2000])
    ax.get_xaxis().set_major_formatter(plt.ScalarFormatter())
    ax.set_xlabel("Sliding window size W (decisions)")
    ax.set_ylabel("Online F1 (mean ± std, 5 permutations)")
    ax.set_ylim(0.825, 1.01)
    ax.set_title("Online Sliding-Window Performance vs. Window Size W (LGBM)")
    ax.grid(True, which="both", linestyle="--", alpha=0.28)
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    ax.legend(loc="lower left", frameon=True, framealpha=0.92)

    fig.tight_layout()
    _save_fig(fig, "fig6_online_window")


def make_fig7_shap_top15():
    """Top-15 SHAP feature importance with readable labels and value annotations."""
    df = pd.read_csv(RES / "shap_top15.csv")
    pretty = {
        "mean_snr_median": "Mean SNR (median)",
        "inter_rx_distance_m_median": "Inter-Rx distance [m] (median)",
        "inter_rx_distance_m_mean": "Inter-Rx distance [m] (mean)",
        "inter_rx_cog_diff_max": "Inter-Rx COG diff. (max)",
        "cog_deg_std": "COG [deg] (std)",
        "inter_rx_sog_diff_median": "Inter-Rx SOG diff. (median)",
        "inter_rx_sog_diff_mean": "Inter-Rx SOG diff. (mean)",
        "inter_rx_cog_diff_median": "Inter-Rx COG diff. (median)",
        "inter_rx_distance_m_std": "Inter-Rx distance [m] (std)",
        "cog_deg_mean": "COG [deg] (mean)",
        "computed_sog_knots_median": "Computed SOG [kn] (median)",
        "max_snr_max": "Max SNR (max)",
        "cog_heading_discrepancy_median": "COG-heading discrepancy (median)",
        "cog_change_rate_max": "COG change rate (max)",
        "cog_deg_median": "COG [deg] (median)",
    }

    df = df.iloc[::-1].reset_index(drop=True)
    labels = [pretty.get(f, f) for f in df["feature"]]
    vals = df["mean_abs_shap"].to_numpy()

    fig, ax = plt.subplots(figsize=(5.0, 3.8))
    bars = ax.barh(np.arange(len(vals)), vals, color="#1976D2", height=0.72)
    for b, v in zip(bars, vals):
        ax.text(v + 0.05, b.get_y() + b.get_height() / 2, f"{v:.2f}",
                va="center", ha="left", fontsize=7.0)

    ax.set_yticks(np.arange(len(vals)))
    ax.set_yticklabels(labels, fontsize=7.8)
    ax.set_xlim(0, vals.max() * 1.14)
    ax.set_xlabel("Mean |SHAP value|")
    ax.set_title("Top-15 Features by TreeSHAP Attribution (XGBoost, In-Distribution)")
    ax.grid(axis="x", linestyle="--", alpha=0.3)
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)

    fig.tight_layout()
    _save_fig(fig, "fig7_shap_top15")


def make_fig8_uav_transfer():
    """Two-panel cross-platform UAV validation (Aissou et al., 8,779 1-s windows)."""
    df = pd.read_csv(EXT / "uav_benchmark.csv")
    settings = ["In-dist", "Type-1 unseen", "Type-2 unseen", "Type-3 unseen"]
    models = ["RF", "XGB", "LGBM", "RBF-SVM", "Deep-MLP", "Seq-MLP"]

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(7.6, 3.55), sharey=True)

    # Panel (a): LGBM across all 4 UAV settings
    sub_lgbm = df[df["model"] == "LGBM"].set_index("setting").loc[settings]
    x = np.arange(len(settings))
    w = 0.21
    b1 = ax1.bar(x - 1.5 * w, sub_lgbm["pure_f1"], w, label="Pure LGBM", color="#C62828")
    b2 = ax1.bar(x - 0.5 * w, sub_lgbm["rule_f1"], w, label="Physics rules", color="#757575")
    b3 = ax1.bar(x + 0.5 * w, sub_lgbm["gate_f1"], w, label="Gate (batch)", color="#2E7D32")
    b4 = ax1.bar(x + 1.5 * w, sub_lgbm["w50_mean"], w, label="Gate (W=50)", color="#66BB6A")
    for bars in (b1, b2, b3, b4):
        for bar in bars:
            h = bar.get_height()
            ax1.text(bar.get_x() + bar.get_width() / 2, h + 0.018, f"{h:.2f}",
                     ha="center", va="bottom", fontsize=5.8, rotation=90)
    ax1.set_title("(a) UAV Cross-Attack Generalization (LGBM)", pad=32, fontsize=8.8)
    ax1.set_xticks(x)
    ax1.set_xticklabels(["In-dist.", "Type-1\nunseen", "Type-2\nunseen", "Type-3\nunseen"], fontsize=7.5)
    ax1.set_ylabel("F1 score")
    ax1.set_ylim(0.0, 1.10)
    ax1.grid(axis="y", linestyle="--", alpha=0.3)
    ax1.spines["top"].set_visible(False)
    ax1.spines["right"].set_visible(False)
    ax1.legend(loc="lower center", bbox_to_anchor=(0.5, 1.01), frameon=False, ncol=2,
               fontsize=6.6, labelspacing=0.25, columnspacing=1.0, handletextpad=0.4)

    # Panel (b): All 6 models on Type-1 & Type-2 unseen (pure vs gate)
    t1 = df[df["setting"] == "Type-1 unseen"].set_index("model").loc[models]
    t2 = df[df["setting"] == "Type-2 unseen"].set_index("model").loc[models]
    xm = np.arange(len(models))
    wm = 0.20
    ax2.bar(xm - 1.5 * wm, t1["pure_f1"], wm, label="Type-1 pure", color="#EF9A9A")
    ax2.bar(xm - 0.5 * wm, t1["gate_f1"], wm, label="Type-1 + gate", color="#43A047")
    ax2.bar(xm + 0.5 * wm, t2["pure_f1"], wm, label="Type-2 pure", color="#C62828")
    ax2.bar(xm + 1.5 * wm, t2["gate_f1"], wm, label="Type-2 + gate", color="#1B5E20")
    ax2.set_title("(b) Recovery Across 6 Model Families (Type-1 & Type-2)", pad=32, fontsize=8.8)
    ax2.set_xticks(xm)
    ax2.set_xticklabels(["RF", "XGB", "LGBM", "RBF\nSVM", "Deep\nMLP", "Seq\nMLP"], fontsize=7.3)
    ax2.grid(axis="y", linestyle="--", alpha=0.3)
    ax2.spines["top"].set_visible(False)
    ax2.spines["right"].set_visible(False)
    ax2.legend(loc="lower center", bbox_to_anchor=(0.5, 1.01), frameon=False, ncol=2,
               fontsize=6.6, labelspacing=0.25, columnspacing=1.0, handletextpad=0.4)

    fig.tight_layout()
    _save_fig(fig, "fig8_uav_transfer")


def main():
    global RES, EXT, OUT, SAVE_PDF
    args = parse_args()
    EXT = args.results_dir
    RES = args.core_dir or (args.results_dir / "marsim_core")
    OUT = args.out_dir
    SAVE_PDF = args.save_pdf
    OUT.mkdir(parents=True, exist_ok=True)

    make_fig2_cross_scenario()
    make_fig3_a3_cells()
    make_fig4_gating_ablation()
    make_fig5_tau_delta_grid()
    make_fig6_online_window()
    make_fig7_shap_top15()
    make_fig8_uav_transfer()
    print("Generated all 7 publication figures (Figs. 2-8) in", OUT)


if __name__ == "__main__":
    main()
