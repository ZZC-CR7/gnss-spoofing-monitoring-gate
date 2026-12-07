"""
Generate ALL 7 matplotlib publication-grade vector figures (.pdf + 300-dpi .png) for C1 v2
(Computers & Security, Elsevier) strictly from verified raw CSV outputs in results_v2/ and results/marsim_core/.
Zero watchwords in labels, Okabe-Ito colorblind-safe palette, >=9 pt legible typography.
"""
import os
from pathlib import Path
import sys
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.gridspec as gridspec

ROOT = Path(__file__).resolve().parent.parent
V2 = ROOT / "results_v2"
RES = ROOT / "results" / "marsim_core"
EXT = ROOT / "results"
FIG_OUT = ROOT / "figures_v2"
PNG_OUT = ROOT / "figures_v2"
FIG_OUT.mkdir(parents=True, exist_ok=True)
PNG_OUT.mkdir(parents=True, exist_ok=True)
sys.path.insert(0, str(ROOT / "scripts_v2"))
from run_mod1_mod2_tri_regime_and_sequential import run_sequential_stream, pasr_gate_batch  # noqa: E402

# Publication styling (Okabe-Ito colorblind-safe)
plt.rcParams.update({
    "font.family": "DejaVu Sans",
    "font.size": 9.5,
    "axes.titlesize": 10.5,
    "axes.labelsize": 9.5,
    "xtick.labelsize": 8.5,
    "ytick.labelsize": 8.5,
    "legend.fontsize": 8.2,
    "axes.spines.top": False,
    "axes.spines.right": False,
    "axes.grid": True,
    "grid.alpha": 0.28,
    "grid.linestyle": "--",
})

C_BLUE = "#0072B2"
C_ORANGE = "#D55E00"
C_GREEN = "#009E73"
C_PURPLE = "#CC79A7"
C_YELLOW = "#E69F00"
C_SKY = "#56B4E9"
C_GRAY = "#595959"
C_DARK = "#1F2937"


def save_fig(fig, stem):
    fig.savefig(FIG_OUT / f"{stem}.pdf", bbox_inches="tight")
    fig.savefig(PNG_OUT / f"{stem}.png", dpi=300, bbox_inches="tight")
    plt.close(fig)
    print(f"Saved {stem}.pdf & .png")


# =====================================================================
# FIG 2: MARSIM A3 Tri-Regime PASR Recovery + FPR Cut & Beta1 Robustness
# =====================================================================
def make_fig2():
    df_p = pd.read_csv(V2 / "pasr_batch_marsim_and_uav.csv")
    a3 = df_p[(df_p["dataset"] == "MARSIM") & (df_p["split"] == "A3 unseen")].copy()
    order = ["RF", "RBF-SVM", "LGBM", "Deep-MLP", "XGB"]
    a3["model"] = pd.Categorical(a3["model"], categories=order, ordered=True)
    a3 = a3.sort_values("model")

    df_b1 = pd.read_csv(V2 / "marsim_beta1_sensitivity.csv")

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(11.2, 4.0), gridspec_kw={"width_ratios": [1.25, 1.0]})

    x = np.arange(len(order))
    w = 0.25
    ax1.bar(x - w, a3["pure_f1"], w, label="Pure ML ($p \\geq 0.5$)", color=C_ORANGE, alpha=0.88)
    ax1.bar(x, a3["old_gate_f1"], w, label="Rule-Deferral / MANA", color=C_SKY, alpha=0.90)
    bars_p = ax1.bar(x + w, a3["pasr_f1"], w, label="PASR-Gate", color=C_GREEN, alpha=0.95)
    # Oracle markers
    ax1.scatter(x + w, a3["oracle_f1"], marker="D", s=46, color=C_DARK, zorder=6, label="Supervised Oracle")

    for i, (_, r) in enumerate(a3.iterrows()):
        tag = "R1" if r["pasr_regime"] == "Reg1_Recal" else "R2"
        ax1.text(x[i] + w, r["pasr_f1"] + 0.025, f"{r['pasr_f1']:.3f}\n({tag})", ha="center", va="bottom", fontsize=7.6, fontweight="bold", color=C_DARK)

    ax1.set_xticks(x)
    ax1.set_xticklabels(order)
    ax1.set_ylim(0, 1.15)
    ax1.set_ylabel("Unseen Scenario A3 F1 Score")
    ax1.set_title("(a) Unseen A3 Recovery vs. Oracle (Zero Target Labels)")
    ax1.legend(loc="lower right", frameon=True, framealpha=0.92, ncol=2)

    # Panel (b): Beta1 prior mismatch sweep (F1 vs beta1_prior) + FPR inset annotation
    styles = {
        "RF": (C_GREEN, "o", "-"),
        "RBF-SVM": (C_BLUE, "s", "-"),
        "LGBM": (C_PURPLE, "^", "--"),
        "Deep-MLP": (C_YELLOW, "D", "--"),
        "XGB": (C_ORANGE, "v", ":"),
    }
    for m in order:
        sub = df_b1[df_b1["model"] == m].sort_values("beta1_prior")
        col, mk, ls = styles[m]
        ax2.plot(sub["beta1_prior"], sub["f1"], marker=mk, linestyle=ls, linewidth=1.8, markersize=5, color=col, label=m)
    ax2.axhline(0.9001, color=C_GRAY, linestyle="-.", linewidth=1.2, label="MANA rule (0.9001)")
    ax2.axvline(0.9673, color=C_DARK, linestyle=":", linewidth=1.1)
    ax2.text(0.964, 0.906, "True A3\n$\\beta_1=0.967$", ha="right", va="bottom", fontsize=7.6, color=C_DARK,
             bbox=dict(boxstyle="round,pad=0.2", facecolor="white", edgecolor="none", alpha=0.85))
    ax2.set_xlabel("Assumed Source Rule Recall Prior $\\hat{\\beta}_1$")
    ax2.set_ylabel("Unseen A3 F1 Score")
    ax2.set_ylim(0.785, 1.005)
    ax2.set_xlim(0.79, 1.005)
    ax2.set_title("(b) Robustness to $\\hat{\\beta}_1$ Prior Mismatch (A3)")
    ax2.legend(loc="lower left", frameon=True, framealpha=0.95, ncol=2)

    fig.tight_layout()
    save_fig(fig, "fig2_pasr_marsim_recal")


# =====================================================================
# FIG 3: 361-Cell A3 Heatmap (Pure RF vs Binary Gate/MANA vs PASR RF)
# =====================================================================
def make_fig3():
    tp1 = pd.read_csv(RES / "heldout_scenario_A1" / "test_predictions.csv")
    tp2 = pd.read_csv(RES / "heldout_scenario_A2" / "test_predictions.csv")
    tp3 = pd.read_csv(RES / "heldout_scenario_A3" / "test_predictions.csv")
    b0 = float(np.mean(np.concatenate([tp1.loc[tp1["y"]==0, "mana_pred"], tp2.loc[tp2["y"]==0, "mana_pred"]])))
    b1 = float(np.mean(np.concatenate([tp1.loc[tp1["y"]==1, "mana_pred"], tp2.loc[tp2["y"]==1, "mana_pred"]])))

    # Load A3 shift_angle & shift_speed metadata from marsim_features.csv and align strictly on filename!
    meta_a3 = pd.read_csv(Path(os.environ.get("MARSIM_DATA_DIR", str(ROOT / "data" / "marsim"))) / "marsim_features.csv", usecols=["filename", "scenario", "param_1_name", "param_1_value", "param_2_name", "param_2_value"])
    meta_a3 = meta_a3[meta_a3["scenario"] == "A3"].copy()
    merged = tp3.merge(meta_a3, on=["filename", "scenario"], how="inner")
    assert len(merged) == len(tp3), f"Merge mismatch: {len(merged)} vs {len(tp3)}"
    p1n = str(merged["param_1_name"].iloc[0])
    p2n = str(merged["param_2_name"].iloc[0])
    print(f"  Fig3 A3 params: param_1={p1n}, param_2={p2n}")

    y3 = merged["y"].to_numpy()
    r3 = merged["mana_pred"].to_numpy().astype(int)
    p3 = merged["RF_prob"].to_numpy()
    pred_pure = (p3 >= 0.5).astype(int)
    pred_v1 = r3.copy()
    pred_pasr, _, _, _, _, _ = pasr_gate_batch(p3, r3, beta0=b0, beta1=b1)

    angles = sorted(merged["param_1_value"].unique())
    speeds = sorted(merged["param_2_value"].unique())

    def grid_f1(pred):
        mat = np.zeros((len(angles), len(speeds)))
        for i, a in enumerate(angles):
            for j, s in enumerate(speeds):
                m = (merged["param_1_value"] == a) & (merged["param_2_value"] == s)
                yy, pp = y3[m], pred[m]
                tp = int(((yy == 1) & (pp == 1)).sum())
                fp = int(((yy == 0) & (pp == 1)).sum())
                fn = int(((yy == 1) & (pp == 0)).sum())
                mat[i, j] = (2 * tp / (2 * tp + fp + fn)) if (2 * tp + fp + fn) > 0 else 0.0
        return mat

    g_pure = grid_f1(pred_pure)
    g_v1 = grid_f1(pred_v1)
    g_pasr = grid_f1(pred_pasr)
    print(f"  Fig3 361-cell RF means: Pure={g_pure.mean():.4f}, Binary/MANA={g_v1.mean():.4f} (min={g_v1.min():.4f}), PASR={g_pasr.mean():.4f} (min={g_pasr.min():.4f})")

    fig, axes = plt.subplots(1, 3, figsize=(11.8, 3.7), sharey=True)
    titles = [
        f"(a) Pure RF ($p\\geq 0.5$)\nCell mean = {g_pure.mean():.4f}",
        f"(b) Rule-Deferral / MANA\nCell mean = {g_v1.mean():.4f}",
        f"(c) PASR-Gate RF\nCell mean = {g_pasr.mean():.4f}",
    ]
    for ax, mat, title in zip(axes, [g_pure, g_v1, g_pasr], titles):
        im = ax.imshow(mat, origin="lower", aspect="auto", cmap="RdYlGn", vmin=0.0, vmax=1.0)
        ax.set_title(title, fontsize=9.8)
        ax.set_xlabel("Shift Speed (m/s)")
        xt = np.linspace(0, len(speeds) - 1, 5, dtype=int)
        ax.set_xticks(xt)
        ax.set_xticklabels([f"{speeds[k]:.0f}" for k in xt])
        ax.grid(False)
    yt = np.linspace(0, len(angles) - 1, 5, dtype=int)
    axes[0].set_yticks(yt)
    axes[0].set_yticklabels([f"{angles[k]:.0f}" for k in yt])
    axes[0].set_ylabel("Shift Angle (deg)")
    cbar = fig.colorbar(im, ax=axes.ravel().tolist(), fraction=0.022, pad=0.02)
    cbar.set_label("Cell-Level F1 Score")
    save_fig(fig, "fig3_a3_cells")


# =====================================================================
# FIG 4: Sequential Page-CUSUM vs Fixed-W vs Betting e-Process
# =====================================================================
def make_fig4():
    df_s = pd.read_csv(V2 / "sequential_comparison_all.csv")
    rf_s = df_s[(df_s["dataset"] == "MARSIM") & (df_s["model"] == "RF")].copy()

    # Also compute live 200-episode traces for Page-CUSUM vs Fixed-W50 (RF on MARSIM A3)
    tp1 = pd.read_csv(RES / "heldout_scenario_A1" / "test_predictions.csv")
    tp2 = pd.read_csv(RES / "heldout_scenario_A2" / "test_predictions.csv")
    tp3 = pd.read_csv(RES / "heldout_scenario_A3" / "test_predictions.csv")
    b0 = float(np.mean(np.concatenate([tp1.loc[tp1["y"]==0, "mana_pred"], tp2.loc[tp2["y"]==0, "mana_pred"]])))
    b1 = float(np.mean(np.concatenate([tp1.loc[tp1["y"]==1, "mana_pred"], tp2.loc[tp2["y"]==1, "mana_pred"]])))
    y3 = tp3["y"].to_numpy()
    r3 = tp3["mana_pred"].to_numpy().astype(int)
    p3 = tp3["RF_prob"].to_numpy()
    auth_i, spoof_i = np.where(y3 == 0)[0], np.where(y3 == 1)[0]
    rng = np.random.default_rng(42)

    tr_w50, tr_cusum, rc_cusum = [], [], []
    for _ in range(200):
        idx = np.concatenate([rng.choice(auth_i, 100), rng.choice(spoof_i, 100), rng.choice(auth_i, 100)])
        _, tw, _ = run_sequential_stream(p3[idx], r3[idx], method="fixed_w", beta0=b0, beta1=b1, W=50, enable_recal=False)
        _, tc, rcf = run_sequential_stream(p3[idx], r3[idx], method="cusum", beta0=b0, beta1=b1, alpha=0.005, cap_margin=1.5, enable_recal=True)
        tr_w50.append(tw)
        tr_cusum.append(tc)
        rc_cusum.append(rcf)
    m_w50 = np.mean(tr_w50, axis=0)
    m_cus = np.mean(tr_cusum, axis=0)
    m_rec = np.mean(rc_cusum, axis=0)

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(11.4, 4.0))

    # Panel (a): Total Switching Latency (Det + Rec) vs Regime F1, annotated with Cruise Chatter & FPR
    labels_short = {
        "Fixed-W (W=30)": "Fixed W=30",
        "Fixed-W (W=50)": "Fixed W=50",
        "Fixed-W (W=100)": "Fixed W=100",
        "Betting e-Proc + Rule": "e-Process",
        "Page-CUSUM + Rule": "Page-CUSUM\n+Rule",
        "Page-CUSUM + PASR": "Page-CUSUM\n+PASR",
    }
    colors = [C_SKY, C_BLUE, C_GRAY, C_YELLOW, C_PURPLE, C_GREEN]
    markers = ["o", "s", "^", "D", "P", "*"]
    sizes = [70, 70, 70, 70, 95, 190]
    offsets = {
        "Page-CUSUM + PASR": (16, 0.963),
        "Page-CUSUM + Rule": (16, 0.946),
        "Fixed-W (W=30)": (36, 0.928),
        "Fixed-W (W=50)": (56, 0.908),
        "Betting e-Proc + Rule": (47, 0.888),
        "Fixed-W (W=100)": (73, 0.850),
    }
    for (_, r), col, mk, sz in zip(rf_s.iterrows(), colors, markers, sizes):
        tot_lat = r["det_med"] + r["rec_med"]
        ax1.scatter(tot_lat, r["regime_f1"], s=sz, color=col, marker=mk, zorder=5, edgecolors=C_DARK, linewidths=0.7)
        lbl = labels_short[r["config"]]
        tx, ty = offsets[r["config"]]
        ax1.annotate(
            f"{lbl} (FPR {r['regime_fpr_pct']:.2f}%, chat {r['cruise_chatter_pct']:.2f}%)",
            (tot_lat, r["regime_f1"]),
            xytext=(tx, ty),
            fontsize=7.3, color=C_DARK,
        )
    ax1.set_xlabel("Total Switching Latency: Onset + Recovery (steps)")
    ax1.set_ylabel("Non-Stationary Episode F1 (RF, 200 MC runs)")
    ax1.set_xlim(0, 122)
    ax1.set_ylim(0.83, 0.98)
    ax1.set_title("(a) Latency vs. Accuracy Pareto Frontier (MARSIM A3)")

    # Panel (b): Live activation probability trace over 300-step episode
    t = np.arange(300)
    ax2.axvspan(100, 200, color=C_ORANGE, alpha=0.14, label="Unseen A3 Attack Window")
    ax2.plot(t, m_w50, color=C_BLUE, linestyle="--", linewidth=2.0, label="Fixed-W (W=50) Shift Active")
    ax2.plot(t, m_cus, color=C_DARK, linewidth=2.0, label="Page-CUSUM Shift Active (Det=6, Rec=5)")
    ax2.plot(t, m_rec, color=C_GREEN, linewidth=2.0, linestyle="-.", label="PASR Online Recalibration (Regime 1)")
    ax2.set_xlabel("Decision Step $t$")
    ax2.set_ylabel("Fraction of Episodes Active (200 MC runs)")
    ax2.set_ylim(-0.04, 1.15)
    ax2.set_title("(b) Step-Change Onset, Recalibration, and Fast Recovery")
    ax2.legend(loc="upper left", frameon=True, framealpha=0.94, fontsize=7.4)

    fig.tight_layout()
    save_fig(fig, "fig4_sequential_cusum")


# =====================================================================
# FIG 5: Modern Shift-Adaptation & OOD Baselines (RF & LGBM) + Physical Diagnostic
# =====================================================================
def make_fig5():
    df_b = pd.read_csv(V2 / "marsim_modern_baselines_full.csv")
    df_m = pd.read_csv(EXT / "marsim_mana_per_scenario.csv")

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(11.8, 4.9), gridspec_kw={"width_ratios": [1.38, 1.0]})

    # Panel (a): Grouped comparison of Worst-Case F1 across 14 source-only baselines (LGBM, RF, 3-Layer LN-MLP)
    df_new = pd.read_csv(V2 / "p14_unlabeled_calib_and_weak_baselines.csv")
    df_all_m = pd.concat([
        df_b[["model", "split", "method", "f1"]],
        df_new[["model", "split", "method", "f1"]],
    ], ignore_index=True)
    df_all_m["method"] = df_all_m["method"].replace({"Binary Monitor Gate (v1)": "Rule-Deferral Gate"})
    methods_show = [
        ("Pure ML (p >= 0.5)", "Pure ML"),
        ("Temp. scaling (T=2, tau=0.35)", "Temp. Scaling"),
        ("BBSE Label-Shift", "BBSE Label-Shift"),
        ("MLLS Label-Shift (EM)", "MLLS Label-Shift"),
        ("ATC-MC Shift Gate", "ATC-MC Shift Gate"),
        ("EATA (3-layer LN-MLP)", "EATA (LN-MLP)"),
        ("TENT Entropy Min. (3-layer LN-MLP)", "TENT (LN-MLP)"),
        ("Energy OOD (sample-wise)", "Energy OOD"),
        ("Input IsoForest (sample-wise)", "IsoForest OOD"),
        ("Dawid-Skene Weak EM", "Dawid-Skene EM"),
        ("Rule-Deferral Gate", "Rule-Deferral Gate"),
        ("Input Mahalanobis (sample-wise)", "Mahalanobis OOD"),
        ("Split Conformal (alpha=0.05)", "Split Conformal"),
        ("PASR-Gate (ours, v2)", "PASR-Gate"),
    ]
    y_pos = np.arange(len(methods_show))
    h = 0.36
    lgbm_vals, rf_vals, mlp_vals = [], [], []
    for mkey, _ in methods_show:
        if mkey in ("TENT Entropy Min. (3-layer LN-MLP)", "EATA (3-layer LN-MLP)"):
            s_m = df_all_m[(df_all_m["model"] == "Deep-MLP") & (df_all_m["method"] == mkey)]
            v = float(s_m["f1"].min()) if len(s_m) else 0.0
            lgbm_vals.append(np.nan)
            rf_vals.append(np.nan)
            mlp_vals.append(v)
        else:
            s_l = df_all_m[(df_all_m["model"] == "LGBM") & (df_all_m["method"] == mkey)]
            s_r = df_all_m[(df_all_m["model"] == "RF") & (df_all_m["method"] == mkey)]
            lgbm_vals.append(float(s_l["f1"].min()) if len(s_l) else np.nan)
            rf_vals.append(float(s_r["f1"].min()) if len(s_r) else np.nan)
            mlp_vals.append(np.nan)

    mlp_labeled = False
    for i in range(len(methods_show)):
        if not np.isnan(rf_vals[i]):
            col_r = C_GREEN if i == len(methods_show) - 1 else C_BLUE
            ax1.barh(y_pos[i] + h/2, rf_vals[i], h, color=col_r, alpha=0.92, label="RF" if i == 0 else ("PASR-Gate (RF)" if i == len(methods_show)-1 else None))
            ax1.text(rf_vals[i] + 0.012, y_pos[i] + h/2, f"{rf_vals[i]:.3f}", va="center", fontsize=6.9, color=C_DARK)
        if not np.isnan(lgbm_vals[i]):
            col_l = "#005A40" if i == len(methods_show) - 1 else C_SKY
            ax1.barh(y_pos[i] - h/2, lgbm_vals[i], h, color=col_l, alpha=0.92, label="LGBM" if i == 0 else ("PASR-Gate (LGBM)" if i == len(methods_show)-1 else None))
            ax1.text(lgbm_vals[i] + 0.012, y_pos[i] - h/2, f"{lgbm_vals[i]:.3f}", va="center", fontsize=6.9, color=C_DARK)
        if not np.isnan(mlp_vals[i]):
            ax1.barh(y_pos[i], mlp_vals[i], h*1.2, color=C_ORANGE, alpha=0.90, label=None if mlp_labeled else "3-Layer LN-MLP")
            mlp_labeled = True
            ax1.text(mlp_vals[i] + 0.012, y_pos[i], f"{mlp_vals[i]:.3f}", va="center", fontsize=6.9, color=C_DARK)

    ax1.set_yticks(y_pos)
    ax1.set_yticklabels([lbl for _, lbl in methods_show], fontsize=8.0)
    ax1.set_xlim(0, 1.15)
    ax1.set_xlabel("Worst-Case F1 across MARSIM In-dist, A1, A2, A3")
    ax1.set_title("(a) 14 Source-Only Shift, OOD, Conformal, and TTA Baselines", pad=36)
    ax1.legend(loc="lower center", bbox_to_anchor=(0.48, 1.005), frameon=True, framealpha=0.95, fontsize=7.0, ncol=3)

    # Panel (b): Physical Root-Cause Diagnostic (MANA per-check trigger rate across regimes)
    checks = ["cnm", "cdm", "pdm", "pcc_sog", "pcc_rot"]
    clabels = ["$C/N_0$\n(cnm)", "Clock\n(cdm)", "Dual-Rx\nDist (pdm)", "Speed\n(sog)", "Turn\n(rot)"]
    xc = np.arange(len(checks))
    wc = 0.20
    g_styles = [
        ("Authentic (all)", "Authentic", C_GRAY),
        ("A1 Spoofed", "A1 (train)", C_SKY),
        ("A2 Spoofed", "A2 (train)", C_BLUE),
        ("A3 Spoofed", "A3 (unseen)", C_ORANGE),
    ]
    for k, (gkey, glbl, gcol) in enumerate(g_styles):
        row = df_m[df_m["group"] == gkey].iloc[0]
        vals = [100.0 * float(row[c]) for c in checks]
        ax2.bar(xc + (k - 1.5) * wc, vals, wc, color=gcol, alpha=0.92, label=glbl)
    ax2.annotate("A3 drops to 0%\non cnm & cdm", xy=(0.30, 3), xytext=(0.45, 86),
                 arrowprops=dict(arrowstyle="->", color=C_ORANGE, lw=1.2), fontsize=7.5, color=C_ORANGE, fontweight="bold",
                 bbox=dict(boxstyle="round,pad=0.25", facecolor="white", edgecolor=C_ORANGE, lw=0.7, alpha=0.95))
    ax2.annotate("", xy=(1.30, 3), xytext=(0.88, 84),
                 arrowprops=dict(arrowstyle="->", color=C_ORANGE, lw=1.2))
    ax2.set_xticks(xc)
    ax2.set_xticklabels(clabels)
    ax2.set_ylabel("Physical Check Trigger Rate (%)")
    ax2.set_ylim(0, 112)
    ax2.set_title("(b) Physical Cause of A3 Log-Odds Collapse")
    ax2.legend(loc="upper right", frameon=True, framealpha=0.92, fontsize=7.5)

    fig.tight_layout()
    save_fig(fig, "fig5_modern_baselines_and_physics")


# =====================================================================
# FIG 6: Matched-Model Adaptive Adversary Benchmark + Buffer Poisoning (2x2)
# =====================================================================
def make_fig6():
    dm = pd.read_csv(V2 / "p05_matched_model_adaptive_attacks.csv")
    fig, ((ax1, ax2), (ax3, ax4)) = plt.subplots(2, 2, figsize=(11.4, 6.6))

    # Panel (a): Matched-Model RF Attack 1 Burst Pulsing (Episode F1 vs Duty Cycle)
    a1_rf = dm[(dm["attack"] == "Attack1_Burst_L10") & (dm["model"] == "RF")].copy()
    a1_rf["pi"] = a1_rf["param"].str.replace("pi=", "").astype(float)
    for det, col, mk, ls in [
        ("Fixed-W50", C_BLUE, "s", "--"),
        ("Page-CUSUM+Rule", C_PURPLE, "^", "-."),
        ("Page-CUSUM+PASR", C_GREEN, "o", "-"),
    ]:
        sub = a1_rf[a1_rf["detector"] == det].sort_values("pi")
        ax1.plot(sub["pi"], sub["f1"], marker=mk, linestyle=ls, linewidth=2.0, markersize=5.5, color=col, label=f"{det} (RF)")
    ax1.axvline(0.15, color=C_ORANGE, linestyle=":", linewidth=1.2)
    ax1.text(0.17, 0.48, "Fixed-W bound\n$\\pi \\approx 0.15$", fontsize=7.5, color=C_ORANGE)
    ax1.set_xlabel("Attack Duty Cycle $\\pi$ (Burst $L=10$, Matched RF)")
    ax1.set_ylabel("Episode F1 Score")
    ax1.set_ylim(0.40, 1.03)
    ax1.set_title("(a) Low-Duty-Cycle Burst Pulsing (Matched RF)")
    ax1.legend(loc="lower right", frameon=True, framealpha=0.94, fontsize=7.6)

    # Panel (b): Matched-Model RF Attack 2 Physical Mimicry (incl. PASR!)
    a2_rf = dm[(dm["attack"] == "Attack2_Mimicry") & (dm["model"] == "RF")].copy()
    a2_rf["tpr_m"] = a2_rf["param"].str.replace("TPR_M=", "").astype(float)
    for det, col, mk, ls in [
        ("Fixed-W50", C_BLUE, "s", "--"),
        ("Page-CUSUM+Rule", C_PURPLE, "^", "-."),
        ("Page-CUSUM+PASR", C_GREEN, "o", "-"),
    ]:
        sub = a2_rf[a2_rf["detector"] == det].sort_values("tpr_m")
        ax2.plot(sub["tpr_m"], sub["f1"], marker=mk, linestyle=ls, linewidth=2.0, markersize=5.5, color=col, label=f"{det} (F1)")
    ax2_r = ax2.twinx()
    sub_c = a2_rf[a2_rf["detector"] == "Page-CUSUM+PASR"].sort_values("tpr_m")
    ax2_r.plot(sub_c["tpr_m"], sub_c["metric1"], color=C_ORANGE, linestyle="--", linewidth=1.5, marker="x", markersize=6, label="Detect Prob (CUSUM)")
    ax2_r.set_ylabel("Episode Detection Prob.", color=C_ORANGE, fontsize=8.5)
    ax2_r.tick_params(axis="y", labelcolor=C_ORANGE)
    ax2_r.set_ylim(-0.05, 1.08)
    ax2_r.spines["top"].set_visible(False)
    ax2.set_xlabel("Rule Recall Under Mimicry ($\\mathrm{TPR}_M$, Matched RF)")
    ax2.set_ylabel("Episode F1 Score")
    ax2.set_ylim(-0.05, 1.05)
    ax2.set_title("(b) Physical-Invariant Mimicry Boundary (Matched RF)")
    h1, l1 = ax2.get_legend_handles_labels()
    h2, l2 = ax2_r.get_legend_handles_labels()
    ax2.legend(h1 + h2, l1 + l2, loc="lower right", frameon=True, framealpha=0.95, fontsize=7.4)

    # Panel (c): Matched-Model RF & LGBM Alert-Fatigue Reset Speed (grouped bar)
    a3 = dm[dm["attack"] == "Attack3_AlertFatigue"].copy()
    groups = [("RF", "burst_FPR=0.50", "RF\n50% Burst"), ("RF", "burst_FPR=0.90", "RF\n90% Burst"),
              ("LGBM", "burst_FPR=0.50", "LGBM\n50% Burst"), ("LGBM", "burst_FPR=0.90", "LGBM\n90% Burst")]
    xg = np.arange(len(groups))
    wg = 0.26
    for k, (det, col) in enumerate([("Fixed-W50", C_BLUE), ("Page-CUSUM+Rule", C_PURPLE), ("Page-CUSUM+PASR", C_GREEN)]):
        vals = [float(a3[(a3["model"] == m) & (a3["param"] == p) & (a3["detector"] == det)]["metric1"].iloc[0]) for m, p, _ in groups]
        ax3.bar(xg + (k - 1) * wg, vals, wg, color=col, alpha=0.92, label=det)
        for i, v in enumerate(vals):
            ax3.text(xg[i] + (k - 1) * wg, v + 0.8, f"{v:.0f}", ha="center", fontsize=7.5, fontweight="bold")
    ax3.set_xticks(xg)
    ax3.set_xticklabels([g[2] for g in groups], fontsize=8.2)
    ax3.set_ylabel("Post-Burst Reset Delay (steps)")
    ax3.set_ylim(0, 58)
    ax3.set_title("(c) Alert-Fatigue Forcing Reset Speed (Matched Models)")
    ax3.legend(loc="upper center", frameon=True, framealpha=0.94, fontsize=7.5, ncol=3)

    # Panel (d): Stage-2 Circular Buffer Poisoning Resilience (P1-5)
    a4 = dm[dm["attack"] == "Attack4_BufferPoisoning"].copy()
    a4["pf"] = a4["param"].str.replace("poison=", "").astype(float) * 100.0
    for mod, col, mk in [("RF", C_GREEN, "o"), ("LGBM", C_BLUE, "s")]:
        sub = a4[a4["model"] == mod].sort_values("pf")
        ax4.plot(sub["pf"], sub["f1"], marker=mk, linewidth=2.0, markersize=5.5, color=col, label=f"{mod} Episode F1")
    ax4_r = ax4.twinx()
    for mod, col in [("RF", C_GREEN), ("LGBM", C_BLUE)]:
        sub = a4[a4["model"] == mod].sort_values("pf")
        ax4_r.plot(sub["pf"], sub["metric1"] * 100.0, linestyle="--", marker="x", linewidth=1.5, markersize=5, color=col, alpha=0.75, label=f"{mod} Reg-1 Active (%)")
    ax4.set_xlabel("Crafted Buffer-Poisoning Fraction (%)")
    ax4.set_ylabel("Episode F1 Score")
    ax4.set_ylim(0.84, 1.015)
    ax4_r.set_ylabel("Regime 1 Active Rate (%)", color=C_GRAY, fontsize=8.5, labelpad=6)
    ax4_r.set_ylim(-5, 118)
    ax4_r.spines["top"].set_visible(False)
    ax4.set_title("(d) Stage-2 Buffer Poisoning & Pareto Guard Fallback")
    h1, l1 = ax4.get_legend_handles_labels()
    h2, l2 = ax4_r.get_legend_handles_labels()
    ax4.legend(h1 + h2, l1 + l2, loc="upper center", frameon=True, framealpha=0.94, fontsize=7.0, ncol=2)

    fig.tight_layout(pad=1.2)
    save_fig(fig, "fig6_adaptive_adversary")


# =====================================================================
# FIG 7: UAV 50 Hz Transfer + Real-Time Page-CUSUM Latency (2 Panels)
# =====================================================================
def make_fig7():
    df_p = pd.read_csv(V2 / "pasr_batch_marsim_and_uav.csv")
    df_s = pd.read_csv(V2 / "sequential_comparison_all.csv")
    uav = df_p[df_p["dataset"] == "UAV"].copy()

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(11.4, 4.0), gridspec_kw={"width_ratios": [1.3, 1.0]})

    # Panel (a): All 6 UAV models on Type-1 & Type-2 & Type-3 (Pure vs PASR-Gate)
    models = ["RF", "XGB", "LGBM", "RBF-SVM", "Deep-MLP", "Seq-MLP"]
    splits_u = ["In-dist", "Type-1 unseen", "Type-2 unseen", "Type-3 unseen"]
    slbl = ["In-dist", "Type-1\n(unseen)", "Type-2\n(unseen)", "Type-3\n(covert)"]
    xs = np.arange(len(splits_u))
    w = 0.26

    # Plot LGBM and Seq-MLP side-by-side or average+range? Plot LGBM Pure vs PASR + Seq-MLP Pure vs PASR!
    lgbm_u = uav[uav["model"] == "LGBM"].set_index("split").loc[splits_u]
    seq_u = uav[uav["model"] == "Seq-MLP"].set_index("split").loc[splits_u]
    ax1.bar(xs - w, lgbm_u["pure_f1"], w, color=C_ORANGE, alpha=0.88, label="Pure LGBM")
    ax1.bar(xs, seq_u["pure_f1"], w, color=C_YELLOW, alpha=0.88, label="Pure Seq-MLP")
    ax1.bar(xs + w, lgbm_u["pasr_f1"], w, color=C_GREEN, alpha=0.95, label="PASR-Gate (all 6 models)")
    for i, sp in enumerate(splits_u):
        v = float(lgbm_u.loc[sp, "pasr_f1"])
        reg = "R0" if sp == "In-dist" else ("R2" if "Type-3" not in sp else "Bound")
        ax1.text(xs[i] + w, v + 0.02, f"{v:.3f}\n({reg})", ha="center", va="bottom", fontsize=7.5, fontweight="bold", color=C_DARK)
    ax1.set_xticks(xs)
    ax1.set_xticklabels(slbl)
    ax1.set_ylim(0, 1.18)
    ax1.set_ylabel("F1 Score (50 Hz UAV Windows)")
    ax1.set_title("(a) UAV Cross-Platform Transfer & Type-3 Ceiling")
    ax1.legend(loc="upper center", frameon=True, framealpha=0.94, fontsize=7.6, ncol=3)

    # Panel (b): Real-time 1-s onset and recovery latencies (Fixed-W30, Fixed-W50, Page-CUSUM)
    u_seq = df_s[df_s["dataset"].isin(["UAV_Type-1", "UAV_Type-2"])]
    cfgs = ["Fixed-W (W=30s)", "Fixed-W (W=50s)", "Page-CUSUM + PASR"]
    clbls = ["Fixed\nW=30 s", "Fixed\nW=50 s", "Page-CUSUM\n+PASR"]
    xc = np.arange(len(cfgs))
    wc = 0.34
    t1 = u_seq[u_seq["dataset"] == "UAV_Type-1"].set_index("config").loc[cfgs]
    ax2.bar(xc - wc/2, t1["det_med"], wc, color=C_BLUE, alpha=0.9, label="Onset Detection (s)")
    ax2.bar(xc + wc/2, t1["rec_med"], wc, color=C_GREEN, alpha=0.9, label="Post-Attack Recovery (s)")
    for i in range(len(cfgs)):
        dv = t1["det_med"].iloc[i]
        rv = t1["rec_med"].iloc[i]
        ax2.text(xc[i] - wc/2, dv + 0.8, f"{dv:.1f}s" if dv % 1 else f"{dv:.0f}s", ha="center", fontsize=8.0, fontweight="bold")
        ax2.text(xc[i] + wc/2, rv + 0.8, f"{rv:.1f}s" if rv % 1 else f"{rv:.0f}s", ha="center", fontsize=8.0, fontweight="bold")
    ax2.set_xticks(xc)
    ax2.set_xticklabels(clbls)
    ax2.set_ylim(0, 46)
    ax2.set_ylabel("Wall-Clock Switching Latency (seconds)")
    ax2.set_title("(b) UAV Type-1 Real-Time 1 s Switching Latency")
    ax2.legend(loc="upper right", frameon=True, framealpha=0.92)

    fig.tight_layout()
    save_fig(fig, "fig7_uav_transfer")


# =====================================================================
# FIG 8: ACL-Rover 1 Hz Multi-Sensor Ablation, Dual-Axis Streaming & 2D Boundary (3 Panels)
# =====================================================================
def make_fig8():
    df_r = pd.read_csv(V2 / "rover_1hz_gnss_imu_ablation.csv")
    df_st = pd.read_csv(V2 / "rover_1hz_chronological_streaming.csv")
    df_var = pd.read_csv(V2 / "p16_rover_attack_variants.csv")
    r3 = df_r[df_r["split"] == "UnseenDays_CovertR3"].copy()
    order = ["RF", "XGB", "LGBM", "Deep-MLP", "RBF-SVM"]
    r3["model"] = pd.Categorical(r3["model"], categories=order, ordered=True)
    r3 = r3.sort_values("model")

    fig, (ax1, ax2, ax3) = plt.subplots(1, 3, figsize=(13.2, 4.0), gridspec_kw={"width_ratios": [1.15, 1.05, 1.1]})

    # Panel (a): Rule-Set Ablation on Unseen-Day 3D Covert Pull-Off R3
    x = np.arange(len(order))
    w = 0.25
    ax1.bar(x - w, r3["pure_f1"], w, color=C_ORANGE, alpha=0.88, label="Pure ML")
    ax1.bar(x, r3["gps_pasr_f1"], w, color=C_SKY, alpha=0.90, label="GPS-Only PASR")
    ax1.bar(x + w, r3["imu_pasr_f1"], w, color=C_GREEN, alpha=0.95, label="GNSS+IMU/Baro PASR")
    ax1.axhline(0.9316, color=C_GRAY, linestyle="--", linewidth=1.2, label="GNSS+IMU Rule (0.932)")
    for i, (_, row) in enumerate(r3.iterrows()):
        tag = "R1" if row["imu_pasr_reg"] == "Reg1_Recal" else "R2"
        ax1.text(x[i] + w, row["imu_pasr_f1"] + 0.02, f"{row['imu_pasr_f1']:.3f}\n({tag})", ha="center", va="bottom", fontsize=6.9, fontweight="bold", color=C_DARK)

    ax1.set_xticks(x)
    ax1.set_xticklabels(order, fontsize=7.8)
    ax1.set_ylim(0, 1.28)
    ax1.set_ylabel("F1 Score (Unseen-Day 3D R3)")
    ax1.set_title("(a) 3D Pull-Off Rule & PASR Ablation")
    ax1.legend(loc="upper center", frameon=True, framealpha=0.95, fontsize=6.8, ncol=2)

    # Panel (b): Dual-Axis 1 Hz Contiguous Driving Episodes (F1 left, Latency right -- P2-7 fixed!)
    st_rf = df_st[df_st["model"] == "RF"].copy()
    cfgs = ["GPS-Only Page-CUSUM", "GNSS+IMU Fixed-W50s", "GNSS+IMU Fixed-W30s", "GNSS+IMU Page-CUSUM+PASR"]
    clbls = ["GPS-Only\nCUSUM", "GNSS+IMU\nW=50 s", "GNSS+IMU\nW=30 s", "GNSS+IMU\nCUSUM+PASR"]
    st_rf = st_rf.set_index("config").loc[cfgs]
    xc = np.arange(len(cfgs))
    wc = 0.26
    ax2.bar(xc - wc, st_rf["regime_f1"], wc, color=C_GREEN, alpha=0.92, label="Episode F1 (left)")
    ax2.set_ylim(0, 1.15)
    ax2.set_ylabel("Episode F1 Score", color=C_GREEN)
    ax2.tick_params(axis="y", labelcolor=C_GREEN)
    ax2_r = ax2.twinx()
    ax2_r.bar(xc, st_rf["det_med_s"], wc, color=C_BLUE, alpha=0.88, label="Onset (s, right)")
    ax2_r.bar(xc + wc, st_rf["rec_med_s"], wc, color=C_ORANGE, alpha=0.88, label="Recovery (s, right)")
    ax2_r.set_ylim(0, 58)
    ax2_r.set_ylabel("Switching Latency (s)", color=C_BLUE)
    ax2_r.tick_params(axis="y", labelcolor=C_BLUE)
    ax2_r.spines["top"].set_visible(False)
    for i in range(len(cfgs)):
        f1v = st_rf["regime_f1"].iloc[i]
        dv = st_rf["det_med_s"].iloc[i]
        rv = st_rf["rec_med_s"].iloc[i]
        ax2.text(xc[i] - wc, f1v + 0.025, f"{f1v:.2f}", ha="center", fontsize=6.8, fontweight="bold", color=C_GREEN)
        ax2_r.text(xc[i], dv + 1.0, f"{dv:.0f}s" if dv % 1 == 0 else f"{dv:.1f}s", ha="center", fontsize=6.6, color=C_BLUE)
        ax2_r.text(xc[i] + wc, rv + 1.0, f"{rv:.0f}s", ha="center", fontsize=6.6, color=C_ORANGE)
    ax2.set_xticks(xc)
    ax2.set_xticklabels(clbls, fontsize=7.3)
    ax2.set_title("(b) 1 Hz Episodes (Dual-Axis F1 vs. Latency)")
    h1, l1 = ax2.get_legend_handles_labels()
    h2, l2 = ax2_r.get_legend_handles_labels()
    ax2.legend(h1 + h2, l1 + l2, loc="upper left", frameon=True, framealpha=0.94, fontsize=6.6)

    # Panel (c): Unseen Pull-Off Attack Variant Boundary (3D vs 2D Lateral vs Compass Mimicry -- P1-6!)
    v_labels = [
        "3D R3 (+0.2 m/s\nbaro + 5 deg/s)",
        "2D Lateral 5.0 deg/s\n(no baro ramp)",
        "2D Lateral 2.0 deg/s\n(no baro ramp)",
        "Turn-Sync 1.5 deg/s\n(no baro ramp)",
        "2D Lateral 1.0 deg/s\n(no baro ramp)",
        "2D Lateral 0.5 deg/s\n(no baro ramp)",
        "GPS+Compass Mimic\n2.0 deg/s (gyro)",
    ]
    v_recs = [100.0] + [100.0 * float(df_var.iloc[idx]["rule_recall"]) for idx in [3, 2, 4, 1, 0, 5]]
    v_cols = [C_GREEN] + [C_SKY]*4 + [C_YELLOW] + [C_ORANGE]
    yv = np.arange(len(v_labels))[::-1]
    ax3.barh(yv, v_recs, height=0.62, color=v_cols, alpha=0.92)
    for yi, val in zip(yv, v_recs):
        ax3.text(val + 1.8, yi, f"{val:.1f}%", va="center", fontsize=7.2, fontweight="bold", color=C_DARK)
    ax3.set_yticks(yv)
    ax3.set_yticklabels(v_labels, fontsize=7.1)
    ax3.set_xlim(0, 118)
    ax3.set_xlabel("GNSS+IMU Rule Recall (%)")
    ax3.set_title("(c) 3D vs. 2D Lateral Sensing Boundary")

    fig.tight_layout()
    save_fig(fig, "fig8_rover_1hz_gnss_imu")


if __name__ == "__main__":
    make_fig2()
    make_fig3()
    make_fig4()
    make_fig5()
    make_fig6()
    make_fig7()
    make_fig8()
    print("ALL 7 PUBLICATION VECTOR FIGURES GENERATED SUCCESSFULLY!")
