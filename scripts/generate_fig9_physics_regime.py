"""
Generate Fig. 9 for the GPS Solutions Manuscript:
  (a) Physical Root-Cause Diagnostic: MANA per-check trigger rates across Authentic, A1, A2, A3
  (b) Non-Stationary Regime-Switching Stream Trace (Authentic -> Unseen A3 -> Authentic, W=50 & W=30)

Runs standalone directly from ./results/ (marsim_mana_per_scenario.csv and fig9_regime_trace.csv),
or recomputes Panel (b) from scratch if --preds-csv is supplied.
"""

import argparse
from pathlib import Path
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

ROOT = Path(__file__).resolve().parent.parent


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Regenerate Fig. 9 (physical diagnostic & non-stationary regime trace)."
    )
    parser.add_argument("--results-dir", type=Path, default=ROOT / "results", help="Path to results/ directory.")
    parser.add_argument(
        "--preds-csv",
        type=Path,
        default=None,
        help="Optional heldout_scenario_A3/test_predictions.csv to recompute 200 MC traces from scratch.",
    )
    parser.add_argument("--out-dir", type=Path, default=ROOT / "figures", help="Output directory for Fig. 9.")
    parser.add_argument("--save-pdf", action="store_true", help="Also save vector PDF alongside 300-DPI PNG.")
    return parser.parse_args()

plt.rcParams.update({
    "font.family": "serif",
    "font.size": 8.5,
    "axes.titlesize": 9.3,
    "axes.labelsize": 8.5,
    "xtick.labelsize": 7.6,
    "ytick.labelsize": 7.6,
    "legend.fontsize": 7.0,
    "figure.dpi": 300,
    "savefig.dpi": 300,
    "savefig.bbox": "tight",
})


def online_trace(prob, rule, W=50, delta=0.30, tau=0.35):
    n = len(prob)
    diffs = np.zeros(n)
    deferred = np.zeros(n, dtype=int)
    q_ml = np.zeros(W, dtype=int)
    q_r = np.zeros(W, dtype=int)
    s_ml = 0
    s_r = 0
    for t in range(n):
        ml = int(prob[t] >= 0.5)
        if t >= W:
            d = abs(s_ml / W - s_r / W)
            diffs[t] = d
            if d > delta:
                deferred[t] = 1
            slot = t % W
            s_ml -= q_ml[slot]
            s_r -= q_r[slot]
            q_ml[slot] = ml
            q_r[slot] = rule[t]
            s_ml += ml
            s_r += rule[t]
        else:
            diffs[t] = abs(s_ml / max(t, 1) - s_r / max(t, 1)) if t > 0 else 0.0
            q_ml[t] = ml
            q_r[t] = rule[t]
            s_ml += ml
            s_r += rule[t]
    return diffs, deferred


def make_fig9(results_dir: Path, out_dir: Path, preds_csv: Path | None = None, save_pdf: bool = False):
    out_dir.mkdir(parents=True, exist_ok=True)
    df_m = pd.read_csv(results_dir / "marsim_mana_per_scenario.csv").set_index("group")
    checks = ["pdm", "pcc_sog", "pcc_rot", "cdm", "cnm"]
    check_labels = ["Dual-Rx\ndist (pdm)", "Speed\n(pcc_sog)", "Turn rate\n(pcc_rot)", "Clock drift\n(cdm)", "C/N0\n(cnm)"]
    groups = [
        ("Authentic (all)", "Authentic", "#90A4AE"),
        ("A1 Spoofed", "A1 spoofed", "#1E88E5"),
        ("A2 Spoofed", "A2 spoofed", "#FB8C00"),
        ("A3 Spoofed", "A3 spoofed (unseen)", "#C62828"),
    ]

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(8.2, 3.45), gridspec_kw={"width_ratios": [1.05, 1.0]})

    # Panel (a): Grouped bar chart of MANA check trigger rates
    x = np.arange(len(checks))
    w = 0.20
    for idx, (gkey, glabel, col) in enumerate(groups):
        vals = [df_m.loc[gkey, c] * 100.0 for c in checks]
        offset = (idx - 1.5) * w
        bars = ax1.bar(x + offset, vals, w, label=glabel, color=col, edgecolor="none")
        if gkey == "A3 Spoofed":
            for b, v in zip(bars, vals):
                if v < 1.0:
                    ax1.text(b.get_x() + b.get_width() / 2, 2.5, "0%",
                             ha="center", va="bottom", fontsize=6.4, color="#B71C1C", fontweight="bold")

    ax1.set_title("(a) Physical Mechanism of A3 Collapse (MANA Check Rates)", pad=28, fontsize=8.8)
    ax1.set_xticks(x)
    ax1.set_xticklabels(check_labels, fontsize=7.2)
    ax1.set_ylabel("Trigger rate (%)")
    ax1.set_ylim(0, 112)
    ax1.grid(axis="y", linestyle="--", alpha=0.3)
    ax1.spines["top"].set_visible(False)
    ax1.spines["right"].set_visible(False)
    ax1.legend(loc="lower center", bbox_to_anchor=(0.5, 1.01), frameon=False, ncol=2,
               fontsize=6.6, labelspacing=0.22, columnspacing=0.9, handletextpad=0.4)

    # Panel (b): Non-stationary regime-switching trajectory (median +/- IQR over 200 MC runs, W=50 & W=30)
    if preds_csv is not None and preds_csv.exists():
        tp = pd.read_csv(preds_csv)
        y3 = tp["y"].to_numpy()
        m3 = tp["mana_pred"].to_numpy().astype(int)
        p3 = tp["LGBM_prob"].to_numpy()
        a3_auth = np.where(y3 == 0)[0]
        a3_spoof = np.where(y3 == 1)[0]

        traces_50, traces_30 = [], []
        for ep in range(200):
            r = np.random.default_rng(1000 + ep)
            idx = np.concatenate([
                r.choice(a3_auth, size=100, replace=True),
                r.choice(a3_spoof, size=100, replace=True),
                r.choice(a3_auth, size=100, replace=True),
            ])
            d50, _ = online_trace(p3[idx], m3[idx], W=50)
            d30, _ = online_trace(p3[idx], m3[idx], W=30)
            traces_50.append(d50)
            traces_30.append(d30)
        T50 = np.vstack(traces_50)
        T30 = np.vstack(traces_30)
        t_axis = np.arange(300)
        med50 = np.median(T50, axis=0)
        q25_50, q75_50 = np.percentile(T50, [25, 75], axis=0)
        med30 = np.median(T30, axis=0)
    else:
        tr = pd.read_csv(results_dir / "fig9_regime_trace.csv")
        t_axis = tr["step"].to_numpy()
        med50 = tr["w50_med"].to_numpy()
        q25_50 = tr["w50_q25"].to_numpy()
        q75_50 = tr["w50_q75"].to_numpy()
        med30 = tr["w30_med"].to_numpy()

    ax2.axvspan(100, 200, color="#FFCDD2", alpha=0.45, label="Unseen A3 attack")
    ax2.axhline(0.30, color="#212121", linestyle="--", linewidth=1.15, label=r"Gate threshold $\delta=0.30$")

    ax2.fill_between(t_axis[50:], q25_50[50:], q75_50[50:], color="#2E7D32", alpha=0.18)
    ax2.plot(t_axis[50:], med50[50:], color="#2E7D32", linewidth=1.7, label=r"$|r_{\mathrm{ML}}-r_{\mathrm{M}}|$ ($W=50$, IQR)")
    ax2.plot(t_axis[30:], med30[30:], color="#1565C0", linestyle=":", linewidth=1.5, label=r"$|r_{\mathrm{ML}}-r_{\mathrm{M}}|$ ($W=30$, med.)")

    ax2.annotate("Trip: 9 steps\n(W=50)", xy=(109, 0.31), xytext=(122, 0.12),
                 arrowprops=dict(arrowstyle="->", color="#1B5E20", lw=0.9),
                 fontsize=6.8, color="#1B5E20",
                 bbox=dict(boxstyle="round,pad=0.18", fc="white", ec="none", alpha=0.88))
    ax2.annotate("Auto-recover\n(ML resumed)", xy=(245, 0.30), xytext=(246, 0.56),
                 arrowprops=dict(arrowstyle="->", color="#1B5E20", lw=0.9),
                 fontsize=6.6, color="#1B5E20",
                 bbox=dict(boxstyle="round,pad=0.18", fc="white", ec="none", alpha=0.9))

    ax2.set_title("(b) Non-Stationary Regime-Switching Trace (200 MC Runs)", pad=28, fontsize=8.8)
    ax2.set_xlabel("Decision step $t$ (authentic $\\rightarrow$ unseen A3 $\\rightarrow$ authentic)")
    ax2.set_ylabel(r"Rolling divergence $|r_{\mathrm{ML}}(t) - r_{\mathrm{M}}(t)|$")
    ax2.set_xlim(30, 300)
    ax2.set_ylim(0.0, 1.05)
    ax2.grid(True, linestyle="--", alpha=0.3)
    ax2.spines["top"].set_visible(False)
    ax2.spines["right"].set_visible(False)
    ax2.legend(loc="lower center", bbox_to_anchor=(0.5, 1.01), frameon=False, ncol=2,
               fontsize=6.3, labelspacing=0.22, columnspacing=0.7, handletextpad=0.35)

    fig.tight_layout()
    fig.savefig(out_dir / "fig9_physics_and_regime.png")
    if save_pdf:
        fig.savefig(out_dir / "fig9_physics_and_regime.pdf")
    plt.close(fig)
    print("Generated fig9_physics_and_regime in", out_dir)


if __name__ == "__main__":
    args = parse_args()
    make_fig9(args.results_dir, args.out_dir, args.preds_csv, args.save_pdf)
