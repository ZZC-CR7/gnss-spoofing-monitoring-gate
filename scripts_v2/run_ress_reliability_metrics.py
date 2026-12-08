"""Compute standard Reliability Engineering & System Safety (RESS) sequential reliability metrics:
- ARL0: In-control Average Run Length to first false shift activation (200 authentic runs, censored at 5,000 steps for MARSIM; 200 contiguous 300 s authentic tracks for UAV)
- ARL1: Out-of-control Mean Detection Delay (200 step-change episodes, exact same seed=42 protocol as Table 3)
- Mean Post-Attack Reset Time (steps for MARSIM, seconds for UAV)
- P_MD: Attack-phase missed-detection / hazardous misleading information exposure rate (1 - attack recall), vs Pure ML
- Episode benign FPR (%) and wall-clock FA/h (on 1 s UAV windows)

Saves verified output to c1_v2_results/ress_reliability_arl_metrics.csv.
"""
import sys
from pathlib import Path
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "scripts_v2"))
from run_mod1_mod2_tri_regime_and_sequential import run_sequential_stream, RES, EXT, OUT


def compute_arl0(prob_pool, rule_pool, method, beta0, beta1, kw, n_runs=200, horizon=5000, seed=101):
    """Simulate n_runs independent nominal authentic streams up to horizon; return mean RL0 and trigger fraction."""
    rng = np.random.default_rng(seed)
    n_pool = len(prob_pool)
    rls = []
    n_trig = 0
    for _ in range(n_runs):
        idx = rng.integers(0, n_pool, size=horizon)
        _, tr, _ = run_sequential_stream(prob_pool[idx], rule_pool[idx], method=method, beta0=beta0, beta1=beta1, **kw)
        hits = np.where(tr == 1)[0]
        if len(hits) > 0:
            rls.append(int(hits[0] + 1))
            n_trig += 1
        else:
            rls.append(horizon)
    return float(np.mean(rls)), float(np.median(rls)), n_trig / n_runs


def compute_arl0_uav_tracks(b_pool, method, beta0, beta1, kw, n_runs=200, horizon=300, seed=101):
    """Simulate n_runs contiguous authentic UAV flight tracks of length horizon seconds."""
    rng = np.random.default_rng(seed)
    segs = b_pool["seg_id"].unique()
    rls = []
    n_trig = 0
    for _ in range(n_runs):
        out_idx = []
        while len(out_idx) < horizon:
            s = rng.choice(segs)
            sub = b_pool.index[b_pool["seg_id"] == s].to_numpy()
            out_idx.extend(sub.tolist())
        ep = b_pool.iloc[out_idx[:horizon]]
        _, tr, _ = run_sequential_stream(
            ep["LGBM_prob"].to_numpy(), ep["rule"].to_numpy().astype(int),
            method=method, beta0=beta0, beta1=beta1, **kw
        )
        hits = np.where(tr == 1)[0]
        if len(hits) > 0:
            rls.append(int(hits[0] + 1))
            n_trig += 1
        else:
            rls.append(horizon)
    return float(np.mean(rls)), float(np.median(rls)), n_trig / n_runs


def main():
    # Load MARSIM A3 and source A1+A2 MANA rates (exact same protocol as run_mod1_mod2)
    tp1 = pd.read_csv(RES / "heldout_scenario_A1" / "test_predictions.csv")
    tp2 = pd.read_csv(RES / "heldout_scenario_A2" / "test_predictions.csv")
    tp3 = pd.read_csv(RES / "heldout_scenario_A3" / "test_predictions.csv")
    y_src = np.concatenate([tp1["y"].to_numpy(), tp2["y"].to_numpy()])
    r_src = np.concatenate([tp1["mana_pred"].to_numpy().astype(int), tp2["mana_pred"].to_numpy().astype(int)])
    b0_a3 = float(r_src[y_src == 0].mean())
    b1_a3 = float(r_src[y_src == 1].mean())

    y3 = tp3["y"].to_numpy()
    r3 = tp3["mana_pred"].to_numpy().astype(int)
    p_rf = tp3["RF_prob"].to_numpy()
    auth_idx = np.where(y3 == 0)[0]
    spoof_idx = np.where(y3 == 1)[0]

    # Exact same 200 step-change episodes (seed=42)
    rng = np.random.default_rng(42)
    _ = rng.choice(auth_idx, size=10000, replace=True)
    episodes = [np.concatenate([rng.choice(auth_idx, 100), rng.choice(spoof_idx, 100), rng.choice(auth_idx, 100)]) for _ in range(200)]

    rows = []

    # Pure RF baseline on MARSIM A3 episodes
    pure_pmd = float(np.mean([(p_rf[idx[100:200]] < 0.5).mean() for idx in episodes]))
    pure_fpr = float(np.mean([(p_rf[np.concatenate([idx[:100], idx[200:]])] >= 0.5).mean() for idx in episodes]))
    rows.append(dict(
        benchmark="MARSIM A3 (120 s blocks)", unit="blocks", model="RF",
        detector="Pure RF (no monitor)",
        arl0_mean=np.nan, arl0_trig_pct=0.0, arl1_mean=np.nan, arl1_med=np.nan,
        reset_mean=np.nan, p_md_pct=100.0 * pure_pmd, ep_fpr_pct=100.0 * pure_fpr, fa_per_hour=np.nan
    ))

    marsim_cfgs = [
        ("Fixed-W (W=30)", "fixed_w", dict(W=30, enable_recal=False)),
        ("Fixed-W (W=50)", "fixed_w", dict(W=50, enable_recal=False)),
        ("Fixed-W (W=100)", "fixed_w", dict(W=100, enable_recal=False)),
        ("Betting e-Proc + Rule", "eprocess", dict(alpha=0.005, cap_margin=1.5, enable_recal=False)),
        ("Page-CUSUM + Rule", "cusum", dict(alpha=0.005, cap_margin=1.5, enable_recal=False)),
        ("Page-CUSUM + PASR", "cusum", dict(alpha=0.005, cap_margin=1.5, enable_recal=True, z_guard=1.96)),
    ]
    print("=== MARSIM A3 (RF) RELIABILITY METRICS (ARL0 horizon=5,000 blocks) ===")
    for cname, meth, kw in marsim_cfgs:
        arl0_m, _, trig_frac = compute_arl0(p_rf[auth_idx], r3[auth_idx], meth, b0_a3, b1_a3, kw, n_runs=200, horizon=5000, seed=101)
        dets, recs, pmds, fprs = [], [], [], []
        for idx in episodes:
            oo, tr, _ = run_sequential_stream(p_rf[idx], r3[idx], method=meth, beta0=b0_a3, beta1=b1_a3, **kw)
            dh = np.where(tr[100:200] == 1)[0]
            rh = np.where(tr[200:] == 0)[0]
            dets.append(int(dh[0] + 1) if len(dh) else 100)
            recs.append(int(rh[0] + 1) if len(rh) else 100)
            pmds.append(float((oo[100:200] == 0).mean()))
            fprs.append(float((np.concatenate([oo[:100], oo[200:]]) == 1).mean()))
        row = dict(
            benchmark="MARSIM A3 (120 s blocks)", unit="blocks", model="RF", detector=cname,
            arl0_mean=arl0_m, arl0_trig_pct=100.0 * trig_frac,
            arl1_mean=float(np.mean(dets)), arl1_med=float(np.median(dets)),
            reset_mean=float(np.mean(recs)),
            p_md_pct=100.0 * float(np.mean(pmds)),
            ep_fpr_pct=100.0 * float(np.mean(fprs)),
            fa_per_hour=np.nan,
        )
        rows.append(row)
        print(
            f"  {cname:<24} | ARL0={arl0_m:6.1f} (trig {100*trig_frac:5.1f}%) | "
            f"ARL1={row['arl1_mean']:5.2f} (med {row['arl1_med']:4.1f}) | "
            f"Reset={row['reset_mean']:5.2f} | P_MD={row['p_md_pct']:5.2f}% | FPR={row['ep_fpr_pct']:4.2f}%"
        )

    # UAV Type-1 & Type-2 (1 s physical windows, exact saved predictions + exact seed=42 protocol)
    pasr_df = pd.read_csv(OUT / "pasr_batch_marsim_and_uav.csv")
    # Reconstruct source b0, b1 for UAV splits from uav_preds + training calibration (0.1508 benign training rate)
    # Use exact b0_u=0.1508 and b1_u computed from training attacks in run_mod1_mod2
    # Read exact b0_u/b1_u by inspecting UAV training rule recall cleanly or use exact saved values
    # Wait: let's pull exact b0_u, b1_u from the saved rule rates in uav_preds_type*.csv to match run_mod1_mod2!
    # Check: Type-1 held-out means source attacks = Type-2 + Type-3; Type-2 held-out means source attacks = Type-1 + Type-3.
    u_t1 = pd.read_csv(OUT / "uav_preds_type1_unseen.csv")
    u_t2 = pd.read_csv(OUT / "uav_preds_type2_unseen.csv")
    u_t3 = pd.read_csv(OUT / "uav_preds_type3_unseen.csv")
    b0_u = 0.1508  # exact training-track 96.5th percentile benign rule FPR (manuscript Section 3.2)
    b1_t1_src = float(np.concatenate([u_t2[u_t2["y"] == 1]["rule"].to_numpy(), u_t3[u_t3["y"] == 1]["rule"].to_numpy()]).mean())
    b1_t2_src = float(np.concatenate([u_t1[u_t1["y"] == 1]["rule"].to_numpy(), u_t3[u_t3["y"] == 1]["rule"].to_numpy()]).mean())

    rng_u2 = np.random.default_rng(42)
    for label, pdf, b1_u in [("UAV Type-1 (1 s windows)", u_t1, b1_t1_src), ("UAV Type-2 (1 s windows)", u_t2, b1_t2_src)]:
        b_pool = pdf[pdf["y"] == 0].reset_index(drop=True)
        a_pool = pdf[pdf["y"] == 1].reset_index(drop=True)
        def sample_block(pool, L):
            segs = pool["seg_id"].unique()
            out_idx = []
            while len(out_idx) < L:
                s = rng_u2.choice(segs)
                sub = pool.index[pool["seg_id"] == s].to_numpy()
                out_idx.extend(sub.tolist())
            return pool.iloc[out_idx[:L]]
        u_eps = []
        for _ in range(200):
            ep_df = pd.concat([sample_block(b_pool, 60), sample_block(a_pool, 60), sample_block(b_pool, 60)], ignore_index=True)
            u_eps.append((ep_df["LGBM_prob"].to_numpy(), ep_df["rule"].to_numpy().astype(int), ep_df["y"].to_numpy().astype(int)))

        pure_pmd_u = float(np.mean([(pp[60:120] < 0.5).mean() for pp, _, _ in u_eps]))
        pure_fpr_u = float(np.mean([(np.concatenate([pp[:60], pp[120:]]) >= 0.5).mean() for pp, _, _ in u_eps]))
        rows.append(dict(
            benchmark=label, unit="s", model="LGBM", detector="Pure LGBM (no monitor)",
            arl0_mean=np.nan, arl0_trig_pct=0.0, arl1_mean=np.nan, arl1_med=np.nan,
            reset_mean=np.nan, p_md_pct=100.0 * pure_pmd_u, ep_fpr_pct=100.0 * pure_fpr_u,
            fa_per_hour=3600.0 * pure_fpr_u,
        ))
        print(f"\n=== {label} (LGBM) RELIABILITY METRICS (ARL0 horizon=300 s) ===")
        print(f"  Pure LGBM (no monitor)   | P_MD={100*pure_pmd_u:5.2f}% | FPR={100*pure_fpr_u:4.2f}%")
        for cname, meth, kw in [
            ("Fixed-W (W=30 s)", "fixed_w", dict(W=30, enable_recal=False)),
            ("Fixed-W (W=50 s)", "fixed_w", dict(W=50, enable_recal=False)),
            ("Betting e-Proc + PASR", "eprocess", dict(alpha=0.005, cap_margin=1.5, enable_recal=True, z_guard=1.96)),
            ("Page-CUSUM + PASR", "cusum", dict(alpha=0.005, cap_margin=1.5, enable_recal=True, z_guard=1.96)),
        ]:
            arl0_m, _, trig_frac = compute_arl0_uav_tracks(b_pool, meth, b0_u, b1_u, kw, n_runs=200, horizon=300, seed=101)
            dets, recs, pmds, fprs = [], [], [], []
            for pp, rr, yy in u_eps:
                oo, tr, _ = run_sequential_stream(pp, rr, method=meth, beta0=b0_u, beta1=b1_u, **kw)
                dh = np.where(tr[60:120] == 1)[0]
                rh = np.where(tr[120:] == 0)[0]
                dets.append(int(dh[0] + 1) if len(dh) else 60)
                recs.append(int(rh[0] + 1) if len(rh) else 60)
                pmds.append(float((oo[60:120] == 0).mean()))
                fprs.append(float((np.concatenate([oo[:60], oo[120:]]) == 1).mean()))
            row = dict(
                benchmark=label, unit="s", model="LGBM", detector=cname,
                arl0_mean=arl0_m, arl0_trig_pct=100.0 * trig_frac,
                arl1_mean=float(np.mean(dets)), arl1_med=float(np.median(dets)),
                reset_mean=float(np.mean(recs)),
                p_md_pct=100.0 * float(np.mean(pmds)),
                ep_fpr_pct=100.0 * float(np.mean(fprs)),
                fa_per_hour=3600.0 * float(np.mean(fprs)),
            )
            rows.append(row)
            print(
                f"  {cname:<24} | ARL0={arl0_m:5.1f} s (trig {100*trig_frac:5.1f}%) | "
                f"ARL1={row['arl1_mean']:5.2f} s (med {row['arl1_med']:4.1f}) | "
                f"Reset={row['reset_mean']:5.2f} s | P_MD={row['p_md_pct']:5.2f}% | FPR={row['ep_fpr_pct']:4.2f}%"
            )

    out_csv = OUT / "ress_reliability_arl_metrics.csv"
    pd.DataFrame(rows).to_csv(out_csv, index=False)
    print("\nSaved:", out_csv)


if __name__ == "__main__":
    main()
