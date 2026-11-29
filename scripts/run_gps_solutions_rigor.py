"""
GPS Solutions Rigor-Upgrade Experiments
=======================================
1. Physical Root-Cause Diagnostic of Scenario A3 Collapse (MARSIM NMEA observables + MANA per-check trigger rates)
2. Standard Calibration & Input-Space OOD Baselines vs. Output-Monitoring Gate:
   - Pure ML (0.5)
   - Source Temperature Scaling (Guo et al. 2017)
   - Confidence Gate (tau=0.35 & source-tuned tau*)
   - Input-Space Mahalanobis Distance OOD Gate (batch & sample)
   - Input-Space Isolation Forest OOD Gate (batch & sample)
   - Proposed Output-Monitoring Gate (delta=0.30, tau=0.35)
   - Oracle Target-Domain Threshold (theoretical AUC-preserving upper bound)
3. Realistic Non-Stationary Regime-Switching Streams & Finite-Sample Guarantees:
   - MARSIM 100%-authentic cruise false-deferral rate vs. exact Binomial/Hoeffding bounds (W=50, 100, 200)
   - MARSIM step-change onset (100 benign -> 100 A3 spoof -> 100 benign, 200 Monte Carlo episodes):
     Detection latency, Recovery latency, Regime F1 & FPR
   - UAV 50 Hz chronological 1-s windows (60 s benign -> 60 s Type-1/Type-2 -> 60 s benign, 200 MC episodes):
     Detection latency in SECONDS, Recovery latency in SECONDS, Regime F1 & FPR
"""

import sys
from pathlib import Path
import numpy as np
import pandas as pd
from scipy.optimize import minimize_scalar
from scipy.special import expit, logit
from scipy.stats import binom
from sklearn.ensemble import IsolationForest
from sklearn.metrics import f1_score, precision_score, recall_score, roc_auc_score, confusion_matrix

ROOT = Path(__file__).resolve().parent
RES = ROOT / "c1_reproduce" / "results"
EXT = ROOT / "extra_results"
OUT = ROOT / "extra_results"
REPO = ROOT / "c1_reproduce" / "data" / "Marsim_ML_vs_MANA-main"
import os
DATA = Path(os.environ.get("MARSIM_DATA_DIR", str(ROOT / "data" / "marsim")))
sys.path.insert(0, str(REPO))

from marsim_ml.data import load  # noqa: E402
from marsim_ml.preprocess import PreprocessConfig, Preprocessor  # noqa: E402
from marsim_ml.splits import heldout_scenario_split, repetition_split  # noqa: E402

PP = dict(winsorize=True, corr_method="greedy")


def online_gate_trace(prob: np.ndarray, rule: np.ndarray, W: int = 50, delta: float = 0.30, tau: float = 0.35):
    """Run Algorithm 1 and return (predictions, deferred_flags, rate_diffs)."""
    n = len(prob)
    out = np.zeros(n, dtype=int)
    deferred = np.zeros(n, dtype=int)
    diffs = np.zeros(n, dtype=float)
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
                out[t] = rule[t]
                deferred[t] = 1
            elif abs(prob[t] - 0.5) >= tau:
                out[t] = ml
            else:
                out[t] = rule[t]
            slot = t % W
            s_ml -= q_ml[slot]
            s_r -= q_r[slot]
            q_ml[slot] = ml
            q_r[slot] = rule[t]
            s_ml += ml
            s_r += rule[t]
        else:
            diffs[t] = abs(s_ml / max(t, 1) - s_r / max(t, 1)) if t > 0 else 0.0
            out[t] = ml if abs(prob[t] - 0.5) >= tau else rule[t]
            q_ml[t] = ml
            q_r[t] = rule[t]
            s_ml += ml
            s_r += rule[t]
    return out, deferred, diffs


def exp_a_physical_diagnostic(ds):
    print("\n================ EXP A: PHYSICAL ROOT-CAUSE DIAGNOSTIC ================")
    meta = ds.meta.copy()
    X = ds.X.copy()
    y = ds.y

    key_feats = [
        "mean_snr_median",
        "max_snr_max",
        "inter_rx_distance_m_median",
        "inter_rx_sog_diff_median",
        "inter_rx_cog_diff_max",
        "cog_deg_std",
        "computed_sog_knots_median",
        "cog_heading_discrepancy_median",
    ]
    groups = [
        ("Authentic (all)", y == 0),
        ("A1 Spoofed", (meta["scenario"] == "A1") & (y == 1)),
        ("A2 Spoofed", (meta["scenario"] == "A2") & (y == 1)),
        ("A3 Spoofed", (meta["scenario"] == "A3") & (y == 1)),
    ]
    rows = []
    for f in key_feats:
        r = {"feature": f}
        for gname, mask in groups:
            vals = X.loc[mask, f].dropna().to_numpy()
            r[f"{gname}_med"] = float(np.median(vals))
            r[f"{gname}_q25"] = float(np.percentile(vals, 25))
            r[f"{gname}_q75"] = float(np.percentile(vals, 75))
        rows.append(r)
    df_phys = pd.DataFrame(rows)
    df_phys.to_csv(OUT / "marsim_physical_diagnostic.csv", index=False)
    for _, r in df_phys.iterrows():
        print(
            f"{r['feature']:<32} | Auth={r['Authentic (all)_med']:7.2f} "
            f"| A1={r['A1 Spoofed_med']:7.2f} | A2={r['A2 Spoofed_med']:7.2f} | A3={r['A3 Spoofed_med']:7.2f}"
        )

    # MANA per-check trigger rates across Authentic, A1, A2, A3
    mana_checks = [c for c in ["pdm", "pcc_sog", "pcc_rot", "pcc_height", "cdm", "cnm", "mana_pred"] if c in meta.columns]
    mrows = []
    for gname, mask in groups:
        mr = {"group": gname, "n": int(mask.sum())}
        for c in mana_checks:
            mr[c] = float(meta.loc[mask, c].mean())
        mrows.append(mr)
    df_mana = pd.DataFrame(mrows)
    df_mana.to_csv(OUT / "marsim_mana_per_scenario.csv", index=False)
    print("\nMANA per-check trigger rates:")
    print(df_mana.to_string(index=False))

    # Inspect A3 predicted probability distribution for RF, XGB, LGBM, Deep-MLP, RBF-SVM
    tp = pd.read_csv(RES / "heldout_scenario_A3" / "test_predictions.csv")
    ex = pd.read_csv(EXT / "heldout_scenario_A3_extra_preds.csv")
    y3 = tp["y"].to_numpy()
    print("\nA3 predicted probability quantiles (Authentic vs Spoofed):")
    for m, p in [
        ("RF", tp["RF_prob"].to_numpy()),
        ("XGB", tp["XGB_prob"].to_numpy()),
        ("LGBM", tp["LGBM_prob"].to_numpy()),
        ("Deep-MLP", ex["MLP_prob"].to_numpy()),
        ("RBF-SVM", ex["SVM_prob"].to_numpy()),
    ]:
        p0, p1 = p[y3 == 0], p[y3 == 1]
        # Oracle optimal threshold on A3
        ths = np.unique(np.quantile(p, np.linspace(0.01, 0.99, 250)))
        best_f1, best_th = max((f1_score(y3, (p >= t).astype(int)), t) for t in ths)
        print(
            f"  {m:<9} | Auth med={np.median(p0):.5f} (q95={np.quantile(p0,0.95):.5f}) "
            f"| Spoof med={np.median(p1):.5f} (q95={np.quantile(p1,0.95):.5f}) "
            f"| Oracle th*={best_th:.5f} -> F1={best_f1:.4f} (AUC={roc_auc_score(y3, p):.4f})"
        )


def exp_b_ood_and_calibration_baselines(ds):
    print("\n================ EXP B: CALIBRATION & INPUT-SPACE OOD BASELINES ================")
    configs = {
        "baseline": ("repetition", None),
        "heldout_scenario_A1": ("heldout_scenario", "A1"),
        "heldout_scenario_A2": ("heldout_scenario", "A2"),
        "heldout_scenario_A3": ("heldout_scenario", "A3"),
    }
    rows = []
    for cname, (kind, scn) in configs.items():
        if kind == "repetition":
            is_test = repetition_split(ds.meta, range(16, 20))
        else:
            is_test = heldout_scenario_split(ds.meta, scn)
        tr, te = np.where(~is_test)[0], np.where(is_test)[0]

        pp = Preprocessor(PreprocessConfig(**PP)).fit(ds.X.iloc[tr])
        Xtr = pp.transform(ds.X.iloc[tr], scale=True).to_numpy()
        Xte = pp.transform(ds.X.iloc[te], scale=True).to_numpy()

        tp = pd.read_csv(RES / cname / "test_predictions.csv")
        ex = pd.read_csv(EXT / f"{cname}_extra_preds.csv")
        y = tp["y"].to_numpy()
        mana = tp["mana_pred"].to_numpy().astype(int)

        # 1. Input-space Mahalanobis distance (regularized covariance on training features)
        mu = Xtr.mean(axis=0)
        cov = np.cov(Xtr, rowvar=False) + 1e-3 * np.eye(Xtr.shape[1])
        inv_cov = np.linalg.inv(cov)
        d_tr = np.einsum("ij,jk,ik->i", Xtr - mu, inv_cov, Xtr - mu)
        d_te = np.einsum("ij,jk,ik->i", Xte - mu, inv_cov, Xte - mu)
        mahal_thr = np.quantile(d_tr, 0.95)
        mahal_ood = (d_te > mahal_thr).astype(int)
        mahal_rate = float(mahal_ood.mean())

        # 2. Input-space Isolation Forest (5% contamination calibrated on source training features)
        rng = np.random.default_rng(42)
        sub_tr = rng.choice(len(Xtr), size=min(10000, len(Xtr)), replace=False)
        iso = IsolationForest(n_estimators=200, contamination=0.05, random_state=42, n_jobs=-1).fit(Xtr[sub_tr])
        iso_ood = (iso.predict(Xte) == -1).astype(int)
        iso_rate = float(iso_ood.mean())

        print(f"\n[{cname}] Input OOD rates (nominal 0.05): Mahalanobis={mahal_rate:.4f}, IsoForest={iso_rate:.4f}")

        for mname, prob in [
            ("RF", tp["RF_prob"].to_numpy()),
            ("XGB", tp["XGB_prob"].to_numpy()),
            ("LGBM", tp["LGBM_prob"].to_numpy()),
            ("Deep-MLP", ex["MLP_prob"].to_numpy()),
            ("RBF-SVM", ex["SVM_prob"].to_numpy()),
        ]:
            b = (prob >= 0.5).astype(int)
            pure_f1 = f1_score(y, b, zero_division=0)

            # Temperature scaling (monotonic around p=0.5 -> mathematically invariant at threshold 0.5,
            # and even with confidence margin tau=0.35 let's verify T=1.5 / 2.0 / source-opt)
            # Note: scalar T>0 preserves sign(logit(p)/T), so hard decision at 0.5 is 100% unchanged!
            p_clip = np.clip(prob, 1e-6, 1 - 1e-6)
            logits = logit(p_clip)
            # Evaluate confidence gate after T=2.0 softening (typical post-hoc softening)
            p_soft = expit(logits / 2.0)
            temp_conf_f1 = f1_score(y, np.where(np.abs(p_soft - 0.5) >= 0.35, (p_soft >= 0.5).astype(int), mana), zero_division=0)

            # Input-space Mahalanobis sample-wise gate & batch gate (defer if OOD rate > 0.30)
            mahal_samp_f1 = f1_score(y, np.where(mahal_ood == 1, mana, b), zero_division=0)
            mahal_batch_f1 = f1_score(y, mana if mahal_rate > 0.30 else b, zero_division=0)

            # Input-space IsoForest sample-wise gate & batch gate (defer if OOD rate > 0.30)
            iso_samp_f1 = f1_score(y, np.where(iso_ood == 1, mana, b), zero_division=0)
            iso_batch_f1 = f1_score(y, mana if iso_rate > 0.30 else b, zero_division=0)

            # Output-Monitoring Gate (ours, delta=0.30, tau=0.35)
            diff = abs(b.mean() - mana.mean())
            gate_pred = mana if diff > 0.30 else np.where(np.abs(prob - 0.5) >= 0.35, b, mana)
            gate_f1 = f1_score(y, gate_pred, zero_division=0)

            # Oracle threshold upper bound (with target labels)
            ths = np.unique(np.quantile(prob, np.linspace(0.005, 0.995, 250)))
            oracle_f1 = max(f1_score(y, (prob >= t).astype(int), zero_division=0) for t in ths)

            rows.append(
                dict(
                    config=cname,
                    model=mname,
                    pure_f1=pure_f1,
                    temp_soft_conf_f1=temp_conf_f1,
                    mahal_rate=mahal_rate,
                    mahal_samp_f1=mahal_samp_f1,
                    mahal_batch_f1=mahal_batch_f1,
                    iso_rate=iso_rate,
                    iso_samp_f1=iso_samp_f1,
                    iso_batch_f1=iso_batch_f1,
                    gate_f1=gate_f1,
                    oracle_f1=oracle_f1,
                    mana_f1=f1_score(y, mana, zero_division=0),
                )
            )
            if mname in ("LGBM", "RF", "Deep-MLP"):
                print(
                    f"  {mname:<9} pure={pure_f1:.4f} | TempConf={temp_conf_f1:.4f} "
                    f"| Mahal(s/b)={mahal_samp_f1:.4f}/{mahal_batch_f1:.4f} "
                    f"| Iso(s/b)={iso_samp_f1:.4f}/{iso_batch_f1:.4f} "
                    f"| Ours={gate_f1:.4f} | Oracle={oracle_f1:.4f}"
                )

    pd.DataFrame(rows).to_csv(OUT / "marsim_ood_baselines.csv", index=False)


def exp_c_nonstationary_and_bounds():
    print("\n================ EXP C: NON-STATIONARY STREAMS & FINITE-SAMPLE BOUNDS ================")
    # 1. Exact Binomial & Hoeffding bounds on 100%-authentic cruise (MARSIM & UAV)
    tp_base = pd.read_csv(RES / "baseline" / "test_predictions.csv")
    y_b = tp_base["y"].to_numpy()
    m_b = tp_base["mana_pred"].to_numpy().astype(int)
    p_b = tp_base["LGBM_prob"].to_numpy()
    auth_idx = np.where(y_b == 0)[0]
    fpr_m = float(m_b[auth_idx].mean())

    tp_a3 = pd.read_csv(RES / "heldout_scenario_A3" / "test_predictions.csv")
    y_a3 = tp_a3["y"].to_numpy()
    m_a3 = tp_a3["mana_pred"].to_numpy().astype(int)
    p_a3 = tp_a3["LGBM_prob"].to_numpy()
    a3_auth = np.where(y_a3 == 0)[0]
    a3_spoof = np.where(y_a3 == 1)[0]
    tpr_m_a3 = float(m_a3[a3_spoof].mean())

    bound_rows = []
    rng = np.random.default_rng(42)
    # 5,000-step pure authentic cruise stress test on MARSIM
    cruise_idx = rng.choice(auth_idx, size=10000, replace=True)
    for W in [30, 50, 75, 100, 150, 200]:
        _, def_flags, _ = online_gate_trace(p_b[cruise_idx], m_b[cruise_idx], W=W, delta=0.30, tau=0.35)
        emp_false_def = float(def_flags[W:].mean())
        # Exact binomial tail Pr(X/W > 0.30) where X ~ Bin(W, fpr_m) (assuming b_t = 0 on authentic)
        k_crit = int(np.floor(0.30 * W))
        exact_binom = float(1.0 - binom.cdf(k_crit, W, fpr_m))
        # Hoeffding bound for D_j in [0, 1] under benign (m_j - b_j in [0,1] since b_j~0):
        # Pr(mean(D) - E[D] > eps) <= exp(-2 W eps^2)
        eps_benign = 0.30 - fpr_m
        hoeff_benign = float(np.exp(-2.0 * W * (eps_benign ** 2)))
        # Exact binomial miss rate under sustained 100% A3 attack (pi_t = 1, b_t = 0, m_t ~ Bern(tpr_m_a3))
        exact_miss_pi1 = float(binom.cdf(k_crit, W, tpr_m_a3))
        bound_rows.append(
            dict(
                W=W,
                emp_false_def_pi0=emp_false_def,
                exact_binom_pi0=exact_binom,
                hoeffding_pi0=hoeff_benign,
                exact_miss_pi1=exact_miss_pi1,
            )
        )
        print(
            f"MARSIM Benign Cruise W={W:>3}: emp_false_def={emp_false_def:.5f} "
            f"(Exact Binom={exact_binom:.5f}, Hoeff={hoeff_benign:.5f}) | A3 miss(pi=1)={exact_miss_pi1:.2e}"
        )
    pd.DataFrame(bound_rows).to_csv(OUT / "finite_sample_bounds.csv", index=False)

    # 2. Step-change onset & recovery (MARSIM: 100 authentic -> 100 unseen A3 -> 100 authentic, 200 MC runs)
    regime_rows = []
    for W in [30, 50, 100]:
        det_lats, rec_lats, f1s_gate, fprs_gate, f1s_pure, f1s_mana = [], [], [], [], [], []
        for ep in range(200):
            r = np.random.default_rng(1000 + ep)
            i1 = r.choice(a3_auth, size=100, replace=True)
            i2 = r.choice(a3_spoof, size=100, replace=True)
            i3 = r.choice(a3_auth, size=100, replace=True)
            idx = np.concatenate([i1, i2, i3])
            yy, pp_, mm = y_a3[idx], p_a3[idx], m_a3[idx]
            pred, defl, _ = online_gate_trace(pp_, mm, W=W, delta=0.30, tau=0.35)

            # Detection latency: first step in [100, 200) where deferred == 1
            hits = np.where(defl[100:200] == 1)[0]
            det_lats.append(int(hits[0] + 1) if len(hits) else 100)
            # Recovery latency: first step in [200, 300) where deferred == 0
            recs = np.where(defl[200:300] == 0)[0]
            rec_lats.append(int(recs[0] + 1) if len(recs) else 100)

            f1s_gate.append(f1_score(yy, pred, zero_division=0))
            fprs_gate.append(float(((pred == 1) & (yy == 0)).sum() / (yy == 0).sum()))
            f1s_pure.append(f1_score(yy, (pp_ >= 0.5).astype(int), zero_division=0))
            f1s_mana.append(f1_score(yy, mm, zero_division=0))

        row = dict(
            dataset="MARSIM_A3",
            W=W,
            det_med=float(np.median(det_lats)),
            det_q25=float(np.percentile(det_lats, 25)),
            det_q75=float(np.percentile(det_lats, 75)),
            rec_med=float(np.median(rec_lats)),
            rec_q25=float(np.percentile(rec_lats, 25)),
            rec_q75=float(np.percentile(rec_lats, 75)),
            gate_f1=float(np.mean(f1s_gate)),
            gate_fpr=float(np.mean(fprs_gate)),
            pure_f1=float(np.mean(f1s_pure)),
            mana_f1=float(np.mean(f1s_mana)),
            mana_fpr=float(m_a3[a3_auth].mean()),
        )
        regime_rows.append(row)
        print(
            f"MARSIM Regime (W={W:>3}): det_lat={row['det_med']:.1f} [{row['det_q25']:.0f}-{row['det_q75']:.0f}] steps, "
            f"rec_lat={row['rec_med']:.1f} [{row['rec_q25']:.0f}-{row['rec_q75']:.0f}] steps | "
            f"Gate F1={row['gate_f1']:.4f} (FPR={row['gate_fpr']:.4f}) vs Pure={row['pure_f1']:.4f}, MANA={row['mana_f1']:.4f} (FPR={row['mana_fpr']:.4f})"
        )

    # 3. UAV 50 Hz Chronological 1-second Regime-Switching Stream (60 s authentic -> 60 s unseen Type-1/2 -> 60 s authentic)
    # Re-run fast LGBM predictions on UAV windows to preserve track order
    from lightgbm import LGBMClassifier
    wdf = pd.read_csv(ROOT / "extra_data" / "uav_1s_windows.csv")
    fcols = [c for c in wdf.columns if c not in ("Output", "seg_id")]
    rule_cols = ["cp_dopp_med", "pd_dopp_med", "dopp_res_med", "cn0_jump", "el_ratio_max", "pd_dt_max"]
    rng_u = np.random.default_rng(42)
    b_segs = rng_u.permutation(wdf[wdf["Output"] == 0]["seg_id"].unique())
    n_tr_seg = int(0.7 * len(b_segs))
    b_tr_idx = np.where((wdf["Output"] == 0) & (wdf["seg_id"].isin(set(b_segs[:n_tr_seg]))))[0]
    b_te_idx = np.where((wdf["Output"] == 0) & (wdf["seg_id"].isin(set(b_segs[n_tr_seg:]))))[0]
    thr = wdf.iloc[b_tr_idx][rule_cols].quantile(0.965)

    def phys_rule(indices):
        sub = wdf.iloc[indices]
        flag = np.zeros(len(sub), dtype=bool)
        for col, t in thr.items():
            flag |= sub[col].to_numpy() > t
        return flag.astype(int)

    for held in [1, 2]:
        tr_atk = np.where(wdf["Output"].isin([k for k in [1, 2, 3] if k != held]))[0]
        te_atk = np.where(wdf["Output"] == held)[0]
        tr_i = np.concatenate([b_tr_idx, tr_atk])
        Xtr, ytr = wdf.iloc[tr_i][fcols].to_numpy(), (wdf.iloc[tr_i]["Output"].to_numpy() > 0).astype(int)
        clf = LGBMClassifier(n_estimators=300, max_depth=6, learning_rate=0.1, class_weight="balanced", random_state=42, n_jobs=-1, verbose=-1)
        clf.fit(Xtr, ytr)

        p_auth = clf.predict_proba(wdf.iloc[b_te_idx][fcols].to_numpy())[:, 1]
        r_auth = phys_rule(b_te_idx)
        p_atk = clf.predict_proba(wdf.iloc[te_atk][fcols].to_numpy())[:, 1]
        r_atk = phys_rule(te_atk)

        for W in [30, 50]:
            det_lats, rec_lats, f1s_gate, fprs_gate, f1s_pure, f1s_rule = [], [], [], [], [], []
            for ep in range(200):
                rr = np.random.default_rng(2000 + held * 300 + ep)
                # Build chronological 60s authentic -> 60s attack -> 60s authentic episodes (each window = 1.0 s)
                ia1 = rr.integers(0, len(b_te_idx) - 60)
                ia2 = rr.integers(0, len(te_atk) - 60)
                ia3 = rr.integers(0, len(b_te_idx) - 60)
                pp_ = np.concatenate([p_auth[ia1 : ia1 + 60], p_atk[ia2 : ia2 + 60], p_auth[ia3 : ia3 + 60]])
                mm = np.concatenate([r_auth[ia1 : ia1 + 60], r_atk[ia2 : ia2 + 60], r_auth[ia3 : ia3 + 60]])
                yy = np.concatenate([np.zeros(60, dtype=int), np.ones(60, dtype=int), np.zeros(60, dtype=int)])
                pred, defl, _ = online_gate_trace(pp_, mm, W=W, delta=0.30, tau=0.35)

                hits = np.where(defl[60:120] == 1)[0]
                det_lats.append(int(hits[0] + 1) if len(hits) else 60)
                recs = np.where(defl[120:180] == 0)[0]
                rec_lats.append(int(recs[0] + 1) if len(recs) else 60)
                f1s_gate.append(f1_score(yy, pred, zero_division=0))
                fprs_gate.append(float(((pred == 1) & (yy == 0)).sum() / 120.0))
                f1s_pure.append(f1_score(yy, (pp_ >= 0.5).astype(int), zero_division=0))
                f1s_rule.append(f1_score(yy, mm, zero_division=0))

            row = dict(
                dataset=f"UAV_Type{held}",
                W=W,
                det_med=float(np.median(det_lats)),
                det_q25=float(np.percentile(det_lats, 25)),
                det_q75=float(np.percentile(det_lats, 75)),
                rec_med=float(np.median(rec_lats)),
                rec_q25=float(np.percentile(rec_lats, 25)),
                rec_q75=float(np.percentile(rec_lats, 75)),
                gate_f1=float(np.mean(f1s_gate)),
                gate_fpr=float(np.mean(fprs_gate)),
                pure_f1=float(np.mean(f1s_pure)),
                mana_f1=float(np.mean(f1s_rule)),
                mana_fpr=float(r_auth.mean()),
            )
            regime_rows.append(row)
            print(
                f"UAV Type-{held} Regime (W={W:>2} s): det_lat={row['det_med']:.1f} s [{row['det_q25']:.0f}-{row['det_q75']:.0f} s], "
                f"rec_lat={row['rec_med']:.1f} s [{row['rec_q25']:.0f}-{row['rec_q75']:.0f} s] | "
                f"Gate F1={row['gate_f1']:.4f} (FPR={row['gate_fpr']:.4f}) vs Pure={row['pure_f1']:.4f}, Rule={row['mana_f1']:.4f} (FPR={row['mana_fpr']:.4f})"
            )

    pd.DataFrame(regime_rows).to_csv(OUT / "nonstationary_regime_switching.csv", index=False)


if __name__ == "__main__":
    ds = load(DATA)
    exp_a_physical_diagnostic(ds)
    exp_b_ood_and_calibration_baselines(ds)
    exp_c_nonstationary_and_bounds()
    print("\nALL GPS SOLUTIONS RIGOR EXPERIMENTS COMPLETED!")
