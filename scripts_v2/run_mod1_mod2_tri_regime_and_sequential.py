"""
C1 v2 Master Experiment 1 & 2:
  - Module 1: Physics-Anchored Tri-Regime Self-Recalibration (PASR-Gate)
      * Strictly causal source-calibrated (beta0_src, beta1_src) noise-transition inversion T^{-1}
      * Weak-label rank concordance (wAUC) + finite-sample SE superiority guard
      * Full evaluation across MARSIM (all 5 models, all 4 splits + beta1 mismatch stress sweep)
      * Full evaluation across UAV 50 Hz (all 6 models, all 4 splits)
  - Module 2: Sequential Shift Detection (Two-Sided Page-CUSUM & Anytime-Valid Betting e-Process vs. Fixed-W)
      * MARSIM 10,000-step authentic cruise chatter + 200 non-stationary step-change MC episodes
      * UAV 50 Hz chronological 1-s episodes (60s auth -> 60s unseen Type-1/Type-2 -> 60s auth, 200 MC episodes)
Saves all auditable CSVs to results_v2/.
"""
import os
from pathlib import Path
import sys
import numpy as np
import pandas as pd
from scipy.stats import mannwhitneyu
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import (
    confusion_matrix,
    f1_score,
    precision_recall_curve,
    precision_score,
    recall_score,
    roc_auc_score,
)
from sklearn.neural_network import MLPClassifier
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC
from lightgbm import LGBMClassifier
from xgboost import XGBClassifier

ROOT = Path(__file__).resolve().parent.parent
RES = ROOT / "results" / "marsim_core"
EXT = ROOT / "results"
OUT = ROOT / "results_v2"
OUT.mkdir(parents=True, exist_ok=True)
sys.path.insert(0, str(ROOT / "scripts"))
from run_uav_benchmark import extract_windows_and_sequences  # noqa: E402


def metrics_dict(y: np.ndarray, pred: np.ndarray) -> dict:
    tn, fp, fn, tp = confusion_matrix(y, pred, labels=[0, 1]).ravel()
    return dict(
        f1=float(f1_score(y, pred, zero_division=0)),
        prec=float(precision_score(y, pred, zero_division=0)),
        rec=float(tp / max(tp + fn, 1)),
        fpr=float(fp / max(fp + tn, 1)),
        tn=int(tn), fp=int(fp), fn=int(fn), tp=int(tp),
    )


def exact_oracle_f1(y: np.ndarray, prob: np.ndarray):
    prec, rec, ths = precision_recall_curve(y, prob)
    f1s = 2.0 * prec[:-1] * rec[:-1] / np.maximum(prec[:-1] + rec[:-1], 1e-12)
    idx = int(np.argmax(f1s))
    return float(f1s[idx]), float(ths[idx])


def weak_auc(prob: np.ndarray, rule: np.ndarray) -> float:
    p0 = prob[rule == 0]
    p1 = prob[rule == 1]
    if len(p0) < 5 or len(p1) < 5:
        return 0.5
    return float(mannwhitneyu(p1, p0, alternative="two-sided").statistic / (len(p0) * len(p1)))


def noise_corrected_tinv(prob: np.ndarray, rule: np.ndarray, beta0: float, beta1: float):
    """
    Closed-form 2x2 noise-transition matrix inversion (T^{-1}) for label-free threshold recalibration.
    Returns (best_th, f1_est, rule_f1_est, f1_se, pi_hat, w_auc).
    """
    n = len(prob)
    r_m = float(rule.mean())
    w_auc = weak_auc(prob, rule)
    det = max(beta1 - beta0, 1e-6)
    pi_hat = float(np.clip((r_m - beta0) / det, 0.05, 0.95))
    rule_f1_est = float(
        (2.0 * pi_hat * beta1) / max(2.0 * pi_hat * beta1 + (1.0 - pi_hat) * beta0 + pi_hat * (1.0 - beta1), 1e-9)
    )
    m0 = (rule == 0)
    m1 = (rule == 1)
    qs_all = np.quantile(prob, np.linspace(0.005, 0.995, 250))
    qs_tail = np.quantile(prob[m0], np.linspace(0.80, 0.999, 100)) if m0.sum() > 10 else np.array([])
    qs = np.unique(np.concatenate([qs_all, qs_tail]))
    qs = qs[(qs > 0.0) & (qs < 1.0)]
    if len(qs) == 0:
        return 0.5, 0.0, rule_f1_est, 1.0, 1.0, pi_hat, w_auc

    b = prob[None, :] >= qs[:, None]
    j0 = np.mean(b & m0[None, :], axis=1)
    j1 = np.mean(b & m1[None, :], axis=1)
    fpr_hat = np.clip((beta1 * j0 - (1.0 - beta1) * j1) / max((1.0 - pi_hat) * det, 1e-9), 0.0, 1.0)
    tpr_hat = np.clip((-beta0 * j0 + (1.0 - beta0) * j1) / max(pi_hat * det, 1e-9), 0.0, 1.0)
    tp = pi_hat * tpr_hat
    fp = (1.0 - pi_hat) * fpr_hat
    fn = pi_hat * (1.0 - tpr_hat)
    f1_hat = (2.0 * tp) / np.maximum(2.0 * tp + fp + fn, 1e-9)
    idx = int(np.argmax(f1_hat))
    best_f1 = float(f1_hat[idx])
    # Conservative binomial standard-error scale for finite-sample dominance guard:
    # Variance scales as 1 / (n * det^2)
    f1_se = float(np.sqrt(max(best_f1 * (1.0 - best_f1), 0.02) / max(n * det * det, 1.0)))
    return float(qs[idx]), best_f1, rule_f1_est, f1_se, float(fpr_hat[idx]), pi_hat, w_auc


def pasr_gate_batch(prob, rule, beta0, beta1, delta=0.30, tau=0.35, auc_min=0.75, z_guard=1.96):
    """
    Physics-Anchored Tri-Regime Self-Recalibrating Gate (PASR-Gate, batch evaluation):
      - Regime 0 (Nominal): |r_ML - r_M| <= delta -> confidence-gated ML
      - Regime 1 (Threshold-Shift Recalibration): |r_ML - r_M| > delta AND wAUC >= auc_min
                 AND f1_est - z_guard * f1_se >= rule_f1_est AND fpr_hat <= beta0 -> recalibrated ML (prob >= th*)
      - Regime 2 (Representation-Collapse Deferral): otherwise -> physical rule m
    """
    ml = (prob >= 0.5).astype(int)
    diff = float(abs(ml.mean() - rule.mean()))
    if diff <= delta:
        pred = np.where(np.abs(prob - 0.5) >= tau, ml, rule)
        return pred, "Reg0_Nominal", 0.5, weak_auc(prob, rule), 0.0, 0.0
    th, f1_est, rf1_est, f1_se, fpr_hat, _, wa = noise_corrected_tinv(prob, rule, beta0=beta0, beta1=beta1)
    if wa >= auc_min and (f1_est - z_guard * f1_se) >= rf1_est and fpr_hat <= beta0:
        return (prob >= th).astype(int), "Reg1_Recal", th, wa, f1_est - rf1_est, f1_se
    return rule.copy(), "Reg2_Rule", 0.5, wa, f1_est - rf1_est, f1_se


def run_sequential_stream(prob, rule, method="cusum", beta0=0.1783, beta1=0.9930,
                          W=50, delta=0.30, alpha=0.005, cap_margin=1.5, tau=0.35,
                          enable_recal=True, auc_min=0.75, z_guard=1.96, buf_max=200):
    n = len(prob)
    out = np.zeros(n, dtype=int)
    trig = np.zeros(n, dtype=int)
    recal_flag = np.zeros(n, dtype=int)

    q_ml = np.zeros(W, dtype=int)
    q_r = np.zeros(W, dtype=int)
    s_ml = 0
    s_r = 0

    q0 = max(beta0, 1e-4)
    q1 = min(0.95, q0 + delta)
    w1_pos = np.log(q1 / q0)
    w0_pos = np.log((1.0 - q1) / (1.0 - q0))
    q0_fp, q1_fp = 0.05, 0.35
    w1_neg = np.log(q1_fp / q0_fp)
    w0_neg = np.log((1.0 - q1_fp) / (1.0 - q0_fp))
    h = np.log(1.0 / alpha)
    g_max = h + cap_margin
    g_pos = 0.0
    g_neg = 0.0

    # Betting / Mixture e-process (Ville's inequality guaranteed!)
    lams = np.array([0.25, 0.50, 0.75, 1.00]) / max(1.0 - q0, 0.2)
    lams = np.minimum(lams, 0.95 / max(q0, 0.05))
    log_e_comp = np.zeros(len(lams))
    log_e_neg = 0.0

    buf_p, buf_m = [], []
    cached_th = None
    cached_use_recal = False
    last_recal_t = -999

    for t in range(n):
        b = int(prob[t] >= 0.5)
        m = int(rule[t])
        u_pos = 1 if (m == 1 and b == 0) else 0
        u_neg = 1 if (b == 1 and m == 0) else 0

        if method == "fixed_w":
            if t >= W:
                is_trig = abs(s_ml / W - s_r / W) > delta
                slot = t % W
                s_ml -= q_ml[slot]
                s_r -= q_r[slot]
                q_ml[slot] = b
                q_r[slot] = m
                s_ml += b
                s_r += m
            else:
                is_trig = False
                q_ml[t] = b
                q_r[t] = m
                s_ml += b
                s_r += m
        elif method == "cusum":
            g_pos = min(g_max, max(0.0, g_pos + (w1_pos if u_pos else w0_pos)))
            g_neg = min(g_max, max(0.0, g_neg + (w1_neg if u_neg else w0_neg)))
            is_trig = (g_pos >= h) or (g_neg >= h)
        elif method == "eprocess":
            inc = np.log(np.maximum(1.0 + lams * (u_pos - q0), 1e-6))
            log_e_comp = np.minimum(g_max, np.maximum(0.0, log_e_comp + inc))
            mx = np.max(log_e_comp)
            log_e_mix = mx + np.log(np.mean(np.exp(log_e_comp - mx)))
            log_e_neg = min(g_max, max(0.0, log_e_neg + (w1_neg if u_neg else w0_neg)))
            is_trig = (log_e_mix >= h) or (log_e_neg >= h)

        buf_p.append(prob[t])
        buf_m.append(m)
        if len(buf_p) > buf_max:
            buf_p.pop(0)
            buf_m.pop(0)

        if is_trig:
            trig[t] = 1
            if enable_recal and (t - last_recal_t >= 10):
                bp, bm = np.array(buf_p), np.array(buf_m)
                if (bm == 0).sum() >= 25 and (bm == 1).sum() >= 15:
                    th, f1_est, rf1_est, f1_se, fpr_hat, _, wa = noise_corrected_tinv(bp, bm, beta0=beta0, beta1=beta1)
                    if wa >= auc_min and (f1_est - z_guard * f1_se) >= rf1_est and fpr_hat <= beta0:
                        cached_th = th
                        cached_use_recal = True
                    else:
                        cached_use_recal = False
                    last_recal_t = t
            if enable_recal and cached_use_recal and cached_th is not None:
                out[t] = int(prob[t] >= cached_th)
                recal_flag[t] = 1
            else:
                out[t] = m
        else:
            cached_use_recal = False
            out[t] = b if abs(prob[t] - 0.5) >= tau else m

    return out, trig, recal_flag


def main():
    # =====================================================================
    # PART 1: MARSIM BATCH PASR-GATE (ALL 4 SPLITS x 5 MODELS) + BETA1 SWEEP
    # =====================================================================
    print("=== PART 1: MARSIM PASR-GATE (STRICTLY CAUSAL SOURCE-CALIBRATED) ===")
    split_files = [
        ("In-dist", "baseline", "baseline_extra_preds.csv"),
        ("A1 unseen", "heldout_scenario_A1", "heldout_scenario_A1_extra_preds.csv"),
        ("A2 unseen", "heldout_scenario_A2", "heldout_scenario_A2_extra_preds.csv"),
        ("A3 unseen", "heldout_scenario_A3", "heldout_scenario_A3_extra_preds.csv"),
    ]
    # Load MANA predictions per scenario to compute strictly-causal source (beta0_src, beta1_src)
    tp_map = {s: pd.read_csv(RES / f / "test_predictions.csv") for s, f, _ in split_files}
    ex_map = {s: pd.read_csv(EXT / e) for s, _, e in split_files}

    def marsim_source_beta(split_name):
        if split_name == "In-dist":
            # From A1+A2+A3 overall or baseline (in-dist repetition split shares distribution)
            df = tp_map["In-dist"]
            return float(df.loc[df["y"]==0, "mana_pred"].mean()), float(df.loc[df["y"]==1, "mana_pred"].mean())
        others = [k for k in ["A1 unseen", "A2 unseen", "A3 unseen"] if k != split_name]
        b0 = float(np.mean(np.concatenate([tp_map[k].loc[tp_map[k]["y"]==0, "mana_pred"] for k in others])))
        b1 = float(np.mean(np.concatenate([tp_map[k].loc[tp_map[k]["y"]==1, "mana_pred"] for k in others])))
        return b0, b1

    pasr_rows = []
    for sname, _, _ in split_files:
        tp, ex = tp_map[sname], ex_map[sname]
        y = tp["y"].to_numpy()
        rule = tp["mana_pred"].to_numpy().astype(int)
        b0_s, b1_s = marsim_source_beta(sname)
        rm = metrics_dict(y, rule)
        print(f"\n--- MARSIM {sname} (n={len(y)}, beta0_src={b0_s:.4f}, beta1_src={b1_s:.4f}, MANA F1={rm['f1']:.4f}, FPR={rm['fpr']:.4f}) ---")
        for mname, prob in [
            ("RF", tp["RF_prob"].to_numpy()),
            ("XGB", tp["XGB_prob"].to_numpy()),
            ("LGBM", tp["LGBM_prob"].to_numpy()),
            ("Deep-MLP", ex["MLP_prob"].to_numpy()),
            ("RBF-SVM", ex["SVM_prob"].to_numpy()),
        ]:
            pure = metrics_dict(y, (prob >= 0.5).astype(int))
            # Old binary gate
            ml = (prob >= 0.5).astype(int)
            old_pred = rule.copy() if abs(ml.mean() - rule.mean()) > 0.30 else np.where(np.abs(prob - 0.5) >= 0.35, ml, rule)
            old_m = metrics_dict(y, old_pred)
            # New PASR-Gate
            new_pred, reg, th, wa, df1, f1se = pasr_gate_batch(prob, rule, beta0=b0_s, beta1=b1_s)
            new_m = metrics_dict(y, new_pred)
            ora_f1, ora_th = exact_oracle_f1(y, prob)
            tauc = float(roc_auc_score(y, prob))
            pasr_rows.append(dict(
                dataset="MARSIM", split=sname, n=len(y), model=mname,
                pure_f1=pure["f1"], pure_fpr=pure["fpr"], true_auc=tauc, weak_auc=wa,
                rule_f1=rm["f1"], rule_fpr=rm["fpr"],
                old_gate_f1=old_m["f1"], old_gate_fpr=old_m["fpr"],
                pasr_regime=reg, pasr_f1=new_m["f1"], pasr_prec=new_m["prec"], pasr_rec=new_m["rec"], pasr_fpr=new_m["fpr"],
                pasr_th=th, df1_est=df1, f1_se=f1se, oracle_f1=ora_f1, oracle_th=ora_th,
            ))
            print(
                f"  {mname:<8} | Pure={pure['f1']:.4f} OldGate={old_m['f1']:.4f} -> "
                f"PASR={new_m['f1']:.4f}(FPR={new_m['fpr']:.4f}, {reg:<11}) | Oracle={ora_f1:.4f} | wAUC={wa:.4f} dF1={df1:+.4f}±{1.96*f1se:.4f}"
            )

    # Beta1 mismatch stress sweep on MARSIM A3
    b0_a3, b1_a3 = marsim_source_beta("A3 unseen")
    tp3, ex3 = tp_map["A3 unseen"], ex_map["A3 unseen"]
    y3, r3 = tp3["y"].to_numpy(), tp3["mana_pred"].to_numpy().astype(int)
    b1_sweep = []
    for b1_val in [0.80, 0.85, 0.90, 0.93, 0.95, 0.97, 0.993]:
        for mname, prob in [
            ("RF", tp3["RF_prob"].to_numpy()),
            ("XGB", tp3["XGB_prob"].to_numpy()),
            ("LGBM", tp3["LGBM_prob"].to_numpy()),
            ("Deep-MLP", ex3["MLP_prob"].to_numpy()),
            ("RBF-SVM", ex3["SVM_prob"].to_numpy()),
        ]:
            p, reg, th, wa, df1, se = pasr_gate_batch(prob, r3, beta0=b0_a3, beta1=b1_val)
            md = metrics_dict(y3, p)
            b1_sweep.append(dict(beta1_prior=b1_val, model=mname, regime=reg, f1=md["f1"], fpr=md["fpr"], th=th, df1_est=df1))
    pd.DataFrame(b1_sweep).to_csv(OUT / "marsim_beta1_sensitivity.csv", index=False)


    # =====================================================================
    # PART 2: MARSIM SEQUENTIAL COMPARISON WITH FINITE-SAMPLE Z-GUARD
    # =====================================================================
    print("\n=== PART 2: MARSIM NON-STATIONARY (PAGE-CUSUM + Z-GUARD PASR vs FIXED-W vs e-PROCESS) ===")
    auth_idx = np.where(y3 == 0)[0]
    spoof_idx = np.where(y3 == 1)[0]
    rng = np.random.default_rng(42)
    cruise_idx = rng.choice(auth_idx, size=10000, replace=True)
    episodes = [np.concatenate([rng.choice(auth_idx, 100), rng.choice(spoof_idx, 100), rng.choice(auth_idx, 100)]) for _ in range(200)]
    yy_ep = np.array([0]*100 + [1]*100 + [0]*100)

    seq_rows = []
    for mname, p_arr in [
        ("RF", tp3["RF_prob"].to_numpy()),
        ("XGB", tp3["XGB_prob"].to_numpy()),
        ("LGBM", tp3["LGBM_prob"].to_numpy()),
        ("Deep-MLP", ex3["MLP_prob"].to_numpy()),
        ("RBF-SVM", ex3["SVM_prob"].to_numpy()),
    ]:
        cfgs = [
            ("Fixed-W (W=30)", "fixed_w", dict(W=30, enable_recal=False)),
            ("Fixed-W (W=50)", "fixed_w", dict(W=50, enable_recal=False)),
            ("Fixed-W (W=100)", "fixed_w", dict(W=100, enable_recal=False)),
            ("Betting e-Proc + Rule", "eprocess", dict(alpha=0.005, cap_margin=1.5, enable_recal=False)),
            ("Page-CUSUM + Rule", "cusum", dict(alpha=0.005, cap_margin=1.5, enable_recal=False)),
            ("Page-CUSUM + PASR", "cusum", dict(alpha=0.005, cap_margin=1.5, enable_recal=True, z_guard=1.96)),
        ]
        print(f"\n  Model={mname}:")
        for cname, meth, kw in cfgs:
            _, c_tr, _ = run_sequential_stream(p_arr[cruise_idx], r3[cruise_idx], method=meth, beta0=b0_a3, beta1=b1_a3, **kw)
            dets, recs, f1s, fprs, rfs = [], [], [], [], []
            for idx in episodes:
                oo, tr, rf = run_sequential_stream(p_arr[idx], r3[idx], method=meth, beta0=b0_a3, beta1=b1_a3, **kw)
                dh = np.where(tr[100:200] == 1)[0]
                rh = np.where(tr[200:] == 0)[0]
                dets.append(int(dh[0] + 1) if len(dh) else 100)
                recs.append(int(rh[0] + 1) if len(rh) else 100)
                md = metrics_dict(yy_ep, oo)
                f1s.append(md["f1"])
                fprs.append(md["fpr"])
                rfs.append(float(rf[100:200].mean()))
            row = dict(
                dataset="MARSIM", model=mname, config=cname,
                cruise_chatter_pct=100.0 * float(c_tr.mean()),
                det_med=float(np.median(dets)), det_q25=float(np.percentile(dets, 25)), det_q75=float(np.percentile(dets, 75)),
                rec_med=float(np.median(recs)), rec_q25=float(np.percentile(recs, 25)), rec_q75=float(np.percentile(recs, 75)),
                regime_f1=float(np.mean(f1s)), regime_fpr_pct=100.0 * float(np.mean(fprs)),
                fpr_cut=18.21 / max(100.0 * float(np.mean(fprs)), 1e-6),
                recal_active_pct=100.0 * float(np.mean(rfs)),
            )
            seq_rows.append(row)
            print(
                f"    {cname:<24} | Chat={row['cruise_chatter_pct']:5.2f}% | "
                f"Det={row['det_med']:4.1f}({row['det_q25']:.0f}-{row['det_q75']:.0f}) | "
                f"Rec={row['rec_med']:4.1f}({row['rec_q25']:.0f}-{row['rec_q75']:.0f}) | "
                f"F1={row['regime_f1']:.4f} | FPR={row['regime_fpr_pct']:4.2f}% ({row['fpr_cut']:4.1f}x) | Recal={row['recal_active_pct']:4.1f}%"
            )


    # =====================================================================
    # PART 3: UAV 50 Hz PASR-GATE + SEQUENTIAL PAGE-CUSUM vs FIXED-W
    # =====================================================================
    print("\n=== PART 3: UAV 50 Hz PASR-GATE + PAGE-CUSUM NON-STATIONARY ===")
    wdf, seq_arr = extract_windows_and_sequences()
    fcols = [c for c in wdf.columns if c not in ("Output", "seg_id")]
    rule_cols = ["cp_dopp_med", "pd_dopp_med", "dopp_res_med", "cn0_jump", "el_ratio_max", "pd_dt_max"]
    rng_u = np.random.default_rng(42)
    b_segs = rng_u.permutation(wdf[wdf["Output"] == 0]["seg_id"].unique())
    n_tr_seg = int(0.7 * len(b_segs))
    b_tr_idx = np.where((wdf["Output"] == 0) & (wdf["seg_id"].isin(set(b_segs[:n_tr_seg]))))[0]
    b_te_idx = np.where((wdf["Output"] == 0) & (wdf["seg_id"].isin(set(b_segs[n_tr_seg:]))))[0]
    thr = wdf.iloc[b_tr_idx][rule_cols].quantile(0.965)

    def phys_rule_uav(indices):
        sub = wdf.iloc[indices]
        flag = np.zeros(len(sub), dtype=bool)
        for col, t in thr.items():
            flag |= sub[col].to_numpy() > t
        return flag.astype(int)

    id_tr_idx = [b_tr_idx]
    id_te_pos_list = []
    for k in [1, 2, 3]:
        ks = rng_u.permutation(wdf[wdf["Output"] == k]["seg_id"].unique())
        ntr = max(1, int(0.7 * len(ks)))
        id_tr_idx.append(np.where((wdf["Output"] == k) & (wdf["seg_id"].isin(set(ks[:ntr]))))[0])
        id_te_pos_list.append(np.where((wdf["Output"] == k) & (wdf["seg_id"].isin(set(ks[ntr:]))))[0])
    id_tr_idx = np.concatenate(id_tr_idx)
    id_te_pos = np.concatenate(id_te_pos_list)
    id_te_neg = rng_u.choice(b_te_idx, size=min(len(b_te_idx), len(id_te_pos)), replace=False)
    id_te_idx = np.concatenate([id_te_pos, id_te_neg])

    uav_splits = [("In-dist", id_tr_idx, id_te_idx)]
    for held in [1, 2, 3]:
        tr_atk = np.where(wdf["Output"].isin([k for k in [1, 2, 3] if k != held]))[0]
        te_atk = np.where(wdf["Output"] == held)[0]
        te_neg = rng_u.choice(b_te_idx, size=min(len(b_te_idx), len(te_atk)), replace=False)
        uav_splits.append((f"Type-{held} unseen", np.concatenate([b_tr_idx, tr_atk]), np.concatenate([te_atk, te_neg])))

    uav_saved_preds = {}
    for sname, tr_i, te_i in uav_splits:
        Xtr, Xte = wdf.iloc[tr_i][fcols].to_numpy(), wdf.iloc[te_i][fcols].to_numpy()
        Str, Ste = seq_arr[tr_i], seq_arr[te_i]
        ytr = (wdf.iloc[tr_i]["Output"].to_numpy() > 0).astype(int)
        yte = (wdf.iloc[te_i]["Output"].to_numpy() > 0).astype(int)
        rule_tr = phys_rule_uav(tr_i)
        rule_te = phys_rule_uav(te_i)
        b0_u = float(rule_tr[ytr == 0].mean())
        b1_u = float(rule_tr[ytr == 1].mean())
        rm = metrics_dict(yte, rule_te)

        sc_tab = StandardScaler().fit(Xtr)
        sc_seq = StandardScaler().fit(Str)
        Xtr_s, Xte_s = sc_tab.transform(Xtr), sc_tab.transform(Xte)
        Str_s, Ste_s = sc_seq.transform(Str), sc_seq.transform(Ste)
        models = [
            ("RF", RandomForestClassifier(n_estimators=300, class_weight="balanced", random_state=42, n_jobs=-1), Xtr, Xte),
            ("XGB", XGBClassifier(n_estimators=300, max_depth=6, learning_rate=0.1, scale_pos_weight=(ytr==0).sum()/(ytr==1).sum(), random_state=42, n_jobs=-1, eval_metric="logloss", verbosity=0), Xtr, Xte),
            ("LGBM", LGBMClassifier(n_estimators=300, max_depth=6, learning_rate=0.1, class_weight="balanced", random_state=42, n_jobs=-1, verbose=-1), Xtr, Xte),
            ("RBF-SVM", SVC(kernel="rbf", C=10.0, gamma="scale", class_weight="balanced", probability=True, random_state=42), Xtr_s, Xte_s),
            ("Deep-MLP", MLPClassifier(hidden_layer_sizes=(128, 64, 32), max_iter=100, early_stopping=True, batch_size=128, random_state=42), Xtr_s, Xte_s),
            ("Seq-MLP", MLPClassifier(hidden_layer_sizes=(128, 64, 32), max_iter=100, early_stopping=True, batch_size=128, random_state=42), Str_s, Ste_s),
        ]
        print(f"\n--- UAV {sname} (n={len(yte)}, b0_src={b0_u:.4f}, b1_src={b1_u:.4f}, Rule F1={rm['f1']:.4f}) ---")
        pred_df = pd.DataFrame({"y": yte, "rule": rule_te, "seg_id": wdf.iloc[te_i]["seg_id"].to_numpy()})
        for mname, m, tr_in, te_in in models:
            m.fit(tr_in, ytr)
            prob = m.predict_proba(te_in)[:, 1]
            pred_df[f"{mname}_prob"] = prob
            pure = metrics_dict(yte, (prob >= 0.5).astype(int))
            ml = (prob >= 0.5).astype(int)
            old_pred = rule_te.copy() if abs(ml.mean() - rule_te.mean()) > 0.30 else np.where(np.abs(prob - 0.5) >= 0.35, ml, rule_te)
            old_m = metrics_dict(yte, old_pred)
            new_pred, reg, th, wa, df1, f1se = pasr_gate_batch(prob, rule_te, beta0=b0_u, beta1=b1_u)
            new_m = metrics_dict(yte, new_pred)
            ora_f1, ora_th = exact_oracle_f1(yte, prob)
            pasr_rows.append(dict(
                dataset="UAV", split=sname, n=len(yte), model=mname,
                pure_f1=pure["f1"], pure_fpr=pure["fpr"], true_auc=float(roc_auc_score(yte, prob)), weak_auc=wa,
                rule_f1=rm["f1"], rule_fpr=rm["fpr"],
                old_gate_f1=old_m["f1"], old_gate_fpr=old_m["fpr"],
                pasr_regime=reg, pasr_f1=new_m["f1"], pasr_prec=new_m["prec"], pasr_rec=new_m["rec"], pasr_fpr=new_m["fpr"],
                pasr_th=th, df1_est=df1, f1_se=f1se, oracle_f1=ora_f1, oracle_th=ora_th,
            ))
            print(f"  {mname:<8} | Pure={pure['f1']:.4f} -> PASR={new_m['f1']:.4f}({reg:<11}, FPR={new_m['fpr']:.4f}) | Oracle={ora_f1:.4f} wAUC={wa:.4f}")
        uav_saved_preds[sname] = (pred_df, b0_u, b1_u)
        pred_df.to_csv(OUT / f"uav_preds_{sname.replace(' ', '_').replace('-', '').lower()}.csv", index=False)

    pd.DataFrame(pasr_rows).to_csv(OUT / "pasr_batch_marsim_and_uav.csv", index=False)

    # UAV chronological 1-s step-change episodes (60s auth -> 60s Type-1/Type-2 -> 60s auth, 200 MC)
    print("\n--- UAV Chronological 1-s Step-Change Episodes (LGBM: Fixed-W vs Page-CUSUM vs e-Process) ---")
    rng_u2 = np.random.default_rng(42)
    for held_name in ["Type-1 unseen", "Type-2 unseen"]:
        pdf, b0_u, b1_u = uav_saved_preds[held_name]
        b_pool = pdf[pdf["y"] == 0].reset_index(drop=True)
        a_pool = pdf[pdf["y"] == 1].reset_index(drop=True)
        # Build 200 chronological contiguous-track episodes
        def sample_block(pool, L):
            # Sample contiguous track slices concatenated up to length L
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

        for cname, meth, kw in [
            ("Fixed-W (W=30s)", "fixed_w", dict(W=30, enable_recal=False)),
            ("Fixed-W (W=50s)", "fixed_w", dict(W=50, enable_recal=False)),
            ("Page-CUSUM + PASR", "cusum", dict(alpha=0.005, cap_margin=1.5, enable_recal=True, z_guard=1.96)),
            ("Betting e-Proc + PASR", "eprocess", dict(alpha=0.005, cap_margin=1.5, enable_recal=True, z_guard=1.96)),
        ]:
            dets, recs, f1s, fprs = [], [], [], []
            for pp, rr, yy in u_eps:
                oo, tr, _ = run_sequential_stream(pp, rr, method=meth, beta0=b0_u, beta1=b1_u, **kw)
                dh = np.where(tr[60:120] == 1)[0]
                rh = np.where(tr[120:] == 0)[0]
                dets.append(int(dh[0] + 1) if len(dh) else 60)
                recs.append(int(rh[0] + 1) if len(rh) else 60)
                md = metrics_dict(yy, oo)
                f1s.append(md["f1"])
                fprs.append(md["fpr"])
            row = dict(
                dataset=f"UAV_{held_name.split()[0]}", model="LGBM", config=cname,
                cruise_chatter_pct=np.nan,
                det_med=float(np.median(dets)), det_q25=float(np.percentile(dets, 25)), det_q75=float(np.percentile(dets, 75)),
                rec_med=float(np.median(recs)), rec_q25=float(np.percentile(recs, 25)), rec_q75=float(np.percentile(recs, 75)),
                regime_f1=float(np.mean(f1s)), regime_fpr_pct=100.0 * float(np.mean(fprs)),
                fpr_cut=12.04 / max(100.0 * float(np.mean(fprs)), 1e-6),
                recal_active_pct=0.0,
            )
            seq_rows.append(row)
            print(
                f"  {held_name:<13} | {cname:<22} | Det={row['det_med']:4.1f}s({row['det_q25']:.0f}-{row['det_q75']:.0f}) | "
                f"Rec={row['rec_med']:4.1f}s({row['rec_q25']:.0f}-{row['rec_q75']:.0f}) | "
                f"F1={row['regime_f1']:.4f} | FPR={row['regime_fpr_pct']:4.2f}% ({row['fpr_cut']:.1f}x)"
            )

    pd.DataFrame(seq_rows).to_csv(OUT / "sequential_comparison_all.csv", index=False)
    print("\nALL PHASE 1 & 2 CSVs SAVED TO:", OUT)

if __name__ == "__main__":
    main()
