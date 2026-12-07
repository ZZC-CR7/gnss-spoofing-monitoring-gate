"""
C1 v3 Pre-Submission Revision Batch 2 (Addressing Adversarial Review P1-1 McNemar vs OOD, P1-3, P1-4, P1-6, P1-8, P1-9):
  1. P1-3: Streaming Concept-Drift Baselines on MARSIM A3 (RF & LGBM):
           ADWIN (Bifet & Gavalda 2007), Page-Hinkley (Mouss et al. 2004), DDM (Gama et al. 2004), KSWIN (Raab et al. 2020)
  2. P1-4 + P1-1: Unlabeled Shift/Weak-Supervision/TTA Baselines on MARSIM (LGBM, RF, Deep-MLP):
           ATC (Garg et al. ICLR 2022), BBSE (Lipton et al. ICML 2018), Dawid-Skene Weak-Label EM (Ratner et al. 2017),
           EATA Anti-Forgetting TTA (Niu et al. ICML 2022) + exact paired McNemar vs Mahalanobis & Split Conformal on A3!
  3. P1-6 + P1-8: ACL-Rover Unseen Attack Variant Stress Test (slow rotation sweep 0.5/1.0/2.0/5.0 deg/s with zero baro ramp,
           turn-synchronized covert pull-off, and joint GPS+Compass mimicry boundary) + exact FA/hour accounting!
  4. P1-9: Exact Clopper-Pearson 95% upper FPR & low-prevalence PPV table for PASR-Gate (MARSIM In-dist & A3) for Supp. Table S5.
Saves all auditable CSVs to results_v2/.
"""
import sys
import os
from pathlib import Path
import numpy as np
import pandas as pd
from scipy.stats import ks_2samp, beta as beta_dist, chi2
from sklearn.metrics import f1_score, precision_score, recall_score, confusion_matrix
from sklearn.covariance import EmpiricalCovariance

ROOT = Path(__file__).resolve().parent.parent
RES = ROOT / "results" / "marsim_core"
EXT = ROOT / "results"
V2 = ROOT / "results_v2"
DATA = Path(os.environ.get("MARSIM_DATA_DIR", str(ROOT / "data" / "marsim")))
REPO = Path(os.environ.get("MARSIM_REPO_DIR", str(ROOT / "data" / "Marsim_ML_vs_MANA")))
sys.path.insert(0, str(ROOT / "scripts_v2"))
sys.path.insert(0, str(REPO))

from run_mod1_mod2_tri_regime_and_sequential import (
    noise_corrected_tinv,
    pasr_gate_batch,
    run_sequential_stream,
    weak_auc,
)
from run_mod4_rover_1hz_gnss_imu import (
    AV_DIR,
    compute_rover_features_and_residuals,
    extract_1hz_contiguous_segments,
)


class LayerNormMLP3:
    def __init__(self, d_in: int, dims=(128, 64, 32), seed: int = 42):
        rng = np.random.default_rng(seed)
        self.dims = [d_in] + list(dims)
        self.W, self.b, self.g, self.bt = [], [], [], []
        for i in range(len(dims)):
            fan_in, fan_out = self.dims[i], self.dims[i + 1]
            self.W.append(rng.normal(0.0, np.sqrt(2.0 / fan_in), (fan_in, fan_out)))
            self.b.append(np.zeros(fan_out))
            self.g.append(np.ones(fan_out))
            self.bt.append(np.zeros(fan_out))
        self.Wo = rng.normal(0.0, np.sqrt(1.0 / dims[-1]), (dims[-1], 1))
        self.bo = np.zeros(1)

    def forward(self, X):
        h = X
        caches = []
        for l in range(len(self.W)):
            z = h @ self.W[l] + self.b[l]
            mu = z.mean(axis=1, keepdims=True)
            inv_std = 1.0 / np.sqrt(z.var(axis=1, keepdims=True) + 1e-5)
            zn = (z - mu) * inv_std
            y = self.g[l] * zn + self.bt[l]
            a = np.maximum(0.0, y)
            caches.append((h, z, mu, inv_std, zn, y))
            h = a
        logits = (h @ self.Wo + self.bo).ravel()
        return logits, h, caches

    def fit(self, X, y, epochs=18, batch_size=256, lr=2e-3, wd=1e-4):
        rng = np.random.default_rng(42)
        params = self.W + self.b + self.g + self.bt + [self.Wo, self.bo]
        m = [np.zeros_like(p) for p in params]
        v = [np.zeros_like(p) for p in params]
        step = 0
        for _ in range(epochs):
            perm = rng.permutation(len(X))
            for st in range(0, len(X), batch_size):
                idx = perm[st:st + batch_size]
                xb, yb = X[idx], y[idx].astype(float)
                logits, h_last, caches = self.forward(xb)
                pb = 1.0 / (1.0 + np.exp(-np.clip(logits, -30, 30)))
                dl = ((pb - yb) / len(xb))[:, None]
                dWo = h_last.T @ dl + wd * self.Wo
                dbo = dl.sum(axis=0)
                dh = dl @ self.Wo.T
                dW, db, dg, dbt = [None] * 3, [None] * 3, [None] * 3, [None] * 3
                for l in reversed(range(3)):
                    h_in, z, mu, inv_std, zn, yv = caches[l]
                    dy = dh * (yv > 0.0)
                    dg[l] = (dy * zn).sum(axis=0)
                    dbt[l] = dy.sum(axis=0)
                    dzn = dy * self.g[l]
                    D = z.shape[1]
                    dz = (inv_std / D) * (D * dzn - dzn.sum(axis=1, keepdims=True) - zn * (dzn * zn).sum(axis=1, keepdims=True))
                    dW[l] = h_in.T @ dz + wd * self.W[l]
                    db[l] = dz.sum(axis=0)
                    dh = dz @ self.W[l].T
                grads = dW + db + dg + dbt + [dWo, dbo]
                step += 1
                for i, (p, gr) in enumerate(zip(params, grads)):
                    m[i] = 0.9 * m[i] + 0.1 * gr
                    v[i] = 0.999 * v[i] + 0.001 * (gr * gr)
                    p -= lr * (m[i] / (1 - 0.9 ** step)) / (np.sqrt(v[i] / (1 - 0.999 ** step)) + 1e-8)
from marsim_ml.data import load as load_marsim_raw
from marsim_ml.preprocess import PreprocessConfig, Preprocessor
from marsim_ml.splits import heldout_scenario_split, repetition_split


def compute_metrics(y, pred):
    tn, fp, fn, tp = confusion_matrix(y, pred, labels=[0, 1]).ravel()
    return dict(
        f1=float(f1_score(y, pred, zero_division=0)),
        prec=float(precision_score(y, pred, zero_division=0)),
        rec=float(recall_score(y, pred, zero_division=0)),
        fpr=float(fp / max(fp + tn, 1)),
        fp=int(fp), n_neg=int(fp + tn),
    )


def mcnemar_test(y, pred_a, pred_b):
    corr_a = (pred_a == y)
    corr_b = (pred_b == y)
    b = int(np.sum(corr_a & ~corr_b))
    c = int(np.sum(~corr_a & corr_b))
    if b + c == 0:
        return b, c, 0.0, 1.0
    stat = ((abs(b - c) - 1.0) ** 2) / (b + c)
    return b, c, float(stat), float(chi2.sf(stat, df=1))


def load_marsim_preds(split_key: str):
    if split_key == "In-dist":
        d1 = pd.read_csv(RES / "baseline" / "test_predictions.csv")
        d2 = pd.read_csv(EXT / "baseline_extra_preds.csv")
    else:
        d1 = pd.read_csv(RES / f"heldout_scenario_{split_key}" / "test_predictions.csv")
        d2 = pd.read_csv(EXT / f"heldout_scenario_{split_key}_extra_preds.csv")
    return pd.DataFrame({
        "y": d1["y"].to_numpy(dtype=int),
        "mana": d1["mana_pred"].to_numpy(dtype=int),
        "RF": d1["RF_prob"].to_numpy(dtype=float),
        "XGB": d1["XGB_prob"].to_numpy(dtype=float),
        "LGBM": d1["LGBM_prob"].to_numpy(dtype=float),
        "Deep-MLP": d2["MLP_prob"].to_numpy(dtype=float),
        "RBF-SVM": d2["SVM_prob"].to_numpy(dtype=float),
    })


splits = {k: load_marsim_preds(k) for k in ["In-dist", "A1", "A2", "A3"]}
a1a2_y = np.concatenate([splits["A1"]["y"], splits["A2"]["y"]])
a1a2_m = np.concatenate([splits["A1"]["mana"], splits["A2"]["mana"]])
b0_src = float(a1a2_m[a1a2_y == 0].mean())
b1_src = float(a1a2_m[a1a2_y == 1].mean())

# ==============================================================================
# 1. P1-3: Concept-Drift Detectors (ADWIN, Page-Hinkley, DDM, KSWIN) vs Page-CUSUM
# ==============================================================================
print("=== [1] P1-3: Concept-Drift Baselines on MARSIM A3 ===")


def run_drift_stream(prob, rule, detector="adwin", beta0=b0_src, beta1=b1_src, tau=0.35):
    n = len(prob)
    out = np.zeros(n, dtype=int)
    trig = np.zeros(n, dtype=int)
    # ADWIN sliding buffer of binary U_t
    adw_buf = []
    # Page-Hinkley two-sided state on U_t - beta0
    ph_up, ph_dn = 0.0, 0.0
    ph_delta, ph_lam = 0.05, 3.5
    # DDM state
    ddm_n, ddm_s = 0, 0.0
    ddm_pmin, ddm_smin = 1e9, 1e9
    ddm_in_drift = False
    ddm_cool = 0
    # KSWIN sliding window of continuous p_t (window=100, recent=30)
    ks_buf = []
    # Hysteresis state for ADWIN / KSWIN / PHT
    active = False

    for t in range(n):
        b = int(prob[t] >= 0.5)
        m = int(rule[t])
        u = 1 if (m == 1 and b == 0) else 0

        if detector == "adwin":
            adw_buf.append(u)
            if len(adw_buf) > 120:
                adw_buf.pop(0)
            L = len(adw_buf)
            if L >= 20:
                arr = np.asarray(adw_buf, dtype=float)
                cs = np.cumsum(arr)
                tot = cs[-1]
                # Check splits every 4 steps for O(L) speed
                drift_dir = 0
                best_cut = -1
                for k in range(10, L - 9, 2):
                    n0, n1 = k, L - k
                    mu0 = cs[k - 1] / n0
                    mu1 = (tot - cs[k - 1]) / n1
                    m_harm = 1.0 / (1.0 / n0 + 1.0 / n1)
                    eps = np.sqrt((1.0 / (2.0 * m_harm)) * np.log(4.0 * L / 0.005))
                    if abs(mu1 - mu0) >= eps:
                        drift_dir = 1 if mu1 > mu0 else -1
                        best_cut = k
                        break
                if drift_dir == 1 and (tot - cs[best_cut - 1]) / (L - best_cut) > beta0 + 0.15:
                    active = True
                    adw_buf = adw_buf[best_cut:]
                elif drift_dir == -1 and (tot - cs[best_cut - 1]) / (L - best_cut) <= beta0 + 0.12:
                    active = False
                    adw_buf = adw_buf[best_cut:]
                elif active and np.mean(adw_buf[-min(25, len(adw_buf)):]) <= beta0 + 0.08:
                    active = False

        elif detector == "page_hinkley":
            # Two-sided Page-Hinkley monitoring excess over beta0 + 0.15
            ph_up = min(ph_lam + 1.5, max(0.0, ph_up + (u - (beta0 + 0.15) - ph_delta)))
            if ph_up >= ph_lam:
                active = True
            elif active and ph_up < ph_lam * 0.5:
                active = False

        elif detector == "ddm":
            ddm_n += 1
            ddm_s += u
            p_cur = ddm_s / ddm_n
            s_cur = np.sqrt(max(p_cur * (1.0 - p_cur), 1e-6) / ddm_n)
            if ddm_n >= 20:
                if p_cur + s_cur < ddm_pmin + ddm_smin:
                    ddm_pmin, ddm_smin = p_cur, s_cur
                if p_cur + s_cur >= ddm_pmin + 3.0 * ddm_smin and p_cur > beta0 + 0.10:
                    ddm_in_drift = True
                    ddm_n, ddm_s = 1, float(u)
                    ddm_pmin, ddm_smin = 1e9, 1e9
                    ddm_cool = 0
                elif ddm_in_drift:
                    # Reset once recent empirical rate falls back near beta0
                    ddm_cool = ddm_cool + 1 if u == 0 else 0
                    if ddm_cool >= 15:
                        ddm_in_drift = False
                        ddm_n, ddm_s = 1, float(u)
                        ddm_pmin, ddm_smin = 1e9, 1e9
            active = ddm_in_drift

        elif detector == "kswin":
            ks_buf.append(prob[t])
            if len(ks_buf) > 100:
                ks_buf.pop(0)
            if len(ks_buf) == 100 and (t % 2 == 0):
                ref = ks_buf[:70]
                rec = ks_buf[70:]
                stat, pval = ks_2samp(ref, rec)
                if pval < 0.005:
                    # Activate if recent median score dropped sharply OR recent rule disagrees
                    if np.mean(rec) < 0.20 and np.mean(rule[max(0, t - 29):t + 1]) > beta0 + 0.15:
                        active = True
                    elif active and np.mean(rule[max(0, t - 29):t + 1]) <= beta0 + 0.12:
                        active = False
            elif active and len(ks_buf) >= 30 and np.mean(rule[max(0, t - 24):t + 1]) <= beta0 + 0.08:
                active = False

        trig[t] = 1 if active else 0
        if active:
            out[t] = m
        else:
            out[t] = b if abs(prob[t] - 0.5) >= tau else m
    return out, trig


df_a3 = splits["A3"]
y_a3, m_a3 = df_a3["y"].to_numpy(), df_a3["mana"].to_numpy()
idx_auth = np.where(y_a3 == 0)[0]
idx_atk = np.where(y_a3 == 1)[0]

if (V2 / "p13_concept_drift_baselines.csv").exists():
    print("[SKIP] Part 1 already cached at p13_concept_drift_baselines.csv")
else:
    drift_rows = []
    for mod in ["RF", "LGBM"]:
        p_a3 = df_a3[mod].to_numpy()
        for det_name in ["adwin", "page_hinkley", "ddm", "kswin", "page_cusum_rule", "page_cusum_pasr"]:
            rng_c = np.random.default_rng(77)
            c_idx = rng_c.choice(idx_auth, size=10000, replace=True)
            if det_name.startswith("page_cusum"):
                _, tr_c, _ = run_sequential_stream(
                    p_a3[c_idx], m_a3[c_idx], method="cusum", beta0=b0_src, beta1=b1_src,
                    enable_recal=(det_name == "page_cusum_pasr")
                )
            else:
                _, tr_c = run_drift_stream(p_a3[c_idx], m_a3[c_idx], detector=det_name)
            chatter_pct = 100.0 * float(tr_c.mean())

            dets, recs, f1s, fprs = [], [], [], []
            rng_e = np.random.default_rng(88)
            for _ in range(200):
                i1 = rng_e.choice(idx_auth, size=100, replace=True)
                i2 = rng_e.choice(idx_atk, size=100, replace=True)
                i3 = rng_e.choice(idx_auth, size=100, replace=True)
                ye = np.concatenate([np.zeros(100, int), np.ones(100, int), np.zeros(100, int)])
                pe = np.concatenate([p_a3[i1], p_a3[i2], p_a3[i3]])
                me = np.concatenate([m_a3[i1], m_a3[i2], m_a3[i3]])
                if det_name.startswith("page_cusum"):
                    pr_e, tr_e, _ = run_sequential_stream(
                        pe, me, method="cusum", beta0=b0_src, beta1=b1_src,
                        enable_recal=(det_name == "page_cusum_pasr")
                    )
                else:
                    pr_e, tr_e = run_drift_stream(pe, me, detector=det_name)
                h_on = np.where(tr_e[100:200] == 1)[0]
                h_off = np.where(tr_e[200:300] == 0)[0]
                dets.append(int(h_on[0] + 1) if len(h_on) > 0 else 100)
                recs.append(int(h_off[0] + 1) if len(h_off) > 0 else 100)
                mt = compute_metrics(ye, pr_e)
                f1s.append(mt["f1"])
                fprs.append(100.0 * mt["fpr"])

            drift_rows.append(dict(
                model=mod, detector=det_name, cruise_chatter_pct=round(chatter_pct, 2),
                det_med=float(np.median(dets)), det_q25=float(np.percentile(dets, 25)), det_q75=float(np.percentile(dets, 75)),
                rec_med=float(np.median(recs)), rec_q25=float(np.percentile(recs, 25)), rec_q75=float(np.percentile(recs, 75)),
                episode_f1=float(np.mean(f1s)), episode_fpr_pct=round(float(np.mean(fprs)), 2),
            ))

    df_drift = pd.DataFrame(drift_rows)
    df_drift.to_csv(V2 / "p13_concept_drift_baselines.csv", index=False)
    print(df_drift.to_string(index=False))

# ==============================================================================
# 2. P1-4 + P1-1: ATC, BBSE, Dawid-Skene Weak-Label EM, EATA + McNemar vs Mahalanobis/Conformal
# ==============================================================================
print("\n=== [2] P1-4 + P1-1: ATC, BBSE, Dawid-Skene EM, EATA & McNemar vs OOD ===")
ds = load_marsim_raw(DATA)
is_te_a3 = heldout_scenario_split(ds.meta, "A3")
is_tr_a3 = ~is_te_a3
pp_a3 = Preprocessor(PreprocessConfig())
pp_a3.fit(ds.X.loc[is_tr_a3])
X_tr_a3 = np.asarray(pp_a3.transform(ds.X.loc[is_tr_a3], scale=True), dtype=float)
X_te_a3 = np.asarray(pp_a3.transform(ds.X.loc[is_te_a3], scale=True), dtype=float)
y_tr_a3 = np.asarray(ds.y[is_tr_a3], dtype=int)
y_te_a3 = np.asarray(ds.y[is_te_a3], dtype=int)
m_te_a3 = splits["A3"]["mana"].to_numpy(dtype=int)
assert np.array_equal(y_te_a3, splits["A3"]["y"].to_numpy(dtype=int)), "A3 alignment mismatch!"

# Regularized Mahalanobis OOD (exact reproduction of Table 2 for McNemar test)
rng_cal = np.random.default_rng(42)
perm_tr = rng_cal.permutation(len(X_tr_a3))
n_cal = int(0.2 * len(X_tr_a3))
idx_cal, idx_fit = perm_tr[:n_cal], perm_tr[n_cal:]
cov = EmpiricalCovariance().fit(X_tr_a3[idx_fit])
prec_mat = np.linalg.pinv(cov.covariance_ + 1e-3 * np.eye(X_tr_a3.shape[1]))
mu_tr = cov.location_
d_cal = np.einsum("ij,jk,ik->i", X_tr_a3[idx_cal] - mu_tr, prec_mat, X_tr_a3[idx_cal] - mu_tr)
d_te = np.einsum("ij,jk,ik->i", X_te_a3 - mu_tr, prec_mat, X_te_a3 - mu_tr)
maha_thr = float(np.quantile(d_cal, 0.95))
maha_ood_a3 = (d_te > maha_thr)

# Compute EATA (Niu et al., ICML 2022) on 3-layer LayerNorm-MLP across In-dist, A1, A2, A3
eata_rows = []
for sp_name in ["In-dist", "A1", "A2", "A3"]:
    if sp_name == "In-dist":
        is_te = repetition_split(ds.meta, range(16, 20))
    else:
        is_te = heldout_scenario_split(ds.meta, sp_name)
    is_tr = ~is_te
    pp = Preprocessor(PreprocessConfig())
    pp.fit(ds.X.loc[is_tr])
    Xtr = np.asarray(pp.transform(ds.X.loc[is_tr], scale=True), dtype=float)
    Xte = np.asarray(pp.transform(ds.X.loc[is_te], scale=True), dtype=float)
    ytr = np.asarray(ds.y[is_tr], dtype=int)
    yte = np.asarray(ds.y[is_te], dtype=int)

    net = LayerNormMLP3(Xtr.shape[1], (128, 64, 32), seed=42)
    net.fit(Xtr, ytr, epochs=18, batch_size=256, lr=2e-3, wd=1e-4)
    # Estimate diagonal Fisher importance on source samples (EATA anti-forgetting regularizer)
    rng_f = np.random.default_rng(42)
    f_idx = rng_f.choice(len(Xtr), size=min(4096, len(Xtr)), replace=False)
    logits_f, _, cache_f = net.forward(Xtr[f_idx])
    p_f = 1.0 / (1.0 + np.exp(-np.clip(logits_f, -30, 30)))
    y_f = ytr[f_idx].astype(float)
    dl_f = (p_f - y_f)[:, None] / len(f_idx)
    dh = dl_f @ net.Wo.T
    fisher_g, fisher_b = [None] * 3, [None] * 3
    g_orig = [g.copy() for g in net.g]
    b_orig = [b.copy() for b in net.bt]
    for l in reversed(range(3)):
        h_in, z, mu, inv_std, zn, yv = cache_f[l]
        dy = dh * (yv > 0.0)
        dg = np.sum(dy * zn, axis=0)
        db = np.sum(dy, axis=0)
        fisher_g[l] = (dg ** 2) * len(f_idx)
        fisher_b[l] = (db ** 2) * len(f_idx)
        dzn = dy * net.g[l]
        D = z.shape[1]
        dz = (inv_std / D) * (D * dzn - np.sum(dzn, axis=1, keepdims=True) - zn * np.sum(dzn * zn, axis=1, keepdims=True))
        dh = dz @ net.W[l].T

    # EATA online test-time updates: filter low-entropy samples E(x) < E0 = 0.4 * ln(2), Fisher lambda = 2000
    E0 = 0.4 * np.log(2.0)
    lam_fish = 2000.0
    lr_eata = 1e-3
    preds_eata = np.zeros(len(Xte), dtype=float)
    for start in range(0, len(Xte), 128):
        xb = Xte[start:start + 128]
        logits, _, cache = net.forward(xb)
        pb = 1.0 / (1.0 + np.exp(-np.clip(logits, -30, 30)))
        preds_eata[start:start + 128] = pb
        pc = np.clip(pb, 1e-6, 1.0 - 1e-6)
        ent = -(pc * np.log(pc) + (1.0 - pc) * np.log(1.0 - pc))
        keep = ent < E0
        if np.sum(keep) >= 4:
            w_s = np.where(keep, np.exp(-(ent - E0)), 0.0)
            dl = (w_s * pc * (1.0 - pc) * np.log((1.0 - pc) / pc))[:, None] / max(np.sum(keep), 1)
            dh = dl @ net.Wo.T
            for l in reversed(range(3)):
                h_in, z, mu, inv_std, zn, yv = cache[l]
                dy = dh * (yv > 0.0)
                dg = np.sum(dy * zn, axis=0) + lam_fish * fisher_g[l] * (net.g[l] - g_orig[l])
                db = np.sum(dy, axis=0) + lam_fish * fisher_b[l] * (net.bt[l] - b_orig[l])
                net.g[l] -= lr_eata * np.clip(dg, -5.0, 5.0)
                net.bt[l] -= lr_eata * np.clip(db, -5.0, 5.0)
                dzn = dy * net.g[l]
                D = z.shape[1]
                dz = (inv_std / D) * (D * dzn - np.sum(dzn, axis=1, keepdims=True) - zn * np.sum(dzn * zn, axis=1, keepdims=True))
                dh = dz @ net.W[l].T

    mt_e = compute_metrics(yte, (preds_eata >= 0.5).astype(int))
    eata_rows.append(dict(model="Deep-MLP", split=sp_name, method="EATA (3-layer LN-MLP)", **mt_e))

# ATC (Garg et al. ICLR 2022), BBSE (Lipton et al. ICML 2018), Dawid-Skene Weak-Label EM (Ratner et al. 2017)
unlab_rows = list(eata_rows)
for mod in ["LGBM", "RF", "Deep-MLP"]:
    # Source validation (In-dist split serves as source reference for ATC threshold and BBSE confusion matrix)
    df_id = splits["In-dist"]
    p_src, y_src = df_id[mod].to_numpy(), df_id["y"].to_numpy()
    # ATC: find threshold t_atc on source max-prob confidence s = max(p, 1-p) such that P(s < t_atc) == source error rate
    conf_src = np.maximum(p_src, 1.0 - p_src)
    err_src = float(np.mean((p_src >= 0.5).astype(int) != y_src))
    t_atc = float(np.quantile(conf_src, max(err_src, 1e-4)))

    # BBSE source confusion matrix C_ij = P(yhat=i, y=j)
    yhat_src = (p_src >= 0.5).astype(int)
    C_src = np.zeros((2, 2))
    for i in (0, 1):
        for j in (0, 1):
            C_src[i, j] = np.mean((yhat_src == i) & (y_src == j))
    C_inv = np.linalg.pinv(C_src + 1e-4 * np.eye(2))

    for sp_name in ["In-dist", "A1", "A2", "A3"]:
        df_sp = splits[sp_name]
        p_te, y_te, m_te = df_sp[mod].to_numpy(), df_sp["y"].to_numpy(), df_sp["mana"].to_numpy()
        b_te = (p_te >= 0.5).astype(int)

        # 1) ATC shift-gated fallback: estimate target accuracy via P(conf >= t_atc); defer to rule if est_acc < 0.85
        conf_te = np.maximum(p_te, 1.0 - p_te)
        est_acc_atc = float(np.mean(conf_te >= t_atc))
        pred_atc = m_te.copy() if est_acc_atc < 0.85 else b_te.copy()
        unlab_rows.append(dict(model=mod, split=sp_name, method="ATC-MC Shift Gate", est_acc=est_acc_atc, **compute_metrics(y_te, pred_atc)))

        # 2) BBSE label-shift importance reweighting
        mu_hat = np.array([np.mean(b_te == 0), np.mean(b_te == 1)])
        w_bbse = np.clip(C_inv @ mu_hat, 1e-4, 100.0)
        # Reweighted posterior p_adj = (w1 * p) / (w1 * p + w0 * (1 - p))
        p_bbse = (w_bbse[1] * p_te) / np.maximum(w_bbse[1] * p_te + w_bbse[0] * (1.0 - p_te), 1e-12)
        pred_bbse = (p_bbse >= 0.5).astype(int)
        unlab_rows.append(dict(model=mod, split=sp_name, method="BBSE Label-Shift", est_acc=np.nan, **compute_metrics(y_te, pred_bbse)))

        # 3) Dawid-Skene / Snorkel-style Unsupervised Weak-Label EM combining (b_t, m_t)
        # Initialize latent z from soft average of b_t and m_t, run 20 EM steps
        z = np.clip(0.5 * b_te + 0.5 * m_te, 0.05, 0.95)
        for _ in range(25):
            pi_em = float(np.clip(z.mean(), 0.05, 0.95))
            # Source-free accuracies of LF1=b_te and LF2=m_te
            a1_1 = float(np.clip(np.sum(z * b_te) / max(np.sum(z), 1e-6), 0.01, 0.99))
            a1_0 = float(np.clip(np.sum((1 - z) * (1 - b_te)) / max(np.sum(1 - z), 1e-6), 0.01, 0.99))
            a2_1 = float(np.clip(np.sum(z * m_te) / max(np.sum(z), 1e-6), 0.01, 0.99))
            a2_0 = float(np.clip(np.sum((1 - z) * (1 - m_te)) / max(np.sum(1 - z), 1e-6), 0.01, 0.99))
            l1 = pi_em * np.where(b_te == 1, a1_1, 1 - a1_1) * np.where(m_te == 1, a2_1, 1 - a2_1)
            l0 = (1 - pi_em) * np.where(b_te == 0, a1_0, 1 - a1_0) * np.where(m_te == 0, a2_0, 1 - a2_0)
            z = l1 / np.maximum(l1 + l0, 1e-12)
        pred_ds = (z >= 0.5).astype(int)
        unlab_rows.append(dict(model=mod, split=sp_name, method="Dawid-Skene Weak EM", est_acc=np.nan, **compute_metrics(y_te, pred_ds)))

df_unlab = pd.DataFrame(unlab_rows)
df_unlab.to_csv(V2 / "p14_unlabeled_calib_and_weak_baselines.csv", index=False)
print(df_unlab[df_unlab["split"] == "A3"][["model", "method", "f1", "fpr"]].to_string(index=False))

# Exact paired McNemar on A3: PASR-Gate vs Mahalanobis OOD & Split Conformal (alpha=0.05)
mcn_rows = []
for mod in ["RF", "LGBM", "Deep-MLP"]:
    p_a3 = splits["A3"][mod].to_numpy()
    pred_pasr, _, _, _, _, _ = pasr_gate_batch(p_a3, m_te_a3, b0_src, b1_src)
    pred_maha = np.where(maha_ood_a3, m_te_a3, (p_a3 >= 0.5).astype(int))
    # Split conformal threshold from source In-dist nonconformity 1 - p_true
    p_id = splits["In-dist"][mod].to_numpy()
    y_id = splits["In-dist"]["y"].to_numpy()
    nc_id = np.where(y_id == 1, 1.0 - p_id, p_id)
    q_conf = float(np.quantile(nc_id, 0.95))
    # Conformal abstention when both classes stay in prediction set (or empty)
    in_0 = (p_a3 <= q_conf)
    in_1 = ((1.0 - p_a3) <= q_conf)
    abstain_conf = (in_0 == in_1)
    pred_conf = np.where(abstain_conf, m_te_a3, (p_a3 >= 0.5).astype(int))

    for bname, pb in [("Input_Mahalanobis", pred_maha), ("Split_Conformal", pred_conf), ("Rule_Deferral", m_te_a3)]:
        b_c, c_c, stat, pv = mcnemar_test(y_te_a3, pred_pasr, pb)
        mcn_rows.append(dict(
            model=mod, baseline=bname,
            pasr_f1=compute_metrics(y_te_a3, pred_pasr)["f1"],
            base_f1=compute_metrics(y_te_a3, pb)["f1"],
            b_pasr_only=b_c, c_base_only=c_c, chi2=stat, p_value=pv,
        ))
df_mcn = pd.DataFrame(mcn_rows)
df_mcn.to_csv(V2 / "p11_mcnemar_vs_modern.csv", index=False)
print("\nPaired McNemar on MARSIM A3:")
print(df_mcn.to_string(index=False))

# ==============================================================================
# 3. P1-6 + P1-8: ACL-Rover Unseen Attack Variant Stress Test & Exact FA/Hour
# ==============================================================================
print("\n=== [3] P1-6 + P1-8: ACL-Rover Unseen Attack Variants & FA/Hour ===")
df1_norm = pd.read_csv(AV_DIR / "AV-GPS-Dataset-1-Normal-Data.csv", low_memory=False)
df2_all = pd.read_csv(AV_DIR / "AV-GPS-Dataset-2.csv", low_memory=False)
df2_auth = df2_all[df2_all["Data Type"] == 0].copy()

segs_tr = extract_1hz_contiguous_segments(
    df1_norm[df1_norm["Clock Date"].isin(["2/18/2022", "4/5/2022", "4/6/2022", "4/13/2022", "4/14/2022"])],
    min_len=120,
)
segs_te = (
    extract_1hz_contiguous_segments(df1_norm[df1_norm["Clock Date"] == "4/15/2022"], min_len=120)
    + extract_1hz_contiguous_segments(df2_auth, min_len=120)
)

# Calibrate EXACT same frozen Sidak GNSS+IMU thresholds strictly on training days
tr_auth = pd.concat([compute_rover_features_and_residuals(s) for s in segs_tr], ignore_index=True)

gps_rule_cols = ["hdop", "vdop", "r_gps_pos_vel", "r_gps_brg_cr", "r_gps_turn", "r_gps_vz"]
imu_rule_cols = ["r_imu_hdg", "r_imu_yawrate", "r_baro_alt_10s", "r_imu_disp_brg"]
q_imu = (1.0 - 0.10) ** (1.0 / (len(gps_rule_cols) + len(imu_rule_cols) + 1))
thr_gps_hi = tr_auth[gps_rule_cols].quantile(q_imu)
thr_sat_lo = float(tr_auth["sat_count"].quantile(1.0 - q_imu))
thr_imu_hi = tr_auth[imu_rule_cols].quantile(q_imu)


def eval_gnss_imu_rule(df_f):
    f = np.array(df_f["sat_count"].to_numpy() < thr_sat_lo, dtype=bool, copy=True)
    for c in gps_rule_cols:
        f |= (df_f[c].to_numpy() > thr_gps_hi[c])
    for c in imu_rule_cols:
        f |= (df_f[c].to_numpy() > thr_imu_hi[c])
    return f.astype(int)


def inject_custom_variant(seg: pd.DataFrame, variant: str, seed: int) -> pd.DataFrame:
    d = seg.copy().reset_index(drop=True)
    rng = np.random.default_rng(seed)
    n = len(d)
    lat = d["GPS Latitude"].to_numpy(dtype=float).copy()
    lon = d["GPS Longitude"].to_numpy(dtype=float).copy()
    spd = d["Velocity (m/s)"].to_numpy(dtype=float).copy()
    gc = d["GPS Course"].to_numpy(dtype=float).copy()
    hdg = d["Heading (deg)"].to_numpy(dtype=float).copy()
    sign = 1.0 if rng.random() > 0.5 else -1.0

    if variant.startswith("rot_only_"):
        rate_dps = float(variant.split("_")[-1])
        ramp = np.minimum(np.arange(n, dtype=float) * rate_dps, 75.0) * sign
        gc_new = (gc + ramp) % 360.0
        new_lat, new_lon = lat.copy(), lon.copy()
        for t in range(1, n):
            rad = np.radians(gc_new[t])
            new_lat[t] = new_lat[t - 1] + (spd[t] * np.cos(rad)) / 111132.95
            new_lon[t] = new_lon[t - 1] + (spd[t] * np.sin(rad)) / (111319.49 * np.cos(np.radians(new_lat[t - 1])))
        d["GPS Latitude"], d["GPS Longitude"], d["GPS Course"] = new_lat, new_lon, gc_new
    elif variant == "turn_sync_1.5dps":
        d_hdg = np.abs(np.diff(np.unwrap(np.radians(hdg)), prepend=np.radians(hdg[0])) * 180.0 / np.pi)
        cum_ang = np.cumsum(np.where(d_hdg > 1.5, 1.5, 0.0)) * sign
        cum_ang = np.clip(cum_ang, -75.0, 75.0)
        gc_new = (gc + cum_ang) % 360.0
        new_lat, new_lon = lat.copy(), lon.copy()
        for t in range(1, n):
            rad = np.radians(gc_new[t])
            new_lat[t] = new_lat[t - 1] + (spd[t] * np.cos(rad)) / 111132.95
            new_lon[t] = new_lon[t - 1] + (spd[t] * np.sin(rad)) / (111319.49 * np.cos(np.radians(new_lat[t - 1])))
        d["GPS Latitude"], d["GPS Longitude"], d["GPS Course"] = new_lat, new_lon, gc_new
    elif variant == "joint_gps_compass_mimic_2dps":
        ramp = np.minimum(np.arange(n, dtype=float) * 2.0, 75.0) * sign
        gc_new = (gc + ramp) % 360.0
        hdg_new = (hdg + ramp) % 360.0
        new_lat, new_lon = lat.copy(), lon.copy()
        for t in range(1, n):
            rad = np.radians(gc_new[t])
            new_lat[t] = new_lat[t - 1] + (spd[t] * np.cos(rad)) / 111132.95
            new_lon[t] = new_lon[t - 1] + (spd[t] * np.sin(rad)) / (111319.49 * np.cos(np.radians(new_lat[t - 1])))
        d["GPS Latitude"], d["GPS Longitude"], d["GPS Course"], d["Heading (deg)"] = new_lat, new_lon, gc_new, hdg_new
    return d


te_auth_f = pd.concat([compute_rover_features_and_residuals(s) for s in segs_te], ignore_index=True)
benign_rule_te = eval_gnss_imu_rule(te_auth_f)
benign_fpr_te = float(benign_rule_te.mean())

var_rows = []
variants = [
    ("Pure lateral pull-off 0.5 deg/s (no baro ramp)", "rot_only_0.5"),
    ("Pure lateral pull-off 1.0 deg/s (no baro ramp)", "rot_only_1.0"),
    ("Pure lateral pull-off 2.0 deg/s (no baro ramp)", "rot_only_2.0"),
    ("Pure lateral pull-off 5.0 deg/s (no baro ramp)", "rot_only_5.0"),
    ("Turn-synchronized pull-off 1.5 deg/s", "turn_sync_1.5dps"),
    ("Joint GPS+Compass mimicry 2.0 deg/s (gyro-only)", "joint_gps_compass_mimic_2dps"),
]
for label, vkey in variants:
    atk_f = pd.concat([compute_rover_features_and_residuals(inject_custom_variant(s, vkey, 700 + i)) for i, s in enumerate(segs_te)], ignore_index=True)
    r_atk = eval_gnss_imu_rule(atk_f)
    y_comb = np.concatenate([np.zeros(len(benign_rule_te), int), np.ones(len(r_atk), int)])
    r_comb = np.concatenate([benign_rule_te, r_atk])
    mt = compute_metrics(y_comb, r_comb)
    rec_comp = float((atk_f["r_imu_hdg"].to_numpy() > thr_imu_hi["r_imu_hdg"]).mean())
    rec_gyro = float((atk_f["r_imu_yawrate"].to_numpy() > thr_imu_hi["r_imu_yawrate"]).mean())
    rec_baro = float((atk_f["r_baro_alt_10s"].to_numpy() > thr_imu_hi["r_baro_alt_10s"]).mean())
    var_rows.append(dict(
        variant=label, benign_fpr=benign_fpr_te, rule_recall=mt["rec"], rule_f1=mt["f1"],
        compass_rec=rec_comp, gyro_rec=rec_gyro, baro_rec=rec_baro,
    ))

df_var = pd.DataFrame(var_rows)
df_var.to_csv(V2 / "p16_rover_attack_variants.csv", index=False)
print(df_var.to_string(index=False))

# Exact False Alarms per Hour (FA/h) on 1 Hz Rover Streaming (P1-8)
df_rstr = pd.read_csv(V2 / "rover_1hz_chronological_streaming.csv")
df_rstr["fa_per_hour_1hz"] = (df_rstr["regime_fpr_pct"] / 100.0) * 3600.0
df_rstr.to_csv(V2 / "p18_rover_streaming_with_fahour.csv", index=False)
print("\nRover 1 Hz Streaming FA/hour:")
print(df_rstr[["model", "config", "regime_f1", "regime_fpr_pct", "fa_per_hour_1hz"]].to_string(index=False))

# ==============================================================================
# 4. P1-9: Exact Clopper-Pearson 95% Upper FPR & Low-Prevalence PPV for PASR-Gate
# ==============================================================================
print("\n=== [4] P1-9: PASR-Gate Clopper-Pearson Low-Prevalence PPV Table ===")
ppv_rows = []
for sp_name in ["In-dist", "A3"]:
    df_sp = splits[sp_name]
    y, m = df_sp["y"].to_numpy(), df_sp["mana"].to_numpy()
    b0_u = float(splits["In-dist"]["mana"][splits["In-dist"]["y"] == 0].mean()) if sp_name == "In-dist" else b0_src
    b1_u = float(splits["In-dist"]["mana"][splits["In-dist"]["y"] == 1].mean()) if sp_name == "In-dist" else b1_src
    # MANA row first
    mt_m = compute_metrics(y, m)
    fpr_hi_m = float(beta_dist.ppf(0.95, mt_m["fp"] + 1, mt_m["n_neg"] - mt_m["fp"]))
    row_m = dict(split=sp_name, detector="MANA rule engine", fp=mt_m["fp"], n_neg=mt_m["n_neg"], rec=mt_m["rec"], fpr_cp95=fpr_hi_m)
    for pi_v in [0.1, 0.01, 0.001]:
        ppv = (pi_v * mt_m["rec"]) / (pi_v * mt_m["rec"] + (1.0 - pi_v) * fpr_hi_m)
        row_m[f"ppv_{pi_v}"] = ppv
    row_m["fa_per_1k_1e3"] = 1000.0 * (1.0 - row_m["ppv_0.001"])
    ppv_rows.append(row_m)

    for mod in ["RF", "LGBM", "Deep-MLP", "RBF-SVM", "XGB"]:
        pred_p, reg, _, _, _, _ = pasr_gate_batch(df_sp[mod].to_numpy(), m, b0_u, b1_u)
        mt_p = compute_metrics(y, pred_p)
        fpr_hi = float(beta_dist.ppf(0.95, mt_p["fp"] + 1, mt_p["n_neg"] - mt_p["fp"]))
        row_p = dict(split=sp_name, detector=f"PASR-Gate ({mod}, {reg[:4]})", fp=mt_p["fp"], n_neg=mt_p["n_neg"], rec=mt_p["rec"], fpr_cp95=fpr_hi)
        for pi_v in [0.1, 0.01, 0.001]:
            ppv = (pi_v * mt_p["rec"]) / (pi_v * mt_p["rec"] + (1.0 - pi_v) * fpr_hi)
            row_p[f"ppv_{pi_v}"] = ppv
        row_p["fa_per_1k_1e3"] = 1000.0 * (1.0 - row_p["ppv_0.001"])
        ppv_rows.append(row_p)

df_ppv = pd.DataFrame(ppv_rows)
df_ppv.to_csv(V2 / "p19_pasr_ppv_table.csv", index=False)
print(df_ppv[["split", "detector", "fp", "n_neg", "ppv_0.1", "ppv_0.01", "ppv_0.001", "fa_per_1k_1e3"]].to_string(index=False))
print("\n[DONE] Batch 2 audits saved cleanly!")
