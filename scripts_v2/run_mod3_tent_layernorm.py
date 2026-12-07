"""
Faithful 3-Layer LayerNorm-MLP TENT (Wang et al., ICLR 2021) in pure NumPy with exact analytical backprop.
Trains a 3-layer MLP (128-64-32, LayerNorm + ReLU) on MARSIM source splits, then adapts ONLY all three
LayerNorm affine pairs (gamma_l, beta_l) online per target mini-batch (batch_size=256) via Shannon entropy minimization.
Updates results_v2/marsim_modern_baselines_full.csv with the faithful 3-layer TENT results.
"""
import os
from pathlib import Path
import sys
import numpy as np
import pandas as pd
from scipy.special import expit
from sklearn.metrics import f1_score, precision_score, recall_score, confusion_matrix

ROOT = Path(__file__).resolve().parent.parent
RES = ROOT / "results" / "marsim_core"
OUT = ROOT / "results_v2"
REPO = Path(os.environ.get("MARSIM_REPO_DIR", str(ROOT / "data" / "Marsim_ML_vs_MANA")))
DATA = Path(os.environ.get("MARSIM_DATA_DIR", str(ROOT / "data" / "marsim")))
sys.path.insert(0, str(REPO))
from marsim_ml.data import load  # noqa: E402
from marsim_ml.preprocess import PreprocessConfig, Preprocessor  # noqa: E402
from marsim_ml.splits import heldout_scenario_split, repetition_split  # noqa: E402


class LayerNormMLP:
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
            var = z.var(axis=1, keepdims=True) + 1e-5
            inv_std = 1.0 / np.sqrt(var)
            zn = (z - mu) * inv_std
            y = self.g[l] * zn + self.bt[l]
            a = np.maximum(0.0, y)
            caches.append((h, z, mu, inv_std, zn, y))
            h = a
        logits = (h @ self.Wo + self.bo).ravel()
        return logits, h, caches

    def backward(self, dlogits, h_last, caches, update_all=True, lr=1e-3, wd=1e-4, adam_state=None):
        N = len(dlogits)
        dl = dlogits[:, None] / N
        dWo = h_last.T @ dl + (wd * self.Wo if update_all else 0.0)
        dbo = dl.sum(axis=0)
        dh = dl @ self.Wo.T

        dW, db, dg, dbt = [None]*len(self.W), [None]*len(self.W), [None]*len(self.W), [None]*len(self.W)
        for l in range(len(self.W) - 1, -1, -1):
            h_in, z, mu, inv_std, zn, y = caches[l]
            dy = dh * (y > 0.0)
            dg[l] = (dy * zn).sum(axis=0)
            dbt[l] = dy.sum(axis=0)
            dzn = dy * self.g[l]
            D = z.shape[1]
            # Exact LayerNorm backward
            dz = (inv_std / D) * (D * dzn - dzn.sum(axis=1, keepdims=True) - zn * (dzn * zn).sum(axis=1, keepdims=True))
            if update_all:
                dW[l] = h_in.T @ dz + wd * self.W[l]
                db[l] = dz.sum(axis=0)
            dh = dz @ self.W[l].T

        if update_all:
            params = self.W + self.b + self.g + self.bt + [self.Wo, self.bo]
            grads = dW + db + dg + dbt + [dWo, dbo]
        else:
            params = self.g + self.bt
            grads = dg + dbt

        adam_state["t"] += 1
        t = adam_state["t"]
        b1, b2, eps = 0.9, 0.999, 1e-8
        for i, (p, gr) in enumerate(zip(params, grads)):
            adam_state["m"][i] = b1 * adam_state["m"][i] + (1 - b1) * gr
            adam_state["v"][i] = b2 * adam_state["v"][i] + (1 - b2) * (gr * gr)
            mhat = adam_state["m"][i] / (1 - b1 ** t)
            vhat = adam_state["v"][i] / (1 - b2 ** t)
            p -= lr * mhat / (np.sqrt(vhat) + eps)

    def fit(self, X, y, epochs=18, batch_size=256, lr=2e-3):
        rng = np.random.default_rng(42)
        params = self.W + self.b + self.g + self.bt + [self.Wo, self.bo]
        st = dict(t=0, m=[np.zeros_like(p) for p in params], v=[np.zeros_like(p) for p in params])
        n = len(X)
        for _ in range(epochs):
            perm = rng.permutation(n)
            for i in range(0, n, batch_size):
                idx = perm[i : i + batch_size]
                logits, hl, caches = self.forward(X[idx])
                p = expit(logits)
                dlogits = p - y[idx]
                self.backward(dlogits, hl, caches, update_all=True, lr=lr, adam_state=st)

    def predict_proba(self, X):
        logits, _, _ = self.forward(X)
        return expit(logits)

    def adapt_tent(self, X_te, lr=1e-3, steps=1, batch_size=256):
        """Online episodic TENT updating all 3 hidden LayerNorm (gamma_l, beta_l) via entropy minimization."""
        params = self.g + self.bt
        st = dict(t=0, m=[np.zeros_like(p) for p in params], v=[np.zeros_like(p) for p in params])
        probs = np.zeros(len(X_te), dtype=float)
        for i in range(0, len(X_te), batch_size):
            xb = X_te[i : i + batch_size]
            for _ in range(steps):
                logits, hl, caches = self.forward(xb)
                p = np.clip(expit(logits), 1e-6, 1.0 - 1e-6)
                # dH/dlogit = -p*(1-p)*log(p/(1-p)) = -p*(1-p)*logit
                dlogits = -p * (1.0 - p) * np.clip(logits, -15.0, 15.0)
                self.backward(dlogits, hl, caches, update_all=False, lr=lr, adam_state=st)
            probs[i : i + batch_size] = self.predict_proba(xb)
        return probs


ds = load(DATA)
PP = dict(winsorize=True, corr_method="greedy")
splits = [
    ("In-dist", repetition_split(ds.meta, range(16, 20)), "baseline"),
    ("A1", heldout_scenario_split(ds.meta, "A1"), "heldout_scenario_A1"),
    ("A2", heldout_scenario_split(ds.meta, "A2"), "heldout_scenario_A2"),
    ("A3", heldout_scenario_split(ds.meta, "A3"), "heldout_scenario_A3"),
]

df_all = pd.read_csv(OUT / "marsim_modern_baselines_full.csv")
# Remove old BN-MLP/TENT rows and replace with faithful 3-layer LayerNorm-MLP TENT!
df_all = df_all[~df_all["method"].isin(["BN-MLP Base (pre-TENT)", "TENT Entropy Min. (BN-MLP)"])].copy()
new_rows = []

for sname, is_test, folder in splits:
    tr, te = np.where(~is_test)[0], np.where(is_test)[0]
    pp = Preprocessor(PreprocessConfig(**PP)).fit(ds.X.iloc[tr])
    Xtr = pp.transform(ds.X.iloc[tr], scale=True).to_numpy()
    Xte = pp.transform(ds.X.iloc[te], scale=True).to_numpy()
    ytr = ds.y[tr]
    yte = pd.read_csv(RES / folder / "test_predictions.csv")["y"].to_numpy()

    net = LayerNormMLP(Xtr.shape[1], dims=(128, 64, 32), seed=42)
    net.fit(Xtr, ytr, epochs=18, batch_size=256, lr=2e-3)
    p_base = net.predict_proba(Xte)
    p_tent = net.adapt_tent(Xte, lr=1e-3, steps=1, batch_size=256)

    for m_label, pr in [("LN-MLP Base (pre-TENT)", p_base), ("TENT Entropy Min. (3-layer LN-MLP)", p_tent)]:
        pred = (pr >= 0.5).astype(int)
        tn, fp, fn, tp = confusion_matrix(yte, pred, labels=[0, 1]).ravel()
        f1 = float(f1_score(yte, pred, zero_division=0))
        fpr = float(fp / max(fp + tn, 1))
        new_rows.append(dict(
            model="Deep-MLP", split=sname, method=m_label,
            f1=f1, prec=float(precision_score(yte, pred, zero_division=0)),
            rec=float(recall_score(yte, pred, zero_division=0)), fpr=fpr, ood_or_abstain_rate=np.nan,
        ))
    print(f"  MARSIM {sname:<7} | 3-Layer LN-MLP Base F1={f1_score(yte, (p_base>=0.5).astype(int)):.4f} -> TENT F1={f1_score(yte, (p_tent>=0.5).astype(int)):.4f}")

df_all = pd.concat([df_all, pd.DataFrame(new_rows)], ignore_index=True)
df_all.to_csv(OUT / "marsim_modern_baselines_full.csv", index=False)
print("Updated marsim_modern_baselines_full.csv with faithful 3-layer LayerNorm-MLP TENT!")
