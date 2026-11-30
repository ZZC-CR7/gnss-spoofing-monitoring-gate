"""
Extended Baselines on MARSIM: Deep Neural Networks (Deep-MLP) and RBF-SVM
=========================================================================
Evaluates non-tree classifiers (Deep-MLP and RBF-SVM, matching [10]) under
the exact MARSIM repetition and LOSO cross-scenario protocols, plus the
proposed label-free output-monitoring gate (delta=0.30, tau=0.35).
"""

import argparse
import io
import os
import sys
import time
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from sklearn.metrics import (
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
    roc_auc_score,
)
from sklearn.neural_network import MLPClassifier
from sklearn.svm import SVC
from statsmodels.stats.contingency_tables import mcnemar

ROOT = Path(__file__).resolve().parent.parent
PP = dict(winsorize=True, corr_method="greedy")


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Run Deep-MLP and RBF-SVM baselines on MARSIM repetition and LOSO splits."
    )
    parser.add_argument(
        "--data-dir",
        type=Path,
        default=Path(os.environ.get("MARSIM_DATA_DIR", str(ROOT / "data" / "marsim"))),
        help="Directory containing MARSIM feature/prediction CSVs (default: ./data/marsim).",
    )
    parser.add_argument(
        "--marsim-repo",
        type=Path,
        default=Path(os.environ.get("MARSIM_REPO_DIR", str(ROOT / "data" / "Marsim_ML_vs_MANA"))),
        help="Path to the Yavuz & Hangun (2026) Marsim_ML_vs_MANA benchmark repository.",
    )
    parser.add_argument(
        "--out-dir",
        type=Path,
        default=ROOT / "results",
        help="Directory to write summary CSV tables (default: ./results).",
    )
    parser.add_argument(
        "--preds-dir",
        type=Path,
        default=None,
        help="Directory to save per-sample prediction CSVs (default: <out-dir>/preds).",
    )
    return parser.parse_args()


def _import_marsim_ml(repo_dir: Path):
    if repo_dir.exists() and str(repo_dir) not in sys.path:
        sys.path.insert(0, str(repo_dir))
    try:
        from marsim_ml.data import load
        from marsim_ml.preprocess import PreprocessConfig, Preprocessor
        from marsim_ml.splits import heldout_scenario_split, repetition_split
        return load, PreprocessConfig, Preprocessor, heldout_scenario_split, repetition_split
    except ModuleNotFoundError as exc:
        raise SystemExit(
            f"Could not import 'marsim_ml' (searched {repo_dir}). "
            "Clone/extract the Yavuz & Hangun (2026) Marsim_ML_vs_MANA archive "
            "(Zenodo DOI: 10.5281/zenodo.22133265) and pass --marsim-repo <path>."
        ) from exc


def monitor_gate(prob: np.ndarray, mana: np.ndarray, delta: float = 0.30, tau: float = 0.35) -> np.ndarray:
    ml = (prob >= 0.5).astype(int)
    if abs(ml.mean() - mana.mean()) > delta:
        return mana.copy()
    return np.where(np.abs(prob - 0.5) >= tau, ml, mana)


def online_gate(prob: np.ndarray, mana: np.ndarray, W: int = 50, delta: float = 0.30, tau: float = 0.35) -> np.ndarray:
    n = len(prob)
    out = np.zeros(n, dtype=int)
    q_ml = np.zeros(W, dtype=int)
    q_mana = np.zeros(W, dtype=int)
    s_ml = 0
    s_mana = 0
    for t in range(n):
        ml = int(prob[t] >= 0.5)
        if t >= W:
            if abs(s_ml / W - s_mana / W) > delta:
                out[t] = mana[t]
            elif abs(prob[t] - 0.5) >= tau:
                out[t] = ml
            else:
                out[t] = mana[t]
            slot = t % W
            s_ml -= q_ml[slot]
            s_mana -= q_mana[slot]
            q_ml[slot] = ml
            q_mana[slot] = mana[t]
            s_ml += ml
            s_mana += mana[t]
        else:
            out[t] = ml if abs(prob[t] - 0.5) >= tau else mana[t]
            q_ml[t] = ml
            q_mana[t] = mana[t]
            s_ml += ml
            s_mana += mana[t]
    return out


def main():
    args = parse_args()
    load, PreprocessConfig, Preprocessor, heldout_scenario_split, repetition_split = _import_marsim_ml(args.marsim_repo)
    if not args.data_dir.exists():
        raise SystemExit(
            f"MARSIM data directory not found: {args.data_dir}. "
            "Download the MARSIM benchmark CSVs from Zenodo (DOI: 10.5281/zenodo.22133265) and pass --data-dir."
        )
    out_dir = args.out_dir
    preds_dir = args.preds_dir or (out_dir / "preds")
    out_dir.mkdir(parents=True, exist_ok=True)
    preds_dir.mkdir(parents=True, exist_ok=True)

    ds = load(args.data_dir)
    configs = {
        "baseline": ("repetition", None),
        "heldout_scenario_A1": ("heldout_scenario", "A1"),
        "heldout_scenario_A2": ("heldout_scenario", "A2"),
        "heldout_scenario_A3": ("heldout_scenario", "A3"),
    }

    rows = []
    a3_gating_rows = []
    for cname, (kind, scn) in configs.items():
        if kind == "repetition":
            is_test = repetition_split(ds.meta, range(16, 20))
        else:
            is_test = heldout_scenario_split(ds.meta, scn)
        tr, te = np.where(~is_test)[0], np.where(is_test)[0]

        pp = Preprocessor(PreprocessConfig(**PP)).fit(ds.X.iloc[tr])
        Xtr = pp.transform(ds.X.iloc[tr], scale=True).to_numpy()
        Xte = pp.transform(ds.X.iloc[te], scale=True).to_numpy()
        ytr, yte = ds.y[tr], ds.y[te]
        mana = ds.meta.iloc[te]["mana_pred"].to_numpy().astype(int)

        # 1. Deep-MLP (3-layer neural network: 128 -> 64 -> 32, ReLU, Adam, early stopping)
        t0 = time.perf_counter()
        mlp = MLPClassifier(
            hidden_layer_sizes=(128, 64, 32),
            activation="relu",
            solver="adam",
            alpha=1e-4,
            batch_size=256,
            max_iter=100,
            early_stopping=True,
            validation_fraction=0.1,
            n_iter_no_change=10,
            random_state=42,
        )
        mlp.fit(Xtr, ytr)
        fit_mlp = time.perf_counter() - t0
        t0 = time.perf_counter()
        p_mlp = mlp.predict_proba(Xte)[:, 1]
        us_mlp = (time.perf_counter() - t0) / len(Xte) * 1e6
        buf = io.BytesIO()
        joblib.dump(mlp, buf, compress=3)
        kb_mlp = buf.tell() / 1024

        # 2. RBF-SVM (10k stratified subsample matching benchmark [10])
        rng = np.random.default_rng(42)
        idx0 = np.where(ytr == 0)[0]
        idx1 = np.where(ytr == 1)[0]
        sub = np.concatenate([rng.choice(idx0, 5000, replace=False), rng.choice(idx1, 5000, replace=False)])
        t0 = time.perf_counter()
        svm = SVC(kernel="rbf", C=10.0, gamma="scale", class_weight="balanced", probability=True, random_state=42)
        svm.fit(Xtr[sub], ytr[sub])
        fit_svm = time.perf_counter() - t0
        t0 = time.perf_counter()
        p_svm = svm.predict_proba(Xte)[:, 1]
        us_svm = (time.perf_counter() - t0) / len(Xte) * 1e6
        buf = io.BytesIO()
        joblib.dump(svm, buf, compress=3)
        kb_svm = buf.tell() / 1024

        pd.DataFrame({
            "y": yte,
            "mana_pred": mana,
            "MLP_prob": p_mlp,
            "SVM_prob": p_svm,
        }).to_csv(preds_dir / f"{cname}_extra_preds.csv", index=False)

        if cname == "heldout_scenario_A3":
            for mname, prob in [("Deep-MLP", p_mlp), ("RBF-SVM", p_svm)]:
                b = (prob >= 0.5).astype(int)
                a3_gating_rows.extend([
                    {"config": cname, "model": mname, "strategy": "pureML", "tau": np.nan, "f1": float(f1_score(yte, b, zero_division=0))},
                    {"config": cname, "model": mname, "strategy": "tau_0.20", "tau": 0.20, "f1": float(f1_score(yte, np.where(np.abs(prob - 0.5) >= 0.20, b, mana), zero_division=0))},
                    {"config": cname, "model": mname, "strategy": "tau_0.35", "tau": 0.35, "f1": float(f1_score(yte, np.where(np.abs(prob - 0.5) >= 0.35, b, mana), zero_division=0))},
                    {"config": cname, "model": mname, "strategy": "tau_0.50", "tau": 0.50, "f1": float(f1_score(yte, np.where(np.abs(prob - 0.5) >= 0.50, b, mana), zero_division=0))},
                    {"config": cname, "model": mname, "strategy": "monitor_0.30", "tau": 0.35, "f1": float(f1_score(yte, monitor_gate(prob, mana), zero_division=0))},
                ])

        for mname, prob, us, fit_s, kb in [
            ("Deep-MLP", p_mlp, us_mlp, fit_mlp, kb_mlp),
            ("RBF-SVM", p_svm, us_svm, fit_svm, kb_svm),
        ]:
            pred = (prob >= 0.5).astype(int)
            gpred = monitor_gate(prob, mana)
            tn, fp, fn, tp_ = confusion_matrix(yte, pred, labels=[0, 1]).ravel()
            gtn, gfp, gfn, gtp = confusion_matrix(yte, gpred, labels=[0, 1]).ravel()
            auc = roc_auc_score(yte, prob)
            diff = abs(pred.mean() - mana.mean())
            a = pred == yte
            b = mana == yte
            n01 = int((a & ~b).sum())
            n10 = int((~a & b).sum())
            mc = mcnemar([[int((a & b).sum()), n01], [n10, int((~a & ~b).sum())]], exact=(n01 + n10) < 25)

            # Online W=50 check over 5 shuffles
            w50_f1s = []
            for sh in range(5):
                idx = np.random.default_rng(42 + sh).permutation(len(yte))
                op = online_gate(prob[idx], mana[idx], W=50)
                w50_f1s.append(f1_score(yte[idx], op, zero_division=0))

            r = dict(
                config=cname,
                model=mname,
                pure_f1=f1_score(yte, pred, zero_division=0),
                pure_p=precision_score(yte, pred, zero_division=0),
                pure_r=recall_score(yte, pred, zero_division=0),
                pure_fpr=fp / (fp + tn),
                auc=auc,
                r_ml=float(pred.mean()),
                r_m=float(mana.mean()),
                diff=float(diff),
                gate_f1=f1_score(yte, gpred, zero_division=0),
                gate_p=precision_score(yte, gpred, zero_division=0),
                gate_r=recall_score(yte, gpred, zero_division=0),
                gate_fpr=gfp / (gfp + gtn),
                online_w50_mean=float(np.mean(w50_f1s)),
                online_w50_std=float(np.std(w50_f1s)),
                n01=n01,
                n10=n10,
                mcnemar_stat=float(mc.statistic),
                mcnemar_p=float(mc.pvalue),
                us=float(us),
                fit_s=float(fit_s),
                size_kb=float(kb),
            )
            rows.append(r)
            print(
                f"{cname:<20} {mname:<9} pureF1={r['pure_f1']:.4f} AUC={auc:.4f} "
                f"|d|={diff:.4f} gateF1={r['gate_f1']:.4f} w50={r['online_w50_mean']:.4f} "
                f"n01={n01} n10={n10} p={mc.pvalue:.2e} us={us:.1f} kb={kb:.1f}"
            )

    pd.DataFrame(rows).to_csv(out_dir / "marsim_extra_models.csv", index=False)
    if a3_gating_rows:
        pd.DataFrame(a3_gating_rows).to_csv(out_dir / "marsim_extra_a3_gating.csv", index=False)
    print("DONE ->", out_dir / "marsim_extra_models.csv")


if __name__ == "__main__":
    main()
