"""
Cross-Platform Validation on the Public UAV GPS Spoofing Dataset (Aissou et al., 2022)
======================================================================================
Dataset: Mendeley Data DOI 10.17632/z7dj3yyzt8.3 (CC BY 4.0)
Protocol:
  1. Reconstruct chronological 50 Hz contiguous satellite-channel tracks by sorting
     on (Output, PRN, RX) and splitting contiguous dt <= 0.05 s segments.
  2. Slice non-overlapping 1.0 s (50-epoch) windows (N = 8,779 windows across 161 tracks:
     6,639 authentic, 626 Type-1, 878 Type-2, 636 Type-3).
  3. Enforce strict track-level isolation (70/30 authentic tracks) to prevent temporal leakage.
  4. Calibrate a 6-check receiver physical-consistency rule engine STRICTLY on authentic
     training tracks (96.5th percentile per check -> ~12.0% benign FPR, zero attack labels).
  5. Evaluate RF, XGB, LGBM, RBF-SVM, Deep-MLP, and raw-trajectory Seq-MLP under
     in-distribution and Leave-One-Attack-Type-Out (LOAO) shifts with the EXACT SAME
     output-monitoring gate hyperparameters from MARSIM (delta=0.30, tau=0.35).
"""

import argparse
import os
from pathlib import Path
import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import (
    confusion_matrix,
    f1_score,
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


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Run leakage-free 50 Hz UAV 1-s window benchmark across 6 model families."
    )
    parser.add_argument(
        "--raw-csv",
        type=Path,
        default=Path(
            os.environ.get(
                "UAV_RAW_CSV",
                str(ROOT / "data" / "uav" / "GPS_Data_Simplified_2D_Feature_Map.csv"),
            )
        ),
        help="Path to GPS_Data_Simplified_2D_Feature_Map.csv (Mendeley DOI: 10.17632/z7dj3yyzt8.3).",
    )
    parser.add_argument(
        "--windows-csv",
        type=Path,
        default=ROOT / "data" / "uav" / "uav_1s_windows.csv",
        help="Output path for extracted 1-s window features (used by run_gps_solutions_rigor.py).",
    )
    parser.add_argument(
        "--out-dir",
        type=Path,
        default=ROOT / "results",
        help="Directory to write uav_benchmark.csv (default: ./results).",
    )
    return parser.parse_args()


def monitor_gate(prob: np.ndarray, rule: np.ndarray, delta: float = 0.30, tau: float = 0.35) -> np.ndarray:
    ml = (prob >= 0.5).astype(int)
    if abs(ml.mean() - rule.mean()) > delta:
        return rule.copy()
    return np.where(np.abs(prob - 0.5) >= tau, ml, rule)


def online_gate(prob: np.ndarray, rule: np.ndarray, W: int = 50, delta: float = 0.30, tau: float = 0.35) -> np.ndarray:
    n = len(prob)
    out = np.zeros(n, dtype=int)
    q_ml = np.zeros(W, dtype=int)
    q_r = np.zeros(W, dtype=int)
    s_ml = 0
    s_r = 0
    for t in range(n):
        ml = int(prob[t] >= 0.5)
        if t >= W:
            if abs(s_ml / W - s_r / W) > delta:
                out[t] = rule[t]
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
            out[t] = ml if abs(prob[t] - 0.5) >= tau else rule[t]
            q_ml[t] = ml
            q_r[t] = rule[t]
            s_ml += ml
            s_r += rule[t]
    return out


def extract_windows_and_sequences(raw_csv: Path):
    df = pd.read_csv(raw_csv)
    df = df.sort_values(["Output", "PRN", "RX"]).reset_index(drop=True)
    dt = df["RX"].diff()
    new_seg = (
        (df["PRN"] != df["PRN"].shift(1))
        | (df["Output"] != df["Output"].shift(1))
        | (dt <= 0)
        | (dt > 0.05)
        | dt.isna()
    )
    df["seg_id"] = new_seg.cumsum()

    c = 299792458.0
    lam = c / 1575.42e6
    windows = []
    seq_list = []

    for sid, grp in df.groupby("seg_id"):
        if len(grp) < 50:
            continue
        out_val = int(grp["Output"].iloc[0])
        arr = grp[["DO", "PD", "RX", "TOW", "CP", "EC", "LC", "PC", "PIP", "PQP", "TCD", "CN0"]].to_numpy()
        n_win = len(arr) // 50
        for w in range(n_win):
            seg = arr[w * 50 : (w + 1) * 50]
            DO, PD, RX, TOW, CP, EC, LC, PC, PIP, PQP, TCD, CN0 = [seg[:, i] for i in range(12)]
            dt_s = np.diff(RX)
            d_pd_rate = np.diff(PD) / np.clip(dt_s, 1e-4, None)
            d_cp_rate = np.diff(CP) / np.clip(dt_s, 1e-4, None)
            pd_dopp_err = np.abs(d_pd_rate + lam * DO[1:])
            cp_dopp_err = np.abs(np.abs(d_cp_rate) - np.abs(DO[1:]))
            dt_rx_tow = RX - TOW
            pd_dt_resid = np.abs(PD - c * dt_rx_tow)
            dopp_resid = np.abs(DO - TCD)
            el_asym = np.abs(EC - LC) / (np.abs(PC) + 1e-6)
            el_ratio = (EC + LC) / (2.0 * np.abs(PC) + 1e-6)
            quad_ratio = np.abs(PQP) / (np.abs(PC) + 1e-6)
            inph_ratio = np.abs(PIP) / (np.abs(PC) + 1e-6)

            windows.append(
                dict(
                    Output=out_val,
                    seg_id=sid,
                    pd_dopp_med=np.median(pd_dopp_err),
                    pd_dopp_max=np.max(pd_dopp_err),
                    pd_dopp_std=np.std(pd_dopp_err),
                    cp_dopp_med=np.median(cp_dopp_err),
                    cp_dopp_max=np.max(cp_dopp_err),
                    cp_dopp_std=np.std(cp_dopp_err),
                    pd_dt_med=np.median(pd_dt_resid),
                    pd_dt_max=np.max(pd_dt_resid),
                    pd_dt_std=np.std(pd_dt_resid),
                    dopp_res_med=np.median(dopp_resid),
                    dopp_res_max=np.max(dopp_resid),
                    dopp_res_std=np.std(dopp_resid),
                    el_asym_med=np.median(el_asym),
                    el_asym_max=np.max(el_asym),
                    el_asym_std=np.std(el_asym),
                    el_ratio_mean=np.mean(el_ratio),
                    el_ratio_std=np.std(el_ratio),
                    el_ratio_max=np.max(el_ratio),
                    quad_med=np.median(quad_ratio),
                    quad_max=np.max(quad_ratio),
                    inph_max=np.max(inph_ratio),
                    inph_min=np.min(inph_ratio),
                    cn0_mean=np.mean(CN0),
                    cn0_std=np.std(CN0),
                    cn0_min=np.min(CN0),
                    cn0_max=np.max(CN0),
                    cn0_jump=np.max(np.abs(np.diff(CN0))),
                    dopp_mean=np.mean(DO),
                    dopp_std=np.std(DO),
                    dopp_jump=np.max(np.abs(np.diff(DO))),
                    pc_mean=np.mean(PC),
                    pc_std=np.std(PC),
                    pd_std=np.std(PD),
                )
            )
            # Downsampled 10-step (10 Hz) raw physical residual sequence (10 steps x 6 channels = 60 dims)
            # Zero session-timestamp leakage (no RX/TOW/PRN)
            step_idx = np.linspace(0, 48, 10, dtype=int)
            seq_mat = np.column_stack(
                [
                    np.log1p(pd_dopp_err[step_idx]),
                    np.log1p(cp_dopp_err[step_idx]),
                    np.log1p(dopp_resid[step_idx + 1]),
                    el_asym[step_idx + 1],
                    el_ratio[step_idx + 1],
                    CN0[step_idx + 1] - CN0[0],
                ]
            ).ravel()
            seq_list.append(seq_mat)

    wdf = pd.DataFrame(windows)
    seq_arr = np.vstack(seq_list)
    return wdf, seq_arr


def main():
    args = parse_args()
    if not args.raw_csv.exists():
        raise SystemExit(
            f"UAV raw CSV not found: {args.raw_csv}. "
            "Download GPS_Data_Simplified_2D_Feature_Map from Mendeley Data "
            "(DOI: 10.17632/z7dj3yyzt8.3), export to CSV, and pass --raw-csv <path>."
        )
    args.out_dir.mkdir(parents=True, exist_ok=True)
    args.windows_csv.parent.mkdir(parents=True, exist_ok=True)

    wdf, seq_arr = extract_windows_and_sequences(args.raw_csv)
    wdf.to_csv(args.windows_csv, index=False)
    print(f"Saved {len(wdf)} 1-s windows -> {args.windows_csv}")
    fcols = [c for c in wdf.columns if c not in ("Output", "seg_id")]
    rule_cols = ["cp_dopp_med", "pd_dopp_med", "dopp_res_med", "cn0_jump", "el_ratio_max", "pd_dt_max"]

    rng = np.random.default_rng(42)
    b_segs = rng.permutation(wdf[wdf["Output"] == 0]["seg_id"].unique())
    n_tr_seg = int(0.7 * len(b_segs))
    b_tr_segs = set(b_segs[:n_tr_seg])
    b_te_segs = set(b_segs[n_tr_seg:])

    b_tr_mask = (wdf["Output"] == 0) & (wdf["seg_id"].isin(b_tr_segs))
    b_te_mask = (wdf["Output"] == 0) & (wdf["seg_id"].isin(b_te_segs))
    b_tr_idx = np.where(b_tr_mask)[0]
    b_te_idx = np.where(b_te_mask)[0]

    # Calibrate 6-check receiver physics rules STRICTLY on authentic training tracks
    thr = wdf.iloc[b_tr_idx][rule_cols].quantile(0.965)

    def phys_rule(indices):
        sub = wdf.iloc[indices]
        flag = np.zeros(len(sub), dtype=bool)
        for col, t in thr.items():
            flag |= sub[col].to_numpy() > t
        return flag.astype(int)

    print("Physics rule benign test FPR:", round(float(phys_rule(b_te_idx).mean()), 4))
    for k in [1, 2, 3]:
        k_idx = np.where(wdf["Output"] == k)[0]
        print(f"Physics rule Recall Type-{k} (n={len(k_idx)}): {phys_rule(k_idx).mean():.4f}")

    # In-dist split by seg_id across all 3 attack types
    id_tr_idx = [b_tr_idx]
    id_te_pos_list = []
    for k in [1, 2, 3]:
        ks = rng.permutation(wdf[wdf["Output"] == k]["seg_id"].unique())
        ntr = max(1, int(0.7 * len(ks)))
        id_tr_idx.append(np.where((wdf["Output"] == k) & (wdf["seg_id"].isin(set(ks[:ntr]))))[0])
        id_te_pos_list.append(np.where((wdf["Output"] == k) & (wdf["seg_id"].isin(set(ks[ntr:]))))[0])
    id_tr_idx = np.concatenate(id_tr_idx)
    id_te_pos = np.concatenate(id_te_pos_list)
    id_te_neg = rng.choice(b_te_idx, size=min(len(b_te_idx), len(id_te_pos)), replace=False)
    id_te_idx = np.concatenate([id_te_pos, id_te_neg])

    splits = [("In-dist", id_tr_idx, id_te_idx)]
    for held in [1, 2, 3]:
        tr_atk = np.where(wdf["Output"].isin([k for k in [1, 2, 3] if k != held]))[0]
        te_atk = np.where(wdf["Output"] == held)[0]
        te_neg = rng.choice(b_te_idx, size=min(len(b_te_idx), len(te_atk)), replace=False)
        splits.append((f"Type-{held} unseen", np.concatenate([b_tr_idx, tr_atk]), np.concatenate([te_atk, te_neg])))

    rows = []
    for sname, tr_i, te_i in splits:
        Xtr = wdf.iloc[tr_i][fcols].to_numpy()
        Xte = wdf.iloc[te_i][fcols].to_numpy()
        Str, Ste = seq_arr[tr_i], seq_arr[te_i]
        ytr = (wdf.iloc[tr_i]["Output"].to_numpy() > 0).astype(int)
        yte = (wdf.iloc[te_i]["Output"].to_numpy() > 0).astype(int)
        rule_te = phys_rule(te_i)
        rule_f1 = f1_score(yte, rule_te, zero_division=0)

        sc_tab = StandardScaler().fit(Xtr)
        Xtr_s, Xte_s = sc_tab.transform(Xtr), sc_tab.transform(Xte)
        sc_seq = StandardScaler().fit(Str)
        Str_s, Ste_s = sc_seq.transform(Str), sc_seq.transform(Ste)

        models = [
            ("RF", RandomForestClassifier(n_estimators=300, class_weight="balanced", random_state=42, n_jobs=-1), Xtr, Xte),
            (
                "XGB",
                XGBClassifier(
                    n_estimators=300,
                    max_depth=6,
                    learning_rate=0.1,
                    scale_pos_weight=(ytr == 0).sum() / (ytr == 1).sum(),
                    random_state=42,
                    n_jobs=-1,
                    eval_metric="logloss",
                    verbosity=0,
                ),
                Xtr,
                Xte,
            ),
            ("LGBM", LGBMClassifier(n_estimators=300, max_depth=6, learning_rate=0.1, class_weight="balanced", random_state=42, n_jobs=-1, verbose=-1), Xtr, Xte),
            ("RBF-SVM", SVC(kernel="rbf", C=10.0, gamma="scale", class_weight="balanced", probability=True, random_state=42), Xtr_s, Xte_s),
            ("Deep-MLP", MLPClassifier(hidden_layer_sizes=(128, 64, 32), max_iter=100, early_stopping=True, batch_size=128, random_state=42), Xtr_s, Xte_s),
            ("Seq-MLP", MLPClassifier(hidden_layer_sizes=(128, 64, 32), max_iter=100, early_stopping=True, batch_size=128, random_state=42), Str_s, Ste_s),
        ]

        print(f"\n=== {sname} (n_test={len(yte)}, rule F1={rule_f1:.4f}, r_M={rule_te.mean():.4f}) ===")
        for mname, m, tr_in, te_in in models:
            m.fit(tr_in, ytr)
            prob = m.predict_proba(te_in)[:, 1]
            pred = (prob >= 0.5).astype(int)
            gpred = monitor_gate(prob, rule_te, delta=0.30, tau=0.35)
            w50_f1s = []
            for sh in range(5):
                perm = np.random.default_rng(42 + sh).permutation(len(yte))
                op = online_gate(prob[perm], rule_te[perm], W=50, delta=0.30, tau=0.35)
                w50_f1s.append(f1_score(yte[perm], op, zero_division=0))

            r = dict(
                setting=sname,
                n_test=len(yte),
                model=mname,
                rule_f1=rule_f1,
                pure_f1=f1_score(yte, pred, zero_division=0),
                auc=roc_auc_score(yte, prob),
                r_ml=float(pred.mean()),
                r_m=float(rule_te.mean()),
                diff=float(abs(pred.mean() - rule_te.mean())),
                gate_f1=f1_score(yte, gpred, zero_division=0),
                w50_mean=float(np.mean(w50_f1s)),
                w50_std=float(np.std(w50_f1s)),
            )
            rows.append(r)
            print(
                f"  {mname:<9} pureF1={r['pure_f1']:.4f} AUC={r['auc']:.4f} "
                f"|d|={r['diff']:.4f} gateF1={r['gate_f1']:.4f} w50={r['w50_mean']:.4f}"
            )

    pd.DataFrame(rows).to_csv(args.out_dir / "uav_benchmark.csv", index=False)
    print("\nSAVED ->", args.out_dir / "uav_benchmark.csv")


if __name__ == "__main__":
    main()
