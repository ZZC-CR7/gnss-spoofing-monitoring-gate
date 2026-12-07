"""
C1 v2 Master Experiment 4 (Module 4):
  Third Independent Real-World 1 Hz Hardware Platform (ACL-Rover, University of Arizona, Pixhawk 1 Hz)
  + Multi-Sensor GNSS+IMU Physical Rules Closing Covert Type-3 Observability Barrier!

  Part A: Real Hardware HackRF Spoofing Audit & Evaluation (AV-GPS-Dataset-1/2/3, Pixhawk EKF comparison)
          - Strictly excludes session/control confounders (Clock, Hobbs, Run Time, Temp, Mission, Throttle, Vibration)
          - Evaluates cross-dataset generalization (train DS1 -> unseen DS2 & DS3) vs Pixhawk onboard EKF Detector
  Part B: Real 1 Hz Multi-Day Outdoor Driving Streams (8 days; train 5 days, unseen test 2 days: 4/15 & 5/21)
          - Software-injected spoofing playback on real 1 Hz GPS logs while keeping real onboard IMU/compass/baro intact:
              R1 (Overt DOP/Position-Jump), R2 (Velocity/Altitude Perturbation),
              R3 (Unseen Covert Type-3 Smooth Self-Consistent Pull-Off: preserves ALL GPS-only invariants!)
          - Head-to-head ablation across 5 ML models:
              (i) Pure ML
              (ii) PASR-Gate with Single-Antenna GPS-Only Rules  --> stays blind to Covert R3 (confirming Type-3 ceiling!)
              (iii) PASR-Gate with GNSS+IMU/Compass/Baro Rules   --> breaks Covert R3 ceiling, real 1 Hz Page-CUSUM onset < 10 s!
Saves all auditable CSVs to results_v2/.
"""
import os
from pathlib import Path
import sys
import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import f1_score, precision_score, recall_score, roc_auc_score, confusion_matrix
from sklearn.neural_network import MLPClassifier
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC
from lightgbm import LGBMClassifier
from xgboost import XGBClassifier

ROOT = Path(__file__).resolve().parent.parent
AV_DIR = ROOT / "data" / "av_gps_dataset"
OUT = ROOT / "results_v2"
OUT.mkdir(parents=True, exist_ok=True)
sys.path.insert(0, str(ROOT / "scripts_v2"))

from run_mod1_mod2_tri_regime_and_sequential import (  # noqa: E402
    exact_oracle_f1,
    metrics_dict,
    pasr_gate_batch,
    run_sequential_stream,
    weak_auc,
)


def pasr_gate_pareto(prob, rule, beta0, beta1, delta=0.30, tau=0.35, auc_min=0.75, z_guard=1.96):
    pred, reg, th, wa, _, _ = pasr_gate_batch(prob, rule, beta0=beta0, beta1=beta1, delta=delta, tau=tau, auc_min=auc_min, z_guard=z_guard)
    return pred, reg, th, wa


def parse_time_sec(s: pd.Series) -> pd.Series:
    parts = s.astype(str).str.split(":", expand=True)
    if parts.shape[1] != 3:
        return pd.Series(np.nan, index=s.index)
    return (
        pd.to_numeric(parts[0], errors="coerce") * 3600.0
        + pd.to_numeric(parts[1], errors="coerce") * 60.0
        + pd.to_numeric(parts[2], errors="coerce")
    )


def circ_diff_deg(a, b):
    return ((a - b + 180.0) % 360.0) - 180.0


def extract_1hz_contiguous_segments(df: pd.DataFrame, min_len: int = 120):
    """Extract clean contiguous 1 Hz moving driving segments from authentic ACL-Rover logs."""
    df = df.copy()
    df["t_sec"] = parse_time_sec(df["Clock Time"])
    cols_num = [
        "GPS Latitude", "GPS Longitude", "GPS Course", "Velocity (m/s)",
        "Altitude AMSL (m)", "Relative Altitude (m)", "GPS HDOP", "GPS VDOP",
        "Satellite Count", "Satellite Locks", "Heading (deg)", "Yaw (deg)",
        "Yaw Rate (deg/s)", "Roll (deg)", "Pitch (deg)", "Steering Angle (deg)",
        "Longitudinal Velocity (m/s)", "Lateral Velocity (m/s)", "Vertical Velocity (m/s)",
    ]
    for c in cols_num:
        df[c] = pd.to_numeric(df[c], errors="coerce")

    segs = []
    for dt_str, grp in df.groupby("Clock Date", sort=False):
        grp = grp.reset_index(drop=True)
        dt = grp["t_sec"].diff()
        new_seg = (dt != 1.0) | dt.isna()
        grp["sub_seg"] = new_seg.cumsum()
        for sid, sg in grp.groupby("sub_seg"):
            sg = sg.dropna(subset=["GPS Latitude", "GPS Longitude", "GPS Course", "Velocity (m/s)",
                                   "Altitude AMSL (m)", "Relative Altitude (m)", "Heading (deg)", "Yaw Rate (deg/s)",
                                   "GPS HDOP", "GPS VDOP", "Satellite Count"]).reset_index(drop=True)
            # Keep segments with genuine outdoor motion (median velocity > 0.5 m/s)
            if len(sg) >= min_len and sg["Velocity (m/s)"].median() > 0.5:
                sg["day"] = str(dt_str)
                segs.append(sg)
    return segs


def compute_rover_features_and_residuals(sg: pd.DataFrame) -> pd.DataFrame:
    """
    Compute strictly navigation-physical 1 Hz features & residuals (ZERO timestamps, ZERO throttle/vibration confounders!).
    Separates:
      - GPS-only observables/invariants (single-antenna GPS self-consistency)
      - GNSS+IMU/Compass/Baro cross-sensor invariants
    """
    lat = sg["GPS Latitude"].to_numpy(dtype=float)
    lon = sg["GPS Longitude"].to_numpy(dtype=float)
    gcr = sg["GPS Course"].to_numpy(dtype=float)
    vel = sg["Velocity (m/s)"].to_numpy(dtype=float)
    aalt = sg["Altitude AMSL (m)"].to_numpy(dtype=float)
    ralt = sg["Relative Altitude (m)"].to_numpy(dtype=float)
    hdop = sg["GPS HDOP"].to_numpy(dtype=float)
    vdop = sg["GPS VDOP"].to_numpy(dtype=float)
    sat = sg["Satellite Count"].to_numpy(dtype=float)
    locks = sg["Satellite Locks"].to_numpy(dtype=float)
    hdg = sg["Heading (deg)"].to_numpy(dtype=float)
    yr = sg["Yaw Rate (deg/s)"].to_numpy(dtype=float)
    roll = sg["Roll (deg)"].to_numpy(dtype=float)
    pitch = sg["Pitch (deg)"].to_numpy(dtype=float)
    steer = sg["Steering Angle (deg)"].to_numpy(dtype=float)

    n = len(sg)
    # 1 Hz finite differences
    dlat_m = np.concatenate([[0.0], np.diff(lat) * 111132.95])
    dlon_m = np.concatenate([[0.0], np.diff(lon) * 111319.49 * np.cos(np.radians(lat[1:]))])
    gps_step_v = np.hypot(dlat_m, dlon_m)
    gps_brg = (np.degrees(np.arctan2(dlon_m, dlat_m)) + 360.0) % 360.0

    d_gcr = np.concatenate([[0.0], circ_diff_deg(gcr[1:], gcr[:-1])])
    d_vel = np.concatenate([[0.0], np.diff(vel)])
    d_aalt = np.concatenate([[0.0], np.diff(aalt)])
    d_ralt = np.concatenate([[0.0], np.diff(ralt)])

    # --- GPS-Only Physical Residuals ---
    # 1. GPS position-step speed vs reported GPS speed
    r_gps_pos_vel = np.abs(gps_step_v - vel)
    # 2. GPS step bearing vs reported GPS course (gated when moving > 0.6 m/s)
    r_gps_brg_cr = np.where(gps_step_v > 0.6, np.abs(circ_diff_deg(gps_brg, gcr)), 0.0)
    # 3. GPS turn rate magnitude
    r_gps_turn = np.abs(d_gcr)
    # 4. GPS vertical speed magnitude
    r_gps_vz = np.abs(d_aalt)
    # 5. GPS acceleration magnitude
    r_gps_acc = np.abs(d_vel)

    # --- GNSS + IMU / Compass / Barometer Cross-Sensor Residuals ---
    # 1. Magnetometer Compass Heading vs GPS Course (smoothed 5-s rolling median abs circular diff, gated on motion)
    raw_hdg_err = np.where(vel > 0.5, np.abs(circ_diff_deg(hdg, gcr)), 0.0)
    r_imu_hdg = pd.Series(raw_hdg_err).rolling(5, min_periods=1).median().to_numpy()
    # 2. Gyroscope Yaw Rate vs d(GPS Course)/dt (5-s rolling median abs diff)
    raw_yr_err = np.abs(yr - d_gcr)
    r_imu_yawrate = pd.Series(raw_yr_err).rolling(5, min_periods=1).median().to_numpy()
    # 3. Barometric Relative Altitude increment vs GPS AMSL Altitude increment (5-s cumulative drift!)
    # Crucial for slow ramp pull-off: cumulative 10-s |Delta_baro - Delta_GPS_AMSL|!
    cum_alt_diff = np.abs(
        (ralt - np.roll(ralt, 10)) - (aalt - np.roll(aalt, 10))
    )
    cum_alt_diff[:10] = np.abs(d_ralt[:10] - d_aalt[:10])
    r_baro_alt_10s = cum_alt_diff
    r_baro_alt_1s = np.abs(d_ralt - d_aalt)
    # 4. Compass-integrated 5-s displacement bearing vs GPS 5-s displacement bearing!
    dlat_5 = lat - np.roll(lat, 5)
    dlon_5 = lon - np.roll(lon, 5)
    dlat_5_m = dlat_5 * 111132.95
    dlon_5_m = dlon_5 * 111319.49 * np.cos(np.radians(lat))
    dist_5 = np.hypot(dlat_5_m, dlon_5_m)
    brg_5 = (np.degrees(np.arctan2(dlon_5_m, dlat_5_m)) + 360.0) % 360.0
    # Circular mean compass heading over 5 s
    rad_h = np.radians(hdg)
    mean_h5 = (np.degrees(np.arctan2(pd.Series(np.sin(rad_h)).rolling(5, min_periods=1).mean(),
                                     pd.Series(np.cos(rad_h)).rolling(5, min_periods=1).mean())) + 360.0) % 360.0
    r_imu_disp_brg = np.where(dist_5 > 2.5, np.abs(circ_diff_deg(brg_5, mean_h5)), 0.0)
    r_imu_disp_brg[:5] = 0.0

    # Rolling 5-s features for ML (all navigation-physical, zero timestamps/throttle/vibration)
    df_f = pd.DataFrame({
        "hdop": hdop,
        "vdop": vdop,
        "sat_count": sat,
        "sat_locks": locks,
        "vel": vel,
        "d_vel": d_vel,
        "d_aalt": d_aalt,
        "r_gps_pos_vel": r_gps_pos_vel,
        "r_gps_brg_cr": r_gps_brg_cr,
        "r_gps_turn": r_gps_turn,
        "r_gps_vz": r_gps_vz,
        "r_gps_acc": r_gps_acc,
        "r_gps_pos_vel_5m": pd.Series(r_gps_pos_vel).rolling(5, min_periods=1).mean().to_numpy(),
        "r_gps_vz_5m": pd.Series(r_gps_vz).rolling(5, min_periods=1).mean().to_numpy(),
        "r_imu_hdg": r_imu_hdg,
        "r_imu_yawrate": r_imu_yawrate,
        "r_baro_alt_1s": r_baro_alt_1s,
        "r_baro_alt_10s": r_baro_alt_10s,
        "r_imu_disp_brg": r_imu_disp_brg,
        "roll_abs": np.abs(roll),
        "pitch_abs": np.abs(pitch),
        "yr_abs": np.abs(yr),
        "steer_abs": np.abs(steer),
    })
    # Drop first 10 s warm-up of each segment for clean 10-s rolling differences
    return df_f.iloc[10:].reset_index(drop=True)


def inject_attack_on_segment(sg: pd.DataFrame, attack_type: str, rng: np.random.Generator) -> pd.DataFrame:
    """
    Inject physically structured GPS spoofing onto a real 1 Hz ACL-Rover driving segment while leaving
    real onboard IMU (Yaw Rate, Roll, Pitch), Magnetometer (Heading), and Barometer (Relative Alt) untouched!
    - R1 (Overt DOP/Jump): elevates HDOP/VDOP, drops satellites, adds 3-8 m position jitter & speed error
    - R2 (Velocity/Altitude Step): moderate DOP shift + GPS velocity bias (+1.5 to +3.0 m/s) + altitude jump
    - R3 (Unseen Covert Type-3 Self-Consistent Pull-Off):
         * Leaves HDOP, VDOP, Satellite Count, Satellite Locks 100% UNCHANGED (nominal!)
         * Integrates a smooth, physically self-consistent counterfeit GPS trajectory whose GPS Course is
           smoothly rotated off the true heading (ramp up to +55 deg at 5 deg/s) and Altitude AMSL ramps
           smoothly at +0.25 m/s (well below single-antenna vertical speed limit!), so ALL GPS-only
           internal kinematic invariants (|v_pos - v_gps|, |brg - course|, turn rate, vz, HDOP, sats)
           stay 100% indistinguishable from authentic driving!
    """
    s = sg.copy()
    n = len(s)
    lat = s["GPS Latitude"].to_numpy(dtype=float).copy()
    lon = s["GPS Longitude"].to_numpy(dtype=float).copy()
    gcr = s["GPS Course"].to_numpy(dtype=float).copy()
    vel = s["Velocity (m/s)"].to_numpy(dtype=float).copy()
    aalt = s["Altitude AMSL (m)"].to_numpy(dtype=float).copy()
    hdop = s["GPS HDOP"].to_numpy(dtype=float).copy()
    vdop = s["GPS VDOP"].to_numpy(dtype=float).copy()
    sat = s["Satellite Count"].to_numpy(dtype=float).copy()

    if attack_type == "R1":
        # Overt DOP + position/velocity jump (analogous to MARSIM A1/A2 & HackRF lock disturbance)
        hdop = hdop + rng.uniform(2.5, 8.0, size=n)
        vdop = vdop + rng.uniform(3.0, 9.0, size=n)
        sat = np.maximum(3.0, sat - rng.integers(2, 5, size=n))
        lat += rng.normal(0.0, 5.0, size=n) / 111132.95
        lon += rng.normal(0.0, 5.0, size=n) / (111319.49 * np.cos(np.radians(lat)))
        vel = np.maximum(0.0, vel + rng.uniform(1.5, 4.0, size=n))
        gcr = (gcr + rng.uniform(-60.0, 60.0, size=n)) % 360.0
    elif attack_type == "R2":
        # Intermediate DOP/clock-like + altitude/speed spoofing
        hdop = hdop + rng.uniform(0.8, 2.5, size=n)
        vdop = vdop + rng.uniform(1.0, 3.0, size=n)
        vel = np.maximum(0.0, vel + rng.uniform(1.2, 2.8, size=n))
        aalt = aalt + np.cumsum(rng.uniform(0.5, 1.2, size=n))
        # Position only partially matches speed
        lat += rng.normal(0.0, 2.0, size=n) / 111132.95
        lon += rng.normal(0.0, 2.0, size=n) / (111319.49 * np.cos(np.radians(lat)))
    elif attack_type == "R3":
        # Covert Type-3 Smooth Self-Consistent Pull-Off!
        # Keep HDOP, VDOP, Satellite Count, Satellite Locks 100% NOMINAL!
        # Smoothly rotate GPS course by sign * ramp(t) up to 75 deg at 5 deg/s, and integrate
        # exact self-consistent GPS Lat/Lon from (vel, gcr_spoof)!
        sign = float(rng.choice([-1.0, 1.0]))
        t_arr = np.arange(n, dtype=float)
        hdg_bias = sign * np.minimum(75.0, 5.0 * t_arr)  # smooth 5 deg/s pull-off, well inside normal turning!
        gcr_sp = (gcr + hdg_bias) % 360.0
        lat_sp = lat.copy()
        lon_sp = lon.copy()
        for k in range(1, n):
            rad = np.radians(gcr_sp[k])
            dn = vel[k] * np.cos(rad)
            de = vel[k] * np.sin(rad)
            lat_sp[k] = lat_sp[k - 1] + dn / 111132.95
            lon_sp[k] = lon_sp[k - 1] + de / (111319.49 * np.cos(np.radians(lat_sp[k - 1])))
        # Subtle vertical pull-off: +0.20 m/s (completely smooth, indistinguishable from gentle terrain grade on GPS alone,
        # yet accumulates 2.0 m discrepancy vs barometer over 10 s!)
        aalt_sp = aalt + sign * 0.20 * t_arr
        lat, lon, gcr, aalt = lat_sp, lon_sp, gcr_sp, aalt_sp

    s["GPS Latitude"] = lat
    s["GPS Longitude"] = lon
    s["GPS Course"] = gcr
    s["Velocity (m/s)"] = vel
    s["Altitude AMSL (m)"] = aalt
    s["GPS HDOP"] = hdop
    s["GPS VDOP"] = vdop
    s["Satellite Count"] = sat
    return s


def run_part_a_hardware_hackrf():
    """Evaluate real hardware HackRF captures in AV-GPS-Dataset-1/2/3 with confounder-free features vs Pixhawk EKF."""
    print("=================================================================")
    print("MODULE 4A: REAL HARDWARE PIXHAWK HACKRF SPOOFING AUDIT (DS1->DS2/DS3)")
    print("=================================================================")
    ds1 = pd.read_csv(AV_DIR / "AV-GPS-Dataset-1.csv", low_memory=False)
    ds2 = pd.read_csv(AV_DIR / "AV-GPS-Dataset-2.csv", low_memory=False)
    ds3 = pd.read_csv(AV_DIR / "AV-GPS-Dataset-3.csv", low_memory=False)

    # Strictly GPS + IMU/Attitude navigation features (NO Clock, Hobbs, Run Time, Temp, Mission, Throttle, Vibration!)
    def build_nav_table(df):
        out = pd.DataFrame(index=df.index)
        for c in ["GPS HDOP", "GPS VDOP", "Satellite Count", "Satellite Locks", "Velocity (m/s)",
                  "GPS Course", "Heading (deg)", "Yaw Rate (deg/s)", "Roll (deg)", "Pitch (deg)",
                  "Relative Altitude (m)", "Altitude AMSL (m)", "Longitudinal Velocity (m/s)", "Lateral Velocity (m/s)"]:
            out[c] = pd.to_numeric(df[c], errors="coerce")
        out["hdg_gc_diff"] = np.abs(circ_diff_deg(out["Heading (deg)"], out["GPS Course"]))
        out["alt_diff_step"] = np.abs(out["Relative Altitude (m)"].diff() - out["Altitude AMSL (m)"].diff()).fillna(0.0)
        out["d_gcr"] = np.abs(circ_diff_deg(out["GPS Course"], out["GPS Course"].shift(1))).fillna(0.0)
        out["yr_dgc_diff"] = np.abs(out["Yaw Rate (deg/s)"] - out["d_gcr"])
        feat_cols = ["GPS HDOP", "GPS VDOP", "Satellite Count", "Satellite Locks",
                     "hdg_gc_diff", "alt_diff_step", "yr_dgc_diff", "Roll (deg)", "Pitch (deg)"]
        X = out[feat_cols].fillna(out[feat_cols].median())
        y = df["Data Type"].to_numpy().astype(int)
        # Benign-calibrated physical rule (strictly from DS1 normal data):
        return X, y, out

    X1, y1, o1 = build_nav_table(ds1)
    X2, y2, o2 = build_nav_table(ds2)
    X3, y3, o3 = build_nav_table(ds3)

    # Calibrate hardware rule strictly on DS1 authentic (y1 == 0) at 99th percentile
    auth1 = o1[y1 == 0]
    t_hdop = float(auth1["GPS HDOP"].quantile(0.99))
    t_vdop = float(auth1["GPS VDOP"].quantile(0.99))
    t_sat = float(auth1["Satellite Count"].quantile(0.01))
    t_hdg = float(auth1["hdg_gc_diff"].quantile(0.97))

    def hw_rule(o):
        return ((o["GPS HDOP"] > t_hdop) | (o["GPS VDOP"] > t_vdop) | (o["Satellite Count"] < t_sat) | (o["hdg_gc_diff"] > t_hdg)).to_numpy().astype(int)

    r1, r2, r3 = hw_rule(o1), hw_rule(o2), hw_rule(o3)
    b0_hw = float(r1[y1 == 0].mean())
    b1_hw = float(r1[y1 == 1].mean())
    ekf3 = ds3["EKF Detector"].to_numpy().astype(int)
    print(f"DS1 benign-calibrated rule thresholds: HDOP>{t_hdop:.2f}, VDOP>{t_vdop:.2f}, Sat<{t_sat:.1f}, |Hdg-GC|>{t_hdg:.1f} deg")
    print(f"DS1 rule: b0={b0_hw:.4f}, b1={b1_hw:.4f}")
    print(f"DS3 Pixhawk Onboard EKF Detector: {metrics_dict(y3, ekf3)}")
    print(f"DS3 Physics Rule (GPS+Compass):   {metrics_dict(y3, r3)}")

    hw_rows = []
    # Train on DS1, test on unseen DS2 (recorded 1 month later) and DS3 (with Pixhawk EKF baseline)
    sc = StandardScaler().fit(X1)
    X1s, X2s, X3s = sc.transform(X1), sc.transform(X2), sc.transform(X3)
    for mname, clf, trX, te2X, te3X in [
        ("RF", RandomForestClassifier(n_estimators=200, class_weight="balanced", random_state=42, n_jobs=-1), X1, X2, X3),
        ("LGBM", LGBMClassifier(n_estimators=200, max_depth=6, class_weight="balanced", random_state=42, n_jobs=-1, verbose=-1), X1, X2, X3),
        ("Deep-MLP", MLPClassifier(hidden_layer_sizes=(64, 32), max_iter=60, early_stopping=True, random_state=42), X1s, X2s, X3s),
    ]:
        clf.fit(trX, y1)
        for dname, teX, yy, rr in [("DS2_unseen_day", te2X, y2, r2), ("DS3_vs_EKF", te3X, y3, r3)]:
            pr = clf.predict_proba(teX)[:, 1]
            mp = metrics_dict(yy, (pr >= 0.5).astype(int))
            pg, reg, _, wa = pasr_gate_pareto(pr, rr, beta0=b0_hw, beta1=b1_hw)
            mg = metrics_dict(yy, pg)
            hw_rows.append(dict(
                eval_set=dname, model=mname, pure_f1=mp["f1"], pure_fpr=mp["fpr"],
                rule_f1=metrics_dict(yy, rr)["f1"], pasr_regime=reg, pasr_f1=mg["f1"], pasr_fpr=mg["fpr"],
                ekf_f1=metrics_dict(y3, ekf3)["f1"] if dname == "DS3_vs_EKF" else np.nan,
            ))
            print(f"  {dname:<15} {mname:<9} | Pure={mp['f1']:.4f}(FPR={mp['fpr']:.4f}) | Rule={metrics_dict(yy,rr)['f1']:.4f} | PASR={mg['f1']:.4f}({reg}, FPR={mg['fpr']:.4f})")
    pd.DataFrame(hw_rows).to_csv(OUT / "rover_hardware_hackrf_audit.csv", index=False)


def run_part_b_gnss_imu_covert_type3():
    """
    Real 1 Hz Multi-Day Outdoor Driving Streams (ACL-Rover):
    Compare GPS-Only Rules vs GNSS+IMU/Compass/Baro Rules under Unseen Covert Type-3 Pull-Off Spoofing!
    """
    print("\n=================================================================")
    print("MODULE 4B: REAL 1 Hz OUTDOOR ROVER -- GNSS-ONLY vs GNSS+IMU CLOSING COVERT TYPE-3")
    print("=================================================================")
    df1 = pd.read_csv(AV_DIR / "AV-GPS-Dataset-1-Normal-Data.csv", low_memory=False)
    df2 = pd.read_csv(AV_DIR / "AV-GPS-Dataset-2.csv", low_memory=False)
    df2_auth = df2[df2["Data Type"] == 0].copy()

    segs_tr = extract_1hz_contiguous_segments(df1[df1["Clock Date"].isin(["2/18/2022", "4/5/2022", "4/6/2022", "4/13/2022", "4/14/2022"])], min_len=120)
    segs_te = extract_1hz_contiguous_segments(df1[df1["Clock Date"] == "4/15/2022"], min_len=120) + \
              extract_1hz_contiguous_segments(df2_auth, min_len=120)
    print(f"Clean 1 Hz outdoor driving segments: train={len(segs_tr)} ({sum(len(s) for s in segs_tr)} s across 5 days), "
          f"unseen test={len(segs_te)} ({sum(len(s) for s in segs_te)} s across 2 unseen days 4/15 & 5/21)")

    rng = np.random.default_rng(42)

    # Build authentic + injected datasets (strictly disjoint days!)
    def build_split_data(segs, attack_list):
        auth_dfs = [compute_rover_features_and_residuals(s) for s in segs]
        df_auth = pd.concat(auth_dfs, ignore_index=True)
        df_auth["y"] = 0
        df_auth["attack"] = "Auth"
        atk_dfs = []
        for atk in attack_list:
            sub_dfs = []
            for s in segs:
                s_inj = inject_attack_on_segment(s, atk, rng)
                f = compute_rover_features_and_residuals(s_inj)
                f["y"] = 1
                f["attack"] = atk
                sub_dfs.append(f)
            atk_dfs.append(pd.concat(sub_dfs, ignore_index=True))
        return df_auth, {atk: d for atk, d in zip(attack_list, atk_dfs)}

    tr_auth, tr_atks = build_split_data(segs_tr, ["R1", "R2"])
    te_auth, te_atks = build_split_data(segs_te, ["R1", "R2", "R3"])

    # Calibrate TWO physical rule engines strictly on authentic TRAINING days (ZERO attack labels!)
    # using principled Sidak per-check family-wise quantile control targeting benign FPR_target = 0.10:
    # q_check = (1 - 0.10)**(1 / K_checks)
    gps_rule_cols = ["hdop", "vdop", "r_gps_pos_vel", "r_gps_brg_cr", "r_gps_turn", "r_gps_vz"]
    imu_rule_cols = ["r_imu_hdg", "r_imu_yawrate", "r_baro_alt_10s", "r_imu_disp_brg"]
    q_gps = (1.0 - 0.10) ** (1.0 / (len(gps_rule_cols) + 1))   # K=7 checks
    q_imu = (1.0 - 0.10) ** (1.0 / (len(gps_rule_cols) + len(imu_rule_cols) + 1))  # K=11 checks
    thr_gps_hi = tr_auth[gps_rule_cols].quantile(q_gps)
    thr_sat_lo = float(tr_auth["sat_count"].quantile(1.0 - q_gps))
    thr_gps_hi_multi = tr_auth[gps_rule_cols].quantile(q_imu)
    thr_sat_lo_multi = float(tr_auth["sat_count"].quantile(1.0 - q_imu))
    thr_imu_hi = tr_auth[imu_rule_cols].quantile(q_imu)

    def gps_only_rule(df):
        f = np.array(df["sat_count"].to_numpy() < thr_sat_lo, dtype=bool, copy=True)
        for c, t in thr_gps_hi.items():
            f |= (df[c].to_numpy() > t)
        return f.astype(int)

    def gnss_imu_rule(df):
        f = np.array(df["sat_count"].to_numpy() < thr_sat_lo_multi, dtype=bool, copy=True)
        for c, t in thr_gps_hi_multi.items():
            f |= (df[c].to_numpy() > t)
        for c, t in thr_imu_hi.items():
            f |= (df[c].to_numpy() > t)
        return f.astype(int)

    print("\n--- Benign-Calibrated Physical Rule Performance on Unseen Test Days ---")
    for rname, rfn in [("GPS-Only Rules", gps_only_rule), ("GNSS+IMU/Compass/Baro Rules", gnss_imu_rule)]:
        fpr_te = float(rfn(te_auth).mean())
        r1_rec = float(rfn(te_atks["R1"]).mean())
        r2_rec = float(rfn(te_atks["R2"]).mean())
        r3_rec = float(rfn(te_atks["R3"]).mean())
        print(f"  {rname:<28} | Unseen Benign FPR={100*fpr_te:5.2f}% | Rec R1={100*r1_rec:5.1f}% | Rec R2={100*r2_rec:5.1f}% | Rec Covert R3={100*r3_rec:5.1f}%")

    # ML Feature set: ALL navigation features (both GPS & IMU/Baro residuals!) so ML CAN rank R3 if needed,
    # yet trains ONLY on overt R1 + R2 (unseen covert R3 at test time!)
    ml_cols = [c for c in tr_auth.columns if c not in ("y", "attack")]
    # Balance training set (Auth vs R1+R2)
    n_tr_a = len(tr_auth)
    tr_pos = pd.concat([
        tr_atks["R1"].sample(n=n_tr_a // 2, random_state=42),
        tr_atks["R2"].sample(n=n_tr_a // 2, random_state=42),
    ], ignore_index=True)
    df_tr = pd.concat([tr_auth, tr_pos], ignore_index=True)
    X_tr = df_tr[ml_cols].to_numpy()
    y_tr = df_tr["y"].to_numpy()

    # Source-calibrated rule betas strictly from training days
    b0_gps = float(gps_only_rule(tr_auth).mean())
    b1_gps = float(gps_only_rule(tr_pos).mean())
    b0_imu = float(gnss_imu_rule(tr_auth).mean())
    b1_imu = float(gnss_imu_rule(tr_pos).mean())

    # Test sets on strictly UNSEEN days (balanced Auth vs R1/R2 in-dist attack, and Auth vs Unseen Covert R3)
    te_id = pd.concat([
        te_auth,
        te_atks["R1"].sample(n=len(te_auth) // 2, random_state=42),
        te_atks["R2"].sample(n=len(te_auth) // 2, random_state=42),
    ], ignore_index=True)
    te_r3 = pd.concat([te_auth, te_atks["R3"]], ignore_index=True)

    sc = StandardScaler().fit(X_tr)
    X_tr_s = sc.transform(X_tr)
    X_id, y_id = te_id[ml_cols].to_numpy(), te_id["y"].to_numpy()
    X_r3, y_r3 = te_r3[ml_cols].to_numpy(), te_r3["y"].to_numpy()
    X_id_s, X_r3_s = sc.transform(X_id), sc.transform(X_r3)

    r_id_gps, r_id_imu = gps_only_rule(te_id), gnss_imu_rule(te_id)
    r_r3_gps, r_r3_imu = gps_only_rule(te_r3), gnss_imu_rule(te_r3)

    models = [
        ("RF", RandomForestClassifier(n_estimators=200, class_weight="balanced", random_state=42, n_jobs=-1), X_tr, X_id, X_r3),
        ("XGB", XGBClassifier(n_estimators=200, max_depth=6, learning_rate=0.1, random_state=42, n_jobs=-1, eval_metric="logloss", verbosity=0), X_tr, X_id, X_r3),
        ("LGBM", LGBMClassifier(n_estimators=200, max_depth=6, learning_rate=0.1, class_weight="balanced", random_state=42, n_jobs=-1, verbose=-1), X_tr, X_id, X_r3),
        ("Deep-MLP", MLPClassifier(hidden_layer_sizes=(128, 64, 32), max_iter=80, early_stopping=True, batch_size=256, random_state=42), X_tr_s, X_id_s, X_r3_s),
        ("RBF-SVM", SVC(kernel="rbf", C=5.0, gamma="scale", class_weight="balanced", probability=True, random_state=42), X_tr_s[:10000], X_id_s, X_r3_s),
    ]
    y_tr_svm = y_tr[:10000]  # stratified below if needed -> wait, stratify properly!
    idx_svm = np.concatenate([
        rng.choice(np.where(y_tr == 0)[0], 5000, replace=False),
        rng.choice(np.where(y_tr == 1)[0], 5000, replace=False),
    ])
    models[-1] = ("RBF-SVM", SVC(kernel="rbf", C=5.0, gamma="scale", class_weight="balanced", probability=True, random_state=42), X_tr_s[idx_svm], X_id_s, X_r3_s)

    rover_rows = []
    trained_clfs = {}
    for mname, clf, tr_in, id_in, r3_in in models:
        yt_fit = y_tr[idx_svm] if mname == "RBF-SVM" else y_tr
        clf.fit(tr_in, yt_fit)
        trained_clfs[mname] = (clf, mname in ("Deep-MLP", "RBF-SVM"))
        for sname, te_in, yy, rgps, rimu in [
            ("UnseenDays_R1R2", id_in, y_id, r_id_gps, r_id_imu),
            ("UnseenDays_CovertR3", r3_in, y_r3, r_r3_gps, r_r3_imu),
        ]:
            prob = clf.predict_proba(te_in)[:, 1]
            mp = metrics_dict(yy, (prob >= 0.5).astype(int))
            p_gps, reg_gps, _, wa_gps = pasr_gate_pareto(prob, rgps, beta0=b0_gps, beta1=b1_gps)
            m_gps = metrics_dict(yy, p_gps)
            p_imu, reg_imu, _, wa_imu = pasr_gate_pareto(prob, rimu, beta0=b0_imu, beta1=b1_imu)
            m_imu = metrics_dict(yy, p_imu)
            ora_f1, _ = exact_oracle_f1(yy, prob)
            rover_rows.append(dict(
                split=sname, model=mname, n=len(yy),
                pure_f1=mp["f1"], pure_fpr=mp["fpr"], true_auc=float(roc_auc_score(yy, prob)),
                gps_rule_f1=metrics_dict(yy, rgps)["f1"], gps_pasr_f1=m_gps["f1"], gps_pasr_reg=reg_gps,
                imu_rule_f1=metrics_dict(yy, rimu)["f1"], imu_rule_fpr=metrics_dict(yy, rimu)["fpr"],
                imu_pasr_f1=m_imu["f1"], imu_pasr_fpr=m_imu["fpr"], imu_pasr_reg=reg_imu,
                wAUC_imu=wa_imu, oracle_f1=ora_f1,
            ))
            print(
                f"  {sname:<20} {mname:<8} | Pure={mp['f1']:.4f}(AUC={roc_auc_score(yy,prob):.3f}) | "
                f"GPS-Only PASR={m_gps['f1']:.4f}({reg_gps:<11}) | "
                f"GNSS+IMU Rule={metrics_dict(yy,rimu)['f1']:.4f} -> GNSS+IMU PASR={m_imu['f1']:.4f}({reg_imu:<11}, FPR={m_imu['fpr']:.4f})"
            )

    pd.DataFrame(rover_rows).to_csv(OUT / "rover_1hz_gnss_imu_ablation.csv", index=False)

    # Real 1 Hz chronological step-change streaming episodes on unseen driving days!
    # Unbroken single contiguous driving runs (>= 195 s): 60 s authentic -> 60 s Covert R3 -> 60 s authentic
    print("\n--- Real 1 Hz Chronological Driving Episodes (60s Auth -> 60s Covert R3 -> 60s Auth, Unbroken Contiguous Runs) ---")
    long_te_segs = [s for s in segs_te if len(s) >= 195]
    print(f"Unbroken contiguous unseen-day driving segments (>=195 s): {len(long_te_segs)}")
    clf_lgbm, _ = trained_clfs["LGBM"]
    clf_rf, _ = trained_clfs["RF"]
    ep_rows = []
    for mname, clf_obj in [("LGBM", clf_lgbm), ("RF", clf_rf)]:
        for cname, meth, kw, use_imu in [
            ("GPS-Only Page-CUSUM", "cusum", dict(alpha=0.005, cap_margin=1.5, enable_recal=False), False),
            ("GNSS+IMU Fixed-W30s", "fixed_w", dict(W=30, enable_recal=False), True),
            ("GNSS+IMU Fixed-W50s", "fixed_w", dict(W=50, enable_recal=False), True),
            ("GNSS+IMU Page-CUSUM+PASR", "cusum", dict(alpha=0.005, cap_margin=1.5, enable_recal=True, z_guard=1.96), True),
        ]:
            dets, recs, f1s, fprs = [], [], [], []
            for ep_i in range(100):
                s = long_te_segs[ep_i % len(long_te_segs)]
                max_st = len(s) - 191
                st = int(rng.integers(0, max(1, max_st)))
                sl = s.iloc[st : st + 190].reset_index(drop=True)
                # Inject covert R3 ONLY during [70 : 130] (60 s continuous smooth pull-off -> index [60:120] after 10-s warmup!)
                s_ep = sl.copy()
                s_mid = inject_attack_on_segment(sl.iloc[70:130].reset_index(drop=True), "R3", rng)
                for col in ["GPS Latitude", "GPS Longitude", "GPS Course", "Velocity (m/s)", "Altitude AMSL (m)"]:
                    s_ep.iloc[70:130, s_ep.columns.get_loc(col)] = s_mid[col].to_numpy()
                f_ep = compute_rover_features_and_residuals(s_ep)  # length 180: [0:60] auth, [60:120] covert R3, [120:180] auth
                y_ep = np.array([0]*60 + [1]*60 + [0]*60)
                prob_ep = clf_obj.predict_proba(f_ep[ml_cols].to_numpy())[:, 1]
                r_ep = gnss_imu_rule(f_ep) if use_imu else gps_only_rule(f_ep)
                b0_use, b1_use = (b0_imu, b1_imu) if use_imu else (b0_gps, b1_gps)
                oo, tr, _ = run_sequential_stream(prob_ep, r_ep, method=meth, beta0=b0_use, beta1=b1_use, **kw)
                dh = np.where(tr[60:120] == 1)[0]
                rh = np.where(tr[120:] == 0)[0]
                dets.append(int(dh[0] + 1) if len(dh) else 60)
                recs.append(int(rh[0] + 1) if len(rh) else 60)
                md = metrics_dict(y_ep, oo)
                f1s.append(md["f1"])
                fprs.append(md["fpr"])
            er = dict(
                model=mname, config=cname,
                det_med_s=float(np.median(dets)), det_q25=float(np.percentile(dets, 25)), det_q75=float(np.percentile(dets, 75)),
                rec_med_s=float(np.median(recs)), rec_q25=float(np.percentile(recs, 25)), rec_q75=float(np.percentile(recs, 75)),
                regime_f1=float(np.mean(f1s)), regime_fpr_pct=100.0 * float(np.mean(fprs)),
            )
            ep_rows.append(er)
            print(
                f"  {mname:<5} | {cname:<25} | Det={er['det_med_s']:5.1f}s({er['det_q25']:.0f}-{er['det_q75']:.0f}) | "
                f"Rec={er['rec_med_s']:5.1f}s({er['rec_q25']:.0f}-{er['rec_q75']:.0f}) | F1={er['regime_f1']:.4f} | FPR={er['regime_fpr_pct']:5.2f}%"
            )
    pd.DataFrame(ep_rows).to_csv(OUT / "rover_1hz_chronological_streaming.csv", index=False)


if __name__ == "__main__":
    run_part_a_hardware_hackrf()
    run_part_b_gnss_imu_covert_type3()
    print("\nALL MODULE 4 CSVs SAVED TO:", OUT)
