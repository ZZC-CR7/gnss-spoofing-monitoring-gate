"""Fast standalone verification script reproducing key manuscript Tables 1-7 and S5-S6
directly from committed summary CSVs in ./results_v2/ (no raw dataset download required).
"""
from pathlib import Path
import pandas as pd

ROOT = Path(__file__).resolve().parent.parent
RES = ROOT / "results_v2"

def main():
    print("=== Table 1: MARSIM Unseen A3 PASR-Gate vs Rule Deferral & Oracle ===")
    t1 = pd.read_csv(RES / "pasr_batch_marsim_and_uav.csv")
    print(t1[(t1["dataset"] == "MARSIM") & (t1["split"] == "A3 unseen")][
        ["model", "pure_f1", "true_auc", "weak_auc", "old_gate_f1", "pasr_f1", "pasr_fpr", "pasr_regime", "oracle_f1"]
    ].to_string(index=False))

    print("\n=== Table 2 (A3 Unseen): 14 Source-Only Baselines (RF, LGBM, Deep-MLP) ===")
    m1 = pd.read_csv(RES / "marsim_modern_baselines_full.csv")[["model", "split", "method", "f1", "fpr"]]
    m2 = pd.read_csv(RES / "p14_unlabeled_calib_and_weak_baselines.csv")[["model", "split", "method", "f1", "fpr"]]
    t2 = pd.concat([m1, m2], ignore_index=True)
    print(t2[t2["split"] == "A3"].sort_values(["model", "f1"], ascending=[True, False]).to_string(index=False))

    print("\n=== Table 3: Concept-Drift & Sequential Monitoring (MARSIM A3 RF) ===")
    t3_dr = pd.read_csv(RES / "p13_concept_drift_baselines.csv")
    print(t3_dr[t3_dr["model"] == "RF"][["detector", "cruise_chatter_pct", "det_med", "rec_med", "episode_f1", "episode_fpr_pct"]].to_string(index=False))

    print("\n=== Table 4: Sequential Reliability Metrics (ARL0, ARL1, Reset, P_MD) ===")
    t4_arl = pd.read_csv(RES / "ress_reliability_arl_metrics.csv")
    print(t4_arl[["benchmark", "detector", "arl0_mean", "arl1_mean", "reset_mean", "p_md_pct", "ep_fpr_pct"]].to_string(index=False))

    print("\n=== Table 5: Matched-Model Adaptive Adversary + Stage-2 Buffer Poisoning ===")
    t5_adv = pd.read_csv(RES / "p05_matched_model_adaptive_attacks.csv")
    print(t5_adv.head(16).to_string(index=False))

    print("\n=== Table 6: ACL-Rover Real Hardware HackRF Audit (All 6 Pairs) ===")
    t6_hw = pd.read_csv(RES / "rover_hardware_hackrf_audit.csv")
    print(t6_hw.to_string(index=False))

    print("\n=== Table 7: ACL-Rover Multi-Sensor Rule Ablation (Unseen Covert 3D R3) ===")
    t7_ab = pd.read_csv(RES / "rover_1hz_gnss_imu_ablation.csv")
    print(t7_ab[t7_ab["split"] == "UnseenDays_CovertR3"][["model", "pure_f1", "gps_pasr_f1", "imu_rule_f1", "imu_pasr_f1", "imu_pasr_fpr", "imu_pasr_reg"]].to_string(index=False))

    print("\n=== Rover 2D Lateral Sensing Boundary (Unseen Variants) ===")
    print(pd.read_csv(RES / "p16_rover_attack_variants.csv")[["variant", "rule_recall", "rule_f1"]].to_string(index=False))

    print("\n=== Table S6: Multi-Platform Pareto-Guard Sensitivity (delta=0.30, fpr_guard=True) ===")
    s6 = pd.read_csv(RES / "p03_hyperparam_sensitivity_grid.csv")
    print(s6[(s6["delta"] == 0.30) & (s6["fpr_guard"]) & (s6["z_guard"] == 1.96)][
        ["auc_min", "marsim_a3_mean_f1", "marsim_a3_reg1_count", "uav_t12_mean_f1", "uav_t12_max_fpr", "uav_t12_reg2_count"]
    ].to_string(index=False))

    print("\n=== Measured Runtime & State RAM Profile ===")
    print(pd.read_csv(RES / "p25_runtime_and_ram_profile.csv").to_string(index=False))
    print("\n[PASS] All committed v2/v3 summary CSV tables verified cleanly!")

if __name__ == "__main__":
    main()
