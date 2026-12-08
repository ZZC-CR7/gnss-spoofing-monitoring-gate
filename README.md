# PASR-Gate: Label-Free Self-Recalibration & Sequential Shift Monitoring for GNSS Spoofing Detection

[![ORCID](https://img.shields.io/badge/ORCID-0009--0003--0697--7795-A6CE39.svg)](https://orcid.org/0009-0003-0697-7795)
[![License: MIT](https://img.shields.io/badge/License-MIT-blue.svg)](LICENSE)

Official reproducible code, verified CSV tables, adaptive adversary benchmarks, and publication figure scripts for the manuscript:

> **Zechuan Zhu** (Nanjing University of Science and Technology), *"Physics-anchored sequential monitoring and label-free self-recalibration for reliable GNSS spoofing detection in autonomous systems"* (under peer review).

---

## Key Results Summary

- **Zero-label tri-regime self-recalibration (PASR-Gate) on MARSIM unseen scenario A3:** Across five classifier families (`RF`, `XGBoost`, `LightGBM`, `Deep-MLP`, `RBF-SVM`), all exceed `F1 = 0.998` in-distribution yet suffer recall collapse on unseen scenario A3 (`0.0000-0.0006` for trees; `0.5253-0.5411` for smooth models) while preserving `ROC AUC = 0.8824-0.9961`. Using only source-calibrated MANA rule rates and zero target labels, PASR-Gate inverts the `2x2` noise-transition matrix under a finite-sample Pareto dominance guard to lift `RF` to `F1 = 0.9890` (`[0.9871, 0.9906]`, `1.01%` FPR, McNemar `p = 7.8e-266` vs. rule deferral), `RBF-SVM` to `0.9662`, `LGBM` to `0.9373` (`0.57%` FPR), and `Deep-MLP` to `0.9359`, while routing weaker-ranking `XGBoost` safely to rules (`0.9001`).
- **14 source-only baselines audit:** Label-shift correction (`BBSE`, `MLLS`) and confidence prediction (`ATC-MC`) collapse near `0.0000` on tree ensembles, entropy minimization (`TENT` `0.4466`, `EATA` `0.0281`) degrades neural accuracy via overconfident-negative confirmation bias, and `Dawid-Skene` weak-label EM degenerates to rule deferral (`0.9001`, `18.21%` FPR).
- **Capped two-sided Bernoulli Page-CUSUM, concept-drift baselines, and matched-model adaptive attacks:** Lowers cruise chatter to `0.20%`, detects onset in `6` steps, resets in `5` steps (`2-15x` faster than `ADWIN`, `Page-Hinkley`, `DDM`, `KSWIN`, and fixed windows), lifts matched-model burst-pulsing F1 by `+17` to `+28` points, resets `8.6-10.0x` faster after alert-fatigue bursts, and triggers safe Pareto-guard fallback under Stage-2 circular-buffer poisoning.
- **Cross-platform validation without gate retuning (`50 Hz` UAV & `1 Hz` Pixhawk ACL-Rover):**
  - *50 Hz UAV GPS L1 (8,779 leakage-free windows, 6 models incl. `Seq-MLP`):* Routes all `12/12` representation-collapsed Type-1/Type-2 models to physical rules (`0.8627` / `0.8749` in `5.0 s`) while exposing the single-antenna Type-3 ceiling (`0.0965-0.2416`).
  - *1 Hz Real Pixhawk Rover (`ACL-Rover`, 51,701 authentic + 17,866 HackRF epochs):* Full three-model hardware audit shows pure ML (`0.9649-0.9751`) exceeds Pixhawk's onboard EKF (`0.9342`) on Dataset 3 while PASR stays in Regime 0. On unseen-day 3D covert pull-off, adding barometer and IMU rules lifts detection from `0.0155` to `0.9316` via rules alone and `0.9593` via PASR-Gate on RF, while pure 2D lateral pull-off remains bounded by the outdoor magnetometer noise floor (`16.9%-24.1%` recall).

---

## Instant Verification (No Raw Dataset Downloads Required)

Clone the repository and verify every published table directly from the committed CSVs in `./results_v2/`:

```bash
pip install -r requirements.txt
python scripts_v2/verify_results.py
```

---

## Repository Structure

```text
.
├── scripts_v2/                                     # Primary evaluation and reliability verification pipeline
│   ├── verify_results.py                           # Fast standalone audit printing Tables 1-7 & S5-S6 from ./results_v2/
│   ├── run_ress_reliability_metrics.py             # Sequential reliability metrics (ARL0, ARL1, Reset, P_MD) across MARSIM & UAV
│   ├── run_mod1_mod2_tri_regime_and_sequential.py  # PASR-Gate batch + Page-CUSUM vs Betting e-Process & Fixed-W
│   ├── run_mod3_adaptive_and_modern_baselines.py   # Source-only OOD/conformal/MLLS baselines + adaptive attacks
│   ├── run_mod3_tent_layernorm.py                  # Three-layer LayerNorm-MLP TENT benchmark
│   ├── run_mod4_rover_1hz_gnss_imu.py              # ACL-Rover 1 Hz hardware audit + GNSS+IMU 3D pull-off ablation
│   ├── run_rev1_p0_p1_audits.py                    # Conditional-independence audit, Pareto sensitivity, matched-model Table 4, bootstrap CIs, prevalence sweep, RAM/runtime
│   ├── run_rev2_drift_and_rover_stress.py          # ADWIN/Page-Hinkley/DDM/KSWIN, ATC/BBSE/Dawid-Skene/EATA, McNemar tests, Rover 2D variants & PASR PPV
│   └── generate_v2_figures.py                      # Regenerates manuscript Figs. 2-8
├── results_v2/                                     # Verified summary CSV tables backing Tables 1-6, S5-S6 & Figs. 2-8
├── figures_v2/                                     # 300-DPI PNG previews of manuscript Figs. 2-8
├── scripts/                                        # Supplementary baseline scripts (Tables S2-S4 & Figs. S1-S3)
├── results/                                        # Verified supplementary MARSIM & UAV summary CSVs
├── figures/                                        # Preview PNGs (incl. Supplementary Figs. S1-S3)
├── requirements.txt
└── LICENSE
```

---

## Public Datasets

Download raw archives directly from their official hosts for full end-to-end retraining:

1. **MARSIM Dual-Receiver Maritime NMEA 0183 Corpus & Feature Archive:**
   - Raw corpus: Spravil *et al.* (2023), Zenodo: `https://doi.org/10.5281/zenodo.8202802`
   - Extracted features & MANA verdicts: Yavuz & Hangün (2026), Zenodo: `https://doi.org/10.5281/zenodo.22133265`
   - Place CSVs in `./data/marsim/` (or set `MARSIM_DATA_DIR`), and helper repo in `./data/Marsim_ML_vs_MANA/` (or set `MARSIM_REPO_DIR`).
2. **50 Hz Single-Antenna UAV GPS L1 Dataset:**
   - Aissou *et al.* (2021, 2022), Mendeley Data v3: `https://doi.org/10.17632/z7dj3yyzt8.3`
3. **1 Hz Real Pixhawk Ground Rover Dataset (ACL-Rover):**
   - Abrar *et al.* (2024), GitHub: `https://github.com/mehrab-abrar/AV-GPS-Dataset`
   - Place `AV-GPS-Dataset-1-Normal-Data.csv` and `AV-GPS-Dataset-{1,2,3}.csv` in `./data/av_gps_dataset/`.

---

## Citation & Contact

- **Author:** Zechuan Zhu, Nanjing University of Science and Technology, Nanjing 210094, Jiangsu, China
- **ORCID:** [0009-0003-0697-7795](https://orcid.org/0009-0003-0697-7795)
- **E-mail:** `925101760350@njust.edu.cn`
