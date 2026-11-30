# Robust Cross-Scenario GNSS Spoofing Detection: Output-Monitoring-Gated Hybrid

[![ORCID](https://img.shields.io/badge/ORCID-0009--0003--0697--7795-A6CE39.svg)](https://orcid.org/0009-0003-0697-7795)
[![License: MIT](https://img.shields.io/badge/License-MIT-blue.svg)](LICENSE)

Official reproducible code, verified experimental summaries, and figure-generation scripts for the manuscript:

> **Zechuan Zhu** (Nanjing University of Science and Technology), *"Robust cross-scenario GNSS spoofing detection at the NMEA level: an output-monitoring-gated hybrid of machine learning and physical-consistency rules"*, submitted to *GPS Solutions*.

---

## Highlights

- **Physical diagnosis of cross-scenario threshold collapse (MARSIM):** Across five classifier families (RF, XGBoost, LightGBM, Deep-MLP, RBF-SVM), all detectors exceed `F1 = 0.998` in-distribution yet suffer severe recall collapse on unseen scenario A3 (`F1 = 0.0000–0.0006` for trees; `0.5253–0.5411` for Deep-MLP/RBF-SVM) despite retaining `AUC = 0.8824–0.9961` (exact oracle single-threshold `F1 = 0.8612–0.9897`). Physical check disaggregation confirms A3 eliminates source-domain $C/N_0$ (`cnm`) and clock-drift (`cdm`) shortcuts while preserving dual-receiver kinematic observability.
- **Tuning trap & input-OOD failure:** Source-domain optimization of confidence abstention margins selects $\tau^* = 0.00$, disabling rule fallback, while input-space OOD detectors (Mahalanobis distance and Isolation Forest) fire on $>50\%$ of harmlessly transferring A2 frames.
- **Label-free $\mathcal{O}(1)$ output-monitoring gate ($\delta = 0.30, \tau = 0.35$):** Supported by exact finite-sample binomial/Hoeffding bounds, the gate lifts worst-case MARSIM F1 to `0.9001` at $\le 0.0013$ in-distribution cost, outperforms both pure ML and pure MANA on non-stationary attack-onset streams (`F1 = 0.9263`, `6.1x` fewer false alarms), and transfers with **zero retuning** to an independent 50 Hz UAV GPS spoofing dataset (restoring unseen Type-1/Type-2 attacks from `0.06–0.25` to `0.86–0.87` within `11.0 s`) while clarifying the covert Type-3 physical observability limit.

---

## Repository Structure

```text
.
├── scripts/
│   ├── run_marsim_extra_baselines.py     # Deep-MLP & RBF-SVM on MARSIM LOSO splits
│   ├── run_uav_benchmark.py              # Leakage-free 50 Hz UAV 1-s window benchmark (6 model families)
│   ├── run_gps_solutions_rigor.py        # Physical diagnostics, OOD/calibration baselines, non-stationary MC streams
│   ├── generate_all_figures.py           # Standalone 300-DPI regeneration of Figs. 2–8 from ./results/
│   └── generate_fig9_physics_regime.py   # Standalone 300-DPI regeneration of Fig. 9 from ./results/
├── results/                              # Verified summary CSV tables reported in the manuscript
│   ├── marsim_extra_models.csv
│   ├── marsim_extra_a3_gating.csv
│   ├── marsim_physical_diagnostic.csv
│   ├── marsim_mana_per_scenario.csv
│   ├── marsim_ood_baselines.csv
│   ├── finite_sample_bounds.csv
│   ├── nonstationary_regime_switching.csv
│   ├── fig9_regime_trace.csv
│   ├── uav_benchmark.csv
│   └── marsim_core/                      # Core MARSIM ablation & grid CSVs
├── figures/                              # Preview 300-DPI PNG figures matching the manuscript
├── requirements.txt
└── LICENSE
```

---

## Datasets (Public Archives)

Raw datasets are not mirrored in this repository due to file size; download them directly from their official archives:

1. **MARSIM Dual-Receiver NMEA 0183 Dataset & Feature Benchmark:**
   - Raw MARSIM corpus: Spravil *et al.* (2023), *J. Mar. Sci. Eng.* 11(5):928, Zenodo archive: `https://doi.org/10.5281/zenodo.8202802`
   - Extracted NMEA features & MANA predictions: Yavuz & Hangün (2026), Zenodo archive: `https://doi.org/10.5281/zenodo.22133265`
   - Place `marsim_features.csv` and `mana_predictions.csv` in `./data/marsim/` (or pass `--data-dir`), and extract the `Marsim_ML_vs_MANA` preprocessing helper repository to `./data/Marsim_ML_vs_MANA` (or pass `--marsim-repo`).
2. **Independent 50 Hz UAV GPS Spoofing Dataset:**
   - Aissou *et al.* (2021, 2022), Mendeley Data v3 (CC BY 4.0): `https://doi.org/10.17632/z7dj3yyzt8.3`
   - Place `GPS_Data_Simplified_2D_Feature_Map.csv` (converted from the `.xlsx` archive) in `./data/uav/` (or pass `--raw-csv`).

---

## Quick Start

```bash
pip install -r requirements.txt
```

### 1. Instant Figure Regeneration (No Raw Data Required)

All manuscript quantitative figures (`Figs. 2–9`) can be regenerated directly from the verified summary CSVs bundled in `./results/`:

```bash
python scripts/generate_all_figures.py --out-dir ./figures
python scripts/generate_fig9_physics_regime.py --out-dir ./figures
```

Pass `--save-pdf` to export publication vector PDFs alongside 300-DPI PNGs.

### 2. Full End-to-End Reproduction from Raw Public Datasets

```bash
# 1. Run non-tree MARSIM baselines (Deep-MLP & RBF-SVM)
python scripts/run_marsim_extra_baselines.py --data-dir ./data/marsim --marsim-repo ./data/Marsim_ML_vs_MANA

# 2. Run cross-platform 50 Hz UAV benchmark (6 model families, zero gate retuning)
python scripts/run_uav_benchmark.py --raw-csv ./data/uav/GPS_Data_Simplified_2D_Feature_Map.csv

# 3. Run physical diagnostics, OOD/calibration baselines & non-stationary regime simulations
python scripts/run_gps_solutions_rigor.py --data-dir ./data/marsim --marsim-repo ./data/Marsim_ML_vs_MANA
```

---

## Citation & Contact

- **Author:** Zechuan Zhu, Nanjing University of Science and Technology, Nanjing 210094, China
- **ORCID:** [0009-0003-0697-7795](https://orcid.org/0009-0003-0697-7795)
- **E-mail:** `925101760350@njust.edu.cn`
