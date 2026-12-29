# Signal or Seed Noise? Testing Explanation-Drift Claims in Deep Demand Forecasting against Seed and Sampling Noise

Code for the manuscript of the same title (submitted).
Authors: K. Yamuna Devi, Rahul Mishra, T. Pratyusha.

## What this code does
1. Trains five deep forecasters (LSTM, TCN, Transformer, N-BEATS, PatchTST; seeds 42-46) on daily demand windows (28 input days, 7-day horizon) for retail (M5), electricity (UCI) and urban mobility (NYC taxi).
2. Extracts attributions with Integrated Gradients, Gradient SHAP, Occlusion and exact grouped Shapley values.
3. Computes the Explanation Stability Index (ESI), the seed-noise floor and the noise-calibrated ratio under calendar, volatility and PELT change-point regimes.
4. Tests explanation drift with the two-part test: Part 1 = series-level cluster bootstrap against the seed-noise floor; Part 2 = all n-1 same-shift circular rotations of the regime labels, with every label-dependent quantity (including the input-shift term Delta) recomputed under each rotation; joint p = max(p1, p2) (intersection-union test); Benjamini-Hochberg within sector x regime type.
5. Calibrates the tests on synthetic data with known ground truth and on pseudo-regimes built from the real attributions (false-alarm rate and power).
6. Evaluates decision-level effects: top-driver flip rates, a newsvendor planning-cost model with calibrated safety stocks, seed ensembles, baselines and review signals.

## Environment
- Python 3.11.9
- PyTorch 2.14.1 with CUDA 12.6 (experiments run on an NVIDIA RTX 3050, 4 GB)
- Install packages: pip install -r requirements.txt

## Data (public; not included in this repository)
- Retail: M5 Forecasting - Accuracy (Kaggle): sales_train_evaluation.csv, calendar.csv, sell_prices.csv -> Data/Retail_M5/
- Energy: UCI ElectricityLoadDiagrams20112014 -> folder given by RAW_DIR in scripts/01_Data_Preparation/01_prepare_energy.py
- Mobility: NYC TLC yellow taxi trip records, 2022-2024 -> Data/Mobility_NYC_Taxi/

All paths are relative to the repository root; no path editing is needed. Outputs are written to Results/.

## Run order
1. scripts/01_Data_Preparation: 01_prepare_m5.py, 01_prepare_energy.py, 01_prepare_taxi.py
2. scripts/02_Model_Training: 02_train_models.py, 02_train_energy.py, 02_train_taxi.py, 02_run_extra_seeds.py, 02_run_modern_models.py
3. scripts/04_Explanation_Extraction: 04_explain_m5.py, 04_explain_energy.py, 04_explain_taxi.py, 10_exact_shapley.py
4. scripts/05_ESI_Computation - ESI, noise floor and descriptive statistics:
   - 05_compute_esi_m5.py, 05_compute_esi_energy.py, 05_compute_esi_taxi.py
   - 06_stats_m5.py, 06_stats_energy.py, 06_stats_taxi.py (model-level Wilcoxon tests, Holm)
   - 07_bootstrap_dominant.py (cluster bootstrap of the dominant-feature ratio, B = 2000)
   - 09_pelt_regimes.py, 09_pelt_beta6.py, 09_pelt_beta10.py (change-point regimes and penalty sensitivity)
   - 11_delta_sensitivity.py (B = 1000), 11_delta_sensitivity_B2000.py (B = 2000) (input-shift normalisation)
5. scripts/05_ESI_Computation - decision-level analyses:
   - 08_decision_impact.py (top-driver flip rates, top-3 Jaccard, method disagreement)
   - 13_decision_cost_v2.py (newsvendor cost with calibrated safety stocks, seed spread, ensembles)
   - 14_review_signal_scaled.py (explanation instability vs forecast dispersion as review signals)
   - 15_cost_baselines.py (validation-selected seed, best seed, seasonal naive)
6. scripts/05_ESI_Computation - two-part test and calibration (final protocol used in the manuscript):
   - 23_two_part_full.py: re-audit of the dominant feature, all 135 settings (Table 5, Supplementary Table S8)
   - 25_synthetic_v4.py: synthetic calibration with Delta recomputed under every shift (Table 3, Supplementary Table S11)
   - 26_power_v2.py: false-alarm rate and power on pseudo-regimes from the real attributions (Table 4, Supplementary Table S10)

Earlier development versions are kept for transparency and are not needed to reproduce the manuscript:
12_decision_cost.py (superseded by 13), 16_synthetic_validation.py, 17_two_part_real.py, 18_two_part_v2.py, 19_two_part_final.py, 20_power_check.py, 21_synthetic_v2.py, 22_synthetic_v3.py (restricted shifts or Delta fixed; superseded by 23, 25 and 26), 24_power_full.py (Delta fixed; superseded by 26).

Approximate run times on the laptop above: 26_power_v2.py about 70 min (8 processes), 25_synthetic_v4.py about 35 min (10 processes).

## Contact
K. Yamuna Devi (corresponding author), msg2yamuna@gmail.com
