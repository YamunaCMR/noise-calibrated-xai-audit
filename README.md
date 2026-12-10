# Signal or Seed Noise? Noise-Calibrated Auditing of Explanation Stability in Deep Demand Forecasting under Regime Shifts

Code accompanying the manuscript submitted to Knowledge-Based Systems.
Authors: K. Yamuna Devi, Rahul Mishra, T. Prathyusha.

## What this code does
1. Trains five deep forecasters (LSTM, TCN, Transformer, N-BEATS, PatchTST; seeds 42-46) on daily demand windows (28 input days -> 7-day horizon) for three sectors.
2. Extracts attributions with Integrated Gradients, Gradient SHAP, Occlusion and exact grouped Shapley values.
3. Computes the Explanation Stability Index (ESI), the seed-noise floor and the noise-calibrated ratio under calendar, volatility and PELT change-point regimes.
4. Runs Wilcoxon tests with Holm correction, series-level cluster bootstrap, decision-level indicators (top-1 flip rate, top-3 Jaccard, method disagreement) and sensitivity analyses.

## Environment
- Python 3.11.9
- PyTorch 2.14.1 with CUDA 12.6 (experiments run on an NVIDIA RTX 3050, 4 GB)
- Install packages: pip install -r requirements.txt

## Data (public; not included in this repository)
- Retail: M5 Forecasting - Accuracy (Kaggle): sales_train_evaluation.csv, calendar.csv, sell_prices.csv -> Data/Retail_M5/
- Energy: UCI ElectricityLoadDiagrams20112014 -> folder given by RAW_DIR in scripts/01_Data_Preparation/01_prepare_energy.py
- Mobility: NYC TLC yellow taxi trip records, 2022-2024 -> Data/Mobility_NYC_Taxi/

All paths are relative to the repository root; no path editing is needed.

## Run order
1. scripts/01_Data_Preparation: 01_prepare_m5.py, 01_prepare_energy.py, 01_prepare_taxi.py
2. scripts/02_Model_Training: 02_train_models.py, 02_train_energy.py, 02_train_taxi.py, 02_run_extra_seeds.py, 02_run_modern_models.py
3. scripts/04_Explanation_Extraction: 04_explain_m5.py, 04_explain_energy.py, 04_explain_taxi.py, 10_exact_shapley.py
4. scripts/05_ESI_Computation:
   - 05_compute_esi_m5.py, 05_compute_esi_energy.py, 05_compute_esi_taxi.py
   - 06_stats_m5.py, 06_stats_energy.py, 06_stats_taxi.py
   - 07_bootstrap_dominant.py (B = 2000)
   - 08_decision_impact.py
   - 09_pelt_regimes.py, 09_pelt_beta6.py, 09_pelt_beta10.py
   - 11_delta_sensitivity.py (change-point regimes, B = 1000), 11_delta_sensitivity_B2000.py (calendar and volatility regimes, B = 2000)

Outputs are written to Results/.

## Contact
K. Yamuna Devi (corresponding author)
