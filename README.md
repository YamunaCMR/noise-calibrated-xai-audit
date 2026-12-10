\# Signal or Seed Noise? Noise-Calibrated Auditing of Explanation Stability in Deep Demand Forecasting under Regime Shifts



Code accompanying the manuscript submitted to Knowledge-Based Systems.

Authors: K. Yamuna Devi, Rahul Mishra, T. Prathyusha.



\## What this code does

1\. Trains five deep forecasters (LSTM, TCN, Transformer, N-BEATS, PatchTST; seeds 42-46) on daily demand windows (28 input days -> 7-day horizon) for three sectors.

2\. Extracts attributions with Integrated Gradients, Gradient SHAP, Occlusion and exact grouped Shapley values.

3\. Computes the Explanation Stability Index (ESI), the seed-noise floor and the noise-calibrated ratio under calendar, volatility and PELT change-point regimes.

4\. Runs Wilcoxon tests with Holm correction, series-level cluster bootstrap, decision-level indicators (top-1 flip rate, top-3 Jaccard, method disagreement) and sensitivity analyses.



\## Environment

\- Python 3.11.9

\- PyTorch 2.14.1 with CUDA 12.6 (experiments run on an NVIDIA RTX 3050, 4 GB)

\- Install packages: pip install -r requirements.txt



\## Data (public; not included in this repository)

\- Retail: M5 Forecasting - Accuracy (Kaggle): sales\_train\_evaluation.csv, calendar.csv, sell\_prices.csv -> Data/Retail\_M5/

\- Energy: UCI ElectricityLoadDiagrams20112014 -> folder given by RAW\_DIR in scripts/01\_Data\_Preparation/01\_prepare\_energy.py

\- Mobility: NYC TLC yellow taxi trip records, 2022-2024 -> Data/Mobility\_NYC\_Taxi/



All paths are relative to the repository root; no path editing is needed.



\## Run order

1\. scripts/01\_Data\_Preparation: 01\_prepare\_m5.py, 01\_prepare\_energy.py, 01\_prepare\_taxi.py

2\. scripts/02\_Model\_Training: 02\_train\_models.py, 02\_train\_energy.py, 02\_train\_taxi.py, 02\_run\_extra\_seeds.py, 02\_run\_modern\_models.py

3\. scripts/04\_Explanation\_Extraction: 04\_explain\_m5.py, 04\_explain\_energy.py, 04\_explain\_taxi.py, 10\_exact\_shapley.py

4\. scripts/05\_ESI\_Computation:

&#x20;  - 05\_compute\_esi\_m5.py, 05\_compute\_esi\_energy.py, 05\_compute\_esi\_taxi.py

&#x20;  - 06\_stats\_m5.py, 06\_stats\_energy.py, 06\_stats\_taxi.py

&#x20;  - 07\_bootstrap\_dominant.py (B = 2000)

&#x20;  - 08\_decision\_impact.py

&#x20;  - 09\_pelt\_regimes.py, 09\_pelt\_beta6.py, 09\_pelt\_beta10.py

&#x20;  - 11\_delta\_sensitivity.py (change-point regimes, B = 1000), 11\_delta\_sensitivity\_B2000.py (calendar and volatility regimes, B = 2000)



Outputs are written to Results/.



\## Contact

K. Yamuna Devi (corresponding author)

