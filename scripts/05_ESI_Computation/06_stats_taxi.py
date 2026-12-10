r"""
06_stats_m5.py
Paper_1: Regime-Aware Explanation Stability
Step 6 - Statistical tests on Mobility ESI (Wilcoxon signed-rank, Holm correction).

Test 1: Is regime-driven ESI larger than seed-to-seed noise? (one-sided, greater)
        Per regime type x model x method. Paired units = feature x regime pair (27).
        ESI averaged over seeds; noise averaged over seed pairs and the two regimes.
Test 2: Do explanation methods differ? (two-sided), within each model.
        Paired units = seed x regime type x regime pair x feature (162).
Test 3: Do forecasting models differ? (two-sided), within each method. Same units.

Outputs (Results\Statistical_Tests):
  Mobility_test1_esi_vs_noise.csv
  Mobility_test2_methods.csv
  Mobility_test3_models.csv
  Mobility_stats_summary.txt
"""

import sys
from itertools import combinations
from pathlib import Path

import numpy as np
import pandas as pd

try:
    from scipy.stats import wilcoxon
except ImportError:
    print("ERROR: scipy is not installed. Run this command first:")
    print("   pip install scipy")
    sys.exit(1)

PROJECT_ROOT = Path(__file__).resolve().parents[2]
ESI_DIR = PROJECT_ROOT / "Results" / "ESI_Tables"
OUT_DIR = PROJECT_ROOT / "Results" / "Statistical_Tests"

MODELS = ["LSTM", "TCN", "Transformer", "NBEATS", "PatchTST"]
METHODS = ["GSHAP", "IG", "OCC"]


def holm(p):
    p = np.asarray(p, dtype=float)
    n = len(p)
    order = np.argsort(p)
    adj = np.empty(n)
    running = 0.0
    for k, i in enumerate(order):
        running = max(running, (n - k) * p[i])
        adj[i] = min(1.0, running)
    return adj


def pairwise(byf, fixed_col, fixed_values, compare_col, compare_values):
    keys = ["seed", "regime_type", "regime_a", "regime_b", "feature"]
    rows = []
    for fv in fixed_values:
        sub = byf[byf[fixed_col] == fv].pivot_table(index=keys, columns=compare_col,
                                                    values="ESI")
        for a, b in combinations(compare_values, 2):
            diff = sub[a] - sub[b]
            stat, p = wilcoxon(sub[a], sub[b])
            rows.append({fixed_col: fv, "comparison": f"{a} vs {b}", "n": len(sub),
                         f"median_{'ESI'}_{a}": round(float(sub[a].median()), 5),
                         f"median_{'ESI'}_{b}": round(float(sub[b].median()), 5),
                         "median_diff": float(diff.median()),
                         "more_stable": a if diff.median() < 0 else b,
                         "W": stat, "p": p})
    out = pd.DataFrame(rows)
    out["p_holm"] = holm(out["p"])
    out["significant"] = out["p_holm"] < 0.05
    return out


def main():
    print("=" * 60)
    print("Paper_1 - Step 6: Statistical tests on Mobility ESI")
    print(f"Project folder : {PROJECT_ROOT}")
    print("=" * 60)

    f1, f2 = ESI_DIR / "Mobility_esi_by_feature.csv", ESI_DIR / "Mobility_seed_noise.csv"
    if not f1.exists() or not f2.exists():
        print("ERROR: run step 5 (05_compute_esi_m5.py) first.")
        sys.exit(1)
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    byf = pd.read_csv(f1)
    noise = pd.read_csv(f2)

    # ---------- Test 1: ESI vs seed-noise floor ----------
    esi = (byf.groupby(["regime_type", "model", "method", "regime_a", "regime_b", "feature"])
              ["ESI"].mean().reset_index())
    nz = noise.groupby(["regime_type", "model", "method", "regime", "feature"])["W1_noise"].mean()
    esi["noise"] = [0.5 * (nz[(r.regime_type, r.model, r.method, r.regime_a, r.feature)] +
                           nz[(r.regime_type, r.model, r.method, r.regime_b, r.feature)])
                    for r in esi.itertuples()]
    rows = []
    for (rt, m, me), g in esi.groupby(["regime_type", "model", "method"]):
        stat, p = wilcoxon(g["ESI"], g["noise"], alternative="greater")
        rows.append({"regime_type": rt, "model": m, "method": me, "n": len(g),
                     "median_ESI": round(float(g["ESI"].median()), 5),
                     "median_noise": round(float(g["noise"].median()), 5),
                     "share_above_noise": round(float((g["ESI"] > g["noise"]).mean()), 3),
                     "W": stat, "p": p})
    t1 = pd.DataFrame(rows)
    t1["p_holm"] = holm(t1["p"])
    t1["significant"] = t1["p_holm"] < 0.05
    t1.to_csv(OUT_DIR / "Mobility_test1_esi_vs_noise.csv", index=False)

    # ---------- Test 2 and 3 ----------
    t2 = pairwise(byf, "model", MODELS, "method", METHODS)
    t2.to_csv(OUT_DIR / "Mobility_test2_methods.csv", index=False)
    t3 = pairwise(byf, "method", METHODS, "model", MODELS)
    t3.to_csv(OUT_DIR / "Mobility_test3_models.csv", index=False)

    pd.set_option("display.width", 220)
    pd.set_option("display.max_columns", 20)
    fmt = {"p": "{:.2e}".format, "p_holm": "{:.2e}".format}
    lines = ["Mobility statistical tests - Paper_1", "=" * 70,
             "Wilcoxon signed-rank tests, Holm-corrected; significant if p_holm < 0.05.", "",
             "Test 1. Is regime-driven ESI larger than seed noise? (one-sided)",
             t1.drop(columns=["W"]).to_string(index=False, formatters=fmt), "",
             "Test 2. Explanation methods compared within each model (two-sided)",
             t2.drop(columns=["W"]).to_string(index=False, formatters=fmt), "",
             "Test 3. Forecasting models compared within each method (two-sided)",
             t3.drop(columns=["W"]).to_string(index=False, formatters=fmt)]
    text = "\n".join(lines)
    (OUT_DIR / "Mobility_stats_summary.txt").write_text(text, encoding="utf-8")
    print("\n" + text)
    print("\n" + "=" * 60)
    print(f"DONE. Output folder: {OUT_DIR}")
    print("=" * 60)


if __name__ == "__main__":
    main()