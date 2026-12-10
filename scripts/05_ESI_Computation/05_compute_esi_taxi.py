r"""
05_compute_esi_m5.py
Paper_1: Regime-Aware Explanation Stability
Step 5 - Compute the Explanation Stability Index (ESI) on Mobility.

Definition (manuscript Eq. 3-5):
  ESI_j(a,b) = W1( P_j(a), P_j(b) ) / (1 + Delta_j(a,b))
  Delta_j(a,b) = | mean of feature j in regime a - mean in regime b |
  Model-level ESI = mean over regime pairs and features; max over features also reported.

Attributions are divided by one constant per run (mean total |attribution| per window),
so that ESI values are comparable across explanation methods and models.

Seed-noise floor: W1 between attributions of two seeds of the same model, on the same
regime windows (Delta = 0). ESI / noise floor > 1 means regime-driven instability
exceeds seed-to-seed noise.

Outputs (Results\ESI_Tables):
  Mobility_esi_by_feature.csv
  Mobility_esi_by_run.csv
  Mobility_seed_noise.csv
  Mobility_esi_summary.txt
"""

import sys
import time
from itertools import combinations
from pathlib import Path

import numpy as np
import pandas as pd

SCRIPT_DIR = Path(__file__).resolve().parent
PROJECT_ROOT = SCRIPT_DIR.parents[1]
WINDOWS_FILE = PROJECT_ROOT / "Data" / "Processed" / "Mobility" / "taxi_windows.npz"
EXP_DIR = PROJECT_ROOT / "Results" / "Mobility" / "Explanations"
OUT_DIR = PROJECT_ROOT / "Results" / "ESI_Tables"

MODELS = ["LSTM", "TCN", "Transformer", "NBEATS", "PatchTST"]
SEEDS = [42, 43, 44, 45, 46]
METHODS = ["IG", "GSHAP", "OCC"]
REGIMES = {"calendar_regime": ["holiday", "weekday", "weekend"],
           "volatility_regime": ["low", "medium", "high"]}
Q = np.linspace(0.0005, 0.9995, 1000)


def step(msg):
    print(f"[{time.strftime('%H:%M:%S')}] {msg}", flush=True)


def w1(a, b):
    """1-D Wasserstein distance via quantile functions."""
    return float(np.mean(np.abs(np.quantile(a, Q) - np.quantile(b, Q))))


def main():
    t0 = time.time()
    print("=" * 60)
    print("Paper_1 - Step 5: Explanation Stability Index (ESI) on Mobility")
    print(f"Project folder : {PROJECT_ROOT}")
    print("=" * 60)

    if not (EXP_DIR / "test_meta.csv").exists():
        print("ERROR: run step 4 (04_explain_m5.py) first.")
        sys.exit(1)
    OUT_DIR.mkdir(parents=True, exist_ok=True)

    step("Loading windows and metadata...")
    d = np.load(WINDOWS_FILE, allow_pickle=True)
    te = d["meta_split"] == "test"
    xbar = d["X"][te].mean(axis=1)                 # (N, F) window-mean feature values
    features = [str(f) for f in d["features"]]
    meta = pd.read_csv(EXP_DIR / "test_meta.csv")
    if len(meta) != len(xbar):
        print("ERROR: test_meta.csv does not match the windows file.")
        sys.exit(1)
    masks = {rt: {r: (meta[rt].to_numpy() == r) for r in regs}
             for rt, regs in REGIMES.items()}
    for rt in REGIMES:
        step("  " + rt + ": " + ", ".join(f"{r}={m.sum():,}" for r, m in masks[rt].items()))

    step("Loading attributions...")
    phi = {}
    for m in MODELS:
        for s in SEEDS:
            for meth in METHODS:
                fp = EXP_DIR / f"{m}_seed{s}_{meth}.npz"
                if not fp.exists():
                    print(f"WARNING: missing {fp.name}")
                    continue
                a = np.load(fp)["feat"].astype(np.float64)
                phi[(m, s, meth)] = a / np.abs(a).sum(axis=1).mean()

    step("Computing ESI for every run, regime pair and feature...")
    rows = []
    for (m, s, meth), a in phi.items():
        for rt, regs in REGIMES.items():
            for ra, rb in combinations(regs, 2):
                ma, mb = masks[rt][ra], masks[rt][rb]
                for j, f in enumerate(features):
                    W = w1(a[ma, j], a[mb, j])
                    D = abs(xbar[ma, j].mean() - xbar[mb, j].mean())
                    rows.append({"model": m, "seed": s, "method": meth,
                                 "regime_type": rt, "regime_a": ra, "regime_b": rb,
                                 "feature": f, "W1": W, "Delta": D, "ESI": W / (1 + D)})
    byf = pd.DataFrame(rows)
    byf.to_csv(OUT_DIR / "Mobility_esi_by_feature.csv", index=False)

    keys = ["model", "seed", "method", "regime_type"]
    per_feat = byf.groupby(keys + ["feature"])["ESI"].mean().reset_index()
    byrun = per_feat.groupby(keys)["ESI"].agg(ESI_mean="mean", ESI_max="max").reset_index()
    byrun.to_csv(OUT_DIR / "Mobility_esi_by_run.csv", index=False)

    step("Computing seed-noise floor...")
    nrows = []
    for m in MODELS:
        for meth in METHODS:
            for s1, s2 in combinations(SEEDS, 2):
                if (m, s1, meth) not in phi or (m, s2, meth) not in phi:
                    continue
                a1, a2 = phi[(m, s1, meth)], phi[(m, s2, meth)]
                for rt, regs in REGIMES.items():
                    for r in regs:
                        mk = masks[rt][r]
                        for j, f in enumerate(features):
                            nrows.append({"model": m, "method": meth, "regime_type": rt,
                                          "regime": r, "seed_a": s1, "seed_b": s2,
                                          "feature": f, "W1_noise": w1(a1[mk, j], a2[mk, j])})
    noise = pd.DataFrame(nrows)
    noise.to_csv(OUT_DIR / "Mobility_seed_noise.csv", index=False)

    # ---------------- summary ----------------
    step("Writing summary...")
    g = byrun.groupby(["regime_type", "model", "method"])
    tab = pd.DataFrame({
        "ESI_mean": g["ESI_mean"].mean(),
        "ESI_mean_sd": g["ESI_mean"].std(),
        "ESI_max": g["ESI_max"].mean(),
    })
    nf = noise.groupby(["regime_type", "model", "method"])["W1_noise"].mean()
    tab["noise_floor"] = nf
    tab["ratio"] = tab["ESI_mean"] / tab["noise_floor"]

    feat_tab = (byf.groupby(["regime_type", "model", "method", "feature"])["ESI"]
                   .mean().unstack("feature")[features])

    lines = ["Mobility ESI summary - Paper_1", "=" * 70,
             "ESI = W1 / (1 + Delta); lower = more stable explanation.",
             "Values: mean over 3 seeds. ratio = ESI_mean / seed-noise floor.", "",
             "Table A. Model-level ESI by regime type, model and method",
             tab.round(4).to_string(), "",
             "Table B. Mean ESI per feature (over regime pairs and seeds)",
             feat_tab.round(4).to_string(), "",
             "Table C. Mean ESI by method (over models, seeds, regime types)",
             byrun.groupby("method")[["ESI_mean", "ESI_max"]].mean().round(4).to_string(), "",
             "Table D. Mean ESI by model (over methods, seeds, regime types)",
             byrun.groupby("model")[["ESI_mean", "ESI_max"]].mean().round(4).to_string()]
    text = "\n".join(lines)
    (OUT_DIR / "Mobility_esi_summary.txt").write_text(text, encoding="utf-8")
    pd.set_option("display.width", 200)
    print("\n" + text)
    print("\n" + "=" * 60)
    print(f"DONE in {time.time() - t0:.0f} seconds.")
    print(f"Output folder: {OUT_DIR}")
    print("=" * 60)


if __name__ == "__main__":
    main()