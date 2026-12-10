r"""
07_bootstrap_dominant.py
Paper_1: Regime-Aware Explanation Stability
Step 7 - Series-level (cluster) bootstrap test for the dominant-feature ESI / seed-noise ratio.

For each sector x regime type x model x method:
  ratio = mean ESI of the dominant feature (over regime pairs and seeds)
          / mean seed-noise W1 of the dominant feature (over regimes and seed pairs)
Bootstrap: resample SERIES with replacement (keeps within-series autocorrelation),
recompute the ratio B times. Reports 95% CI and one-sided p = P(ratio <= 1).
Holm correction over all tests.

Outputs (Results\Statistical_Tests):
  Dominant_feature_bootstrap.csv
  Dominant_feature_bootstrap.txt
"""

import time
from itertools import combinations
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
OUT_DIR = ROOT / "Results" / "Statistical_Tests"
MODELS = ["LSTM", "TCN", "Transformer", "NBEATS", "PatchTST"]
METHODS = ["GSHAP", "IG", "OCC"]
SEEDS = [42, 43, 44, 45, 46]
B = 2000
Q = np.linspace(0.0005, 0.9995, 1000)
VOL = ["low", "medium", "high"]
SECTORS = {
    "M5": dict(win=ROOT / "Data" / "Processed" / "Retail_M5" / "m5_windows.npz",
               exp=ROOT / "Results" / "M5" / "Explanations", feat="sales_scaled",
               cal=["event", "normal", "snap"]),
    "Energy": dict(win=ROOT / "Data" / "Processed" / "Energy" / "energy_windows.npz",
                   exp=ROOT / "Results" / "Energy" / "Explanations", feat="load_scaled",
                   cal=["holiday", "weekday", "weekend"]),
    "Mobility": dict(win=ROOT / "Data" / "Processed" / "Mobility" / "taxi_windows.npz",
                     exp=ROOT / "Results" / "Mobility" / "Explanations", feat="trips_scaled",
                     cal=["holiday", "weekday", "weekend"]),
}


def step(msg):
    print(f"[{time.strftime('%H:%M:%S')}] {msg}", flush=True)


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


def ratio(phis, xdom, labels, regs, idx):
    lab = labels[idx]
    x = xdom[idx]
    masks = {r: lab == r for r in regs}
    regs = [r for r in regs if masks[r].sum() >= 10]
    xm = {r: x[masks[r]].mean() for r in regs}
    qs = {(s, r): np.quantile(phis[s][idx][masks[r]], Q)
          for s in range(len(phis)) for r in regs}
    esi = [np.mean(np.abs(qs[(s, a)] - qs[(s, b)])) / (1 + abs(xm[a] - xm[b]))
           for s in range(len(phis)) for a, b in combinations(regs, 2)]
    noise = [np.mean(np.abs(qs[(i, r)] - qs[(j, r)]))
             for i, j in combinations(range(len(phis)), 2) for r in regs]
    return float(np.mean(esi) / np.mean(noise))


def main():
    t0 = time.time()
    print("=" * 60)
    print(f"Paper_1 - Step 7: cluster bootstrap of dominant-feature ratio (B = {B})")
    print("=" * 60)
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    rng = np.random.default_rng(2026)
    rows = []
    for sector, cfg in SECTORS.items():
        step(f"{sector}: loading data...")
        d = np.load(cfg["win"], allow_pickle=True)
        te = d["meta_split"] == "test"
        features = [str(f) for f in d["features"]]
        j = features.index(cfg["feat"])
        xdom = d["X"][te][:, :, j].mean(axis=1)
        series = np.asarray(d["meta_series_id"][te]).astype(str)
        labels = {"calendar_regime": np.asarray(d["meta_calendar_regime"][te]).astype(str),
                  "volatility_regime": np.asarray(d["meta_volatility_regime"][te]).astype(str)}
        regs = {"calendar_regime": cfg["cal"], "volatility_regime": VOL}
        groups = list(pd.Series(np.arange(len(series))).groupby(series).indices.values())
        n_series = len(groups)

        phi = {}
        for m in MODELS:
            for me in METHODS:
                arrs = []
                for s in SEEDS:
                    f = np.load(cfg["exp"] / f"{m}_seed{s}_{me}.npz")["feat"].astype(np.float64)
                    arrs.append(f[:, j] / np.abs(f).sum(axis=1).mean())
                phi[(m, me)] = arrs

        full = np.arange(len(series))
        point = {(rt, m, me): ratio(phi[(m, me)], xdom, labels[rt], regs[rt], full)
                 for rt in regs for m in MODELS for me in METHODS}
        boot = {k: np.empty(B) for k in point}
        step(f"{sector}: {n_series} series, bootstrapping...")
        for b in range(B):
            pick = rng.integers(0, n_series, n_series)
            idx = np.concatenate([groups[k] for k in pick])
            for (rt, m, me) in point:
                boot[(rt, m, me)][b] = ratio(phi[(m, me)], xdom, labels[rt], regs[rt], idx)
            if (b + 1) % 200 == 0:
                step(f"   {b + 1}/{B} resamples")
        for (rt, m, me), r in point.items():
            bs = boot[(rt, m, me)]
            rows.append({"sector": sector, "regime_type": rt, "model": m, "method": me,
                         "ratio": r, "ci_low": np.percentile(bs, 2.5),
                         "ci_high": np.percentile(bs, 97.5),
                         "p": (np.sum(bs <= 1.0) + 1) / (B + 1)})

    res = pd.DataFrame(rows)
    res["p_holm"] = holm(res["p"])
    res["significant"] = res["p_holm"] < 0.05
    res.to_csv(OUT_DIR / "Dominant_feature_bootstrap.csv", index=False)

    pd.set_option("display.width", 200)
    cnt = (res.groupby(["sector", "regime_type"])["significant"]
              .agg(significant="sum", total="count"))
    lines = ["Dominant-feature ESI / seed-noise ratio - cluster bootstrap", "=" * 70,
             f"B = {B} series-level resamples, 5 seeds, Holm over {len(res)} tests.",
             "Significant = ratio reliably above 1 (p_holm < 0.05).", "",
             res.round({"ratio": 3, "ci_low": 3, "ci_high": 3, "p": 4, "p_holm": 4})
                .to_string(index=False), "",
             "Count of significant results:", cnt.to_string(), "",
             f"TOTAL significant: {int(res['significant'].sum())} / {len(res)}"]
    text = "\n".join(lines)
    (OUT_DIR / "Dominant_feature_bootstrap.txt").write_text(text, encoding="utf-8")
    print("\n" + text)
    print("\n" + "=" * 60)
    print(f"DONE in {(time.time() - t0) / 60:.1f} minutes.")
    print("=" * 60)


if __name__ == "__main__":
    main()