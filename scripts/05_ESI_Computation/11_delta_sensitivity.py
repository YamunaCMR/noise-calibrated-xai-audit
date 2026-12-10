r"""
11_delta_sensitivity.py
Paper_1: Regime-Aware Explanation Stability
Step 11 - Sensitivity of the dominant-feature result to the input-shift normalisation (Delta).

For every sector x regime type (calendar, volatility, PELT beta=3) x model x method, the
noise-calibrated ratio of the dominant feature is computed in three variants:
  ESI     : mean[ W1 / (1 + Delta) ]       / noise   (main analysis)
  W1      : mean[ W1 ]                     / noise   (no normalisation)
  STD     : mean[ W1 / (1 + Delta/sigma) ] / noise   (Delta standardised by the
                                                       training SD of the window-mean feature)
Series-level cluster bootstrap (B resamples), one-sided p = P(ratio <= 1), Holm per variant
within each family (calendar+volatility: 90 tests; PELT: 45 tests).

Outputs (Results\Statistical_Tests):
  Delta_sensitivity.csv
  Delta_sensitivity.txt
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
VARIANTS = ["ESI", "W1", "STD"]
B = 1000
Q = np.linspace(0.0005, 0.9995, 1000)
SECTORS = {
    "M5": (ROOT / "Data" / "Processed" / "Retail_M5" / "m5_windows.npz", "M5", "sales_scaled",
           ["event", "normal", "snap"]),
    "Energy": (ROOT / "Data" / "Processed" / "Energy" / "energy_windows.npz", "Energy", "load_scaled",
               ["holiday", "weekday", "weekend"]),
    "Mobility": (ROOT / "Data" / "Processed" / "Mobility" / "taxi_windows.npz", "Mobility", "trips_scaled",
                 ["holiday", "weekday", "weekend"]),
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


def ratios(phis, xdom, sigma, labels, regs, idx):
    lab = labels[idx]
    x = xdom[idx]
    masks = {r: lab == r for r in regs}
    regs = [r for r in regs if masks[r].sum() >= 10]
    if len(regs) < 2:
        return np.nan, np.nan, np.nan, np.nan
    xm = {r: x[masks[r]].mean() for r in regs}
    qs = {(s, r): np.quantile(phis[s][idx][masks[r]], Q)
          for s in range(len(phis)) for r in regs}
    W, D = [], []
    for s in range(len(phis)):
        for a, b in combinations(regs, 2):
            W.append(np.mean(np.abs(qs[(s, a)] - qs[(s, b)])))
            D.append(abs(xm[a] - xm[b]))
    W, D = np.array(W), np.array(D)
    noise = np.mean([np.mean(np.abs(qs[(i, r)] - qs[(j, r)]))
                     for i, j in combinations(range(len(phis)), 2) for r in regs])
    return (float(np.mean(W / (1 + D)) / noise), float(np.mean(W) / noise),
            float(np.mean(W / (1 + D / sigma)) / noise), float(np.mean(D)))


def main():
    t0 = time.time()
    print("=" * 60)
    print(f"Paper_1 - Step 11: Delta sensitivity of the dominant-feature ratio (B = {B})")
    print("=" * 60)
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    rng = np.random.default_rng(2026)
    rows = []
    for sector, (wfile, folder, feat, cal_regs) in SECTORS.items():
        step(f"{sector}: loading data...")
        d = np.load(wfile, allow_pickle=True)
        split = d["meta_split"]
        te, tr = split == "test", split == "train"
        features = [str(f) for f in d["features"]]
        j = features.index(feat)
        X = d["X"]
        sigma = float(X[tr][:, :, j].mean(axis=1).std())
        xdom = X[te][:, :, j].mean(axis=1)
        del X
        series = np.asarray(d["meta_series_id"][te]).astype(str)
        pelt = pd.read_csv(ROOT / "Results" / folder / "pelt_regimes_test.csv")["pelt_regime"].to_numpy().astype(str)
        families = {
            "calendar": (np.asarray(d["meta_calendar_regime"][te]).astype(str), cal_regs, "cal_vol"),
            "volatility": (np.asarray(d["meta_volatility_regime"][te]).astype(str), ["low", "medium", "high"], "cal_vol"),
            "PELT": (pelt, ["stable", "transition"], "pelt"),
        }
        groups = list(pd.Series(np.arange(len(series))).groupby(series).indices.values())
        exp = ROOT / "Results" / folder / "Explanations"
        phi = {}
        for m in MODELS:
            for me in METHODS:
                arrs = []
                for s in SEEDS:
                    f = np.load(exp / f"{m}_seed{s}_{me}.npz")["feat"].astype(np.float64)
                    arrs.append(f[:, j] / np.abs(f).sum(axis=1).mean())
                phi[(m, me)] = arrs
        keys = [(rt, m, me) for rt in families for m in MODELS for me in METHODS]
        full = np.arange(len(series))
        point = {k: ratios(phi[k[1:]], xdom, sigma, families[k[0]][0], families[k[0]][1], full) for k in keys}
        boot = {k: np.full((B, 3), np.nan) for k in keys}
        step(f"{sector}: sigma = {sigma:.4f}; bootstrapping {len(keys)} settings...")
        for b in range(B):
            pick = rng.integers(0, len(groups), len(groups))
            idx = np.concatenate([groups[k] for k in pick])
            for k in keys:
                boot[k][b] = ratios(phi[k[1:]], xdom, sigma, families[k[0]][0], families[k[0]][1], idx)[:3]
            if (b + 1) % 100 == 0:
                step(f"   {b + 1}/{B}")
        for k in keys:
            rt, m, me = k
            row = {"sector": sector, "regime_type": rt, "family": families[rt][2], "model": m,
                   "method": me, "mean_delta": point[k][3], "sigma": sigma}
            for v_i, v in enumerate(VARIANTS):
                bs = boot[k][:, v_i]
                bs = bs[~np.isnan(bs)]
                row[f"ratio_{v}"] = point[k][v_i]
                row[f"p_{v}"] = (np.sum(bs <= 1.0) + 1) / (len(bs) + 1)
            rows.append(row)

    res = pd.DataFrame(rows)
    for fam in ["cal_vol", "pelt"]:
        mk = res["family"] == fam
        for v in VARIANTS:
            res.loc[mk, f"holm_{v}"] = holm(res.loc[mk, f"p_{v}"])
            res.loc[mk, f"sig_{v}"] = res.loc[mk, f"holm_{v}"] < 0.05
    res.to_csv(OUT_DIR / "Delta_sensitivity.csv", index=False)

    pd.set_option("display.width", 200)
    cnt = res.groupby(["sector", "regime_type"])[[f"sig_{v}" for v in VARIANTS]].sum().astype(int)
    cnt["total"] = res.groupby(["sector", "regime_type"]).size()
    dl = res.groupby(["sector", "regime_type"])[["mean_delta", "sigma"]].first()
    agree = {v: int((res["sig_ESI"] == res[f"sig_{v}"]).sum()) for v in ["W1", "STD"]}
    lines = ["Delta sensitivity of the dominant-feature ratio - Paper_1", "=" * 70,
             f"B = {B} series-level resamples; Holm within each family and variant.", "",
             "Table A. Significant settings per variant",
             cnt.to_string(), "",
             "Totals: " + ", ".join(f"{v} {int(res[f'sig_{v}'].sum())}/{len(res)}" for v in VARIANTS), "",
             f"Same significance decision as ESI: W1 {agree['W1']}/{len(res)}, STD {agree['STD']}/{len(res)}", "",
             "Table B. Mean input shift of the dominant feature (Delta) and training SD (sigma)",
             dl.round(4).to_string(), "",
             "Table C. Ratios per setting",
             res[["sector", "regime_type", "model", "method"] + [f"ratio_{v}" for v in VARIANTS]
                 + [f"sig_{v}" for v in VARIANTS]].round(3).to_string(index=False)]
    text = "\n".join(lines)
    (OUT_DIR / "Delta_sensitivity.txt").write_text(text, encoding="utf-8")
    print("\n" + text)
    print("\n" + "=" * 60)
    print(f"DONE in {(time.time() - t0) / 60:.1f} minutes.")
    print("=" * 60)


if __name__ == "__main__":
    main()