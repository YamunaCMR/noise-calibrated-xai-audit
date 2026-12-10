r"""
09_pelt_regimes.py
Paper_1: Regime-Aware Explanation Stability
Step 9 - Data-driven regimes from change-point detection (PELT).

For every series, PELT (l2 cost, min segment 14 days, BIC-type penalty) is applied to the
daily scaled demand covering the test period (plus the 28 days before it).
A test window is labelled 'transition' if a detected change point lies inside its 35-day
span (28 input days + 7 target days); otherwise 'stable'.

Then, as for the calendar and volatility regimes:
  * dominant-feature ESI / seed-noise ratio, series-level bootstrap 95% CI, Holm correction
  * % of forecasts with past demand as top-1 driver: stable vs transition
  * Cramer's V between PELT regimes and the calendar / volatility regimes

Outputs:
  Results\<sector>\pelt_regimes_test_beta10.csv
  Results\Statistical_Tests\PELT_regimes_beta10.csv
  Results\Statistical_Tests\PELT_regimes_beta10.txt
"""

import sys
import time
from itertools import combinations
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import chi2_contingency

try:
    import ruptures as rpt
except ImportError:
    print("ERROR: run  pip install ruptures")
    sys.exit(1)

ROOT = Path(__file__).resolve().parents[2]
OUT_DIR = ROOT / "Results" / "Statistical_Tests"
MODELS = ["LSTM", "TCN", "Transformer"]
METHODS = ["GSHAP", "IG", "OCC"]
SEEDS = [42, 43, 44, 45, 46]
B = 1000
Q = np.linspace(0.0005, 0.9995, 1000)
PEN_BETA = 10.0
MIN_SIZE = 14
REGS = ["stable", "transition"]
SECTORS = {
    "M5": (ROOT / "Data" / "Processed" / "Retail_M5" / "m5_windows.npz", "M5", "sales_scaled"),
    "Energy": (ROOT / "Data" / "Processed" / "Energy" / "energy_windows.npz", "Energy", "load_scaled"),
    "Mobility": (ROOT / "Data" / "Processed" / "Mobility" / "taxi_windows.npz", "Mobility", "trips_scaled"),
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


def cramers_v(a, b):
    tab = pd.crosstab(a, b)
    chi2 = chi2_contingency(tab, correction=False)[0]
    return float(np.sqrt(chi2 / (tab.values.sum() * (min(tab.shape) - 1))))


def ratio(phis, xdom, labels, idx):
    lab = labels[idx]
    x = xdom[idx]
    masks = {r: lab == r for r in REGS}
    if min(m.sum() for m in masks.values()) < 10:
        return np.nan
    xm = {r: x[masks[r]].mean() for r in REGS}
    qs = {(s, r): np.quantile(phis[s][idx][masks[r]], Q)
          for s in range(len(phis)) for r in REGS}
    esi = [np.mean(np.abs(qs[(s, "stable")] - qs[(s, "transition")]))
           / (1 + abs(xm["stable"] - xm["transition"])) for s in range(len(phis))]
    noise = [np.mean(np.abs(qs[(i, r)] - qs[(j, r)]))
             for i, j in combinations(range(len(phis)), 2) for r in REGS]
    return float(np.mean(esi) / np.mean(noise))


def pelt_labels(Xte, Yte, series, origin):
    labels = np.empty(len(series), dtype=object)
    n_cps = []
    off_in = np.arange(-28, 0).astype("timedelta64[D]")
    off_out = np.arange(0, 7).astype("timedelta64[D]")
    for sid in np.unique(series):
        idx = np.where(series == sid)[0]
        o = origin[idx]
        dates = np.concatenate([(o[:, None] + off_in[None, :]).ravel(),
                                (o[:, None] + off_out[None, :]).ravel()])
        vals = np.concatenate([Xte[idx][:, :, 0].ravel(), Yte[idx].ravel()])
        s = pd.Series(vals, index=dates).groupby(level=0).first().sort_index()
        y = s.to_numpy().astype(float)
        dif = np.diff(y)
        mad = 1.4826 * np.median(np.abs(dif - np.median(dif)))
        sigma2 = max(mad ** 2 / 2.0, 1e-8)
        pen = PEN_BETA * np.log(len(y)) * sigma2
        bk = rpt.Pelt(model="l2", min_size=MIN_SIZE, jump=1).fit(y).predict(pen=pen)
        cps = s.index.to_numpy()[[b for b in bk[:-1]]]
        n_cps.append(len(cps))
        lo = o - np.timedelta64(28, "D")
        hi = o + np.timedelta64(6, "D")
        trans = ((cps[None, :] > lo[:, None]) & (cps[None, :] <= hi[:, None])).any(axis=1) \
            if len(cps) else np.zeros(len(o), dtype=bool)
        labels[idx] = np.where(trans, "transition", "stable")
    return labels.astype(str), n_cps


def main():
    t0 = time.time()
    print("=" * 60)
    print("Paper_1 - Step 9: PELT change-point regimes")
    print("=" * 60)
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    rng = np.random.default_rng(2026)
    rows, info, dom_rows = [], [], []

    for sector, (wfile, folder, dom_name) in SECTORS.items():
        step(f"{sector}: loading windows and detecting change points...")
        d = np.load(wfile, allow_pickle=True)
        te = d["meta_split"] == "test"
        Xte, Yte = d["X"][te], d["Y"][te]
        features = [str(f) for f in d["features"]]
        j = features.index(dom_name)
        series = np.asarray(d["meta_series_id"][te]).astype(str)
        origin = pd.to_datetime(pd.Series(np.asarray(d["meta_origin_date"][te]).astype(str))) \
                   .dt.normalize().to_numpy().astype("datetime64[D]")
        cal = np.asarray(d["meta_calendar_regime"][te]).astype(str)
        vol = np.asarray(d["meta_volatility_regime"][te]).astype(str)
        labels, n_cps = pelt_labels(Xte, Yte, series, origin)
        pd.DataFrame({"series_id": series, "origin_date": origin.astype(str),
                      "pelt_regime": labels}).to_csv(
            ROOT / "Results" / folder / "pelt_regimes_test_beta10.csv", index=False)
        share = 100 * (labels == "transition").mean()
        info.append({"sector": sector, "series": len(np.unique(series)),
                     "mean_change_points_per_series": np.mean(n_cps),
                     "transition_windows_%": share,
                     "cramers_v_vs_calendar": cramers_v(labels, cal),
                     "cramers_v_vs_volatility": cramers_v(labels, vol)})
        step(f"   {np.mean(n_cps):.1f} change points per series, {share:.1f}% transition windows")

        xdom = Xte[:, :, j].mean(axis=1)
        groups = list(pd.Series(np.arange(len(series))).groupby(series).indices.values())
        exp = ROOT / "Results" / folder / "Explanations"
        phi = {}
        for m in MODELS:
            for me in METHODS:
                arrs, shares = [], {r: [] for r in REGS}
                for s in SEEDS:
                    f = np.load(exp / f"{m}_seed{s}_{me}.npz")["feat"].astype(np.float64)
                    arrs.append(f[:, j] / np.abs(f).sum(axis=1).mean())
                    top1 = np.abs(f).argmax(axis=1)
                    for r in REGS:
                        shares[r].append(100 * (top1[labels == r] == j).mean())
                phi[(m, me)] = arrs
                dom_rows.append({"sector": sector, "model": m, "method": me,
                                 "dom_top1_stable_%": np.mean(shares["stable"]),
                                 "dom_top1_transition_%": np.mean(shares["transition"])})

        full = np.arange(len(series))
        point = {k: ratio(v, xdom, labels, full) for k, v in phi.items()}
        boot = {k: np.empty(B) for k in phi}
        step(f"{sector}: bootstrapping ({B} series-level resamples)...")
        for b in range(B):
            pick = rng.integers(0, len(groups), len(groups))
            idx = np.concatenate([groups[k] for k in pick])
            for k in phi:
                boot[k][b] = ratio(phi[k], xdom, labels, idx)
            if (b + 1) % 250 == 0:
                step(f"   {b + 1}/{B}")
        for (m, me), r in point.items():
            bs = boot[(m, me)][~np.isnan(boot[(m, me)])]
            rows.append({"sector": sector, "model": m, "method": me, "ratio": r,
                         "ci_low": np.percentile(bs, 2.5), "ci_high": np.percentile(bs, 97.5),
                         "p": (np.sum(bs <= 1.0) + 1) / (len(bs) + 1)})

    res = pd.DataFrame(rows)
    res["p_holm"] = holm(res["p"])
    res["significant"] = res["p_holm"] < 0.05
    res.to_csv(OUT_DIR / "PELT_regimes_beta10.csv", index=False)
    info = pd.DataFrame(info)
    dom = pd.DataFrame(dom_rows)
    dom["gap_pp"] = dom["dom_top1_stable_%"] - dom["dom_top1_transition_%"]

    pd.set_option("display.width", 200)
    lines = ["PELT change-point regimes (stable vs transition) - Paper_1", "=" * 70,
             f"PELT: l2 cost, min segment {MIN_SIZE} days, penalty {PEN_BETA} x log(n) x sigma^2",
             "Transition = change point inside the 35-day span of the forecast window.", "",
             "Table 1. Detected regimes and overlap with the other regime definitions",
             info.round(3).to_string(index=False), "",
             f"Table 2. Dominant-feature ESI / seed-noise ratio (B = {B}, Holm over {len(res)} tests)",
             res.round({"ratio": 3, "ci_low": 3, "ci_high": 3, "p": 4, "p_holm": 4})
                .to_string(index=False), "",
             "Significant per sector:",
             res.groupby("sector")["significant"].agg(["sum", "count"]).to_string(), "",
             "Table 3. % forecasts with past demand as top-1 driver: stable vs transition",
             dom.round(1).to_string(index=False)]
    text = "\n".join(lines)
    (OUT_DIR / "PELT_regimes_beta10.txt").write_text(text, encoding="utf-8")
    print("\n" + text)
    print("\n" + "=" * 60)
    print(f"DONE in {(time.time() - t0) / 60:.1f} minutes.")
    print("=" * 60)


if __name__ == "__main__":
    main()