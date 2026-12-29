r"""
17_two_part_real.py - Paper_1, Step 17: two-part audit of dominant-feature drift on the real data.
Part 1 (seed noise): series-level cluster-bootstrap test of rho_j > 1 (Steps 7 and 9; Holm-adjusted
        p values are read from Dominant_feature_bootstrap.csv and PELT_regimes.csv).
Part 2 (sampling): the seed-averaged dominant-feature ESI (numerator of rho_j) is compared with its
        circular-shift null: every series' regime-label sequence is shifted by the same number of
        days k (all k from 28 to T-28), which keeps the run structure of the labels and their
        alignment across series but breaks their link with the attributions.
        p_perm = (#{null >= observed} + 1) / (n_shifts + 1);  Benjamini-Hochberg within each family.
Drift is reported only if both parts are significant.
Output: Results\Statistical_Tests\Two_part_audit.csv, Two_part_audit.txt
"""
import time
from itertools import combinations
from pathlib import Path
import numpy as np, pandas as pd

ROOT = Path(__file__).resolve().parents[2]
ST = ROOT / "Results" / "Statistical_Tests"
MODELS = ["LSTM", "TCN", "Transformer", "NBEATS", "PatchTST"]
METHODS = ["GSHAP", "IG", "OCC"]
SEEDS = [42, 43, 44, 45, 46]
Q = np.linspace(0.0005, 0.9995, 1000)
MIN_SHIFT = 28
SECTORS = {
    "M5": (ROOT / "Data" / "Processed" / "Retail_M5" / "m5_windows.npz", "M5", "sales_scaled", ["event", "normal", "snap"]),
    "Energy": (ROOT / "Data" / "Processed" / "Energy" / "energy_windows.npz", "Energy", "load_scaled", ["holiday", "weekday", "weekend"]),
    "Mobility": (ROOT / "Data" / "Processed" / "Mobility" / "taxi_windows.npz", "Mobility", "trips_scaled", ["holiday", "weekday", "weekend"]),
}
VOL = ["low", "medium", "high"]
PELT = ["stable", "transition"]


def step(m): print(f"[{time.strftime('%H:%M:%S')}] {m}", flush=True)


def bh(p):
    p = np.asarray(p, float); n = len(p); o = np.argsort(p); adj = np.empty(n); run = 1.0
    for k in range(n - 1, -1, -1):
        i = o[k]; run = min(run, p[i] * n / (k + 1)); adj[i] = run
    return adj


def esi_num(phis, xdom, lab, regs):
    masks = {r: lab == r for r in regs}
    regs = [r for r in regs if masks[r].sum() >= 10]
    xm = {r: xdom[masks[r]].mean() for r in regs}
    qs = {(s, r): np.quantile(phis[s][masks[r]], Q) for s in range(len(phis)) for r in regs}
    return float(np.mean([np.mean(np.abs(qs[(s, a)] - qs[(s, b)])) / (1 + abs(xm[a] - xm[b]))
                          for s in range(len(phis)) for a, b in combinations(regs, 2)]))


def shifted(lab, order_by_series, k):
    out = np.empty_like(lab)
    for idx in order_by_series:
        out[idx] = np.roll(lab[idx], k % len(idx))
    return out


def main():
    t0 = time.time(); rows = []
    boot_cv = pd.read_csv(ST / "Dominant_feature_bootstrap.csv")
    boot_pe = pd.read_csv(ST / "PELT_regimes.csv"); boot_pe["regime_type"] = "pelt_regime"
    boot = pd.concat([boot_cv, boot_pe], ignore_index=True)
    for sector, (wfile, folder, dom, cal) in SECTORS.items():
        step(f"{sector}: loading...")
        d = np.load(wfile, allow_pickle=True); te = d["meta_split"] == "test"
        feats = [str(f) for f in d["features"]]; j = feats.index(dom)
        xdom = d["X"][te][:, :, j].mean(axis=1)
        series = np.asarray(d["meta_series_id"][te]).astype(str)
        origin = pd.to_datetime(pd.Series(np.asarray(d["meta_origin_date"][te]).astype(str))).to_numpy()
        pelt = pd.read_csv(ROOT / "Results" / folder / "pelt_regimes_test.csv")["pelt_regime"].astype(str).to_numpy()
        assert len(pelt) == len(series)
        labels = {"calendar_regime": (np.asarray(d["meta_calendar_regime"][te]).astype(str), cal),
                  "volatility_regime": (np.asarray(d["meta_volatility_regime"][te]).astype(str), VOL),
                  "pelt_regime": (pelt, PELT)}
        order = [idx[np.argsort(origin[idx])] for idx in pd.Series(np.arange(len(series))).groupby(series).indices.values()]
        T = min(len(o) for o in order); shifts = list(range(MIN_SHIFT, T - MIN_SHIFT + 1))
        exp = ROOT / "Results" / folder / "Explanations"
        phi = {}
        for m in MODELS:
            for me in METHODS:
                arrs = []
                for s in SEEDS:
                    f = np.load(exp / f"{m}_seed{s}_{me}.npz")["feat"].astype(np.float64)
                    arrs.append(f[:, j] / np.abs(f).sum(axis=1).mean())
                phi[(m, me)] = arrs
        step(f"{sector}: {len(order)} series, {len(shifts)} circular shifts per test")
        for rt, (lab, regs) in labels.items():
            obs = {k: esi_num(v, xdom, lab, regs) for k, v in phi.items()}
            cnt = {k: 0 for k in phi}; nullsum = {k: [] for k in phi}
            for sh in shifts:
                ls = shifted(lab, order, sh)
                for k, v in phi.items():
                    e = esi_num(v, xdom, ls, regs); nullsum[k].append(e); cnt[k] += e >= obs[k]
            for (m, me), o in obs.items():
                nl = np.array(nullsum[(m, me)])
                rows.append({"sector": sector, "regime_type": rt, "model": m, "method": me,
                             "esi_obs": o, "null_mean": nl.mean(), "null_q95": np.quantile(nl, 0.95),
                             "p_perm": (cnt[(m, me)] + 1) / (len(shifts) + 1)})
            step(f"   {rt} done ({time.time()-t0:.0f} s)")
    R = pd.DataFrame(rows)
    R = R.merge(boot[["sector", "regime_type", "model", "method", "ratio", "p_holm", "significant"]],
                on=["sector", "regime_type", "model", "method"], how="left")
    R = R.rename(columns={"p_holm": "p_boot_holm", "significant": "sig_old"})
    R["fam"] = np.where(R.regime_type == "pelt_regime", "pelt", "cal_vol")
    R["p_perm_bh"] = R.groupby("fam")["p_perm"].transform(lambda p: bh(p.to_numpy()))
    R["sig_perm"] = R["p_perm_bh"] < 0.05
    R["sig_new"] = R["sig_old"].astype(bool) & R["sig_perm"]
    R.to_csv(ST / "Two_part_audit.csv", index=False)
    pd.set_option("display.width", 220)
    cnt = R.groupby(["sector", "regime_type"]).agg(total=("sig_old", "size"), old=("sig_old", "sum"),
                                                     sampling=("sig_perm", "sum"), two_part=("sig_new", "sum"))
    L = ["Two-part audit of dominant-feature drift - Paper_1", "=" * 70,
         f"Part 1: bootstrap rho > 1 (Holm, from Steps 7/9). Part 2: circular-shift null of the seed-averaged ESI",
         f"(shifts {MIN_SHIFT}..T-{MIN_SHIFT} days, same shift for all series; BH within family). Drift = both.", "",
         R.drop(columns=["fam"]).round(4).to_string(index=False), "",
         "Counts of significant settings", cnt.to_string(), "",
         "By model", R.groupby(["fam", "model"])[["sig_old", "sig_new"]].sum().to_string(), "",
         "By method", R.groupby(["fam", "method"])[["sig_old", "sig_new"]].sum().to_string(), "",
         f"TOTAL calendar+volatility: old {int(R[R.fam=='cal_vol'].sig_old.sum())}/90, two-part {int(R[R.fam=='cal_vol'].sig_new.sum())}/90",
         f"TOTAL change points: old {int(R[R.fam=='pelt'].sig_old.sum())}/45, two-part {int(R[R.fam=='pelt'].sig_new.sum())}/45"]
    txt = "\n".join(L); (ST / "Two_part_audit.txt").write_text(txt, encoding="utf-8")
    print(txt); print(f"DONE in {(time.time()-t0)/60:.1f} min")


if __name__ == "__main__":
    main()
