r"""
23_two_part_full.py - Paper_1, Step 23: final real-data audit with the FULL cyclic group of shifts.

Part 1 (seed noise): raw bootstrap p-value of rho <= 1 from Steps 7/9 (B = 2000 / 1000).
Part 2 (sampling): seed-averaged dominant-feature W1 between regimes, weighted by 1/(1+Delta), compared with
        ALL circular shifts k = 1..T-1 of the label sequence (same k for every series) = the cyclic group.
Joint p = max(p_part1, p_part2) (intersection-union test); BH within sector x regime type (15 tests).
Also reported: (a) Delta fixed / recomputed under each shift / omitted; (b) restricted shifts of Step 19;
(c) leave-one-seed-out stability (point ratio and Part-2 p with four seeds); (d) BH over each whole family.
Output: Results\Statistical_Tests\Two_part_full.csv, Two_part_full.txt
"""
import time
from itertools import combinations
from multiprocessing import Pool, cpu_count
from pathlib import Path
import numpy as np, pandas as pd

ROOT = Path(__file__).resolve().parents[2]
ST = ROOT / "Results" / "Statistical_Tests"
MODELS = ["LSTM", "TCN", "Transformer", "NBEATS", "PatchTST"]
METHODS = ["GSHAP", "IG", "OCC"]
SEEDS = [42, 43, 44, 45, 46]
Q = np.linspace(0.0005, 0.9995, 1000)
SECTORS = {
    "M5": (ROOT / "Data" / "Processed" / "Retail_M5" / "m5_windows.npz", "M5", "sales_scaled", ["event", "normal", "snap"]),
    "Energy": (ROOT / "Data" / "Processed" / "Energy" / "energy_windows.npz", "Energy", "load_scaled", ["holiday", "weekday", "weekend"]),
    "Mobility": (ROOT / "Data" / "Processed" / "Mobility" / "taxi_windows.npz", "Mobility", "trips_scaled", ["holiday", "weekday", "weekend"]),
}
VOL = ["low", "medium", "high"]
PELT = ["stable", "transition"]
G = {}


def step(m): print(f"[{time.strftime('%H:%M:%S')}] {m}", flush=True)


def bh(p):
    p = np.asarray(p, float); n = len(p); o = np.argsort(p); adj = np.empty(n); run = 1.0
    for k in range(n - 1, -1, -1):
        i = o[k]; run = min(run, p[i] * n / (k + 1)); adj[i] = run
    return adj


def holm(p):
    p = np.asarray(p, float); n = len(p); o = np.argsort(p); adj = np.empty(n); run = 0.0
    for k, i in enumerate(o):
        run = max(run, (n - k) * p[i]); adj[i] = min(1.0, run)
    return adj


def shift(lab, order, k):
    out = np.empty_like(lab)
    for idx in order:
        out[idx] = np.roll(lab[idx], k % len(idx))
    return out


def per_label(phis, lab, regs, xdom):
    """W1 per seed and regime pair, Delta per pair, and seed-noise floor per regime."""
    rr = [r for r in regs if (lab == r).sum() >= 10]
    if len(rr) < 2:
        return None
    qs = {(s, r): np.quantile(phis[s][lab == r], Q) for s in range(len(phis)) for r in rr}
    pairs = list(combinations(rr, 2))
    W = np.array([[np.mean(np.abs(qs[(s, a)] - qs[(s, b)])) for a, b in pairs] for s in range(len(phis))])
    xm = {r: xdom[lab == r].mean() for r in rr}
    D = np.array([abs(xm[a] - xm[b]) for a, b in pairs])
    F = np.array([[np.mean(np.abs(qs[(i, r)] - qs[(j, r)])) for r in rr] for i, j in combinations(range(len(phis)), 2)])
    return pairs, W, D, F


def init(g):
    G.update(g)


def job(key):
    m, me, rt = key
    phis = G["phi"][(m, me)]; lab, regs = G["lab"][rt]; order = G["order"]; xdom = G["xdom"]
    T = G["T"]
    pairs, W0, D0, F0 = per_label(phis, lab, regs, xdom)
    w_fix = 1.0 / (1.0 + D0)
    obs = {"fix": (W0 * w_fix).mean(), "rec": (W0 * w_fix).mean(), "none": W0.mean()}
    loso_obs = [(np.delete(W0, s, 0) * w_fix).mean() for s in range(5)]
    cnt = {"fix": 0, "rec": 0, "none": 0}; cnt_r = 0; n_r = 0; n = 0
    loso_cnt = np.zeros(5)
    for k in range(1, T):
        L = shift(lab, order, k)
        res = per_label(phis, L, regs, xdom)
        if res is None or res[0] != pairs:
            continue
        _, W, D, _ = res
        n += 1
        tf = (W * w_fix).mean()
        cnt["fix"] += tf >= obs["fix"]
        cnt["rec"] += (W / (1.0 + D)).mean() >= obs["rec"]
        cnt["none"] += W.mean() >= obs["none"]
        for s in range(5):
            loso_cnt[s] += (np.delete(W, s, 0) * w_fix).mean() >= loso_obs[s]
        if 28 <= k <= T - 28 and k % 7 != 0:
            n_r += 1; cnt_r += tf >= obs["fix"]
    esi = (W0 / (1.0 + D0)).mean()
    rho = esi / F0.mean()
    # leave-one-seed-out point ratio
    rho_loso = []
    for s in range(5):
        keep = [i for i in range(5) if i != s]
        Fp = [F0[j] for j, (a, b) in enumerate(combinations(range(5), 2)) if a != s and b != s]
        rho_loso.append((np.delete(W0, s, 0) / (1.0 + D0)).mean() / np.mean(Fp))
    out = {"model": m, "method": me, "regime_type": rt, "rho_point": rho, "n_shifts": n,
           "p_full": (cnt["fix"] + 1) / (n + 1), "p_full_recomputed": (cnt["rec"] + 1) / (n + 1),
           "p_full_nodelta": (cnt["none"] + 1) / (n + 1), "p_restricted": (cnt_r + 1) / (n_r + 1),
           "rho_loso_min": min(rho_loso), "rho_loso_max": max(rho_loso),
           "p_full_loso_max": max((loso_cnt + 1) / (n + 1)), "p_full_loso_min": min((loso_cnt + 1) / (n + 1))}
    return out


def main():
    t0 = time.time(); rows = []
    nproc = max(1, min(8, cpu_count() - 2))
    b_cv = pd.read_csv(ST / "Dominant_feature_bootstrap.csv")
    b_pe = pd.read_csv(ST / "PELT_regimes.csv"); b_pe["regime_type"] = "pelt_regime"
    boot = pd.concat([b_cv, b_pe], ignore_index=True)[["sector", "regime_type", "model", "method", "ratio", "p", "p_holm", "significant"]]
    step(f"Step 23 started, {nproc} worker processes")
    for sector, (wfile, folder, dom, cal) in SECTORS.items():
        d = np.load(wfile, allow_pickle=True); te = d["meta_split"] == "test"
        feats = [str(f) for f in d["features"]]; j = feats.index(dom)
        xdom = d["X"][te][:, :, j].mean(axis=1)
        series = np.asarray(d["meta_series_id"][te]).astype(str)
        origin = pd.to_datetime(pd.Series(np.asarray(d["meta_origin_date"][te]).astype(str))).to_numpy()
        pelt = pd.read_csv(ROOT / "Results" / folder / "pelt_regimes_test.csv")["pelt_regime"].astype(str).to_numpy()
        raw = {"calendar_regime": (np.asarray(d["meta_calendar_regime"][te]).astype(str), cal),
               "volatility_regime": (np.asarray(d["meta_volatility_regime"][te]).astype(str), VOL),
               "pelt_regime": (pelt, PELT)}
        groups = list(pd.Series(np.arange(len(series))).groupby(series).indices.values())
        order = [idx[np.argsort(origin[idx])] for idx in groups]
        T = max(len(o) for o in order)
        labs = {}
        for rt, (ls, regs) in raw.items():
            regs = [r for r in regs if (ls == r).sum() >= 10]
            code = {r: i for i, r in enumerate(regs)}
            labs[rt] = (np.array([code.get(v, -1) for v in ls], dtype=np.int8), list(range(len(regs))))
        phi = {}
        exp = ROOT / "Results" / folder / "Explanations"
        for m in MODELS:
            for me in METHODS:
                arrs = []
                for s in SEEDS:
                    f = np.load(exp / f"{m}_seed{s}_{me}.npz")["feat"].astype(np.float64)
                    arrs.append(f[:, j] / np.abs(f).sum(axis=1).mean())
                phi[(m, me)] = arrs
        g = dict(phi=phi, lab=labs, order=order, xdom=xdom, T=T)
        keys = [(m, me, rt) for rt in raw for m in MODELS for me in METHODS]
        step(f"{sector}: {len(order)} series, up to {T} windows per series -> {T-1} shifts; {len(keys)} tests")
        with Pool(nproc, initializer=init, initargs=(g,)) as pool:
            for r in pool.imap_unordered(job, keys):
                r["sector"] = sector; rows.append(r)
        step(f"{sector}: done ({time.time()-t0:.0f} s)")

    R = pd.DataFrame(rows).merge(boot, on=["sector", "regime_type", "model", "method"], how="left")
    R = R.rename(columns={"p": "p_part1", "p_holm": "p_part1_holm", "significant": "sig_conventional"})
    R["sig_conventional"] = R["sig_conventional"].astype(bool)
    R["fam"] = np.where(R.regime_type == "pelt_regime", "pelt", "cal_vol")
    cell = ["sector", "regime_type"]
    for v in ["p_full", "p_full_recomputed", "p_full_nodelta", "p_restricted", "p_full_loso_max"]:
        R["joint_" + v] = np.maximum(R.p_part1, R[v])
        R["q_" + v] = R.groupby(cell)["joint_" + v].transform(lambda p: bh(p.to_numpy()))
        R["drift_" + v] = R["q_" + v] < 0.05
    R["q_fam"] = R.groupby("fam")["joint_p_full"].transform(lambda p: bh(p.to_numpy()))
    R["drift_fam"] = R.q_fam < 0.05
    R["q_holm_cell"] = R.groupby(cell)["joint_p_full"].transform(lambda p: holm(p.to_numpy()))
    R["drift_holm_cell"] = R.q_holm_cell < 0.05
    R = R.sort_values(["sector", "regime_type", "model", "method"])
    R.to_csv(ST / "Two_part_full.csv", index=False)
    C = R.groupby(cell).agg(total=("model", "size"), conventional=("sig_conventional", "sum"),
                            two_part=("drift_p_full", "sum"), two_part_fam=("drift_fam", "sum"),
                            two_part_holm=("drift_holm_cell", "sum"),
                            delta_recomputed=("drift_p_full_recomputed", "sum"), no_delta=("drift_p_full_nodelta", "sum"),
                            restricted=("drift_p_restricted", "sum"), loso_worst=("drift_p_full_loso_max", "sum"),
                            min_p_part2=("p_full", "min"), n_shifts=("n_shifts", "median"))
    pd.set_option("display.width", 250); pd.set_option("display.max_columns", 40)
    show = ["sector", "regime_type", "model", "method", "ratio", "p_part1", "p_full", "p_full_recomputed",
            "p_full_nodelta", "p_restricted", "joint_p_full", "q_p_full", "sig_conventional", "drift_p_full",
            "rho_loso_min", "p_full_loso_max"]
    tot = lambda c: int(R[c].sum())
    L = ["Final two-part audit with the full cyclic group of shifts - Paper_1", "=" * 90,
         "Part 1 = raw bootstrap p (Steps 7/9). Part 2 = all T-1 same-shift rotations of the labels.",
         "joint p = max(Part 1, Part 2); drift = BH-adjusted joint p < 0.05 within sector x regime type.",
         "Variants: Delta recomputed under each shift; no Delta; restricted shifts (Step 19); worst leave-one-seed-out;",
         "BH over the whole family (fam); Holm within cell.", "",
         R[show].round(4).to_string(index=False), "", "Counts of drift claims (out of 15 per cell)", C.to_string(), "",
         f"TOTAL conventional {tot('sig_conventional')}/135 | two-part (full group, joint p, BH cell) {tot('drift_p_full')}/135 | "
         f"BH family {tot('drift_fam')} | Holm cell {tot('drift_holm_cell')} | Delta recomputed {tot('drift_p_full_recomputed')} | "
         f"no Delta {tot('drift_p_full_nodelta')} | restricted {tot('drift_p_restricted')} | worst LOSO {tot('drift_p_full_loso_max')}",
         f"Leave-one-seed-out: point ratio stays > 1 in all five subsets for "
         f"{int(((R.rho_loso_min > 1) & (R.rho_point > 1)).sum())} of {int((R.rho_point > 1).sum())} settings with ratio > 1"]
    txt = "\n".join(L); (ST / "Two_part_full.txt").write_text(txt, encoding="utf-8")
    print(txt); print(f"DONE in {(time.time()-t0)/60:.1f} min")


if __name__ == "__main__":
    main()
