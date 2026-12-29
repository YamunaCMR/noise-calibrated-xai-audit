r"""
26_power_v2.py - Paper_1, Step 26: size and power of the two-part test on the REAL attributions with the
EXACT group statistic: Part 2 uses all T-1 same-shift rotations and RECOMPUTES Delta under every shift.
Also reported: Delta fixed (Step 24) and no Delta. Multiplicity: Holm (main) and BH within each cell of 15 tests,
the same correction for the conventional test and for the two-part test.

Pseudo-regime: the real regime labels of every series are rolled by a fixed shift k0 (two values, away
from half a year), so they keep the real run structure but have no real link to the attributions.
A shift of delta x SD is added to the attributions of one pseudo-regime (equal for all seeds), in the
direction that moves it AWAY from the other windows (so it cannot cancel an existing difference).
  delta = 0  -> empirical false-alarm rate;  delta > 0 -> power.
Part 1 = series-level cluster bootstrap of rho > 1 (B_PC resamples).
Part 2 = same-shift circular null of the seed-averaged W1 x 1/(1+Delta_obs) (shifts multiple of 7 removed).
Also reported: false alarms of the OLD test (part 1 alone).
Multiplicity: BH within sector x regime type x delta x k0 (15 tests) for both parts.
Output: Results\Statistical_Tests\Power_full.csv, Power_full.txt
"""
import sys, time, zlib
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
MIN_SHIFT = 28
DELTAS = [0.0, 0.2, 0.4]
DIRS = [1.0, -1.0]          # +1: shift away from the other windows; -1: shift towards them
K0_FRAC = [0.12, 0.25, 0.38]  # position of k0 in the shifts 28..T-28 (away from half a year)
B_PC = 299
SECTORS = {
    "M5": (ROOT / "Data" / "Processed" / "Retail_M5" / "m5_windows.npz", "M5", "sales_scaled", ["event", "normal", "snap"]),
    "Energy": (ROOT / "Data" / "Processed" / "Energy" / "energy_windows.npz", "Energy", "load_scaled", ["holiday", "weekday", "weekend"]),
    "Mobility": (ROOT / "Data" / "Processed" / "Mobility" / "taxi_windows.npz", "Mobility", "trips_scaled", ["holiday", "weekday", "weekend"]),
}
VOL = ["low", "medium", "high"]
PELT = ["stable", "transition"]
G = {}
K0LOG = []


def step(m): print(f"[{time.strftime('%H:%M:%S')}] {m}", flush=True)


def bh(p):
    p = np.asarray(p, float); n = len(p); o = np.argsort(p); adj = np.empty(n); run = 1.0
    for k in range(n - 1, -1, -1):
        i = o[k]; run = min(run, p[i] * n / (k + 1)); adj[i] = run
    return adj


def stat_fixed(phis, lab, regs, w):
    qs = {}
    for r in regs:
        m = lab == r
        if m.sum() < 2:
            return np.nan
        for s in range(len(phis)):
            qs[(s, r)] = np.quantile(phis[s][m], Q)
    return float(np.mean([np.mean(np.abs(qs[(s, a)] - qs[(s, b)])) * w[(a, b)]
                          for s in range(len(phis)) for a, b in combinations(regs, 2)]))


def holm(p):
    p = np.asarray(p, float); n = len(p); o = np.argsort(p); adj = np.empty(n); run = 0.0
    for k, i in enumerate(o):
        run = max(run, min(1.0, (n - k) * p[i])); adj[i] = run
    return adj


def stat3(phis, lab, regs, w, xdom):
    qs = {}; xm = {}
    for r in regs:
        m = lab == r
        if m.sum() < 2:
            return (np.nan, np.nan, np.nan)
        xm[r] = xdom[m].mean()
        for s in range(len(phis)):
            qs[(s, r)] = np.quantile(phis[s][m], Q)
    f, c, n = [], [], []
    for s in range(len(phis)):
        for a, b in combinations(regs, 2):
            d = np.mean(np.abs(qs[(s, a)] - qs[(s, b)]))
            f.append(d * w[(a, b)]); c.append(d / (1 + abs(xm[a] - xm[b]))); n.append(d)
    return (float(np.mean(f)), float(np.mean(c)), float(np.mean(n)))


def rho(phis, xdom, lab, regs, idx):
    lab = lab[idx]; x = xdom[idx]
    rr = [r for r in regs if (lab == r).sum() >= 10]
    xm = {r: x[lab == r].mean() for r in rr}
    sub = [p[idx] for p in phis]
    qs = {(s, r): np.quantile(sub[s][lab == r], Q) for s in range(len(phis)) for r in rr}
    esi = [np.mean(np.abs(qs[(s, a)] - qs[(s, b)])) / (1 + abs(xm[a] - xm[b]))
           for s in range(len(phis)) for a, b in combinations(rr, 2)]
    noise = [np.mean(np.abs(qs[(i, r)] - qs[(j, r)])) for i, j in combinations(range(len(phis)), 2) for r in rr]
    return float(np.mean(esi) / np.mean(noise))


def shift_same(lab, order, k):
    out = np.empty_like(lab)
    for idx in order:
        out[idx] = np.roll(lab[idx], k % len(idx))
    return out


def init(g):
    G.update(g)


def job(key):
    m, me, rt, ki, delta, dr = key
    lab, regs, w, target = G["pseudo"][(rt, ki)]
    order = G["order"]; T = G["T"]
    base = G["phi"][(m, me)]
    avg = np.mean(base, axis=0)
    tm = lab == target
    sd = np.std(avg)
    sign = 1.0 if np.median(avg[tm]) >= np.median(avg[~tm]) else -1.0
    phis = [p + dr * sign * delta * sd * tm for p in base]
    xdom = G["xdom"]
    obs = stat3(phis, lab, regs, w, xdom)
    NS = np.array([stat3(phis, shift_same(lab, order, k), regs, w, xdom) for k in range(1, T)])
    pv = {}
    for i, nm in enumerate(["fix", "rc", "nd"]):
        ns = NS[:, i]; ns = ns[~np.isnan(ns)]
        pv[nm] = (np.sum(ns >= obs[i]) + 1) / (len(ns) + 1)
    full = np.arange(len(lab))
    r0 = rho(phis, G["xdom"], lab, regs, full)
    rng = np.random.default_rng(zlib.crc32(f"{m}{me}{rt}{ki}{delta}{dr}".encode()))
    groups = G["groups"]; bs = np.empty(B_PC)
    for b in range(B_PC):
        idx = np.concatenate([groups[k] for k in rng.integers(0, len(groups), len(groups))])
        bs[b] = rho(phis, G["xdom"], lab, regs, idx)
    return {"model": m, "method": me, "regime_type": rt, "k0_id": ki, "delta": delta, "direction": dr,
            "target": G["names"][rt][-1], "rho": r0, "p_boot": (np.sum(bs <= 1) + 1) / (B_PC + 1),
            "p_shift_fix": pv["fix"], "p_shift_rc": pv["rc"], "p_shift_nd": pv["nd"]}


def main():
    quick = len(sys.argv) > 1 and sys.argv[1] == "quick"
    t0 = time.time(); rows = []
    nproc = max(1, min(8, cpu_count() - 2))
    rng = np.random.default_rng(2028)
    step(f"Step 26 started, {nproc} worker processes{' (QUICK)' if quick else ''}")
    for sector, (wfile, folder, dom, cal) in SECTORS.items():
        step(f"{sector}: loading...")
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
        ks = [k for k in range(MIN_SHIFT, min(len(o) for o in order) - MIN_SHIFT + 1) if k % 7 != 0]
        pseudo, names = {}, {}
        for rt, (lab_s, regs_s) in raw.items():
            regs_s = [r for r in regs_s if (lab_s == r).sum() >= 10]
            code = {r: i for i, r in enumerate(regs_s)}
            lab = np.array([code.get(v, -1) for v in lab_s], dtype=np.int8)
            regs = list(range(len(regs_s))); names[rt] = regs_s
            for ki, fr in enumerate(K0_FRAC):
                k0 = ks[int(fr * len(ks))]
                pl = shift_same(lab, order, k0)
                xm = {r: xdom[pl == r].mean() for r in regs}
                w = {(a, b): 1.0 / (1 + abs(xm[a] - xm[b])) for a, b in combinations(regs, 2)}
                pseudo[(rt, ki)] = (pl, regs, w, regs[-1])
                K0LOG.append(f"{sector} {rt}: k0 = {k0} days, label agreement with real = {np.mean(pl == lab):.2f}")
                step(f"   {rt}: k0 = {k0} days, label agreement with real = {np.mean(pl == lab):.2f}")
        phi = {}
        exp = ROOT / "Results" / folder / "Explanations"
        for m in MODELS:
            for me in METHODS:
                arrs = []
                for s in SEEDS:
                    f = np.load(exp / f"{m}_seed{s}_{me}.npz")["feat"].astype(np.float64)
                    arrs.append(f[:, j] / np.abs(f).sum(axis=1).mean())
                phi[(m, me)] = arrs
        g = dict(phi=phi, pseudo=pseudo, names=names, xdom=xdom, groups=groups, order=order, T=T)
        keys = [(m, me, rt, ki, dl, dr) for dl in DELTAS for dr in (DIRS if dl > 0 else [1.0]) for rt in raw
                for ki in range(len(K0_FRAC)) for m in MODELS for me in METHODS]
        if quick:
            keys = [k for k in keys if k[1] == "GSHAP" and k[0] in ("LSTM", "TCN")]
        step(f"{sector}: {len(order)} series, T={T}, {len(keys)} runs...")
        with Pool(nproc, initializer=init, initargs=(g,)) as pool:
            for i, r in enumerate(pool.imap_unordered(job, keys)):
                r["sector"] = sector; rows.append(r)
                if (i + 1) % 30 == 0:
                    step(f"   {i+1}/{len(keys)} ({time.time()-t0:.0f} s)")
        step(f"{sector}: done ({time.time()-t0:.0f} s)")

    P = pd.DataFrame(rows).sort_values(["sector", "regime_type", "delta", "direction", "k0_id", "model", "method"])
    cell = ["sector", "regime_type", "delta", "direction", "k0_id"]
    for cn, fn in [("holm", holm), ("bh", bh)]:
        P[f"conv_{cn}"] = P.groupby(cell)["p_boot"].transform(lambda p: fn(p.to_numpy())) < 0.05
        for nm in ["fix", "rc", "nd"]:
            P[f"joint_{nm}"] = np.maximum(P.p_boot, P[f"p_shift_{nm}"])
            P[f"two_{nm}_{cn}"] = P.groupby(cell)[f"joint_{nm}"].transform(lambda p: fn(p.to_numpy())) < 0.05
    P["two_rc_raw"] = P.joint_rc < 0.05
    P.to_csv(ST / "Power_v2.csv", index=False)
    def kn(x): return f"{int(x.sum())}/{len(x)}"
    cols = ["conv_holm", "two_rc_holm", "two_rc_bh", "two_fix_holm", "two_nd_holm", "conv_bh", "two_fix_bh", "two_rc_raw"]
    S = P.groupby(["sector", "regime_type", "delta", "direction"]).agg(rho_median=("rho", "median"), **{c: (c, kn) for c in cols})
    A = P.groupby(["delta", "direction"]).agg(**{c: (c, kn) for c in cols})
    pd.set_option("display.width", 260); pd.set_option("display.max_columns", 20)
    L = ["Size and power of the two-part test with Delta recomputed under every shift (Step 26) - Paper_1", "=" * 90,
         "Pseudo-regimes: real labels rolled by k0 (3 values); planted shift delta x SD in one pseudo-regime, all seeds;",
         "direction +1 = away from the other windows, -1 = towards them.",
         f"Part 1: cluster bootstrap rho>1 (B={B_PC}); Part 2: all T-1 same-shift rotations.",
         "two_rc = MAIN test (Delta recomputed under every shift); two_fix = Delta fixed (Step 24); two_nd = no Delta.",
         "_holm / _bh = correction within each cell of 15 tests; conv = Part 1 alone; raw = unadjusted joint p < 0.05.",
         "delta = 0 rows: FALSE-ALARM rate.  delta > 0 rows: POWER.", "",
         S.to_string(), "", "Pooled over sectors and regime types:", A.to_string()]
    L += ["", "Label shifts k0 used for the pseudo-regimes:"] + K0LOG
    txt = "\n".join(L); (ST / "Power_v2.txt").write_text(txt, encoding="utf-8")
    print(txt); print(f"DONE in {(time.time()-t0)/60:.1f} min")


if __name__ == "__main__":
    main()
