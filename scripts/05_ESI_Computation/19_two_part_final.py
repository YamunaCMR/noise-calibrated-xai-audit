r"""
19_two_part_final.py - Paper_1, Step 19: final two-part audit + size/power check on the real attributions.

Changes against Step 17
  1. Sampling statistic: seed-averaged dominant-feature W1 between regimes, weighted by 1/(1+Delta) with
     Delta fixed at its OBSERVED value (Delta no longer moves with the shifted labels).
  2. Circular shifts that are multiples of 7 days are excluded (they re-create the weekly labels).
  3. Two nulls:  (a) SAME shift for all series (keeps cross-series alignment; conservative; primary)
                 (b) INDEPENDENT random shift per series (finer p-value resolution; sensitivity)
  4. Multiplicity: BH within each sector x regime type (15 tests), also BH over each whole family.
  5. Size and power on the REAL attributions: a pseudo-regime is made by rolling the real labels by a fixed
     non-weekly shift k0 (so it has the real run structure but no real link to the attributions). A known
     shift of delta x SD is added to the attributions of one pseudo-regime, equal for all seeds.
     delta = 0 gives the empirical false-alarm rate of each test; delta > 0 gives its power.
Part 1 (seed noise) = series-level cluster bootstrap of rho > 1 (Step 7/9 p values for the real data;
recomputed with B_PC resamples inside the positive control).
Outputs: Results\Statistical_Tests\Two_part_final.csv, Two_part_final_power.csv, Two_part_final.txt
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
R_IND = 499            # independent-shift draws (real data)
PC_DELTAS = [0.0, 0.05, 0.1, 0.2]
PC_SAME = 99           # max same-shift draws inside positive control
PC_IND = 99            # independent draws inside positive control
B_PC = 99              # bootstrap resamples inside positive control
SECTORS = {
    "M5": (ROOT / "Data" / "Processed" / "Retail_M5" / "m5_windows.npz", "M5", "sales_scaled", ["event", "normal", "snap"]),
    "Energy": (ROOT / "Data" / "Processed" / "Energy" / "energy_windows.npz", "Energy", "load_scaled", ["holiday", "weekday", "weekend"]),
    "Mobility": (ROOT / "Data" / "Processed" / "Mobility" / "taxi_windows.npz", "Mobility", "trips_scaled", ["holiday", "weekday", "weekend"]),
}
VOL = ["low", "medium", "high"]
PELT = ["stable", "transition"]
TARGET = {"calendar_regime": -1, "volatility_regime": -1, "pelt_regime": -1}   # last regime in list gets the planted effect

G = {}   # per-worker globals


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


def valid_regs(lab, regs):
    return [r for r in regs if (lab == r).sum() >= 10]


def stat_fixed(phis, lab, regs, w):
    """seed-averaged W1 between regimes, weights w[(a,b)] = 1/(1+Delta_obs)."""
    qs = {}
    for r in regs:
        m = lab == r
        if m.sum() < 2:
            return np.nan
        for s in range(len(phis)):
            qs[(s, r)] = np.quantile(phis[s][m], Q)
    return float(np.mean([np.mean(np.abs(qs[(s, a)] - qs[(s, b)])) * w[(a, b)]
                          for s in range(len(phis)) for a, b in combinations(regs, 2)]))


def rho(phis, xdom, lab, regs, idx):
    lab = lab[idx]; x = xdom[idx]
    rr = [r for r in regs if (lab == r).sum() >= 10]
    xm = {r: x[lab == r].mean() for r in rr}
    qs = {(s, r): np.quantile(phis[s][idx][lab == r], Q) for s in range(len(phis)) for r in rr}
    esi = [np.mean(np.abs(qs[(s, a)] - qs[(s, b)])) / (1 + abs(xm[a] - xm[b]))
           for s in range(len(phis)) for a, b in combinations(rr, 2)]
    noise = [np.mean(np.abs(qs[(i, r)] - qs[(j, r)])) for i, j in combinations(range(len(phis)), 2) for r in rr]
    return float(np.mean(esi) / np.mean(noise))


def shift_same(lab, order, k):
    out = np.empty_like(lab)
    for idx in order:
        out[idx] = np.roll(lab[idx], k % len(idx))
    return out


def shift_ind(lab, order, ks):
    out = np.empty_like(lab)
    for idx, k in zip(order, ks):
        out[idx] = np.roll(lab[idx], k % len(idx))
    return out


def allowed(T):
    return [k for k in range(MIN_SHIFT, T - MIN_SHIFT + 1) if k % 7 != 0]


def init(g):
    G.update(g)


def sampling_p(phis, lab, regs, w, same_list, ind_list):
    obs = stat_fixed(phis, lab, regs, w)
    ns = np.array([stat_fixed(phis, L, regs, w) for L in same_list])
    ni = np.array([stat_fixed(phis, L, regs, w) for L in ind_list])
    ns = ns[~np.isnan(ns)]; ni = ni[~np.isnan(ni)]
    return obs, ns, ni, (np.sum(ns >= obs) + 1) / (len(ns) + 1), (np.sum(ni >= obs) + 1) / (len(ni) + 1)


def job_real(key):
    m, me, rt = key
    phis = G["phi"][(m, me)]; lab, regs, w = G["lab"][rt]
    obs, ns, ni, ps, pi = sampling_p(phis, lab, regs, w, G["same"][rt], G["ind"][rt])
    return {"model": m, "method": me, "regime_type": rt, "stat_obs": obs, "null_same_mean": ns.mean(),
            "null_same_q95": np.quantile(ns, 0.95), "p_same": ps, "n_same": len(ns),
            "null_ind_mean": ni.mean(), "p_ind": pi, "n_ind": len(ni)}


def job_pc(key):
    m, me, rt, delta = key
    lab, regs, w = G["plab"][rt]
    target = regs[TARGET[rt]]; tname = G["names"][rt][TARGET[rt]]
    base = G["phi"][(m, me)]
    sd = np.std(np.mean(base, axis=0))
    tm = lab == target
    phis = [p + delta * sd * tm for p in base]
    obs, ns, ni, ps, pi = sampling_p(phis, lab, regs, w, G["same_pc"][rt], G["ind_pc"][rt])
    full = np.arange(len(lab))
    r0 = rho(phis, G["xdom"], lab, regs, full)
    rng = np.random.default_rng(zlib.crc32(f"{m}{me}{rt}{delta}".encode()))
    groups = G["groups"]; bs = np.empty(B_PC)
    for b in range(B_PC):
        idx = np.concatenate([groups[k] for k in rng.integers(0, len(groups), len(groups))])
        bs[b] = rho(phis, G["xdom"], lab, regs, idx)
    return {"model": m, "method": me, "regime_type": rt, "delta": delta, "target": tname, "rho": r0,
            "p_boot": (np.sum(bs <= 1) + 1) / (B_PC + 1), "p_same": ps, "p_ind": pi}


def main():
    quick = len(sys.argv) > 1 and sys.argv[1] == "quick"
    t0 = time.time(); real_rows = []; pc_rows = []
    nproc = max(1, min(8, cpu_count() - 2))
    boot_cv = pd.read_csv(ST / "Dominant_feature_bootstrap.csv")
    boot_pe = pd.read_csv(ST / "PELT_regimes.csv"); boot_pe["regime_type"] = "pelt_regime"
    boot = pd.concat([boot_cv, boot_pe], ignore_index=True)
    rng = np.random.default_rng(2027)
    step(f"Step 19 started, {nproc} worker processes")
    for sector, (wfile, folder, dom, cal) in SECTORS.items():
        step(f"{sector}: loading...")
        d = np.load(wfile, allow_pickle=True); te = d["meta_split"] == "test"
        feats = [str(f) for f in d["features"]]; j = feats.index(dom)
        xdom = d["X"][te][:, :, j].mean(axis=1)
        series = np.asarray(d["meta_series_id"][te]).astype(str)
        origin = pd.to_datetime(pd.Series(np.asarray(d["meta_origin_date"][te]).astype(str))).to_numpy()
        pelt = pd.read_csv(ROOT / "Results" / folder / "pelt_regimes_test.csv")["pelt_regime"].astype(str).to_numpy()
        assert len(pelt) == len(series)
        raw = {"calendar_regime": (np.asarray(d["meta_calendar_regime"][te]).astype(str), cal),
               "volatility_regime": (np.asarray(d["meta_volatility_regime"][te]).astype(str), VOL),
               "pelt_regime": (pelt, PELT)}
        groups = list(pd.Series(np.arange(len(series))).groupby(series).indices.values())
        order = [idx[np.argsort(origin[idx])] for idx in groups]
        T = min(len(o) for o in order); ks = allowed(T)
        labs, plabs, same, ind, same_pc, ind_pc, agree = {}, {}, {}, {}, {}, {}, {}
        names = {}
        for rt, (lab_s, regs_s) in raw.items():
            regs_s = valid_regs(lab_s, regs_s)
            code = {r: i for i, r in enumerate(regs_s)}
            lab = np.array([code.get(v, -1) for v in lab_s], dtype=np.int8)
            regs = list(range(len(regs_s))); names[rt] = regs_s
            xm = {r: xdom[lab == r].mean() for r in regs}
            w = {(a, b): 1.0 / (1 + abs(xm[a] - xm[b])) for a, b in combinations(regs, 2)}
            labs[rt] = (lab, regs, w)
            same[rt] = [shift_same(lab, order, k) for k in ks]
            ind[rt] = [shift_ind(lab, order, rng.choice(ks, len(order))) for _ in range(R_IND if not quick else 49)]
            k0 = ks[len(ks) // 2]
            plab = shift_same(lab, order, k0)
            pxm = {r: xdom[plab == r].mean() for r in regs}
            pw_ = {(a, b): 1.0 / (1 + abs(pxm[a] - pxm[b])) for a, b in combinations(regs, 2)}
            plabs[rt] = (plab, regs, pw_)
            pick = rng.choice(len(ks), min(PC_SAME, len(ks)), replace=False)
            same_pc[rt] = [shift_same(plab, order, ks[i]) for i in pick]
            ind_pc[rt] = [shift_ind(plab, order, rng.choice(ks, len(order))) for _ in range(PC_IND)]
            all_k = range(MIN_SHIFT, T - MIN_SHIFT + 1)
            agree[rt] = (np.mean([np.mean(shift_same(lab, order, k) == lab) for k in all_k if k % 7 == 0] or [np.nan]),
                         np.mean([np.mean(L == lab) for L in same[rt]]))
        phi = {}
        exp = ROOT / "Results" / folder / "Explanations"
        for m in MODELS:
            for me in METHODS:
                arrs = []
                for s in SEEDS:
                    f = np.load(exp / f"{m}_seed{s}_{me}.npz")["feat"].astype(np.float64)
                    arrs.append(f[:, j] / np.abs(f).sum(axis=1).mean())
                phi[(m, me)] = arrs
        g = dict(names=names, phi=phi, lab=labs, plab=plabs, same=same, ind=ind, same_pc=same_pc, ind_pc=ind_pc, xdom=xdom, groups=groups)
        step(f"{sector}: {len(order)} series, T={T}, {len(ks)} same-shifts (multiples of 7 removed), "
             f"{len(ind['calendar_regime'])} independent draws")
        for rt in raw:
            step(f"   label agreement after shift, {rt}: multiples of 7 = {agree[rt][0]:.2f}, kept shifts = {agree[rt][1]:.2f}")
        keys = [(m, me, rt) for rt in raw for m in MODELS for me in METHODS]
        pkeys = [(m, me, rt, dl) for dl in PC_DELTAS for rt in raw for m in MODELS for me in METHODS]
        if quick:
            pkeys = [k for k in pkeys if k[1] == "GSHAP" and k[0] in ("LSTM", "TCN")]
        with Pool(nproc, initializer=init, initargs=(g,)) as pool:
            for r in pool.imap_unordered(job_real, keys):
                r["sector"] = sector; real_rows.append(r)
            step(f"{sector}: real-data tests done ({time.time()-t0:.0f} s); positive control ({len(pkeys)} runs)...")
            for i, r in enumerate(pool.imap_unordered(job_pc, pkeys)):
                r["sector"] = sector; pc_rows.append(r)
                if (i + 1) % 15 == 0:
                    step(f"   positive control {i+1}/{len(pkeys)} ({time.time()-t0:.0f} s)")
        step(f"{sector}: done ({time.time()-t0:.0f} s)")

    R = pd.DataFrame(real_rows)
    R = R.merge(boot[["sector", "regime_type", "model", "method", "ratio", "p_holm", "significant"]],
                on=["sector", "regime_type", "model", "method"], how="left")
    R = R.rename(columns={"p_holm": "p_boot_holm", "significant": "sig_old"})
    R["sig_old"] = R["sig_old"].astype(bool)
    R["fam"] = np.where(R.regime_type == "pelt_regime", "pelt", "cal_vol")
    for nul in ["same", "ind"]:
        R[f"q_{nul}_cell"] = R.groupby(["sector", "regime_type"])[f"p_{nul}"].transform(lambda p: bh(p.to_numpy()))
        R[f"q_{nul}_fam"] = R.groupby("fam")[f"p_{nul}"].transform(lambda p: bh(p.to_numpy()))
        R[f"new_{nul}_cell"] = R.sig_old & (R[f"q_{nul}_cell"] < 0.05)
        R[f"new_{nul}_fam"] = R.sig_old & (R[f"q_{nul}_fam"] < 0.05)
        R[f"new_{nul}_raw"] = (R.p_boot_holm < 0.05) & (R[f"p_{nul}"] < 0.05)
    R = R.sort_values(["sector", "regime_type", "model", "method"])
    R.to_csv(ST / "Two_part_final.csv", index=False)

    P = pd.DataFrame(pc_rows).sort_values(["sector", "regime_type", "delta", "model", "method"])
    P["q_boot_cell"] = P.groupby(["sector", "regime_type", "delta"])["p_boot"].transform(lambda p: holm(p.to_numpy()))
    for nul in ["same", "ind"]:
        P[f"q_{nul}_cell"] = P.groupby(["sector", "regime_type", "delta"])[f"p_{nul}"].transform(lambda p: bh(p.to_numpy()))
        P[f"det_{nul}_raw"] = (P.p_boot < 0.05) & (P[f"p_{nul}"] < 0.05)
        P[f"det_{nul}_adj"] = (P.q_boot_cell < 0.05) & (P[f"q_{nul}_cell"] < 0.05)
    P.to_csv(ST / "Two_part_final_power.csv", index=False)

    pd.set_option("display.width", 250); pd.set_option("display.max_columns", 40)
    show = ["sector", "regime_type", "model", "method", "ratio", "p_boot_holm", "sig_old", "stat_obs", "null_same_mean",
            "p_same", "q_same_cell", "p_ind", "q_ind_cell", "new_same_cell", "new_ind_cell"]
    cnt = R.groupby(["sector", "regime_type"]).agg(
        total=("sig_old", "size"), old=("sig_old", "sum"),
        same_raw=("new_same_raw", "sum"), same_cell=("new_same_cell", "sum"), same_fam=("new_same_fam", "sum"),
        ind_raw=("new_ind_raw", "sum"), ind_cell=("new_ind_cell", "sum"), ind_fam=("new_ind_fam", "sum"))
    pw = P.groupby(["sector", "regime_type", "delta"]).agg(
        n=("rho", "size"), rho_median=("rho", "median"), boot=("p_boot", lambda p: np.mean(p < 0.05)),
        same=("p_same", lambda p: np.mean(p < 0.05)), ind=("p_ind", lambda p: np.mean(p < 0.05)),
        two_same_raw=("det_same_raw", "mean"), two_same_adj=("det_same_adj", "mean"),
        two_ind_raw=("det_ind_raw", "mean"), two_ind_adj=("det_ind_adj", "mean"))
    L = ["Two-part audit (final) of dominant-feature drift - Paper_1", "=" * 80,
         "Sampling statistic: seed-averaged W1 between regimes x 1/(1+Delta_obs). Shifts multiple of 7 removed.",
         "same = one shift for all series (primary); ind = independent random shift per series (sensitivity).",
         "cell = BH within sector x regime type (15 tests); fam = BH over the whole family; raw = p<0.05 both parts.", "",
         R[show].round(4).to_string(index=False), "",
         "Counts of significant drift (two-part)", cnt.to_string(), "",
         "TOTAL cal+vol: old {}/90 | same: raw {} cell {} fam {} | ind: raw {} cell {} fam {}".format(
             int(R[R.fam == "cal_vol"].sig_old.sum()), *[int(R[R.fam == "cal_vol"][c].sum()) for c in
             ["new_same_raw", "new_same_cell", "new_same_fam", "new_ind_raw", "new_ind_cell", "new_ind_fam"]]),
         "TOTAL PELT:    old {}/45 | same: raw {} cell {} fam {} | ind: raw {} cell {} fam {}".format(
             int(R[R.fam == "pelt"].sig_old.sum()), *[int(R[R.fam == "pelt"][c].sum()) for c in
             ["new_same_raw", "new_same_cell", "new_same_fam", "new_ind_raw", "new_ind_cell", "new_ind_fam"]]), "",
         "SIZE AND POWER ON REAL ATTRIBUTIONS: pseudo-regime = real labels rolled by a fixed non-weekly shift;",
         "a shift of delta x SD is planted in its last regime (snap/weekend, high, transition), equal for all seeds.",
         "delta = 0 row = empirical FALSE-ALARM rate; delta > 0 rows = POWER. Share of the 15 settings detected.",
         pw.round(3).to_string()]
    txt = "\n".join(L); (ST / "Two_part_final.txt").write_text(txt, encoding="utf-8")
    print(txt); print(f"DONE in {(time.time()-t0)/60:.1f} min")


if __name__ == "__main__":
    main()
