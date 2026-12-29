r"""
25_synthetic_v4.py - Paper_1, Step 25: synthetic calibration of the two-part test with Delta RECOMPUTED under every
circular shift (exact group statistic), compared with Delta fixed at the observed labels and with no Delta;
Holm/BH are not needed here (one test per replicate). Adds an independent-label control.

Design (shared "calendar": every series has the same regime labels, as for calendar/PELT regimes)
  G series x T = 120 windows.  Regime labels: B = random contiguous segments (mean length 15, about 40%
  of windows), drawn afresh in every replicate and independent of the data -> a true null when db = dx = 0.
  x0 = past demand = series level + AR(1) noise + scenario component + dx*z ;  x1 = second driver ;
  x2 = regime flag z (model input, like calendar flags) ; x3, x4 = noise inputs.
  y = (1 + db*z)*x0 + 0.5*x1 + 0.3*sin(2*x1) + eps.
Null scenarios (db = dx = 0):
  ar      stationary AR(1) series
  weekly  + common weekly cycle 0.8*sin(2*pi*t/7)
  shock   + common AR(1) shock shared by all series (coef 0.9)
  trend   + common linear trend (0 -> 1.5 over the test period)
Alternatives (scenario ar): db in {0.1, 0.2, 0.4} with dx in {0, 0.5}, and an input-only shift (db = 0, dx = 0.5).
Tests on the attribution of x0 (5 seeds, Integrated Gradients):
  naive   one seed, window-level permutation of the labels
  conv    Part 1 alone: series-level cluster bootstrap of rho > 1 (the conventional seed-calibrated test)
  shift   Part 2 alone: same-shift circular null (all shifts 28..T-28, multiples of 7 removed, Delta fixed)
  two     two-part test, joint p = max(p_part1, p_part2)   (intersection-union test)
  indep   max(p_part1, p_indep) with an independent circular shift per series (for comparison)
Output: Results\Synthetic_Validation\synthetic_v2_runs.csv, synthetic_v2_summary.txt (rates with
        exact Clopper-Pearson 95% intervals).  Usage: python 21_synthetic_v2.py [null_reps] [alt_reps]
"""
import sys, time, os, zlib
from itertools import combinations
from multiprocessing import Pool, cpu_count
from pathlib import Path
import numpy as np, pandas as pd
from scipy.stats import beta as betad

ROOT = Path(__file__).resolve().parents[2]
OUT = ROOT / "Results" / "Synthetic_Validation"
NULL_REPS = int(sys.argv[1]) if len(sys.argv) > 1 else 200
ALT_REPS = int(sys.argv[2]) if len(sys.argv) > 2 else 100
NOISE = {"low": dict(G_TR=40, epochs=25, lr=3e-3), "high": dict(G_TR=10, epochs=8, lr=1e-2)}
S, S_OR, G_TE, G_OR, T = 5, 20, 40, 200, 120
B, N_IND, N_NAIVE = 299, 199, 199
Q = np.linspace(0.005, 0.995, 200)
SHIFTS = [k for k in range(28, T - 28 + 1) if k % 7 != 0]
FULL = list(range(1, T))
NULLS = ["ar", "weekly", "shock", "trend"]
ALTS = [(0.1, 0.0), (0.2, 0.0), (0.4, 0.0), (0.1, 0.5), (0.2, 0.5), (0.4, 0.5), (0.0, 0.5)]


def labels(rng):
    z = np.zeros(T)
    t = int(rng.integers(0, 10))
    while t < T:
        L = int(rng.geometric(1 / 15)); Lg = int(rng.geometric(1 / 22))
        z[t:t + L] = 1; t += L + Lg
    if z.sum() < 15 or z.sum() > T - 15:
        return labels(rng)
    return z


def make(G, db, dx, scen, z, rng):
    mu = rng.normal(0, 0.7, G); e = np.zeros((G, T))
    for t in range(1, T):
        e[:, t] = 0.6 * e[:, t - 1] + rng.normal(0, 0.8, G)
    tt = np.arange(T)
    comp = np.zeros(T)
    if scen == "weekly":
        comp = 0.8 * np.sin(2 * np.pi * tt / 7)
    elif scen == "shock":
        c = np.zeros(T)
        for t in range(1, T):
            c[t] = 0.9 * c[t - 1] + rng.normal(0, 0.5)
        comp = c
    elif scen == "trend":
        comp = 1.5 * tt / T
    zz = np.broadcast_to(z, (G, T))
    x0 = mu[:, None] + e + comp[None, :] + dx * zz
    x1, x3, x4 = (rng.normal(0, 1, (G, T)) for _ in range(3))
    y = (1 + db * zz) * x0 + 0.5 * x1 + 0.3 * np.sin(2 * x1) + rng.normal(0, 0.5, (G, T))
    X = np.stack([x0, x1, zz, x3, x4], -1).reshape(-1, 5).astype(np.float32)
    return X, y.reshape(-1).astype(np.float32), np.repeat(np.arange(G), T)


def train(X, y, seed, epochs, lr):
    import torch
    torch.manual_seed(seed); g = torch.Generator().manual_seed(seed)
    net = torch.nn.Sequential(torch.nn.Linear(5, 32), torch.nn.ReLU(), torch.nn.Linear(32, 32),
                              torch.nn.ReLU(), torch.nn.Linear(32, 1))
    opt = torch.optim.Adam(net.parameters(), lr=lr)
    Xt, yt = torch.from_numpy(X), torch.from_numpy(y)[:, None]
    for _ in range(epochs):
        for idx in torch.randperm(len(Xt), generator=g).split(128):
            opt.zero_grad(); torch.nn.functional.mse_loss(net(Xt[idx]), yt[idx]).backward(); opt.step()
    return net


def ig(net, X, base, steps=16):
    import torch
    Xt = torch.from_numpy(X); bt = torch.from_numpy(base)[None, :]; tot = torch.zeros_like(Xt)
    for al in torch.linspace(1 / (2 * steps), 1 - 1 / (2 * steps), steps):
        xi = (bt + al * (Xt - bt)).requires_grad_(True); net(xi).sum().backward(); tot += xi.grad
    phi = ((Xt - bt) * tot / steps).detach().numpy()
    return phi / np.abs(phi).sum(1).mean()


def qs(a): return np.quantile(a, Q)


def stat(PH, zf, w):                      # seed-averaged W1 x 1/(1+Delta_obs)
    A, Bm = zf == 0, zf == 1
    if A.sum() < 10 or Bm.sum() < 10:
        return np.nan
    return np.mean([np.abs(qs(p[A]) - qs(p[Bm])).mean() for p in PH]) * w


def stat3(PH, zf, x0, w_obs):             # (Delta fixed, Delta recomputed, no Delta) from one set of quantiles
    A, Bm = zf == 0, zf == 1
    if A.sum() < 10 or Bm.sum() < 10:
        return (np.nan, np.nan, np.nan)
    wd = np.mean([np.abs(qs(p[A]) - qs(p[Bm])).mean() for p in PH])
    return (wd * w_obs, wd / (1 + abs(x0[A].mean() - x0[Bm].mean())), wd)


def pv(null, obs):
    null = np.asarray(null); null = null[~np.isnan(null)]
    return (np.sum(null >= obs) + 1) / (len(null) + 1)


def rho(PH, x0, zf):
    A, Bm = zf == 0, zf == 1
    d = abs(x0[A].mean() - x0[Bm].mean())
    QA = [qs(p[A]) for p in PH]; QB = [qs(p[Bm]) for p in PH]
    esi = np.mean([np.abs(a - b).mean() for a, b in zip(QA, QB)]) / (1 + d)
    fl = np.mean([np.mean([np.abs(Qr[i] - Qr[j]).mean() for i, j in combinations(range(len(PH)), 2)])
                  for Qr in (QA, QB)])
    return esi / fl


def tests(PH, x0, z, G, rng, light=False):
    zf = np.tile(z, G); sid = np.repeat(np.arange(G), T)
    A, Bm = zf == 0, zf == 1
    w = 1.0 / (1 + abs(x0[A].mean() - x0[Bm].mean()))
    o = stat3(PH, zf, x0, w)
    nf = {k: stat3(PH, np.tile(np.roll(z, k), G), x0, w) for k in FULL}
    out = {}
    for i, nm in enumerate(["fix", "rc", "nd"]):
        nfa = [nf[k][i] for k in FULL]; ns = [nf[k][i] for k in SHIFTS]
        out[f"p_full_{nm}"] = pv(nfa, o[i]); out[f"p_shift_{nm}"] = pv(ns, o[i])
    rows = [np.where(sid == g)[0] for g in range(G)]; c = 0
    for _ in range(B):
        idx = np.concatenate([rows[g] for g in rng.integers(0, G, G)])
        c += rho([p[idx] for p in PH], x0[idx], zf[idx]) <= 1
    out["p_boot"] = (c + 1) / (B + 1); out["rho_hat"] = rho(PH, x0, zf)
    if light:
        return out
    ni = []
    for _ in range(N_IND):
        ks = rng.choice(SHIFTS, G); zi = np.concatenate([np.roll(z, k) for k in ks])
        ni.append(stat3(PH, zi, x0, w)[1])
    out["p_ind"] = pv(ni, o[1])
    p0 = PH[0]; o1 = np.abs(qs(p0[A]) - qs(p0[Bm])).mean(); cn = 0
    for _ in range(N_NAIVE):
        zp = rng.permutation(zf); cn += np.abs(qs(p0[zp == 0]) - qs(p0[zp == 1])).mean() >= o1
    out["p_naive"] = (cn + 1) / (N_NAIVE + 1)
    return out


def run_rep(task):
    import torch
    torch.set_num_threads(1)
    scen, nz, db, dx, r, kind = task
    cfg = NOISE[nz]
    rr = np.random.default_rng(zlib.crc32(f"{scen}|{nz}|{db}|{dx}|{r}|{kind}".encode()))
    z = labels(rr)
    X, y, _ = make(cfg["G_TR"], db, dx, scen, z, rr); base = X.mean(0)
    Xe, _, _ = make(G_TE, db, dx, scen, z, rr)
    PH = [ig(train(X, y, 1000 * r + s + 7919 * len(scen), cfg["epochs"], cfg["lr"]), Xe, base)[:, 0] for s in range(S)]
    out = tests(PH, Xe[:, 0], z, G_TE, rr)
    if kind == "null":                    # control: labels drawn independently of data and model, uniformly rotated
        zc = np.roll(labels(rr), int(rr.integers(0, T)))
        oc = tests(PH, Xe[:, 0], zc, G_TE, rr, light=True)
        out.update({f"ctrl_{k}": v for k, v in oc.items()})
    out.update(scenario=scen, noise=nz, db=db, dx=dx, rep=r, kind=kind)
    return out


def oracle(task):
    import torch
    torch.set_num_threads(1)
    nz, db, dx = task
    cfg = NOISE[nz]; rng = np.random.default_rng(int(1000 * db + 100 * dx) + (0 if nz == "low" else 7))
    z = labels(rng)
    X, y, _ = make(cfg["G_TR"], db, dx, "ar", z, rng); base = X.mean(0)
    Xo, _, _ = make(G_OR, db, dx, "ar", z, rng); x0 = Xo[:, 0]
    PH = [ig(train(X, y, 100 + s, cfg["epochs"], cfg["lr"]), Xo, base)[:, 0] for s in range(S_OR)]
    zf = np.tile(z, G_OR); A, Bm = zf == 0, zf == 1
    w = 1.0 / (1 + abs(x0[A].mean() - x0[Bm].mean()))
    e_obs = stat(PH, zf, w)
    e_null = np.mean([stat(PH, np.tile(np.roll(z, k), G_OR), w) for k in SHIFTS[::4]])
    fl = np.mean([np.mean([np.abs(qs(PH[i][R]) - qs(PH[j][R])).mean() for i, j in combinations(range(S_OR), 2)])
                  for R in (A, Bm)])
    return dict(noise=nz, db=db, dx=dx, oracle_D_over_floor=(e_obs - e_null) / fl, relevant=(e_obs - e_null) > fl)


def cp(k, n):
    lo = 0.0 if k == 0 else betad.ppf(0.025, k, n - k + 1)
    hi = 1.0 if k == n else betad.ppf(0.975, k + 1, n - k)
    return f"{k}/{n} = {100*k/n:5.1f}% [{100*lo:4.1f}, {100*hi:5.1f}]"


def main():
    t0 = time.time(); OUT.mkdir(parents=True, exist_ok=True)
    nproc = max(1, min(10, cpu_count() - 2))
    tasks = [(s, nz, 0.0, 0.0, r, "null") for s in NULLS for nz in NOISE for r in range(NULL_REPS)]
    tasks += [("ar", nz, db, dx, r, "alt") for (db, dx) in ALTS for nz in NOISE for r in range(ALT_REPS)]
    print(f"[{time.strftime('%H:%M:%S')}] Step 25: {len(tasks)} replicates, {nproc} processes, "
          f"{len(SHIFTS)} circular shifts per test", flush=True)
    rows = []; part = OUT / "synthetic_v4_runs_partial.csv"
    with Pool(nproc) as pool:
        orc = pd.DataFrame(pool.map(oracle, [(nz, db, dx) for (db, dx) in ALTS for nz in NOISE]))
        print(f"[{time.strftime('%H:%M:%S')}] oracle done", flush=True)
        for i, r in enumerate(pool.imap_unordered(run_rep, tasks, chunksize=2)):
            rows.append(r)
            if (i + 1) % 50 == 0:
                pd.DataFrame(rows).to_csv(part, index=False)
                el = time.time() - t0
                print(f"[{time.strftime('%H:%M:%S')}] {i+1}/{len(tasks)} done, about "
                      f"{el/(i+1)*(len(tasks)-i-1)/60:.0f} min left", flush=True)
    R = pd.DataFrame(rows)
    R["naive"] = R.p_naive < 0.05; R["conv"] = R.p_boot < 0.05
    for nm in ["fix", "rc", "nd"]:
        R[f"two_{nm}"] = np.maximum(R.p_boot, R[f"p_full_{nm}"]) < 0.05
        R[f"two_restr_{nm}"] = np.maximum(R.p_boot, R[f"p_shift_{nm}"]) < 0.05
    R["indep"] = np.maximum(R.p_boot, R.p_ind) < 0.05
    nl = R.kind == "null"
    R.loc[nl, "ctrl_conv"] = R.loc[nl, "ctrl_p_boot"] < 0.05
    for nm in ["fix", "rc", "nd"]:
        R.loc[nl, f"ctrl_two_{nm}"] = np.maximum(R.loc[nl, "ctrl_p_boot"], R.loc[nl, f"ctrl_p_full_{nm}"]) < 0.05
    R = R.merge(orc, on=["noise", "db", "dx"], how="left")
    R.to_csv(OUT / "synthetic_v4_runs.csv", index=False)
    M = ["naive", "conv", "indep", "two_restr_rc", "two_fix", "two_rc", "two_nd"]
    MC = ["ctrl_conv", "ctrl_two_fix", "ctrl_two_rc", "ctrl_two_nd"]
    L = ["Synthetic calibration with Delta recomputed under each shift (Step 25) - Paper_1", "=" * 90,
         f"null reps per scenario x noise = {NULL_REPS}; alternative reps = {ALT_REPS}; seeds = {S}; "
         f"{G_TE} series x {T} windows; B = {B}; all {len(FULL)} circular shifts; alpha = 0.05",
         "Cells: rejections / replicates = % [exact 95% Clopper-Pearson interval]",
         "two_rc = MAIN test: max(p_part1, p_part2), Part 2 over all T-1 shifts with Delta recomputed under every shift",
         "two_fix = Delta fixed at observed labels; two_nd = no Delta; two_restr_rc = restricted shifts; indep = independent shifts",
         "ctrl_* = control: same attributions, labels drawn independently of data and model and uniformly rotated", "",
         "FALSE-ALARM RATE under true nulls:"]
    for (s_, nz), g in R[nl].groupby(["scenario", "noise"]):
        L.append(f"  {s_:7s} {nz:4s}\n      " + "\n      ".join(f"{m}: {cp(int(g[m].sum()), len(g))}" for m in M + MC))
    g = R[nl]
    L.append("  ALL\n      " + "\n      ".join(f"{m}: {cp(int(g[m].sum()), len(g))}" for m in M + MC))
    L += ["", "DETECTION under alternatives (scenario ar). D/floor = (oracle drift - mean shifted-label drift) / oracle seed floor:"]
    for (db, dx, nz), g in R[R.kind == "alt"].groupby(["db", "dx", "noise"]):
        o = g.iloc[0]
        L.append(f"  db={db:.1f} dx={dx:.1f} {nz:4s} D/floor={o.oracle_D_over_floor:5.2f} median rho_hat={g.rho_hat.median():.2f}\n      "
                 + "\n      ".join(f"{m}: {cp(int(g[m].sum()), len(g))}" for m in M))
    txt = "\n".join(L); (OUT / "synthetic_v4_summary.txt").write_text(txt, encoding="utf-8")
    print(txt); print(f"DONE in {(time.time()-t0)/60:.1f} min")


if __name__ == "__main__":
    main()
