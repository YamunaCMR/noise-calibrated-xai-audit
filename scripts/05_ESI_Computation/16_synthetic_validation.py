r"""
16_synthetic_validation.py - Paper_1, Step 16: controlled validation of the noise-calibrated audit.
Synthetic panel: G series x T windows; regime B = 6 of 12 time blocks (calendar shared by all series).
  x0 = past demand (series level + AR(1) noise + dx*z); x1 = second driver; x2 = z (regime flag);
  x3, x4 = noise inputs;  y = (1 + db*z)*x0 + 0.5*x1 + 0.3*sin(2*x1) + eps.
db = relationship change, dx = input mean shift. Two seed-noise levels (low: more data / slower
training; high: little data / fast training). Integrated Gradients (mean training input baseline).
Tests for drift in the attribution of x0:
  M1  single seed, window-level permutation of regime labels (conventional)
  M2  single seed, block permutation of regime labels (structure-aware conventional)
  M3  noise-calibrated ratio rho > 1 (eq. 9), series-level cluster bootstrap  [original audit]
  M5  two-part audit: seed-averaged ESI exceeds its block-permutation null (sampling) AND rho > 1 (seed)
Oracle (20 seeds, 200 series): sampling-corrected drift D = ESI - mean permuted ESI; relevant if D > noise floor.
Usage: python 16_synthetic_validation.py [reps]     (default 20)
Output: Results\Synthetic_Validation\synthetic_results.csv, synthetic_summary.txt
"""
import time, sys
from itertools import combinations
from pathlib import Path
import numpy as np, pandas as pd, torch

ROOT = Path(__file__).resolve().parents[2]
OUT = ROOT / "Results" / "Synthetic_Validation"
DB = [0.0, 0.1, 0.2, 0.4]
DX = [0.0, 0.5]
NOISE = {"low": dict(G_TR=40, epochs=25, lr=3e-3), "high": dict(G_TR=10, epochs=8, lr=1e-2)}
REPS = int(sys.argv[1]) if len(sys.argv) > 1 else 20
S, S_OR, G_TE, G_OR, T, BLOCK = 5, 20, 40, 200, 120, 10
B, PERM, Q = 299, 199, np.linspace(0.005, 0.995, 200)
NB = T // BLOCK


def zpattern(bset):
    z = np.zeros(T); 
    for b in bset: z[b * BLOCK:(b + 1) * BLOCK] = 1
    return z
Z0 = zpattern(range(1, NB, 2))


def make(G, db, dx, rng):
    mu = rng.normal(0, 0.7, G); e = np.zeros((G, T))
    for t in range(1, T): e[:, t] = 0.6 * e[:, t - 1] + rng.normal(0, 0.8, G)
    zz = np.broadcast_to(Z0, (G, T))
    x0 = mu[:, None] + e + dx * zz
    x1, x3, x4 = (rng.normal(0, 1, (G, T)) for _ in range(3))
    y = (1 + db * zz) * x0 + 0.5 * x1 + 0.3 * np.sin(2 * x1) + rng.normal(0, 0.5, (G, T))
    X = np.stack([x0, x1, zz, x3, x4], -1).reshape(-1, 5).astype(np.float32)
    return X, y.reshape(-1).astype(np.float32), np.repeat(np.arange(G), T)


def train(X, y, seed, epochs, lr):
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
    Xt = torch.from_numpy(X); bt = torch.from_numpy(base)[None, :]; tot = torch.zeros_like(Xt)
    for al in torch.linspace(1 / (2 * steps), 1 - 1 / (2 * steps), steps):
        xi = (bt + al * (Xt - bt)).requires_grad_(True); net(xi).sum().backward(); tot += xi.grad
    phi = ((Xt - bt) * tot / steps).detach().numpy()
    return phi / np.abs(phi).sum(1).mean()


def w1(a, b): return np.abs(np.quantile(a, Q) - np.quantile(b, Q)).mean()


def esi_mean(PH, x0, z):
    A, Bm = z == 0, z == 1; d = abs(x0[A].mean() - x0[Bm].mean())
    return np.mean([w1(p[A], p[Bm]) / (1 + d) for p in PH])


def floor(PH, z):
    return np.mean([np.mean([w1(PH[i][R], PH[j][R]) for i, j in combinations(range(len(PH)), 2)])
                    for R in (z == 0, z == 1)])


def rho(PH, x0, z): return esi_mean(PH, x0, z) / floor(PH, z)


def block_perms(rng, n):
    return [zpattern(rng.choice(NB, NB // 2, replace=False)) for _ in range(n)]


def perm_p_esi(PH, x0, zfull, Gn, rng):                   # seed-averaged ESI vs block-permutation null
    obs = esi_mean(PH, x0, zfull); c = 0
    for zp in block_perms(rng, PERM):
        c += esi_mean(PH, x0, np.tile(zp, Gn)) >= obs
    return (c + 1) / (PERM + 1)


def boot_p(PH, x0, z, sid, rng):
    G = sid.max() + 1; rows = [np.where(sid == g)[0] for g in range(G)]; c = 0
    for _ in range(B):
        idx = np.concatenate([rows[g] for g in rng.integers(0, G, G)])
        c += rho([p[idx] for p in PH], x0[idx], z[idx]) <= 1
    return (c + 1) / (B + 1)


def single_window_perm(p, z, rng):
    obs = w1(p[z == 0], p[z == 1]); c = 0
    for _ in range(PERM):
        zp = rng.permutation(z); c += w1(p[zp == 0], p[zp == 1]) >= obs
    return (c + 1) / (PERM + 1)


def single_block_perm(p, x0, Gn, rng):
    return perm_p_esi([p], x0, np.tile(Z0, Gn), Gn, rng)


def main():
    t0 = time.time(); OUT.mkdir(parents=True, exist_ok=True); rows = []
    conds = [(nz, dx, db) for nz in NOISE for dx in DX for db in DB]
    for ci, (nz, dx, db) in enumerate(conds):
        cfg = NOISE[nz]; rng = np.random.default_rng(1000 + ci)
        X, y, _ = make(cfg["G_TR"], db, dx, rng); base = X.mean(0)
        Xo, _, sido = make(G_OR, db, dx, rng); zo = np.tile(Z0, G_OR)
        PHo = [ig(train(X, y, 100 + s, cfg["epochs"], cfg["lr"]), Xo, base)[:, 0] for s in range(S_OR)]
        e_obs = esi_mean(PHo, Xo[:, 0], zo)
        e_null = np.mean([esi_mean(PHo, Xo[:, 0], np.tile(zp, G_OR)) for zp in block_perms(rng, 30)])
        fl = floor(PHo, zo); D = e_obs - e_null
        for r in range(REPS):
            rr = np.random.default_rng(100000 * ci + r)
            X, y, _ = make(cfg["G_TR"], db, dx, rr); base = X.mean(0)
            Xe, _, sid = make(G_TE, db, dx, rr); z = np.tile(Z0, G_TE)
            PH = [ig(train(X, y, 1000 * r + s, cfg["epochs"], cfg["lr"]), Xe, base)[:, 0] for s in range(S)]
            m1 = [single_window_perm(p, z, rr) < 0.05 for p in PH]
            m2 = [single_block_perm(p, Xe[:, 0], G_TE, rr) < 0.05 for p in PH]
            p_boot = boot_p(PH, Xe[:, 0], z, sid, rr); p_perm = perm_p_esi(PH, Xe[:, 0], z, G_TE, rr)
            rows.append({"noise": nz, "dx": dx, "db": db, "rep": r, "effect": (db > 0) or (dx > 0),
                         "oracle_rho": e_obs / fl, "oracle_D_over_floor": D / fl, "relevant": D > fl,
                         "rho_hat": rho(PH, Xe[:, 0], z),
                         "M1": m1[0], "M1_agree": len(set(m1)) == 1, "M2": m2[0], "M2_agree": len(set(m2)) == 1,
                         "M3": p_boot < 0.05, "M5": (p_boot < 0.05) and (p_perm < 0.05)})
        print(f"[{time.strftime('%H:%M:%S')}] {nz:4s} dx={dx} db={db}: oracle rho={e_obs/fl:.2f}, "
              f"D/floor={D/fl:.2f} ({time.time()-t0:.0f} s)", flush=True)
    R = pd.DataFrame(rows); R.to_csv(OUT / "synthetic_results.csv", index=False)
    T1 = R.groupby(["noise", "dx", "db"]).agg(oracle_rho=("oracle_rho", "first"), D_over_floor=("oracle_D_over_floor", "first"),
         relevant=("relevant", "first"), rho_hat=("rho_hat", "mean"), M1=("M1", "mean"), M2=("M2", "mean"),
         M3=("M3", "mean"), M5=("M5", "mean"), M1_agree=("M1_agree", "mean"), M2_agree=("M2_agree", "mean"))
    L = ["Synthetic validation of the noise-calibrated audit - Paper_1", "=" * 74,
         f"reps/condition = {REPS}; seeds = {S} (oracle {S_OR}); test = {G_TE} series x {T} windows; B = {B}; permutations = {PERM}",
         "Detection rate = share of replicates flagging drift in the attribution of past demand (x0).", "",
         T1.round(3).to_string(), ""]
    null = R[~R.effect]; eff = R[R.effect]
    L.append("False-positive rate under the pure null (db = dx = 0):")
    L.append(null.groupby("noise")[["M1", "M2", "M3", "M5"]].mean().round(3).to_string())
    L += ["", "Detection rate when an effect exists, split by oracle relevance (drift > seed-noise floor):",
          eff.groupby(["noise", "relevant"])[["M1", "M2", "M3", "M5"]].mean().round(3).to_string(), "",
          "Seed agreement of single-seed audits (all 5 seeds reach the same conclusion):",
          R.groupby("noise")[["M1_agree", "M2_agree"]].mean().round(3).to_string()]
    txt = "\n".join(L); (OUT / "synthetic_summary.txt").write_text(txt, encoding="utf-8")
    print(txt); print(f"DONE in {time.time()-t0:.0f} s")


if __name__ == "__main__":
    main()
