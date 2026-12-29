r"""
14_review_signal_scaled.py - Paper_1, Step 14 (robustness of Step 13, Table C)
Same evaluation windows as Step 13 (last 70% of each series' test windows).
Removes the volume confound: error = |y - ensemble| / series scale, and signals are
ranked WITHIN each series (percentile rank), so big series cannot dominate.
Output: Results\Decision_Cost\review_scaled.csv, review_scaled_summary.txt
"""
import time
from itertools import combinations
from pathlib import Path
import numpy as np, pandas as pd
from scipy.stats import wilcoxon, spearmanr, rankdata

ROOT = Path(__file__).resolve().parents[2]
OUT = ROOT / "Results" / "Decision_Cost"
MODELS = ["LSTM", "TCN", "Transformer", "NBEATS", "PatchTST"]
METHODS = ["GSHAP", "IG", "OCC"]
SEEDS = [42, 43, 44, 45, 46]
SECTORS = ["M5", "Energy", "Mobility"]
KS = [0.05, 0.10, 0.20]


def within_rank(x, sid):
    return pd.Series(x).groupby(sid).rank(pct=True).to_numpy()


def partial_spearman(x, y, z):
    rx, ry, rz = rankdata(x), rankdata(y), rankdata(z)
    def res(a, b):
        b1 = np.c_[np.ones_like(b), b]; return a - b1 @ np.linalg.lstsq(b1, a, rcond=None)[0]
    return np.corrcoef(res(rx, rz), res(ry, rz))[0, 1]


def capture(score, err, k):
    n = max(1, int(round(k * len(err)))); top = np.argsort(-score, kind="stable")[:n]
    return 100 * err[top].sum() / err.sum()


def main():
    t0 = time.time(); rows = []
    for sector in SECTORS:
        base = ROOT / "Results" / sector
        meta = pd.read_csv(base / "Explanations" / "test_meta.csv")
        rank = meta.groupby("series_id")["origin_date"].rank(method="first", pct=True).to_numpy()
        ev = rank > 0.30
        sid = meta["series_id"].to_numpy()[ev]; scale = meta["scale"].to_numpy()[ev]
        for m in MODELS:
            P = {}
            for s in SEEDS:
                z = np.load(base / "Predictions" / f"{m}_seed{s}_test.npz")
                P[s] = np.maximum(z["pred"].astype(float), 0); y = z["true"].astype(float)
            ens = np.mean([P[s] for s in SEEDS], axis=0)
            err = (np.abs(y - ens).sum(axis=1)[ev]) / np.maximum(scale, 1e-9)
            mu = ens.mean(axis=1)
            pdv = (np.std([P[s].mean(axis=1) for s in SEEDS], axis=0) / np.maximum(mu, 1e-9))[ev]
            pd_w = within_rank(pdv, sid)
            for me in METHODS:
                N = {}
                for s in SEEDS:
                    a = np.abs(np.load(base / "Explanations" / f"{m}_seed{s}_{me}.npz",
                                       allow_pickle=True)["feat"].astype(float))
                    N[s] = a / np.maximum(a.sum(axis=1, keepdims=True), 1e-12)
                ei = np.mean([np.abs(N[a] - N[b]).sum(axis=1) for a, b in combinations(SEEDS, 2)],
                             axis=0)[ev]
                ei_w = within_rank(ei, sid); both = ei_w + pd_w
                row = {"sector": sector, "model": m, "method": me,
                       "rho_EI_err": spearmanr(ei, err)[0], "rho_PD_err": spearmanr(pdv, err)[0],
                       "partial_rho_EI|PD": partial_spearman(ei, err, pdv)}
                for k in KS:
                    K = int(k * 100)
                    row[f"cap{K}_EI"] = capture(ei_w, err, k)
                    row[f"cap{K}_PD"] = capture(pd_w, err, k)
                    row[f"cap{K}_both"] = capture(both, err, k)
                rows.append(row)
            print(f"[{time.strftime('%H:%M:%S')}] {sector} {m} done", flush=True)
    C = pd.DataFrame(rows); C.to_csv(OUT / "review_scaled.csv", index=False)
    pd.set_option("display.width", 220)
    w = lambda a, b: wilcoxon(C[a], C[b]).pvalue
    L = ["Review signal, volume-free version - Paper_1", "=" * 70,
         "error = |y - ensemble| / series scale; signals ranked within series; random capture = K", "",
         C.round(3).to_string(index=False), "",
         "Sector x method means", C.groupby(["sector", "method"]).mean(numeric_only=True).round(2).to_string(), "",
         "Sector means", C.groupby("sector").mean(numeric_only=True).round(2).to_string(), "",
         "Overall means", C.mean(numeric_only=True).round(2).to_string(), "",
         f"cap10_EI vs random: p={wilcoxon(C['cap10_EI']-10).pvalue:.2e} (mean {C['cap10_EI'].mean():.2f})",
         f"cap10_PD vs random: p={wilcoxon(C['cap10_PD']-10).pvalue:.2e} (mean {C['cap10_PD'].mean():.2f})",
         f"cap10_both vs PD:   p={w('cap10_both','cap10_PD'):.2e}",
         f"partial rho > 0 in {int((C['partial_rho_EI|PD']>0).sum())}/{len(C)}"]
    for sct in SECTORS:
        c = C[C.sector == sct]
        L.append(f"{sct}: cap10 EI {c['cap10_EI'].mean():.2f}, PD {c['cap10_PD'].mean():.2f}, "
                 f"both {c['cap10_both'].mean():.2f}; both vs PD p={wilcoxon(c['cap10_both'], c['cap10_PD']).pvalue:.2e}")
    txt = "\n".join(L); (OUT / "review_scaled_summary.txt").write_text(txt, encoding="utf-8")
    print(txt); print(f"DONE in {time.time()-t0:.0f} s")


if __name__ == "__main__":
    main()
