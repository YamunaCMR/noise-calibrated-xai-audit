r"""
13_decision_cost_v2.py  -  Paper_1, Step 13 (replaces the cost part of Step 12)
Split per series by origin date: first 30% of test windows = calibration, last 70% = evaluation;
calibration windows whose 7-day target overlaps the evaluation period are dropped (gap).
A. Newsvendor with calibrated safety stock: order = forecast + per-series residual quantile at
   critical ratio tau (0.5 = cost 1:1, 0.75 = cost 3:1). Single seed vs 5-seed ensemble.
C. Explanation instability as a review signal: per forecast, EI = mean pairwise L1 distance
   between seeds' normalised |attributions|; PD = seed dispersion of the forecast (CV).
   Flag the top k% forecasts; report share of total ensemble error captured
   (random = k%). Also Spearman correlation and partial Spearman (EI | PD).
Output: Results\Decision_Cost\cost_v2_*.csv, cost_v2_summary.txt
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
SECTORS = {"M5": "M5", "Energy": "Energy", "Mobility": "Mobility"}
TAUS = {"tau0.50 (1:1)": (0.5, 1.0, 1.0), "tau0.75 (3:1)": (0.75, 3.0, 1.0)}
KS = [0.05, 0.10, 0.20]
CAL = 0.30
GAP = 7  # days = forecast horizon


def holm(p):
    p = np.asarray(p, float); o = np.argsort(p); m = len(p); out = np.empty(m); run = 0
    for i, k in enumerate(o):
        run = max(run, (m - i) * p[k]); out[k] = min(run, 1.0)
    return out


def nv(q, y, cu, co):
    return cu * np.maximum(y - q, 0) + co * np.maximum(q - y, 0)


def orders(pred, y, cal, sid, tau):
    q = pred.copy()
    for s in np.unique(sid):
        mk = sid == s
        r = (y[mk & cal] - pred[mk & cal]).ravel()
        q[mk] = pred[mk] + np.quantile(r, tau)
    return np.maximum(q, 0)


def partial_spearman(x, y, z):
    rx, ry, rz = rankdata(x), rankdata(y), rankdata(z)
    def res(a, b):
        b1 = np.c_[np.ones_like(b), b]; return a - b1 @ np.linalg.lstsq(b1, a, rcond=None)[0]
    return np.corrcoef(res(rx, rz), res(ry, rz))[0, 1]


def capture(score, err, k):
    n = max(1, int(round(k * len(err)))); top = np.argsort(-score)[:n]
    return 100 * err[top].sum() / err.sum()


def main():
    t0 = time.time(); OUT.mkdir(parents=True, exist_ok=True)
    A, C = [], []
    for sector, folder in SECTORS.items():
        base = ROOT / "Results" / folder
        meta = pd.read_csv(base / "Explanations" / "test_meta.csv")
        sid = meta["series_id"].to_numpy()
        rank = meta.groupby("series_id")["origin_date"].rank(method="first", pct=True).to_numpy()
        cal = rank <= CAL; ev = ~cal
        # gap: drop calibration windows whose 7-day target overlaps the evaluation period
        od = pd.to_datetime(meta["origin_date"])
        first_ev = od.where(ev).groupby(meta["series_id"]).transform("min")
        cal = cal & (od <= first_ev - pd.Timedelta(days=GAP)).to_numpy()
        for m in MODELS:
            P = {}
            for s in SEEDS:
                z = np.load(base / "Predictions" / f"{m}_seed{s}_test.npz")
                P[s] = np.maximum(z["pred"].astype(float), 0); y = z["true"].astype(float)
            assert len(y) == len(meta)
            ens = np.mean([P[s] for s in SEEDS], axis=0)
            D = y[ev].sum() / 100.0
            for tn, (tau, cu, co) in TAUS.items():
                cs = {}
                for s in SEEDS:
                    cs[s] = nv(orders(P[s], y, cal, sid, tau), y, cu, co)
                ce = nv(orders(ens, y, cal, sid, tau), y, cu, co)
                tot = np.array([cs[s][ev].sum() / D for s in SEEDS]); te = ce[ev].sum() / D
                ser = lambda c: pd.Series(c[ev].sum(axis=1)).groupby(sid[ev]).sum().to_numpy()
                ss = np.mean([ser(cs[s]) for s in SEEDS], axis=0); se = ser(ce)
                A.append({"sector": sector, "model": m, "cost": tn, "single_mean": tot.mean(),
                          "single_min": tot.min(), "single_max": tot.max(),
                          "seed_spread_%": 100 * (tot.max() - tot.min()) / tot.mean(),
                          "ensemble": te, "ens_reduction_%": 100 * (1 - te / tot.mean()),
                          "p": wilcoxon(ss, se, alternative="greater").pvalue})
            # review signal on evaluation windows
            err = np.abs(y - ens).sum(axis=1)[ev]
            mu = ens.mean(axis=1)
            pd_ = (np.std([P[s].mean(axis=1) for s in SEEDS], axis=0) / np.maximum(mu, 1e-9))[ev]
            for me in METHODS:
                N = {}
                for s in SEEDS:
                    a = np.abs(np.load(base / "Explanations" / f"{m}_seed{s}_{me}.npz",
                                       allow_pickle=True)["feat"].astype(float))
                    N[s] = a / np.maximum(a.sum(axis=1, keepdims=True), 1e-12)
                ei = np.mean([np.abs(N[a] - N[b]).sum(axis=1) for a, b in combinations(SEEDS, 2)],
                             axis=0)[ev]
                comb = rankdata(ei) + rankdata(pd_)
                row = {"sector": sector, "model": m, "method": me,
                       "rho_EI_err": spearmanr(ei, err)[0], "rho_PD_err": spearmanr(pd_, err)[0],
                       "partial_rho_EI|PD": partial_spearman(ei, err, pd_)}
                for k in KS:
                    row[f"cap{int(k*100)}_EI"] = capture(ei, err, k)
                    row[f"cap{int(k*100)}_PD"] = capture(pd_, err, k)
                    row[f"cap{int(k*100)}_both"] = capture(comb, err, k)
                C.append(row)
            print(f"[{time.strftime('%H:%M:%S')}] {sector} {m} done", flush=True)
    A = pd.DataFrame(A); A["p_holm"] = holm(A["p"]); C = pd.DataFrame(C)
    A.to_csv(OUT / "cost_v2_forecast.csv", index=False); C.to_csv(OUT / "cost_v2_review.csv", index=False)
    pd.set_option("display.width", 220)
    t = lambda a, b: wilcoxon(C[a], C[b]).pvalue
    L = ["Decision cost v2 - Paper_1 (5 seeds; calibration = first 30% of each series' test windows, 7-day gap)",
         "=" * 78, "Cost = newsvendor cost per 100 units of demand, evaluation windows only.", "",
         "Table A. Calibrated newsvendor: single seed vs 5-seed ensemble",
         A.round(3).to_string(index=False), "",
         "Table A2. Sector means", A.groupby(["sector", "cost"])[["single_mean", "seed_spread_%",
              "ensemble", "ens_reduction_%"]].mean().round(2).to_string(), "",
         "Table C. Explanation instability (EI) vs forecast dispersion (PD) as review signals",
         "  capK_X = % of total ensemble absolute error in the top K% forecasts ranked by X (random = K)",
         C.round(3).to_string(index=False), "",
         "Table C2. Sector x method means", C.groupby(["sector", "method"]).mean(numeric_only=True)
             .round(2).to_string(), "",
         "Table C3. Overall means", C.mean(numeric_only=True).round(2).to_string(), "",
         f"Wilcoxon over {len(C)} settings: cap10 EI vs random p={wilcoxon(C['cap10_EI']-10).pvalue:.2e}; "
         f"cap10 both vs PD p={t('cap10_both','cap10_PD'):.2e}; partial rho>0 in "
         f"{int((C['partial_rho_EI|PD']>0).sum())}/{len(C)}",
         f"Table A significant (Holm<0.05): {int((A['p_holm']<0.05).sum())}/{len(A)}"]
    txt = "\n".join(L); (OUT / "cost_v2_summary.txt").write_text(txt, encoding="utf-8")
    print(txt); print(f"DONE in {time.time()-t0:.0f} s")


if __name__ == "__main__":
    main()
