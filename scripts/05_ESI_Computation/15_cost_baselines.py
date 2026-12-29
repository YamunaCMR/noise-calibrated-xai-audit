r"""
15_cost_baselines.py - Paper_1, Step 15 (baselines and calibration sensitivity for Step 13)
For calibration shares 20/30/40% (7-day gap) and tau 0.5 / 0.75, compares on the evaluation windows:
  single seed (mean over seeds), 5-seed ensemble, validation-selected seed (lowest cost on the
  calibration windows), and the seasonal-naive forecast (same day one week earlier).
Safety stock = per-series tau-quantile of calibration residuals, pooled over the 7 horizons.
Output: Results\Decision_Cost\baselines.csv, baselines_summary.txt
"""
import time
from pathlib import Path
import numpy as np, pandas as pd

ROOT = Path(__file__).resolve().parents[2]
OUT = ROOT / "Results" / "Decision_Cost"
MODELS = ["LSTM", "TCN", "Transformer", "NBEATS", "PatchTST"]
SEEDS = [42, 43, 44, 45, 46]
SECTORS = ["M5", "Energy", "Mobility"]
TAUS = {"0.50": (0.5, 1.0, 1.0), "0.75": (0.75, 3.0, 1.0)}
CALS = [0.20, 0.30, 0.40]
GAP = 7


def nv(q, y, cu, co):
    return cu * np.maximum(y - q, 0) + co * np.maximum(q - y, 0)


def orders(pred, y, cal, sid, tau):
    q = pred.copy()
    for s in np.unique(sid):
        mk = sid == s; mc = mk & cal
        r = (y[mc] - pred[mc]).ravel(); r = r[np.isfinite(r)]
        q[mk] = pred[mk] + (np.quantile(r, tau) if len(r) else 0.0)
    return np.maximum(q, 0)


def main():
    t0 = time.time(); OUT.mkdir(parents=True, exist_ok=True); rows = []
    for sector in SECTORS:
        base = ROOT / "Results" / sector
        meta = pd.read_csv(base / "Explanations" / "test_meta.csv")
        sid = meta["series_id"].to_numpy(); od = pd.to_datetime(meta["origin_date"])
        rank = meta.groupby("series_id")["origin_date"].rank(method="first", pct=True).to_numpy()
        # seasonal naive: actuals of the window whose origin is 7 days earlier
        y0 = np.load(base / "Predictions" / f"{MODELS[0]}_seed{SEEDS[0]}_test.npz")["true"].astype(float)
        key = pd.Series(np.arange(len(meta)), index=pd.MultiIndex.from_arrays([sid, od]))
        prev = key.reindex(pd.MultiIndex.from_arrays([sid, od - pd.Timedelta(days=7)])).to_numpy()
        naive = np.full_like(y0, np.nan); ok = ~np.isnan(prev)
        naive[ok] = y0[prev[ok].astype(int)]
        for m in MODELS:
            P = {}
            for s in SEEDS:
                z = np.load(base / "Predictions" / f"{m}_seed{s}_test.npz")
                P[s] = np.maximum(z["pred"].astype(float), 0); y = z["true"].astype(float)
            ens = np.mean([P[s] for s in SEEDS], axis=0)
            for c in CALS:
                cal = rank <= c; ev = ~cal
                first_ev = od.where(ev).groupby(meta["series_id"]).transform("min")
                cal = cal & (od <= first_ev - pd.Timedelta(days=GAP)).to_numpy()
                evn = ev & ok                          # naive needs the earlier window
                for tn, (tau, cu, co) in TAUS.items():
                    D = y[ev].sum() / 100.0
                    cs, cc = {}, {}
                    for s in SEEDS:
                        cst = nv(orders(P[s], y, cal, sid, tau), y, cu, co)
                        cs[s] = cst[ev].sum() / D; cc[s] = cst[cal].sum()
                    sel = min(cc, key=cc.get)
                    ce = nv(orders(ens, y, cal, sid, tau), y, cu, co)[ev].sum() / D
                    calv = cal & ok
                    cn = nv(orders(np.nan_to_num(naive), y, calv, sid, tau), y, cu, co)
                    cnv = cn[evn].sum() / (y[evn].sum() / 100.0)
                    best = min(cs.values())
                    rows.append({"sector": sector, "model": m, "cal": c, "tau": tn,
                                 "single_mean": np.mean(list(cs.values())), "best_seed": best,
                                 "selected_seed": cs[sel], "selected_is_best": cs[sel] == best,
                                 "ensemble": ce, "naive": cnv,
                                 "ens_vs_single_%": 100 * (1 - ce / np.mean(list(cs.values()))),
                                 "ens_vs_selected_%": 100 * (1 - ce / cs[sel]),
                                 "ens_vs_naive_%": 100 * (1 - ce / cnv)})
            print(f"[{time.strftime('%H:%M:%S')}] {sector} {m} done", flush=True)
    R = pd.DataFrame(rows); R.to_csv(OUT / "baselines.csv", index=False)
    pd.set_option("display.width", 220)
    g = R.groupby(["cal", "tau"])
    L = ["Cost baselines and calibration sensitivity - Paper_1", "=" * 70,
         "Cost per 100 units of demand on evaluation windows (7-day gap).", "",
         R.round(3).to_string(index=False), "",
         "By calibration share and tau (means over sectors and models)",
         g[["single_mean", "selected_seed", "ensemble", "naive", "ens_vs_single_%",
            "ens_vs_selected_%", "ens_vs_naive_%"]].mean().round(2).to_string(), "",
         "Counts (out of 15 sector-model settings per row)",
         pd.DataFrame({"ens<single_mean": g.apply(lambda d: int((d.ensemble < d.single_mean).sum())),
                       "ens<selected": g.apply(lambda d: int((d.ensemble < d.selected_seed).sum())),
                       "ens<best_seed": g.apply(lambda d: int((d.ensemble < d.best_seed).sum())),
                       "selected_is_best": g.apply(lambda d: int(d.selected_is_best.sum())),
                       "ens<naive": g.apply(lambda d: int((d.ensemble < d.naive).sum()))}).to_string(), "",
         "Sector means at cal = 0.30",
         R[R.cal == 0.30].groupby(["sector", "tau"])[["single_mean", "selected_seed", "ensemble", "naive",
             "ens_vs_selected_%", "ens_vs_naive_%"]].mean().round(2).to_string()]
    txt = "\n".join(L); (OUT / "baselines_summary.txt").write_text(txt, encoding="utf-8")
    print(txt); print(f"DONE in {time.time()-t0:.0f} s")


if __name__ == "__main__":
    main()
