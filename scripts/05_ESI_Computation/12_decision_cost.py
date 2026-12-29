r"""
12_decision_cost.py  -  Paper_1, Step 12
Planning cost of seed noise in forecasts and in explanations.
A. Newsvendor cost: order = forecast; cost = cu*short + co*over (per 100 units demand).
   single seed (mean, spread over seeds) vs 5-seed ensemble forecast.
B. Explanation-guided adjustment: planner scales the forecast by (1 +/- a) when the
   top-1 driver is NOT past demand (sign of that driver's attribution gives direction).
   Single-seed explanation vs seed-ensembled explanation (mean attribution over seeds).
Output: Results\Decision_Cost\decision_cost.csv, decision_cost_summary.txt
"""
import time
from itertools import combinations
from pathlib import Path
import numpy as np, pandas as pd
from scipy.stats import wilcoxon

ROOT = Path(__file__).resolve().parents[2]
OUT = ROOT / "Results" / "Decision_Cost"
MODELS = ["LSTM", "TCN", "Transformer", "NBEATS", "PatchTST"]
METHODS = ["GSHAP", "IG", "OCC"]
SEEDS = [42, 43, 44, 45, 46]
SECTORS = {"M5": ("M5", "sales_scaled"), "Energy": ("Energy", "load_scaled"),
           "Mobility": ("Mobility", "trips_scaled")}
COSTS = {"sym_1_1": (1.0, 1.0), "stockout_3_1": (3.0, 1.0)}
ADJ = [0.05, 0.10, 0.20]


def nv(q, y, cu, co):
    return cu * np.maximum(y - q, 0) + co * np.maximum(q - y, 0)


def holm(p):
    p = np.asarray(p, float); o = np.argsort(p); m = len(p); out = np.empty(m); run = 0
    for i, k in enumerate(o):
        run = max(run, (m - i) * p[k]); out[k] = min(run, 1.0)
    return out


def per_series(cost, sid):
    return pd.Series(cost.sum(axis=1)).groupby(sid).sum().to_numpy()


def main():
    t0 = time.time(); OUT.mkdir(parents=True, exist_ok=True)
    A, B = [], []
    for sector, (folder, dom_name) in SECTORS.items():
        base = ROOT / "Results" / folder
        meta = pd.read_csv(base / "Explanations" / "test_meta.csv")
        sid = meta["series_id"].to_numpy()
        for m in MODELS:
            P = {}; y = None
            for s in SEEDS:
                z = np.load(base / "Predictions" / f"{m}_seed{s}_test.npz")
                P[s] = np.maximum(z["pred"].astype(float), 0); y = z["true"].astype(float)
            assert len(y) == len(meta), "prediction/meta length mismatch"
            ens = np.mean([P[s] for s in SEEDS], axis=0); D = y.sum() / 100.0
            for cn, (cu, co) in COSTS.items():
                c = {s: nv(P[s], y, cu, co) for s in SEEDS}; ce = nv(ens, y, cu, co)
                tot = np.array([c[s].sum() / D for s in SEEDS]); te = ce.sum() / D
                ss = np.mean([per_series(c[s], sid) for s in SEEDS], axis=0)
                se = per_series(ce, sid)
                p = wilcoxon(ss, se, alternative="greater").pvalue
                A.append({"sector": sector, "model": m, "cost": cn,
                          "single_mean": tot.mean(), "single_min": tot.min(),
                          "single_max": tot.max(),
                          "seed_spread_%": 100 * (tot.max() - tot.min()) / tot.mean(),
                          "ensemble": te, "ens_reduction_%": 100 * (1 - te / tot.mean()),
                          "p": p})
            for me in METHODS:
                F = {}; feats = None
                for s in SEEDS:
                    z = np.load(base / "Explanations" / f"{m}_seed{s}_{me}.npz", allow_pickle=True)
                    F[s] = z["feat"].astype(float); feats = [str(f) for f in z["features"]]
                dom = feats.index(dom_name); idx = np.arange(len(y))

                def action(a):
                    t1 = np.argmax(np.abs(a), axis=1)
                    return np.where(t1 == dom, 0, np.sign(a[idx, t1])).astype(int)
                act = {s: action(F[s]) for s in SEEDS}
                acte = action(np.mean([F[s] for s in SEEDS], axis=0))
                flip = np.mean([(act[a] != act[b]).mean() for a, b in combinations(SEEDS, 2)])
                flip_e = np.mean([(act[s] != acte).mean() for s in SEEDS])
                adj_rate = np.mean([(act[s] != 0).mean() for s in SEEDS])
                for cn, (cu, co) in COSTS.items():
                    for a in ADJ:
                        D = y.sum() / 100.0
                        cs = {s: nv(P[s] * (1 + a * act[s])[:, None], y, cu, co) for s in SEEDS}
                        tot = np.array([cs[s].sum() / D for s in SEEDS])
                        # same forecast, ensembled explanation -> isolates explanation noise
                        cx = {s: nv(P[s] * (1 + a * acte)[:, None], y, cu, co) for s in SEEDS}
                        totx = np.array([cx[s].sum() / D for s in SEEDS])
                        base0 = np.array([nv(P[s], y, cu, co).sum() / D for s in SEEDS])
                        # full ensemble pipeline
                        te = nv(ens * (1 + a * acte)[:, None], y, cu, co).sum() / D
                        ss = np.mean([per_series(cs[s], sid) for s in SEEDS], axis=0)
                        sx = np.mean([per_series(cx[s], sid) for s in SEEDS], axis=0)
                        p = wilcoxon(ss, sx, alternative="two-sided").pvalue if np.any(ss != sx) else 1.0
                        B.append({"sector": sector, "model": m, "method": me, "cost": cn,
                                  "adj": a, "adjust_rate_%": 100 * adj_rate,
                                  "action_flip_seed_%": 100 * flip,
                                  "action_flip_vs_ens_%": 100 * flip_e,
                                  "no_adjust": base0.mean(), "single_expl": tot.mean(),
                                  "single_expl_spread_%": 100 * (tot.max() - tot.min()) / tot.mean(),
                                  "ens_expl": totx.mean(),
                                  "ens_expl_spread_%": 100 * (totx.max() - totx.min()) / totx.mean(),
                                  "full_ensemble": te, "p": p})
            print(f"[{time.strftime('%H:%M:%S')}] {sector} {m} done", flush=True)
    A = pd.DataFrame(A); B = pd.DataFrame(B)
    A["p_holm"] = holm(A["p"]); B["p_holm"] = holm(B["p"])
    A.to_csv(OUT / "decision_cost_forecast.csv", index=False)
    B.to_csv(OUT / "decision_cost_explanation.csv", index=False)
    pd.set_option("display.width", 220)
    k = B[(B["adj"] == 0.10)]
    L = ["Decision cost of seed noise - Paper_1 (5 seeds)", "=" * 70,
         "Cost = newsvendor cost per 100 units of actual demand (order = forecast).", "",
         "Table A. Forecast seed noise: single seed vs 5-seed ensemble forecast",
         A.round(3).to_string(index=False), "",
         "Table A2. Sector means", A.groupby(["sector", "cost"])[
             ["single_mean", "seed_spread_%", "ensemble", "ens_reduction_%"]].mean().round(2).to_string(), "",
         "Table B. Explanation-guided adjustment (a = 10%)",
         k.drop(columns=["adj"]).round(3).to_string(index=False), "",
         "Table B2. Sector x method means (a = 10%)",
         k.groupby(["sector", "method", "cost"])[["adjust_rate_%", "action_flip_seed_%",
              "action_flip_vs_ens_%", "no_adjust", "single_expl", "single_expl_spread_%",
              "ens_expl", "ens_expl_spread_%", "full_ensemble"]].mean().round(2).to_string(), "",
         "Table B3. Sensitivity to adjustment size (means over sectors, models, methods)",
         B.groupby(["adj", "cost"])[["action_flip_seed_%", "single_expl_spread_%",
              "ens_expl_spread_%", "no_adjust", "single_expl", "ens_expl",
              "full_ensemble"]].mean().round(2).to_string(), "",
         f"Significant (Holm<0.05): Table A {int((A['p_holm']<0.05).sum())}/{len(A)}, "
         f"Table B {int((B['p_holm']<0.05).sum())}/{len(B)}"]
    txt = "\n".join(L); (OUT / "decision_cost_summary.txt").write_text(txt, encoding="utf-8")
    print(txt); print(f"DONE in {time.time()-t0:.0f} s")


if __name__ == "__main__":
    main()
