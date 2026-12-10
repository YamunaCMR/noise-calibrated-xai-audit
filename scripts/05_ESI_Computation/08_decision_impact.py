r"""
08_decision_impact.py
Paper_1: Regime-Aware Explanation Stability
Step 8 - Decision-level impact: does the explanation a planner sees actually change?

For each sector x model x method (5 seeds):
  A. top1_flip_seed  : % of forecasts whose top-1 driver changes when the same model
                       is retrained with another seed (mean over 10 seed pairs)
  B. top3_jacc_seed  : mean per-forecast Jaccard overlap of top-3 drivers between seeds
  C. dom_top1        : % of forecasts where past demand (dominant feature) is the top-1 driver,
                       per regime (mean over seeds); gap = max - min across regimes (pp)
For each sector x model (5 seeds):
  D. method disagreement: % of forecasts whose top-1 driver differs between two XAI methods

Outputs (Results\Decision_Impact):
  decision_impact.csv, regime_top1_share.csv, method_disagreement.csv,
  decision_impact_summary.txt
"""

import time
from itertools import combinations
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
OUT_DIR = ROOT / "Results" / "Decision_Impact"
MODELS = ["LSTM", "TCN", "Transformer", "NBEATS", "PatchTST"]
METHODS = ["GSHAP", "IG", "OCC"]
SEEDS = [42, 43, 44, 45, 46]
SECTORS = {"M5": ("M5", "sales_scaled"),
           "Energy": ("Energy", "load_scaled"),
           "Mobility": ("Mobility", "trips_scaled")}


def step(msg):
    print(f"[{time.strftime('%H:%M:%S')}] {msg}", flush=True)


def onehot_top3(top3, F):
    m = np.zeros((top3.shape[0], F), dtype=bool)
    m[np.arange(top3.shape[0])[:, None], top3] = True
    return m


def main():
    t0 = time.time()
    print("=" * 60)
    print("Paper_1 - Step 8: Decision-level impact of explanation instability")
    print("=" * 60)
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    rows, reg_rows, dis_rows = [], [], []

    for sector, (folder, dom_name) in SECTORS.items():
        exp = ROOT / "Results" / folder / "Explanations"
        meta = pd.read_csv(exp / "test_meta.csv")
        step(f"{sector}: loading attributions...")
        top1, top3 = {}, {}
        features = None
        for m in MODELS:
            for me in METHODS:
                for s in SEEDS:
                    z = np.load(exp / f"{m}_seed{s}_{me}.npz")
                    if features is None:
                        features = [str(f) for f in z["features"]]
                    a = np.abs(z["feat"])
                    order = np.argsort(-a, axis=1)
                    top1[(m, me, s)] = order[:, 0]
                    top3[(m, me, s)] = onehot_top3(order[:, :3], a.shape[1])
        dom = features.index(dom_name)
        regimes = {rt: [r for r in sorted(meta[rt].unique()) if r != "unknown"]
                   for rt in ["calendar_regime", "volatility_regime"]}

        for m in MODELS:
            for me in METHODS:
                flips, jacc = [], []
                for s1, s2 in combinations(SEEDS, 2):
                    flips.append((top1[(m, me, s1)] != top1[(m, me, s2)]).mean())
                    inter = (top3[(m, me, s1)] & top3[(m, me, s2)]).sum(axis=1)
                    jacc.append((inter / (6 - inter)).mean())
                overall = np.mean([(top1[(m, me, s)] == dom).mean() for s in SEEDS])
                row = {"sector": sector, "model": m, "method": me,
                       "top1_flip_seed_%": 100 * np.mean(flips),
                       "top3_jacc_seed": np.mean(jacc),
                       "dom_top1_%": 100 * overall}
                for rt, regs in regimes.items():
                    means = []
                    for r in regs:
                        mk = (meta[rt] == r).to_numpy()
                        sh = [100 * (top1[(m, me, s)][mk] == dom).mean() for s in SEEDS]
                        means.append(np.mean(sh))
                        reg_rows.append({"sector": sector, "model": m, "method": me,
                                         "regime_type": rt, "regime": r,
                                         "dom_top1_%": np.mean(sh),
                                         "seed_sd": np.std(sh, ddof=1)})
                    short = "cal" if rt.startswith("cal") else "vol"
                    row[f"{short}_gap_pp"] = max(means) - min(means)
                rows.append(row)

            for me1, me2 in combinations(METHODS, 2):
                d = [(top1[(m, me1, s)] != top1[(m, me2, s)]).mean() for s in SEEDS]
                dis_rows.append({"sector": sector, "model": m,
                                 "pair": f"{me1} vs {me2}", "top1_disagree_%": 100 * np.mean(d)})
        step(f"{sector}: done")

    res = pd.DataFrame(rows)
    reg = pd.DataFrame(reg_rows)
    dis = pd.DataFrame(dis_rows)
    res.to_csv(OUT_DIR / "decision_impact.csv", index=False)
    reg.to_csv(OUT_DIR / "regime_top1_share.csv", index=False)
    dis.to_csv(OUT_DIR / "method_disagreement.csv", index=False)

    pd.set_option("display.width", 200)
    dis_p = dis.pivot_table(index=["sector", "model"], columns="pair", values="top1_disagree_%")
    reg_p = reg.pivot_table(index=["sector", "regime_type", "regime"], columns="model",
                            values="dom_top1_%", aggfunc="mean")
    lines = ["Decision-level impact - Paper_1 (5 seeds)", "=" * 70, "",
             "Table A/B/C. Seed sensitivity of the reported drivers and regime gaps",
             "  top1_flip_seed_% : forecasts whose top-1 driver changes after retraining (another seed)",
             "  top3_jacc_seed   : overlap of top-3 drivers between seeds (1 = identical)",
             "  dom_top1_%       : forecasts where past demand is the top-1 driver",
             "  cal/vol_gap_pp   : largest difference in dom_top1_% between regimes (percentage points)", "",
             res.round(3).to_string(index=False), "",
             "Table C2. % of forecasts with past demand as top-1 driver, by regime (mean over methods & seeds)",
             reg_p.round(1).to_string(), "",
             "Table D. % of forecasts whose top-1 driver differs between XAI methods (mean over seeds)",
             dis_p.round(1).to_string(), "",
             "Sector averages:",
             res.groupby("sector")[["top1_flip_seed_%", "top3_jacc_seed", "cal_gap_pp", "vol_gap_pp"]]
                .mean().round(2).to_string(), "",
             dis.groupby("sector")["top1_disagree_%"].mean().round(1)
                .rename("method_top1_disagree_%").to_string()]
    text = "\n".join(lines)
    (OUT_DIR / "decision_impact_summary.txt").write_text(text, encoding="utf-8")
    print("\n" + text)
    print("\n" + "=" * 60)
    print(f"DONE in {time.time() - t0:.0f} seconds.")
    print("=" * 60)


if __name__ == "__main__":
    main()