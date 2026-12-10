r"""
10_exact_shapley.py
Paper_1: Regime-Aware Explanation Stability
Step 10 - Exact (grouped) Shapley values as a reference explainer.

Players = the 7-9 input features (each feature over all 28 days). An absent feature is
replaced by the mean training window (the same baseline as IG and OCC). With <= 9 players
all 2^F coalitions are evaluated, so the Shapley values are exact (no KernelSHAP sampling error).

On a stratified sample of test windows (up to PER_REGIME per calendar regime), for every
sector, model and seed:
  * agreement of IG / GSHAP / OCC with exact Shapley (Spearman correlation, top-1 agreement)
  * seed sensitivity: % of forecasts whose top-1 driver changes across seeds (all 4 explainers)
  * efficiency check: |sum(phi) - (f(x) - f(baseline))|

Outputs (Results\Shapley_Reference):
  agreement.csv, seed_flip.csv, shapley_summary.txt, <sector>_<model>_seed<k>_SHAP.npz
"""

import sys
import time
import importlib.util
from itertools import combinations
from math import factorial
from pathlib import Path

import numpy as np
import pandas as pd
import torch

ROOT = Path(__file__).resolve().parents[2]
TRAIN_SCRIPT = ROOT / "Scripts" / "02_Model_Training" / "02_train_models.py"
OUT_DIR = ROOT / "Results" / "Shapley_Reference"
MODELS = ["LSTM", "TCN", "Transformer", "NBEATS", "PatchTST"]
METHODS = ["GSHAP", "IG", "OCC"]
SEEDS = [42, 43, 44, 45, 46]
PER_REGIME = 700
CHUNK = 32
SECTORS = {
    "M5": (ROOT / "Data" / "Processed" / "Retail_M5" / "m5_windows.npz", "M5"),
    "Energy": (ROOT / "Data" / "Processed" / "Energy" / "energy_windows.npz", "Energy"),
    "Mobility": (ROOT / "Data" / "Processed" / "Mobility" / "taxi_windows.npz", "Mobility"),
}


def step(msg):
    print(f"[{time.strftime('%H:%M:%S')}] {msg}", flush=True)


def load_train_module():
    spec = importlib.util.spec_from_file_location("train_models", TRAIN_SCRIPT)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def shapley_weights(F):
    masks = np.array([[(k >> j) & 1 for j in range(F)] for k in range(2 ** F)], dtype=bool)
    size = masks.sum(axis=1)
    W = np.zeros((2 ** F, F))
    for j in range(F):
        in_s = masks[:, j]
        s_wo = size - in_s
        w = np.array([factorial(s) * factorial(F - s - 1) / factorial(F) for s in s_wo])
        W[:, j] = np.where(in_s, w, -w)
    return masks, W


@torch.no_grad()
def exact_shapley(model, X, base, masks_t, W_t, device):
    phis, effs = [], []
    K = masks_t.shape[0]
    for i in range(0, len(X), CHUNK):
        x = torch.from_numpy(X[i:i + CHUNK]).to(device)
        n = x.shape[0]
        xm = torch.where(masks_t[None, :, None, :], x[:, None], base[None, None])
        v = model(xm.reshape(n * K, *x.shape[1:])).sum(dim=1).reshape(n, K).double()
        phi = v @ W_t
        gap = v[:, K - 1] - v[:, 0]
        effs.append(((phi.sum(dim=1) - gap).abs() / gap.abs().clamp_min(1e-9)).cpu().numpy())
        phis.append(phi.float().cpu().numpy())
    return np.concatenate(phis), float(np.median(np.concatenate(effs)))


def row_spearman(a, b):
    ra = a.argsort(axis=1).argsort(axis=1).astype(float)
    rb = b.argsort(axis=1).argsort(axis=1).astype(float)
    ra -= ra.mean(axis=1, keepdims=True)
    rb -= rb.mean(axis=1, keepdims=True)
    den = np.sqrt((ra ** 2).sum(axis=1) * (rb ** 2).sum(axis=1))
    return (ra * rb).sum(axis=1) / np.where(den == 0, 1, den)


def main():
    t0 = time.time()
    print("=" * 60)
    print("Paper_1 - Step 10: Exact grouped Shapley values (reference explainer)")
    print("=" * 60)
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    tm = load_train_module()
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    agree_rows, top1 = [], {}
    eff_log = []

    for sector, (wfile, folder) in SECTORS.items():
        step(f"{sector}: loading windows...")
        d = np.load(wfile, allow_pickle=True)
        split = d["meta_split"]
        X = d["X"]
        base = torch.from_numpy(X[split == "train"].mean(axis=0)).to(device)
        te = split == "test"
        Xte = X[te]
        cal = np.asarray(d["meta_calendar_regime"][te]).astype(str)
        del X
        rng = np.random.default_rng(0)
        sample = np.sort(np.concatenate([
            rng.choice(np.where(cal == r)[0], min((cal == r).sum(), PER_REGIME), replace=False)
            for r in np.unique(cal)]))
        Xs = Xte[sample]
        F = Xs.shape[2]
        masks, W = shapley_weights(F)
        masks_t = torch.from_numpy(masks).to(device)
        W_t = torch.from_numpy(W).to(device)
        step(f"   sample: {len(sample)} windows, {F} features, {2 ** F} coalitions")
        exp_dir = ROOT / "Results" / folder / "Explanations"

        for m in MODELS:
            for s in SEEDS:
                ck = torch.load(ROOT / "Results" / folder / "Models" / f"{m}_seed{s}.pt",
                                map_location=device, weights_only=False)
                model = tm.build_model(m, F).to(device)
                model.load_state_dict(ck["state_dict"])
                model.eval()
                fout = OUT_DIR / f"{sector}_{m}_seed{s}_SHAP.npz"
                if fout.exists():
                    phi = np.load(fout)["phi"]
                    eff = np.nan
                else:
                    phi, eff = exact_shapley(model, Xs, base, masks_t, W_t, device)
                    np.savez_compressed(fout, phi=phi, sample=sample)
                eff_log.append({"sector": sector, "model": m, "seed": s,
                                "median_efficiency_error": eff})
                top1[(sector, m, "SHAP", s)] = np.abs(phi).argmax(axis=1)
                for me in METHODS:
                    a = np.load(exp_dir / f"{m}_seed{s}_{me}.npz")["feat"][sample]
                    top1[(sector, m, me, s)] = np.abs(a).argmax(axis=1)
                    agree_rows.append({
                        "sector": sector, "model": m, "seed": s, "method": me,
                        "spearman_vs_shap": float(np.mean(row_spearman(a, phi))),
                        "top1_agree_vs_shap_%": 100 * float(np.mean(
                            np.abs(a).argmax(axis=1) == np.abs(phi).argmax(axis=1)))})
                step(f"   {m} seed {s} done")

    agree = pd.DataFrame(agree_rows)
    agree.to_csv(OUT_DIR / "agreement.csv", index=False)
    flip_rows = []
    for sector in SECTORS:
        for m in MODELS:
            for me in ["SHAP"] + METHODS:
                fl = [(top1[(sector, m, me, a)] != top1[(sector, m, me, b)]).mean()
                      for a, b in combinations(SEEDS, 2)]
                flip_rows.append({"sector": sector, "model": m, "explainer": me,
                                  "top1_flip_seed_%": 100 * float(np.mean(fl))})
    flip = pd.DataFrame(flip_rows)
    flip.to_csv(OUT_DIR / "seed_flip.csv", index=False)
    eff = pd.DataFrame(eff_log)

    pd.set_option("display.width", 200)
    ag = agree.groupby(["sector", "model", "method"])[["spearman_vs_shap",
                                                       "top1_agree_vs_shap_%"]].mean()
    fp = flip.pivot_table(index=["sector", "model"], columns="explainer",
                          values="top1_flip_seed_%")[["SHAP"] + METHODS]
    lines = ["Exact grouped Shapley values - reference comparison (Paper_1)", "=" * 70,
             f"Sample: up to {PER_REGIME} test windows per calendar regime; 5 seeds.",
             f"Efficiency check (median relative error): {eff['median_efficiency_error'].median():.2e}", "",
             "Table 1. Agreement of each method with exact Shapley (mean over seeds)",
             ag.round(3).to_string(), "",
             "Table 1b. Agreement by method (mean over sectors, models, seeds)",
             agree.groupby("method")[["spearman_vs_shap", "top1_agree_vs_shap_%"]]
                  .mean().round(3).to_string(), "",
             "Table 2. % forecasts whose top-1 driver changes across seeds (same sample)",
             fp.round(1).to_string(), "",
             "Table 2b. Sector averages",
             flip.pivot_table(index="sector", columns="explainer",
                              values="top1_flip_seed_%")[["SHAP"] + METHODS]
                 .round(1).to_string()]
    text = "\n".join(lines)
    (OUT_DIR / "shapley_summary.txt").write_text(text, encoding="utf-8")
    print("\n" + text)
    print("\n" + "=" * 60)
    print(f"DONE in {(time.time() - t0) / 60:.1f} minutes.")
    print("=" * 60)


if __name__ == "__main__":
    main()