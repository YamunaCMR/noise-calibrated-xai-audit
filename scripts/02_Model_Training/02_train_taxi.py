r"""
02_train_energy.py
Paper_1: Regime-Aware Explanation Stability
Step 2 (Mobility) - Train the same deep models as for M5 on the Mobility windows.

Reuses model classes and training code from 02_train_models.py, so that
both sectors use identical architectures, hyper-parameters and seeds.

Input : Data\Processed\Mobility\taxi_windows.npz   (from 01_prepare_energy.py)
Outputs:
  Results\Mobility\Models\<model>_seed<k>.pt
  Results\Mobility\Predictions\<model>_seed<k>_test.npz
  Results\Mobility\Metrics\metrics_all_runs.csv
  Results\Mobility\Metrics\metrics_by_regime.csv
  Results\Mobility\Metrics\training_summary.txt

Quick test: set QUICK=1 (seed 42 only, 2 epochs).
"""

import sys
import time
import importlib.util
from pathlib import Path

import numpy as np
import pandas as pd
import torch

PROJECT_ROOT = Path(__file__).resolve().parents[2]
TRAIN_SCRIPT = PROJECT_ROOT / "Scripts" / "02_Model_Training" / "02_train_models.py"
WINDOWS_FILE = PROJECT_ROOT / "Data" / "Processed" / "Mobility" / "taxi_windows.npz"
RES_DIR = PROJECT_ROOT / "Results" / "Mobility"
MODEL_DIR = RES_DIR / "Models"
PRED_DIR = RES_DIR / "Predictions"
METRIC_DIR = RES_DIR / "Metrics"


def step(msg):
    print(f"[{time.strftime('%H:%M:%S')}] {msg}", flush=True)


def load_train_module():
    spec = importlib.util.spec_from_file_location("train_models", TRAIN_SCRIPT)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def main():
    t0 = time.time()
    tm = load_train_module()
    print("=" * 60)
    print("Paper_1 - Step 2 (Mobility): Training deep forecasting models")
    print(f"Project folder : {PROJECT_ROOT}")
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Device         : {device}")
    print(f"Seeds {tm.SEEDS} | max epochs {tm.MAX_EPOCHS}")
    print("=" * 60)

    if not WINDOWS_FILE.exists():
        print("ERROR: run 01_prepare_energy.py first.")
        sys.exit(1)
    for d_ in [MODEL_DIR, PRED_DIR, METRIC_DIR]:
        d_.mkdir(parents=True, exist_ok=True)

    step("Loading windows...")
    d = np.load(WINDOWS_FILE, allow_pickle=True)
    X, Y = d["X"], d["Y"]
    features = [str(f) for f in d["features"]]
    meta = pd.DataFrame({c: d[f"meta_{c}"] for c in
                         ["series_id", "origin_date", "split",
                          "calendar_regime", "volatility_regime"]})
    meta["scale"] = d["meta_scale"]
    masks = {s: (meta["split"] == s).to_numpy() for s in ["train", "val", "test"]}
    for s in masks:
        step(f"  {s:<5}: {int(masks[s].sum()):,} windows")

    Xtr, Ytr = torch.from_numpy(X[masks["train"]]), torch.from_numpy(Y[masks["train"]])
    Xva, Yva = torch.from_numpy(X[masks["val"]]), torch.from_numpy(Y[masks["val"]])
    Xte = torch.from_numpy(X[masks["test"]])
    meta_te = meta[masks["test"]].reset_index(drop=True)
    scale_te = meta_te["scale"].to_numpy()[:, None]
    true_te = Y[masks["test"]] * scale_te

    all_rows, reg_rows = [], []
    LB = tm.LOOKBACK
    naive = X[masks["test"]][:, LB - 7:, 0] * scale_te
    all_rows.append({"model": "SeasonalNaive", "seed": "-", "epochs": 0,
                     "best_val_mse": np.nan, **tm.metrics(naive, true_te)})
    reg_rows += tm.regime_metrics(naive, true_te, meta_te, "SeasonalNaive", "-")
    step(f"Seasonal-naive baseline: test WAPE = {all_rows[-1]['WAPE']:.2f}%")

    n_runs = len(tm.MODELS) * len(tm.SEEDS)
    run = 0
    for name in tm.MODELS:
        for seed in tm.SEEDS:
            run += 1
            step(f"Run {run}/{n_runs}: {name}, seed {seed}")
            model, epochs, best_val = tm.train_one(name, seed, Xtr, Ytr, Xva, Yva, device)
            pred_te = tm.predict(model, Xte, device) * scale_te
            r = tm.metrics(pred_te, true_te)
            step(f"   test MAE {r['MAE']:.1f} | RMSE {r['RMSE']:.1f} | WAPE {r['WAPE']:.2f}%")
            all_rows.append({"model": name, "seed": seed, "epochs": epochs,
                             "best_val_mse": best_val, **r})
            reg_rows += tm.regime_metrics(pred_te, true_te, meta_te, name, seed)
            torch.save({"state_dict": model.state_dict(), "model": name, "seed": seed,
                        "features": features, "lookback": LB, "horizon": tm.HORIZON,
                        "hidden": tm.HIDDEN}, MODEL_DIR / f"{name}_seed{seed}.pt")
            np.savez_compressed(PRED_DIR / f"{name}_seed{seed}_test.npz",
                                pred=pred_te.astype(np.float32),
                                true=true_te.astype(np.float32))

    runs = pd.DataFrame(all_rows)
    regs = pd.DataFrame(reg_rows)
    runs.to_csv(METRIC_DIR / "metrics_all_runs.csv", index=False)
    regs.to_csv(METRIC_DIR / "metrics_by_regime.csv", index=False)

    lines = ["Mobility training summary - Paper_1", "=" * 60,
             f"Windows: train {masks['train'].sum():,} | val {masks['val'].sum():,}"
             f" | test {masks['test'].sum():,}",
             f"Lookback {LB} days, horizon {tm.HORIZON} days, seeds {tm.SEEDS}", "",
             "Test accuracy (mean +/- std over seeds):"]
    summ = runs.groupby("model", sort=False)[["MAE", "RMSE", "WAPE"]].agg(["mean", "std"])
    for model, row in summ.iterrows():
        sd = lambda k: 0.0 if pd.isna(row[(k, 'std')]) else row[(k, 'std')]
        lines.append(f"  {model:<14} MAE {row[('MAE','mean')]:9.1f} +/- {sd('MAE'):7.1f}"
                     f"   WAPE {row[('WAPE','mean')]:6.2f}% +/- {sd('WAPE'):4.2f}")
    lines += ["", "Test WAPE (%) by regime (mean over seeds):"]
    piv = (regs.groupby(["regime_type", "regime", "model"], sort=False)["WAPE"]
               .mean().unstack("model"))
    piv = piv[[m for m in ["SeasonalNaive"] + tm.MODELS if m in piv.columns]]
    lines.append(piv.round(2).to_string())
    text = "\n".join(lines)
    (METRIC_DIR / "training_summary.txt").write_text(text, encoding="utf-8")
    print("\n" + text)
    print("\n" + "=" * 60)
    print(f"DONE in {(time.time() - t0) / 60:.1f} minutes.")
    print(f"Results folder: {RES_DIR}")
    print("=" * 60)


if __name__ == "__main__":
    main()