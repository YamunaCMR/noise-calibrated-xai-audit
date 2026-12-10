r"""
02_run_extra_seeds.py
Paper_1: Regime-Aware Explanation Stability
Upgrade: 3 -> 5 seeds for all three sectors (adds seeds 45 and 46).

What it does
  1. Trains LSTM / TCN / Transformer with seeds 45 and 46 for M5, Energy and Mobility,
     using exactly the same code and settings as 02_train_models.py.
     Existing models (seeds 42-44) are not touched. Metrics files are extended.
  2. Updates SEEDS in the explanation and ESI scripts to [42, 43, 44, 45, 46].
  3. Runs explanations (only missing runs), ESI and statistical tests for all sectors.
  4. Writes Notes\All_sectors_5seeds.txt and opens it in Notepad.

Safe to re-run: finished models and explanation files are skipped.
"""

import os
import sys
import time
import subprocess
import importlib.util
from pathlib import Path

import numpy as np
import pandas as pd
import torch

PROJECT_ROOT = Path(__file__).resolve().parents[2]
SCRIPTS = PROJECT_ROOT / "Scripts"
TRAIN_SCRIPT = SCRIPTS / "02_Model_Training" / "02_train_models.py"
EXTRA_SEEDS = [45, 46]
SECTORS = {
    "M5": PROJECT_ROOT / "Data" / "Processed" / "Retail_M5" / "m5_windows.npz",
    "Energy": PROJECT_ROOT / "Data" / "Processed" / "Energy" / "energy_windows.npz",
    "Mobility": PROJECT_ROOT / "Data" / "Processed" / "Mobility" / "taxi_windows.npz",
}
DOMINANT = {"M5": "sales_scaled", "Energy": "load_scaled", "Mobility": "trips_scaled"}
EXPLAIN = ["04_explain_m5.py", "04_explain_energy.py", "04_explain_taxi.py"]
ESI = ["05_compute_esi_m5.py", "05_compute_esi_energy.py", "05_compute_esi_taxi.py"]
STATS = ["06_stats_m5.py", "06_stats_energy.py", "06_stats_taxi.py"]


def step(msg):
    print(f"[{time.strftime('%H:%M:%S')}] {msg}", flush=True)


def load_train_module():
    spec = importlib.util.spec_from_file_location("train_models", TRAIN_SCRIPT)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def train_extra(tm, sector, wfile, device):
    res = PROJECT_ROOT / "Results" / sector
    model_dir, pred_dir, metric_dir = res / "Models", res / "Predictions", res / "Metrics"
    todo = [(m, s) for m in tm.MODELS for s in EXTRA_SEEDS
            if not (model_dir / f"{m}_seed{s}.pt").exists()]
    if not todo:
        step(f"{sector}: extra seeds already trained - skipped")
        return
    step(f"{sector}: loading windows...")
    d = np.load(wfile, allow_pickle=True)
    X, Y = d["X"], d["Y"]
    features = [str(f) for f in d["features"]]
    meta = pd.DataFrame({c: d[f"meta_{c}"] for c in
                         ["series_id", "origin_date", "split",
                          "calendar_regime", "volatility_regime"]})
    meta["scale"] = d["meta_scale"]
    mk = {s: (meta["split"] == s).to_numpy() for s in ["train", "val", "test"]}
    Xtr, Ytr = torch.from_numpy(X[mk["train"]]), torch.from_numpy(Y[mk["train"]])
    Xva, Yva = torch.from_numpy(X[mk["val"]]), torch.from_numpy(Y[mk["val"]])
    Xte = torch.from_numpy(X[mk["test"]])
    meta_te = meta[mk["test"]].reset_index(drop=True)
    scale_te = meta_te["scale"].to_numpy()[:, None]
    true_te = Y[mk["test"]] * scale_te

    rows, regs = [], []
    for i, (name, seed) in enumerate(todo, 1):
        step(f"{sector}: run {i}/{len(todo)} - {name}, seed {seed}")
        model, epochs, best_val = tm.train_one(name, seed, Xtr, Ytr, Xva, Yva, device)
        pred = tm.predict(model, Xte, device) * scale_te
        r = tm.metrics(pred, true_te)
        step(f"   test WAPE {r['WAPE']:.2f}%")
        rows.append({"model": name, "seed": seed, "epochs": epochs,
                     "best_val_mse": best_val, **r})
        regs += tm.regime_metrics(pred, true_te, meta_te, name, seed)
        torch.save({"state_dict": model.state_dict(), "model": name, "seed": seed,
                    "features": features, "lookback": tm.LOOKBACK, "horizon": tm.HORIZON,
                    "hidden": tm.HIDDEN}, model_dir / f"{name}_seed{seed}.pt")
        np.savez_compressed(pred_dir / f"{name}_seed{seed}_test.npz",
                            pred=pred.astype(np.float32), true=true_te.astype(np.float32))

    for fname, new in [("metrics_all_runs.csv", rows), ("metrics_by_regime.csv", regs)]:
        fp = metric_dir / fname
        old = pd.read_csv(fp, dtype={"seed": str}) if fp.exists() else pd.DataFrame()
        new = pd.DataFrame(new)
        new["seed"] = new["seed"].astype(str)
        both = pd.concat([old, new], ignore_index=True)
        keys = ["model", "seed"] + (["regime_type", "regime"] if "regime" in both else [])
        both.drop_duplicates(subset=keys, keep="last").to_csv(fp, index=False)


def run(script):
    env = dict(os.environ)
    env.pop("QUICK", None)
    step(f"Running {script.name} ...")
    r = subprocess.run([sys.executable, str(script)], env=env)
    if r.returncode != 0:
        print(f"\nERROR in {script.name}. Fix it and run this script again.")
        sys.exit(1)


def main():
    t0 = time.time()
    os.environ.pop("QUICK", None)
    print("=" * 60)
    print("Paper_1 - Upgrade: seeds 3 -> 5 for all sectors")
    print("=" * 60)
    tm = load_train_module()
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    for sector, wfile in SECTORS.items():
        train_extra(tm, sector, wfile, device)

    step("Updating SEEDS in explanation and ESI scripts...")
    for f in EXPLAIN + ESI:
        p = (SCRIPTS / ("04_Explanation_Extraction" if f.startswith("04") else
                        "05_ESI_Computation") / f)
        t = p.read_text(encoding="utf-8")
        t2 = t.replace("SEEDS = [42, 43, 44]", "SEEDS = [42, 43, 44, 45, 46]")
        if t2 != t:
            p.write_text(t2, encoding="utf-8")

    for f in EXPLAIN:
        run(SCRIPTS / "04_Explanation_Extraction" / f)
    for f in ESI + STATS:
        run(SCRIPTS / "05_ESI_Computation" / f)

    step("Collecting results...")
    lines = ["ALL SECTORS - 5 SEEDS (42-46)", "=" * 70, ""]
    esi_dir = PROJECT_ROOT / "Results" / "ESI_Tables"
    st_dir = PROJECT_ROOT / "Results" / "Statistical_Tests"
    for sector, feat in DOMINANT.items():
        b = pd.read_csv(esi_dir / f"{sector}_esi_by_feature.csv")
        n = pd.read_csv(esi_dir / f"{sector}_seed_noise.csv")
        k = ["regime_type", "model", "method"]
        e = b[b.feature == feat].groupby(k)["ESI"].mean()
        z = n[n.feature == feat].groupby(k)["W1_noise"].mean()
        t = pd.DataFrame({"ESI": e, "noise": z})
        t["ratio"] = t["ESI"] / t["noise"]
        lines += [f"##### {sector}: dominant feature '{feat}' - ESI vs seed noise",
                  t.round(4).to_string(), ""]
        for fp in [esi_dir / f"{sector}_esi_summary.txt", st_dir / f"{sector}_stats_summary.txt"]:
            lines += [f"##### {fp.name}", fp.read_text(encoding="utf-8"), ""]
    out = PROJECT_ROOT / "Notes" / "All_sectors_5seeds.txt"
    out.write_text("\n".join(lines), encoding="utf-8")
    print("\n" + "=" * 60)
    print(f"ALL DONE in {(time.time() - t0) / 60:.1f} minutes.")
    print(f"Results file: {out}")
    print("=" * 60)
    subprocess.Popen(["notepad", str(out)])


if __name__ == "__main__":
    main()
