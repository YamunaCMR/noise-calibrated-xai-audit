r"""
02_run_modern_models.py
Paper_1: Regime-Aware Explanation Stability
Upgrade: add two modern forecasters - N-BEATS and PatchTST - and rerun every analysis.

What it does
  1. Adds NBEATS and PatchTST classes to 02_train_models.py (once), so that every
     later script can load them through build_model().
  2. Smoke test (forward + backward on random data).
  3. Trains NBEATS and PatchTST with seeds 42-46 for M5, Energy and Mobility, with the
     same training code and settings as the other models. Metrics files are extended.
  4. Sets MODELS = 5 models in all analysis scripts and reruns: explanations (only
     missing runs), ESI, Wilcoxon tests, cluster bootstrap, decision impact, PELT (beta 3)
     and exact Shapley values.
  5. Writes Notes\Modern_models_results.txt and opens it in Notepad.

Safe to re-run: finished models, explanation files and Shapley files are skipped.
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

ROOT = Path(__file__).resolve().parents[2]
SCRIPTS = ROOT / "Scripts"
TRAIN_SCRIPT = SCRIPTS / "02_Model_Training" / "02_train_models.py"
NEW_MODELS = ["NBEATS", "PatchTST"]
SEEDS = [42, 43, 44, 45, 46]
OLD_LIST = 'MODELS = ["LSTM", "TCN", "Transformer"]'
NEW_LIST = 'MODELS = ["LSTM", "TCN", "Transformer", "NBEATS", "PatchTST"]'
SECTORS = {
    "M5": ROOT / "Data" / "Processed" / "Retail_M5" / "m5_windows.npz",
    "Energy": ROOT / "Data" / "Processed" / "Energy" / "energy_windows.npz",
    "Mobility": ROOT / "Data" / "Processed" / "Mobility" / "taxi_windows.npz",
}
E = "04_Explanation_Extraction"
C = "05_ESI_Computation"
PIPELINE = [(E, "04_explain_m5.py"), (E, "04_explain_energy.py"), (E, "04_explain_taxi.py"),
            (C, "05_compute_esi_m5.py"), (C, "05_compute_esi_energy.py"), (C, "05_compute_esi_taxi.py"),
            (C, "06_stats_m5.py"), (C, "06_stats_energy.py"), (C, "06_stats_taxi.py"),
            (C, "07_bootstrap_dominant.py"), (C, "08_decision_impact.py"),
            (C, "09_pelt_regimes.py"), (E, "10_exact_shapley.py")]

MARKER = "# === MODERN MODELS (added by 02_run_modern_models.py) ==="
MODEL_CODE = MARKER + r'''


class NBEATSBlock(nn.Module):
    def __init__(self, in_dim, width=128, layers=4):
        super().__init__()
        mods, d = [], in_dim
        for _ in range(layers):
            mods += [nn.Linear(d, width), nn.ReLU()]
            d = width
        self.fc = nn.Sequential(*mods)
        self.back = nn.Linear(width, LOOKBACK)
        self.fore = nn.Linear(width, HORIZON)


class NBEATSModel(nn.Module):
    """Generic N-BEATS (Oreshkin et al., 2020) with exogenous inputs (NBEATSx-style).
    The target history is refined by backcast residuals; covariates enter every block."""
    def __init__(self, n_feat, n_blocks=3):
        super().__init__()
        self.blocks = nn.ModuleList([NBEATSBlock(LOOKBACK * n_feat) for _ in range(n_blocks)])

    def forward(self, x):
        b = x.shape[0]
        y = x[:, :, 0]
        exo = x[:, :, 1:].reshape(b, -1)
        out = 0
        for blk in self.blocks:
            h = blk.fc(torch.cat([y, exo], dim=1))
            y = y - blk.back(h)
            out = out + blk.fore(h)
        return out


class PatchTSTModel(nn.Module):
    """Patch-based Transformer (Nie et al., 2023): the 28-day window is split into
    overlapping patches (length 4, stride 2) that are embedded as tokens."""
    def __init__(self, n_feat, patch=4, stride=2):
        super().__init__()
        self.patch, self.stride = patch, stride
        n_patch = (LOOKBACK - patch) // stride + 1
        self.embed = nn.Linear(patch * n_feat, HIDDEN)
        self.pos = nn.Parameter(torch.randn(1, n_patch, HIDDEN) * 0.02)
        layer = nn.TransformerEncoderLayer(HIDDEN, nhead=4, dim_feedforward=128,
                                           dropout=0.1, batch_first=True)
        self.enc = nn.TransformerEncoder(layer, num_layers=2, enable_nested_tensor=False)
        self.head = nn.Linear(n_patch * HIDDEN, HORIZON)

    def forward(self, x):
        p = x.unfold(1, self.patch, self.stride)          # (B, n_patch, F, patch)
        p = p.reshape(p.shape[0], p.shape[1], -1)
        h = self.enc(self.embed(p) + self.pos)
        return self.head(h.reshape(h.shape[0], -1))


_BASE_BUILD = build_model


def build_model(name, n_feat):
    if name == "NBEATS":
        return NBEATSModel(n_feat)
    if name == "PatchTST":
        return PatchTSTModel(n_feat)
    return _BASE_BUILD(name, n_feat)
'''


def step(msg):
    print(f"[{time.strftime('%H:%M:%S')}] {msg}", flush=True)


def load_tm():
    spec = importlib.util.spec_from_file_location("train_models", TRAIN_SCRIPT)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def add_model_code():
    t = TRAIN_SCRIPT.read_text(encoding="utf-8")
    if MARKER in t:
        step("Model classes already present in 02_train_models.py")
        return
    TRAIN_SCRIPT.write_text(t.rstrip() + "\n\n\n" + MODEL_CODE, encoding="utf-8")
    step("Model classes added to 02_train_models.py")


def smoke_test(tm, device):
    for name in NEW_MODELS:
        for f in [9, 7]:
            m = tm.build_model(name, f).to(device)
            x = torch.randn(16, tm.LOOKBACK, f, device=device, requires_grad=True)
            y = m(x)
            assert y.shape == (16, tm.HORIZON), f"{name}: wrong output shape {tuple(y.shape)}"
            y.sum().backward()
        n_par = sum(p.numel() for p in m.parameters())
        step(f"Smoke test OK: {name} ({n_par:,} parameters)")


def train_sector(tm, sector, wfile, device):
    res = ROOT / "Results" / sector
    model_dir, pred_dir, metric_dir = res / "Models", res / "Predictions", res / "Metrics"
    todo = [(m, s) for m in NEW_MODELS for s in SEEDS
            if not (model_dir / f"{m}_seed{s}.pt").exists()]
    if not todo:
        step(f"{sector}: modern models already trained - skipped")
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

    for i, (name, seed) in enumerate(todo, 1):
        step(f"{sector}: run {i}/{len(todo)} - {name}, seed {seed}")
        model, epochs, best_val = tm.train_one(name, seed, Xtr, Ytr, Xva, Yva, device)
        pred = tm.predict(model, Xte, device) * scale_te
        r = tm.metrics(pred, true_te)
        step(f"   test WAPE {r['WAPE']:.2f}%")
        torch.save({"state_dict": model.state_dict(), "model": name, "seed": seed,
                    "features": features, "lookback": tm.LOOKBACK, "horizon": tm.HORIZON,
                    "hidden": tm.HIDDEN}, model_dir / f"{name}_seed{seed}.pt")
        np.savez_compressed(pred_dir / f"{name}_seed{seed}_test.npz",
                            pred=pred.astype(np.float32), true=true_te.astype(np.float32))
        new_runs = pd.DataFrame([{"model": name, "seed": str(seed), "epochs": epochs,
                                  "best_val_mse": best_val, **r}])
        new_regs = pd.DataFrame(tm.regime_metrics(pred, true_te, meta_te, name, seed))
        new_regs["seed"] = new_regs["seed"].astype(str)
        for fname, new, keys in [("metrics_all_runs.csv", new_runs, ["model", "seed"]),
                                 ("metrics_by_regime.csv", new_regs,
                                  ["model", "seed", "regime_type", "regime"])]:
            fp = metric_dir / fname
            old = pd.read_csv(fp, dtype={"seed": str}) if fp.exists() else pd.DataFrame()
            both = pd.concat([old, new], ignore_index=True)
            both.drop_duplicates(subset=keys, keep="last").to_csv(fp, index=False)


def run(folder, fname):
    env = dict(os.environ)
    env.pop("QUICK", None)
    step(f"Running {fname} ...")
    r = subprocess.run([sys.executable, str(SCRIPTS / folder / fname)], env=env)
    if r.returncode != 0:
        print(f"\nERROR in {fname}. Send the error to Claude, then run this script again.")
        sys.exit(1)


def main():
    t0 = time.time()
    os.environ.pop("QUICK", None)
    print("=" * 60)
    print("Paper_1 - Upgrade: modern forecasters N-BEATS and PatchTST")
    print("=" * 60)
    add_model_code()
    tm = load_tm()
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    smoke_test(tm, device)

    for sector, wfile in SECTORS.items():
        train_sector(tm, sector, wfile, device)

    step("Setting MODELS to 5 models in all analysis scripts...")
    for folder, fname in PIPELINE:
        p = SCRIPTS / folder / fname
        t = p.read_text(encoding="utf-8")
        if OLD_LIST in t:
            p.write_text(t.replace(OLD_LIST, NEW_LIST), encoding="utf-8")

    for folder, fname in PIPELINE:
        run(folder, fname)

    step("Collecting results...")
    R = ROOT / "Results"
    lines = ["MODERN MODELS (N-BEATS, PatchTST) - ALL ANALYSES WITH 5 MODELS x 5 SEEDS", "=" * 70, ""]
    for sector in SECTORS:
        runs = pd.read_csv(R / sector / "Metrics" / "metrics_all_runs.csv")
        acc = runs.groupby("model")[["MAE", "RMSE", "WAPE"]].agg(["mean", "std"]).round(2)
        lines += [f"##### Accuracy - {sector}", acc.to_string(), ""]
    for fp in [R / "Statistical_Tests" / f"{s}_stats_summary.txt" for s in SECTORS] + [
            R / "Statistical_Tests" / "Dominant_feature_bootstrap.txt",
            R / "Statistical_Tests" / "PELT_regimes.txt",
            R / "Decision_Impact" / "decision_impact_summary.txt",
            R / "Shapley_Reference" / "shapley_summary.txt"]:
        lines += [f"##### {fp.name}", fp.read_text(encoding="utf-8"), ""]
    for s in SECTORS:
        fp = R / "ESI_Tables" / f"{s}_esi_summary.txt"
        lines += [f"##### {fp.name}", fp.read_text(encoding="utf-8"), ""]
    out = ROOT / "Notes" / "Modern_models_results.txt"
    out.write_text("\n".join(lines), encoding="utf-8")
    print("\n" + "=" * 60)
    print(f"ALL DONE in {(time.time() - t0) / 60:.1f} minutes.")
    print(f"Results file: {out}")
    print("=" * 60)
    subprocess.Popen(["notepad", str(out)])


if __name__ == "__main__":
    main()