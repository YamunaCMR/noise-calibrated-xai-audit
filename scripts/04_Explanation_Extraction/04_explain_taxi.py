r"""
04_explain_m5.py
Paper_1: Regime-Aware Explanation Stability
Step 4 - Extract explanations for every trained Mobility model on the test windows.

Methods (pure PyTorch, no extra packages):
  IG    : Integrated Gradients (baseline = mean training window)
  GSHAP : Gradient SHAP / expected gradients (baselines drawn from training windows)
  OCC   : Occlusion (perturbation-based, model-agnostic, LIME-style)

Explained output: total forecast over the 7-day horizon (scaled units).

Outputs (Results\Mobility\Explanations):
  test_meta.csv
  <model>_seed<k>_<method>.npz   feat = (N, 9)  attribution per feature
                                 lag  = (N, 28) attribution per past day
  run_log.csv
  explanation_summary.txt

Quick test: set QUICK=1 (only 512 windows, seed 42, separate output folder).
"""

import os
import sys
import time
import importlib.util
from pathlib import Path

import numpy as np
import pandas as pd

try:
    import torch
except ImportError:
    print("ERROR: PyTorch is not installed.")
    sys.exit(1)

# ----------------------------------------------------------------------
# Paths
# ----------------------------------------------------------------------
SCRIPT_DIR = Path(__file__).resolve().parent
PROJECT_ROOT = SCRIPT_DIR.parents[1]
TRAIN_SCRIPT = PROJECT_ROOT / "Scripts" / "02_Model_Training" / "02_train_models.py"
WINDOWS_FILE = PROJECT_ROOT / "Data" / "Processed" / "Mobility" / "taxi_windows.npz"
MODEL_DIR = PROJECT_ROOT / "Results" / "Mobility" / "Models"
PRED_DIR = PROJECT_ROOT / "Results" / "Mobility" / "Predictions"

# ----------------------------------------------------------------------
# Settings
# ----------------------------------------------------------------------
MODELS = ["LSTM", "TCN", "Transformer", "NBEATS", "PatchTST"]
SEEDS = [42, 43, 44, 45, 46]
METHODS = ["IG", "GSHAP", "OCC"]
IG_STEPS = 32
GSHAP_SAMPLES = 32
POOL_SIZE = 2000
BATCH = 256

QUICK = os.environ.get("QUICK") == "1"
if QUICK:
    SEEDS = [42]
    MAX_WINDOWS = 512
    OUT_DIR = PROJECT_ROOT / "Results" / "Mobility" / "Explanations_QUICK"
else:
    MAX_WINDOWS = None
    OUT_DIR = PROJECT_ROOT / "Results" / "Mobility" / "Explanations"


def step(msg):
    print(f"[{time.strftime('%H:%M:%S')}] {msg}", flush=True)


def load_train_module():
    spec = importlib.util.spec_from_file_location("train_models", TRAIN_SCRIPT)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def f_out(model, x):
    """Explained scalar: total 7-day forecast."""
    return model(x).sum(dim=1)


# ----------------------------------------------------------------------
# Explanation methods
# ----------------------------------------------------------------------
def ig_batch(model, x, base):
    diff = x - base
    total = torch.zeros_like(x)
    for k in range(IG_STEPS):
        a = (k + 0.5) / IG_STEPS
        xi = (base + a * diff).detach().requires_grad_(True)
        g, = torch.autograd.grad(f_out(model, xi).sum(), xi)
        total += g
    return diff * total / IG_STEPS


def gshap_batch(model, x, pool, gen):
    total = torch.zeros_like(x)
    B = x.shape[0]
    for _ in range(GSHAP_SAMPLES):
        idx = torch.randint(0, len(pool), (B,), generator=gen)
        b = pool[idx].to(x.device)
        a = torch.rand(B, 1, 1, generator=gen).to(x.device)
        xi = (b + a * (x - b)).detach().requires_grad_(True)
        g, = torch.autograd.grad(f_out(model, xi).sum(), xi)
        total += (x - b) * g
    return total / GSHAP_SAMPLES


@torch.no_grad()
def occ_batch(model, x, base):
    fx = f_out(model, x)
    L, F = x.shape[1], x.shape[2]
    fe = []
    for j in range(F):
        xo = x.clone()
        xo[:, :, j] = base[:, j]
        fe.append(fx - f_out(model, xo))
    lg = []
    for t in range(L):
        xo = x.clone()
        xo[:, t, :] = base[t, :]
        lg.append(fx - f_out(model, xo))
    return torch.stack(fe, 1), torch.stack(lg, 1)


def explain(method, model, name, Xte, base, pool, device):
    N, L, F = Xte.shape
    feat = np.zeros((N, F), np.float32)
    lag = np.zeros((N, L), np.float32)
    gen = torch.Generator().manual_seed(0)
    err_sum, gap_sum = 0.0, 0.0
    # cuDNN LSTM cannot run backward in eval mode -> disable cuDNN for LSTM only
    with torch.backends.cudnn.flags(enabled=(name != "LSTM")):
        for i in range(0, N, BATCH):
            x = torch.from_numpy(Xte[i:i + BATCH]).to(device)
            if method == "IG":
                a = ig_batch(model, x, base)
                with torch.no_grad():
                    gap = f_out(model, x) - f_out(model, base.unsqueeze(0).expand_as(x))
                err_sum += float((a.sum(dim=(1, 2)) - gap).abs().sum())
                gap_sum += float(gap.abs().sum())
                fa, la = a.sum(dim=1), a.sum(dim=2)
            elif method == "GSHAP":
                a = gshap_batch(model, x, pool, gen)
                fa, la = a.sum(dim=1), a.sum(dim=2)
            else:
                fa, la = occ_batch(model, x, base)
            feat[i:i + len(x)] = fa.detach().cpu().numpy()
            lag[i:i + len(x)] = la.detach().cpu().numpy()
    completeness = err_sum / gap_sum if gap_sum > 0 else np.nan
    return feat, lag, completeness


# ----------------------------------------------------------------------
def main():
    t0 = time.time()
    print("=" * 60)
    print("Paper_1 - Step 4: Explanation extraction on Mobility test windows")
    print(f"Project folder : {PROJECT_ROOT}")
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Device         : {device}")
    if QUICK:
        print("QUICK MODE     : 512 windows, seed 42 only")
    print("=" * 60)

    for p in [TRAIN_SCRIPT, WINDOWS_FILE]:
        if not p.exists():
            print(f"ERROR: file not found: {p}")
            sys.exit(1)
    OUT_DIR.mkdir(parents=True, exist_ok=True)

    tm = load_train_module()

    step("Loading windows...")
    d = np.load(WINDOWS_FILE, allow_pickle=True)
    X = d["X"]
    features = [str(f) for f in d["features"]]
    split = d["meta_split"]
    tr, te = split == "train", split == "test"
    Xte = X[te]
    scale_te = d["meta_scale"][te]
    meta = pd.DataFrame({
        "series_id": d["meta_series_id"][te],
        "origin_date": d["meta_origin_date"][te],
        "calendar_regime": d["meta_calendar_regime"][te],
        "volatility_regime": d["meta_volatility_regime"][te],
        "scale": scale_te,
    })
    if MAX_WINDOWS:
        Xte, scale_te, meta = Xte[:MAX_WINDOWS], scale_te[:MAX_WINDOWS], meta.iloc[:MAX_WINDOWS]
    meta.to_csv(OUT_DIR / "test_meta.csv", index=False)
    step(f"  test windows: {len(Xte):,} | features: {features}")

    base = torch.from_numpy(X[tr].mean(axis=0)).to(device)
    rng = np.random.default_rng(0)
    pool = torch.from_numpy(X[tr][rng.choice(tr.sum(), POOL_SIZE, replace=False)])
    del X

    log_file = OUT_DIR / "run_log.csv"
    n_runs = len(MODELS) * len(SEEDS) * len(METHODS)
    run = 0
    for name in MODELS:
        for seed in SEEDS:
            mpath = MODEL_DIR / f"{name}_seed{seed}.pt"
            if not mpath.exists():
                print(f"WARNING: model not found, skipped: {mpath.name}")
                run += len(METHODS)
                continue
            ck = torch.load(mpath, map_location=device, weights_only=False)
            model = tm.build_model(name, Xte.shape[2]).to(device)
            model.load_state_dict(ck["state_dict"])
            model.eval()
            for p in model.parameters():
                p.requires_grad_(False)

            # sanity check: model reproduces saved test predictions
            with torch.no_grad():
                out = torch.cat([model(torch.from_numpy(Xte[i:i + 2048]).to(device)).cpu()
                                 for i in range(0, len(Xte), 2048)]).numpy()
            saved = np.load(PRED_DIR / f"{name}_seed{seed}_test.npz")["pred"][:len(Xte)]
            pred_diff = float(np.abs(out * scale_te[:, None] - saved).max())

            for method in METHODS:
                run += 1
                fout = OUT_DIR / f"{name}_seed{seed}_{method}.npz"
                if fout.exists():
                    step(f"Run {run}/{n_runs}: {name} seed {seed} {method} - already done, skipped")
                    continue
                step(f"Run {run}/{n_runs}: {name} seed {seed} {method} ...")
                t1 = time.time()
                feat, lag, comp = explain(method, model, name, Xte, base, pool, device)
                np.savez_compressed(fout, feat=feat, lag=lag, features=np.array(features))
                secs = time.time() - t1
                step(f"   done in {secs:.0f} s | pred check max diff {pred_diff:.4f}"
                     + (f" | IG completeness error {comp:.4f}" if method == "IG" else ""))
                row = pd.DataFrame([{"model": name, "seed": seed, "method": method,
                                     "n_windows": len(Xte), "seconds": round(secs, 1),
                                     "pred_check_max_diff": pred_diff,
                                     "ig_completeness_rel_error": comp if method == "IG" else np.nan}])
                row.to_csv(log_file, mode="a", header=not log_file.exists(), index=False)

    # ---------------- summary ----------------
    step("Writing summary...")
    lines = ["Mobility explanation summary - Paper_1", "=" * 60,
             f"Test windows explained: {len(Xte):,}",
             "Mean normalised |attribution| share per feature (%):", ""]
    rows = []
    for name in MODELS:
        for method in METHODS:
            shares = []
            for seed in SEEDS:
                fp = OUT_DIR / f"{name}_seed{seed}_{method}.npz"
                if fp.exists():
                    a = np.abs(np.load(fp)["feat"])
                    a = a / np.clip(a.sum(axis=1, keepdims=True), 1e-12, None)
                    shares.append(a.mean(axis=0) * 100)
            if shares:
                rows.append(pd.Series(np.mean(shares, axis=0), index=features,
                                      name=f"{name}-{method}"))
    if rows:
        lines.append(pd.DataFrame(rows).round(1).to_string())
    if log_file.exists():
        lines += ["", "Run log:", pd.read_csv(log_file).to_string(index=False)]
    text = "\n".join(lines)
    (OUT_DIR / "explanation_summary.txt").write_text(text, encoding="utf-8")
    print("\n" + text)
    print("\n" + "=" * 60)
    print(f"DONE in {(time.time() - t0) / 60:.1f} minutes.")
    print(f"Output folder: {OUT_DIR}")
    print("=" * 60)


if __name__ == "__main__":
    main()