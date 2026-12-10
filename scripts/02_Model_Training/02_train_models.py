r"""
02_train_models.py
Paper_1: Regime-Aware Explanation Stability
Step 2 - Train deep forecasting models on the prepared M5 data.

What it does
  1. Reads Data\Processed\Retail_M5\m5_store_dept_daily.csv (from step 1).
  2. Builds sliding windows: 28 past days -> next 7 days, for all 70 series.
     A window belongs to a split only if ALL its 7 target days are inside
     that split (no leakage across train / val / test).
  3. Trains 3 global deep models, each with 3 random seeds:
       - LSTM
       - TCN (temporal convolutional network)
       - Transformer encoder
     Several seeds let later steps separate regime-driven explanation
     instability from seed-to-seed noise.
  4. Evaluates on the test period overall and per regime
     (calendar regime and volatility regime), plus a seasonal-naive baseline.
  5. Saves models, metrics, test predictions and the exact windows used,
     so the XAI step (03) can explain the very same inputs.

Folder layout expected (relative to the Paper_1 folder):
  Scripts\02_Model_Training\02_train_models.py           <- this file
  Data\Processed\Retail_M5\m5_store_dept_daily.csv       <- from step 1

Outputs:
  Data\Processed\Retail_M5\m5_windows.npz
  Results\M5\Models\<model>_seed<k>.pt
  Results\M5\Predictions\<model>_seed<k>_test.npz
  Results\M5\Metrics\metrics_all_runs.csv
  Results\M5\Metrics\metrics_by_regime.csv
  Results\M5\Metrics\training_summary.txt
"""

import os
import sys
import time
from pathlib import Path

try:
    import numpy as np
    import pandas as pd
except ImportError:
    print("ERROR: pandas or numpy is not installed. Run:  pip install pandas numpy")
    sys.exit(1)

try:
    import torch
    import torch.nn as nn
except ImportError:
    print("ERROR: PyTorch is not installed.")
    print("For your NVIDIA GPU, run this command (large download, ~2.5 GB):")
    print("   pip install torch --index-url https://download.pytorch.org/whl/cu126")
    sys.exit(1)

# ----------------------------------------------------------------------
# Paths
# ----------------------------------------------------------------------
SCRIPT_DIR = Path(__file__).resolve().parent
PROJECT_ROOT = SCRIPT_DIR.parents[1]
DATA_FILE = PROJECT_ROOT / "Data" / "Processed" / "Retail_M5" / "m5_store_dept_daily.csv"
WINDOWS_FILE = PROJECT_ROOT / "Data" / "Processed" / "Retail_M5" / "m5_windows.npz"
RES_DIR = PROJECT_ROOT / "Results" / "M5"
MODEL_DIR = RES_DIR / "Models"
PRED_DIR = RES_DIR / "Predictions"
METRIC_DIR = RES_DIR / "Metrics"

# ----------------------------------------------------------------------
# Settings
# ----------------------------------------------------------------------
LOOKBACK = 28
HORIZON = 7
SEEDS = [42, 43, 44]
MODELS = ["LSTM", "TCN", "Transformer"]
HIDDEN = 64
BATCH = 256
LR = 1e-3
MAX_EPOCHS = 40
PATIENCE = 6

# Quick test mode (set environment variable QUICK=1) - only for checking the code
if os.environ.get("QUICK") == "1":
    SEEDS = [42]
    MAX_EPOCHS = 2

FEATURES = ["sales_scaled", "wday_sin", "wday_cos", "month_sin", "month_cos",
            "is_event", "snap", "is_closed", "price_index"]


def step(msg):
    print(f"[{time.strftime('%H:%M:%S')}] {msg}", flush=True)


# ----------------------------------------------------------------------
# Data
# ----------------------------------------------------------------------
def load_and_window():
    if not DATA_FILE.exists():
        print("ERROR: prepared data not found:")
        print(f"   {DATA_FILE}")
        print("Run step 1 (01_prepare_m5.py) first.")
        sys.exit(1)

    step("Reading prepared M5 data...")
    df = pd.read_csv(DATA_FILE, parse_dates=["date"])
    df = df.sort_values(["series_id", "date"]).reset_index(drop=True)

    # per-series scale = mean sales in TRAIN period (no leakage)
    scale = df[df["split"] == "train"].groupby("series_id")["sales"].mean()
    df["scale"] = df["series_id"].map(scale).astype("float32")
    df["sales_scaled"] = (df["sales"] / df["scale"]).astype("float32")
    df["wday_sin"] = np.sin(2 * np.pi * df["wday"] / 7)
    df["wday_cos"] = np.cos(2 * np.pi * df["wday"] / 7)
    df["month_sin"] = np.sin(2 * np.pi * df["month"] / 12)
    df["month_cos"] = np.cos(2 * np.pi * df["month"] / 12)
    df["price_index"] = df["price_index"].fillna(1.0)

    step(f"Building windows ({LOOKBACK} days in -> {HORIZON} days out)...")
    X_list, Y_list, meta = [], [], []
    for sid, g in df.groupby("series_id", sort=True):
        feat = g[FEATURES].to_numpy(dtype=np.float32)
        y = g["sales_scaled"].to_numpy(dtype=np.float32)
        split = g["split"].to_numpy()
        n = len(g)
        origins = np.arange(LOOKBACK, n - HORIZON + 1)
        same = split[origins] == split[origins + HORIZON - 1]
        origins = origins[same]
        Xw = np.lib.stride_tricks.sliding_window_view(feat, (LOOKBACK, feat.shape[1]))[:, 0]
        Yw = np.lib.stride_tricks.sliding_window_view(y, HORIZON)
        X_list.append(Xw[origins - LOOKBACK])
        Y_list.append(Yw[origins])
        meta.append(pd.DataFrame({
            "series_id": sid,
            "origin_date": g["date"].to_numpy()[origins],
            "split": split[origins],
            "calendar_regime": g["calendar_regime"].to_numpy()[origins],
            "volatility_regime": g["volatility_regime"].to_numpy()[origins],
            "scale": g["scale"].to_numpy()[origins],
        }))
    X = np.concatenate(X_list).astype(np.float32)
    Y = np.concatenate(Y_list).astype(np.float32)
    meta = pd.concat(meta, ignore_index=True)

    for s in ["train", "val", "test"]:
        step(f"  {s:<5}: {int((meta['split'] == s).sum()):,} windows")

    WINDOWS_FILE.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(WINDOWS_FILE, X=X, Y=Y, features=np.array(FEATURES),
                        **{f"meta_{c}": meta[c].astype(str).to_numpy()
                           for c in meta.columns if c != "scale"},
                        meta_scale=meta["scale"].to_numpy(dtype=np.float32))
    step(f"  Windows saved to {WINDOWS_FILE.name}")
    return X, Y, meta


# ----------------------------------------------------------------------
# Models
# ----------------------------------------------------------------------
class LSTMModel(nn.Module):
    def __init__(self, n_feat):
        super().__init__()
        self.lstm = nn.LSTM(n_feat, HIDDEN, num_layers=2, dropout=0.1,
                            batch_first=True)
        self.head = nn.Linear(HIDDEN, HORIZON)

    def forward(self, x):
        out, _ = self.lstm(x)
        return self.head(out[:, -1])


class TCNBlock(nn.Module):
    def __init__(self, ch, dilation):
        super().__init__()
        self.pad = 2 * dilation
        self.conv1 = nn.Conv1d(ch, ch, 3, dilation=dilation)
        self.conv2 = nn.Conv1d(ch, ch, 3, dilation=dilation)
        self.act = nn.ReLU()
        self.drop = nn.Dropout(0.1)

    def forward(self, x):
        h = nn.functional.pad(x, (self.pad, 0))
        h = self.drop(self.act(self.conv1(h)))
        h = nn.functional.pad(h, (self.pad, 0))
        h = self.drop(self.act(self.conv2(h)))
        return self.act(x + h)


class TCNModel(nn.Module):
    def __init__(self, n_feat):
        super().__init__()
        self.inp = nn.Conv1d(n_feat, HIDDEN, 1)
        self.blocks = nn.Sequential(*[TCNBlock(HIDDEN, d) for d in [1, 2, 4, 8]])
        self.head = nn.Linear(HIDDEN, HORIZON)

    def forward(self, x):
        h = self.blocks(self.inp(x.transpose(1, 2)))
        return self.head(h[:, :, -1])


class TransformerModel(nn.Module):
    def __init__(self, n_feat):
        super().__init__()
        self.inp = nn.Linear(n_feat, HIDDEN)
        self.pos = nn.Parameter(torch.randn(1, LOOKBACK, HIDDEN) * 0.02)
        layer = nn.TransformerEncoderLayer(HIDDEN, nhead=4, dim_feedforward=128,
                                           dropout=0.1, batch_first=True)
        self.enc = nn.TransformerEncoder(layer, num_layers=2,
                                         enable_nested_tensor=False)
        self.head = nn.Linear(HIDDEN, HORIZON)

    def forward(self, x):
        h = self.enc(self.inp(x) + self.pos)
        return self.head(h[:, -1])


def build_model(name, n_feat):
    return {"LSTM": LSTMModel, "TCN": TCNModel,
            "Transformer": TransformerModel}[name](n_feat)


# ----------------------------------------------------------------------
# Training / evaluation
# ----------------------------------------------------------------------
def set_seed(seed):
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.benchmark = False


@torch.no_grad()
def predict(model, X, device):
    model.eval()
    out = []
    for i in range(0, len(X), 2048):
        out.append(model(X[i:i + 2048].to(device)).cpu())
    return torch.cat(out).numpy()


def train_one(name, seed, Xtr, Ytr, Xva, Yva, device):
    set_seed(seed)
    model = build_model(name, Xtr.shape[2]).to(device)
    opt = torch.optim.Adam(model.parameters(), lr=LR)
    loss_fn = nn.MSELoss()
    Xtr_d, Ytr_d = Xtr.to(device), Ytr.to(device)
    best, best_state, bad = float("inf"), None, 0
    g = torch.Generator().manual_seed(seed)

    for epoch in range(1, MAX_EPOCHS + 1):
        model.train()
        perm = torch.randperm(len(Xtr_d), generator=g).to(device)
        total = 0.0
        for i in range(0, len(perm), BATCH):
            idx = perm[i:i + BATCH]
            opt.zero_grad()
            loss = loss_fn(model(Xtr_d[idx]), Ytr_d[idx])
            loss.backward()
            nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step()
            total += loss.item() * len(idx)
        tr_loss = total / len(perm)
        va_loss = float(((predict(model, Xva, device) - Yva.numpy()) ** 2).mean())
        flag = ""
        if va_loss < best - 1e-5:
            best, bad, flag = va_loss, 0, " *"
            best_state = {k: v.detach().cpu().clone()
                          for k, v in model.state_dict().items()}
        else:
            bad += 1
        print(f"      epoch {epoch:2d}  train {tr_loss:.4f}  val {va_loss:.4f}{flag}",
              flush=True)
        if bad >= PATIENCE:
            break

    model.load_state_dict(best_state)
    return model, epoch, best


def metrics(pred, true):
    err = pred - true
    return {"MAE": float(np.abs(err).mean()),
            "RMSE": float(np.sqrt((err ** 2).mean())),
            "WAPE": float(np.abs(err).sum() / np.abs(true).sum() * 100)}


def regime_metrics(pred, true, meta_test, model, seed):
    rows = []
    for col in ["calendar_regime", "volatility_regime"]:
        for reg in sorted(meta_test[col].unique()):
            m = (meta_test[col] == reg).to_numpy()
            r = metrics(pred[m], true[m])
            rows.append({"model": model, "seed": seed, "regime_type": col,
                         "regime": reg, "n_windows": int(m.sum()), **r})
    return rows


# ----------------------------------------------------------------------
def main():
    t0 = time.time()
    print("=" * 60)
    print("Paper_1 - Step 2: Training deep forecasting models on M5")
    print(f"Project folder : {PROJECT_ROOT}")
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    if device.type == "cuda":
        print(f"Device         : GPU ({torch.cuda.get_device_name(0)})")
    else:
        print("Device         : CPU (no GPU found - this will be slower)")
    print("=" * 60)

    for d in [MODEL_DIR, PRED_DIR, METRIC_DIR]:
        d.mkdir(parents=True, exist_ok=True)

    X, Y, meta = load_and_window()
    masks = {s: (meta["split"] == s).to_numpy() for s in ["train", "val", "test"]}
    Xtr, Ytr = torch.from_numpy(X[masks["train"]]), torch.from_numpy(Y[masks["train"]])
    Xva, Yva = torch.from_numpy(X[masks["val"]]), torch.from_numpy(Y[masks["val"]])
    Xte = torch.from_numpy(X[masks["test"]])
    meta_te = meta[masks["test"]].reset_index(drop=True)
    scale_te = meta_te["scale"].to_numpy()[:, None]
    true_te = Y[masks["test"]] * scale_te          # back to real sales units

    all_rows, reg_rows = [], []

    # Seasonal-naive baseline: same weekday last week
    naive = X[masks["test"]][:, LOOKBACK - 7:, 0] * scale_te
    all_rows.append({"model": "SeasonalNaive", "seed": "-", "epochs": 0,
                     "best_val_mse": np.nan, **metrics(naive, true_te)})
    reg_rows += regime_metrics(naive, true_te, meta_te, "SeasonalNaive", "-")
    step(f"Seasonal-naive baseline: test WAPE = {all_rows[-1]['WAPE']:.2f}%")

    n_runs = len(MODELS) * len(SEEDS)
    run = 0
    for name in MODELS:
        for seed in SEEDS:
            run += 1
            step(f"Run {run}/{n_runs}: {name}, seed {seed}")
            model, epochs, best_val = train_one(name, seed, Xtr, Ytr, Xva, Yva, device)
            pred_te = predict(model, Xte, device) * scale_te
            r = metrics(pred_te, true_te)
            step(f"   test MAE {r['MAE']:.1f} | RMSE {r['RMSE']:.1f} | WAPE {r['WAPE']:.2f}%")
            all_rows.append({"model": name, "seed": seed, "epochs": epochs,
                             "best_val_mse": best_val, **r})
            reg_rows += regime_metrics(pred_te, true_te, meta_te, name, seed)
            torch.save({"state_dict": model.state_dict(), "model": name,
                        "seed": seed, "features": FEATURES,
                        "lookback": LOOKBACK, "horizon": HORIZON,
                        "hidden": HIDDEN}, MODEL_DIR / f"{name}_seed{seed}.pt")
            np.savez_compressed(PRED_DIR / f"{name}_seed{seed}_test.npz",
                                pred=pred_te.astype(np.float32),
                                true=true_te.astype(np.float32))

    runs = pd.DataFrame(all_rows)
    regs = pd.DataFrame(reg_rows)
    runs.to_csv(METRIC_DIR / "metrics_all_runs.csv", index=False)
    regs.to_csv(METRIC_DIR / "metrics_by_regime.csv", index=False)

    # ---------------- summary ----------------
    lines = ["M5 training summary - Paper_1", "=" * 60,
             f"Windows: train {masks['train'].sum():,} | val {masks['val'].sum():,}"
             f" | test {masks['test'].sum():,}",
             f"Lookback {LOOKBACK} days, horizon {HORIZON} days, seeds {SEEDS}", "",
             "Test accuracy (mean +/- std over seeds):"]
    summ = runs.groupby("model", sort=False)[["MAE", "RMSE", "WAPE"]].agg(["mean", "std"])
    for model, row in summ.iterrows():
        sd = lambda k: 0.0 if pd.isna(row[(k, 'std')]) else row[(k, 'std')]
        lines.append(f"  {model:<14} MAE {row[('MAE','mean')]:7.1f} +/- {sd('MAE'):5.1f}"
                     f"   WAPE {row[('WAPE','mean')]:6.2f}% +/- {sd('WAPE'):4.2f}")
    lines.append("")
    lines.append("Test WAPE (%) by regime (mean over seeds):")
    piv = (regs.groupby(["regime_type", "regime", "model"], sort=False)["WAPE"]
               .mean().unstack("model"))
    piv = piv[[m for m in ["SeasonalNaive"] + MODELS if m in piv.columns]]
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


# === MODERN MODELS (added by 02_run_modern_models.py) ===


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
