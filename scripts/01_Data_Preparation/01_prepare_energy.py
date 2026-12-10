r"""
01_prepare_energy.py
Paper_1: Regime-Aware Explanation Stability
Step 1 (Energy) - Prepare ElectricityLoadDiagrams 2011-2014 (UCI, Portugal).

What it does
  1. Reads LD2011_2014.txt (15-minute kW readings, 370 clients).
  2. Converts to daily energy (kWh) and keeps 2012-01-01 .. 2014-12-31.
  3. Keeps clients with positive consumption on every day of that period.
  4. Features: scaled load + weekday/month cycles + weekend + Portuguese holiday flag.
  5. Regimes (same definitions as M5 where possible):
       calendar_regime   : holiday / weekend / weekday
       volatility_regime : low / medium / high (28-day CV, terciles from TRAIN only)
  6. Builds 28-day -> 7-day windows exactly as in the M5 training step
     (a window belongs to a split only if all 7 target days are in that split).

Split: train 2012-01-01..2013-09-30 | val 2013-10-01..2013-12-31 | test 2014-01-01..2014-12-31

Output (same format as m5_windows.npz):
  Data\Processed\Energy\energy_windows.npz
  Data\Processed\Energy\energy_summary.txt
"""

import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
from numpy.lib.stride_tricks import sliding_window_view

try:
    import holidays
except ImportError:
    print("ERROR: the 'holidays' package is not installed. Run:  pip install holidays")
    sys.exit(1)

SCRIPT_DIR = Path(__file__).resolve().parent
PROJECT_ROOT = SCRIPT_DIR.parents[1]
RAW_FILE = PROJECT_ROOT / "Data" / "Energy_ElectricityLoadDiagrams" / "LD2011_2014.txt"
OUT_DIR = PROJECT_ROOT / "Data" / "Processed" / "Energy"

START, END = "2012-01-01", "2014-12-31"
TRAIN_END = pd.Timestamp("2013-09-30")
VAL_END = pd.Timestamp("2013-12-31")
LOOKBACK, HORIZON = 28, 7
FEATURES = ["load_scaled", "wday_sin", "wday_cos", "month_sin", "month_cos",
            "is_weekend", "is_holiday"]


def step(msg):
    print(f"[{time.strftime('%H:%M:%S')}] {msg}", flush=True)


def main():
    t0 = time.time()
    print("=" * 60)
    print("Paper_1 - Step 1 (Energy): Preparing ElectricityLoadDiagrams")
    print(f"Project folder : {PROJECT_ROOT}")
    print("=" * 60)
    if not RAW_FILE.exists():
        print(f"ERROR: file not found: {RAW_FILE}")
        sys.exit(1)
    OUT_DIR.mkdir(parents=True, exist_ok=True)

    step("Reading LD2011_2014.txt (700 MB, about 1-3 minutes)...")
    df = pd.read_csv(RAW_FILE, sep=";", decimal=",", index_col=0, parse_dates=True)
    df = df.astype("float32")
    step(f"  {df.shape[0]:,} readings x {df.shape[1]} clients")

    step("Converting 15-minute kW to daily kWh...")
    df.index = df.index - pd.Timedelta(minutes=15)   # reading at 00:00 belongs to previous day
    daily = df.resample("D").sum() / 4.0
    del df
    daily = daily.loc[START:END]
    keep = daily.columns[(daily > 0).all()]
    daily = daily[keep]
    step(f"  kept {len(keep)} clients with complete data, {len(daily)} days")

    dates = daily.index
    pt = holidays.Portugal(years=[2012, 2013, 2014])
    is_hol = np.array([d.date() in pt for d in dates], dtype=np.float32)
    wday = dates.dayofweek.to_numpy()
    month = dates.month.to_numpy()
    is_we = (wday >= 5).astype(np.float32)
    split = np.where(dates <= TRAIN_END, "train", np.where(dates <= VAL_END, "val", "test"))
    cal = np.where(is_hol == 1, "holiday", np.where(is_we == 1, "weekend", "weekday"))
    common = np.stack([np.sin(2 * np.pi * wday / 7), np.cos(2 * np.pi * wday / 7),
                       np.sin(2 * np.pi * month / 12), np.cos(2 * np.pi * month / 12),
                       is_we, is_hol], axis=1).astype(np.float32)
    train_mask = split == "train"

    n = len(dates)
    origins = np.arange(LOOKBACK, n - HORIZON + 1)
    origins = origins[split[origins] == split[origins + HORIZON - 1]]

    step(f"Building windows ({LOOKBACK} days in -> {HORIZON} days out)...")
    X_list, Y_list, meta = [], [], []
    for sid in daily.columns:
        y = daily[sid].to_numpy(dtype=np.float32)
        scale = float(y[train_mask].mean())
        ys = (y / scale).astype(np.float32)
        feat = np.concatenate([ys[:, None], common], axis=1)

        s = pd.Series(y).shift(HORIZON)
        cv = (s.rolling(28).std() / s.rolling(28).mean()).to_numpy()
        lo, hi = np.nanquantile(cv[train_mask], [1 / 3, 2 / 3])
        vol = np.where(np.isnan(cv), "unknown",
                       np.where(cv <= lo, "low", np.where(cv <= hi, "medium", "high")))

        Xw = sliding_window_view(feat, (LOOKBACK, feat.shape[1]))[:, 0]
        Yw = sliding_window_view(ys, HORIZON)
        X_list.append(Xw[origins - LOOKBACK])
        Y_list.append(Yw[origins])
        meta.append(pd.DataFrame({
            "series_id": sid,
            "origin_date": dates[origins].strftime("%Y-%m-%d"),
            "split": split[origins],
            "calendar_regime": cal[origins],
            "volatility_regime": vol[origins],
            "scale": scale,
        }))

    X = np.concatenate(X_list).astype(np.float32)
    Y = np.concatenate(Y_list).astype(np.float32)
    meta = pd.concat(meta, ignore_index=True)

    out = OUT_DIR / "energy_windows.npz"
    step(f"Saving {out.name} ...")
    np.savez_compressed(out, X=X, Y=Y, features=np.array(FEATURES),
                        **{f"meta_{c}": meta[c].astype(str).to_numpy().astype("U")
                           for c in meta.columns if c != "scale"},
                        meta_scale=meta["scale"].to_numpy(dtype=np.float32))

    te = meta["split"] == "test"
    lines = ["Energy preparation summary - Paper_1", "=" * 50,
             f"Clients (series) : {len(keep)}",
             f"Days             : {n} ({dates.min().date()} to {dates.max().date()})",
             f"Portuguese holidays in period: {int(is_hol.sum())}",
             f"Window shape X   : {X.shape}", "",
             "Windows per split:"]
    for s_ in ["train", "val", "test"]:
        lines.append(f"  {s_:<5}: {int((meta['split'] == s_).sum()):,}")
    lines += ["", "Test windows by calendar regime:",
              meta.loc[te, "calendar_regime"].value_counts().to_string(), "",
              "Test windows by volatility regime:",
              meta.loc[te, "volatility_regime"].value_counts().to_string(), "",
              f"Mean daily kWh per client: {float(daily.values.mean()):,.1f}"]
    text = "\n".join(lines)
    (OUT_DIR / "energy_summary.txt").write_text(text, encoding="utf-8")
    print("\n" + text)
    print("\n" + "=" * 60)
    print(f"DONE in {time.time() - t0:.0f} seconds.")
    print(f"Output folder: {OUT_DIR}")
    print("=" * 60)


if __name__ == "__main__":
    main()