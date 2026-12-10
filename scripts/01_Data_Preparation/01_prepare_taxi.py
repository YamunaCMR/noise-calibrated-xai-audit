r"""
01_prepare_taxi.py
Paper_1: Regime-Aware Explanation Stability
Step 1 (Mobility) - Prepare NYC TLC Yellow Taxi trip records, 2022-2024.

What it does
  1. Reads 36 monthly parquet files (only pickup time and pickup zone).
  2. Counts daily pickups per taxi zone (demand series).
  3. Keeps zones with pickups on every day and mean >= MIN_MEAN trips/day in TRAIN.
  4. Features: scaled trips + weekday/month cycles + weekend + New York holiday flag.
  5. Regimes (same definitions as Energy):
       calendar_regime   : holiday / weekend / weekday
       volatility_regime : low / medium / high (28-day CV, terciles from TRAIN only)
  6. Builds 28-day -> 7-day windows exactly as for M5 and Energy.

Split: train 2022-01-01..2023-09-30 | val 2023-10-01..2023-12-31 | test 2024-01-01..2024-12-31

Outputs (same format as m5_windows.npz / energy_windows.npz):
  Data\Processed\Mobility\taxi_windows.npz
  Data\Processed\Mobility\taxi_zone_daily.csv
  Data\Processed\Mobility\taxi_summary.txt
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
    print("ERROR: run  pip install holidays")
    sys.exit(1)

SCRIPT_DIR = Path(__file__).resolve().parent
PROJECT_ROOT = SCRIPT_DIR.parents[1]
RAW_DIR = PROJECT_ROOT / "Data" / "Mobility_NYC_Taxi"
OUT_DIR = PROJECT_ROOT / "Data" / "Processed" / "Mobility"

START, END = "2022-01-01", "2024-12-31"
TRAIN_END = pd.Timestamp("2023-09-30")
VAL_END = pd.Timestamp("2023-12-31")
LOOKBACK, HORIZON = 28, 7
MIN_MEAN = 50
FEATURES = ["trips_scaled", "wday_sin", "wday_cos", "month_sin", "month_cos",
            "is_weekend", "is_holiday"]


def step(msg):
    print(f"[{time.strftime('%H:%M:%S')}] {msg}", flush=True)


def main():
    t0 = time.time()
    print("=" * 60)
    print("Paper_1 - Step 1 (Mobility): Preparing NYC Yellow Taxi data")
    print(f"Project folder : {PROJECT_ROOT}")
    print("=" * 60)

    files = sorted(RAW_DIR.glob("yellow_tripdata_*.parquet"))
    if not files:
        print(f"ERROR: no parquet files found in {RAW_DIR}")
        sys.exit(1)
    OUT_DIR.mkdir(parents=True, exist_ok=True)

    step(f"Counting daily pickups per zone in {len(files)} monthly files...")
    parts = []
    total = 0
    for f in files:
        ym = f.stem.split("_")[-1]
        df = pd.read_parquet(f, columns=["tpep_pickup_datetime", "PULocationID"])
        day = df["tpep_pickup_datetime"].dt.floor("D")
        start = pd.Timestamp(ym + "-01")
        end = start + pd.offsets.MonthBegin(1)
        ok = (day >= start) & (day < end)       # drop records with wrong dates
        c = (pd.DataFrame({"date": day[ok], "zone": df.loc[ok, "PULocationID"]})
               .value_counts().rename("trips").reset_index())
        parts.append(c)
        total += int(ok.sum())
        step(f"  {f.name}: {int(ok.sum()):,} trips")
        del df

    daily = (pd.concat(parts)
               .pivot_table(index="date", columns="zone", values="trips", aggfunc="sum")
               .sort_index())
    daily = daily.reindex(pd.date_range(START, END, freq="D")).fillna(0)
    daily = daily.drop(columns=[z for z in [264, 265] if z in daily.columns])  # unknown zones
    train_days = daily.index <= TRAIN_END
    keep = daily.columns[(daily > 0).all() & (daily[train_days].mean() >= MIN_MEAN)]
    daily = daily[keep].astype("float32")
    daily.columns = [f"zone_{int(z)}" for z in daily.columns]
    daily.to_csv(OUT_DIR / "taxi_zone_daily.csv", index_label="date")
    step(f"  kept {daily.shape[1]} zones, {len(daily)} days")

    dates = daily.index
    nyh = holidays.country_holidays("US", subdiv="NY", years=[2022, 2023, 2024])
    is_hol = np.array([d.date() in nyh for d in dates], dtype=np.float32)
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

    out = OUT_DIR / "taxi_windows.npz"
    step(f"Saving {out.name} ...")
    np.savez_compressed(out, X=X, Y=Y, features=np.array(FEATURES),
                        **{f"meta_{c}": meta[c].astype(str).to_numpy().astype("U")
                           for c in meta.columns if c != "scale"},
                        meta_scale=meta["scale"].to_numpy(dtype=np.float32))

    te = meta["split"] == "test"
    lines = ["Mobility (NYC taxi) preparation summary - Paper_1", "=" * 50,
             f"Trips read       : {total:,}",
             f"Zones (series)   : {daily.shape[1]}",
             f"Days             : {n} ({dates.min().date()} to {dates.max().date()})",
             f"New York holidays in period: {int(is_hol.sum())}",
             f"Window shape X   : {X.shape}", "",
             "Windows per split:"]
    for s_ in ["train", "val", "test"]:
        lines.append(f"  {s_:<5}: {int((meta['split'] == s_).sum()):,}")
    lines += ["", "Test windows by calendar regime:",
              meta.loc[te, "calendar_regime"].value_counts().to_string(), "",
              "Test windows by volatility regime:",
              meta.loc[te, "volatility_regime"].value_counts().to_string(), "",
              f"Mean daily trips per zone: {float(daily.values.mean()):,.1f}"]
    text = "\n".join(lines)
    (OUT_DIR / "taxi_summary.txt").write_text(text, encoding="utf-8")
    print("\n" + text)
    print("\n" + "=" * 60)
    print(f"DONE in {time.time() - t0:.0f} seconds.")
    print(f"Output folder: {OUT_DIR}")
    print("=" * 60)


if __name__ == "__main__":
    main()