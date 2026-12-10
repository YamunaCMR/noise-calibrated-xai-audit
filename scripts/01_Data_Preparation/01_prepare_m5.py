"""
01_prepare_m5.py
Paper_1: Regime-Aware Explanation Stability
Step 1 - Prepare the M5 (Walmart retail) dataset.

What it does
  1. Reads the three raw M5 CSV files.
  2. Aggregates item-level sales to store x department level
     (10 stores x 7 departments = 70 daily series). This keeps memory
     low enough for a 16 GB laptop and a 4 GB GPU.
  3. Adds calendar, event, SNAP and price features.
  4. Adds lag / rolling features (leakage-free for a 7-day horizon).
  5. Labels each day with regimes:
       - calendar_regime   : event / snap / normal
       - volatility_regime : low / medium / high (thresholds from TRAIN only)
       - split             : train / val / test (chronological)
  6. Saves the result plus a short summary report.

Folder layout expected (relative to the Paper_1 folder):
  Scripts\01_Data_Preparation\01_prepare_m5.py      <- this file
  Data\Retail_M5\calendar.csv
  Data\Retail_M5\sell_prices.csv
  Data\Retail_M5\sales_train_evaluation.csv

Output:
  Data\Processed\Retail_M5\m5_store_dept_daily.csv
  Data\Processed\Retail_M5\m5_summary.txt
"""

import sys
import time
from pathlib import Path

try:
    import numpy as np
    import pandas as pd
except ImportError:
    print("ERROR: pandas or numpy is not installed.")
    print("Run this command first:   pip install pandas numpy")
    sys.exit(1)

# ----------------------------------------------------------------------
# Paths
# ----------------------------------------------------------------------
SCRIPT_DIR = Path(__file__).resolve().parent
PROJECT_ROOT = SCRIPT_DIR.parents[1]          # the Paper_1 folder
RAW_DIR = PROJECT_ROOT / "Data" / "Retail_M5"
OUT_DIR = PROJECT_ROOT / "Data" / "Processed" / "Retail_M5"

FILES = ["calendar.csv", "sell_prices.csv", "sales_train_evaluation.csv"]

# ----------------------------------------------------------------------
# Settings
# ----------------------------------------------------------------------
TRAIN_END = pd.Timestamp("2014-12-31")   # train: 2011-01-29 .. 2014-12-31
VAL_END = pd.Timestamp("2015-06-30")     # val:   2015-01-01 .. 2015-06-30
                                         # test:  2015-07-01 .. 2016-05-22
HORIZON = 7      # features only use sales at least HORIZON days old
LAGS = [7, 14, 28]
ROLL_WINDOWS = [7, 28]


def step(msg):
    print(f"[{time.strftime('%H:%M:%S')}] {msg}", flush=True)


def check_inputs():
    missing = [f for f in FILES if not (RAW_DIR / f).exists()]
    if missing:
        print("\nERROR: these files were not found in:")
        print(f"   {RAW_DIR}")
        for f in missing:
            print(f"   - {f}")
        print("\nDownload them from Kaggle (M5 Forecasting - Accuracy) and")
        print("put them in the folder above, then run this script again.")
        sys.exit(1)


def load_sales():
    step("Reading sales_train_evaluation.csv (largest file, please wait)...")
    path = RAW_DIR / "sales_train_evaluation.csv"
    header = pd.read_csv(path, nrows=0).columns
    d_cols = [c for c in header if c.startswith("d_")]
    dtypes = {c: "int32" for c in d_cols}
    sales = pd.read_csv(path, usecols=["store_id", "dept_id"] + d_cols,
                        dtype=dtypes)
    step(f"  {len(sales):,} item rows x {len(d_cols):,} days loaded")

    step("Aggregating to store x department level...")
    agg = sales.groupby(["store_id", "dept_id"], as_index=False)[d_cols].sum()
    del sales
    long = agg.melt(id_vars=["store_id", "dept_id"], var_name="d",
                    value_name="sales")
    long["sales"] = long["sales"].astype("float32")
    step(f"  {agg.shape[0]} series, {len(long):,} daily rows")
    return long


def load_calendar():
    step("Reading calendar.csv...")
    cal = pd.read_csv(RAW_DIR / "calendar.csv", parse_dates=["date"])
    keep = ["date", "wm_yr_wk", "d", "wday", "month", "year",
            "event_name_1", "event_type_1", "snap_CA", "snap_TX", "snap_WI"]
    return cal[keep]


def load_prices():
    step("Reading sell_prices.csv...")
    prices = pd.read_csv(RAW_DIR / "sell_prices.csv",
                         dtype={"sell_price": "float32"})
    prices["dept_id"] = prices["item_id"].str.rsplit("_", n=1).str[0]
    step("  Averaging prices per store x department x week...")
    p = (prices.groupby(["store_id", "dept_id", "wm_yr_wk"], as_index=False)
               .agg(avg_price=("sell_price", "mean"),
                    n_items_priced=("sell_price", "size")))
    del prices
    return p


def add_features(df):
    step("Adding calendar, event and SNAP features...")
    df["state_id"] = df["store_id"].str[:2]
    df["series_id"] = df["store_id"] + "_" + df["dept_id"]
    df["is_event"] = df["event_name_1"].notna().astype("int8")
    df["event_type_1"] = df["event_type_1"].fillna("None")
    df["snap"] = np.select(
        [df["state_id"] == "CA", df["state_id"] == "TX", df["state_id"] == "WI"],
        [df["snap_CA"], df["snap_TX"], df["snap_WI"]], default=0
    ).astype("int8")
    # Walmart stores are closed on Christmas (sales = 0) - flag it
    df["is_closed"] = ((df["date"].dt.month == 12) &
                       (df["date"].dt.day == 25)).astype("int8")
    df = df.drop(columns=["snap_CA", "snap_TX", "snap_WI"])

    df = df.sort_values(["series_id", "date"]).reset_index(drop=True)
    g = df.groupby("series_id", sort=False)

    step("Adding price features...")
    df["avg_price"] = g["avg_price"].transform(lambda s: s.ffill().bfill())
    train_mask = df["date"] <= TRAIN_END
    base_price = (df[train_mask].groupby("series_id")["avg_price"].mean())
    df["price_index"] = (df["avg_price"] /
                         df["series_id"].map(base_price)).astype("float32")
    df["price_change_wk"] = g["avg_price"].pct_change(7).fillna(0) \
                                          .astype("float32")

    step(f"Adding lag and rolling features (horizon = {HORIZON} days)...")
    for lag in LAGS:
        df[f"lag_{lag}"] = g["sales"].shift(lag)
    shifted = g["sales"].shift(HORIZON)
    df["_shifted"] = shifted
    g2 = df.groupby("series_id", sort=False)["_shifted"]
    for w in ROLL_WINDOWS:
        df[f"roll_mean_{w}"] = g2.transform(
            lambda s: s.rolling(w, min_periods=w).mean())
    df["roll_std_28"] = g2.transform(
        lambda s: s.rolling(28, min_periods=28).std())
    df = df.drop(columns=["_shifted"])
    return df


def add_regimes(df):
    step("Labelling regimes...")
    # 1. Split
    df["split"] = np.where(df["date"] <= TRAIN_END, "train",
                  np.where(df["date"] <= VAL_END, "val", "test"))

    # 2. Calendar regime
    df["calendar_regime"] = np.where(df["is_event"] == 1, "event",
                            np.where(df["snap"] == 1, "snap", "normal"))

    # 3. Volatility regime: rolling coefficient of variation,
    #    tercile thresholds computed per series on TRAIN only (no leakage)
    df["roll_cv_28"] = (df["roll_std_28"] /
                        df["roll_mean_28"].replace(0, np.nan)).astype("float32")
    train = df[df["split"] == "train"]
    q = train.groupby("series_id")["roll_cv_28"].quantile([1/3, 2/3]).unstack()
    lo = df["series_id"].map(q[1/3])
    hi = df["series_id"].map(q[2/3])
    df["volatility_regime"] = np.where(df["roll_cv_28"] <= lo, "low",
                              np.where(df["roll_cv_28"] <= hi, "medium",
                                       "high"))
    df.loc[df["roll_cv_28"].isna(), "volatility_regime"] = "unknown"
    return df


def write_summary(df, path):
    lines = []
    lines.append("M5 preparation summary - Paper_1")
    lines.append("=" * 50)
    lines.append(f"Rows             : {len(df):,}")
    lines.append(f"Series           : {df['series_id'].nunique()}")
    lines.append(f"Date range       : {df['date'].min().date()} to "
                 f"{df['date'].max().date()}")
    lines.append(f"Columns          : {len(df.columns)}")
    lines.append("")
    lines.append("Rows per split:")
    for k, v in df["split"].value_counts().reindex(
            ["train", "val", "test"]).items():
        lines.append(f"  {k:<6}: {v:,}")
    lines.append("")
    lines.append("Calendar regime share (%):")
    for k, v in (df["calendar_regime"].value_counts(normalize=True) * 100).items():
        lines.append(f"  {k:<7}: {v:5.1f}")
    lines.append("")
    lines.append("Volatility regime share by split (%):")
    tab = pd.crosstab(df["split"], df["volatility_regime"],
                      normalize="index") * 100
    lines.append(tab.round(1).to_string())
    lines.append("")
    lines.append("Mean daily sales by split:")
    lines.append(df.groupby("split")["sales"].mean().round(1).to_string())
    text = "\n".join(lines)
    path.write_text(text, encoding="utf-8")
    return text


def main():
    t0 = time.time()
    print("=" * 60)
    print("Paper_1 - Step 1: Preparing M5 data")
    print(f"Project folder : {PROJECT_ROOT}")
    print("=" * 60)

    check_inputs()
    OUT_DIR.mkdir(parents=True, exist_ok=True)

    sales = load_sales()
    cal = load_calendar()
    df = sales.merge(cal, on="d", how="left")
    del sales

    prices = load_prices()
    df = df.merge(prices, on=["store_id", "dept_id", "wm_yr_wk"], how="left")
    del prices

    df = add_features(df)
    df = add_regimes(df)

    before = len(df)
    df = df.dropna(subset=[f"lag_{l}" for l in LAGS] +
                          [f"roll_mean_{w}" for w in ROLL_WINDOWS] +
                          ["roll_std_28"]).reset_index(drop=True)
    step(f"Dropped {before - len(df):,} warm-up rows (not enough history)")

    cols = (["series_id", "store_id", "dept_id", "state_id", "date", "d",
             "sales", "split", "calendar_regime", "volatility_regime",
             "wday", "month", "year", "is_event", "event_type_1",
             "event_name_1", "snap", "is_closed",
             "avg_price", "price_index", "price_change_wk", "n_items_priced"]
            + [f"lag_{l}" for l in LAGS]
            + [f"roll_mean_{w}" for w in ROLL_WINDOWS]
            + ["roll_std_28", "roll_cv_28"])
    df = df[cols]

    out_csv = OUT_DIR / "m5_store_dept_daily.csv"
    step(f"Saving {out_csv.name} ...")
    df.to_csv(out_csv, index=False)

    summary = write_summary(df, OUT_DIR / "m5_summary.txt")
    print("\n" + summary)
    print("\n" + "=" * 60)
    print(f"DONE in {time.time() - t0:.0f} seconds.")
    print(f"Output folder: {OUT_DIR}")
    print("=" * 60)


if __name__ == "__main__":
    main()