"""Data loading, cleaning, feature engineering and the chronological split."""
import numpy as np
import pandas as pd

FEATURES = [
    "ret_1", "ret_lag2", "ret_lag3", "ret_lag4", "ret_lag5",   # today's and lagged daily returns
    "open_gap", "hl_range", "oc_diff",                          # intraday shape of today's candle
    "ma5_ratio", "ma10_ratio", "ma20_ratio",                    # close relative to moving averages
    "vol_5", "vol_20",                                          # rolling volatility of returns
    "volchg_1", "vol_ratio_20",                                 # volume change / volume vs its 20-day average
]


def load_clean(path):
    df = pd.read_csv(path, parse_dates=["Date"])
    df = df.sort_values("Date").drop_duplicates("Date").reset_index(drop=True)
    cols = ["Open", "High", "Low", "Close", "Volume"]
    df[cols] = df[cols].apply(pd.to_numeric, errors="coerce")
    df.loc[df["Volume"] <= 0, "Volume"] = np.nan           # a zero volume day is invalid, not real
    df = df.dropna(subset=cols)
    df = df[(df[["Open", "High", "Low", "Close"]] > 0).all(axis=1)].reset_index(drop=True)
    return df


def make_features(df):
    """Row t uses only data up to and including the close of day t.
    Target at row t = Close of day t+1 (next trading day)."""
    c, v = df["Close"], df["Volume"]
    ret = c.pct_change()
    f = pd.DataFrame({"Date": df["Date"], "Close": c})
    f["ret_1"] = ret
    for k in range(2, 6):
        f[f"ret_lag{k}"] = ret.shift(k - 1)
    f["open_gap"] = df["Open"] / c.shift(1) - 1
    f["hl_range"] = (df["High"] - df["Low"]) / c
    f["oc_diff"] = (c - df["Open"]) / c
    for w in (5, 10, 20):
        f[f"ma{w}_ratio"] = c / c.rolling(w).mean() - 1
    f["vol_5"] = ret.rolling(5).std()
    f["vol_20"] = ret.rolling(20).std()
    f["volchg_1"] = np.log(v / v.shift(1))
    f["vol_ratio_20"] = v / v.rolling(20).mean() - 1
    f["target_close"] = c.shift(-1)                        # what we must predict
    f["target_logret"] = np.log(f["target_close"] / c)     # same thing as a log return (training target)
    f["prev_close"] = c                                    # baseline prediction & price anchor
    return f.dropna().reset_index(drop=True)


def chrono_split(f, test_start="2022-01-01", val_frac=0.10):
    """Train = before test_start. Test = test_start onward. Validation = last val_frac of TRAIN."""
    train = f[f["Date"] < test_start].reset_index(drop=True)
    test = f[f["Date"] >= test_start].reset_index(drop=True)
    n_val = int(len(train) * val_frac)
    return train, test, n_val
