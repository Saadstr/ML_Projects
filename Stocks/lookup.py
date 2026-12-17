"""Look up the predictions for one past date.

    python lookup.py 2023-03-15      # one date
    python lookup.py                 # asks for a date (type 'q' to quit)

Reads results/predictions.csv and results/metrics.csv, so run `python main.py` first.
The date is the day being PREDICTED: each model used data up to the previous trading day's close.
"""
import sys
from pathlib import Path

import pandas as pd

RES = Path(__file__).parent / "results"
MODELS = [("baseline", "Baseline"), ("random_forest", "Random Forest"), ("xgboost", "XGBoost"), ("lstm", "LSTM")]


def show(pred, metrics, text):
    try:
        d = pd.to_datetime(text).strftime("%Y-%m-%d")
    except Exception:
        print(f"'{text}' is not a valid date (use YYYY-MM-DD)."); return
    first, last = pred["date"].iloc[0], pred["date"].iloc[-1]
    row = pred[pred["date"] == d]
    if row.empty:
        if d < first:
            print(f"{d} is in the TRAINING period (before {first}). Models saw that data while learning, "
                  f"so predictions there would not be a fair test. Pick a date from {first} to {last}.")
        elif d > last:
            print(f"{d} is after the data ends. Pick a date from {first} to {last}.")
        else:
            near = pred.loc[(pd.to_datetime(pred["date"]) - pd.to_datetime(d)).abs().idxmin(), "date"]
            print(f"{d} was not a trading day (weekend/holiday). Nearest trading day: {near}.")
        return
    r = row.iloc[0]
    print(f"\nDate: {d}    Actual close: ${r['actual_close']:.2f}\n")
    print(f"{'Model':<14}{'Predicted':>11}{'Error':>9}   $0.50   0.5% rule")
    for k, name in MODELS:
        print(f"{name:<14}{'$%.2f' % r[k + '_prediction']:>10}{'$%.2f' % r[k + '_error']:>9}   "
              f"{'PASS' if r[k + '_pass'] else 'FAIL':<7}{'PASS' if r[k + '_pass_rel'] else 'FAIL'}")
    print(f"\nOverall test-period metrics ({first} to {last}, {len(pred)} days):")
    print(f"{'Model':<14}{'MAE':>8}{'RMSE':>8}{'Within $0.50':>14}{'$0.50 Pass Rate':>17}")
    for k, name in MODELS:
        m = metrics.loc[k]
        print(f"{name:<14}{'$%.2f' % m['MAE']:>8}{'$%.2f' % m['RMSE']:>8}{int(m['Within $0.50']):>8} / {len(pred)}{m['Pass Rate $0.50 (%)']:>15.2f}%")


def main():
    if not (RES / "predictions.csv").exists():
        sys.exit("results/predictions.csv not found - run `python main.py` first.")
    pred = pd.read_csv(RES / "predictions.csv")
    metrics = pd.read_csv(RES / "metrics.csv", index_col="model")
    if len(sys.argv) > 1:
        show(pred, metrics, sys.argv[1]); return
    print(f"Test dates available: {pred['date'].iloc[0]} to {pred['date'].iloc[-1]}")
    while True:
        t = input("\nDate (YYYY-MM-DD, q to quit): ").strip()
        if t.lower() in ("q", "quit", ""): break
        show(pred, metrics, t)


if __name__ == "__main__":
    main()
