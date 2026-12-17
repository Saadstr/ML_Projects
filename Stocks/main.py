"""Run the full experiment:  python main.py"""
import random
from pathlib import Path

import numpy as np
import pandas as pd

from src import data, evaluation, models, plots

ROOT = Path(__file__).parent
CSV = ROOT / "AAPL.csv"
RES = ROOT / "results"
FIG = RES / "figures"
TEST_START = "2022-01-01"
NAMES = ["baseline", "random_forest", "xgboost", "lstm"]


def main():
    random.seed(models.SEED); np.random.seed(models.SEED)
    FIG.mkdir(parents=True, exist_ok=True)

    raw = pd.read_csv(CSV)
    df = data.load_clean(CSV)
    f = data.make_features(df)
    train, test, n_val = data.chrono_split(f, TEST_START)

    # --- integrity checks ---
    assert f["Date"].is_monotonic_increasing and f["Date"].is_unique
    assert train["Date"].max() < test["Date"].min()
    # target of row t is the close of the NEXT row of the cleaned data
    nxt = df.set_index("Date")["Close"].shift(-1)
    assert np.allclose(nxt.loc[test["Date"]].values, test["target_close"].values)

    preds = {"baseline": test["prev_close"].values}      # naive: previous trading day's close
    preds["random_forest"] = models.random_forest(train, test)
    preds["xgboost"] = models.xgboost(train, test)
    preds["lstm"], lstm_info = models.lstm(train, test, n_val)
    print("LSTM training:", lstm_info)

    pred = evaluation.build_predictions(test, preds)
    evaluation.add_relative_pass(pred, NAMES)
    pred.round(2).to_csv(RES / "predictions.csv", index=False)

    rows = {m: evaluation.metrics(pred["actual_close"], pred[f"{m}_prediction"]) for m in NAMES}
    table = pd.DataFrame(rows).T
    table.index.name = "model"
    for m in NAMES:
        table.loc[m, "Within 0.5% of actual"] = int(pred[f"{m}_pass_rel"].sum())
        table.loc[m, "Pass Rate 0.5% (%)"] = 100 * pred[f"{m}_pass_rel"].mean()
    cnt = [c for c in table.columns if c.startswith("Within")]
    table.round(2).astype({c: int for c in cnt}).to_csv(RES / "metrics.csv")
    boot = evaluation.bootstrap_summary(pred, NAMES)
    boot.index.name = "model"
    boot.round(2).to_csv(RES / "bootstrap_ci.csv")

    # --- verification of metrics / alignment ---
    for m in NAMES:
        e = np.abs(pred["actual_close"].values - pred[f"{m}_prediction"].values)
        assert abs(e.mean() - table.loc[m, "MAE"]) < 1e-9
        assert abs(np.sqrt((e ** 2).mean()) - table.loc[m, "RMSE"]) < 1e-9
        assert int((e <= 0.5).sum()) == int(pred[f"{m}_pass"].sum()) == int(table.loc[m, "Within $0.50"])
    # baseline = previous row's actual close (shifted exactly one trading day)
    assert np.allclose(pred["baseline_prediction"].values[1:], pred["actual_close"].values[:-1])

    plots.make_all(pred, table, FIG)

    show = table[["MAE", "RMSE", "Within $0.50", "Pass Rate $0.50 (%)"]].copy()
    show.index = [plots.LABELS[m] for m in show.index]
    print(f"\nTest period {test['Date'].min().date()} to {test['Date'].max().date()} ({len(test)} days)")
    print(show.round({"MAE": 2, "RMSE": 2, "Pass Rate $0.50 (%)": 2}).to_string())

    write_report(raw, df, f, train, test, n_val, table, pred, lstm_info, boot)


def write_report(raw, df, f, train, test, n_val, table, pred, lstm_info, boot):
    L = plots.LABELS
    out = []
    out += ["DATASET",
            "- Stock: Apple Inc. (AAPL), daily data from Kaggle/Yahoo-style CSV (AAPL.csv)",
            f"- Raw date range: {raw['Date'].min()} to {raw['Date'].max()} ({len(raw)} raw rows; {len(raw)-len(df)} removed in cleaning)",
            f"- Usable observations after feature engineering (first rows lost to rolling windows, last row has no next day): {len(f)}",
            f"- Training observations: {len(train)} ({train['Date'].min().date()} to {train['Date'].max().date()}); "
            f"for the LSTM the last {n_val} of these were held out as validation (early stopping)",
            f"- Test observations: {len(test)} ({test['Date'].min().date()} to {test['Date'].max().date()})",
            f"- Features ({len(data.FEATURES)}): " + ", ".join(data.FEATURES),
            "- Prediction horizon: next trading day's closing price, using information up to today's close.",
            "  Models predict the next-day log return; predicted price = today's close * exp(predicted return).",
            "  LSTM input: the previous %d trading days of the features above." % models.SEQ_LEN, ""]
    for m in ["baseline", "random_forest", "xgboost", "lstm"]:
        r = table.loc[m]
        out += [L[m].upper() if m != "baseline" else "BASELINE (previous day's close)",
                f"- MAE: ${r['MAE']:.2f}", f"- RMSE: ${r['RMSE']:.2f}",
                f"- Predictions within $0.50: {int(r['Within $0.50'])} of {len(test)}",
                f"- $0.50 pass rate: {r['Pass Rate $0.50 (%)']:.2f}%",
                f"- Within 0.5% of actual price (relative rule): {int(r['Within 0.5% of actual'])} of {len(test)} ({r['Pass Rate 0.5% (%)']:.2f}%)",
                f"- $0.50 pass rate 95% CI (block bootstrap): {boot.loc[m,'pass_rate_ci_lo']:.2f}% to {boot.loc[m,'pass_rate_ci_hi']:.2f}%",
                f"- Within $1.00: {r['Pass Rate $1.00 (%)']:.2f}%, within $2.00: {r['Pass Rate $2.00 (%)']:.2f}%, within $5.00: {r['Pass Rate $5.00 (%)']:.2f}%", ""]
    best_mae, best_rmse, best_pass = table["MAE"].idxmin(), table["RMSE"].idxmin(), table["Pass Rate $0.50 (%)"].idxmax()
    out += ["COMPARISON", f"- Lowest MAE: {L[best_mae]}", f"- Lowest RMSE: {L[best_rmse]}",
            f"- Highest $0.50 pass rate: {L[best_pass]}"]
    for m in ["random_forest", "xgboost", "lstm"]:
        b = [k for k, c in [("MAE", table.loc[m, "MAE"] < table.loc["baseline", "MAE"]),
                            ("RMSE", table.loc[m, "RMSE"] < table.loc["baseline", "RMSE"]),
                            ("$0.50 pass rate", table.loc[m, "Pass Rate $0.50 (%)"] > table.loc["baseline", "Pass Rate $0.50 (%)"])] if c]
        out.append(f"- {L[m]} beat the baseline on: {', '.join(b) if b else 'none of MAE, RMSE, $0.50 pass rate'}")
    out.append("- Differences vs baseline with 95% block-bootstrap CIs (an interval containing 0 means no detectable difference):")
    for m in ["random_forest", "xgboost", "lstm"]:
        b = boot.loc[m]
        out.append(f"  {L[m]}: MAE diff ${b['mae_diff_vs_baseline_lo']:+.2f} to ${b['mae_diff_vs_baseline_hi']:+.2f}; "
                   f"$0.50 pass-rate diff {b['pass_rate_diff_vs_baseline_lo']:+.2f} to {b['pass_rate_diff_vs_baseline_hi']:+.2f} points")
    spread = table["MAE"].max() - table["MAE"].min()
    out += [f"- MAE spread across all four models: ${spread:.2f}; differences are small relative to the typical daily move.", ""]

    out += ["ERROR ANALYSIS (best model by MAE: %s)" % L[best_mae]]
    for title, sub in [("Five best predictions", pred.nsmallest(5, f"{best_mae}_error")),
                       ("Five worst predictions", pred.nlargest(5, f"{best_mae}_error"))]:
        out.append(f"{title}:")
        for _, r in sub.iterrows():
            out.append(f"  {r['date']}: actual ${r['actual_close']:.2f}, predicted ${r[f'{best_mae}_prediction']:.2f}, error ${r[f'{best_mae}_error']:.2f}")
    a = pred.assign(date_dt=pd.to_datetime(pred["date"]))
    worst = a.nlargest(20, f"{best_mae}_error")
    ret = (test["target_close"] / test["prev_close"] - 1).abs().values
    corr = np.corrcoef(ret, pred[f"{best_mae}_error"].values)[0, 1]
    out += [f"- Absolute next-day move vs. absolute error correlation (best model): {corr:.2f}; large errors coincide with large price moves.",
            f"- Worst 20 errors by month: " + ", ".join(f"{k}: {v}" for k, v in worst["date_dt"].dt.strftime('%Y-%m').value_counts().sort_index().items()),
            "- Models mostly track the previous close and cannot anticipate gaps; the largest errors fall on days with the largest price moves (mostly 2022, a volatile year for the stock).", ""]
    out += ["CONCLUSION"]
    ml_beats = [L[m] for m in ["random_forest", "xgboost", "lstm"] if table.loc[m, "MAE"] < table.loc["baseline", "MAE"]]
    out.append(f"- Best model by MAE: {L[best_mae]} (MAE ${table.loc[best_mae,'MAE']:.2f} vs baseline ${table.loc['baseline','MAE']:.2f}).")
    out.append("- ML models beating the baseline on MAE: " + (", ".join(ml_beats) if ml_beats else "none") + ".")
    out.append(f"- Best $0.50 pass rate is only {table['Pass Rate $0.50 (%)'].max():.2f}% on a single {len(test)}-day test period of one stock; "
               "this does not show that stock prices can be reliably predicted. "
               "Any improvement over the naive baseline is small and may not generalize to other periods. "
               "Results come from a single chronological split and one random seed.")
    (RES / "report_results.txt").write_text("\n".join(out) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
