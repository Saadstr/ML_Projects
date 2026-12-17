# AAPL Next-Day Closing Price Prediction

## Objective
Regression (not up/down classification): predict the **exact closing price of Apple (AAPL) on the next trading day** and compare four approaches: a naive baseline, Random Forest, XGBoost and an LSTM.

## Dataset
`AAPL.csv` (Kaggle/Yahoo-style daily data): Date, Open, High, Low, Close, Adj Close, Volume; 10,836 rows, 1980-12-12 to 2023-12-05, no missing values (one zero-volume row is dropped as invalid). Prices are split-adjusted, so early prices are tiny (about $0.10).

## Target and prediction horizon
For each day *t*, use information up to the close of day *t* to predict the close of day *t+1*. Models are trained on the next-day **log return** and the output is converted back to a price: `predicted_close = close_t * exp(predicted_return)`. (Predicting returns instead of raw dollars lets tree models work on prices above anything seen in training.)

## Features (15, all from past/current data only)
Daily return and 4 lagged returns; open gap vs previous close; (high-low)/close; (close-open)/close; close relative to its 5/10/20-day moving averages; 5/20-day rolling return volatility; 1-day volume change; volume vs its 20-day average.

## Train/test methodology
Strictly chronological, no shuffling. **Train:** before 2022-01-01. **Test:** 2022-01-03 to 2023-12-04 (483 days). All models are scored on the same test days. The LSTM uses the last 10% of the training period as validation for early stopping; its feature/target scalers are fit on the remaining training data only. Random Forest and XGBoost use fixed, untuned hyperparameters. Tree models need no scaling.

## Models
- **Baseline:** tomorrow's close = today's close.
- **Random Forest:** 300 trees, max depth 8, min leaf 20.
- **XGBoost:** 300 trees, depth 3, learning rate 0.03.
- **LSTM (PyTorch):** 20-day sequences, 1 LSTM layer with 32 units, dropout 0.2, Adam, early stopping.

## Metrics
- **MAE** = mean(|actual - predicted|); **RMSE** = sqrt(mean((actual - predicted)^2)).
- **$0.50 Pass Rate:** share of test days with `|predicted - actual| <= $0.50` (also reported at $1, $2, $5). This is a custom tolerance metric, not classification accuracy.

## Install and run
```
pip install -r requirements.txt
python main.py
```
Seeds are fixed; repeated runs give identical output.

## Outputs (in `results/`)
- `predictions.csv` - per-day actual/predicted/error/pass for each model
- `metrics.csv` - all metrics
- `report_results.txt` - summary for the paper
- `figures/` - actual vs predicted, error by date, MAE, RMSE and pass-rate charts

`StockPricePredictor.ipynb` is the original exploratory notebook (scored on training data only); `main.py` supersedes it.

## Look up a past date
```
python lookup.py 2023-03-15     # or run `python lookup.py` and type dates
```
Shows each model's predicted close, the actual close, pass/fail ($0.50 and 0.5% rules) and the overall test metrics. Only test-period dates (2022-01-03 to 2023-12-04) are supported, because earlier dates were used for training. Run `python main.py` first.
