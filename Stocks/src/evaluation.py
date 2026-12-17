import numpy as np
import pandas as pd

THRESHOLDS = [0.50, 1.00, 2.00, 5.00]


def metrics(actual, pred):
    err = np.abs(np.asarray(actual) - np.asarray(pred))
    row = {"MAE": err.mean(), "RMSE": np.sqrt(np.mean(err ** 2))}
    for t in THRESHOLDS:
        row[f"Within ${t:.2f}"] = int((err <= t).sum())
        row[f"Pass Rate ${t:.2f} (%)"] = 100 * (err <= t).mean()
    return row


def build_predictions(test, preds):
    out = pd.DataFrame({"date": test["Date"].dt.strftime("%Y-%m-%d"),
                        "actual_close": test["target_close"].values})
    for name, p in preds.items():
        out[f"{name}_prediction"] = p
        out[f"{name}_error"] = np.abs(out["actual_close"] - p)
        out[f"{name}_pass"] = out[f"{name}_error"] <= 0.50
    return out


REL_TOL = 0.005  # 0.5% of the actual price


def add_relative_pass(pred, names):
    """Second pass/fail rule that scales with price: |error| <= 0.5% of the actual close."""
    for m in names:
        pred[f"{m}_pass_rel"] = pred[f"{m}_error"] <= REL_TOL * pred["actual_close"]
    return pred


def _block_idx(n, rng, block=10, reps=2000):
    """Circular block-bootstrap indices (blocks keep day-to-day dependence in the errors)."""
    nb = int(np.ceil(n / block))
    starts = rng.integers(0, n, size=(reps, nb))
    return ((starts[:, :, None] + np.arange(block)) % n).reshape(reps, -1)[:, :n]


def bootstrap_summary(pred, names, seed=42):
    """95% CIs for the $0.50 pass rate and for the difference vs the baseline (model - baseline).
    For MAE a negative difference means the model is better; for pass rate a positive one does."""
    idx = _block_idx(len(pred), np.random.default_rng(seed))
    err = {m: pred[f"{m}_error"].values for m in names}
    rows = {}
    for m in names:
        pr = (err[m][idx] <= 0.5).mean(axis=1) * 100
        d_pr = pr - (err["baseline"][idx] <= 0.5).mean(axis=1) * 100
        d_mae = err[m][idx].mean(axis=1) - err["baseline"][idx].mean(axis=1)
        q = lambda a: np.percentile(a, [2.5, 97.5])
        rows[m] = {"pass_rate_ci_lo": q(pr)[0], "pass_rate_ci_hi": q(pr)[1],
                   "pass_rate_diff_vs_baseline_lo": q(d_pr)[0], "pass_rate_diff_vs_baseline_hi": q(d_pr)[1],
                   "mae_diff_vs_baseline_lo": q(d_mae)[0], "mae_diff_vs_baseline_hi": q(d_mae)[1]}
    return pd.DataFrame(rows).T
