import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd

LABELS = {"baseline": "Baseline", "random_forest": "Random Forest", "xgboost": "XGBoost", "lstm": "LSTM"}
COLORS = {"baseline": "#7f7f7f", "random_forest": "#1b9e77", "xgboost": "#d95f02", "lstm": "#7570b3"}


def _style():
    plt.rcParams.update({"figure.dpi": 150, "axes.grid": True, "grid.alpha": .3, "axes.spines.top": False,
                         "axes.spines.right": False, "font.size": 10})


def make_all(pred, table, outdir):
    _style()
    d = pd.to_datetime(pred["date"])
    models = list(LABELS)

    fig, ax = plt.subplots(figsize=(10, 4.5))
    ax.plot(d, pred["actual_close"], color="black", lw=1.5, label="Actual")
    for m in models:
        ax.plot(d, pred[f"{m}_prediction"], color=COLORS[m], lw=.9, alpha=.8, label=LABELS[m])
    ax.set(title="Actual vs Predicted Next-Day Close (test period)", xlabel="Date", ylabel="AAPL close ($)")
    ax.legend(ncol=5, loc="upper left"); fig.tight_layout()
    fig.savefig(outdir / "actual_vs_predicted_all_models.png"); plt.close(fig)

    fig, axs = plt.subplots(2, 2, figsize=(11, 7), sharex=True, sharey=True)
    for ax, m in zip(axs.ravel(), models):
        ax.plot(d, pred["actual_close"], color="black", lw=1.2, label="Actual")
        ax.plot(d, pred[f"{m}_prediction"], color=COLORS[m], lw=1, label=LABELS[m])
        ax.set_title(LABELS[m]); ax.legend(loc="upper left")
    fig.supxlabel("Date"); fig.supylabel("AAPL close ($)"); fig.tight_layout()
    fig.savefig(outdir / "actual_vs_predicted_per_model.png"); plt.close(fig)

    fig, ax = plt.subplots(figsize=(10, 4.5))
    for m in models:
        ax.plot(d, pred[f"{m}_error"], color=COLORS[m], lw=.8, alpha=.8, label=LABELS[m])
    ax.axhline(.5, color="red", ls="--", lw=1, label="$0.50 threshold")
    ax.set(title="Absolute Prediction Error by Date", xlabel="Date", ylabel="Absolute error ($)")
    ax.legend(ncol=5); fig.tight_layout()
    fig.savefig(outdir / "prediction_error_by_date.png"); plt.close(fig)

    for col, fname, title, ylabel in [("MAE", "mae_comparison.png", "Mean Absolute Error", "MAE ($)"),
                                      ("RMSE", "rmse_comparison.png", "Root Mean Squared Error", "RMSE ($)"),
                                      ("Pass Rate $0.50 (%)", "pass_rate_comparison.png", "$0.50 Pass Rate", "Predictions within $0.50 (%)")]:
        fig, ax = plt.subplots(figsize=(6, 4))
        bars = ax.bar([LABELS[m] for m in models], [table.loc[m, col] for m in models], color=[COLORS[m] for m in models])
        ax.bar_label(bars, fmt="%.2f", padding=2)
        ax.set(title=title, ylabel=ylabel); fig.tight_layout()
        fig.savefig(outdir / fname); plt.close(fig)
