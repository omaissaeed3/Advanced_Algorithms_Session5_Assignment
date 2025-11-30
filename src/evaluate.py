# src/evaluate.py

from __future__ import annotations
import numpy as np
import matplotlib.pyplot as plt
from pathlib import Path
from sklearn.metrics import (
    mean_absolute_error,
    mean_squared_error,
    r2_score,
)


def regression_metrics_with_mape(y_true, y_pred) -> dict:
    """
    Compute MAE, RMSE, R2, and MAPE (%).
    """
    y_true = np.array(y_true, dtype=float)
    y_pred = np.array(y_pred, dtype=float)

    mae = mean_absolute_error(y_true, y_pred)
    rmse = mean_squared_error(y_true, y_pred, squared=False)
    r2 = r2_score(y_true, y_pred)

    with np.errstate(divide="ignore", invalid="ignore"):
        mape = np.abs((y_true - y_pred) / y_true) * 100.0
        mape = np.where(np.isfinite(mape), mape, np.nan)
        mape_value = np.nanmean(mape)

    return {"MAE": mae, "RMSE": rmse, "R2": r2, "MAPE": mape_value}


def _ensure_parent_dir(path: str | Path) -> Path:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    return path


def plot_pred_vs_actual(
    dates,
    y_true,
    y_pred,
    out_path: str | Path,
):
    """
    Line plot of actual vs predicted sales over time.
    """
    out_path = _ensure_parent_dir(out_path)

    plt.figure(figsize=(10, 4))
    plt.plot(dates, y_true, label="Actual")
    plt.plot(dates, y_pred, label="Predicted")
    plt.xlabel("Date")
    plt.ylabel("Daily Sales")
    plt.title("Predicted vs Actual Sales (Test Period)")
    plt.legend()
    plt.tight_layout()
    plt.savefig(out_path)
    plt.close()


def plot_residual_hist(
    y_true,
    y_pred,
    out_path: str | Path,
):
    """
    Histogram of residuals.
    """
    out_path = _ensure_parent_dir(out_path)

    residuals = np.array(y_true, dtype=float) - np.array(y_pred, dtype=float)
    plt.figure(figsize=(6, 4))
    plt.hist(residuals, bins=30)
    plt.xlabel("Residual (Actual - Predicted)")
    plt.ylabel("Count")
    plt.title("Residual Distribution (Test Period)")
    plt.tight_layout()
    plt.savefig(out_path)
    plt.close()
