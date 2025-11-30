# src/main.py

from __future__ import annotations
from pathlib import Path
import pandas as pd

from data_load import load_raw_data, aggregate_daily_sales
from features import build_feature_table
from model_mlp import (
    temporal_train_val_test_split,
    build_preprocessor,
    tune_mlp,
    regression_metrics,
    naive_last_value_baseline,
    ridge_baseline,
)
from evaluate import (
    regression_metrics_with_mape,
    plot_pred_vs_actual,
    plot_residual_hist,
)


def main():
    # ------------------------------------------------------------------
    # 1) Load raw Kaggle Superstore CSV
    #    Place your downloaded file here as 'superstore_sales.csv'
    #    (or adjust the path/file name as needed).
    # ------------------------------------------------------------------
    raw_path = Path("data/raw/superstore_sales.csv")
    raw_df = load_raw_data(raw_path)

    # ------------------------------------------------------------------
    # 2) Aggregate to daily sales
    # ------------------------------------------------------------------
    daily = aggregate_daily_sales(
        raw_df,
        date_col="Order Date",
        sales_col="Sales",
    )

    # ------------------------------------------------------------------
    # 3) Feature engineering: calendar + lag + rolling
    # ------------------------------------------------------------------
    df_features = build_feature_table(daily)  # includes ['date', 'sales', features]

    # ------------------------------------------------------------------
    # 4) Time-aware train / val / test split
    # ------------------------------------------------------------------
    (
        X_train,
        y_train,
        X_val,
        y_val,
        X_test,
        y_test,
    ) = temporal_train_val_test_split(df_features, target_col="sales")

    # ------------------------------------------------------------------
    # 5) Build preprocessing pipeline
    #    Use all X to identify numeric/categorical columns.
    #    (Transformers will still be fit ONLY on train in GridSearchCV.)
    # ------------------------------------------------------------------
    X_all = pd.concat([X_train, X_val, X_test], axis=0)
    preprocessor = build_preprocessor(X_all)

    # ------------------------------------------------------------------
    # 6) Hyperparameter tuning with TimeSeriesSplit (on train only)
    # ------------------------------------------------------------------
    grid = tune_mlp(X_train, y_train, preprocessor)
    best_model = grid.best_estimator_
    print("Best hyperparameters:", grid.best_params_)

    # ------------------------------------------------------------------
    # 7) Optional: refit on train + val before final test evaluation
    # ------------------------------------------------------------------
    X_trainval = pd.concat([X_train, X_val], axis=0)
    y_trainval = list(y_train) + list(y_val)

    best_model.fit(X_trainval, y_trainval)

    # ------------------------------------------------------------------
    # 8) Predictions on test set
    # ------------------------------------------------------------------
    y_pred_test = best_model.predict(X_test)

    # ------------------------------------------------------------------
    # 9) Baselines
    # ------------------------------------------------------------------
    naive_pred = naive_last_value_baseline(y_trainval, y_test)
    ridge_pred = ridge_baseline(X_trainval, y_trainval, X_test, preprocessor)

    # ------------------------------------------------------------------
    # 10) Metrics (MAE, RMSE, R2, MAPE)
    # ------------------------------------------------------------------
    metrics_nn = regression_metrics_with_mape(y_test, y_pred_test)
    metrics_naive = regression_metrics_with_mape(y_test, naive_pred)
    metrics_ridge = regression_metrics_with_mape(y_test, ridge_pred)

    print("\n=== Test Metrics (Naïve) ===")
    print(metrics_naive)

    print("\n=== Test Metrics (Ridge) ===")
    print(metrics_ridge)

    print("\n=== Test Metrics (MLP) ===")
    print(metrics_nn)

    # ------------------------------------------------------------------
    # 11) Plots for PPT: predicted vs actual + residual distribution
    # ------------------------------------------------------------------
    test_dates = X_test["date"]

    plot_pred_vs_actual(
        dates=test_dates,
        y_true=y_test,
        y_pred=y_pred_test,
        out_path="figures/pred_vs_actual_test.png",
    )

    plot_residual_hist(
        y_true=y_test,
        y_pred=y_pred_test,
        out_path="figures/residual_hist_test.png",
    )


if __name__ == "__main__":
    main()
