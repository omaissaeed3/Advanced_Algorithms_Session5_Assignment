# src/model_mlp.py

from __future__ import annotations
import numpy as np
import pandas as pd

from sklearn.model_selection import TimeSeriesSplit, GridSearchCV
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import StandardScaler, OneHotEncoder
from sklearn.neural_network import MLPRegressor
from sklearn.linear_model import Ridge
from sklearn.metrics import (
    mean_absolute_error,
    mean_squared_error,
    r2_score,
)


def temporal_train_val_test_split(
    df: pd.DataFrame,
    target_col: str = "sales",
    train_ratio: float = 0.7,
    val_ratio: float = 0.15,
):
    """
    Chronological split into train/val/test without shuffling.
    """
    df = df.sort_values("date").reset_index(drop=True)

    y = df[target_col].values
    X = df.drop(columns=[target_col])

    n = len(df)
    n_train = int(n * train_ratio)
    n_val = int(n * val_ratio)
    n_test = n - n_train - n_val

    X_train = X.iloc[:n_train]
    y_train = y[:n_train]

    X_val = X.iloc[n_train:n_train + n_val]
    y_val = y[n_train:n_train + n_val]

    X_test = X.iloc[n_train + n_val:]
    y_test = y[n_train + n_val:]

    return X_train, y_train, X_val, y_val, X_test, y_test


def build_preprocessor(X: pd.DataFrame) -> ColumnTransformer:
    """
    Build a ColumnTransformer that:
    - imputes + scales numeric features
    - imputes + one-hot encodes categorical features
    'date' column is dropped (we already extracted calendar features).
    """
    date_cols = ["date"] if "date" in X.columns else []

    numeric_features = [
        c for c in X.columns
        if c not in date_cols and X[c].dtype != "O"
    ]
    categorical_features = [
        c for c in X.columns
        if X[c].dtype == "O"
    ]

    numeric_transformer = Pipeline(steps=[
        ("imputer", SimpleImputer(strategy="median")),
        ("scaler", StandardScaler()),
    ])

    categorical_transformer = Pipeline(steps=[
        ("imputer", SimpleImputer(strategy="most_frequent")),
        ("onehot", OneHotEncoder(handle_unknown="ignore")),
    ])

    preprocessor = ColumnTransformer(
        transformers=[
            ("num", numeric_transformer, numeric_features),
            ("cat", categorical_transformer, categorical_features),
        ],
        remainder="drop",  # drops 'date' if present
    )

    return preprocessor


def build_mlp_pipeline(preprocessor: ColumnTransformer) -> Pipeline:
    """
    Pipeline: preprocessing -> MLPRegressor.
    """
    mlp = MLPRegressor(random_state=42)

    pipe = Pipeline(steps=[
        ("preprocess", preprocessor),
        ("mlp", mlp),
    ])
    return pipe


def tune_mlp(
    X_train: pd.DataFrame,
    y_train: np.ndarray,
    preprocessor: ColumnTransformer,
) -> GridSearchCV:
    """
    Time-series aware grid search over a small hyperparameter space.
    Uses MAE (lower is better).
    """
    pipe = build_mlp_pipeline(preprocessor)

    param_grid = {
        "mlp__hidden_layer_sizes": [(64,), (64, 32)],
        "mlp__alpha": [1e-4, 1e-3, 1e-2],
        "mlp__learning_rate_init": [1e-3, 1e-2],
        "mlp__max_iter": [200, 400],
        "mlp__early_stopping": [True],
        "mlp__validation_fraction": [0.1],
    }

    tscv = TimeSeriesSplit(n_splits=4)

    grid = GridSearchCV(
        estimator=pipe,
        param_grid=param_grid,
        cv=tscv,
        scoring="neg_mean_absolute_error",
        n_jobs=-1,
        verbose=1,
    )
    grid.fit(X_train, y_train)
    return grid


def regression_metrics(y_true, y_pred) -> dict:
    mae = mean_absolute_error(y_true, y_pred)
    rmse = mean_squared_error(y_true, y_pred, squared=False)
    r2 = r2_score(y_true, y_pred)
    return {"MAE": mae, "RMSE": rmse, "R2": r2}


def naive_last_value_baseline(
    y_history,
    y_test,
) -> np.ndarray:
    """
    Naïve baseline: predict all test points as last observed value.
    y_history is (train [+ optional val]) sales series.
    """
    last_value = float(y_history[-1])
    return np.full_like(y_test, fill_value=last_value, dtype=float)


def ridge_baseline(
    X_train,
    y_train,
    X_test,
    preprocessor: ColumnTransformer,
):
    """
    Simple linear baseline using Ridge regression
    with the same preprocessing pipeline.
    """
    ridge = Ridge(alpha=1.0)

    pipe = Pipeline(steps=[
        ("preprocess", preprocessor),
        ("ridge", ridge),
    ])

    pipe.fit(X_train, y_train)
    preds = pipe.predict(X_test)
    return preds
