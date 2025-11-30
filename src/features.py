# src/features.py

from __future__ import annotations
import pandas as pd


def add_calendar_features(
    df: pd.DataFrame,
    date_col: str = "date"
) -> pd.DataFrame:
    """
    Add calendar-based features derived from the 'date' column:
    - day_of_week, week_of_year, month, is_weekend
    """
    df = df.copy()
    df[date_col] = pd.to_datetime(df[date_col])

    df["day_of_week"] = df[date_col].dt.weekday       # 0 = Monday
    df["week_of_year"] = df[date_col].dt.isocalendar().week.astype(int)
    df["month"] = df[date_col].dt.month
    df["is_weekend"] = df["day_of_week"].isin([5, 6]).astype(int)

    return df


def add_lag_features(
    df: pd.DataFrame,
    target_col: str = "sales",
    lags: list[int] = [1, 7]
) -> pd.DataFrame:
    """
    Add lag features like sales_t-1, sales_t-7.
    """
    df = df.copy()
    for lag in lags:
        df[f"{target_col}_lag_{lag}"] = df[target_col].shift(lag)
    return df


def add_rolling_features(
    df: pd.DataFrame,
    target_col: str = "sales",
    windows: list[int] = [7, 14, 28]
) -> pd.DataFrame:
    """
    Add rolling statistics based on past values only:
    - rolling mean, rolling std for specified windows.
    Uses shift(1) before rolling to avoid leakage.
    """
    df = df.copy()
    for w in windows:
        roll = df[target_col].shift(1).rolling(window=w)
        df[f"{target_col}_roll_mean_{w}"] = roll.mean()
        df[f"{target_col}_roll_std_{w}"] = roll.std()
    return df


def build_feature_table(daily_df: pd.DataFrame) -> pd.DataFrame:
    """
    Given daily_df with columns ['date', 'sales'],
    produce a feature table with:
    - calendar features
    - lag features
    - rolling features
    and drop rows with NaNs due to lag/rolling.
    """
    df = daily_df.copy()
    df = add_calendar_features(df)
    df = add_lag_features(df)
    df = add_rolling_features(df)

    # Initial rows will be NaN because of lag/rolling windows
    df = df.dropna().reset_index(drop=True)
    return df
