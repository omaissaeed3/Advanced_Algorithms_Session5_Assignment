# src/data_load.py

from __future__ import annotations
import pandas as pd
from pathlib import Path


def load_raw_data(path: str | Path) -> pd.DataFrame:
    """
    Load the raw Superstore Sales CSV downloaded from Kaggle.

    Example expected columns (not exhaustive):
    - 'Order Date', 'Ship Date', 'Sales', 'Category', ...
    """
    path = Path(path)
    df = pd.read_csv(path)
    return df


def aggregate_daily_sales(
    df: pd.DataFrame,
    date_col: str = "Order Date",
    sales_col: str = "Sales",
) -> pd.DataFrame:
    """
    Aggregate transactional Superstore data to daily sales.

    Returns a DataFrame with:
    - 'date': daily date index
    - 'sales': total sales value per day
    """
    df = df.copy()

    # Ensure datetime
    df[date_col] = pd.to_datetime(df[date_col])

    # Aggregate sales by day
    daily = (
        df
        .groupby(df[date_col].dt.date)[sales_col]
        .sum()
        .reset_index()
        .rename(columns={date_col: "date", sales_col: "sales"})
    )

    # Convert 'date' from date -> Timestamp and fill missing days
    daily["date"] = pd.to_datetime(daily["date"])
    daily = (
        daily.set_index("date")
        .asfreq("D", fill_value=0.0)
        .reset_index()
    )

    # Sort chronologically
    daily = daily.sort_values("date").reset_index(drop=True)
    return daily


if __name__ == "__main__":
    raw = load_raw_data("data/raw/superstore_sales.csv")
    daily = aggregate_daily_sales(raw)
    daily.to_csv("data/processed/daily_sales.csv", index=False)
