"""Loading the Walmart 45-store weekly sales file.

The raw CSV has dates as dd-mm-yyyy strings and one row per (store, week).
Everything downstream works off a long frame sorted by store then date, plus
a wide (weeks x stores) matrix of sales for the parts that are easier with
plain numpy indexing.
"""
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
DEFAULT_PATH = ROOT / "data" / "raw" / "walmart_weekly_45stores.csv"

RENAME = {
    "Store": "store",
    "Date": "date",
    "Weekly_Sales": "sales",
    "Holiday_Flag": "holiday",
    "Temperature": "temperature",
    "Fuel_Price": "fuel_price",
    "CPI": "cpi",
    "Unemployment": "unemployment",
}
EXOG_COLS = ["temperature", "fuel_price", "cpi", "unemployment"]


def load_walmart(path=DEFAULT_PATH) -> pd.DataFrame:
    df = pd.read_csv(path).rename(columns=RENAME)
    df["date"] = pd.to_datetime(df["date"], format="%d-%m-%Y")
    df = df.sort_values(["store", "date"]).reset_index(drop=True)

    # sanity checks - the rest of the code assumes a complete, regular grid
    n_weeks = df["date"].nunique()
    counts = df.groupby("store").size()
    if not (counts == n_weeks).all():
        raise ValueError("some stores are missing weeks")
    gaps = df["date"].drop_duplicates().sort_values().diff().dropna().dt.days
    if not (gaps == 7).all():
        raise ValueError("dates are not evenly spaced by 7 days")
    if (df["sales"] <= 0).any():
        raise ValueError("non-positive sales found, log transform would break")
    return df


class Panel:
    """Wide view of the data. Row = week index, column = store."""

    def __init__(self, df: pd.DataFrame):
        self.df = df
        self.dates = pd.DatetimeIndex(sorted(df["date"].unique()))
        self.stores = np.array(sorted(df["store"].unique()))
        wide = lambda col: df.pivot(index="date", columns="store", values=col).to_numpy(float)
        self.sales = wide("sales")
        self.holiday = wide("holiday").astype(int)
        self.exog = {c: wide(c) for c in EXOG_COLS}

    @property
    def n_weeks(self):
        return len(self.dates)

    @property
    def n_stores(self):
        return len(self.stores)
