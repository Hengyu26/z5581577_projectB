"""Station 2 helper functions reused in Part B."""
from __future__ import annotations

import pandas as pd


def daily_returns(prices: pd.DataFrame, price_col: str = "adjClose") -> pd.DataFrame:
    df = prices.copy()
    df["date"] = pd.to_datetime(df["date"])
    wide = df.pivot(index="date", columns="ticker", values=price_col).sort_index()
    return wide.pct_change().dropna(how="all")


def assemble_headline_panel(headlines: pd.DataFrame) -> pd.DataFrame:
    df = headlines.copy()
    if "trading_date" not in df.columns:
        df["trading_date"] = df["date"]
    df["trading_date"] = pd.to_datetime(df["trading_date"])
    return (df.groupby(["trading_date", "ticker", "sector"], as_index=False)
            .agg(headline_count=("title", "size"),
                 titles=("title", lambda x: " || ".join(map(str, x))),
                 unique_publishers=("publisher", "nunique")))
