"""Headline-breadth-adjusted sentiment fusion for NewsLens Funds.

The Part A theme is headline coverage and data quality. For Part B, the sentiment
signal is therefore not used blindly: a sector tone signal is down-weighted on
rebalance dates when headline coverage is thin. Crypto is not adjusted because
the provided news panel covers equities only.
"""
from __future__ import annotations

import numpy as np
import pandas as pd


def build_coverage_aware_sector_signal(sector_sentiment: pd.DataFrame) -> pd.DataFrame:
    """Return a date x sector matrix of lagged z-scores weighted by coverage.

    The input sector sentiment file contains one row per sector-date. A sector
    with more active ticker coverage receives a higher signal confidence. A
    one-day lag is already embedded in ``signal_lag1`` from the sentiment module;
    this function simply multiplies it by sqrt(coverage_ratio) to create an
    headline-aware trading signal.
    """
    df = sector_sentiment.copy()
    df["date"] = pd.to_datetime(df["date"])
    if "coverage_ratio" not in df.columns:
        df["coverage_ratio"] = (df.get("active_tickers", 0) / 5).clip(0, 1)
    df["coverage_adjusted_signal"] = df["signal_lag1"].fillna(0.0) * np.sqrt(df["coverage_ratio"].fillna(0.0))
    return df.pivot(index="date", columns="sector", values="coverage_adjusted_signal").sort_index().fillna(0.0)


def make_coverage_sentiment_adjuster(
    sector_signal: pd.DataFrame,
    sector_map: dict[str, str],
    strength: float = 0.22,
    min_multiplier: float = 0.75,
    max_multiplier: float = 1.25,
):
    """Create a long-only rebalance-date weight adjuster.

    Equity holdings are tilted toward sectors whose lagged sentiment is positive
    and well covered by headlines. Crypto weights are left unchanged at the
    first step, then the whole vector is renormalised to sum to one. This keeps
    the rule investable while making the text signal conditional on data quality.
    """
    sig = sector_signal.copy().sort_index()

    def adjust(weights: pd.Series, rebalance_date: pd.Timestamp) -> pd.Series:
        if sig.empty:
            return weights
        usable = sig.loc[sig.index < pd.Timestamp(rebalance_date)]
        if usable.empty:
            return weights
        latest = usable.iloc[-1]
        tilted = weights.copy().astype(float)
        for asset in tilted.index:
            sector = sector_map.get(asset)
            if sector is None:
                continue
            z = float(latest.get(sector, 0.0))
            multiplier = float(np.clip(1.0 + strength * z, min_multiplier, max_multiplier))
            tilted.loc[asset] *= multiplier
        if tilted.sum() <= 0:
            return weights
        return tilted / tilted.sum()

    return adjust
