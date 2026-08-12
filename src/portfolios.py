"""Station 3 - portfolio construction and out-of-sample backtesting.

The functions in this file deliberately keep the live Streamlit app light: all
expensive optimisation is done by scripts/run_part_b.py and saved to results/.
The app reads the saved CSVs only.
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import Callable, Iterable

import numpy as np
import pandas as pd
from scipy.optimize import minimize

TRADING_DAYS = 252


@dataclass(frozen=True)
class BacktestConfig:
    """Controls used by the walk-forward backtest."""

    initial_window: int = 252
    rebalance: str = "MS"  # month-start rebalance on observed trading dates
    max_weight: float | None = 0.12
    risk_free_rate: float = 0.0


def prepare_returns(returns: pd.DataFrame) -> pd.DataFrame:
    """Return a clean date-indexed return matrix.

    Expected input is the Part A combined return panel: one date column and one
    column per asset. Missing values are set to zero only after the matrix is
    aligned, which avoids dropping entire days because one asset is unavailable.
    """
    df = returns.copy()
    if "date" in df.columns:
        df["date"] = pd.to_datetime(df["date"])
        df = df.set_index("date")
    df.index = pd.to_datetime(df.index)
    df = df.sort_index()
    df = df.apply(pd.to_numeric, errors="coerce")
    df = df.replace([np.inf, -np.inf], np.nan).fillna(0.0)
    return df


def asset_class(asset: str) -> str:
    return "Crypto" if asset.endswith("-USD") else "Equity"


def make_bounds(n_assets: int, max_weight: float | None) -> list[tuple[float, float]]:
    cap = 1.0 if max_weight is None else max_weight
    if n_assets * cap < 1.0:
        cap = 1.0 / n_assets
    return [(0.0, cap) for _ in range(n_assets)]


def shrink_covariance(train: pd.DataFrame) -> np.ndarray:
    """A light diagonal shrinkage estimator for numerical stability."""
    cov = train.cov().values
    cov = np.nan_to_num(cov, nan=0.0, posinf=0.0, neginf=0.0)
    diag = np.diag(np.diag(cov))
    if np.allclose(cov, 0):
        return np.eye(train.shape[1]) * 1e-6
    return 0.90 * cov + 0.10 * diag + np.eye(train.shape[1]) * 1e-8


def equal_weight(train: pd.DataFrame, max_weight: float | None = None) -> pd.Series:
    n = train.shape[1]
    return pd.Series(np.repeat(1.0 / n, n), index=train.columns)


def inverse_volatility(train: pd.DataFrame, max_weight: float | None = 0.12) -> pd.Series:
    vol = train.std().replace(0, np.nan)
    raw = (1 / vol).replace([np.inf, -np.inf], np.nan).fillna(0.0)
    if raw.sum() <= 0:
        return equal_weight(train)
    w = raw / raw.sum()
    if max_weight is not None:
        # Iteratively cap and redistribute excess. This is a simple long-only
        # approximation to risk parity suitable for a reproducible student app.
        w = w.copy()
        for _ in range(20):
            over = w > max_weight
            if not over.any():
                break
            excess = (w[over] - max_weight).sum()
            w[over] = max_weight
            under = ~over
            if w[under].sum() <= 0:
                break
            w[under] += excess * w[under] / w[under].sum()
        w = w / w.sum()
    return w


def min_variance(train: pd.DataFrame, max_weight: float | None = 0.12) -> pd.Series:
    n = train.shape[1]
    cov = shrink_covariance(train)
    bounds = make_bounds(n, max_weight)
    x0 = np.repeat(1.0 / n, n)
    constraints = {"type": "eq", "fun": lambda w: np.sum(w) - 1.0}

    def objective(w: np.ndarray) -> float:
        return float(w @ cov @ w)

    res = minimize(objective, x0, method="SLSQP", bounds=bounds, constraints=constraints, options={"maxiter": 500})
    if not res.success or np.any(np.isnan(res.x)):
        return inverse_volatility(train, max_weight=max_weight)
    w = np.clip(res.x, 0, None)
    return pd.Series(w / w.sum(), index=train.columns)


def max_sharpe(train: pd.DataFrame, max_weight: float | None = 0.12) -> pd.Series:
    n = train.shape[1]
    mu = train.mean().values
    cov = shrink_covariance(train)
    bounds = make_bounds(n, max_weight)
    x0 = inverse_volatility(train, max_weight=max_weight).values
    constraints = {"type": "eq", "fun": lambda w: np.sum(w) - 1.0}

    def objective(w: np.ndarray) -> float:
        ret = float(w @ mu)
        vol = float(np.sqrt(max(w @ cov @ w, 1e-12)))
        return -(ret / vol)

    res = minimize(objective, x0, method="SLSQP", bounds=bounds, constraints=constraints, options={"maxiter": 500})
    if not res.success or np.any(np.isnan(res.x)):
        return inverse_volatility(train, max_weight=max_weight)
    w = np.clip(res.x, 0, None)
    return pd.Series(w / w.sum(), index=train.columns)


def weight_function(method: str) -> Callable[[pd.DataFrame, float | None], pd.Series]:
    lookup: dict[str, Callable[[pd.DataFrame, float | None], pd.Series]] = {
        "Equal Weight": equal_weight,
        "Minimum Variance": min_variance,
        "Maximum Sharpe": max_sharpe,
        "Risk Parity": inverse_volatility,
    }
    if method not in lookup:
        raise ValueError(f"unknown method: {method}")
    return lookup[method]


def rebalance_dates(returns: pd.DataFrame, initial_window: int = 252) -> list[pd.Timestamp]:
    """Month-start trading dates after an initial estimation window."""
    idx = returns.index.sort_values()
    earliest = idx[initial_window]
    months = pd.Series(idx, index=idx).groupby(idx.to_period("M")).first()
    dates = [pd.Timestamp(d) for d in months if d >= earliest]
    return dates


def performance_metrics(daily_returns: pd.Series, periods_per_year: int = TRADING_DAYS) -> dict[str, float]:
    """Annualised return, volatility, Sharpe and max drawdown."""
    r = pd.Series(daily_returns).dropna().astype(float)
    if r.empty:
        return {"annualised_return": np.nan, "annualised_volatility": np.nan, "sharpe": np.nan, "max_drawdown": np.nan}
    growth = (1 + r).cumprod()
    ann_return = growth.iloc[-1] ** (periods_per_year / len(r)) - 1
    ann_vol = r.std(ddof=1) * np.sqrt(periods_per_year)
    sharpe = np.nan if ann_vol == 0 else ann_return / ann_vol
    drawdown = growth / growth.cummax() - 1
    return {
        "annualised_return": float(ann_return),
        "annualised_volatility": float(ann_vol),
        "sharpe": float(sharpe),
        "max_drawdown": float(drawdown.min()),
    }


def backtest_fund(
    returns: pd.DataFrame,
    fund_name: str,
    method: str,
    universe: Iterable[str] | None = None,
    config: BacktestConfig | None = None,
    sentiment_adjuster: Callable[[pd.Series, pd.Timestamp], pd.Series] | None = None,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Walk-forward monthly out-of-sample backtest.

    Weight formation uses observations strictly before the rebalance date. The
    chosen weights are then held over the following observed month.
    """
    config = config or BacktestConfig()
    matrix = prepare_returns(returns)
    if universe is not None:
        assets = [a for a in universe if a in matrix.columns]
        matrix = matrix[assets]
    dates = rebalance_dates(matrix, initial_window=config.initial_window)
    if not dates:
        raise ValueError("not enough observations for the requested initial window")

    wf = weight_function(method)
    return_rows: list[dict] = []
    weight_rows: list[dict] = []

    for i, rb in enumerate(dates):
        train = matrix.loc[matrix.index < rb]
        next_rb = dates[i + 1] if i + 1 < len(dates) else matrix.index.max() + pd.Timedelta(days=1)
        test = matrix.loc[(matrix.index >= rb) & (matrix.index < next_rb)]
        if len(train) < config.initial_window or test.empty:
            continue
        weights = wf(train, config.max_weight)
        if sentiment_adjuster is not None:
            weights = sentiment_adjuster(weights, rb)
            weights = weights.reindex(matrix.columns).fillna(0.0)
            weights = weights.clip(lower=0)
            weights = weights / weights.sum() if weights.sum() > 0 else wf(train, config.max_weight)
        daily = test.dot(weights)
        for dt, value in daily.items():
            return_rows.append({"date": dt, "fund": fund_name, "daily_return": float(value), "rebalance_date": rb})
        for asset, value in weights.items():
            weight_rows.append({
                "rebalance_date": rb,
                "fund": fund_name,
                "asset": asset,
                "asset_class": asset_class(asset),
                "weight": float(value),
            })

    rets = pd.DataFrame(return_rows)
    weights = pd.DataFrame(weight_rows)
    if not rets.empty:
        rets = rets.sort_values(["fund", "date"])
        rets["growth_of_1"] = rets.groupby("fund")["daily_return"].transform(lambda x: (1 + x).cumprod())
        rets["drawdown"] = rets.groupby("fund")["growth_of_1"].transform(lambda x: x / x.cummax() - 1)
    return rets, weights


def metrics_table(fund_returns: pd.DataFrame) -> pd.DataFrame:
    rows = []
    for fund, grp in fund_returns.groupby("fund"):
        m = performance_metrics(grp.set_index("date")["daily_return"])
        rows.append({"fund": fund, **m, "n_days": len(grp)})
    out = pd.DataFrame(rows).sort_values("sharpe", ascending=False).reset_index(drop=True)
    return out
