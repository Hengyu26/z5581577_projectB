"""Reproduce NewsLens Funds Part B results.

Run from the project root:

    python scripts/run_part_b.py

The script uses the derived Part A data foundation copied into results/data/.
It builds out-of-sample combined equity-plus-crypto funds, creates a
headline-breadth-adjusted sector sentiment index, saves app-readable CSVs, and generates
report exhibits.
"""
from __future__ import annotations

import pathlib
import sys

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parent.parent))

import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
import matplotlib.pyplot as plt  # noqa: E402
from cycler import cycler  # noqa: E402

from src.etl import load_part_a_returns, load_part_a_headlines  # noqa: E402
from src.portfolios import BacktestConfig, backtest_fund, metrics_table, prepare_returns  # noqa: E402
from src.sentiment import score_headlines, sector_sentiment_index, term_frequency  # noqa: E402
from src.fusion import build_coverage_aware_sector_signal, make_coverage_sentiment_adjuster  # noqa: E402

ROOT = pathlib.Path(__file__).resolve().parent.parent
RESULTS = ROOT / "results"
DATA_DIR = RESULTS / "data"
TABLE_DIR = RESULTS / "tables"
FIGURE_DIR = RESULTS / "figures"
SOURCE_NOTE = "Source: FINS3645 Part A derived NewsLens panels | Sample: 2020-2023"
plt.rcParams["axes.prop_cycle"] = cycler(color=["#2563EB", "#14B8A6", "#64748B", "#7C3AED", "#0891B2", "#CA8A04"] )


def ensure_dirs() -> None:
    for path in (DATA_DIR, TABLE_DIR, FIGURE_DIR):
        path.mkdir(parents=True, exist_ok=True)


def savefig(path: pathlib.Path, note: str = SOURCE_NOTE) -> None:
    fig = plt.gcf()
    fig.text(0.01, 0.012, note, ha="left", va="bottom", fontsize=8, color="dimgray")
    plt.tight_layout(rect=[0, 0.07, 1, 0.96])
    fig.savefig(path, dpi=180, bbox_inches="tight")
    plt.close(fig)


def asset_universes(returns: pd.DataFrame) -> tuple[list[str], list[str], list[str]]:
    cols = [c for c in returns.columns if c != "date"]
    crypto = [c for c in cols if c.endswith("-USD")]
    equities = [c for c in cols if c not in crypto]
    return equities, crypto, cols


def make_sector_map(headlines: pd.DataFrame) -> dict[str, str]:
    return dict(headlines[["ticker", "sector"]].drop_duplicates().values)


def latest_holdings(weights: pd.DataFrame) -> pd.DataFrame:
    rows = []
    for fund, grp in weights.groupby("fund"):
        last_date = grp["rebalance_date"].max()
        last = grp[grp["rebalance_date"] == last_date].sort_values("weight", ascending=False).copy()
        last["rank"] = range(1, len(last) + 1)
        rows.append(last.head(12))
    return pd.concat(rows, ignore_index=True)


def plot_growth(fund_returns: pd.DataFrame) -> None:
    pivot = fund_returns.pivot(index="date", columns="fund", values="growth_of_1").sort_index()
    fig, ax = plt.subplots(figsize=(9.2, 5.4))
    pivot.plot(ax=ax, linewidth=1.8)
    ax.set_title("Headline-aware diversification produced a steadier growth path")
    ax.set_ylabel("Growth of $1")
    ax.set_xlabel("Out-of-sample date")
    ax.grid(axis="y", alpha=0.25)
    ax.legend(loc="upper left", fontsize=8)
    savefig(FIGURE_DIR / "figure_1_growth_of_1_by_fund.png")


def plot_drawdown(fund_returns: pd.DataFrame) -> None:
    selected = ["Combined NewsLens Risk Parity", "Combined NewsLens Breadth-Sentiment", "Combined Minimum Variance"]
    sub = fund_returns[fund_returns["fund"].isin(selected)]
    pivot = sub.pivot(index="date", columns="fund", values="drawdown").sort_index()
    fig, ax = plt.subplots(figsize=(9.2, 5.0))
    pivot.plot(ax=ax, linewidth=1.8)
    ax.set_title("Drawdown control remains the central product risk")
    ax.set_ylabel("Drawdown")
    ax.set_xlabel("Out-of-sample date")
    ax.yaxis.set_major_formatter(lambda x, pos: f"{x:.0%}")
    ax.grid(axis="y", alpha=0.25)
    ax.legend(loc="lower left", fontsize=8)
    savefig(FIGURE_DIR / "figure_2_drawdowns_selected_funds.png")


def plot_weights(weights: pd.DataFrame) -> None:
    asset_class = weights.groupby(["rebalance_date", "fund", "asset_class"], as_index=False)["weight"].sum()
    selected = asset_class[asset_class["fund"].isin(["Combined NewsLens Risk Parity", "Combined Maximum Sharpe", "Combined Minimum Variance"])]
    fig, ax = plt.subplots(figsize=(9.2, 5.0))
    for fund, grp in selected.groupby("fund"):
        crypto = grp[grp["asset_class"] == "Crypto"].sort_values("rebalance_date")
        ax.plot(pd.to_datetime(crypto["rebalance_date"]), crypto["weight"], label=fund, linewidth=1.8)
    ax.set_title("Crypto exposure is an output of the optimiser, not a fixed allocation")
    ax.set_ylabel("Crypto allocation")
    ax.set_xlabel("Rebalance date")
    ax.yaxis.set_major_formatter(lambda x, pos: f"{x:.0%}")
    ax.grid(axis="y", alpha=0.25)
    ax.legend(fontsize=8)
    savefig(FIGURE_DIR / "figure_3_crypto_weight_over_time.png")


def plot_sharpe(metrics: pd.DataFrame) -> None:
    data = metrics.sort_values("sharpe")
    fig, ax = plt.subplots(figsize=(8.6, 4.8))
    ax.barh(data["fund"], data["sharpe"])
    ax.set_title("Risk-normalised returns favour simple diversified rules")
    ax.set_xlabel("Annualised Sharpe ratio, rf = 0")
    ax.grid(axis="x", alpha=0.25)
    savefig(FIGURE_DIR / "figure_4_sharpe_by_fund.png")


def plot_sentiment(sector_index: pd.DataFrame) -> None:
    highlight = ["Tech", "Consumer", "Energy", "Healthcare"]
    pivot = sector_index[sector_index["sector"].isin(highlight)].pivot(index="date", columns="sector", values="sentiment_index")
    pivot = pivot.sort_index().rolling(21, min_periods=5).mean()
    fig, ax = plt.subplots(figsize=(9.2, 5.0))
    pivot.plot(ax=ax, linewidth=1.8)
    ax.axhline(50, color="black", linewidth=0.8, alpha=0.35)
    ax.set_title("Sector tone moves around a neutral 50 benchmark")
    ax.set_ylabel("Fear & Greed style index (0 fear, 100 greed)")
    ax.set_xlabel("Date")
    ax.grid(axis="y", alpha=0.25)
    ax.legend(fontsize=8)
    savefig(FIGURE_DIR / "figure_5_sector_sentiment_index.png")


def plot_coverage(sector_index: pd.DataFrame) -> None:
    cov = sector_index.groupby("sector", as_index=False).agg(
        mean_coverage=("coverage_ratio", "mean"),
        mean_headlines=("total_headlines", "mean"),
        observations=("date", "count"),
    ).sort_values("mean_coverage", ascending=True)
    cov.to_csv(TABLE_DIR / "sector_sentiment_coverage_reliability.csv", index=False)
    fig, ax = plt.subplots(figsize=(8.5, 5.0))
    ax.barh(cov["sector"], cov["mean_coverage"])
    ax.set_title("Headline breadth determines sentiment reliability")
    ax.set_xlabel("Average share of sector tickers with news")
    ax.xaxis.set_major_formatter(lambda x, pos: f"{x:.0%}")
    ax.grid(axis="x", alpha=0.25)
    savefig(FIGURE_DIR / "figure_6_coverage_reliability_by_sector.png")


def plot_fusion(metrics: pd.DataFrame) -> None:
    base = metrics[metrics["fund"] == "Combined NewsLens Risk Parity"].iloc[0]
    tilted = metrics[metrics["fund"] == "Combined NewsLens Breadth-Sentiment"].iloc[0]
    comp = pd.DataFrame({
        "Metric": ["Annualised return", "Volatility", "Sharpe", "Max drawdown"],
        "NewsLens Risk Parity": [base["annualised_return"], base["annualised_volatility"], base["sharpe"], base["max_drawdown"]],
        "Breadth-Sentiment Overlay": [tilted["annualised_return"], tilted["annualised_volatility"], tilted["sharpe"], tilted["max_drawdown"]],
    })
    comp.to_csv(TABLE_DIR / "sentiment_fusion_comparison.csv", index=False)
    fig, ax = plt.subplots(figsize=(8.6, 4.7))
    bar_data = comp[comp["Metric"].isin(["Annualised return", "Volatility", "Max drawdown"])].set_index("Metric")
    bar_data.plot(kind="bar", ax=ax)
    ax.set_title("Headline-breadth-adjusted sentiment changed risk more than return")
    ax.set_ylabel("Value")
    ax.yaxis.set_major_formatter(lambda x, pos: f"{x:.0%}")
    ax.grid(axis="y", alpha=0.25)
    ax.legend(fontsize=8)
    savefig(FIGURE_DIR / "figure_7_fusion_before_after.png")


def plot_risk_return(metrics: pd.DataFrame) -> None:
    fig, ax = plt.subplots(figsize=(8.0, 5.0))
    ax.scatter(metrics["annualised_volatility"], metrics["annualised_return"], s=90)
    for _, row in metrics.iterrows():
        label = row["fund"].replace("Combined ", "")
        ax.annotate(label, (row["annualised_volatility"], row["annualised_return"]), textcoords="offset points", xytext=(6, 5), fontsize=8)
    ax.set_title("Higher return required accepting more realised volatility")
    ax.set_xlabel("Annualised volatility")
    ax.set_ylabel("Annualised return")
    ax.xaxis.set_major_formatter(lambda x, pos: f"{x:.0%}")
    ax.yaxis.set_major_formatter(lambda x, pos: f"{x:.0%}")
    ax.grid(alpha=0.25)
    savefig(FIGURE_DIR / "figure_8_risk_return_scatter.png")


def main() -> None:
    ensure_dirs()
    returns_raw = load_part_a_returns()
    headlines = load_part_a_headlines()
    returns = prepare_returns(returns_raw)
    equities, crypto, combined = asset_universes(returns_raw)
    sector_map = make_sector_map(headlines)

    headline_scores = score_headlines(headlines)
    headline_scores.to_csv(DATA_DIR / "headline_sentiment_scores.csv", index=False)
    sector_index = sector_sentiment_index(headline_scores, equity_dates=returns.index)
    sector_index.to_csv(DATA_DIR / "sector_sentiment_index.csv", index=False)
    term_frequency(headline_scores, top_n=25).to_csv(TABLE_DIR / "sentiment_term_frequency.csv", index=False)

    coverage_signal = build_coverage_aware_sector_signal(sector_index)
    adjuster = make_coverage_sentiment_adjuster(coverage_signal, sector_map, strength=0.22)

    config = BacktestConfig(initial_window=252, max_weight=0.12)
    specs = [
        ("Combined Equal Weight", "Equal Weight", combined, None),
        ("Combined Minimum Variance", "Minimum Variance", combined, None),
        ("Combined Maximum Sharpe", "Maximum Sharpe", combined, None),
        ("Combined NewsLens Risk Parity", "Risk Parity", combined, None),
        ("Combined NewsLens Breadth-Sentiment", "Risk Parity", combined, adjuster),
    ]

    all_returns, all_weights = [], []
    for name, method, universe, sentiment in specs:
        fund_returns, fund_weights = backtest_fund(returns_raw, name, method, universe=universe, config=config, sentiment_adjuster=sentiment)
        all_returns.append(fund_returns)
        all_weights.append(fund_weights)
    fund_returns = pd.concat(all_returns, ignore_index=True)
    fund_weights = pd.concat(all_weights, ignore_index=True)
    fund_weights["sector"] = fund_weights["asset"].map(sector_map).fillna("Crypto")

    metrics = metrics_table(fund_returns)
    metrics["initial_window_days"] = config.initial_window
    metrics["first_live_date"] = fund_returns["date"].min()
    metrics["rebalance_frequency"] = "Monthly, first observed equity trading day"
    metrics["risk_free_rate"] = 0.0

    fund_returns.to_csv(DATA_DIR / "fund_returns.csv", index=False)
    fund_weights.to_csv(DATA_DIR / "fund_weights.csv", index=False)
    metrics.to_csv(TABLE_DIR / "performance_metrics.csv", index=False)
    latest_holdings(fund_weights).to_csv(TABLE_DIR / "current_holdings_top12.csv", index=False)

    asset_class_weights = fund_weights.groupby(["rebalance_date", "fund", "asset_class"], as_index=False)["weight"].sum()
    asset_class_weights.to_csv(TABLE_DIR / "asset_class_weights_over_time.csv", index=False)
    sector_weights = (fund_weights[fund_weights["asset_class"] == "Equity"]
                      .groupby(["rebalance_date", "fund", "sector"], as_index=False)["weight"].sum())
    sector_weights.to_csv(TABLE_DIR / "sector_weights_over_time.csv", index=False)

    plot_growth(fund_returns)
    plot_drawdown(fund_returns)
    plot_weights(fund_weights)
    plot_sharpe(metrics)
    plot_sentiment(sector_index)
    plot_coverage(sector_index)
    plot_fusion(metrics)
    plot_risk_return(metrics)

    formatted = metrics.copy()
    for col in ["annualised_return", "annualised_volatility", "max_drawdown"]:
        formatted[col] = formatted[col].map(lambda x: f"{x:.2%}")
    formatted["sharpe"] = formatted["sharpe"].map(lambda x: f"{x:.2f}")
    formatted.to_csv(TABLE_DIR / "performance_metrics_formatted.csv", index=False)

    print("Generated NewsLens Funds Part B results")
    print(metrics[["fund", "annualised_return", "annualised_volatility", "sharpe", "max_drawdown"]].to_string(index=False))
    print(f"Outputs saved under {RESULTS.relative_to(ROOT)}")


if __name__ == "__main__":
    main()
