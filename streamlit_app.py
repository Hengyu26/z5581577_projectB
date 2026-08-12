"""NewsLens Funds - Streamlit investor app.

The deployed app is intentionally light: it reads precomputed artifacts from
results/ and does not run sentiment scoring or portfolio optimisation at runtime.
"""
from __future__ import annotations

import pathlib

import pandas as pd
import streamlit as st

ROOT = pathlib.Path(__file__).resolve().parent
DATA_DIR = ROOT / "results" / "data"
TABLE_DIR = ROOT / "results" / "tables"
FIGURE_DIR = ROOT / "results" / "figures"

st.set_page_config(page_title="NewsLens Funds", layout="wide")

st.markdown(
    """
    <style>
    .stTabs [data-baseweb="tab-list"] button [data-testid="stMarkdownContainer"] p {
        color: #1F2937;
    }
    .stTabs [aria-selected="true"] {
        color: #2563EB !important;
        border-bottom-color: #2563EB !important;
    }
    div[data-testid="stMetric"] {
        background-color: #F5F8FF;
        border: 1px solid #D8E6FF;
        border-radius: 10px;
        padding: 10px;
    }
    </style>
    """,
    unsafe_allow_html=True,
)


@st.cache_data(show_spinner=False)
def load_csv(path: pathlib.Path) -> pd.DataFrame:
    df = pd.read_csv(path)
    for col in ["date", "rebalance_date", "first_live_date"]:
        if col in df.columns:
            df[col] = pd.to_datetime(df[col])
    return df


@st.cache_data(show_spinner=False)
def load_artifacts():
    return {
        "returns": load_csv(DATA_DIR / "fund_returns.csv"),
        "weights": load_csv(DATA_DIR / "fund_weights.csv"),
        "metrics": load_csv(TABLE_DIR / "performance_metrics.csv"),
        "sentiment": load_csv(DATA_DIR / "sector_sentiment_index.csv"),
        "holdings": load_csv(TABLE_DIR / "current_holdings_top12.csv"),
        "fusion": load_csv(TABLE_DIR / "sentiment_fusion_comparison.csv"),
        "coverage": load_csv(TABLE_DIR / "sector_sentiment_coverage_reliability.csv"),
    }


def fmt_pct(x: float) -> str:
    return f"{x:.2%}"


def fmt_num(x: float) -> str:
    return f"{x:.2f}"


def main() -> None:
    art = load_artifacts()
    fund_returns = art["returns"]
    weights = art["weights"]
    metrics = art["metrics"]
    sentiment = art["sentiment"]
    holdings = art["holdings"]
    fusion = art["fusion"]
    coverage = art["coverage"]

    st.title("NewsLens Funds")
    st.caption(
        "Headline-aware equity-plus-crypto funds with a headline-breadth-adjusted finance-news sentiment layer. "
        "All backtests and text scoring are precomputed from the submitted results/ folder."
    )

    top = metrics.sort_values("sharpe", ascending=False).iloc[0]
    c1, c2, c3, c4 = st.columns(4)
    c1.metric("Best Sharpe fund", top["fund"])
    c2.metric("Sharpe", fmt_num(top["sharpe"]))
    c3.metric("Annualised return", fmt_pct(top["annualised_return"]))
    c4.metric("Max drawdown", fmt_pct(top["max_drawdown"]))

    tab_compare, tab_factsheet, tab_trust, tab_alloc, tab_method = st.tabs([
        "Fund comparison", "Fund fact sheet", "Headline signal lab", "Allocation sandbox", "Method notes"
    ])

    with tab_compare:
        st.subheader("Out-of-sample fund comparison")
        st.write(
            "Weights are re-estimated monthly using only information available before each rebalance date. "
            "The table therefore shows a tradable out-of-sample record, not a full-sample fit."
        )
        display = metrics[["fund", "annualised_return", "annualised_volatility", "sharpe", "max_drawdown", "n_days"]].copy()
        st.dataframe(display.style.format({
            "annualised_return": "{:.2%}",
            "annualised_volatility": "{:.2%}",
            "sharpe": "{:.2f}",
            "max_drawdown": "{:.2%}",
        }), width="stretch")
        st.image(str(FIGURE_DIR / "figure_1_growth_of_1_by_fund.png"), caption="Growth of $1 by fund")
        st.image(str(FIGURE_DIR / "figure_4_sharpe_by_fund.png"), caption="Sharpe ratio comparison")
        st.image(str(FIGURE_DIR / "figure_8_risk_return_scatter.png"), caption="Risk-return map")

    with tab_factsheet:
        st.subheader("Fund fact sheet")
        fund = st.selectbox("Choose a fund", metrics["fund"].tolist(), index=0)
        row = metrics[metrics["fund"] == fund].iloc[0]
        a, b, c, d = st.columns(4)
        a.metric("Annualised return", fmt_pct(row["annualised_return"]))
        b.metric("Volatility", fmt_pct(row["annualised_volatility"]))
        c.metric("Sharpe", fmt_num(row["sharpe"]))
        d.metric("Max drawdown", fmt_pct(row["max_drawdown"]))
        chart_data = fund_returns[fund_returns["fund"] == fund].set_index("date")[["growth_of_1", "drawdown"]]
        st.line_chart(chart_data[["growth_of_1"]])
        st.line_chart(chart_data[["drawdown"]])
        st.write("Latest top holdings")
        h = holdings[holdings["fund"] == fund][["rank", "asset", "asset_class", "sector", "weight"]]
        st.dataframe(h.style.format({"weight": "{:.2%}"}), width="stretch")
        st.image(str(FIGURE_DIR / "figure_2_drawdowns_selected_funds.png"), caption="Drawdown comparison")
        st.image(str(FIGURE_DIR / "figure_3_crypto_weight_over_time.png"), caption="Crypto allocation over time")

    with tab_trust:
        st.subheader("Headline signal lab")
        st.write(
            "Headlines are scored offline, converted to a 0-100 Fear & Greed style index, and lagged before use. "
            "NewsLens also measures whether each sector has enough headline coverage to make the signal credible."
        )
        sectors = sorted(sentiment["sector"].dropna().unique())
        default = [s for s in ["Tech", "Consumer", "Energy", "Healthcare"] if s in sectors]
        chosen = st.multiselect("Sectors", sectors, default=default)
        sent = sentiment[sentiment["sector"].isin(chosen)].pivot(index="date", columns="sector", values="sentiment_index").sort_index()
        st.line_chart(sent.rolling(21, min_periods=5).mean())
        st.image(str(FIGURE_DIR / "figure_5_sector_sentiment_index.png"), caption="Smoothed sector sentiment index")
        st.write("Headline breadth reliability by sector")
        st.dataframe(coverage.style.format({"mean_coverage": "{:.1%}", "mean_headlines": "{:.1f}"}), width="stretch")
        st.image(str(FIGURE_DIR / "figure_6_coverage_reliability_by_sector.png"), caption="Headline breadth reliability")
        st.write("Base versus headline-breadth-adjusted overlay")
        fusion_display = fusion.copy()
        for c in [col for col in fusion_display.columns if col != "Metric"]:
            fusion_display[c] = [fmt_num(v) if metric == "Sharpe" else fmt_pct(v) for metric, v in zip(fusion_display["Metric"], fusion_display[c])]
        st.dataframe(fusion_display, width="stretch")
        st.image(str(FIGURE_DIR / "figure_7_fusion_before_after.png"), caption="Fusion before-vs-after result")

    with tab_alloc:
        st.subheader("Allocation sandbox across finished funds")
        st.write(
            "Set a hypothetical allocation across the precomputed funds. The app combines realised out-of-sample daily returns; "
            "it does not invent forward-looking forecasts."
        )
        selected_funds = st.multiselect("Funds to include", metrics["fund"].tolist(), default=metrics["fund"].head(3).tolist())
        if selected_funds:
            raw = []
            cols = st.columns(len(selected_funds))
            for col, f in zip(cols, selected_funds):
                raw.append(col.slider(f, 0, 100, int(100 / len(selected_funds))))
            total = sum(raw)
            if total == 0:
                st.warning("Choose at least one non-zero allocation.")
            else:
                alloc = {f: w / total for f, w in zip(selected_funds, raw)}
                wide = fund_returns[fund_returns["fund"].isin(selected_funds)].pivot(index="date", columns="fund", values="daily_return").fillna(0.0)
                port = sum(wide[f] * alloc[f] for f in selected_funds)
                growth = (1 + port).cumprod()
                dd = growth / growth.cummax() - 1
                st.metric("Final growth of $1", f"${growth.iloc[-1]:.2f}")
                st.metric("Allocation max drawdown", fmt_pct(dd.min()))
                st.line_chart(pd.DataFrame({"allocation_growth": growth}))
                st.json({k: f"{v:.1%}" for k, v in alloc.items()})

    with tab_method:
        st.subheader("Model design and safeguards")
        st.markdown(
            """
            - Universe: 50 equities and 10 crypto assets from the z5581577 Part A combined return panel.
            - Backtest: monthly walk-forward out-of-sample with a 252-trading-day initial window.
            - Optimisation: equal weight, long-only minimum variance, long-only maximum Sharpe and inverse-volatility risk parity.
            - Sentiment: finance-aware headline scoring is precomputed; no text model is run inside the deployed app.
            - Coverage overlay: the sentiment tilt is weaker when sector headline coverage is thin.
            - Crypto: no direct sentiment score is assigned because the provided headlines cover equities only.
            - Limitation: headline tone is a noisy proxy, so the app presents it as a monitored risk overlay rather than a return promise.
            """
        )
        st.write("Required artifact check")
        st.code("results/data/fund_returns.csv\nresults/data/fund_weights.csv\nresults/data/sector_sentiment_index.csv\nresults/tables/performance_metrics.csv")


if __name__ == "__main__":
    main()
