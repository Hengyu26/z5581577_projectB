# NewsLens Funds - FINS3645 Project B

Student: z5581577  
Course: FINS3645 Financial Market Data Design & Analysis  
Part B: Funds, Sentiment & App (Data Factory Floor Stations 3-4)

NewsLens Funds is a headline-aware multi-asset investment app. It reuses the z5581577 Part A data foundation, builds walk-forward out-of-sample equity-plus-crypto funds, scores equity news headlines into a sector sentiment index, and tests whether a headline-breadth-adjusted news overlay can improve a diversified fund without hiding model risk.

## What I built

- Combined Equal Weight fund
- Combined Minimum Variance fund
- Combined Maximum Sharpe fund
- Combined NewsLens Risk Parity fund
- Combined NewsLens Breadth-Sentiment overlay
- Finance-aware headline sentiment index by sector
- Headline breadth reliability coverage for the sentiment signal
- Streamlit app that loads precomputed results only

## Modelling design

The backtest uses a 252-trading-day initial estimation window and monthly walk-forward rebalancing. At each rebalance, portfolio weights are estimated only from returns observed before the rebalance date and then held over the following observed month. The Sharpe ratio assumes a zero risk-free rate for transparency.

The sentiment model is a compact VADER-style finance lexicon. Headlines are scored, rescaled to a 0-100 Fear & Greed style index, equal-weighted across tickers within each sector, and lagged by one trading day before any portfolio use. The NewsLens overlay also down-weights sentiment signals when a sector has thin headline coverage.

Crypto is price-only in the project dataset. It appears in the multi-asset funds as a diversifier, but it is not directly sentiment-scored.

## How to reproduce locally

From the project root:

```bash
python -m pip install -r requirements.txt -r requirements-dev.txt
python scripts/run_part_b.py
python scripts/check_handin.py
python -m streamlit run streamlit_app.py
```

The `python -m streamlit` command is recommended on Windows because the `streamlit` executable may not be on PATH.

## Required output files

The required Project B files are generated and committed under `results/`:

- `results/data/fund_returns.csv`
- `results/data/fund_weights.csv`
- `results/data/sector_sentiment_index.csv`
- `results/tables/performance_metrics.csv`

The app reads these files directly. It does not recompute portfolio backtests or rescore headlines at runtime.

## Report

- Editable source: `report/report.docx`
- Submitted PDF: `report/report.pdf`

## Deployment notes

This folder should be pushed as its own GitHub repository. The Streamlit app entrypoint is:

```text
streamlit_app.py
```

Before hand-in, make the GitHub repository public and submit both the public repository link and the live Streamlit Community Cloud URL alongside the Moodle zip.

## AI workflow

The prompt log and AI-use notes are kept in `ai/`. The agent instructions are in `AGENTS.md`. I used AI support for code drafting, debugging, report structuring and app polishing, but I checked the backtest assumptions, look-ahead rules, required filenames, Streamlit runtime design and final output consistency.
