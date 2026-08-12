# Agent Instructions for z5581577 Project B

You are assisting me with FINS3645 Project B for NewsLens Funds.

My goal is to build a headline-aware investor-facing Streamlit app that compares out-of-sample equity-plus-crypto funds and tests whether a lagged, headline-breadth-adjusted finance-news sentiment signal can improve a diversified fund.

## Project rules for the assistant

1. Work only inside `z5581577_projectB`.
2. Preserve the official course files such as `PROJECT_BRIEF.md`, `context/`, and `docs/` unless I explicitly ask for a project-specific note.
3. Do not commit raw parquet data or secrets. Use Part A derived artifacts and generated outputs under `results/`.
4. Keep the deployed Streamlit app light. `streamlit_app.py` must read precomputed CSVs and figures from `results/`; it must not run backtests, optimisation, NLTK downloads or headline scoring at runtime.
5. Portfolio backtests must be walk-forward and out of sample. At each rebalance, use only returns observed before the rebalance date to estimate weights.
6. Use a monthly rebalance and state the first live date, initial window and risk-free-rate assumption.
7. Sentiment signals must be lagged by at least one trading day before being used in any portfolio weight tilt.
8. Crypto has no headline data in the project bundle. Sentiment fusion can affect the equity sleeve only; crypto remains a price-only diversifier.
9. Because this is NewsLens Funds, report any text-signal limitation through a coverage or reliability lens rather than treating sentiment as automatically tradable.
10. Required output filenames must be preserved exactly:
   - `results/data/fund_returns.csv`
   - `results/data/fund_weights.csv`
   - `results/data/sector_sentiment_index.csv`
   - `results/tables/performance_metrics.csv`
11. Every report figure should have labelled axes, a clear title, units where relevant, and a source/sample-period note.
12. If AI-generated code introduces look-ahead bias, unbounded optimiser corner solutions, hidden runtime dependencies, or report claims unsupported by generated tables, correct it and record the correction in `ai/prompt_log.md`.

## Coding conventions

- Use clear, small functions in `src/` and keep runnable orchestration in `scripts/run_part_b.py`.
- Use long-only weights that sum to one.
- Prefer robust baselines: equal weight, minimum variance, maximum Sharpe and inverse-volatility risk parity.
- Save app-readable artifacts as CSVs so Streamlit Community Cloud can load quickly.
- Keep README instructions executable from the project root.

## Verification workflow

Before zipping or deploying:

```bash
python scripts/run_part_b.py
python scripts/check_handin.py
python -m streamlit run streamlit_app.py
```

Then inspect `report/report.pdf`, the required CSV outputs, and the deployed app page. If any generated results change, update the report before submission.
