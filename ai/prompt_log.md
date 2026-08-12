# AI Workflow Log - FINS3645 Project B - z5581577

## Entry 1 - Project orientation

**What I asked:** I asked the assistant to read my z5581577 Project A outputs and the Project B requirements, then propose a Part B direction that would not simply copy another fund app.

**What AI helped with:** The assistant identified the required outputs: out-of-sample combined equity-plus-crypto funds, performance fact sheets, sector sentiment index, a fusion extension, Streamlit app, public GitHub repository and live Streamlit URL.

**What I checked:** I kept the Part A theme as NewsLens Funds, so the Part B extension needed to focus on headline coverage and signal reliability rather than only chasing higher returns.

## Entry 2 - Portfolio backtest design

**What I asked:** I asked for a reproducible walk-forward backtest using my Part A combined return panel.

**What AI helped with:** The assistant drafted the portfolio modules and `scripts/run_part_b.py` with Equal Weight, Minimum Variance, Maximum Sharpe, NewsLens Risk Parity and a headline-breadth-adjusted sentiment overlay.

**What I checked:** I checked that the model uses only returns available before each monthly rebalance date, starts after a 252-trading-day initial window, and applies weights to the next observed month only.

## Entry 3 - Sentiment model and coverage adjustment

**What I asked:** I asked for a sentiment workflow that follows the course logic but stays lightweight enough for Streamlit Cloud.

**What AI helped with:** The assistant built a compact finance-aware lexicon scorer, converted headline scores to a 0-100 sector Fear & Greed style index, treated no-headline ticker-days as neutral, and lagged the sector signal by one trading day.

**What I checked:** I confirmed that the NewsLens overlay down-weights sentiment when sector coverage is thin, and that crypto is not directly scored because the news data covers equities only.

## Entry 4 - Streamlit app

**What I asked:** I asked the assistant to turn the generated results into a lightweight investor-facing app.

**What AI helped with:** The assistant rewrote `streamlit_app.py` with tabs for fund comparison, fund fact sheets, sentiment reliability, allocation sandbox and method notes.

**What I checked:** I confirmed that the app reads `results/` artifacts and does not import NLTK, run backtests, or rescore the headlines at runtime.

## Entry 5 - Report and verification

**What I asked:** I asked for a report that integrates the generated tables, figures and NewsLens product framing.

**What AI helped with:** The assistant generated `report/report.docx` and `report/report.pdf`, including required exhibits, interpretations, extension discussion and critical recommendations.

**What I checked:** I ran `python scripts/run_part_b.py` and `python scripts/check_handin.py`, inspected the required CSVs, and checked that report claims match the generated tables.
