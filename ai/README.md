# AI workflow pack - z5581577 Project B

This folder records how I used AI assistance for NewsLens Funds, FINS3645 Project B.

## Files retained for hand-in

- `prompt_log.md`: my final AI workflow record for this project.

The original starter template is not needed in the final submission because the real prompt log has been completed.

## What AI helped with

I used AI assistance to help inspect the Project B requirements, adapt the Part A NewsLens foundation, draft the portfolio backtest functions, structure the sentiment scoring workflow, build the Streamlit app interface, and polish the written report.

## What I checked myself

I checked the core modelling assumptions before hand-in:

- the backtest uses only information available before each rebalance date;
- the first live date begins after the initial 252-trading-day estimation window;
- sentiment is lagged before it affects portfolio weights;
- crypto is not directly sentiment-scored because the provided headlines cover equities only;
- the app reads precomputed `results/` artifacts and does not run heavy modelling on Streamlit Cloud;
- the required filenames are present for the app and marker checks.

## Final verification

Before submission I ran `python scripts/run_part_b.py`, `python scripts/check_handin.py`, and a local Streamlit app test. I also checked that the report numbers matched the generated performance tables and figures.
