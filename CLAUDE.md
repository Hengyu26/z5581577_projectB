# CLAUDE.md - NewsLens Funds Project B

This file mirrors my project rules for any Claude Code or agentic assistant that opens this folder.

Project: FINS3645 Project B, z5581577_projectB  
Product: NewsLens Funds  
Task: Funds, sentiment analytics and Streamlit app for Data Factory Floor Stations 3-4.

## Working rules

- Work only inside `z5581577_projectB`.
- Preserve official course files unless I explicitly ask for a project-specific note.
- Do not commit raw parquet data or secrets.
- Keep Part B derived and app-readable outputs under `results/`.
- Ensure `streamlit_app.py` loads precomputed CSVs and figures; it must not run slow optimisation or text scoring at runtime.
- Use walk-forward out-of-sample backtests with weights estimated only from data before each rebalance date.
- Lag sentiment signals before they affect portfolio weights.
- Treat crypto as price-only because the supplied news data covers equities only.
- Keep required output filenames unchanged.
- Record important AI assistance and my checks in `ai/prompt_log.md`.

## Quality checks

Before final submission, run:

```bash
python scripts/run_part_b.py
python scripts/check_handin.py
python -m streamlit run streamlit_app.py
```

Then compare the report, app and generated tables for consistency.
