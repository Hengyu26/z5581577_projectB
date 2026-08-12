"""Station 1 helpers for Part B.

Part B is built from the derived Part A artifacts copied into results/data. The
raw parquet files are not committed, which keeps the submission and deployed app
small and follows the project brief.
"""
from __future__ import annotations

import pathlib
import pandas as pd

ROOT = pathlib.Path(__file__).resolve().parent.parent


def load_part_a_returns() -> pd.DataFrame:
    return pd.read_csv(ROOT / "results" / "data" / "parta_combined_returns_panel.csv")


def load_part_a_headlines() -> pd.DataFrame:
    return pd.read_csv(ROOT / "results" / "data" / "parta_aligned_headlines_deduplicated.csv")


def load_part_a_news_daily() -> pd.DataFrame:
    return pd.read_csv(ROOT / "results" / "data" / "parta_news_daily_panel.csv")
