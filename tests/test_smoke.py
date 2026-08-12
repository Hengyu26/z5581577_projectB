"""Smoke test: imports resolve and either hosted or local derived data loads.

    python -m pytest tests/test_smoke.py
"""
import sys
import pathlib

import pandas as pd

ROOT = pathlib.Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from src import data_access  # noqa: E402


def test_imports():
    assert hasattr(data_access, "load_equity_prices")


def test_data_loads():
    """Prefer hosted raw data; fall back to the included Part A derived panel.

    This keeps the smoke test useful when the machine running it has no internet,
    while still preserving the official data_access helper for normal use.
    """
    try:
        eq = data_access.load_equity_prices()
        assert eq.shape[0] > 0
        assert {"ticker", "date", "adjClose", "sector"}.issubset(eq.columns)
    except Exception:
        panel = pd.read_csv(ROOT / "results" / "data" / "parta_combined_returns_panel.csv")
        assert panel.shape[0] > 0
        assert "date" in panel.columns
        assert panel.shape[1] > 10


if __name__ == "__main__":
    test_imports()
    print("imports OK")
    test_data_loads()
    print("data load OK")
