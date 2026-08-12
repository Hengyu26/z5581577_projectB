"""Station 3 - headline sentiment and sector index construction.

The implementation is deliberately self-contained. It uses a VADER-style
lexicon/rule approach with a small finance extension so the build does not need
to download model files. The deployed Streamlit app reads the saved CSV only.
"""
from __future__ import annotations

import math
import re
from collections import Counter

import numpy as np
import pandas as pd

# A compact finance-aware lexicon. Values are VADER-like valence scores on a
# small scale; the final compound score is normalised to [-1, 1].
FINANCE_LEXICON: dict[str, float] = {
    "beat": 2.0, "beats": 2.0, "beating": 2.0, "upgrade": 1.7, "upgraded": 1.7,
    "outperform": 1.8, "surge": 2.2, "surges": 2.2, "rally": 1.8, "rallies": 1.8,
    "gain": 1.2, "gains": 1.2, "growth": 1.1, "record": 1.2, "profit": 1.4,
    "profits": 1.4, "strong": 1.2, "boost": 1.4, "raises": 1.2, "raise": 1.2,
    "bullish": 2.0, "buy": 1.1, "opportunity": 0.9, "positive": 1.0, "rebound": 1.2,
    "recover": 1.1, "recovery": 1.1, "expansion": 1.0, "higher": 0.8,
    "miss": -1.8, "misses": -1.8, "downgrade": -1.8, "downgraded": -1.8,
    "underperform": -1.7, "fall": -1.2, "falls": -1.2, "plunge": -2.3, "plunges": -2.3,
    "slump": -1.8, "loss": -1.4, "losses": -1.4, "weak": -1.2, "cuts": -1.2,
    "cut": -1.2, "lawsuit": -1.5, "probe": -1.3, "investigation": -1.3, "risk": -0.9,
    "risky": -1.0, "bearish": -2.0, "sell": -1.1, "negative": -1.0, "recession": -1.8,
    "inflation": -0.8, "debt": -0.8, "default": -2.2, "bankruptcy": -2.5, "fraud": -2.2,
    "crash": -2.4, "drop": -1.2, "drops": -1.2, "pressure": -0.8, "concern": -0.8,
    "concerns": -0.8, "uncertain": -0.7, "uncertainty": -0.8, "volatile": -0.7,
}
BOOSTERS = {"very": 0.35, "strongly": 0.35, "sharp": 0.30, "sharply": 0.30, "significantly": 0.25, "record": 0.20}
NEGATIONS = {"not", "no", "never", "without", "less", "hardly", "fails", "failed", "fail"}
TOKEN_RE = re.compile(r"[A-Za-z][A-Za-z'-]*")


def tokenise(text: str) -> list[str]:
    return [m.group(0).lower() for m in TOKEN_RE.finditer(str(text))]


def score_text(text: str) -> dict[str, float | int]:
    """Return a VADER-style compound score for one headline."""
    tokens = tokenise(text)
    if not tokens:
        return {"compound": 0.0, "pos_terms": 0, "neg_terms": 0, "matched_terms": 0}
    total = 0.0
    pos_terms = neg_terms = matched = 0
    for i, tok in enumerate(tokens):
        if tok not in FINANCE_LEXICON:
            continue
        val = FINANCE_LEXICON[tok]
        window = tokens[max(0, i - 3):i]
        if any(w in NEGATIONS for w in window):
            val *= -0.75
        if i > 0 and tokens[i - 1] in BOOSTERS:
            val += math.copysign(BOOSTERS[tokens[i - 1]], val)
        total += val
        matched += 1
        if val > 0:
            pos_terms += 1
        elif val < 0:
            neg_terms += 1
    compound = float(np.tanh(total / math.sqrt(max(len(tokens), 1))))
    return {"compound": compound, "pos_terms": pos_terms, "neg_terms": neg_terms, "matched_terms": matched}


def score_headlines(headlines: pd.DataFrame) -> pd.DataFrame:
    """Score each headline row.

    Required columns are title, ticker, sector and trading_date/date. A score of
    zero is neutral, not no information. No casing/punctuation stripping is used
    except tokenisation inside the lexicon matcher.
    """
    df = headlines.copy()
    if "trading_date" not in df.columns and "date" in df.columns:
        df["trading_date"] = df["date"]
    df["trading_date"] = pd.to_datetime(df["trading_date"])
    scores = df["title"].fillna("").apply(score_text).apply(pd.Series)
    out = pd.concat([df.reset_index(drop=True), scores.reset_index(drop=True)], axis=1)
    out["sentiment_index"] = 50 * (out["compound"] + 1)
    out["sentiment_label"] = np.select(
        [out["compound"] > 0.05, out["compound"] < -0.05], ["positive", "negative"], default="neutral"
    )
    return out


def sector_sentiment_index(scores: pd.DataFrame, equity_dates: pd.Series | list | pd.DatetimeIndex | None = None) -> pd.DataFrame:
    """Build a daily equal-weight sector sentiment index.

    No-headline ticker-days are treated as neutral (compound = 0, index = 50).
    This keeps sector averages comparable across time and avoids making low news
    coverage look mechanically fearful or greedy. The signal used in trading is
    a one-trading-day lag of the sector z-score.
    """
    scores = scores.copy()
    scores["trading_date"] = pd.to_datetime(scores["trading_date"])
    ticker_sector = scores[["ticker", "sector"]].drop_duplicates().sort_values(["sector", "ticker"])
    if equity_dates is None:
        dates = pd.DatetimeIndex(sorted(scores["trading_date"].dropna().unique()))
    else:
        dates = pd.DatetimeIndex(pd.to_datetime(equity_dates)).sort_values()

    ticker_day = (scores.groupby(["trading_date", "ticker", "sector"], as_index=False)
                  .agg(compound=("compound", "mean"),
                       sentiment_index=("sentiment_index", "mean"),
                       headline_count=("title", "size"),
                       matched_terms=("matched_terms", "sum")))

    grid = pd.MultiIndex.from_product([dates, ticker_sector["ticker"].tolist()], names=["trading_date", "ticker"]).to_frame(index=False)
    grid = grid.merge(ticker_sector, on="ticker", how="left")
    full = grid.merge(ticker_day, on=["trading_date", "ticker", "sector"], how="left")
    full["compound"] = full["compound"].fillna(0.0)
    full["sentiment_index"] = full["sentiment_index"].fillna(50.0)
    full["headline_count"] = full["headline_count"].fillna(0).astype(int)
    full["matched_terms"] = full["matched_terms"].fillna(0).astype(int)

    sector = (full.groupby(["trading_date", "sector"], as_index=False)
              .agg(compound=("compound", "mean"),
                   sentiment_index=("sentiment_index", "mean"),
                   total_headlines=("headline_count", "sum"),
                   active_tickers=("headline_count", lambda x: int((x > 0).sum())),
                   matched_terms=("matched_terms", "sum")))
    sector = sector.sort_values(["sector", "trading_date"])
    sector["sentiment_z"] = sector.groupby("sector")["sentiment_index"].transform(
        lambda x: (x - x.mean()) / (x.std(ddof=0) if x.std(ddof=0) else 1.0)
    )
    sector["coverage_ratio"] = (sector["active_tickers"] / ticker_sector.groupby("sector")["ticker"].nunique().reindex(sector["sector"]).values).clip(0, 1)
    sector["signal_lag1"] = sector.groupby("sector")["sentiment_z"].shift(1).fillna(0.0)
    sector = sector.rename(columns={"trading_date": "date"})
    return sector


def term_frequency(scores: pd.DataFrame, top_n: int = 20) -> pd.DataFrame:
    """Top finance-lexicon terms matched in the scored corpus."""
    counter: Counter[str] = Counter()
    for text in scores["title"].fillna(""):
        for tok in tokenise(text):
            if tok in FINANCE_LEXICON:
                counter[tok] += 1
    return pd.DataFrame(counter.most_common(top_n), columns=["term", "count"])
