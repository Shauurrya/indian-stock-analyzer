"""Deterministic offline market fixtures for unit tests (zero network calls)."""
import numpy as np
import pandas as pd


def make_trending_history(days: int = 300, start_price: float = 400.0, daily_drift: float = 0.0015, seed: int = 101) -> pd.DataFrame:
    dates = pd.bdate_range("2025-01-01", periods=days)
    rng = np.random.default_rng(seed)
    returns = rng.normal(daily_drift, 0.012, size=days)
    close = start_price * np.cumprod(1.0 + returns)
    return pd.DataFrame(
        {
            "Open": close * 0.995,
            "High": close * 1.012,
            "Low": close * 0.988,
            "Close": close,
            "Volume": rng.integers(500_000, 1_500_000, size=days).astype(float),
        },
        index=dates,
    )


def make_nifty_returns_fixture(days: int = 300, seed: int = 202) -> pd.Series:
    dates = pd.bdate_range("2025-01-01", periods=days)
    rng = np.random.default_rng(seed)
    return pd.Series(rng.normal(0.0005, 0.009, size=days), index=dates)


SAMPLE_CORP_INFO = {
    "sector": "Consumer Defensive",
    "industry": "FMCG",
    "trailingPE": 22.0,
    "priceToBook": 2.5,
    "returnOnEquity": 0.21,
    "debtToEquity": 20.0,  # 0.20x ratio
    "revenueGrowth": 0.14,
    "earningsGrowth": 0.22,
    "dividendYield": 2.8,
}
