"""
Risk analysis.
Metrics: 30-day rolling std (annualised), max drawdown (1yr), beta vs Nifty 50 (^NSEI).
Missing metrics contribute neutral baseline 50.0 and report risk_completeness_pct.
DISCLAIMER: For analysis only.
"""
import logging
import threading
from typing import Optional

import numpy as np
import pandas as pd

from ..data.cache import get_cache

logger = logging.getLogger(__name__)

NIFTY50_TICKER = "^NSEI"
_nifty_ret_mem: Optional[pd.Series] = None
_nifty_lock = threading.Lock()

NEUTRAL_SCORE = 50.0
EXPECTED_RISK_COMPONENTS = 3


def _get_nifty_returns(period: str = "2y") -> Optional[pd.Series]:
    """Thread-safe Nifty 50 daily returns fetch, cached in memory + disk."""
    global _nifty_ret_mem
    with _nifty_lock:
        if _nifty_ret_mem is not None:
            return _nifty_ret_mem

        cache = get_cache()
        cached = cache.get("nifty50_daily_returns_2y")
        if cached is not None:
            _nifty_ret_mem = cached
            return _nifty_ret_mem

        try:
            import yfinance as yf  # type: ignore
            df = yf.Ticker(NIFTY50_TICKER).history(period=period, auto_adjust=True, timeout=15)
            if df is None or df.empty:
                return None
            close = df["Close"].astype(float)
            if close.index.tz is not None:
                close.index = close.index.tz_localize(None)
            ret = close.pct_change().dropna()
            _nifty_ret_mem = ret
            cache.set("nifty50_daily_returns_2y", ret)
            return ret
        except Exception as e:
            logger.debug(f"[risk] Nifty fetch error: {e}")
            return None


def _safe(val, default=None) -> Optional[float]:
    try:
        if val is None:
            return default
        v = float(val)
        return v if np.isfinite(v) else default
    except Exception:
        return default


def compute_risk(history: pd.DataFrame, nifty_returns: Optional[pd.Series] = None) -> dict:
    """
    Given an OHLCV DataFrame, compute risk metrics:
      volatility_30d (%), max_drawdown_1y (%), beta, risk_score (0-100), risk_completeness_pct.
    """
    result = {
        "volatility_30d": None,
        "max_drawdown_1y": None,
        "beta": None,
        "risk_present": 0,
        "risk_expected": EXPECTED_RISK_COMPONENTS,
        "risk_completeness_pct": 0.0,
        "risk_score": NEUTRAL_SCORE,
    }

    if history is None or len(history) < 30:
        return result

    close = history["Close"].astype(float)
    daily_ret = close.pct_change().dropna()

    try:
        vol_30 = _safe(daily_ret.tail(30).std() * np.sqrt(252) * 100.0)
        if vol_30 is not None:
            result["volatility_30d"] = round(vol_30, 2)
    except Exception as e:
        logger.debug(f"[risk] Volatility calc error: {e}")

    try:
        last_252 = close.tail(252)
        roll_max = last_252.cummax()
        drawdown = (last_252 - roll_max) / roll_max
        mdd = _safe(drawdown.min() * 100.0)
        if mdd is not None:
            result["max_drawdown_1y"] = round(mdd, 2)
    except Exception as e:
        logger.debug(f"[risk] Drawdown calc error: {e}")

    try:
        nifty_ret = nifty_returns if nifty_returns is not None else _get_nifty_returns()
        if nifty_ret is not None and len(nifty_ret) > 20:
            aligned = pd.DataFrame({"stock": daily_ret, "nifty": nifty_ret}).dropna()
            if len(aligned) > 20:
                var = float(aligned["nifty"].var())
                if var > 0:
                    cov = float(aligned["stock"].cov(aligned["nifty"]))
                    beta = _safe(cov / var)
                    if beta is not None:
                        result["beta"] = round(beta, 3)
    except Exception as e:
        logger.debug(f"[risk] Beta calc error: {e}")

    score_parts = []

    vol = result["volatility_30d"]
    if vol is not None:
        if vol < 18:
            score_parts.append(90)
        elif vol < 26:
            score_parts.append(72)
        elif vol < 38:
            score_parts.append(50)
        else:
            score_parts.append(22)

    mdd = result["max_drawdown_1y"]
    if mdd is not None:
        if mdd > -10:
            score_parts.append(90)
        elif mdd > -20:
            score_parts.append(72)
        elif mdd > -35:
            score_parts.append(45)
        else:
            score_parts.append(20)

    beta = result["beta"]
    if beta is not None:
        if 0.5 <= beta <= 1.0:
            score_parts.append(88)
        elif 1.0 < beta <= 1.25:
            score_parts.append(68)
        elif beta < 0.5:
            score_parts.append(72)
        else:
            score_parts.append(35)

    present = len(score_parts)
    missing = max(EXPECTED_RISK_COMPONENTS - present, 0)
    total_pts = sum(score_parts) + missing * NEUTRAL_SCORE

    result["risk_present"] = present
    result["risk_expected"] = EXPECTED_RISK_COMPONENTS
    result["risk_completeness_pct"] = round(present / EXPECTED_RISK_COMPONENTS * 100.0, 1)
    result["risk_score"] = round(total_pts / EXPECTED_RISK_COMPONENTS, 2)
    return result
