"""
Technical analysis using pure pandas/numpy (zero C/LLVM dependencies, Vercel-safe).
Indicators: SMA50/200 (golden/death cross), RSI(14), MACD(12,26,9),
            Bollinger Bands(20,2), Volume trend, 52-week hi/lo, Momentum (1m/3m/6m).
Missing metrics contribute neutral baseline 50.0; reports tech_completeness_pct.
DISCLAIMER: For analysis only.
"""
import logging
from typing import Optional

import numpy as np
import pandas as pd

logger = logging.getLogger(__name__)

NEUTRAL_SCORE = 50.0
EXPECTED_TECH_COMPONENTS = 7


def _safe(val, default=None) -> Optional[float]:
    try:
        if val is None:
            return default
        v = float(val)
        return v if np.isfinite(v) else default
    except Exception:
        return default


def calc_rsi(close: pd.Series, length: int = 14) -> pd.Series:
    """Wilder's RSI(14), matching pandas_ta.rsi numerically."""
    delta = close.diff()
    gain = delta.clip(lower=0.0)
    loss = (-delta).clip(lower=0.0)
    avg_gain = gain.ewm(alpha=1.0 / length, min_periods=length, adjust=False).mean()
    avg_loss = loss.ewm(alpha=1.0 / length, min_periods=length, adjust=False).mean()
    rs = avg_gain / avg_loss.replace(0.0, np.nan)
    return 100.0 - (100.0 / (1.0 + rs))


def calc_macd(close: pd.Series, fast: int = 12, slow: int = 26, signal: int = 9):
    """MACD(12, 26, 9), matching pandas_ta.macd numerically."""
    ema_fast = close.ewm(span=fast, adjust=False).mean()
    ema_slow = close.ewm(span=slow, adjust=False).mean()
    macd_line = ema_fast - ema_slow
    signal_line = macd_line.ewm(span=signal, adjust=False).mean()
    hist = macd_line - signal_line
    return macd_line, hist, signal_line


def calc_bbands(close: pd.Series, length: int = 20, std: float = 2.0):
    """Bollinger Bands(20, 2) using sample std (ddof=1), matching pandas_ta.bbands."""
    mid = close.rolling(length).mean()
    sd = close.rolling(length).std(ddof=1)
    upper = mid + std * sd
    lower = mid - std * sd
    return lower, mid, upper


def compute_technical(history: pd.DataFrame) -> dict:
    """
    Given an OHLCV DataFrame (index=date, columns=Open/High/Low/Close/Volume),
    compute technical indicators and return a dict with technical_score (0-100)
    and tech_completeness_pct (0-100).
    """
    result = {
        "sma50": None,
        "sma200": None,
        "golden_cross": None,
        "above_sma50": None,
        "above_sma200": None,
        "rsi": None,
        "macd": None,
        "macd_signal": None,
        "macd_hist": None,
        "bb_upper": None,
        "bb_mid": None,
        "bb_lower": None,
        "bb_pos": None,
        "volume_trend": None,
        "hi52": None,
        "lo52": None,
        "pos_in_52wk": None,
        "mom_1m": None,
        "mom_3m": None,
        "mom_6m": None,
        "tech_present": 0,
        "tech_expected": EXPECTED_TECH_COMPONENTS,
        "tech_completeness_pct": 0.0,
        "technical_score": NEUTRAL_SCORE,
    }

    if history is None or len(history) < 50:
        return result

    close = history["Close"].astype(float)
    volume = history["Volume"].astype(float) if "Volume" in history.columns else pd.Series(0.0, index=history.index)
    current = _safe(close.iloc[-1])

    try:
        sma50_series = close.rolling(50).mean()
        sma200_series = close.rolling(200).mean() if len(close) >= 200 else None

        sma50 = _safe(sma50_series.iloc[-1])
        sma200 = _safe(sma200_series.iloc[-1] if sma200_series is not None else None)
        result["sma50"] = round(sma50, 2) if sma50 is not None else None
        result["sma200"] = round(sma200, 2) if sma200 is not None else None

        if current is not None and sma50 is not None:
            result["above_sma50"] = current > sma50
        if current is not None and sma200 is not None:
            result["above_sma200"] = current > sma200
        if sma50 is not None and sma200 is not None:
            result["golden_cross"] = sma50 > sma200

        rsi_series = calc_rsi(close, length=14)
        rsi_val = _safe(rsi_series.iloc[-1])
        result["rsi"] = round(rsi_val, 2) if rsi_val is not None else None

        if len(close) >= 35:
            m_s, mh_s, ms_s = calc_macd(close, fast=12, slow=26, signal=9)
            m_v = _safe(m_s.iloc[-1])
            mh_v = _safe(mh_s.iloc[-1])
            ms_v = _safe(ms_s.iloc[-1])
            result["macd"] = round(m_v, 3) if m_v is not None else None
            result["macd_hist"] = round(mh_v, 3) if mh_v is not None else None
            result["macd_signal"] = round(ms_v, 3) if ms_v is not None else None

        if len(close) >= 20:
            bbl_s, bbm_s, bbu_s = calc_bbands(close, length=20, std=2.0)
            bbl = _safe(bbl_s.iloc[-1])
            bbm = _safe(bbm_s.iloc[-1])
            bbu = _safe(bbu_s.iloc[-1])
            result["bb_lower"] = round(bbl, 2) if bbl is not None else None
            result["bb_mid"] = round(bbm, 2) if bbm is not None else None
            result["bb_upper"] = round(bbu, 2) if bbu is not None else None
            if bbl is not None and bbu is not None and bbu > bbl and current is not None:
                result["bb_pos"] = round((current - bbl) / (bbu - bbl) * 100.0, 2)

        vol_20 = _safe(volume.rolling(20).mean().iloc[-1])
        vol_50 = _safe(volume.rolling(50).mean().iloc[-1]) if len(volume) >= 50 else vol_20
        if vol_20 is not None and vol_50 and vol_50 > 0:
            result["volume_trend"] = round(vol_20 / vol_50, 3)

        last_252 = close.tail(252)
        hi52 = _safe(last_252.max())
        lo52 = _safe(last_252.min())
        result["hi52"] = round(hi52, 2) if hi52 is not None else None
        result["lo52"] = round(lo52, 2) if lo52 is not None else None
        if hi52 and lo52 and hi52 != lo52 and current is not None:
            result["pos_in_52wk"] = round((current - lo52) / (hi52 - lo52) * 100.0, 2)

        def mom_pct(days: int) -> Optional[float]:
            if len(close) > days and current is not None:
                prev = _safe(close.iloc[-(days + 1)])
                if prev and prev > 0:
                    return round((current - prev) / prev * 100.0, 2)
            return None

        result["mom_1m"] = mom_pct(21)
        result["mom_3m"] = mom_pct(63)
        result["mom_6m"] = mom_pct(126)

    except Exception as e:
        logger.warning(f"[technical] Indicator error: {e}")

    score_parts = []

    rsi = result["rsi"]
    if rsi is not None:
        if 45 <= rsi <= 65:
            score_parts.append(85)
        elif 35 <= rsi < 45:
            score_parts.append(70)
        elif 65 < rsi <= 75:
            score_parts.append(60)
        elif rsi < 35:
            score_parts.append(55)
        else:
            score_parts.append(25)

    if result["golden_cross"] is not None:
        if result["golden_cross"] and result.get("above_sma50"):
            score_parts.append(90)
        elif result["golden_cross"]:
            score_parts.append(70)
        elif result.get("above_sma50"):
            score_parts.append(50)
        else:
            score_parts.append(20)
    elif result.get("above_sma50") is not None:
        score_parts.append(70 if result["above_sma50"] else 35)

    if result["macd_hist"] is not None:
        if result["macd_hist"] > 0 and (result["macd"] or 0) > (result["macd_signal"] or 0):
            score_parts.append(80)
        elif result["macd_hist"] > 0:
            score_parts.append(65)
        else:
            score_parts.append(35)

    bb_pos = result["bb_pos"]
    if bb_pos is not None:
        if 25 <= bb_pos <= 75:
            score_parts.append(75)
        elif bb_pos < 25:
            score_parts.append(65)
        elif bb_pos <= 95:
            score_parts.append(55)
        else:
            score_parts.append(30)

    pos = result["pos_in_52wk"]
    if pos is not None:
        if 35 <= pos <= 75:
            score_parts.append(80)
        elif 75 < pos <= 90:
            score_parts.append(65)
        elif pos > 90:
            score_parts.append(45)
        else:
            score_parts.append(50)

    mom_vals = [m for m in (result["mom_1m"], result["mom_3m"], result["mom_6m"]) if m is not None]
    if mom_vals:
        avg_mom = float(np.mean(mom_vals))
        if avg_mom > 15:
            score_parts.append(85)
        elif avg_mom > 5:
            score_parts.append(72)
        elif avg_mom > 0:
            score_parts.append(60)
        elif avg_mom > -10:
            score_parts.append(40)
        else:
            score_parts.append(20)

    vt = result["volume_trend"]
    if vt is not None:
        if vt >= 1.2:
            score_parts.append(80)
        elif vt >= 0.95:
            score_parts.append(65)
        else:
            score_parts.append(45)

    present = len(score_parts)
    missing = max(EXPECTED_TECH_COMPONENTS - present, 0)
    total_pts = sum(score_parts) + missing * NEUTRAL_SCORE

    result["tech_present"] = present
    result["tech_expected"] = EXPECTED_TECH_COMPONENTS
    result["tech_completeness_pct"] = round(present / EXPECTED_TECH_COMPONENTS * 100.0, 1)
    result["technical_score"] = round(total_pts / EXPECTED_TECH_COMPONENTS, 2)
    return result
