"""
Thread-safe multi-source data fetcher for Indian equities (NSE):
  1. yfinance (.NS): OHLCV history + basic fundamentals (with bounded timeouts)
  2. NSE India / nsepython (optional): live quote fallback
  3. Screener.in (respectful, cached): ROCE, ROE, P/E, growth + price cross-check
  4. Moneycontrol (priceapi + ISIN lookup): live price cross-check

Uses thread-local HTTP sessions, thread-safe disk caching, per-host rate limiting,
retries with exponential backoff, and circuit-breakers.
DISCLAIMER: For analysis only. No trades are placed.
"""
import concurrent.futures
import logging
import re
import threading
import time
from typing import Dict, List, Optional

import pandas as pd
import requests
from bs4 import BeautifulSoup

from .cache import get_cache, get_rate_limiter

logger = logging.getLogger(__name__)

try:
    import nsepython  # type: ignore
    _NSE_AVAILABLE = True
except ImportError:
    _NSE_AVAILABLE = False

try:
    import yfinance as yf  # type: ignore
    _YF_AVAILABLE = True
except ImportError:
    _YF_AVAILABLE = False
    logger.error("yfinance not installed — pip install yfinance")

_HTTP_HEADERS = {
    "User-Agent": (
        "Mozilla/5.0 (Windows NT 10.0; Win64; x64) "
        "AppleWebKit/537.36 (KHTML, like Gecko) Chrome/124.0.0.0 Safari/537.36"
    ),
    "Accept-Language": "en-US,en;q=0.9",
}

_thread_local = threading.local()
_breaker_lock = threading.Lock()
_screener_blocked = False
_moneycontrol_blocked = False


def _get_session() -> requests.Session:
    """Return a per-thread requests.Session for thread-safe HTTP pooling."""
    sess = getattr(_thread_local, "session", None)
    if sess is None:
        sess = requests.Session()
        sess.headers.update(_HTTP_HEADERS)
        _thread_local.session = sess
    return sess


def _call_with_timeout(fn, timeout_sec: float = 15.0):
    """Run blocking call (such as yf.Ticker.info) with an explicit timeout."""
    pool = concurrent.futures.ThreadPoolExecutor(max_workers=1)
    fut = pool.submit(fn)
    try:
        return fut.result(timeout=timeout_sec)
    except concurrent.futures.TimeoutError as e:
        raise TimeoutError(f"Request timed out after {timeout_sec}s") from e
    finally:
        pool.shutdown(wait=False, cancel_futures=True)


def _retry(fn, retries: int = 3, backoff: float = 1.5):
    """Call fn() up to `retries` times with exponential backoff."""
    for attempt in range(retries):
        try:
            return fn()
        except Exception as e:
            if attempt == retries - 1:
                raise
            wait = backoff ** (attempt + 1)
            logger.debug(f"[fetcher] Retry {attempt + 1}/{retries} after error: {e}. Waiting {wait:.1f}s.")
            time.sleep(wait)


def _parse_float(text: str | None) -> Optional[float]:
    if not text:
        return None
    cleaned = re.sub(r"[^\d.\-]", "", str(text).replace(",", ""))
    if not cleaned or cleaned in ("-", "."):
        return None
    try:
        return float(cleaned)
    except ValueError:
        return None


def fetch_history(ticker: str, period: str = "2y", timeout_sec: float = 15.0, retries: int = 3) -> Optional[pd.DataFrame]:
    """Fetch OHLCV price history via yfinance."""
    if not _YF_AVAILABLE:
        return None

    cache = get_cache()
    rl = get_rate_limiter()
    cache_key = f"hist_{ticker}_{period}"

    cached = cache.get(cache_key)
    if cached is not None:
        return cached

    rl.wait("yfinance")

    def _fetch():
        t = yf.Ticker(ticker)
        return t.history(period=period, auto_adjust=True, timeout=timeout_sec)

    try:
        df = _retry(_fetch, retries=retries)
        if df is None or df.empty:
            logger.warning(f"[fetcher] No history for {ticker}")
            return None
        df = df[["Open", "High", "Low", "Close", "Volume"]].copy()
        df.index = pd.to_datetime(df.index)
        if df.index.tz is not None:
            df.index = df.index.tz_localize(None)
        cache.set(cache_key, df)
        return df
    except Exception as e:
        logger.warning(f"[fetcher] History fetch failed for {ticker}: {e}")
        return None


def fetch_info(ticker: str, timeout_sec: float = 15.0, retries: int = 2) -> Optional[dict]:
    """Fetch fundamental info dict via yfinance with bounded timeout."""
    if not _YF_AVAILABLE:
        return None

    cache = get_cache()
    rl = get_rate_limiter()
    cache_key = f"info_{ticker}"

    cached = cache.get(cache_key)
    if cached is not None:
        return cached

    rl.wait("yfinance")

    def _fetch():
        return _call_with_timeout(lambda: yf.Ticker(ticker).info, timeout_sec=timeout_sec)

    try:
        info = _retry(_fetch, retries=retries)
        if not info:
            logger.warning(f"[fetcher] Empty info for {ticker}")
            return None
        cache.set(cache_key, info)
        return info
    except Exception as e:
        logger.warning(f"[fetcher] Info fetch failed for {ticker}: {e}")
        return None


def fetch_screener_data(symbol: str, timeout_sec: float = 12.0) -> Optional[dict]:
    """
    Respectfully fetch fundamental ratios & price from Screener.in.
    Caches for 12h so repeated runs don't re-hit Screener.
    """
    global _screener_blocked
    with _breaker_lock:
        if _screener_blocked:
            return None

    clean_sym = symbol.replace(".NS", "").strip()
    cache = get_cache()
    cache_key = f"screener_v1_{clean_sym}"
    cached = cache.get(cache_key, ttl_hours=12.0)
    if cached is not None:
        return cached if cached else None

    rl = get_rate_limiter()
    sess = _get_session()
    urls = [
        f"https://www.screener.in/company/{clean_sym}/consolidated/",
        f"https://www.screener.in/company/{clean_sym}/",
    ]

    for url in urls:
        with _breaker_lock:
            if _screener_blocked:
                return None
        rl.wait("screener")
        try:
            resp = sess.get(url, timeout=timeout_sec)
            if resp.status_code == 429:
                with _breaker_lock:
                    if not _screener_blocked:
                        logger.warning("[fetcher] Screener.in rate-limited (429); disabling Screener for remainder of run.")
                        _screener_blocked = True
                return None
            if resp.status_code != 200:
                continue

            soup = BeautifulSoup(resp.text, "lxml")
            ratios: Dict[str, str] = {}
            for li in soup.select("#top-ratios li"):
                name_el = li.select_one(".name")
                val_el = li.select_one(".number")
                if name_el and val_el:
                    ratios[name_el.get_text(strip=True)] = val_el.get_text(strip=True)

            if not ratios.get("Stock P/E") and not ratios.get("Current Price") and url.endswith("/consolidated/"):
                continue

            out = {
                "price": _parse_float(ratios.get("Current Price")),
                "pe": _parse_float(ratios.get("Stock P/E")),
                "book_value": _parse_float(ratios.get("Book Value")),
                "dividend_yield": _parse_float(ratios.get("Dividend Yield")),
                "roce": _parse_float(ratios.get("ROCE")),
                "roe": _parse_float(ratios.get("ROE")),
                "market_cap_cr": _parse_float(ratios.get("Market Cap")),
                "sales_growth_ttm": None,
                "sales_growth_3y": None,
                "profit_growth_ttm": None,
                "profit_growth_3y": None,
            }

            for tbl in soup.select("table.ranges-table"):
                th = tbl.select_one("th")
                title = th.get_text(strip=True).lower() if th else ""
                rows_map = {}
                for tr in tbl.select("tr"):
                    tds = tr.select("td")
                    if len(tds) >= 2:
                        rows_map[tds[0].get_text(strip=True).rstrip(":").lower()] = _parse_float(
                            tds[1].get_text(strip=True)
                        )
                if "sales growth" in title:
                    out["sales_growth_ttm"] = rows_map.get("ttm")
                    out["sales_growth_3y"] = rows_map.get("3 years")
                elif "profit growth" in title:
                    out["profit_growth_ttm"] = rows_map.get("ttm")
                    out["profit_growth_3y"] = rows_map.get("3 years")

            if out["price"] or out["pe"] or out["roce"] or out["roe"]:
                cache.set(cache_key, out)
                return out
        except Exception as e:
            logger.debug(f"[fetcher] Screener error for {clean_sym} ({url}): {e}")

    cache.set(cache_key, {})
    return None


def _get_moneycontrol_sc_id(symbol: str, isin: str = "", timeout_sec: float = 10.0) -> Optional[str]:
    """Resolve NSE symbol or ISIN to Moneycontrol sc_id (cached 24h)."""
    clean_sym = symbol.replace(".NS", "").strip()
    cache = get_cache()
    cache_key = f"mc_scid_{clean_sym}"
    cached = cache.get(cache_key, ttl_hours=24.0)
    if cached is not None:
        return cached if cached else None

    rl = get_rate_limiter()
    sess = _get_session()
    queries = [q for q in (isin, clean_sym) if q]
    for q in queries:
        rl.wait("moneycontrol")
        try:
            url = (
                "https://www.moneycontrol.com/mccode/common/autosuggestion_solr.php"
                f"?classic=true&query={requests.utils.quote(q)}&type=1&format=json"
            )
            resp = sess.get(url, timeout=timeout_sec)
            if resp.status_code == 200:
                items = resp.json()
                if isinstance(items, list) and items:
                    sc_id = items[0].get("sc_id")
                    if sc_id:
                        cache.set(cache_key, sc_id)
                        return sc_id
        except Exception as e:
            logger.debug(f"[fetcher] MC sc_id lookup error for {q}: {e}")

    cache.set(cache_key, "")
    return None


def fetch_moneycontrol_quote(symbol: str, isin: str = "", timeout_sec: float = 10.0) -> Optional[dict]:
    """Fetch live NSE price and basic valuation from Moneycontrol price API."""
    global _moneycontrol_blocked
    with _breaker_lock:
        if _moneycontrol_blocked:
            return None

    clean_sym = symbol.replace(".NS", "").strip()
    cache = get_cache()
    cache_key = f"mc_quote_{clean_sym}"
    cached = cache.get(cache_key)
    if cached is not None:
        return cached if cached else None

    sc_id = _get_moneycontrol_sc_id(symbol, isin=isin, timeout_sec=timeout_sec)
    if not sc_id:
        return None

    rl = get_rate_limiter()
    sess = _get_session()
    rl.wait("moneycontrol")
    try:
        url = f"https://priceapi.moneycontrol.com/pricefeed/nse/equitycash/{sc_id}"
        resp = sess.get(url, timeout=timeout_sec)
        if resp.status_code == 429:
            with _breaker_lock:
                if not _moneycontrol_blocked:
                    logger.warning("[fetcher] Moneycontrol rate-limited (429); disabling for remainder of run.")
                    _moneycontrol_blocked = True
            return None
        if resp.status_code != 200:
            return None
        payload = resp.json()
        data = payload.get("data") or {}
        price = _parse_float(data.get("pricecurrent"))
        if price and price > 0:
            out = {
                "price": price,
                "pe": _parse_float(data.get("PE")),
                "pb": _parse_float(data.get("PB")),
                "lastupd": data.get("lastupd"),
            }
            cache.set(cache_key, out)
            return out
    except Exception as e:
        logger.debug(f"[fetcher] MC quote error for {symbol}: {e}")

    return None


def _get_nse_live_price(symbol: str, timeout_sec: float = 10.0) -> Optional[float]:
    """Try to get live price from nsepython if installed."""
    if not _NSE_AVAILABLE:
        return None
    try:
        sym = symbol.replace(".NS", "")
        quote = _call_with_timeout(lambda: nsepython.nse_quote(sym), timeout_sec=timeout_sec)
        if isinstance(quote, dict):
            price = _parse_float(
                quote.get("lastPrice")
                or (quote.get("priceInfo") or {}).get("lastPrice")
            )
            return price if price and price > 0 else None
    except Exception as e:
        logger.debug(f"[fetcher] nsepython price failed for {symbol}: {e}")
    return None


def fetch_stock_data(
    ticker: str,
    isin: str = "",
    use_screener: bool = True,
    use_moneycontrol: bool = True,
    use_nse: bool = True,
    mismatch_threshold_pct: float = 5.0,
    max_price_hint: Optional[float] = None,
    min_price_hint: Optional[float] = None,
    timeout_sec: float = 15.0,
    retries: int = 3,
) -> Optional[dict]:
    """
    Master fetch combining up to 4 sources with bounded timeouts.
    Returns None if critical price history is missing.
    """
    history = fetch_history(ticker, timeout_sec=timeout_sec, retries=retries)
    if history is None or len(history) < 50:
        logger.warning(
            f"[fetcher] Insufficient history for {ticker} "
            f"(got {len(history) if history is not None else 0} rows)"
        )
        return None

    info = fetch_info(ticker, timeout_sec=timeout_sec, retries=min(retries, 2)) or {}
    yf_price = float(history["Close"].iloc[-1])

    sources_used: List[str] = ["yfinance"]
    cross_prices: Dict[str, float] = {"yfinance": yf_price}

    within_candidate_band = True
    if max_price_hint is not None and yf_price > max_price_hint * 1.15:
        within_candidate_band = False
    if min_price_hint is not None and yf_price < min_price_hint * 0.85:
        within_candidate_band = False

    screener_data = None
    mc_data = None
    nse_price = None

    if within_candidate_band:
        if use_moneycontrol:
            mc_data = fetch_moneycontrol_quote(ticker, isin=isin, timeout_sec=min(timeout_sec, 10.0))
            if mc_data and mc_data.get("price"):
                sources_used.append("Moneycontrol")
                cross_prices["Moneycontrol"] = float(mc_data["price"])

        if use_screener:
            screener_data = fetch_screener_data(ticker, timeout_sec=min(timeout_sec, 12.0))
            if screener_data:
                sources_used.append("Screener.in")
                if screener_data.get("price"):
                    cross_prices["Screener.in"] = float(screener_data["price"])

        if use_nse:
            nse_price = _get_nse_live_price(ticker, timeout_sec=min(timeout_sec, 10.0))
            if nse_price:
                sources_used.append("NSE")
                cross_prices["NSE"] = float(nse_price)

    price_mismatch = False
    price_mismatch_pct = 0.0
    mismatch_detail = ""
    if len(cross_prices) >= 2:
        vals = list(cross_prices.values())
        p_min, p_max = min(vals), max(vals)
        if p_min > 0:
            price_mismatch_pct = round((p_max - p_min) / p_min * 100.0, 2)
            if price_mismatch_pct > mismatch_threshold_pct:
                price_mismatch = True
                pairs = ", ".join(f"{k}=Rs {v:.2f}" for k, v in cross_prices.items())
                mismatch_detail = f"{price_mismatch_pct:.1f}% diff ({pairs})"
                logger.warning(f"[fetcher] PRICE MISMATCH for {ticker}: {mismatch_detail}")

    return {
        "ticker": ticker,
        "history": history,
        "info": info,
        "screener": screener_data or {},
        "moneycontrol": mc_data or {},
        "current_price": yf_price,
        "cross_prices": cross_prices,
        "sources_used": sources_used,
        "nse_price": nse_price,
        "price_mismatch": price_mismatch,
        "price_mismatch_pct": price_mismatch_pct,
        "mismatch_detail": mismatch_detail,
    }
