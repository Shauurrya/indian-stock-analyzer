"""
Fundamental analysis combining yfinance .info, Screener.in, and Moneycontrol.

Key safeguards:
- Banks & Financial Services (banks, NBFCs, insurers) are scored on a separate
  financial rubric (P/B, ROE, P/E vs financial peers, profit growth, dividend yield)
  and exclude Debt/Equity and ROCE which are not comparable for lenders.
- Missing values contribute neutral baseline 50.0 so absent data never inflates
  or unfairly crushes a stock; reports explicit fund_completeness_pct.
- Sector P/E requires a minimum sector sample size (default >= 4) and falls back
  to the broader universe median when a sector sample is too small (e.g. --limit 20).

DISCLAIMER: For analysis only.
"""
import logging
from typing import Dict, Optional, Tuple

import numpy as np

logger = logging.getLogger(__name__)

NEUTRAL_SCORE = 50.0
MIN_SECTOR_SAMPLE_SIZE = 4

_FINANCIAL_KEYWORDS = ("financ", "bank", "nbfc", "insurance", "credit", "capital market", "lending")


def _safe(val, default=None) -> Optional[float]:
    try:
        if val is None:
            return default
        v = float(val)
        return v if np.isfinite(v) else default
    except Exception:
        return default


def is_financial_company(sector: str = "", industry: str = "") -> bool:
    combined = f"{sector} {industry}".lower()
    return any(kw in combined for kw in _FINANCIAL_KEYWORDS)


def compute_sector_pe_stats(
    stock_entries: list[dict],
    min_sample_size: int = MIN_SECTOR_SAMPLE_SIZE,
) -> dict:
    """
    Compute sector median P/E values when sample size >= min_sample_size,
    plus sector counts and universe median P/E fallback.
    """
    sector_pes: Dict[str, list[float]] = {}
    all_pes: list[float] = []

    for entry in stock_entries:
        info = entry.get("info") or {}
        screener = entry.get("screener") or {}
        sector = info.get("sector") or entry.get("industry") or "Unknown"
        pe = (
            _safe(screener.get("pe"))
            or _safe(info.get("trailingPE"))
            or _safe(info.get("forwardPE"))
        )
        if pe is not None and 1.0 < pe < 150.0:
            all_pes.append(pe)
            if sector and sector != "Unknown":
                sector_pes.setdefault(sector, []).append(pe)

    sector_counts = {sec: len(vals) for sec, vals in sector_pes.items()}
    reliable_medians = {
        sec: round(float(np.median(vals)), 2)
        for sec, vals in sector_pes.items()
        if len(vals) >= min_sample_size
    }
    universe_median = round(float(np.median(all_pes)), 2) if len(all_pes) >= min_sample_size else None

    return {
        "sector_medians": reliable_medians,
        "sector_counts": sector_counts,
        "universe_median": universe_median,
        "min_sample_size": min_sample_size,
    }


def compute_sector_pe_map(stock_entries: list[dict], min_sample_size: int = MIN_SECTOR_SAMPLE_SIZE) -> Dict[str, float]:
    """Backward-compatible helper returning reliable sector medians."""
    return compute_sector_pe_stats(stock_entries, min_sample_size=min_sample_size)["sector_medians"]


def _resolve_sector_benchmark(
    sector: str,
    sector_pe_stats: Optional[dict],
) -> Tuple[Optional[float], str, int]:
    """Return (benchmark_pe, benchmark_source, sample_size)."""
    if not sector_pe_stats:
        return None, "none", 0

    # Handle legacy dict passed directly as sector_pe_map
    if "sector_medians" not in sector_pe_stats:
        val = sector_pe_stats.get(sector)
        return val, ("sector" if val else "none"), (1 if val else 0)

    medians = sector_pe_stats.get("sector_medians", {})
    counts = sector_pe_stats.get("sector_counts", {})
    sample_n = int(counts.get(sector, 0))
    if sector in medians:
        return medians[sector], "sector", sample_n

    univ = sector_pe_stats.get("universe_median")
    if univ is not None:
        return univ, "universe", sample_n

    return None, "none", sample_n


def compute_fundamental(
    info: dict,
    screener: Optional[dict] = None,
    moneycontrol: Optional[dict] = None,
    sector_pe_map: Optional[dict] = None,
    fallback_industry: str = "",
) -> dict:
    """
    Extract fundamental metrics and score 0-100.
    Uses separate scoring for Financial/Banking companies vs Standard companies,
    and pads missing metrics neutrally (50.0) with explicit fund_completeness_pct.
    """
    screener = screener or {}
    moneycontrol = moneycontrol or {}
    info = info or {}

    sector = info.get("sector") or fallback_industry or "Unknown"
    industry = info.get("industry") or fallback_industry or ""
    financial_mode = is_financial_company(sector, industry)

    bench_pe, bench_source, sector_sample_n = _resolve_sector_benchmark(sector, sector_pe_map)
    expected_components = 5 if financial_mode else 8

    result = {
        "sector": sector,
        "scoring_model": "Financial" if financial_mode else "Standard",
        "pe": None,
        "sector_avg_pe": bench_pe if bench_source == "sector" else None,
        "pe_benchmark": bench_pe,
        "pe_benchmark_source": bench_source,
        "sector_pe_sample_size": sector_sample_n,
        "pe_vs_sector_pct": None,
        "pb": None,
        "roe": None,
        "roce": None,
        "debt_equity": None,
        "revenue_growth": None,
        "profit_growth": None,
        "dividend_yield": None,
        "fund_present": 0,
        "fund_expected": expected_components,
        "fund_completeness_pct": 0.0,
        "fundamental_score": NEUTRAL_SCORE,
    }

    if not info and not screener and not moneycontrol:
        return result

    # --- P/E ---
    pe = (
        _safe(screener.get("pe"))
        or _safe(info.get("trailingPE"))
        or _safe(info.get("forwardPE"))
        or _safe(moneycontrol.get("pe"))
    )

    # --- P/B ---
    pb = _safe(info.get("priceToBook")) or _safe(moneycontrol.get("pb"))
    if pb is None:
        bv = _safe(screener.get("book_value"))
        sc_price = _safe(screener.get("price"))
        if bv and bv > 0 and sc_price and sc_price > 0:
            pb = sc_price / bv

    # --- ROE (%) ---
    roe_pct = _safe(screener.get("roe"))
    if roe_pct is None:
        yf_roe = _safe(info.get("returnOnEquity"))
        if yf_roe is not None:
            roe_pct = yf_roe * 100.0 if abs(yf_roe) <= 2.5 else yf_roe

    # --- ROCE (%) & Debt/Equity (non-financial only) ---
    roce_pct = None
    de_ratio = None
    if not financial_mode:
        roce_pct = _safe(screener.get("roce"))
        if roce_pct is None:
            op_inc = _safe(info.get("operatingIncome"))
            tot_assets = _safe(info.get("totalAssets"))
            if op_inc is not None and tot_assets and tot_assets > 0:
                roce_pct = op_inc / tot_assets * 100.0

        de_raw = _safe(info.get("debtToEquity"))
        de_ratio = round(de_raw / 100.0, 3) if de_raw is not None else None

    # --- Revenue & Profit Growth (%) ---
    rev_growth_pct = _safe(screener.get("sales_growth_3y")) or _safe(screener.get("sales_growth_ttm"))
    if rev_growth_pct is None:
        yf_rg = _safe(info.get("revenueGrowth"))
        if yf_rg is not None:
            rev_growth_pct = yf_rg * 100.0

    profit_growth_pct = _safe(screener.get("profit_growth_3y")) or _safe(screener.get("profit_growth_ttm"))
    if profit_growth_pct is None:
        yf_pg = _safe(info.get("earningsGrowth"))
        if yf_pg is not None:
            profit_growth_pct = yf_pg * 100.0

    # --- Dividend Yield (%) ---
    div_yield_pct = _safe(screener.get("dividend_yield"))
    if div_yield_pct is None:
        yf_dy = _safe(info.get("dividendYield"))
        if yf_dy is not None:
            div_yield_pct = yf_dy if yf_dy >= 0.25 or yf_dy == 0 else yf_dy * 100.0

    result["pe"] = round(pe, 2) if pe is not None else None
    result["pb"] = round(pb, 2) if pb is not None else None
    result["roe"] = round(roe_pct, 2) if roe_pct is not None else None
    result["roce"] = round(roce_pct, 2) if roce_pct is not None else None
    result["debt_equity"] = de_ratio
    result["revenue_growth"] = round(rev_growth_pct, 2) if rev_growth_pct is not None else None
    result["profit_growth"] = round(profit_growth_pct, 2) if profit_growth_pct is not None else None
    result["dividend_yield"] = round(div_yield_pct, 2) if div_yield_pct is not None else None

    if pe is not None and pe > 0 and bench_pe and bench_pe > 0:
        result["pe_vs_sector_pct"] = round((pe - bench_pe) / bench_pe * 100.0, 1)

    # -----------------------------------------------------------------------
    # Scoring (missing values padded with NEUTRAL_SCORE = 50.0)
    # -----------------------------------------------------------------------
    score_parts = []

    # 1. P/E vs benchmark (sector median if sample >= min_sample_size, else universe median or absolute band)
    if pe is not None and pe > 0:
        if bench_pe and bench_pe > 0:
            rel = pe / bench_pe
            if rel <= 0.75:
                score_parts.append(92)
            elif rel <= 1.0:
                score_parts.append(80)
            elif rel <= 1.25:
                score_parts.append(60)
            elif rel <= 1.60:
                score_parts.append(40)
            else:
                score_parts.append(20)
        else:
            if financial_mode:
                score_parts.append(85 if 8 <= pe <= 20 else 65 if pe <= 30 else 35)
            else:
                score_parts.append(85 if 10 <= pe <= 25 else 60 if pe <= 40 else 70 if pe < 10 else 30)

    if financial_mode:
        # 2. P/B (primary bank valuation metric)
        if pb is not None and pb > 0:
            if pb < 1.3:
                score_parts.append(92)
            elif pb < 2.2:
                score_parts.append(80)
            elif pb < 3.2:
                score_parts.append(62)
            elif pb < 4.5:
                score_parts.append(42)
            else:
                score_parts.append(22)

        # 3. ROE (primary bank profitability metric)
        if roe_pct is not None:
            if roe_pct >= 18:
                score_parts.append(92)
            elif roe_pct >= 14:
                score_parts.append(80)
            elif roe_pct >= 10:
                score_parts.append(60)
            elif roe_pct >= 6:
                score_parts.append(38)
            else:
                score_parts.append(15)
    else:
        # 2. P/B (Standard)
        if pb is not None and pb > 0:
            if pb < 1.5:
                score_parts.append(90)
            elif pb < 3.0:
                score_parts.append(75)
            elif pb < 5.0:
                score_parts.append(55)
            elif pb < 8.0:
                score_parts.append(35)
            else:
                score_parts.append(20)

        # 3. ROE (Standard)
        if roe_pct is not None:
            if roe_pct >= 20:
                score_parts.append(92)
            elif roe_pct >= 15:
                score_parts.append(78)
            elif roe_pct >= 10:
                score_parts.append(58)
            elif roe_pct >= 0:
                score_parts.append(35)
            else:
                score_parts.append(10)

        # 4. ROCE (Standard only)
        if roce_pct is not None:
            if roce_pct >= 22:
                score_parts.append(92)
            elif roce_pct >= 15:
                score_parts.append(75)
            elif roce_pct >= 10:
                score_parts.append(55)
            elif roce_pct >= 0:
                score_parts.append(35)
            else:
                score_parts.append(10)

        # 5. Debt/Equity (Standard only)
        if de_ratio is not None:
            if de_ratio < 0.25:
                score_parts.append(92)
            elif de_ratio < 0.6:
                score_parts.append(75)
            elif de_ratio < 1.2:
                score_parts.append(50)
            else:
                score_parts.append(20)

        # 6. Revenue growth (Standard)
        if rev_growth_pct is not None:
            if rev_growth_pct >= 18:
                score_parts.append(90)
            elif rev_growth_pct >= 10:
                score_parts.append(72)
            elif rev_growth_pct > 0:
                score_parts.append(52)
            else:
                score_parts.append(22)

    # Profit growth (Both Financial & Standard)
    if profit_growth_pct is not None:
        if profit_growth_pct >= 20:
            score_parts.append(92)
        elif profit_growth_pct >= 10:
            score_parts.append(74)
        elif profit_growth_pct > 0:
            score_parts.append(54)
        else:
            score_parts.append(20)

    # Dividend yield (Both Financial & Standard)
    if div_yield_pct is not None:
        if div_yield_pct >= 3.0:
            score_parts.append(85)
        elif div_yield_pct >= 1.2:
            score_parts.append(70)
        elif div_yield_pct > 0:
            score_parts.append(55)
        else:
            score_parts.append(45)

    present = len(score_parts)
    missing = max(expected_components - present, 0)
    total_pts = sum(score_parts) + missing * NEUTRAL_SCORE

    result["fund_present"] = present
    result["fund_expected"] = expected_components
    result["fund_completeness_pct"] = round(present / expected_components * 100.0, 1)
    result["fundamental_score"] = round(total_pts / expected_components, 2)
    return result
