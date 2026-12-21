"""
Scorer: combine fundamental, technical, risk scores into a 0-100 total score.
Tracks overall data completeness, buy zone, stop-loss, share count, and reason.
DISCLAIMER: For analysis only. No trades are placed.
"""
import logging
from typing import Optional

logger = logging.getLogger(__name__)

DEFAULT_WEIGHTS = {"fundamentals": 0.40, "technical": 0.40, "risk": 0.20}

LABEL_THRESHOLDS = [
    (75, "Strong Buy"),
    (60, "Buy"),
    (45, "Hold"),
    (0,  "Avoid"),
]


def get_label(score: float) -> str:
    for threshold, label in LABEL_THRESHOLDS:
        if score >= threshold:
            return label
    return "Avoid"


def build_reason(
    tech: dict,
    fund: dict,
    risk: dict,
    price_mismatch: bool = False,
    mismatch_detail: str = "",
) -> str:
    """Generate a concise 2-3 line plain-English explanation of the score."""
    lines = []

    fund_bits = []
    pe = fund.get("pe")
    pe_vs = fund.get("pe_vs_sector_pct")
    bench_src = fund.get("pe_benchmark_source", "sector")
    if pe is not None:
        if pe_vs is not None and bench_src in ("sector", "universe"):
            rel_word = "discount" if pe_vs < 0 else "premium"
            target_lbl = "sector" if bench_src == "sector" else "univ med"
            fund_bits.append(f"P/E {pe:.1f} ({abs(pe_vs):.0f}% {rel_word} to {target_lbl})")
        else:
            fund_bits.append(f"P/E {pe:.1f}")
    if fund.get("scoring_model") == "Financial":
        if fund.get("pb") is not None:
            fund_bits.append(f"P/B {fund['pb']:.2f}")
        if fund.get("roe") is not None:
            fund_bits.append(f"ROE {fund['roe']:.1f}%")
        if fund.get("profit_growth") is not None:
            fund_bits.append(f"profit growth {fund['profit_growth']:+.0f}%")
        fund_bits.append("[Bank/Fin model]")
    else:
        if fund.get("roce") is not None:
            fund_bits.append(f"ROCE {fund['roce']:.1f}%")
        if fund.get("roe") is not None:
            fund_bits.append(f"ROE {fund['roe']:.1f}%")
        if fund.get("profit_growth") is not None:
            fund_bits.append(f"profit growth {fund['profit_growth']:+.0f}%")
        if fund.get("debt_equity") is not None:
            fund_bits.append(f"D/E {fund['debt_equity']:.2f}")
    if fund_bits:
        lines.append("Fundamentals: " + ", ".join(fund_bits[:4]) + ".")

    tech_bits = []
    if tech.get("golden_cross") is True:
        tech_bits.append("bullish golden cross (SMA50>200)")
    elif tech.get("golden_cross") is False:
        tech_bits.append("bearish death cross (SMA50<200)")
    elif tech.get("above_sma50") is True:
        tech_bits.append("trading above 50-DMA")
    elif tech.get("above_sma50") is False:
        tech_bits.append("below 50-DMA")

    rsi = tech.get("rsi")
    if rsi is not None:
        if rsi < 32:
            tech_bits.append(f"oversold RSI {rsi:.0f}")
        elif rsi > 70:
            tech_bits.append(f"overbought RSI {rsi:.0f}")
        else:
            tech_bits.append(f"RSI {rsi:.0f}")

    if tech.get("mom_3m") is not None:
        tech_bits.append(f"3m return {tech['mom_3m']:+.1f}%")
    if tech.get("macd_hist") is not None:
        tech_bits.append("positive MACD" if tech["macd_hist"] > 0 else "negative MACD")
    if tech_bits:
        lines.append("Technicals: " + ", ".join(tech_bits[:4]) + ".")

    risk_bits = []
    if risk.get("volatility_30d") is not None:
        risk_bits.append(f"30d vol {risk['volatility_30d']:.1f}%")
    if risk.get("max_drawdown_1y") is not None:
        risk_bits.append(f"1y max drawdown {risk['max_drawdown_1y']:.1f}%")
    if risk.get("beta") is not None:
        risk_bits.append(f"beta {risk['beta']:.2f}")
    if risk_bits:
        line3 = "Risk: " + ", ".join(risk_bits) + "."
        if price_mismatch and mismatch_detail:
            line3 += f" [PRICE MISMATCH: {mismatch_detail}]"
        lines.append(line3)
    elif price_mismatch and mismatch_detail:
        lines.append(f"Alert: [PRICE MISMATCH: {mismatch_detail}]")

    return "\n".join(lines)


def score_stock(
    ticker: str,
    current_price: float,
    tech: dict,
    fund: dict,
    risk: dict,
    weights: Optional[dict] = None,
    budget: float = 2000.0,
    sources_used: Optional[list] = None,
    cross_prices: Optional[dict] = None,
    price_mismatch: bool = False,
    price_mismatch_pct: float = 0.0,
    mismatch_detail: str = "",
) -> dict:
    """Combine sub-scores, compute data completeness, and produce full result dict."""
    if weights is None:
        weights = DEFAULT_WEIGHTS

    f_score = float(fund.get("fundamental_score", 50.0))
    t_score = float(tech.get("technical_score", 50.0))
    r_score = float(risk.get("risk_score", 50.0))

    total = round(
        weights.get("fundamentals", 0.4) * f_score
        + weights.get("technical", 0.4) * t_score
        + weights.get("risk", 0.2) * r_score,
        2,
    )
    label = get_label(total)

    # Data completeness across all expected components
    present_total = (
        int(fund.get("fund_present", 0))
        + int(tech.get("tech_present", 0))
        + int(risk.get("risk_present", 0))
    )
    expected_total = (
        int(fund.get("fund_expected", 0))
        + int(tech.get("tech_expected", 0))
        + int(risk.get("risk_expected", 0))
    )
    completeness_pct = (
        round(present_total / expected_total * 100.0, 1)
        if expected_total > 0 else 0.0
    )

    buy_low = round(current_price * 0.98, 2)
    buy_high = round(current_price * 1.01, 2)
    buy_zone = f"Rs {buy_low:,.2f} - Rs {buy_high:,.2f}"
    stop_loss = round(current_price * 0.94, 2)

    shares = int(budget // current_price) if current_price > 0 else 0
    amount = round(shares * current_price, 2)

    reason = build_reason(
        tech,
        fund,
        risk,
        price_mismatch=price_mismatch,
        mismatch_detail=mismatch_detail,
    )

    return {
        "ticker": ticker,
        "sector": fund.get("sector", "Unknown"),
        "scoring_model": fund.get("scoring_model", "Standard"),
        "current_price": round(current_price, 2),
        "fundamental_score": round(f_score, 2),
        "technical_score": round(t_score, 2),
        "risk_score": round(r_score, 2),
        "total_score": total,
        "data_completeness_pct": completeness_pct,
        "label": label,
        "buy_low": buy_low,
        "buy_high": buy_high,
        "buy_zone": buy_zone,
        "stop_loss": stop_loss,
        "shares": shares,
        "amount": amount,
        "sources_used": ", ".join(sources_used or ["yfinance"]),
        "price_mismatch": price_mismatch,
        "price_mismatch_pct": price_mismatch_pct,
        "mismatch_detail": mismatch_detail,
        "cross_prices": cross_prices or {},
        "reason": reason,
        "tech": tech,
        "fund": fund,
        "risk": risk,
    }
