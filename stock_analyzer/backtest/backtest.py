"""
Point-in-time Technical + Risk backtest over 1-2 years of monthly snapshots.

Important methodological safeguards:
- Zero fundamental look-ahead: historical point-in-time fundamentals are not
  available from free sources, so this backtests ONLY causal Technical + Risk
  scores (rescaled to 100%) using OHLCV data strictly up to each snap_date.
- Point-in-time price filter: MIN_PRICE <= price <= MAX_PRICE is evaluated at
  each historical rebalance date (not today's price).
- Transaction costs & slippage: applied per monthly rebalance based on turnover.
- Benchmarks: compares Net Top-5 portfolio against both Nifty 50 (^NSEI) and
  the point-in-time equal-weight eligible universe.
- Discloses survivorship bias (uses today's Nifty 200 constituent list).

DISCLAIMER: For analysis only. No trades are placed.
"""
import logging
from typing import List, Optional

import numpy as np
import pandas as pd

from ..analysis.risk import _get_nifty_returns
from ..analysis.technical import calc_bbands, calc_macd, calc_rsi

logger = logging.getLogger(__name__)


def precompute_causal_series(history: pd.DataFrame, nifty_ret: Optional[pd.Series] = None) -> dict:
    """
    Precompute strictly causal (backward-looking) daily indicator series.
    Value at date t depends ONLY on bars <= t.
    """
    close = history["Close"].astype(float)
    volume = history["Volume"].astype(float) if "Volume" in history.columns else pd.Series(0.0, index=history.index)
    daily_ret = close.pct_change()

    sma50 = close.rolling(50).mean()
    sma200 = close.rolling(200).mean()
    vol20 = volume.rolling(20).mean()
    vol50 = volume.rolling(50).mean()
    hi52 = close.rolling(252, min_periods=50).max()
    lo52 = close.rolling(252, min_periods=50).min()
    mom_1m = close.pct_change(21) * 100.0
    mom_3m = close.pct_change(63) * 100.0
    mom_6m = close.pct_change(126) * 100.0
    vol_30d = daily_ret.rolling(30).std() * np.sqrt(252) * 100.0

    roll_max_252 = close.rolling(252, min_periods=30).max()
    mdd_1y = ((close - roll_max_252) / roll_max_252) * 100.0

    rsi = calc_rsi(close, length=14)
    macd, macd_hist, macd_sig = calc_macd(close, fast=12, slow=26, signal=9)
    bb_low, _, bb_up = calc_bbands(close, length=20, std=2.0)

    beta_series = None
    if nifty_ret is not None and len(nifty_ret) > 60:
        aligned = pd.DataFrame({"s": daily_ret, "n": nifty_ret}).dropna()
        if len(aligned) > 60:
            cov = aligned["s"].rolling(126, min_periods=40).cov(aligned["n"])
            var = aligned["n"].rolling(126, min_periods=40).var()
            beta_series = cov / var.replace(0, np.nan)

    return {
        "close": close,
        "sma50": sma50,
        "sma200": sma200,
        "vol20": vol20,
        "vol50": vol50,
        "hi52": hi52,
        "lo52": lo52,
        "mom_1m": mom_1m,
        "mom_3m": mom_3m,
        "mom_6m": mom_6m,
        "vol_30d": vol_30d,
        "mdd_1y": mdd_1y,
        "rsi": rsi,
        "macd": macd,
        "macd_hist": macd_hist,
        "macd_sig": macd_sig,
        "bb_low": bb_low,
        "bb_up": bb_up,
        "beta": beta_series,
    }


def _val_at(series, dt) -> Optional[float]:
    if series is None or dt not in series.index:
        return None
    v = series.loc[dt]
    try:
        vf = float(v)
        return vf if np.isfinite(vf) else None
    except Exception:
        return None


def score_technical_risk_at_date(
    series_map: dict,
    dt,
    tech_weight: float = 2.0 / 3.0,
    risk_weight: float = 1.0 / 3.0,
) -> float:
    """Compute point-in-time Technical + Risk score (0-100) using only data <= dt."""
    c = _val_at(series_map["close"], dt)
    s50 = _val_at(series_map["sma50"], dt)
    s200 = _val_at(series_map["sma200"], dt)
    rsi = _val_at(series_map["rsi"], dt)
    mh = _val_at(series_map["macd_hist"], dt)
    m = _val_at(series_map["macd"], dt)
    ms = _val_at(series_map["macd_sig"], dt)
    bbl = _val_at(series_map["bb_low"], dt)
    bbu = _val_at(series_map["bb_up"], dt)
    v20 = _val_at(series_map["vol20"], dt)
    v50 = _val_at(series_map["vol50"], dt)
    hi = _val_at(series_map["hi52"], dt)
    lo = _val_at(series_map["lo52"], dt)
    m1 = _val_at(series_map["mom_1m"], dt)
    m3 = _val_at(series_map["mom_3m"], dt)
    m6 = _val_at(series_map["mom_6m"], dt)

    t_parts = []
    if rsi is not None:
        t_parts.append(85 if 45 <= rsi <= 65 else 70 if 35 <= rsi < 45 else 60 if 65 < rsi <= 75 else 55 if rsi < 35 else 25)
    if s50 is not None and s200 is not None and c is not None:
        t_parts.append(90 if (s50 > s200 and c > s50) else 70 if s50 > s200 else 50 if c > s50 else 20)
    elif s50 is not None and c is not None:
        t_parts.append(70 if c > s50 else 35)
    if mh is not None:
        t_parts.append(80 if (mh > 0 and (m or 0) > (ms or 0)) else 65 if mh > 0 else 35)
    if bbl is not None and bbu is not None and bbu > bbl and c is not None:
        bb_pos = (c - bbl) / (bbu - bbl) * 100.0
        t_parts.append(75 if 25 <= bb_pos <= 75 else 65 if bb_pos < 25 else 55 if bb_pos <= 95 else 30)
    if hi and lo and hi > lo and c is not None:
        pos52 = (c - lo) / (hi - lo) * 100.0
        t_parts.append(80 if 35 <= pos52 <= 75 else 65 if pos52 <= 90 else 45 if pos52 > 90 else 50)
    moms = [x for x in (m1, m3, m6) if x is not None]
    if moms:
        am = float(np.mean(moms))
        t_parts.append(85 if am > 15 else 72 if am > 5 else 60 if am > 0 else 40 if am > -10 else 20)
    if v20 is not None and v50 and v50 > 0:
        vt = v20 / v50
        t_parts.append(80 if vt >= 1.2 else 65 if vt >= 0.95 else 45)
    t_score = float(np.mean(t_parts)) if t_parts else 50.0

    r_parts = []
    vol = _val_at(series_map["vol_30d"], dt)
    if vol is not None:
        r_parts.append(90 if vol < 18 else 72 if vol < 26 else 50 if vol < 38 else 22)
    mdd = _val_at(series_map["mdd_1y"], dt)
    if mdd is not None:
        r_parts.append(90 if mdd > -10 else 72 if mdd > -20 else 45 if mdd > -35 else 20)
    beta = _val_at(series_map["beta"], dt)
    if beta is not None:
        r_parts.append(88 if 0.5 <= beta <= 1.0 else 68 if 1.0 < beta <= 1.25 else 72 if beta < 0.5 else 35)
    r_score = float(np.mean(r_parts)) if r_parts else 50.0

    return round(tech_weight * t_score + risk_weight * r_score, 2)


def _equity_metrics(monthly_returns_pct: list[float]) -> dict:
    """Compute cumulative return (%), max drawdown (%), and positive-month hit rate (%)."""
    if not monthly_returns_pct:
        return {"cum_return": None, "max_drawdown": None, "hit_rate_pos": None}
    equity = [1.0]
    for r in monthly_returns_pct:
        equity.append(equity[-1] * (1.0 + r / 100.0))
    eq_arr = np.array(equity, dtype=float)
    cum_ret = round((eq_arr[-1] - 1.0) * 100.0, 2)
    peaks = np.maximum.accumulate(eq_arr)
    dds = (eq_arr - peaks) / peaks * 100.0
    max_dd = round(float(dds.min()), 2)
    pos_rate = round(sum(1 for r in monthly_returns_pct if r > 0) / len(monthly_returns_pct) * 100.0, 1)
    return {"cum_return": cum_ret, "max_drawdown": max_dd, "hit_rate_pos": pos_rate}


def run_backtest(
    stock_data_list: List[dict],
    weights: Optional[dict] = None,
    budget: float = 2000.0,
    years: int = 2,
    min_price: float = 1.0,
    max_price: float = 2000.0,
    cost_bps: float = 15.0,
    slippage_bps: float = 10.0,
    nifty_returns: Optional[pd.Series] = None,
) -> dict:
    """
    Point-in-time Technical + Risk backtest across the full universe.
    `stock_data_list` should contain {"ticker", "history"} ONLY (not filtered by today's price
    and without today's fundamentals).
    """
    weights = weights or {"technical": 0.4, "risk": 0.2}
    w_t = float(weights.get("technical", 0.4))
    w_r = float(weights.get("risk", 0.2))
    w_sum = w_t + w_r
    if w_sum <= 0:
        tech_w, risk_w = 2.0 / 3.0, 1.0 / 3.0
    else:
        tech_w, risk_w = w_t / w_sum, w_r / w_sum

    if nifty_returns is None:
        nifty_returns = _get_nifty_returns()

    # Build Nifty 50 close-equivalent index from daily returns for monthly benchmark
    nifty_index = None
    if nifty_returns is not None and not nifty_returns.empty:
        nifty_index = (1.0 + nifty_returns).cumprod()

    cutoff_days = max(int(years * 252), 120)
    records = []

    for sd in stock_data_list:
        ticker = sd.get("ticker", "")
        history = sd.get("history")
        if history is None or len(history) < 120:
            continue

        series_map = precompute_causal_series(history, nifty_ret=nifty_returns)
        hist_window = history.tail(cutoff_days)
        month_last_dates = (
            hist_window.groupby(hist_window.index.to_period("M"))
            .apply(lambda g: g.index[-1])
            .tolist()
        )
        if len(month_last_dates) < 3:
            continue

        for i in range(len(month_last_dates) - 1):
            snap_date = month_last_dates[i]
            fwd_date = month_last_dates[i + 1]

            if len(history.loc[:snap_date]) < 50:
                continue

            p_now = _val_at(series_map["close"], snap_date)
            p_fwd = _val_at(series_map["close"], fwd_date)
            if not p_now or not p_fwd or p_now <= 0:
                continue

            # Point-in-time price filter at snap_date (avoids using today's price)
            if not (min_price <= p_now <= max_price):
                continue

            score = score_technical_risk_at_date(
                series_map, snap_date, tech_weight=tech_w, risk_weight=risk_w
            )
            fwd_ret = (p_fwd - p_now) / p_now * 100.0

            records.append({
                "ticker": ticker,
                "date": snap_date,
                "fwd_date": fwd_date,
                "price_at_snap": p_now,
                "score": score,
                "fwd_return_1m": fwd_ret,
            })

    if not records:
        return {
            "correlation": None,
            "avg_return_top_quartile": None,
            "avg_return_bottom_quartile": None,
            "hypothetical_cum_return": None,
            "gross_cum_return": None,
            "universe_cum_return": None,
            "nifty_cum_return": None,
            "max_drawdown": None,
            "universe_max_drawdown": None,
            "nifty_max_drawdown": None,
            "hit_rate_vs_nifty": None,
            "hit_rate_positive": None,
            "num_periods": 0,
            "records_df": pd.DataFrame(),
            "summary": "Insufficient historical data for backtest.",
        }

    df = pd.DataFrame(records).dropna(subset=["score", "fwd_return_1m"])
    corr = float(df["score"].corr(df["fwd_return_1m"])) if len(df) > 10 else None

    q75 = df["score"].quantile(0.75)
    q25 = df["score"].quantile(0.25)
    top_q = float(df[df["score"] >= q75]["fwd_return_1m"].mean())
    bot_q = float(df[df["score"] <= q25]["fwd_return_1m"].mean())

    one_way_pct = (float(cost_bps) + float(slippage_bps)) / 100.0  # bps -> %
    monthly_top5_gross = []
    monthly_top5_net = []
    monthly_univ = []
    monthly_nifty = []
    prev_holdings: set[str] = set()

    for snap_date, grp in df.groupby("date"):
        top5 = grp.nlargest(min(5, len(grp)), "score")
        curr_holdings = set(top5["ticker"].tolist())
        gross_ret = float(top5["fwd_return_1m"].mean())

        if not prev_holdings:
            # Initial portfolio entry: 100% buy side cost
            tx_cost_pct = one_way_pct
        else:
            # Fraction of holdings replaced pays sell on old + buy on new
            unchanged = len(curr_holdings & prev_holdings)
            turnover = 1.0 - (unchanged / max(len(curr_holdings), 1))
            tx_cost_pct = 2.0 * turnover * one_way_pct

        net_ret = gross_ret - tx_cost_pct
        prev_holdings = curr_holdings

        monthly_top5_gross.append(gross_ret)
        monthly_top5_net.append(net_ret)
        monthly_univ.append(float(grp["fwd_return_1m"].mean()))

        # Benchmark Nifty 50 return over exact [snap_date, fwd_date]
        fwd_date = grp["fwd_date"].iloc[0]
        if nifty_index is not None:
            n_slice = nifty_index.loc[:snap_date]
            n_fwd_slice = nifty_index.loc[:fwd_date]
            if not n_slice.empty and not n_fwd_slice.empty and n_slice.iloc[-1] > 0:
                n_ret = (float(n_fwd_slice.iloc[-1]) - float(n_slice.iloc[-1])) / float(n_slice.iloc[-1]) * 100.0
                monthly_nifty.append(n_ret)

    net_stats = _equity_metrics(monthly_top5_net)
    gross_stats = _equity_metrics(monthly_top5_gross)
    univ_stats = _equity_metrics(monthly_univ)
    nifty_stats = _equity_metrics(monthly_nifty) if len(monthly_nifty) == len(monthly_top5_net) else None

    hit_vs_nifty = None
    if nifty_stats and monthly_nifty:
        beats = sum(1 for a, b in zip(monthly_top5_net, monthly_nifty) if a > b)
        hit_vs_nifty = round(beats / len(monthly_top5_net) * 100.0, 1)

    num_periods = len(monthly_top5_net)
    round_trip_bps = (float(cost_bps) + float(slippage_bps)) * 2.0

    summary_lines = [
        f"Mode: Technical ({tech_w*100:.0f}%) + Risk ({risk_w*100:.0f}%) ONLY (no fundamental look-ahead bias)",
        f"Period: {df['date'].min().date()} -> {df['date'].max().date()} | Periods: {num_periods} months | Stock-month obs: {len(df)}",
        f"Point-in-time Price Filter: Rs {min_price:,.0f}-Rs {max_price:,.0f} at each rebalance date | Round-trip cost+slippage: {round_trip_bps:.0f} bps",
        f"Score vs Forward 1M Return Correlation: {corr:+.3f}" if corr is not None else "Correlation: N/A",
        f"Avg 1M Return — Top Quartile: {top_q:+.2f}% | Bottom Quartile: {bot_q:+.2f}%",
        f"Top-5 Net Return: {net_stats['cum_return']:+.2f}% (Gross: {gross_stats['cum_return']:+.2f}%) | Max Drawdown: {net_stats['max_drawdown']:.2f}%",
        f"Equal-Weight Universe Return: {univ_stats['cum_return']:+.2f}% | Max Drawdown: {univ_stats['max_drawdown']:.2f}%",
    ]
    if nifty_stats:
        summary_lines.append(
            f"Nifty 50 (^NSEI) Return: {nifty_stats['cum_return']:+.2f}% | Max Drawdown: {nifty_stats['max_drawdown']:.2f}%"
        )
        summary_lines.append(
            f"Hit Rate: {net_stats['hit_rate_pos']:.1f}% positive months | {hit_vs_nifty:.1f}% months beating Nifty 50"
        )
    else:
        summary_lines.append(f"Hit Rate: {net_stats['hit_rate_pos']:.1f}% positive months (Nifty 50 benchmark unavailable)")

    summary_lines.append(
        "Known Limitations: (1) Survivorship bias — uses current Nifty 200 constituents backward; "
        "(2) Excludes fundamentals because historical point-in-time quarterly financials are unavailable from free APIs."
    )
    summary_lines.append(
        "DISCLAIMER: Backtest is for educational purposes only. Past performance does not guarantee future results."
    )

    return {
        "mode": "technical_risk_only",
        "correlation": round(corr, 4) if corr is not None else None,
        "avg_return_top_quartile": round(top_q, 2),
        "avg_return_bottom_quartile": round(bot_q, 2),
        "hypothetical_cum_return": net_stats["cum_return"],
        "gross_cum_return": gross_stats["cum_return"],
        "max_drawdown": net_stats["max_drawdown"],
        "universe_cum_return": univ_stats["cum_return"],
        "universe_max_drawdown": univ_stats["max_drawdown"],
        "nifty_cum_return": nifty_stats["cum_return"] if nifty_stats else None,
        "nifty_max_drawdown": nifty_stats["max_drawdown"] if nifty_stats else None,
        "hit_rate_vs_nifty": hit_vs_nifty,
        "hit_rate_positive": net_stats["hit_rate_pos"],
        "num_periods": num_periods,
        "num_observations": len(df),
        "records_df": df,
        "summary": "\n".join(summary_lines),
    }
