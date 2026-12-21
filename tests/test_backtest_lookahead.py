import numpy as np
import pandas as pd

from stock_analyzer.backtest.backtest import (
    precompute_causal_series,
    run_backtest,
    score_technical_risk_at_date,
)


def _make_history(dates, prices, volume=100000):
    return pd.DataFrame(
        {
            "Open": prices,
            "High": prices * 1.01,
            "Low": prices * 0.99,
            "Close": prices,
            "Volume": np.full(len(dates), volume, dtype=float),
        },
        index=dates,
    )


def test_no_lookahead_when_future_bars_mutated():
    dates = pd.bdate_range("2024-01-01", periods=450)
    rng = np.random.default_rng(42)
    base_prices = 500.0 * np.cumprod(1.0 + rng.normal(0.0005, 0.015, size=len(dates)))
    nifty_ret = pd.Series(rng.normal(0.0004, 0.01, size=len(dates)), index=dates)

    hist_a = _make_history(dates, base_prices)
    mutated_prices = base_prices.copy()
    cutoff_idx = 300
    # Violently crash future prices after cutoff_idx
    mutated_prices[cutoff_idx + 1 :] *= 0.25
    hist_b = _make_history(dates, mutated_prices)

    snap_dt = dates[cutoff_idx]
    s_a = precompute_causal_series(hist_a, nifty_ret=nifty_ret)
    s_b = precompute_causal_series(hist_b, nifty_ret=nifty_ret)

    score_a = score_technical_risk_at_date(s_a, snap_dt)
    score_b = score_technical_risk_at_date(s_b, snap_dt)
    assert score_a == score_b


def test_historical_price_filter_excludes_only_out_of_range_months():
    dates = pd.bdate_range("2024-01-01", periods=400)
    # Stock starts at Rs 1500 (eligible) then surges to Rs 3500 (ineligible) halfway through
    prices = np.concatenate([
        np.linspace(1200, 1800, 220),
        np.linspace(2500, 3500, 180),
    ])
    hist = _make_history(dates, prices)
    nifty_ret = pd.Series(0.0003, index=dates)

    res = run_backtest(
        [{"ticker": "TEST.NS", "history": hist}],
        weights={"fundamentals": 0.4, "technical": 0.4, "risk": 0.2},
        years=2,
        min_price=1.0,
        max_price=2000.0,
        cost_bps=0.0,
        slippage_bps=0.0,
        nifty_returns=nifty_ret,
    )
    df = res["records_df"]
    assert not df.empty
    assert (df["price_at_snap"] <= 2000.0).all()
    assert res["mode"] == "technical_risk_only"


def test_transaction_costs_and_benchmark_metrics():
    dates = pd.bdate_range("2024-01-01", periods=420)
    rng = np.random.default_rng(7)
    stocks = []
    for i in range(6):
        p = 400.0 * np.cumprod(1.0 + rng.normal(0.001, 0.012, size=len(dates)))
        stocks.append({"ticker": f"STK{i}.NS", "history": _make_history(dates, p)})
    nifty_ret = pd.Series(rng.normal(0.0005, 0.009, size=len(dates)), index=dates)

    res_free = run_backtest(
        stocks, years=2, min_price=1, max_price=2000,
        cost_bps=0.0, slippage_bps=0.0, nifty_returns=nifty_ret,
    )
    res_costly = run_backtest(
        stocks, years=2, min_price=1, max_price=2000,
        cost_bps=50.0, slippage_bps=25.0, nifty_returns=nifty_ret,
    )
    assert res_costly["hypothetical_cum_return"] < res_free["hypothetical_cum_return"]
    assert res_costly["nifty_cum_return"] is not None
    assert res_costly["max_drawdown"] is not None
    assert res_costly["hit_rate_vs_nifty"] is not None
    assert res_costly["num_periods"] > 0
