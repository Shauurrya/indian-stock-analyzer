from stock_analyzer.analysis.risk import compute_risk
from stock_analyzer.analysis.technical import compute_technical
from tests.fixtures.sample_market_data import (
    make_nifty_returns_fixture,
    make_trending_history,
)


def test_technical_indicators_computed_on_fixture():
    hist = make_trending_history(days=280, start_price=500.0, daily_drift=0.002)
    tech = compute_technical(hist)

    assert tech["sma50"] is not None
    assert tech["sma200"] is not None
    assert tech["golden_cross"] is True
    assert tech["rsi"] is not None and 0.0 <= tech["rsi"] <= 100.0
    assert tech["macd"] is not None
    assert tech["macd_signal"] is not None
    assert tech["macd_hist"] is not None
    assert tech["bb_upper"] > tech["bb_mid"] > tech["bb_lower"]
    assert tech["hi52"] >= tech["lo52"]
    assert tech["mom_1m"] is not None
    assert tech["mom_3m"] is not None
    assert tech["mom_6m"] is not None
    assert tech["volume_trend"] is not None
    assert tech["tech_completeness_pct"] == 100.0
    assert 0.0 <= tech["technical_score"] <= 100.0


def test_technical_short_history_returns_neutral_and_zero_completeness():
    short_hist = make_trending_history(days=30)
    tech = compute_technical(short_hist)
    assert tech["technical_score"] == 50.0
    assert tech["tech_completeness_pct"] == 0.0


def test_risk_metrics_computed_with_offline_nifty_fixture():
    hist = make_trending_history(days=280, start_price=300.0, daily_drift=0.001)
    nifty_ret = make_nifty_returns_fixture(days=280)
    risk = compute_risk(hist, nifty_returns=nifty_ret)

    assert risk["volatility_30d"] is not None and risk["volatility_30d"] > 0
    assert risk["max_drawdown_1y"] is not None and risk["max_drawdown_1y"] <= 0
    assert risk["beta"] is not None
    assert risk["risk_completeness_pct"] == 100.0
    assert 0.0 <= risk["risk_score"] <= 100.0


def test_risk_missing_nifty_returns_partial_completeness():
    hist = make_trending_history(days=100)
    # Pass empty series so beta is missing while vol + drawdown remain valid
    empty_nifty = make_nifty_returns_fixture(days=5)
    risk = compute_risk(hist, nifty_returns=empty_nifty)
    assert risk["beta"] is None
    assert risk["risk_present"] == 2
    assert risk["risk_expected"] == 3
    assert risk["risk_completeness_pct"] == 66.7
