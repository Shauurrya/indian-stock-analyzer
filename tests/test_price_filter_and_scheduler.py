from datetime import date, datetime, timedelta, timezone

from stock_analyzer.analysis.fundamental import compute_fundamental
from stock_analyzer.analysis.risk import compute_risk
from stock_analyzer.analysis.scorer import score_stock
from stock_analyzer.analysis.technical import compute_technical
from stock_analyzer.scheduler import IST, is_nse_trading_day, next_run_datetime_ist
from tests.fixtures.sample_market_data import (
    SAMPLE_CORP_INFO,
    make_nifty_returns_fixture,
    make_trending_history,
)


def test_price_filter_and_budget_share_math():
    hist = make_trending_history(days=260, start_price=400.0)
    nifty = make_nifty_returns_fixture(days=260)
    tech = compute_technical(hist)
    fund = compute_fundamental(SAMPLE_CORP_INFO, screener={"roce": 24.5})
    risk = compute_risk(hist, nifty_returns=nifty)

    prices = [320.0, 2000.0, 2500.0, 0.5]
    eligible = [p for p in prices if 1.0 <= p <= 2000.0]
    assert eligible == [320.0, 2000.0]

    res = score_stock("ITC.NS", 320.0, tech, fund, risk, budget=2000.0)
    assert res["shares"] == 6
    assert res["amount"] == 1920.0
    assert res["stop_loss"] < res["buy_low"] < res["buy_high"]
    assert res["data_completeness_pct"] == 100.0


def test_scheduler_uses_ist_regardless_of_system_timezone_and_skips_holidays():
    # 2026-10-01 10:00 UTC == 15:30 IST -> next trigger on 15:35 IST same day (Thu Oct 1)
    utc_dt = datetime(2026, 10, 1, 10, 0, tzinfo=timezone.utc)
    nxt = next_run_datetime_ist(utc_dt, time_ist="15:35")
    assert nxt.tzinfo == IST
    assert nxt.date() == date(2026, 10, 1)
    assert (nxt.hour, nxt.minute) == (15, 35)

    # After 15:35 IST on Thu Oct 1 -> Fri Oct 2 is Gandhi Jayanti (NSE holiday) & Oct 3-4 weekend -> Mon Oct 5!
    after_close_utc = datetime(2026, 10, 1, 10, 15, tzinfo=timezone.utc)  # 15:45 IST
    nxt2 = next_run_datetime_ist(after_close_utc, time_ist="15:35")
    assert is_nse_trading_day(date(2026, 10, 2)) is False
    assert is_nse_trading_day(date(2026, 10, 3)) is False
    assert is_nse_trading_day(date(2026, 10, 4)) is False
    assert nxt2.date() == date(2026, 10, 5)
    assert (nxt2.hour, nxt2.minute) == (15, 35)

    # Negative UTC-5 offset input also converts cleanly to IST
    est_dt = datetime(2026, 12, 24, 5, 0, tzinfo=timezone(timedelta(hours=-5)))  # 15:30 IST Thu Dec 24
    nxt3 = next_run_datetime_ist(est_dt, time_ist="15:35")
    assert nxt3.date() == date(2026, 12, 24)

    # After close on Dec 24 -> skips Dec 25 (Christmas NSE holiday) & Dec 26-27 weekend -> Mon Dec 28
    est_after = datetime(2026, 12, 24, 5, 10, tzinfo=timezone(timedelta(hours=-5)))  # 15:40 IST
    nxt4 = next_run_datetime_ist(est_after, time_ist="15:35")
    assert nxt4.date() == date(2026, 12, 28)
