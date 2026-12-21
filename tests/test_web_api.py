import pandas as pd

from api.index import app
from tests.fixtures.sample_market_data import (
    SAMPLE_CORP_INFO,
    make_nifty_returns_fixture,
    make_trending_history,
)


def test_web_ui_and_health_endpoints():
    client = app.test_client()
    r_home = client.get("/")
    assert r_home.status_code == 200
    assert b"Indian Stock Analyzer" in r_home.data

    r_health = client.get("/api/health")
    assert r_health.status_code == 200
    payload = r_health.get_json()
    assert payload["status"] == "ok"
    assert payload["defaults"]["MAX_PRICE"] == 2000


def test_finalize_and_export_endpoints_offline(monkeypatch):
    nifty_ret = make_nifty_returns_fixture(days=300)
    monkeypatch.setattr("api.index._get_nifty_returns", lambda: nifty_ret)

    hist1 = make_trending_history(days=300, start_price=400.0, daily_drift=0.002, seed=11)
    hist2 = make_trending_history(days=300, start_price=3500.0, daily_drift=0.001, seed=22)

    def _to_compact(h):
        return {
            "dates": [d.strftime("%Y-%m-%d") for d in h.index],
            "close": [round(float(x), 2) for x in h["Close"].tolist()],
            "volume": [int(x) for x in h["Volume"].tolist()],
        }

    entries = [
        {
            "ticker": "ITC.NS",
            "industry": "FMCG",
            "company_name": "ITC Ltd",
            "current_price": float(hist1["Close"].iloc[-1]),
            "info": SAMPLE_CORP_INFO,
            "screener": {"roce": 38.9, "roe": 29.3},
            "moneycontrol": {"price": float(hist1["Close"].iloc[-1])},
            "sources_used": ["yfinance", "Screener.in", "Moneycontrol"],
            "cross_prices": {"yfinance": float(hist1["Close"].iloc[-1])},
            "history": _to_compact(hist1),
        },
        {
            "ticker": "EXPENSIVE.NS",
            "industry": "IT",
            "company_name": "Expensive Ltd",
            "current_price": float(hist2["Close"].iloc[-1]),
            "info": SAMPLE_CORP_INFO,
            "screener": {},
            "moneycontrol": {},
            "sources_used": ["yfinance"],
            "cross_prices": {"yfinance": float(hist2["Close"].iloc[-1])},
            "history": _to_compact(hist2),
        },
    ]

    client = app.test_client()
    r_fin = client.post(
        "/api/finalize",
        json={
            "entries": entries,
            "skipped": ["MISSING.NS"],
            "universe_source": "Fixture",
            "run_backtest": True,
            "config": {"MIN_PRICE": 1, "MAX_PRICE": 2000, "BUDGET": 2000},
        },
    )
    assert r_fin.status_code == 200
    data = r_fin.get_json()
    assert len(data["ranked"]) == 1
    assert data["ranked"][0]["ticker"] == "ITC.NS"
    assert "chart" in data["ranked"][0]
    assert data["filtered_out"] == ["EXPENSIVE.NS"]
    assert data["skipped_missing"] == ["MISSING.NS"]
    assert data["backtest"]["mode"] == "technical_risk_only"

    # CSV export
    r_csv = client.post("/api/export/csv", json={"ranked": data["ranked"]})
    assert r_csv.status_code == 200
    assert b"ITC.NS" in r_csv.data

    # XLSX export
    r_xlsx = client.post("/api/export/xlsx", json={"ranked": data["ranked"], "meta": {}})
    assert r_xlsx.status_code == 200
    assert len(r_xlsx.data) > 1000


def test_finalize_rejects_invalid_config():
    client = app.test_client()
    r_bad = client.post(
        "/api/finalize",
        json={"entries": [], "config": {"MIN_PRICE": 5000, "MAX_PRICE": 1000}},
    )
    assert r_bad.status_code == 400
