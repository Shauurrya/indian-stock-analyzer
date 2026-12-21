import pytest

from stock_analyzer.analysis.fundamental import compute_fundamental, compute_sector_pe_stats
from stock_analyzer.analysis.risk import compute_risk
from stock_analyzer.analysis.scorer import score_stock
from stock_analyzer.analysis.technical import compute_technical
from stock_analyzer.config import validate_config


def test_missing_fundamental_data_is_neutral_not_inflated():
    # Empty info -> exact neutral 50.0 and 0% completeness
    empty_fund = compute_fundamental({})
    assert empty_fund["fundamental_score"] == 50.0
    assert empty_fund["fund_completeness_pct"] == 0.0

    # Only 1 favorable metric (dividend yield 5.0% -> 85 pts), 7 missing -> pulled toward 50, NOT 85!
    sparse_fund = compute_fundamental({"dividendYield": 5.0, "sector": "Technology"})
    assert sparse_fund["fund_present"] == 1
    assert sparse_fund["fund_expected"] == 8
    assert sparse_fund["fund_completeness_pct"] == 12.5
    assert sparse_fund["fundamental_score"] == round((85 + 7 * 50.0) / 8, 2)


def test_financial_stocks_scored_separately_without_de_or_roce():
    bank_info = {
        "sector": "Financial Services",
        "industry": "Banks - Regional",
        "trailingPE": 14.0,
        "priceToBook": 1.8,
        "returnOnEquity": 0.16,
        "debtToEquity": 650.0,  # Should be ignored for banks
        "earningsGrowth": 0.22,
        "dividendYield": 1.5,
    }
    screener = {"roce": 6.0}  # Should be ignored for banks
    res = compute_fundamental(bank_info, screener=screener)
    assert res["scoring_model"] == "Financial"
    assert res["debt_equity"] is None
    assert res["roce"] is None
    assert res["fund_expected"] == 5
    assert res["fund_completeness_pct"] == 100.0
    assert res["fundamental_score"] >= 75.0


def test_sector_pe_ignores_small_samples():
    entries = [
        {"info": {"sector": "Healthcare", "trailingPE": 40.0}},
        {"info": {"sector": "Healthcare", "trailingPE": 44.0}},
        {"info": {"sector": "Utilities", "trailingPE": 20.0}},
        {"info": {"sector": "Utilities", "trailingPE": 22.0}},
        {"info": {"sector": "Utilities", "trailingPE": 24.0}},
        {"info": {"sector": "Utilities", "trailingPE": 26.0}},
    ]
    stats = compute_sector_pe_stats(entries, min_sample_size=4)
    # Utilities has 4 samples -> reliable sector median
    assert "Utilities" in stats["sector_medians"]
    # Healthcare only has 2 samples -> excluded from sector_medians, falls back to universe median
    assert "Healthcare" not in stats["sector_medians"]
    assert stats["universe_median"] is not None

    hc = compute_fundamental({"sector": "Healthcare", "trailingPE": 30.0}, sector_pe_map=stats)
    assert hc["pe_benchmark_source"] == "universe"
    assert hc["sector_pe_sample_size"] == 2


def test_scorer_reports_overall_completeness():
    tech = compute_technical(None)
    fund = compute_fundamental({})
    risk = compute_risk(None)
    scored = score_stock("EMPTY.NS", 100.0, tech, fund, risk)
    assert scored["total_score"] == 50.0
    assert scored["data_completeness_pct"] == 0.0


def test_config_validation_rejects_bad_weights_and_prices():
    valid = {
        "MIN_PRICE": 1,
        "MAX_PRICE": 2000,
        "BUDGET": 2000,
        "TOP_N": 20,
        "WEIGHTS": {"fundamentals": 0.4, "technical": 0.4, "risk": 0.2},
    }
    assert validate_config(valid)["MAX_PRICE"] == 2000

    bad_prices = dict(valid, MIN_PRICE=2500, MAX_PRICE=2000)
    with pytest.raises(ValueError, match="MIN_PRICE"):
        validate_config(bad_prices)

    bad_weights = dict(valid, WEIGHTS={"fundamentals": 0.5, "technical": 0.5, "risk": 0.5})
    with pytest.raises(ValueError, match="sum to 1.0"):
        validate_config(bad_weights)
