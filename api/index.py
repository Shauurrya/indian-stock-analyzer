"""
Flask Web & Serverless API for Indian Stock Analyzer (Vercel + Local).
Supports chunked live fetching so full 200-stock analysis works within
Vercel serverless function timeouts as well as locally.

DISCLAIMER: For analysis only. No trades are placed.
"""
import concurrent.futures
import logging
import os
import sys
from datetime import datetime, timedelta, timezone

import numpy as np
import pandas as pd
from flask import Flask, Response, jsonify, request, send_from_directory

# Ensure project root is on sys.path when executed by Vercel's runtime
ROOT_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if ROOT_DIR not in sys.path:
    sys.path.insert(0, ROOT_DIR)

from stock_analyzer.analysis.fundamental import compute_fundamental, compute_sector_pe_stats
from stock_analyzer.analysis.risk import _get_nifty_returns, compute_risk
from stock_analyzer.analysis.scorer import score_stock
from stock_analyzer.analysis.technical import calc_bbands, calc_rsi, compute_technical
from stock_analyzer.backtest.backtest import run_backtest
from stock_analyzer.config import load_config, validate_config
from stock_analyzer.data.cache import IS_VERCEL, get_cache, init_cache
from stock_analyzer.data.fetcher import fetch_stock_data
from stock_analyzer.data.nifty200 import get_nifty200_constituents
from stock_analyzer.output.excel_csv import build_excel_bytes, build_export_dataframe

logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(levelname)s] %(name)s: %(message)s")
logger = logging.getLogger("api")

PUBLIC_DIR = os.path.join(ROOT_DIR, "public")
IST = timezone(timedelta(hours=5, minutes=30))

app = Flask(__name__, static_folder=PUBLIC_DIR, static_url_path="")

_INFO_KEEP_KEYS = (
    "sector",
    "industry",
    "trailingPE",
    "forwardPE",
    "priceToBook",
    "returnOnEquity",
    "debtToEquity",
    "revenueGrowth",
    "earningsGrowth",
    "dividendYield",
)


def _clean_float_list(series: pd.Series) -> list:
    out = []
    for v in series:
        try:
            fv = float(v)
            out.append(round(fv, 2) if np.isfinite(fv) else None)
        except Exception:
            out.append(None)
    return out


def _compact_info(info: dict) -> dict:
    if not info:
        return {}
    return {k: info.get(k) for k in _INFO_KEEP_KEYS if info.get(k) is not None}


def _compact_history(history: pd.DataFrame) -> dict:
    tail = history.tail(520)
    return {
        "dates": [d.strftime("%Y-%m-%d") for d in tail.index],
        "close": [round(float(x), 2) for x in tail["Close"].tolist()],
        "volume": [int(float(x)) if np.isfinite(x) else 0 for x in tail["Volume"].tolist()],
    }


def _df_from_compact(h: dict) -> pd.DataFrame:
    dates = pd.to_datetime(h["dates"])
    close = np.array(h["close"], dtype=float)
    volume = np.array(h.get("volume", [0] * len(close)), dtype=float)
    return pd.DataFrame(
        {
            "Open": close,
            "High": close,
            "Low": close,
            "Close": close,
            "Volume": volume,
        },
        index=dates,
    )


def _chart_payload(history: pd.DataFrame) -> dict:
    full_close = history["Close"].astype(float)
    tail = history.tail(252)
    dates = tail.index

    sma50 = full_close.rolling(50).mean().loc[dates]
    sma200 = full_close.rolling(200).mean().loc[dates] if len(full_close) >= 200 else None
    bbl, _, bbu = calc_bbands(full_close, length=20, std=2.0)
    rsi = calc_rsi(full_close, length=14).loc[dates]

    return {
        "dates": [d.strftime("%Y-%m-%d") for d in dates],
        "close": _clean_float_list(tail["Close"]),
        "sma50": _clean_float_list(sma50),
        "sma200": _clean_float_list(sma200) if sma200 is not None else [],
        "bb_upper": _clean_float_list(bbu.loc[dates]),
        "bb_lower": _clean_float_list(bbl.loc[dates]),
        "rsi": _clean_float_list(rsi),
    }


def _merged_config(user_cfg: dict | None = None) -> dict:
    cfg = load_config()
    if user_cfg:
        for k, v in user_cfg.items():
            if k == "WEIGHTS" and isinstance(v, dict):
                cfg["WEIGHTS"].update(v)
            elif k in cfg:
                cfg[k] = v
    return validate_config(cfg)


@app.route("/")
def index():
    return send_from_directory(PUBLIC_DIR, "index.html")


@app.route("/api/health", methods=["GET"])
def health():
    cfg = load_config()
    return jsonify({
        "status": "ok",
        "environment": "vercel" if IS_VERCEL else "local",
        "disclaimer": "FOR ANALYSIS ONLY. NO TRADES PLACED. NOT FINANCIAL ADVICE.",
        "defaults": {
            "MIN_PRICE": cfg["MIN_PRICE"],
            "MAX_PRICE": cfg["MAX_PRICE"],
            "BUDGET": cfg["BUDGET"],
            "TOP_N": cfg["TOP_N"],
            "WEIGHTS": cfg["WEIGHTS"],
            "USE_SCREENER": cfg["USE_SCREENER"],
            "USE_MONEYCONTROL": cfg["USE_MONEYCONTROL"],
            "USE_NSE": cfg["USE_NSE"],
            "PRICE_MISMATCH_PCT": cfg["PRICE_MISMATCH_PCT"],
            "BACKTEST_YEARS": cfg["BACKTEST_YEARS"],
            "BACKTEST_COST_BPS": cfg["BACKTEST_COST_BPS"],
            "BACKTEST_SLIPPAGE_BPS": cfg["BACKTEST_SLIPPAGE_BPS"],
        },
    })


@app.route("/api/universe", methods=["GET"])
def universe():
    cfg = load_config()
    init_cache(
        cache_dir=cfg.get("CACHE_DIR", ".cache"),
        ttl_hours=float(cfg.get("CACHE_TTL_HOURS", 4)),
        delay_sec=float(cfg.get("REQUEST_DELAY_SEC", 0.35)),
    )
    limit = request.args.get("limit", default=200, type=int)
    use_nse = request.args.get("use_nse", default="true").lower() == "true"

    tickers, meta, source = get_nifty200_constituents(use_nse=use_nse)
    if limit and limit > 0:
        tickers = tickers[:limit]
    return jsonify({
        "tickers": tickers,
        "meta": {t: meta.get(t, {}) for t in tickers},
        "universe_source": source,
        "total": len(tickers),
    })


@app.route("/api/analyze-batch", methods=["POST"])
def analyze_batch():
    body = request.get_json(silent=True) or {}
    tickers = body.get("tickers") or []
    meta = body.get("meta") or {}
    clear_cache = bool(body.get("clear_cache", False))

    try:
        cfg = _merged_config(body.get("config"))
    except ValueError as e:
        return jsonify({"error": str(e)}), 400

    init_cache(
        cache_dir=cfg.get("CACHE_DIR", ".cache"),
        ttl_hours=float(cfg.get("CACHE_TTL_HOURS", 4)),
        delay_sec=0.05 if IS_VERCEL else float(cfg.get("REQUEST_DELAY_SEC", 0.35)),
    )
    if clear_cache:
        get_cache().clear()

    max_price = float(cfg["MAX_PRICE"])
    min_price = float(cfg["MIN_PRICE"])
    use_screener = bool(cfg.get("USE_SCREENER", True))
    use_moneycontrol = bool(cfg.get("USE_MONEYCONTROL", True))
    use_nse = bool(cfg.get("USE_NSE", True))
    mismatch_pct = float(cfg.get("PRICE_MISMATCH_PCT", 5.0))
    timeout_sec = 5.0 if IS_VERCEL else float(cfg.get("REQUEST_TIMEOUT_SEC", 15.0))
    retries = 1 if IS_VERCEL else 3
    workers = min(6 if IS_VERCEL else int(cfg.get("MAX_WORKERS", 4)), 6, max(len(tickers), 1))

    entries = []
    skipped = []

    def _fetch_one(ticker: str):
        m = meta.get(ticker, {})
        sd = fetch_stock_data(
            ticker,
            isin=m.get("isin", ""),
            use_screener=use_screener,
            use_moneycontrol=use_moneycontrol,
            use_nse=use_nse,
            mismatch_threshold_pct=mismatch_pct,
            max_price_hint=max_price,
            min_price_hint=min_price,
            timeout_sec=timeout_sec,
            retries=retries,
        )
        return ticker, sd, m

    pool = concurrent.futures.ThreadPoolExecutor(max_workers=workers)
    fut_to_ticker = {pool.submit(_fetch_one, t): t for t in tickers}
    try:
        for fut in concurrent.futures.as_completed(fut_to_ticker, timeout=45.0 if IS_VERCEL else 90.0):
            ticker_name = fut_to_ticker[fut]
            try:
                ticker, sd, m = fut.result(timeout=1.0)
                if sd is None:
                    skipped.append(ticker)
                    continue
                entries.append({
                    "ticker": ticker,
                    "industry": m.get("industry", ""),
                    "company_name": m.get("company_name", ""),
                    "current_price": sd["current_price"],
                    "info": _compact_info(sd["info"]),
                    "screener": sd.get("screener", {}),
                    "moneycontrol": sd.get("moneycontrol", {}),
                    "sources_used": sd.get("sources_used", ["yfinance"]),
                    "cross_prices": sd.get("cross_prices", {}),
                    "price_mismatch": sd.get("price_mismatch", False),
                    "price_mismatch_pct": sd.get("price_mismatch_pct", 0.0),
                    "mismatch_detail": sd.get("mismatch_detail", ""),
                    "history": _compact_history(sd["history"]),
                })
            except Exception as e:
                logger.warning(f"[api] Batch item error ({ticker_name}): {e}")
                skipped.append(ticker_name)
    except concurrent.futures.TimeoutError:
        for fut, t in fut_to_ticker.items():
            if not fut.done():
                logger.warning(f"[api] Batch timeout skipping {t}")
                skipped.append(t)
    finally:
        pool.shutdown(wait=False, cancel_futures=True)

    return jsonify({"entries": entries, "skipped": skipped})


@app.route("/api/finalize", methods=["POST"])
def finalize():
    body = request.get_json(silent=True) or {}
    raw_entries = body.get("entries") or []
    skipped_missing = list(body.get("skipped") or [])
    universe_source = body.get("universe_source") or "Nifty 200"
    do_backtest = bool(body.get("run_backtest", True))

    try:
        cfg = _merged_config(body.get("config"))
    except ValueError as e:
        return jsonify({"error": str(e)}), 400

    init_cache(
        cache_dir=cfg.get("CACHE_DIR", ".cache"),
        ttl_hours=float(cfg.get("CACHE_TTL_HOURS", 4)),
        delay_sec=float(cfg.get("REQUEST_DELAY_SEC", 0.35)),
    )

    if not raw_entries:
        return jsonify({"error": "No stock data entries to rank."}), 400

    min_price = float(cfg["MIN_PRICE"])
    max_price = float(cfg["MAX_PRICE"])
    budget = float(cfg["BUDGET"])
    top_n = int(cfg["TOP_N"])
    weights = cfg["WEIGHTS"]

    sector_pe_stats = compute_sector_pe_stats(raw_entries)
    nifty_ret = _get_nifty_returns()

    all_results = []
    filtered_out = []
    bt_entries = []
    sources_seen = {universe_source}

    for entry in raw_entries:
        ticker = entry["ticker"]
        price = float(entry["current_price"])
        for s in entry.get("sources_used", []):
            sources_seen.add(s)

        hist_df = _df_from_compact(entry["history"])
        bt_entries.append({"ticker": ticker, "history": hist_df})

        if not (min_price <= price <= max_price):
            filtered_out.append(ticker)
            continue

        tech = compute_technical(hist_df)
        fund = compute_fundamental(
            entry.get("info", {}),
            screener=entry.get("screener"),
            moneycontrol=entry.get("moneycontrol"),
            sector_pe_map=sector_pe_stats,
            fallback_industry=entry.get("industry", ""),
        )
        risk = compute_risk(hist_df, nifty_returns=nifty_ret)

        scored = score_stock(
            ticker=ticker,
            current_price=price,
            tech=tech,
            fund=fund,
            risk=risk,
            weights=weights,
            budget=budget,
            sources_used=entry.get("sources_used"),
            cross_prices=entry.get("cross_prices"),
            price_mismatch=entry.get("price_mismatch", False),
            price_mismatch_pct=entry.get("price_mismatch_pct", 0.0),
            mismatch_detail=entry.get("mismatch_detail", ""),
        )
        scored["company_name"] = entry.get("company_name", "")
        scored["_hist_df"] = hist_df
        all_results.append(scored)

    ranked = sorted(all_results, key=lambda x: x["total_score"], reverse=True)

    # Attach interactive browser chart series for top 25 picks
    for idx, r in enumerate(ranked):
        hist_df = r.pop("_hist_df", None)
        if idx < max(top_n, 25) and hist_df is not None:
            r["chart"] = _chart_payload(hist_df)

    bt_summary = None
    if do_backtest and bt_entries:
        bt = run_backtest(
            bt_entries,
            weights=weights,
            budget=budget,
            years=int(cfg.get("BACKTEST_YEARS", 2)),
            min_price=min_price,
            max_price=max_price,
            cost_bps=float(cfg.get("BACKTEST_COST_BPS", 15.0)),
            slippage_bps=float(cfg.get("BACKTEST_SLIPPAGE_BPS", 10.0)),
            nifty_returns=nifty_ret,
        )
        bt_summary = {k: v for k, v in bt.items() if k != "records_df"}

    ts_disp = datetime.now(IST).strftime("%Y-%m-%d %H:%M:%S IST")
    return jsonify({
        "ranked": ranked,
        "top_n": top_n,
        "filtered_out": filtered_out,
        "skipped_missing": skipped_missing,
        "universe_count": len(raw_entries) + len(skipped_missing),
        "sources_summary": sorted(sources_seen),
        "timestamp_display": ts_disp,
        "backtest": bt_summary,
        "disclaimer": "FOR ANALYSIS ONLY. NO TRADES PLACED. NOT FINANCIAL ADVICE.",
    })


@app.route("/api/export/csv", methods=["POST"])
def export_csv():
    body = request.get_json(silent=True) or {}
    ranked = body.get("ranked") or []
    # Strip chart payloads before flattening
    clean = [{k: v for k, v in r.items() if k != "chart"} for r in ranked]
    df = build_export_dataframe(clean)
    csv_text = df.to_csv(index=False, encoding="utf-8-sig")
    ts = datetime.now(IST).strftime("%Y%m%d_%H%M%S")
    return Response(
        csv_text,
        mimetype="text/csv",
        headers={"Content-Disposition": f"attachment; filename=stock_report_{ts}.csv"},
    )


@app.route("/api/export/xlsx", methods=["POST"])
def export_xlsx():
    body = request.get_json(silent=True) or {}
    ranked = body.get("ranked") or []
    meta = body.get("meta") or {}
    clean = [{k: v for k, v in r.items() if k != "chart"} for r in ranked]
    xlsx_bytes = build_excel_bytes(clean, meta=meta)
    ts = datetime.now(IST).strftime("%Y%m%d_%H%M%S")
    return Response(
        xlsx_bytes,
        mimetype="application/vnd.openxmlformats-officedocument.spreadsheetml.sheet",
        headers={"Content-Disposition": f"attachment; filename=stock_report_{ts}.xlsx"},
    )
