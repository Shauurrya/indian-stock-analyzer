"""
Main orchestrator for the Indian Stock Analyzer.
DISCLAIMER: For analysis only. No trades are placed.

Usage:
    python main.py
    python main.py --limit 20
    python main.py --schedule
"""
import argparse
import concurrent.futures
import logging
import os
import sys
import threading
from datetime import datetime

# Ensure UTF-8 output on Windows consoles without crashing on symbols
if hasattr(sys.stdout, "reconfigure"):
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")
if hasattr(sys.stderr, "reconfigure"):
    sys.stderr.reconfigure(encoding="utf-8", errors="replace")

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(name)s: %(message)s",
    handlers=[
        logging.StreamHandler(sys.stdout),
        logging.FileHandler("stock_analyzer.log", encoding="utf-8"),
    ],
)
logger = logging.getLogger("main")

try:
    from rich.console import Console
    from rich.progress import BarColumn, Progress, SpinnerColumn, TextColumn, TimeElapsedColumn
    _RICH = True
    console = Console()
except ImportError:
    _RICH = False
    console = None

from stock_analyzer.analysis.fundamental import compute_fundamental, compute_sector_pe_stats
from stock_analyzer.analysis.risk import compute_risk
from stock_analyzer.analysis.scorer import score_stock
from stock_analyzer.analysis.technical import compute_technical
from stock_analyzer.backtest.backtest import run_backtest
from stock_analyzer.config import load_config
from stock_analyzer.data.cache import get_cache, init_cache
from stock_analyzer.data.fetcher import fetch_stock_data
from stock_analyzer.data.nifty200 import get_nifty200_constituents
from stock_analyzer.output.dashboard import generate_dashboard
from stock_analyzer.output.excel_csv import save_reports
from stock_analyzer.output.terminal import print_results
from stock_analyzer.scheduler import start_scheduler


def run_analysis(limit_override: int | None = None, skip_backtest: bool = False, clear_cache: bool = False):
    logger.info("=" * 60)
    logger.info("Indian Stock Analyzer — ANALYSIS ONLY. NO TRADES PLACED.")
    logger.info("=" * 60)

    cfg = load_config()
    max_price = float(cfg.get("MAX_PRICE", 2000))
    min_price = float(cfg.get("MIN_PRICE", 1))
    budget = float(cfg.get("BUDGET", 2000))
    top_n = int(cfg.get("TOP_N", 20))
    weights = cfg.get("WEIGHTS", {"fundamentals": 0.4, "technical": 0.4, "risk": 0.2})
    use_screener = bool(cfg.get("USE_SCREENER", True))
    use_moneycontrol = bool(cfg.get("USE_MONEYCONTROL", True))
    use_nse = bool(cfg.get("USE_NSE", True))
    mismatch_pct = float(cfg.get("PRICE_MISMATCH_PCT", 5.0))
    cache_dir = cfg.get("CACHE_DIR", ".cache")
    ttl_hours = float(cfg.get("CACHE_TTL_HOURS", 4))
    delay_sec = float(cfg.get("REQUEST_DELAY_SEC", 0.35))
    timeout_sec = float(cfg.get("REQUEST_TIMEOUT_SEC", 15.0))
    max_workers = int(cfg.get("MAX_WORKERS", 4))
    test_limit = int(limit_override if limit_override is not None else cfg.get("TEST_STOCK_LIMIT", 0))
    backtest_years = int(cfg.get("BACKTEST_YEARS", 2))
    backtest_cost_bps = float(cfg.get("BACKTEST_COST_BPS", 15.0))
    backtest_slippage_bps = float(cfg.get("BACKTEST_SLIPPAGE_BPS", 10.0))

    os.makedirs("reports", exist_ok=True)
    init_cache(cache_dir=cache_dir, ttl_hours=ttl_hours, delay_sec=delay_sec)
    if clear_cache:
        get_cache().clear()
        logger.info("Disk cache cleared.")

    # 1. Fetch Nifty 200 constituents
    logger.info("Fetching Nifty 200 constituent list...")
    all_tickers, ticker_meta, universe_source = get_nifty200_constituents(use_nse=use_nse)
    if test_limit > 0:
        tickers = all_tickers[:test_limit]
        logger.info(f"Limit active: processing {len(tickers)} of {len(all_tickers)} stocks.")
    else:
        tickers = all_tickers
        logger.info(f"Processing all {len(tickers)} Nifty 200 stocks.")

    # 2. Fetch raw data for universe (bounded parallel workers + thread-safe rate limiter & cache)
    fetched_entries = []
    skipped_missing = []
    progress_lock = threading.Lock()
    completed_count = 0

    def _fetch_one(ticker: str):
        meta_info = ticker_meta.get(ticker, {})
        try:
            sd = fetch_stock_data(
                ticker,
                isin=meta_info.get("isin", ""),
                use_screener=use_screener,
                use_moneycontrol=use_moneycontrol,
                use_nse=use_nse,
                mismatch_threshold_pct=mismatch_pct,
                max_price_hint=max_price,
                min_price_hint=min_price,
                timeout_sec=timeout_sec,
            )
            if sd is not None:
                sd["industry"] = meta_info.get("industry", "")
            return ticker, sd, None
        except Exception as e:
            return ticker, None, e

    def _fetch_all(task_id=None, progress=None):
        nonlocal completed_count
        total = len(tickers)
        workers = min(max_workers, max(total, 1))
        with concurrent.futures.ThreadPoolExecutor(max_workers=workers) as pool:
            futures = [pool.submit(_fetch_one, t) for t in tickers]
            for fut in concurrent.futures.as_completed(futures):
                ticker, sd, err = fut.result()
                with progress_lock:
                    completed_count += 1
                    if err is not None:
                        logger.warning(f"[main] Error fetching {ticker}: {err}")
                        skipped_missing.append(ticker)
                    elif sd is None:
                        skipped_missing.append(ticker)
                    else:
                        fetched_entries.append(sd)

                    if progress and task_id is not None:
                        progress.update(task_id, advance=1, description=f"[cyan]Fetched {ticker:<18}")
                    if completed_count % 20 == 0 or completed_count == total:
                        logger.info(
                            f"[progress] {completed_count}/{total} fetched "
                            f"({len(fetched_entries)} ok, {len(skipped_missing)} skipped)"
                        )

        # Preserve deterministic ticker order after parallel fetch
        order_map = {t: idx for idx, t in enumerate(tickers)}
        fetched_entries.sort(key=lambda e: order_map.get(e["ticker"], 999999))

    if _RICH and console:
        with Progress(
            SpinnerColumn(),
            TextColumn("[progress.description]{task.description}"),
            BarColumn(),
            TextColumn("[progress.percentage]{task.percentage:>3.0f}%"),
            TimeElapsedColumn(),
            console=console,
        ) as progress:
            tid = progress.add_task("Fetching stocks...", total=len(tickers))
            _fetch_all(task_id=tid, progress=progress)
    else:
        _fetch_all()

    if not fetched_entries:
        logger.error("No stock data fetched. Check your internet connection and try again.")
        sys.exit(1)

    # 3. Compute sector average P/E across fetched universe (min sample size guarded)
    sector_pe_stats = compute_sector_pe_stats(fetched_entries)

    # 4. Filter by price & score eligible stocks
    all_results = []
    filtered_out = []
    # Backtest receives full OHLCV history across ALL fetched tickers (no today's price filter,
    # no today's fundamentals -> avoids look-ahead bias on price & financials).
    stock_data_for_backtest = [
        {"ticker": sd["ticker"], "history": sd["history"]}
        for sd in fetched_entries
    ]
    sources_seen = {universe_source}

    for sd in fetched_entries:
        ticker = sd["ticker"]
        current_price = sd["current_price"]
        for s in sd.get("sources_used", []):
            sources_seen.add(s)

        if not (min_price <= current_price <= max_price):
            filtered_out.append(ticker)
            continue

        try:
            tech = compute_technical(sd["history"])
            fund = compute_fundamental(
                sd["info"],
                screener=sd.get("screener"),
                moneycontrol=sd.get("moneycontrol"),
                sector_pe_map=sector_pe_stats,
                fallback_industry=sd.get("industry", ""),
            )
            risk = compute_risk(sd["history"])

            result = score_stock(
                ticker=ticker,
                current_price=current_price,
                tech=tech,
                fund=fund,
                risk=risk,
                weights=weights,
                budget=budget,
                sources_used=sd.get("sources_used"),
                cross_prices=sd.get("cross_prices"),
                price_mismatch=sd.get("price_mismatch", False),
                price_mismatch_pct=sd.get("price_mismatch_pct", 0.0),
                mismatch_detail=sd.get("mismatch_detail", ""),
            )
            result["_history"] = sd["history"]
            all_results.append(result)
        except Exception as e:
            logger.warning(f"[main] Analysis error for {ticker}: {e}")
            skipped_missing.append(ticker)

    logger.info(
        f"Fetched: {len(fetched_entries)} | Within Rs {min_price:,.0f}-Rs {max_price:,.0f}: {len(all_results)} "
        f"| Outside price limit: {len(filtered_out)} | Skipped (missing data): {len(skipped_missing)}"
    )

    if not all_results:
        logger.error(f"No stocks found within price filter Rs {min_price} - Rs {max_price}.")
        sys.exit(1)

    ranked = sorted(all_results, key=lambda x: x["total_score"], reverse=True)

    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    timestamp_disp = datetime.now().strftime("%Y-%m-%d %H:%M:%S IST")
    sources_summary = sorted(sources_seen)

    run_meta = {
        "timestamp_display": timestamp_disp,
        "sources_summary": sources_summary,
        "universe_source": universe_source,
        "total_universe": len(tickers),
        "filtered_out_count": len(filtered_out),
        "skipped_missing": skipped_missing,
        "mismatch_threshold_pct": mismatch_pct,
    }

    # 5. Terminal Output
    print_results(
        ranked,
        budget=budget,
        top_n=top_n,
        min_price=min_price,
        max_price=max_price,
        sources_summary=sources_summary,
        skipped_missing=skipped_missing,
        filtered_out_count=len(filtered_out),
        total_universe=len(tickers),
        timestamp_str=timestamp_disp,
    )

    # 6. CSV & Excel Reports
    paths = save_reports(ranked, timestamp=timestamp, meta=run_meta)
    logger.info(f"Reports saved: CSV -> {paths.get('csv')} | XLSX -> {paths.get('xlsx')}")

    # 7. Interactive HTML Dashboard
    dash_path = generate_dashboard(ranked, top_n=min(top_n, 15), timestamp=timestamp, meta=run_meta)
    if dash_path:
        logger.info(f"Dashboard -> {dash_path}")

    # 8. Backtest
    if not skip_backtest:
        logger.info("Running historical backtest...")
        try:
            bt = run_backtest(
                stock_data_for_backtest,
                weights=weights,
                budget=budget,
                years=backtest_years,
                min_price=min_price,
                max_price=max_price,
                cost_bps=backtest_cost_bps,
                slippage_bps=backtest_slippage_bps,
            )
            if _RICH and console:
                console.print("\n[bold cyan]Backtest Summary[/bold cyan]")
                console.print(bt.get("summary", "No summary."))
            else:
                print("\n=== Backtest Summary ===")
                print(bt.get("summary", "No summary."))
        except Exception as e:
            logger.warning(f"[main] Backtest error: {e}")

    if _RICH and console:
        console.print("\n[bold green]Done![/bold green] Reports saved to [bold]reports/[/bold] (CSV, Excel, HTML Dashboard).")
        console.print("[bold red]DISCLAIMER: FOR ANALYSIS ONLY. NO TRADES PLACED. NOT FINANCIAL ADVICE.[/bold red]")
    else:
        print("\nDone! Reports saved to reports/.")
        print("DISCLAIMER: FOR ANALYSIS ONLY. NO TRADES PLACED. NOT FINANCIAL ADVICE.")


def main():
    parser = argparse.ArgumentParser(description="Indian Stock Analyzer (Analysis Only — No Trades)")
    parser.add_argument("--limit", type=int, default=None, help="Override TEST_STOCK_LIMIT (0 = all Nifty 200)")
    parser.add_argument("--no-backtest", action="store_true", help="Skip historical backtest")
    parser.add_argument("--clear-cache", action="store_true", help="Clear disk cache before running")
    parser.add_argument("--schedule", action="store_true", help="Run daily after market close (15:35 IST, Mon-Fri)")
    args = parser.parse_args()

    if args.schedule:
        cfg = load_config()
        sched_time = str(cfg.get("SCHEDULE_TIME_IST", "15:35"))
        start_scheduler(lambda: run_analysis(limit_override=args.limit, skip_backtest=args.no_backtest), time_ist=sched_time)
    else:
        run_analysis(limit_override=args.limit, skip_backtest=args.no_backtest, clear_cache=args.clear_cache)


if __name__ == "__main__":
    main()
