# Indian Stock Analyzer

> **DISCLAIMER: This tool is for educational and informational purposes only. It does NOT place trades, provide financial advice, or guarantee returns. Always consult a SEBI-registered financial advisor before investing.**

## Overview
A Python-based equity analysis and ranking tool for the top 200 NSE-listed Indian companies (Nifty 200). It evaluates each stock across **Fundamentals (40%)**, **Technicals (40%)**, and **Risk (20%)**, filters by your budget (`MIN_PRICE` to `MAX_PRICE`, default `₹1 – ₹2,000`), cross-verifies prices across multiple sources, and outputs ranked recommendations with buy zones, stop-loss levels, share counts, data completeness %, and plain-English reasons.

### Data Sources (with thread-safe caching, rate limiting, retries & fallbacks)
1. **NiftyIndices CSV / NSE** — live Nifty 200 constituents list (with 200-stock hardcoded fallback) & optional `nsepython` live quotes.
2. **yfinance (`.NS`)** — 2-year OHLCV price history, basic fundamentals, and Nifty 50 (`^NSEI`) benchmark for beta.
3. **Screener.in** — ROCE, ROE, Stock P/E, Dividend Yield, 3-year/TTM sales & profit growth, and price cross-check.
4. **Moneycontrol** — live NSE price cross-verification via ISIN/symbol lookup.

### Scoring & Safeguards
- **Technical (40%)**: 50/200-day SMA (Golden/Death Cross), RSI(14), MACD, Bollinger Bands, 20d/50d volume trend, 52-week high/low position, 1m/3m/6m momentum.
- **Fundamental (40%)**:
  - **Standard companies**: P/E vs sector average (requires `>= 4` peers; falls back to universe median), P/B, ROE, ROCE, Debt-to-Equity, revenue & profit growth, dividend yield.
  - **Banks & Financial Services**: Scored on a dedicated financial rubric (`P/B`, `ROE`, `P/E`, profit growth, dividend yield), excluding `D/E` and `ROCE` which are non-comparable for lenders.
- **Risk (20%)**: 30-day annualized volatility, 1-year max drawdown, beta vs Nifty 50.
- **Neutral Missing-Data Handling**: Missing metrics contribute a neutral `50.0` baseline instead of being dropped or inflating partial averages, and each pick reports `data_completeness_pct`.

## Setup (Windows)

### Prerequisites
- Python 3.10+ (tested on Python 3.13.15)
- pip

### Install
```bat
cd c:\Users\letss\OneDrive\Desktop\bot
pip install -r requirements.txt
```

## How to Run

### 1. Live Web UI (Local on Windows)
Double-click `run_ui.bat` or run:
```bat
python web_app.py
```
This starts the dashboard at `http://127.0.0.1:5000` and opens your browser. Click **Fetch Live Data & Analyze** to stream live Nifty 200 data, inspect interactive Plotly charts, and download CSV/Excel reports.

### 2. Deploy to Vercel
The project includes [vercel.json](vercel.json), [api/index.py](api/index.py), and [public/index.html](public/index.html):
- Pure `pandas`/`numpy` indicator math keeps the Python bundle well under Vercel's 250 MB serverless limit.
- The Web UI fetches stocks in 12-ticker chunks (`/api/analyze-batch`) so full 200-stock runs complete cleanly within Vercel function timeouts.
- When `VERCEL` is detected, disk caches and temp reports automatically use `/tmp`.

Deploy via Vercel CLI:
```bat
npm i -g vercel
vercel --prod
```
Or push this repository to GitHub and import it in the Vercel dashboard (Zero-Config Python + Static `public/`).

### 3. One-Click CLI Run (Windows)
Double-click `run.bat` or run:
```bat
run.bat
```

### Command Line Options
```bat
:: Full Nifty 200 analysis + backtest + reports
python main.py

:: Quick test on first 20 stocks
python main.py --limit 20

:: Clear cache before fetching fresh data
python main.py --clear-cache

:: Skip backtest
python main.py --no-backtest

:: Run daily after market close (15:35 IST, skips weekends & NSE holidays)
python main.py --schedule
```
Or double-click `run_scheduler.bat` to keep the daily post-market IST scheduler running.

### Run Offline Test Suite
```bat
pytest -v
```

## Configuration
Edit `config.yaml` to customize (validated on startup):
| Parameter | Default | Description |
|---|---|---|
| `MAX_PRICE` | `2000` | Maximum stock price filter (₹) |
| `MIN_PRICE` | `1` | Minimum stock price filter (₹, must be `< MAX_PRICE`) |
| `BUDGET` | `2000` | Budget per stock (₹) to compute share count |
| `TOP_N` | `20` | Number of top recommendations to display |
| `WEIGHTS` | `0.40 / 0.40 / 0.20` | Weights for `fundamentals`, `technical`, `risk` (must sum to `1.0`) |
| `TEST_STOCK_LIMIT` | `0` | `0` = analyze all Nifty 200; set e.g. `20` for quick tests |
| `MAX_WORKERS` | `4` | Bounded parallel fetch workers (1–16) |
| `REQUEST_TIMEOUT_SEC` | `15` | Timeout per external request in seconds |
| `PRICE_MISMATCH_PCT` | `5.0` | Flag stocks when sources differ by more than this % |
| `CACHE_TTL_HOURS` | `4` | Disk cache time-to-live in hours |
| `BACKTEST_YEARS` | `2` | Historical backtest lookback window (years) |
| `BACKTEST_COST_BPS` | `15.0` | One-way brokerage/STT/charges in bps |
| `BACKTEST_SLIPPAGE_BPS` | `10.0` | One-way slippage in bps |
| `SCHEDULE_TIME_IST` | `"15:35"` | Daily scheduler trigger time in `Asia/Kolkata` (IST) |

## Output (`reports/` folder)
Every run generates:
- **Terminal Table**: Ranked top picks with price, score, rating (`Strong Buy` / `Buy` / `Hold` / `Avoid`), data completeness %, buy zone, stop-loss, shares for ₹2,000, approx amount, 2-3 line reason, data sources used, and skipped stocks.
- **`stock_report_YYYYMMDD_HHMMSS.csv`** — full tabular dataset.
- **`stock_report_YYYYMMDD_HHMMSS.xlsx`** — color-coded Excel workbook with `Top Picks` and `Run Summary` sheets.
- **`dashboard_YYYYMMDD_HHMMSS.html`** — interactive HTML dashboard with summary table + Plotly charts (Price, SMA50, SMA200, Bollinger Bands, Stop-Loss, RSI) for top picks.
- **Point-in-Time Backtest Summary** — Technical + Risk monthly backtest with turnover-based costs/slippage, max drawdown, hit rate, and comparisons against Nifty 50 (`^NSEI`) and the equal-weight universe.

## Known Limitations
1. **Backtest excludes fundamentals:** Free APIs (`yfinance`, Screener.in public pages, Moneycontrol) do not provide historical point-in-time quarterly fundamentals; therefore, the backtest evaluates **Technical + Risk scores only** to avoid look-ahead bias.
2. **Survivorship bias:** The backtest evaluates today's Nifty 200 constituent list backward across the 2-year window; delisted or rotated-out index members are not included.
3. **Small `--limit` runs & Sector P/E:** When running with `--limit 20`, many sectors have fewer than 4 stocks, so those stocks fall back to the broader universe median P/E. Run without `--limit` for full Nifty 200 sector comparisons.
4. **Unofficial web endpoints:** Screener.in and Moneycontrol endpoints are public web endpoints; heavy/frequent uncached scraping may trigger HTTP 429 rate limits (handled gracefully via circuit breakers and disk caching).
5. **NSE holiday list:** `DEFAULT_NSE_HOLIDAYS` in `stock_analyzer/scheduler.py` includes standard 2025–2027 NSE equity holidays and should be updated annually when NSE publishes new circulars.
6. **Not financial advice:** Algorithmic scores do not account for breaking news, corporate actions, governance events, or your personal risk tolerance.
