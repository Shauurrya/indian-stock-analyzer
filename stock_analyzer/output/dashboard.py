"""
Interactive HTML Dashboard using Plotly:
  - Summary metadata (timestamp, data sources, skipped stocks, disclaimer)
  - Ranked Top Picks table (price, score, rating, buy zone, stop-loss, shares, reason)
  - Subplots for each top pick: Price + SMA50 + SMA200 + Bollinger Bands + RSI(14)
Saves to reports/dashboard_YYYYMMDD_HHMMSS.html
DISCLAIMER: For analysis only. No trades are placed.
"""
import html as html_lib
import logging
import os
from datetime import datetime
from typing import List, Optional

logger = logging.getLogger(__name__)

REPORTS_DIR = os.path.join(
    os.path.dirname(os.path.dirname(os.path.dirname(__file__))), "reports"
)

try:
    import plotly.graph_objects as go
    from plotly.subplots import make_subplots
    _PLOTLY_AVAILABLE = True
except ImportError:
    _PLOTLY_AVAILABLE = False
    logger.warning("plotly not installed — pip install plotly")

from ..analysis.technical import calc_bbands, calc_rsi


def _col_by_prefix(df, prefix: str):
    for col in df.columns:
        if str(col).startswith(prefix):
            return df[col]
    return None


def generate_dashboard(
    ranked: List[dict],
    top_n: int = 10,
    timestamp: Optional[str] = None,
    meta: Optional[dict] = None,
) -> Optional[str]:
    """
    Generate standalone HTML dashboard for the top `top_n` stocks.
    Returns the path to the saved HTML file, or None on failure.
    """
    os.makedirs(REPORTS_DIR, exist_ok=True)
    if timestamp is None:
        timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    meta = meta or {}

    html_path = os.path.join(REPORTS_DIR, f"dashboard_{timestamp}.html")
    top = ranked[:top_n]

    # Build summary HTML table for all top picks
    rows_html = []
    badge_colors = {
        "Strong Buy": "#16a34a",
        "Buy": "#ca8a04",
        "Hold": "#ea580c",
        "Avoid": "#dc2626",
    }
    for i, r in enumerate(top, 1):
        lbl = r.get("label", "")
        badge_bg = badge_colors.get(lbl, "#475569")
        ticker = html_lib.escape(r.get("ticker", "").replace(".NS", ""))
        sector = html_lib.escape(str(r.get("sector", "")))
        reason = html_lib.escape(str(r.get("reason", ""))).replace("\n", "<br>")
        mismatch_badge = (
            ' <span style="background:#b45309;color:#fff;padding:1px 5px;border-radius:4px;font-size:11px;">! MISMATCH</span>'
            if r.get("price_mismatch") else ""
        )
        rows_html.append(
            f"<tr>"
            f"<td>{i}</td>"
            f"<td><b>{ticker}</b>{mismatch_badge}<br><span class='sub'>{sector}</span></td>"
            f"<td class='num'>&#8377;{r.get('current_price', 0):,.2f}</td>"
            f"<td class='num'><b>{r.get('total_score', 0):.1f}</b><br>"
            f"<span class='sub'>F:{r.get('fundamental_score',0):.0f} T:{r.get('technical_score',0):.0f} R:{r.get('risk_score',0):.0f} | Data:{r.get('data_completeness_pct',0):.0f}%</span></td>"
            f"<td><span class='badge' style='background:{badge_bg}'>{html_lib.escape(lbl)}</span></td>"
            f"<td class='nowrap'>{html_lib.escape(r.get('buy_zone', ''))}</td>"
            f"<td class='num' style='color:#f87171'>&#8377;{r.get('stop_loss', 0):,.2f}</td>"
            f"<td class='num'>{r.get('shares', 0)}<br><span class='sub'>&#8377;{r.get('amount', 0):,.0f}</span></td>"
            f"<td class='reason'>{reason}</td>"
            f"</tr>"
        )

    charts_html = ""
    top_with_hist = [r for r in top if r.get("_history") is not None]

    if _PLOTLY_AVAILABLE and top_with_hist:
        n_stocks = len(top_with_hist)
        rows = n_stocks * 2
        row_heights = []
        subplot_titles = []
        for r in top_with_hist:
            row_heights.extend([0.68, 0.32])
            t = r["ticker"].replace(".NS", "")
            subplot_titles.append(
                f"{t} — Price, SMA50/200 & Bollinger Bands (Score: {r['total_score']:.1f} | {r['label']})"
            )
            subplot_titles.append(f"{t} — RSI(14)")

        spacing = min(0.02, 0.8 / max(rows - 1, 1))
        fig = make_subplots(
            rows=rows,
            cols=1,
            shared_xaxes=False,
            row_heights=row_heights,
            subplot_titles=subplot_titles,
            vertical_spacing=spacing,
        )

        for idx, r in enumerate(top_with_hist):
            price_row = idx * 2 + 1
            rsi_row = idx * 2 + 2
            hist = r["_history"].tail(252)  # Show last 1 year for crisp charts
            ticker = r["ticker"].replace(".NS", "")
            close = hist["Close"].astype(float)
            dates = hist.index

            full_close = r["_history"]["Close"].astype(float)
            sma50 = full_close.rolling(50).mean().loc[dates]
            sma200 = full_close.rolling(200).mean().loc[dates] if len(full_close) >= 200 else None

            bb_lower = bb_upper = None
            try:
                bbl_s, _, bbu_s = calc_bbands(full_close, length=20, std=2.0)
                bb_lower = bbl_s.loc[dates]
                bb_upper = bbu_s.loc[dates]
            except Exception:
                pass

            try:
                rsi_series = calc_rsi(full_close, length=14).loc[dates]
            except Exception:
                rsi_series = None

            fig.add_trace(
                go.Scatter(x=dates, y=close, name=f"{ticker} Close", line=dict(color="#38bdf8", width=1.8)),
                row=price_row, col=1,
            )
            fig.add_trace(
                go.Scatter(x=dates, y=sma50, name=f"{ticker} SMA50", line=dict(color="#f59e0b", width=1.1, dash="dot")),
                row=price_row, col=1,
            )
            if sma200 is not None:
                fig.add_trace(
                    go.Scatter(x=dates, y=sma200, name=f"{ticker} SMA200", line=dict(color="#ef4444", width=1.1, dash="dash")),
                    row=price_row, col=1,
                )
            if bb_upper is not None and bb_lower is not None:
                fig.add_trace(
                    go.Scatter(x=dates, y=bb_upper, name=f"{ticker} BB Upper", line=dict(color="#a855f7", width=0.8, dash="dot")),
                    row=price_row, col=1,
                )
                fig.add_trace(
                    go.Scatter(
                        x=dates, y=bb_lower, name=f"{ticker} BB Lower",
                        line=dict(color="#a855f7", width=0.8, dash="dot"),
                        fill="tonexty", fillcolor="rgba(168,85,247,0.08)",
                    ),
                    row=price_row, col=1,
                )

            # Stop-loss reference line
            if r.get("stop_loss"):
                fig.add_hline(
                    y=r["stop_loss"], line_dash="dot", line_color="#ef4444",
                    annotation_text=f"SL {r['stop_loss']:.1f}", row=price_row, col=1,
                )

            if rsi_series is not None:
                fig.add_trace(
                    go.Scatter(x=dates, y=rsi_series, name=f"{ticker} RSI", line=dict(color="#2dd4bf", width=1.3)),
                    row=rsi_row, col=1,
                )
                fig.add_hline(y=70, line_dash="dash", line_color="#f87171", row=rsi_row, col=1)
                fig.add_hline(y=30, line_dash="dash", line_color="#4ade80", row=rsi_row, col=1)

        fig.update_layout(
            height=430 * n_stocks,
            template="plotly_dark",
            showlegend=False,
            paper_bgcolor="#0f172a",
            plot_bgcolor="#1e293b",
            margin=dict(l=50, r=30, t=50, b=30),
        )
        charts_html = fig.to_html(full_html=False, include_plotlyjs=True)

    sources_str = html_lib.escape(", ".join(meta.get("sources_summary", ["yfinance"])))
    ts_disp = html_lib.escape(meta.get("timestamp_display", timestamp))
    skipped = meta.get("skipped_missing", [])
    skipped_str = html_lib.escape(", ".join(skipped)) if skipped else "None"

    full_html = f"""<!DOCTYPE html>
<html lang="en">
<head>
<meta charset="utf-8">
<title>Indian Stock Analyzer Dashboard ({ts_disp})</title>
<style>
  body {{ background:#0f172a; color:#e2e8f0; font-family:-apple-system,BlinkMacSystemFont,'Segoe UI',Roboto,sans-serif; margin:0; padding:24px; }}
  .container {{ max-width:1400px; margin:0 auto; }}
  h1 {{ color:#38bdf8; margin:0 0 8px 0; }}
  .meta {{ color:#94a3b8; font-size:13px; margin-bottom:14px; line-height:1.6; }}
  .disclaimer {{ background:#450a0a; border:1px solid #dc2626; color:#fecaca; padding:10px 14px; border-radius:8px; font-weight:600; margin-bottom:20px; }}
  table {{ border-collapse:collapse; width:100%; background:#1e293b; border-radius:8px; overflow:hidden; margin-bottom:28px; font-size:13px; }}
  th {{ background:#0284c7; color:#fff; padding:10px 12px; text-align:left; }}
  td {{ padding:10px 12px; border-bottom:1px solid #334155; vertical-align:top; }}
  tr:hover {{ background:#263549; }}
  .num {{ text-align:right; font-variant-numeric:tabular-nums; white-space:nowrap; }}
  .nowrap {{ white-space:nowrap; }}
  .sub {{ font-size:11px; color:#94a3b8; }}
  .badge {{ color:#fff; padding:3px 8px; border-radius:12px; font-size:11px; font-weight:700; white-space:nowrap; display:inline-block; }}
  .reason {{ font-size:12px; line-height:1.45; min-width:260px; }}
  .skipped {{ background:#1e293b; padding:10px 14px; border-radius:8px; font-size:12px; color:#94a3b8; margin-bottom:24px; }}
</style>
</head>
<body>
<div class="container">
  <h1>Indian Stock Analyzer — Top {len(top)} Recommendations</h1>
  <div class="meta">
    <b>Timestamp:</b> {ts_disp} &nbsp;|&nbsp;
    <b>Data Sources:</b> {sources_str} &nbsp;|&nbsp;
    <b>Universe:</b> {meta.get('total_universe', len(ranked))} Nifty 200 stocks &nbsp;|&nbsp;
    <b>Matching Price Filter:</b> {len(ranked)} &nbsp;|&nbsp;
    <b>Outside Price Limit:</b> {meta.get('filtered_out_count', 0)}
  </div>
  <div class="disclaimer">
    DISCLAIMER: FOR ANALYSIS AND EDUCATIONAL PURPOSES ONLY. NO TRADES ARE PLACED. THIS IS NOT FINANCIAL ADVICE.
  </div>
  <table>
    <thead>
      <tr>
        <th>#</th><th>Ticker</th><th>Price</th><th>Score</th><th>Rating</th>
        <th>Buy Zone</th><th>Stop-Loss</th><th>Shares (Budget)</th><th>Reason</th>
      </tr>
    </thead>
    <tbody>
      {"".join(rows_html)}
    </tbody>
  </table>
  <div class="skipped"><b>Skipped due to missing/insufficient data ({len(skipped)}):</b> {skipped_str}</div>
  <h2>Price, Moving Averages (50/200), Bollinger Bands &amp; RSI(14) Charts</h2>
  {charts_html if charts_html else "<p>Charts unavailable (install plotly &amp; pandas-ta).</p>"}
</div>
</body>
</html>"""

    with open(html_path, "w", encoding="utf-8") as f:
        f.write(full_html)
    logger.info(f"[dashboard] Saved -> {html_path}")
    return html_path
