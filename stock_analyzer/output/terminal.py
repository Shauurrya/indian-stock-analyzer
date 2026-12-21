"""
Rich terminal output: prints a ranked table of top stock picks with
buy zone, stop-loss, share count, data sources, skipped list, and disclaimer.
DISCLAIMER: For analysis only. No trades are placed.
"""
import logging
from datetime import datetime
from typing import List, Optional

logger = logging.getLogger(__name__)

try:
    from rich.console import Console
    from rich.table import Table
    from rich.panel import Panel
    from rich.text import Text
    from rich import box
    _RICH_AVAILABLE = True
except ImportError:
    _RICH_AVAILABLE = False
    logger.warning("rich not installed — pip install rich")


def print_results(
    ranked: List[dict],
    budget: float = 2000.0,
    top_n: int = 20,
    min_price: float = 1.0,
    max_price: float = 2000.0,
    sources_summary: Optional[List[str]] = None,
    skipped_missing: Optional[List[str]] = None,
    filtered_out_count: int = 0,
    total_universe: int = 0,
    timestamp_str: Optional[str] = None,
):
    """Print ranked stock analysis to the terminal."""
    now = timestamp_str or datetime.now().strftime("%Y-%m-%d %H:%M:%S IST")
    sources_txt = ", ".join(sources_summary or ["yfinance"])
    skipped_missing = skipped_missing or []

    if not ranked:
        print(f"No stocks matched price filter Rs {min_price:,.0f} - Rs {max_price:,.0f}.")
        if skipped_missing:
            print(f"Skipped due to missing data ({len(skipped_missing)}): {', '.join(skipped_missing)}")
        return

    top = ranked[:top_n]
    mismatches = [r for r in top if r.get("price_mismatch")]

    if not _RICH_AVAILABLE:
        print(f"\n=== Indian Stock Analyzer — Top {len(top)} Picks ({now}) ===")
        print(f"Data Sources: {sources_txt}")
        print(f"Price Filter: Rs {min_price:,.0f} - Rs {max_price:,.0f} | Budget: Rs {budget:,.0f}")
        for i, r in enumerate(top, 1):
            print(
                f"{i:>2}. {r['ticker'].replace('.NS',''):<14} Rs {r['current_price']:>8.2f}  "
                f"Score={r['total_score']:>5.1f} [{r['label']}]  "
                f"Buy={r['buy_zone']}  SL=Rs {r['stop_loss']:.2f}  "
                f"Shares={r['shares']} (Rs {r['amount']:.2f})"
            )
            print(f"    {r['reason'].replace(chr(10), ' ')}")
        if skipped_missing:
            print(f"\nSkipped (missing data, {len(skipped_missing)}): {', '.join(skipped_missing)}")
        print("\nDISCLAIMER: This is not financial advice. For analysis only. No trades are placed.")
        return

    console = Console()

    console.print(
        Panel(
            f"[bold cyan]Indian Stock Analyzer — Top {len(top)} Picks[/bold cyan]\n"
            f"[dim]Timestamp: {now}[/dim]\n"
            f"[dim]Universe: {total_universe} Nifty 200 stocks | Within price filter (Rs {min_price:,.0f}-Rs {max_price:,.0f}): {len(ranked)} | Outside price filter: {filtered_out_count} | Skipped (missing data): {len(skipped_missing)}[/dim]\n"
            f"[dim]Data Sources Used: {sources_txt}[/dim]\n"
            f"[bold yellow]DISCLAIMER: FOR ANALYSIS ONLY. NO TRADES PLACED. NOT FINANCIAL ADVICE.[/bold yellow]",
            expand=False,
        )
    )

    table = Table(
        title=f"Top {len(top)} Picks (Price <= Rs {max_price:,.0f} | Budget per stock: Rs {budget:,.0f})",
        box=box.ROUNDED,
        show_lines=True,
        header_style="bold magenta",
        highlight=True,
        expand=True,
    )

    table.add_column("#", style="bold white", justify="right", width=3)
    table.add_column("Ticker", style="bold cyan", width=13)
    table.add_column("Price", justify="right", style="green", width=10)
    table.add_column("Score / Rating", justify="center", width=13)
    table.add_column("Buy Zone / SL", width=18)
    table.add_column(f"Qty (Rs {budget:,.0f})", justify="right", width=11)
    table.add_column("Reason", ratio=3, min_width=32)

    label_styles = {
        "Strong Buy": "bold green",
        "Buy": "bold yellow",
        "Hold": "dark_orange",
        "Avoid": "bold red",
    }

    for i, r in enumerate(top, 1):
        score = r["total_score"]
        lbl = r["label"]
        lbl_style = label_styles.get(lbl, "white")

        score_cell = Text()
        score_cell.append(f"{score:.1f}/100\n", style=lbl_style)
        score_cell.append(f"{lbl}\n", style=lbl_style)
        score_cell.append(
            f"F{r['fundamental_score']:.0f}/T{r['technical_score']:.0f}/R{r['risk_score']:.0f}\n",
            style="dim",
        )
        score_cell.append(f"Data:{r.get('data_completeness_pct', 0):.0f}%", style="dim")

        ticker_disp = r["ticker"].replace(".NS", "")
        if r.get("price_mismatch"):
            ticker_disp += " [!]"
        sector_short = (r.get("sector") or "")[:13]

        zone_sl = (
            f"{r['buy_low']:,.0f}-{r['buy_high']:,.0f}\n"
            f"[red]SL: Rs {r['stop_loss']:,.2f}[/red]"
        )
        qty_amt = f"{r['shares']} sh\nRs {r['amount']:,.0f}"

        table.add_row(
            str(i),
            f"{ticker_disp}\n[dim]{sector_short}[/dim]",
            f"Rs {r['current_price']:,.2f}",
            score_cell,
            zone_sl,
            qty_amt,
            r.get("reason", ""),
        )

    console.print(table)

    if mismatches:
        console.print(
            f"[bold yellow][!] Price mismatch (>5%) flagged for {len(mismatches)} stock(s):[/bold yellow] "
            + ", ".join(f"{r['ticker'].replace('.NS','')} ({r['mismatch_detail']})" for r in mismatches)
        )

    if skipped_missing:
        console.print(
            f"[dim]Skipped due to missing/insufficient data ({len(skipped_missing)}): "
            + ", ".join(skipped_missing[:30])
            + ("..." if len(skipped_missing) > 30 else "")
            + "[/dim]"
        )

    console.print(
        "\n[bold red]DISCLAIMER:[/bold red] This analysis is for [bold]educational and informational purposes only[/bold]. "
        "It does NOT constitute financial advice and places NO trades. Past performance does not guarantee future results. "
        "Consult a SEBI-registered advisor before investing.\n"
    )
