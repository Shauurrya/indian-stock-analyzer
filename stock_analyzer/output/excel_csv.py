"""
Save full analysis results to CSV and formatted Excel (.xlsx).
Includes Run Summary metadata sheet, skipped tickers, and disclaimer.
DISCLAIMER: For analysis only. No trades are placed.
"""
import logging
import os
from datetime import datetime
from typing import List, Optional

import pandas as pd

logger = logging.getLogger(__name__)

REPORTS_DIR = (
    "/tmp/reports"
    if (os.environ.get("VERCEL") or os.environ.get("VERCEL_ENV"))
    else os.path.join(os.path.dirname(os.path.dirname(os.path.dirname(__file__))), "reports")
)


def _flatten_result(r: dict) -> dict:
    """Flatten nested sub-dicts for tabular export, ignoring private '_' keys."""
    flat = {}
    skip_keys = {"tech", "fund", "risk", "cross_prices"}
    for k, v in r.items():
        if k.startswith("_") or k in skip_keys:
            continue
        if isinstance(v, (dict, list)):
            flat[k] = str(v)
        else:
            flat[k] = v

    # Format cross_prices nicely as text
    cp = r.get("cross_prices")
    if isinstance(cp, dict) and cp:
        flat["cross_prices"] = "; ".join(f"{src}: {val:.2f}" for src, val in cp.items())

    # Flatten scalar fields from sub-dicts
    for sub_key in ("fund", "tech", "risk"):
        sub = r.get(sub_key, {})
        if isinstance(sub, dict):
            for sk, sv in sub.items():
                if sk in ("technical_score", "fundamental_score", "risk_score", "sector"):
                    continue
                if isinstance(sv, (dict, list)):
                    continue
                flat[f"{sub_key}_{sk}"] = sv

    return flat


def build_excel_bytes(ranked: List[dict], meta: Optional[dict] = None) -> bytes:
    """Build formatted Excel workbook in memory and return bytes (for HTTP download)."""
    import io
    import openpyxl
    from openpyxl.styles import Alignment, Font, PatternFill
    from openpyxl.utils import get_column_letter

    df = build_export_dataframe(ranked)
    wb = openpyxl.Workbook()
    ws = wb.active
    ws.title = "Top Picks"

    disclaimer = (
        "DISCLAIMER: For analysis only. No trades are placed. "
        "This is NOT financial advice."
    )
    ws.append([disclaimer])
    last_col = get_column_letter(max(len(df.columns), 1))
    ws.merge_cells(f"A1:{last_col}1")
    ws["A1"].font = Font(bold=True, color="FF0000")
    ws["A1"].alignment = Alignment(horizontal="center")
    ws.append([])

    headers = list(df.columns)
    ws.append(headers)
    header_row = ws.max_row
    header_fill = PatternFill("solid", fgColor="1F4E79")
    header_font = Font(bold=True, color="FFFFFF")
    for cell in ws[header_row]:
        cell.fill = header_fill
        cell.font = header_font
        cell.alignment = Alignment(horizontal="center")

    fill_green = PatternFill("solid", fgColor="C6EFCE")
    fill_yellow = PatternFill("solid", fgColor="FFEB9C")
    fill_orange = PatternFill("solid", fgColor="FFCC99")
    fill_red = PatternFill("solid", fgColor="FFC7CE")

    for _, row in df.iterrows():
        vals = [None if pd.isna(v) else v for v in row.tolist()]
        ws.append(vals)
        data_row = ws.max_row
        try:
            score = float(row.get("total_score", 50))
        except Exception:
            score = 50.0
        fill = (
            fill_green if score >= 75 else
            fill_yellow if score >= 60 else
            fill_orange if score >= 45 else
            fill_red
        )
        for cell in ws[data_row]:
            cell.fill = fill

    ws.freeze_panes = f"A{header_row + 1}"
    for col in ws.columns:
        max_len = 0
        col_letter = get_column_letter(col[0].column)
        for cell in col:
            if cell.row == 1:
                continue
            try:
                if cell.value is not None:
                    max_len = max(max_len, len(str(cell.value)))
            except Exception:
                pass
        ws.column_dimensions[col_letter].width = min(max(max_len + 2, 10), 45)

    ws2 = wb.create_sheet("Run Summary")
    meta = meta or {}
    summary_rows = [
        ("Generated At", meta.get("timestamp_display", datetime.now().strftime("%Y-%m-%d %H:%M:%S IST"))),
        ("Data Sources Used", ", ".join(meta.get("sources_summary", ["yfinance"]))),
        ("Constituent List Source", meta.get("universe_source", "Nifty 200")),
        ("Total Stocks in Universe", meta.get("total_universe", len(ranked))),
        ("Stocks Matching Price Filter", len(ranked)),
        ("Filtered Out by Price Limit", meta.get("filtered_out_count", 0)),
        ("Skipped (Missing Data)", ", ".join(meta.get("skipped_missing", [])) or "None"),
        ("Price Mismatch Threshold (%)", meta.get("mismatch_threshold_pct", 5.0)),
        ("Disclaimer", disclaimer),
    ]
    ws2.append(["Metric", "Value"])
    for cell in ws2[1]:
        cell.fill = header_fill
        cell.font = header_font
    for k, v in summary_rows:
        ws2.append([k, v])
    ws2.column_dimensions["A"].width = 32
    ws2.column_dimensions["B"].width = 80

    buf = io.BytesIO()
    wb.save(buf)
    return buf.getvalue()


def build_export_dataframe(ranked: List[dict]) -> pd.DataFrame:
    rows = [_flatten_result(r) for r in ranked]
    df = pd.DataFrame(rows)
    if not df.empty:
        df.insert(0, "rank", range(1, len(df) + 1))
        if "reason" in df.columns:
            df["reason"] = df["reason"].astype(str).str.replace("\n", " ", regex=False)
    return df.dropna(axis=1, how="all")


def save_reports(
    ranked: List[dict],
    timestamp: Optional[str] = None,
    meta: Optional[dict] = None,
) -> dict:
    """
    Save CSV and XLSX reports.
    Returns dict with paths: {csv: ..., xlsx: ...}
    """
    os.makedirs(REPORTS_DIR, exist_ok=True)
    if timestamp is None:
        timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")

    df = build_export_dataframe(ranked)
    csv_path = os.path.join(REPORTS_DIR, f"stock_report_{timestamp}.csv")
    xlsx_path = os.path.join(REPORTS_DIR, f"stock_report_{timestamp}.xlsx")

    df.to_csv(csv_path, index=False, encoding="utf-8-sig")
    logger.info(f"[excel_csv] Saved CSV -> {csv_path}")

    try:
        xlsx_bytes = build_excel_bytes(ranked, meta=meta)
        with open(xlsx_path, "wb") as f:
            f.write(xlsx_bytes)
        logger.info(f"[excel_csv] Saved XLSX -> {xlsx_path}")
    except Exception as e:
        logger.warning(f"[excel_csv] Excel save failed: {e}. CSV still saved.")
        xlsx_path = None

    return {"csv": csv_path, "xlsx": xlsx_path}
