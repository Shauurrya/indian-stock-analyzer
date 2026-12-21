"""
Optional daily scheduler to run the analyzer after NSE market close (3:30 PM IST).
Always uses Asia/Kolkata (IST) regardless of host OS timezone, and skips
weekends as well as NSE market holidays.

Usage:
    python -m stock_analyzer.scheduler
    or: python main.py --schedule
DISCLAIMER: For analysis only. No trades are placed.
"""
import logging
import time
from datetime import date, datetime, timedelta, timezone
from typing import Iterable, Optional

try:
    from zoneinfo import ZoneInfo
    IST = ZoneInfo("Asia/Kolkata")
except Exception:
    IST = timezone(timedelta(hours=5, minutes=30))

logger = logging.getLogger(__name__)

# Standard NSE equity market holidays (YYYY-MM-DD). Update annually as NSE publishes circulars.
DEFAULT_NSE_HOLIDAYS: set[str] = {
    # 2025
    "2025-02-26", "2025-03-14", "2025-03-31", "2025-04-10", "2025-04-14",
    "2025-04-18", "2025-05-01", "2025-08-15", "2025-08-27", "2025-10-02",
    "2025-10-21", "2025-10-22", "2025-11-05", "2025-12-25",
    # 2026
    "2026-01-26", "2026-03-03", "2026-03-26", "2026-03-31", "2026-04-03",
    "2026-04-14", "2026-05-01", "2026-05-28", "2026-06-26", "2026-09-14",
    "2026-10-02", "2026-10-20", "2026-11-10", "2026-11-24", "2026-12-25",
    # 2027
    "2027-01-26", "2027-03-22", "2027-03-26", "2027-04-14", "2027-05-01",
    "2027-08-15", "2027-10-02", "2027-12-25",
}


def now_ist() -> datetime:
    """Return current timezone-aware datetime in Asia/Kolkata (IST)."""
    return datetime.now(IST)


def is_nse_trading_day(d: date, holidays: Optional[Iterable[str]] = None) -> bool:
    """Return True if `d` is Mon-Fri and not in the NSE holiday set."""
    if d.weekday() >= 5:
        return False
    hols = set(holidays) if holidays is not None else DEFAULT_NSE_HOLIDAYS
    return d.isoformat() not in hols


def next_run_datetime_ist(
    ref_dt: datetime,
    time_ist: str = "15:35",
    holidays: Optional[Iterable[str]] = None,
) -> datetime:
    """Compute the next valid NSE trading-day trigger datetime in IST."""
    ref = ref_dt.astimezone(IST) if ref_dt.tzinfo else ref_dt.replace(tzinfo=IST)
    parts = time_ist.strip().split(":")
    hour, minute = int(parts[0]), int(parts[1])

    candidate = ref.replace(hour=hour, minute=minute, second=0, microsecond=0)
    if candidate <= ref:
        candidate += timedelta(days=1)

    while not is_nse_trading_day(candidate.date(), holidays=holidays):
        candidate += timedelta(days=1)
    return candidate


def start_scheduler(
    run_fn,
    time_ist: str = "15:35",
    holidays: Optional[Iterable[str]] = None,
):
    """Run `run_fn` on NSE trading days at `time_ist` (HH:MM Asia/Kolkata)."""
    next_dt = next_run_datetime_ist(now_ist(), time_ist=time_ist, holidays=holidays)
    logger.info(
        f"[scheduler] IST scheduler active (Asia/Kolkata). Next run: {next_dt.strftime('%Y-%m-%d %H:%M %Z')}"
    )
    print(f"Scheduler active (IST) — next run at {next_dt.strftime('%Y-%m-%d %H:%M IST')}. Press Ctrl+C to exit.")

    try:
        while True:
            cur = now_ist()
            if cur >= next_dt:
                if is_nse_trading_day(cur.date(), holidays=holidays):
                    logger.info(f"[scheduler] Triggering daily analysis at {cur.strftime('%Y-%m-%d %H:%M IST')}")
                    try:
                        run_fn()
                    except Exception as e:
                        logger.error(f"[scheduler] Run failed: {e}")
                next_dt = next_run_datetime_ist(now_ist() + timedelta(seconds=1), time_ist=time_ist, holidays=holidays)
                logger.info(f"[scheduler] Next scheduled run: {next_dt.strftime('%Y-%m-%d %H:%M IST')}")
            time.sleep(20)
    except KeyboardInterrupt:
        print("\nScheduler stopped.")
