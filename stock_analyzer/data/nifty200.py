"""
Nifty 200 constituent list (all .NS suffixed for Yahoo Finance).
Fetches live constituents from Nifty Indices CSV / NSE India, with a
200-stock hardcoded fallback. Also returns symbol -> metadata (ISIN, industry).
"""
import csv
import io
import logging
from typing import Dict, List, Tuple

from .cache import get_cache, get_rate_limiter

logger = logging.getLogger(__name__)

# Hardcoded fallback Nifty 200 tickers (with M&M.NS properly formatted for Yahoo Finance)
NIFTY200_HARDCODED: List[str] = [
    "RELIANCE.NS", "TCS.NS", "HDFCBANK.NS", "BHARTIARTL.NS", "ICICIBANK.NS",
    "INFY.NS", "SBIN.NS", "HINDUNILVR.NS", "ITC.NS", "LT.NS",
    "KOTAKBANK.NS", "AXISBANK.NS", "BAJFINANCE.NS", "ASIANPAINT.NS", "MARUTI.NS",
    "SUNPHARMA.NS", "TITAN.NS", "NESTLEIND.NS", "ULTRACEMCO.NS", "NTPC.NS",
    "POWERGRID.NS", "WIPRO.NS", "HCLTECH.NS", "ONGC.NS", "COALINDIA.NS",
    "M&M.NS", "TMPV.NS", "ADANIENT.NS", "ADANIPORTS.NS", "BAJAJFINSV.NS",
    "JSWSTEEL.NS", "TATASTEEL.NS", "GRASIM.NS", "INDUSINDBK.NS", "DRREDDY.NS",
    "CIPLA.NS", "BPCL.NS", "HEROMOTOCO.NS", "EICHERMOT.NS", "APOLLOHOSP.NS",
    "TATACONSUM.NS", "BRITANNIA.NS", "DIVISLAB.NS", "SBILIFE.NS", "HDFCLIFE.NS",
    "BAJAJ-AUTO.NS", "TECHM.NS", "LTIM.NS", "UPL.NS", "VEDL.NS",
    "HINDALCO.NS", "TRENT.NS", "DMART.NS", "PIDILITIND.NS", "HAVELLS.NS",
    "DABUR.NS", "MARICO.NS", "GODREJCP.NS", "BERGEPAINT.NS", "COLPAL.NS",
    "MUTHOOTFIN.NS", "BANKBARODA.NS", "CANBK.NS", "PNB.NS", "FEDERALBNK.NS",
    "IDFCFIRSTB.NS", "BANDHANBNK.NS", "YESBANK.NS", "MOTHERSON.NS", "BALKRISIND.NS",
    "MRF.NS", "APOLLOTYRE.NS", "CUMMINSIND.NS", "THERMAX.NS", "ABB.NS",
    "SIEMENS.NS", "BHEL.NS", "HAL.NS", "BEL.NS", "SAIL.NS",
    "NMDC.NS", "RECLTD.NS", "PFC.NS", "IRFC.NS", "IOC.NS",
    "HINDPETRO.NS", "GAIL.NS", "IGL.NS", "MGL.NS", "TATAPOWER.NS",
    "ADANIGREEN.NS", "TORNTPOWER.NS", "CESC.NS", "ETERNAL.NS", "NYKAA.NS",
    "PAYTM.NS", "DELHIVERY.NS", "IRCTC.NS", "CONCOR.NS", "OFSS.NS",
    "MPHASIS.NS", "COFORGE.NS", "PERSISTENT.NS", "KPITTECH.NS", "LTTS.NS",
    "TATAELXSI.NS", "ASTRAL.NS", "SUPREMEIND.NS", "PAGEIND.NS", "POLYCAB.NS",
    "KEI.NS", "APLAPOLLO.NS", "HINDZINC.NS", "NATIONALUM.NS", "SCHAEFFLER.NS",
    "CHOLAFIN.NS", "LICHSGFIN.NS", "PNBHOUSING.NS", "SHRIRAMFIN.NS", "SUNDARMFIN.NS",
    "ICICIGI.NS", "LICI.NS", "PHOENIXLTD.NS", "PRESTIGE.NS", "GODREJPROP.NS",
    "OBEROIRLTY.NS", "MAXHEALTH.NS", "FORTIS.NS", "ALKEM.NS", "LAURUSLABS.NS",
    "IPCA.NS", "GLENMARK.NS", "BIOCON.NS", "DEEPAKNTR.NS", "DIXON.NS",
    "AMBER.NS", "BEL.NS", "MAZDOCK.NS", "COCHINSHIP.NS", "SOLARINDS.NS",
    "BHARATFORG.NS", "ASHOKLEY.NS", "EXIDEIND.NS", "TIINDIA.NS", "SONACOMS.NS",
    "TORNTPHARM.NS", "ZYDUSLIFE.NS", "AUROPHARMA.NS", "LUPIN.NS", "MANKIND.NS",
    "INDHOTEL.NS", "JUBLFOOD.NS", "UNITDSPR.NS", "UBL.NS", "VBL.NS",
    "CGPOWER.NS", "SUZLON.NS", "NHPC.NS", "SJVN.NS", "JSWENERGY.NS",
    "TATACOMM.NS", "INDUSINDBK.NS", "HDFCAMC.NS", "SBICARD.NS", "JIOFIN.NS",
    "BAJAJHLDNG.NS", "BAJAJHFL.NS", "ICICIPRULI.NS", "POLICYBZR.NS", "NAUKRI.NS",
    "TATAINVEST.NS", "ADANIPOWER.NS", "ATGL.NS", "AWL.NS", "PIIND.NS",
    "SRF.NS", "COROMANDEL.NS", "VOLTAS.NS", "BLUESTARCO.NS", "KALYANKJIL.NS",
    "PATANJALI.NS", "PGHH.NS", "GODREJIND.NS", "360ONE.NS", "AUBANK.NS",
    "BANKINDIA.NS", "INDIANB.NS", "UNIONBANK.NS", "MAHABANK.NS", "IOB.NS",
    "RVNL.NS", "HUDCO.NS", "NBCC.NS", "OIL.NS", "PETRONET.NS",
    "INDUSTOWER.NS", "IDEA.NS", "BHARTIHEXA.NS", "SWIGGY.NS", "HYUNDAI.NS",
]

# Preserve order and remove duplicates
_seen = set()
_deduped = []
for _t in NIFTY200_HARDCODED:
    if _t not in _seen:
        _seen.add(_t)
        _deduped.append(_t)
NIFTY200_HARDCODED = _deduped


def get_nifty200_constituents(use_nse: bool = True) -> Tuple[List[str], Dict[str, dict], str]:
    """
    Fetch the live Nifty 200 constituents list + metadata (company_name, industry, isin).
    Returns: (tickers_list, meta_by_ticker, source_name)
    """
    cache = get_cache()
    cached = cache.get("nifty200_constituents_v2")
    if cached is not None:
        tickers, meta, src = cached
        if tickers:
            logger.info(f"[nifty200] Using cached Nifty 200 list ({len(tickers)} tickers from {src}).")
            return tickers, meta, src

    if use_nse:
        # Attempt 1: Official Nifty Indices CSV (clean, reliable, includes Industry & ISIN)
        try:
            import requests
            get_rate_limiter().wait()
            url = "https://www.niftyindices.com/IndexConstituent/ind_nifty200list.csv"
            headers = {
                "User-Agent": "Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36",
                "Accept": "text/csv,text/plain,*/*",
            }
            resp = requests.get(url, headers=headers, timeout=15)
            if resp.status_code == 200 and "Symbol" in resp.text:
                reader = csv.DictReader(io.StringIO(resp.text))
                tickers: List[str] = []
                meta: Dict[str, dict] = {}
                for row in reader:
                    sym = (row.get("Symbol") or "").strip()
                    if not sym:
                        continue
                    ticker = f"{sym}.NS"
                    tickers.append(ticker)
                    meta[ticker] = {
                        "symbol": sym,
                        "company_name": (row.get("Company Name") or "").strip(),
                        "industry": (row.get("Industry") or "").strip(),
                        "isin": (row.get("ISIN Code") or "").strip(),
                    }
                if len(tickers) >= 150:
                    src = "NiftyIndices CSV (NSE)"
                    logger.info(f"[nifty200] Fetched {len(tickers)} live Nifty 200 tickers from {src}.")
                    cache.set("nifty200_constituents_v2", (tickers, meta, src))
                    return tickers, meta, src
        except Exception as e:
            logger.debug(f"[nifty200] NiftyIndices CSV fetch failed: {e}")

        # Attempt 2: nsepython index constituents (if installed)
        try:
            import nsepython  # type: ignore
            if hasattr(nsepython, "nse_get_index_quote"):
                data = nsepython.nse_get_index_quote("NIFTY 200")
                if isinstance(data, dict) and data.get("data"):
                    tickers = []
                    meta = {}
                    for item in data["data"]:
                        sym = item.get("symbol", "").strip()
                        if sym and sym != "NIFTY 200":
                            t = f"{sym}.NS"
                            tickers.append(t)
                            meta[t] = {"symbol": sym, "company_name": "", "industry": "", "isin": ""}
                    if len(tickers) >= 150:
                        src = "nsepython"
                        cache.set("nifty200_constituents_v2", (tickers, meta, src))
                        return tickers, meta, src
        except Exception as e:
            logger.debug(f"[nifty200] nsepython fetch failed: {e}")

    # Fallback: Hardcoded list
    meta = {
        t: {"symbol": t.replace(".NS", ""), "company_name": "", "industry": "", "isin": ""}
        for t in NIFTY200_HARDCODED
    }
    logger.info(f"[nifty200] Using hardcoded fallback list ({len(NIFTY200_HARDCODED)} tickers).")
    return list(NIFTY200_HARDCODED), meta, "Hardcoded Nifty 200"


def get_nifty200_tickers() -> List[str]:
    """Backward-compatible helper returning only the ticker list."""
    tickers, _, _ = get_nifty200_constituents()
    return tickers
