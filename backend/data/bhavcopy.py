"""Official NSE CM Bhavcopy (UDiFF and legacy) fetcher and daily EOD syncer."""

from __future__ import annotations

import io
import json
import logging
import zipfile
from datetime import UTC, date, datetime, timedelta
from typing import Any

import pandas as pd
import requests

from .storage import (
    INDEX_SYMBOLS,
    OHLCV_COLUMNS,
    MarketDataStore,
    _normalize_yfinance_frame,
    get_store,
    normalize_symbol,
)

logger = logging.getLogger(__name__)

NSE_HOME_URL = "https://www.nseindia.com"
NSE_ALL_INDICES_URL = "https://www.nseindia.com/api/allIndices"
NSE_INDEX_HISTORY_URL = "https://www.nseindia.com/api/historicalOR/indicesHistory"
NSE_UDIFF_URL_TEMPLATE = (
    "https://nsearchives.nseindia.com/content/cm/"
    "BhavCopy_NSE_CM_0_0_0_{ymd}_F_0000.csv.zip"
)
NSE_LEGACY_URL_TEMPLATE = (
    "https://nsearchives.nseindia.com/content/historical/EQUITIES/"
    "{year}/{mon}/cm{day}{mon}{year}bhav.csv.zip"
)

NSE_HEADERS: dict[str, str] = {
    "User-Agent": (
        "Mozilla/5.0 (Macintosh; Intel Mac OS X 10_15_7) "
        "AppleWebKit/537.36 (KHTML, like Gecko) "
        "Chrome/131.0.0.0 Safari/537.36"
    ),
    "Accept": "text/html,application/xhtml+xml,application/xml;q=0.9,*/*;q=0.8",
    "Accept-Language": "en-US,en;q=0.9",
    "Accept-Encoding": "gzip, deflate",
    "Referer": "https://www.nseindia.com/all-reports",
    "Connection": "keep-alive",
}

NSE_INDEX_NAME_MAP: dict[str, str] = {
    "NIFTY 50": "NIFTY 50",
    "NIFTY BANK": "NIFTY BANK",
    "NIFTY NEXT 50": "NIFTY NEXT 50",
    "NIFTY MIDCAP 50": "NIFTY MIDCAP 50",
    "NIFTY SMALLCAP 50": "NIFTY SMLCAP 50",
    "NIFTY SMLCAP 50": "NIFTY SMLCAP 50",
    "NIFTY IT": "NIFTY IT",
    "NIFTY AUTO": "NIFTY AUTO",
    "NIFTY REALTY": "NIFTY REALTY",
    "NIFTY PHARMA": "NIFTY PHARMA",
    "NIFTY METAL": "NIFTY METAL",
}

ALLOWED_EQUITY_SERIES = {"EQ", "BE", "BZ", "SM", "RR"}


def build_udiff_url(target_date: date) -> str:
    """Return the official NSE UDiFF CM Bhavcopy ZIP URL for `target_date`."""
    return NSE_UDIFF_URL_TEMPLATE.format(ymd=target_date.strftime("%Y%m%d"))


def build_legacy_url(target_date: date) -> str:
    """Return the legacy NSE CM Bhavcopy ZIP URL for `target_date`."""
    return NSE_LEGACY_URL_TEMPLATE.format(
        year=target_date.strftime("%Y"),
        mon=target_date.strftime("%b").upper(),
        day=target_date.strftime("%d"),
    )


def parse_bhavcopy_bytes(
    raw_bytes: bytes,
    symbols_filter: set[str] | None = None,
) -> pd.DataFrame:
    """Parse NSE CM Bhavcopy ZIP or CSV bytes (UDiFF or legacy format).

    Returns a clean DataFrame with columns:
    `["symbol", "timestamp", "open", "high", "low", "close", "volume"]`.
    """
    if not raw_bytes:
        return pd.DataFrame(columns=["symbol", *OHLCV_COLUMNS])

    csv_bytes = raw_bytes
    if raw_bytes[:2] == b"PK":
        with zipfile.ZipFile(io.BytesIO(raw_bytes)) as zf:
            csv_names = [n for n in zf.namelist() if n.lower().endswith(".csv")]
            if not csv_names:
                return pd.DataFrame(columns=["symbol", *OHLCV_COLUMNS])
            csv_bytes = zf.read(csv_names[0])

    df = pd.read_csv(io.BytesIO(csv_bytes), low_memory=False)
    df.columns = [str(c).strip() for c in df.columns]

    if "TckrSymb" in df.columns and "ClsPric" in df.columns:
        parsed = _parse_udiff_df(df)
    elif "SYMBOL" in df.columns and "CLOSE" in df.columns:
        parsed = _parse_legacy_df(df)
    else:
        raise ValueError(f"Unrecognized Bhavcopy CSV columns: {list(df.columns)[:12]}")

    if symbols_filter is not None:
        normalized_filter = {normalize_symbol(s) for s in symbols_filter}
        parsed = parsed[parsed["symbol"].isin(normalized_filter)]

    return parsed.reset_index(drop=True)


def _parse_udiff_df(df: pd.DataFrame) -> pd.DataFrame:
    work = df.copy()
    if "SctySrs" in work.columns:
        work["SctySrs"] = work["SctySrs"].astype(str).str.strip().str.upper()
        work = work[work["SctySrs"].isin(ALLOWED_EQUITY_SERIES)]
        work["_prio"] = work["SctySrs"].map({"EQ": 0, "BE": 1, "BZ": 2, "SM": 3}).fillna(9)
    else:
        work["_prio"] = 0

    work["symbol"] = work["TckrSymb"].astype(str).str.strip().map(normalize_symbol)
    work["timestamp"] = pd.to_datetime(work["TradDt"], errors="coerce").dt.normalize()
    work["open"] = pd.to_numeric(work["OpnPric"], errors="coerce")
    work["high"] = pd.to_numeric(work["HghPric"], errors="coerce")
    work["low"] = pd.to_numeric(work["LwPric"], errors="coerce")
    work["close"] = pd.to_numeric(work["ClsPric"], errors="coerce")
    work["volume"] = pd.to_numeric(work.get("TtlTradgVol", 0.0), errors="coerce").fillna(0.0)

    work = work.dropna(subset=["symbol", "timestamp", "open", "high", "low", "close"])
    work = work[(work["open"] > 0) & (work["high"] > 0) & (work["low"] > 0) & (work["close"] > 0)]
    work = work.sort_values(["symbol", "timestamp", "_prio"]).drop_duplicates(
        subset=["symbol", "timestamp"], keep="first"
    )
    return work[["symbol", *OHLCV_COLUMNS]].reset_index(drop=True)


def _parse_legacy_df(df: pd.DataFrame) -> pd.DataFrame:
    work = df.copy()
    if "SERIES" in work.columns:
        work["SERIES"] = work["SERIES"].astype(str).str.strip().str.upper()
        work = work[work["SERIES"].isin(ALLOWED_EQUITY_SERIES)]
        work["_prio"] = work["SERIES"].map({"EQ": 0, "BE": 1, "BZ": 2, "SM": 3}).fillna(9)
    else:
        work["_prio"] = 0

    work["symbol"] = work["SYMBOL"].astype(str).str.strip().map(normalize_symbol)
    work["timestamp"] = pd.to_datetime(work["TIMESTAMP"], errors="coerce").dt.normalize()
    work["open"] = pd.to_numeric(work["OPEN"], errors="coerce")
    work["high"] = pd.to_numeric(work["HIGH"], errors="coerce")
    work["low"] = pd.to_numeric(work["LOW"], errors="coerce")
    work["close"] = pd.to_numeric(work["CLOSE"], errors="coerce")
    work["volume"] = pd.to_numeric(work.get("TOTTRDQTY", 0.0), errors="coerce").fillna(0.0)

    work = work.dropna(subset=["symbol", "timestamp", "open", "high", "low", "close"])
    work = work[(work["open"] > 0) & (work["high"] > 0) & (work["low"] > 0) & (work["close"] > 0)]
    work = work.sort_values(["symbol", "timestamp", "_prio"]).drop_duplicates(
        subset=["symbol", "timestamp"], keep="first"
    )
    return work[["symbol", *OHLCV_COLUMNS]].reset_index(drop=True)


class NSEBhavcopyFetcher:
    """Session-aware fetcher for official NSE CM Bhavcopy archives and NSE indices."""

    def __init__(self, timeout: float = 20.0) -> None:
        self.timeout = timeout
        self._session = requests.Session()
        self._session.headers.update(NSE_HEADERS)
        self._primed = False

    def _prime_session(self) -> None:
        if self._primed:
            return
        try:
            self._session.get(NSE_HOME_URL, timeout=self.timeout)
            self._primed = True
        except requests.RequestException as exc:
            logger.debug("NSE homepage warm-up failed: %s", exc)

    def _http_get(self, url: str, extra_headers: dict[str, str] | None = None) -> bytes | None:
        headers = dict(NSE_HEADERS)
        if extra_headers:
            headers.update(extra_headers)

        try:
            resp = self._session.get(url, headers=headers, timeout=self.timeout)
            if resp.status_code == 200 and resp.content:
                return resp.content
            if resp.status_code in (401, 403):
                self._primed = False
                self._prime_session()
                resp = self._session.get(url, headers=headers, timeout=self.timeout)
                if resp.status_code == 200 and resp.content:
                    return resp.content
        except requests.RequestException as exc:
            logger.debug("requests fetch failed for %s: %s", url, exc)

        # Optional curl_cffi browser TLS impersonation fallback for Akamai-protected NSE routes
        try:
            from curl_cffi import requests as curl_requests

            with curl_requests.Session(impersonate="chrome") as csession:
                csession.get(NSE_HOME_URL, timeout=self.timeout)
                resp2 = csession.get(url, headers=headers, timeout=self.timeout)
                if resp2.status_code == 200 and resp2.content:
                    return resp2.content
        except (ImportError, OSError, RuntimeError) as exc:
            logger.debug("curl_cffi fetch failed for %s: %s", url, exc)

        return None

    def fetch_date(
        self,
        target_date: date,
        symbols_filter: set[str] | None = None,
    ) -> pd.DataFrame:
        """Fetch and parse NSE CM Bhavcopy for a single date (UDiFF first, legacy fallback)."""
        if target_date.weekday() >= 5:
            return pd.DataFrame(columns=["symbol", *OHLCV_COLUMNS])

        self._prime_session()
        for url in (build_udiff_url(target_date), build_legacy_url(target_date)):
            raw = self._http_get(url)
            if not raw:
                continue
            try:
                parsed = parse_bhavcopy_bytes(raw, symbols_filter=symbols_filter)
                if not parsed.empty:
                    return parsed
            except (ValueError, zipfile.BadZipFile, KeyError) as exc:
                logger.warning("Failed parsing Bhavcopy from %s: %s", url, exc)
        return pd.DataFrame(columns=["symbol", *OHLCV_COLUMNS])

    def fetch_latest_available(
        self,
        max_lookback_days: int = 7,
        symbols_filter: set[str] | None = None,
        start_date: date | None = None,
    ) -> tuple[date | None, pd.DataFrame]:
        """Fetch the most recent available NSE CM Bhavcopy within `max_lookback_days`."""
        cursor = start_date or date.today()
        for offset in range(max_lookback_days + 1):
            candidate = cursor - timedelta(days=offset)
            if candidate.weekday() >= 5:
                continue
            df = self.fetch_date(candidate, symbols_filter=symbols_filter)
            if not df.empty:
                return candidate, df
        return None, pd.DataFrame(columns=["symbol", *OHLCV_COLUMNS])

    def fetch_nse_indices_latest(self) -> pd.DataFrame:
        """Fetch latest NSE index OHLC rows from NSE's official allIndices endpoint."""
        self._prime_session()
        raw = self._http_get(
            NSE_ALL_INDICES_URL,
            extra_headers={
                "Accept": "application/json, text/plain, */*",
                "Referer": "https://www.nseindia.com/market-data/live-market-indices",
            },
        )
        if not raw:
            return pd.DataFrame(columns=["symbol", *OHLCV_COLUMNS])

        try:
            payload = json.loads(raw.decode("utf-8"))
        except (UnicodeDecodeError, json.JSONDecodeError):
            return pd.DataFrame(columns=["symbol", *OHLCV_COLUMNS])

        ts_raw = payload.get("timestamp")
        bar_ts = pd.to_datetime(ts_raw, errors="coerce")
        if pd.isna(bar_ts):
            bar_ts = pd.Timestamp(date.today())
        bar_ts = pd.Timestamp(bar_ts).normalize()

        rows: list[dict[str, Any]] = []
        for entry in payload.get("data", []):
            idx_name = str(entry.get("index", "")).strip().upper()
            canonical = NSE_INDEX_NAME_MAP.get(idx_name)
            if not canonical:
                continue
            try:
                o = float(entry["open"])
                h = float(entry["high"])
                low = float(entry["low"])
                c = float(entry["last"])
            except (KeyError, TypeError, ValueError):
                continue
            if min(o, h, low, c) <= 0:
                continue
            rows.append(
                {
                    "symbol": canonical,
                    "timestamp": bar_ts,
                    "open": o,
                    "high": h,
                    "low": low,
                    "close": c,
                    "volume": 0.0,
                }
            )
        return pd.DataFrame(rows, columns=["symbol", *OHLCV_COLUMNS])

    def fetch_nse_index_history(
        self,
        nse_index_name: str,
        start_date: date,
        end_date: date,
        chunk_days: int = 80,
    ) -> pd.DataFrame:
        """Fetch multi-year daily OHLCV history for an NSE index via historicalOR API."""
        records_by_date: dict[str, dict[str, Any]] = {}
        try:
            from curl_cffi import requests as curl_requests

            session: Any = curl_requests.Session(impersonate="chrome")
            use_cm = True
        except ImportError:
            session = self._session
            use_cm = False

        headers = {
            "Accept": "application/json, text/plain, */*",
            "Referer": "https://www.nseindia.com/reports-indices-historical-index-data",
        }

        def _run_chunks(sess: Any) -> None:
            sess.get(NSE_HOME_URL, timeout=self.timeout)
            cur = start_date
            while cur <= end_date:
                nxt = min(cur + timedelta(days=chunk_days), end_date)
                params = {
                    "indexType": nse_index_name,
                    "from": cur.strftime("%d-%m-%Y"),
                    "to": nxt.strftime("%d-%m-%Y"),
                }
                try:
                    resp = sess.get(
                        NSE_INDEX_HISTORY_URL,
                        params=params,
                        headers=headers,
                        timeout=self.timeout,
                    )
                    if resp.status_code == 200:
                        for rec in resp.json().get("data", []):
                            ts_key = str(rec.get("EOD_TIMESTAMP", ""))
                            if ts_key:
                                records_by_date[ts_key] = rec
                except (OSError, ValueError, RuntimeError) as exc:
                    logger.debug("Index history chunk failed for %s: %s", nse_index_name, exc)
                cur = nxt + timedelta(days=1)

        if use_cm:
            with session as sess:
                _run_chunks(sess)
        else:
            _run_chunks(session)

        if not records_by_date:
            return pd.DataFrame(columns=OHLCV_COLUMNS)

        rows: list[dict[str, Any]] = []
        for rec in records_by_date.values():
            dt = pd.to_datetime(rec.get("EOD_TIMESTAMP"), format="%d-%b-%Y", errors="coerce")
            if pd.isna(dt):
                continue
            try:
                o = float(rec["EOD_OPEN_INDEX_VAL"])
                h = float(rec["EOD_HIGH_INDEX_VAL"])
                low = float(rec["EOD_LOW_INDEX_VAL"])
                c = float(rec["EOD_CLOSE_INDEX_VAL"])
                vol = float(rec.get("HIT_TRADED_QTY") or 0.0)
            except (KeyError, TypeError, ValueError):
                continue
            if min(o, h, low, c) <= 0:
                continue
            rows.append(
                {
                    "timestamp": pd.Timestamp(dt).normalize(),
                    "open": o,
                    "high": h,
                    "low": low,
                    "close": c,
                    "volume": max(vol, 0.0),
                }
            )
        if not rows:
            return pd.DataFrame(columns=OHLCV_COLUMNS)
        return pd.DataFrame(rows, columns=OHLCV_COLUMNS).sort_values("timestamp").reset_index(drop=True)


def sync_latest_bhavcopy(
    store: MarketDataStore | None = None,
    target_date: date | None = None,
    max_lookback_days: int = 7,
) -> dict[str, Any]:
    """Fetch latest official NSE Bhavcopy + benchmark index updates and upsert into store."""
    target_store = store or get_store()
    universe = target_store.get_universe()
    stock_symbols = {item.symbol for item in universe if item.asset_type == "stock"}

    fetcher = NSEBhavcopyFetcher()
    if target_date is not None:
        bhav_df = fetcher.fetch_date(target_date, symbols_filter=stock_symbols or None)
        bhav_date: date | None = target_date if not bhav_df.empty else None
    else:
        bhav_date, bhav_df = fetcher.fetch_latest_available(
            max_lookback_days=max_lookback_days,
            symbols_filter=stock_symbols or None,
        )

    frames_to_upsert: list[pd.DataFrame] = []
    if not bhav_df.empty:
        frames_to_upsert.append(bhav_df)

    idx_df = fetcher.fetch_nse_indices_latest()
    if not idx_df.empty:
        frames_to_upsert.append(idx_df)

    # Refresh SENSEX (and any missing benchmark index) latest 5d bars via yfinance
    missing_indices = [
        sym
        for sym in INDEX_SYMBOLS
        if idx_df.empty or sym not in set(idx_df["symbol"].tolist())
    ]
    if missing_indices:
        yf_idx_df = _fetch_recent_indices_yfinance(target_store, missing_indices)
        if not yf_idx_df.empty:
            frames_to_upsert.append(yf_idx_df)

    synced_at = datetime.now(UTC).isoformat()
    if not frames_to_upsert:
        return {
            "status": "error",
            "updated_symbols": 0,
            "rows_upserted": 0,
            "latest_date": target_store.get_health_summary().get("latest_date"),
            "bhavcopy_date": None,
            "message": "Could not fetch NSE Bhavcopy archive for recent trading days.",
            "synced_at": synced_at,
        }

    combined = pd.concat(frames_to_upsert, ignore_index=True)
    result = target_store.upsert_daily_bars(combined, source="bhavcopy")
    bhav_count = int(bhav_df["symbol"].nunique()) if not bhav_df.empty else 0
    bhav_date_str = bhav_date.isoformat() if bhav_date else None
    if bhav_count > 0:
        status = "ok"
        msg = f"Synced NSE Bhavcopy ({bhav_date_str}) for {bhav_count} stocks and indices."
    else:
        status = "partial"
        msg = "Refreshed index bars; NSE CM Bhavcopy archive was unavailable for recent dates."

    return {
        "status": status,
        "updated_symbols": int(result["symbols_updated"]),
        "rows_upserted": int(result["rows_upserted"]),
        "latest_date": result["latest_date"],
        "bhavcopy_date": bhav_date_str,
        "message": msg,
        "synced_at": result["synced_at"],
    }


def _fetch_recent_indices_yfinance(
    store: MarketDataStore,
    symbols: list[str],
) -> pd.DataFrame:
    try:
        import yfinance as yf
    except ImportError:
        return pd.DataFrame(columns=["symbol", *OHLCV_COLUMNS])

    parts: list[pd.DataFrame] = []
    for sym in symbols:
        info = store.get_symbol_info(sym)
        ticker = info.yf_ticker if (info and info.yf_ticker) else None
        if not ticker:
            continue
        try:
            raw = yf.download(
                ticker,
                period="5d",
                interval="1d",
                progress=False,
                auto_adjust=False,
                threads=False,
            )
            cleaned = _normalize_yfinance_frame(raw)
            if not cleaned.empty:
                cleaned.insert(0, "symbol", sym)
                parts.append(cleaned)
        except (OSError, ValueError, RuntimeError, KeyError) as exc:
            logger.debug("yfinance index refresh failed for %s: %s", sym, exc)

    if not parts:
        return pd.DataFrame(columns=["symbol", *OHLCV_COLUMNS])
    return pd.concat(parts, ignore_index=True)
