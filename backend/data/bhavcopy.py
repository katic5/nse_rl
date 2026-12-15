"""Official NSE CM Bhavcopy (UDiFF and legacy) fetcher, IST gap backfill, and EOD sync."""

from __future__ import annotations

import io
import json
import logging
import time
import zipfile
from datetime import UTC, date, datetime, timedelta
from typing import Any
from zoneinfo import ZoneInfo

import pandas as pd
import requests

from .storage import (
    INDEX_SYMBOLS,
    OHLCV_COLUMNS,
    MarketDataStore,
    SymbolInfo,
    _clean_ohlcv_df,
    _normalize_yfinance_frame,
    get_store,
    normalize_symbol,
)

logger = logging.getLogger(__name__)

IST = ZoneInfo("Asia/Kolkata")
EOD_FINALIZED_HOUR_IST = 15
EOD_FINALIZED_MINUTE_IST = 35
MAX_HOURLY_BARS_PER_SYMBOL = 450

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

NSE_INDEX_HISTORY_NAMES: dict[str, str] = {
    "NIFTY 50": "NIFTY 50",
    "NIFTY BANK": "NIFTY BANK",
    "NIFTY NEXT 50": "NIFTY NEXT 50",
    "NIFTY MIDCAP 50": "NIFTY MIDCAP 50",
    "NIFTY SMLCAP 50": "NIFTY SMALLCAP 50",
    "NIFTY IT": "NIFTY IT",
    "NIFTY AUTO": "NIFTY AUTO",
    "NIFTY REALTY": "NIFTY REALTY",
    "NIFTY PHARMA": "NIFTY PHARMA",
    "NIFTY METAL": "NIFTY METAL",
}

ALLOWED_EQUITY_SERIES = {"EQ", "BE", "BZ", "SM", "RR"}


def now_ist(now: datetime | None = None) -> datetime:
    """Return the current (or provided) timezone-aware datetime in IST."""
    if now is None:
        return datetime.now(IST)
    if now.tzinfo is None:
        return now.replace(tzinfo=IST)
    return now.astimezone(IST)


def today_ist(now: datetime | None = None) -> date:
    """Return today's market calendar date in Asia/Kolkata (IST)."""
    return now_ist(now).date()


def is_eod_finalized_ist(bar_date: date, now: datetime | None = None) -> bool:
    """Return True if `bar_date` can be treated as finalized EOD in IST.

    Bars for past dates are finalized; bars for `today_ist` are finalized only at or
    after 15:35 IST so partial intraday bars are never persisted as EOD closes.
    """
    current = now_ist(now)
    cur_date = current.date()
    if bar_date < cur_date:
        return True
    if bar_date > cur_date:
        return False
    return (current.hour, current.minute) >= (EOD_FINALIZED_HOUR_IST, EOD_FINALIZED_MINUTE_IST)


def list_missing_weekdays(
    latest_date: date | None,
    end_date: date,
    max_lookback_days: int = 14,
) -> list[date]:
    """Return missing Mon-Fri dates after `latest_date` up to `end_date`, oldest first."""
    floor_date = end_date - timedelta(days=max(0, max_lookback_days))
    if latest_date is None:
        start_date = floor_date
    else:
        if latest_date >= end_date:
            return []
        start_date = max(latest_date + timedelta(days=1), floor_date)

    missing: list[date] = []
    cursor = start_date
    while cursor <= end_date:
        if cursor.weekday() < 5:
            missing.append(cursor)
        cursor += timedelta(days=1)
    return missing


def _most_recent_weekday(ref_date: date) -> date:
    cursor = ref_date
    while cursor.weekday() >= 5:
        cursor -= timedelta(days=1)
    return cursor


def _parse_iso_date(raw: str | None) -> date | None:
    if not raw:
        return None
    try:
        return date.fromisoformat(raw[:10])
    except ValueError:
        return None


def _inspect_store_dates(
    universe: list[SymbolInfo],
) -> tuple[date | None, date | None, dict[str, date]]:
    """Inspect stock median latest date, index minimum latest date, and per-symbol map."""
    existing_by_sym: dict[str, date] = {}
    stock_dates: list[date] = []
    index_dates: list[date] = []

    for item in universe:
        parsed = _parse_iso_date(item.latest_date)
        if parsed is None:
            continue
        existing_by_sym[item.symbol] = parsed
        if item.asset_type == "index":
            index_dates.append(parsed)
        else:
            stock_dates.append(parsed)

    stock_latest: date | None = None
    if stock_dates:
        stock_dates.sort()
        stock_latest = stock_dates[len(stock_dates) // 2]

    index_latest: date | None = min(index_dates) if index_dates else None
    return stock_latest, index_latest, existing_by_sym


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
        max_lookback_days: int = 14,
        symbols_filter: set[str] | None = None,
        start_date: date | None = None,
    ) -> tuple[date | None, pd.DataFrame]:
        """Fetch the most recent available NSE CM Bhavcopy within `max_lookback_days`."""
        cursor = start_date or today_ist()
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
            bar_ts = pd.Timestamp(today_ist())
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
        """Fetch multi-day daily OHLCV history for an NSE index via historicalOR API."""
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
            try:
                sess.get(NSE_HOME_URL, timeout=self.timeout)
            except (OSError, RuntimeError, requests.RequestException):
                pass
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
                except (OSError, ValueError, RuntimeError, requests.RequestException) as exc:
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


def _extract_yf_batch_frames(
    raw: pd.DataFrame | None,
    ticker_to_symbol: dict[str, str],
) -> dict[str, pd.DataFrame]:
    result: dict[str, pd.DataFrame] = {}
    if raw is None or raw.empty:
        return result

    if isinstance(raw.columns, pd.MultiIndex):
        level0 = set(raw.columns.get_level_values(0))
        for ticker, sym in ticker_to_symbol.items():
            if ticker not in level0:
                continue
            try:
                sub = raw[ticker]
            except KeyError:
                continue
            cleaned = _normalize_yfinance_frame(sub)
            if not cleaned.empty:
                result[sym] = cleaned
    elif len(ticker_to_symbol) == 1:
        sym = next(iter(ticker_to_symbol.values()))
        cleaned = _normalize_yfinance_frame(raw)
        if not cleaned.empty:
            result[sym] = cleaned
    return result


def _filter_yfinance_daily_bars(
    sym: str,
    df: pd.DataFrame,
    existing_latest: date | None,
    max_date: date,
    current_now: datetime,
    official_keys: set[tuple[str, date]],
    target_date: date | None = None,
    force: bool = False,
) -> pd.DataFrame:
    if df.empty:
        return pd.DataFrame(columns=["symbol", *OHLCV_COLUMNS])

    keep_rows: list[int] = []
    for idx, ts in enumerate(df["timestamp"]):
        bar_date = pd.Timestamp(ts).date()
        if target_date is not None and bar_date != target_date:
            continue
        if bar_date > max_date:
            continue
        if not is_eod_finalized_ist(bar_date, current_now):
            continue
        if (sym, bar_date) in official_keys:
            continue
        if not force and existing_latest is not None and bar_date <= existing_latest:
            continue
        keep_rows.append(idx)

    if not keep_rows:
        return pd.DataFrame(columns=["symbol", *OHLCV_COLUMNS])

    filtered = df.iloc[keep_rows].copy()
    filtered["timestamp"] = pd.to_datetime(filtered["timestamp"]).dt.normalize()
    filtered.insert(0, "symbol", sym)
    return filtered[["symbol", *OHLCV_COLUMNS]]


def _fetch_recent_equities_yfinance(
    stock_infos: list[SymbolInfo],
    existing_latest_by_sym: dict[str, date],
    max_date: date,
    current_now: datetime,
    official_keys: set[tuple[str, date]],
    target_date: date | None = None,
    force: bool = False,
    period: str = "10d",
    batch_size: int = 50,
    pause_seconds: float = 0.2,
) -> pd.DataFrame:
    """Batched yfinance fallback for equities when NSE CM Bhavcopy is unreachable."""
    try:
        import yfinance as yf
    except ImportError:
        return pd.DataFrame(columns=["symbol", *OHLCV_COLUMNS])

    pairs = [
        (item.symbol, item.yf_ticker or f"{item.symbol}.NS")
        for item in stock_infos
    ]
    parts: list[pd.DataFrame] = []
    total = len(pairs)

    for start in range(0, total, batch_size):
        chunk = pairs[start : start + batch_size]
        ticker_map = {ticker: sym for sym, ticker in chunk}
        tickers = list(ticker_map.keys())
        try:
            raw = yf.download(
                tickers=tickers,
                period=period,
                interval="1d",
                group_by="ticker",
                auto_adjust=False,
                progress=False,
                threads=True,
            )
            extracted = _extract_yf_batch_frames(raw, ticker_map)
        except (OSError, ValueError, RuntimeError, KeyError) as exc:
            logger.warning("yfinance equity fallback batch failed (offset %d): %s", start, exc)
            extracted = {}

        for sym, cleaned in extracted.items():
            filtered = _filter_yfinance_daily_bars(
                sym=sym,
                df=cleaned,
                existing_latest=existing_latest_by_sym.get(sym),
                max_date=max_date,
                current_now=current_now,
                official_keys=official_keys,
                target_date=target_date,
                force=force,
            )
            if not filtered.empty:
                parts.append(filtered)

        if pause_seconds > 0 and (start + batch_size) < total:
            time.sleep(pause_seconds)

    if not parts:
        return pd.DataFrame(columns=["symbol", *OHLCV_COLUMNS])
    return pd.concat(parts, ignore_index=True)


def _fetch_recent_indices_yfinance(
    store: MarketDataStore,
    symbols: list[str],
    *,
    period: str = "10d",
    existing_latest_by_sym: dict[str, date] | None = None,
    max_date: date | None = None,
    current_now: datetime | None = None,
    official_keys: set[tuple[str, date]] | None = None,
    target_date: date | None = None,
    force: bool = False,
) -> pd.DataFrame:
    """Fetch recent daily bars for benchmark/sectoral indices via yfinance."""
    try:
        import yfinance as yf
    except ImportError:
        return pd.DataFrame(columns=["symbol", *OHLCV_COLUMNS])

    resolved_now = now_ist(current_now)
    resolved_max_date = max_date or resolved_now.date()
    existing_map = existing_latest_by_sym or {}
    official = official_keys or set()

    parts: list[pd.DataFrame] = []
    for sym in symbols:
        info = store.get_symbol_info(sym)
        ticker = info.yf_ticker if (info and info.yf_ticker) else None
        if not ticker:
            continue
        try:
            raw = yf.download(
                ticker,
                period=period,
                interval="1d",
                progress=False,
                auto_adjust=False,
                threads=False,
            )
            cleaned = _normalize_yfinance_frame(raw)
        except (OSError, ValueError, RuntimeError, KeyError) as exc:
            logger.debug("yfinance index refresh failed for %s: %s", sym, exc)
            continue

        filtered = _filter_yfinance_daily_bars(
            sym=sym,
            df=cleaned,
            existing_latest=existing_map.get(sym),
            max_date=resolved_max_date,
            current_now=resolved_now,
            official_keys=official,
            target_date=target_date,
            force=force,
        )
        if not filtered.empty:
            parts.append(filtered)

    if not parts:
        return pd.DataFrame(columns=["symbol", *OHLCV_COLUMNS])
    return pd.concat(parts, ignore_index=True)


def _filter_new_bars(
    df: pd.DataFrame,
    existing_latest_by_sym: dict[str, date],
    max_date: date,
    target_date: date | None = None,
    force: bool = False,
) -> pd.DataFrame:
    if df.empty:
        return pd.DataFrame(columns=["symbol", *OHLCV_COLUMNS])

    keep_indices: list[int] = []
    for idx, row in enumerate(df.itertuples(index=False)):
        sym = str(row.symbol)
        bar_date = pd.Timestamp(row.timestamp).date()
        if bar_date > max_date:
            continue
        if target_date is not None and bar_date != target_date:
            continue
        existing = existing_latest_by_sym.get(sym)
        if not force and existing is not None and bar_date <= existing:
            continue
        keep_indices.append(idx)

    if not keep_indices:
        return pd.DataFrame(columns=["symbol", *OHLCV_COLUMNS])
    return df.iloc[keep_indices].reset_index(drop=True)


def sync_latest_bhavcopy(
    store: MarketDataStore | None = None,
    target_date: date | None = None,
    max_lookback_days: int = 14,
    *,
    force: bool = False,
    now: datetime | None = None,
    fetcher: NSEBhavcopyFetcher | None = None,
) -> dict[str, Any]:
    """Gap-free IST daily EOD sync using NSE CM Bhavcopy with resilient yfinance fallback."""
    target_store = store or get_store()
    current_now = now_ist(now)
    current_today = current_now.date()
    synced_at = datetime.now(UTC).isoformat()

    universe = target_store.get_universe()
    stock_infos = [item for item in universe if item.asset_type == "stock"]
    stock_symbols = {item.symbol for item in stock_infos}
    index_symbols_in_store = [
        sym for sym in INDEX_SYMBOLS if target_store.get_symbol_info(sym) is not None
    ]

    stock_latest, index_latest, existing_by_sym = _inspect_store_dates(universe)
    latest_candidates = [d for d in (stock_latest, index_latest) if d is not None]
    min_latest = min(latest_candidates) if latest_candidates else None

    if target_date is None and not force:
        overall_missing = list_missing_weekdays(
            min_latest, current_today, max_lookback_days=max_lookback_days
        )
        if not overall_missing:
            latest_str = target_store.get_health_summary().get("latest_date")
            return {
                "status": "ok",
                "source": "none",
                "already_up_to_date": True,
                "updated_symbols": 0,
                "rows_upserted": 0,
                "latest_date": latest_str,
                "bhavcopy_date": None,
                "synced_dates": [],
                "message": (
                    f"Market data is already up to date through {latest_str or current_today.isoformat()}."
                ),
                "synced_at": synced_at,
            }

    if target_date is not None:
        stock_missing_days = [target_date] if target_date.weekday() < 5 else []
        index_missing_days = list(stock_missing_days)
    else:
        stock_missing_days = list_missing_weekdays(
            stock_latest, current_today, max_lookback_days=max_lookback_days
        )
        index_missing_days = list_missing_weekdays(
            index_latest, current_today, max_lookback_days=max_lookback_days
        )
        if force and not stock_missing_days:
            stock_missing_days = [_most_recent_weekday(current_today)]
        if force and not index_missing_days:
            index_missing_days = [_most_recent_weekday(current_today)]

    active_fetcher = fetcher or NSEBhavcopyFetcher()
    frames_to_upsert: list[pd.DataFrame] = []
    official_equity_keys: set[tuple[str, date]] = set()
    official_index_keys: set[tuple[str, date]] = set()
    nse_bhav_dates: list[date] = []
    equity_source: str | None = None

    # 1. Fetch official NSE CM Bhavcopy for every missing weekday (oldest to newest)
    bhav_frames: list[pd.DataFrame] = []
    for day in stock_missing_days:
        day_df = active_fetcher.fetch_date(day, symbols_filter=stock_symbols or None)
        if not day_df.empty:
            bhav_frames.append(day_df)
            nse_bhav_dates.append(day)
            for row in day_df.itertuples(index=False):
                official_equity_keys.add((str(row.symbol), pd.Timestamp(row.timestamp).date()))

    if bhav_frames:
        bhav_combined = pd.concat(bhav_frames, ignore_index=True)
        frames_to_upsert.append(bhav_combined)
        equity_source = "nse_bhavcopy"
    elif stock_missing_days and stock_infos:
        # 2. Resilient yfinance daily fallback when NSE CM Bhavcopy returns 0 equity rows
        logger.warning(
            "Official NSE CM Bhavcopy returned 0 rows for %s; trying batched yfinance fallback.",
            [d.isoformat() for d in stock_missing_days],
        )
        yf_eq_df = _fetch_recent_equities_yfinance(
            stock_infos=stock_infos,
            existing_latest_by_sym=existing_by_sym,
            max_date=current_today,
            current_now=current_now,
            official_keys=official_equity_keys,
            target_date=target_date,
            force=force,
            period="10d",
            batch_size=50,
        )
        if not yf_eq_df.empty:
            frames_to_upsert.append(yf_eq_df)
            equity_source = "yfinance_fallback"

    # 3. Fetch official NSE indices (latest snapshot + multi-day history backfill if >1 day behind)
    # Also finalize today's index EOD closes if equities just synced today after market close.
    equity_synced_today = (
        current_today in nse_bhav_dates
        or (
            equity_source == "yfinance_fallback"
            and is_eod_finalized_ist(current_today, current_now)
            and current_today in stock_missing_days
        )
    )
    effective_index_days = list(index_missing_days)
    force_index_today = False
    if equity_synced_today and current_today not in effective_index_days:
        effective_index_days.append(current_today)
        force_index_today = True

    idx_frames: list[pd.DataFrame] = []
    if effective_index_days:
        if len(effective_index_days) > 1 or (target_date is not None and target_date < current_today):
            start_idx_dt = min(effective_index_days)
            end_idx_dt = max(effective_index_days)
            for idx_sym in index_symbols_in_store:
                nse_name = NSE_INDEX_HISTORY_NAMES.get(idx_sym)
                if not nse_name:
                    continue
                hist_df = active_fetcher.fetch_nse_index_history(
                    nse_name, start_idx_dt, end_idx_dt
                )
                if not hist_df.empty:
                    part = hist_df.copy()
                    part.insert(0, "symbol", idx_sym)
                    filtered_hist = _filter_new_bars(
                        part,
                        existing_latest_by_sym=existing_by_sym,
                        max_date=current_today,
                        target_date=target_date,
                        force=force or force_index_today,
                    )
                    if not filtered_hist.empty:
                        idx_frames.append(filtered_hist)
                        for row in filtered_hist.itertuples(index=False):
                            official_index_keys.add(
                                (str(row.symbol), pd.Timestamp(row.timestamp).date())
                            )

        latest_idx_df = active_fetcher.fetch_nse_indices_latest()
        if not latest_idx_df.empty:
            filtered_latest = _filter_new_bars(
                latest_idx_df,
                existing_latest_by_sym=existing_by_sym,
                max_date=current_today,
                target_date=target_date,
                force=force or force_index_today,
            )
            if not filtered_latest.empty:
                idx_frames.append(filtered_latest)
                for row in filtered_latest.itertuples(index=False):
                    official_index_keys.add((str(row.symbol), pd.Timestamp(row.timestamp).date()))

        if idx_frames:
            frames_to_upsert.append(pd.concat(idx_frames, ignore_index=True))

        # 4. Refresh SENSEX + any benchmark index still missing requested dates via yfinance (10d)
        covered_latest_day = max(effective_index_days)
        indices_needing_yf = [
            sym
            for sym in index_symbols_in_store
            if sym == "SENSEX"
            or (sym, covered_latest_day) not in official_index_keys
            or len(effective_index_days) > 1
        ]
        if indices_needing_yf:
            yf_idx_df = _fetch_recent_indices_yfinance(
                target_store,
                indices_needing_yf,
                period="10d",
                existing_latest_by_sym=existing_by_sym,
                max_date=current_today,
                current_now=current_now,
                official_keys=official_index_keys,
                target_date=target_date,
                force=force or force_index_today,
            )
            if not yf_idx_df.empty:
                frames_to_upsert.append(yf_idx_df)

    if not frames_to_upsert:
        latest_str = target_store.get_health_summary().get("latest_date")
        return {
            "status": "ok",
            "source": "none",
            "already_up_to_date": True,
            "updated_symbols": 0,
            "rows_upserted": 0,
            "latest_date": latest_str,
            "bhavcopy_date": None,
            "synced_dates": [],
            "message": (
                "No new trading session data published (market holiday, pre-close, or already current)."
            ),
            "synced_at": synced_at,
        }

    combined = pd.concat(frames_to_upsert, ignore_index=True)
    # Deduplicate keeping first so official NSE rows take precedence over any fallback row
    combined["timestamp"] = pd.to_datetime(combined["timestamp"]).dt.normalize()
    combined = combined.drop_duplicates(subset=["symbol", "timestamp"], keep="first")

    synced_dates = sorted({pd.Timestamp(ts).date() for ts in combined["timestamp"]})
    result = target_store.upsert_daily_bars(combined, source="bhavcopy")

    bhav_date_str = max(nse_bhav_dates).isoformat() if nse_bhav_dates else None
    if equity_source == "nse_bhavcopy":
        resolved_source = "nse_bhavcopy"
        status = "ok"
        msg = (
            f"Synced official NSE Bhavcopy ({', '.join(d.isoformat() for d in sorted(nse_bhav_dates))}) "
            f"for {result['symbols_updated']} symbols ({result['rows_upserted']} bars)."
        )
    elif equity_source == "yfinance_fallback":
        resolved_source = "yfinance_fallback"
        status = "ok"
        msg = (
            f"Synced EOD bars via yfinance fallback ({', '.join(d.isoformat() for d in synced_dates)}) "
            f"for {result['symbols_updated']} symbols ({result['rows_upserted']} bars)."
        )
    else:
        resolved_source = "indices_only"
        status = "partial"
        msg = (
            f"Refreshed {result['symbols_updated']} index symbols; "
            "no new equity Bhavcopy rows were available."
        )

    return {
        "status": status,
        "source": resolved_source,
        "already_up_to_date": False,
        "updated_symbols": int(result["symbols_updated"]),
        "rows_upserted": int(result["rows_upserted"]),
        "latest_date": result["latest_date"],
        "bhavcopy_date": bhav_date_str,
        "synced_dates": [d.isoformat() for d in synced_dates],
        "message": msg,
        "synced_at": result["synced_at"],
    }


def sync_recent_hourly(
    store: MarketDataStore | None = None,
    period: str = "5d",
    batch_size: int = 50,
    pause_seconds: float = 0.2,
    max_bars_per_symbol: int = MAX_HOURLY_BARS_PER_SYMBOL,
) -> dict[str, Any]:
    """Non-fatal recent 1H bar refresh into `ohlcv_1h.parquet` (skips write if unchanged)."""
    t0 = time.perf_counter()
    target_store = store or get_store()

    try:
        import yfinance as yf
    except ImportError as exc:
        return {
            "status": "error",
            "updated_symbols": 0,
            "new_bars": 0,
            "elapsed_seconds": 0.0,
            "message": f"yfinance unavailable: {exc}",
        }

    universe = target_store.get_universe()
    pairs = [
        (item.symbol, item.yf_ticker or f"{item.symbol}.NS")
        for item in universe
    ]
    existing_hourly = dict(target_store.get_all_ohlcv("1H", min_bars=1))
    updated_symbols = 0
    total_new_bars = 0

    for start in range(0, len(pairs), batch_size):
        chunk = pairs[start : start + batch_size]
        ticker_map = {ticker: sym for sym, ticker in chunk}
        tickers = list(ticker_map.keys())
        try:
            raw = yf.download(
                tickers=tickers,
                period=period,
                interval="60m",
                group_by="ticker",
                auto_adjust=False,
                progress=False,
                threads=True,
            )
            extracted = _extract_yf_batch_frames(raw, ticker_map)
        except (OSError, ValueError, RuntimeError, KeyError) as exc:
            logger.warning("Recent 1H batch download failed (offset %d): %s", start, exc)
            continue

        for sym, incoming in extracted.items():
            if incoming.empty:
                continue
            prev = existing_hourly.get(sym)
            if prev is not None and not prev.empty:
                prev_last_ts = pd.Timestamp(prev["timestamp"].iloc[-1])
                newer = incoming[incoming["timestamp"] > prev_last_ts]
                if newer.empty:
                    continue
                merged = _clean_ohlcv_df(pd.concat([prev, newer], ignore_index=True))
                if len(merged) > max_bars_per_symbol:
                    merged = merged.iloc[-max_bars_per_symbol:].reset_index(drop=True)
                existing_hourly[sym] = merged
                updated_symbols += 1
                total_new_bars += len(newer)
            else:
                cleaned = (
                    incoming.iloc[-max_bars_per_symbol:].reset_index(drop=True)
                    if len(incoming) > max_bars_per_symbol
                    else incoming
                )
                existing_hourly[sym] = cleaned
                updated_symbols += 1
                total_new_bars += len(cleaned)

        if pause_seconds > 0 and (start + batch_size) < len(pairs):
            time.sleep(pause_seconds)

    if total_new_bars > 0:
        target_store.save_hourly_dataset(existing_hourly)
        msg = f"Refreshed 1H bars for {updated_symbols} symbols ({total_new_bars} new bars)."
    else:
        msg = "1H cache is already up to date (0 new bars)."

    return {
        "status": "ok",
        "updated_symbols": updated_symbols,
        "new_bars": total_new_bars,
        "elapsed_seconds": round(time.perf_counter() - t0, 2),
        "message": msg,
    }
