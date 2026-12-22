"""Official NSE CM Bhavcopy (UDiFF and legacy) fetcher, IST gap backfill, and EOD sync."""

from __future__ import annotations

import io
import json
import logging
import math
import random
import time
import zipfile
import zlib
from dataclasses import dataclass, replace
from datetime import UTC, date, datetime, timedelta
from email.utils import parsedate_to_datetime
from pathlib import Path
from typing import Any
from zoneinfo import ZoneInfo

import pandas as pd
import requests

from .corporate_actions import (
    CorporateAction,
    detect_actions_from_yfinance_overlap,
    detect_fallback_actions_from_daily_gap,
    parse_nse_corporate_actions_payload,
)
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

try:
    from curl_cffi import curl as _curl_cffi_curl  # type: ignore[import-not-found]
    from curl_cffi import requests as _curl_requests  # type: ignore[import-not-found]
except ImportError:
    _curl_cffi_curl = None
    _curl_requests = None

logger = logging.getLogger(__name__)

IST = ZoneInfo("Asia/Kolkata")
MARKET_OPEN_HOUR_IST = 9
MARKET_OPEN_MINUTE_IST = 15
EOD_FINALIZED_HOUR_IST = 15
EOD_FINALIZED_MINUTE_IST = 35
MAX_HOURLY_BARS_PER_SYMBOL = 450

OFFICIAL_BHAVCOPY_META_KEY = "official_bhavcopy_latest_date"
YFINANCE_FALLBACK_SINCE_META_KEY = "yfinance_fallback_since_date"

UDIFF_LAUNCH_DATE = date(2024, 7, 8)
ZIP_MAGIC = b"PK\x03\x04"

NSE_HOME_URL = "https://www.nseindia.com/"
NSE_HOLIDAY_API_URL = "https://www.nseindia.com/api/holiday-master?type=trading"
NSE_HOLIDAY_REFERER = "https://www.nseindia.com/resources/exchange-communication-holidays"
NSE_CORPORATE_ACTIONS_URL = "https://www.nseindia.com/api/corporates-corporateActions"
NSE_CORPORATE_ACTIONS_REFERER = (
    "https://www.nseindia.com/companies-listing/corporate-filings-actions"
)
NSE_ALL_INDICES_URL = "https://www.nseindia.com/api/allIndices"
NSE_INDEX_HISTORY_URL = "https://www.nseindia.com/api/historicalOR/indicesHistory"
NSE_UDIFF_URL_TEMPLATE = (
    "https://nsearchives.nseindia.com/content/cm/"
    "BhavCopy_NSE_CM_0_0_0_{ymd}_F_0000.csv.zip"
)
NSE_UDIFF_FALLBACK_URL_TEMPLATE = (
    "https://archives.nseindia.com/content/cm/"
    "BhavCopy_NSE_CM_0_0_0_{ymd}_F_0000.csv.zip"
)
NSE_LEGACY_URL_TEMPLATE = (
    "https://nsearchives.nseindia.com/content/historical/EQUITIES/"
    "{year}/{mon}/cm{day}{mon}{year}bhav.csv.zip"
)

NSE_HEADERS: dict[str, str] = {
    "User-Agent": (
        "Mozilla/5.0 (Windows NT 10.0; Win64; x64) "
        "AppleWebKit/537.36 (KHTML, like Gecko) "
        "Chrome/131.0.0.0 Safari/537.36"
    ),
    "Accept": "application/zip, application/octet-stream, */*; q=0.8",
    "Accept-Language": "en-US,en;q=0.9",
    "Accept-Encoding": "gzip, deflate",
    "Referer": NSE_HOME_URL,
}

NSE_HOME_HEADERS: dict[str, str] = {
    "User-Agent": NSE_HEADERS["User-Agent"],
    "Accept": "text/html,application/xhtml+xml,application/xml;q=0.9,*/*;q=0.8",
    "Accept-Language": "en-US,en;q=0.9",
    "Upgrade-Insecure-Requests": "1",
}

NSE_HOLIDAY_HEADERS: dict[str, str] = {
    "User-Agent": NSE_HEADERS["User-Agent"],
    "Accept": "application/json, text/javascript, */*; q=0.01",
    "Accept-Language": "en-US,en;q=0.9",
    "Referer": NSE_HOLIDAY_REFERER,
    "X-Requested-With": "XMLHttpRequest",
}

NSE_CORPORATE_ACTIONS_HEADERS: dict[str, str] = {
    "User-Agent": NSE_HEADERS["User-Agent"],
    "Accept": "application/json, text/javascript, */*; q=0.01",
    "Accept-Language": "en-US,en;q=0.9",
    "Referer": NSE_CORPORATE_ACTIONS_REFERER,
    "X-Requested-With": "XMLHttpRequest",
}

CORPORATE_ACTION_LOOKBACK_DAYS = 14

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

MAX_BACKOFF_403_SECONDS = 300.0
MAX_BACKOFF_TRANSIENT_SECONDS = 240.0
MIN_FINAL_POLL_SLEEP_SECONDS = 1.0


def _collect_curl_exceptions() -> tuple[type[BaseException], ...]:
    """Collect curl_cffi exception classes defensively across library versions."""
    candidates: list[Any] = [OSError, TimeoutError]
    if _curl_requests is not None:
        candidates.append(getattr(_curl_requests, "RequestsError", None))
        exceptions_mod = getattr(_curl_requests, "exceptions", None)
        if exceptions_mod is not None:
            candidates.append(getattr(exceptions_mod, "RequestException", None))
            candidates.append(getattr(exceptions_mod, "RequestsError", None))
        errors_mod = getattr(_curl_requests, "errors", None)
        if errors_mod is not None:
            candidates.append(getattr(errors_mod, "RequestsError", None))
    if _curl_cffi_curl is not None:
        candidates.append(getattr(_curl_cffi_curl, "CurlError", None))

    unique: list[type[BaseException]] = []
    for candidate in candidates:
        if (
            isinstance(candidate, type)
            and issubclass(candidate, BaseException)
            and candidate not in unique
        ):
            unique.append(candidate)
    return tuple(unique)


_CURL_EXCEPTIONS = _collect_curl_exceptions()


@dataclass(frozen=True)
class FetchResponse:
    """Normalized HTTP response returned by `NSEBhavcopyFetcher._request_get`."""

    status_code: int
    content: bytes
    content_type: str = ""
    retry_after: float | None = None
    error: str = ""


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


def is_market_hours_ist(now: datetime | None = None) -> bool:
    """Return True on Mon-Fri during live NSE market hours (09:15 to 15:35 IST)."""
    current = now_ist(now)
    if current.weekday() >= 5:
        return False
    hm = (current.hour, current.minute)
    return (MARKET_OPEN_HOUR_IST, MARKET_OPEN_MINUTE_IST) <= hm < (
        EOD_FINALIZED_HOUR_IST,
        EOD_FINALIZED_MINUTE_IST,
    )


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


def is_muhurat_holiday_description(description: str) -> bool:
    """Return True when an NSE CM holiday entry denotes a special Muhurat session."""
    return "*" in description or "muhurat" in description.lower()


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


def _parse_retry_after(raw_value: str | None) -> float | None:
    if not raw_value:
        return None
    value = raw_value.strip()
    if not value:
        return None
    try:
        seconds = float(value)
        if seconds > 0:
            return min(seconds, MAX_BACKOFF_403_SECONDS)
        return None
    except ValueError:
        pass

    try:
        retry_dt = parsedate_to_datetime(value)
    except (TypeError, ValueError):
        return None

    if retry_dt.tzinfo is None:
        retry_dt = retry_dt.replace(tzinfo=UTC)
    delta = (retry_dt - datetime.now(UTC)).total_seconds()
    if delta > 0:
        return min(delta, MAX_BACKOFF_403_SECONDS)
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


def build_udiff_fallback_url(target_date: date) -> str:
    """Return the secondary host NSE UDiFF CM Bhavcopy ZIP URL for `target_date`."""
    return NSE_UDIFF_FALLBACK_URL_TEMPLATE.format(ymd=target_date.strftime("%Y%m%d"))


def build_legacy_url(target_date: date) -> str:
    """Return the legacy NSE CM Bhavcopy ZIP URL for `target_date`."""
    return NSE_LEGACY_URL_TEMPLATE.format(
        year=target_date.strftime("%Y"),
        mon=target_date.strftime("%b").upper(),
        day=target_date.strftime("%d"),
    )


def build_archive_urls(target_date: date) -> list[str]:
    """Return archive URLs for `target_date` (UDiFF hosts from 2024-07-08; legacy before)."""
    if target_date >= UDIFF_LAUNCH_DATE:
        return [build_udiff_url(target_date), build_udiff_fallback_url(target_date)]
    return [build_legacy_url(target_date)]


def validate_bhavcopy_zip_bytes(
    raw_bytes: bytes,
    content_type: str = "",
) -> tuple[bool, str]:
    """Validate non-HTML Content-Type, ZIP magic bytes, CRC integrity, and non-empty CSV."""
    ct_lower = content_type.lower()
    if "text/html" in ct_lower or "xhtml" in ct_lower:
        return False, f"unexpected HTML Content-Type ({content_type!r})"

    if not raw_bytes or len(raw_bytes) < 4:
        return False, "payload is empty or shorter than 4 bytes"

    if not raw_bytes.startswith(ZIP_MAGIC):
        return False, f"missing ZIP magic bytes PK\\x03\\x04 (got {raw_bytes[:4]!r})"

    try:
        with zipfile.ZipFile(io.BytesIO(raw_bytes), mode="r") as zf:
            bad_member = zf.testzip()
            if bad_member is not None:
                return False, f"ZIP CRC verification failed on member {bad_member!r}"
            csv_infos = [
                info
                for info in zf.infolist()
                if not info.is_dir()
                and not info.filename.startswith("__MACOSX/")
                and info.filename.lower().endswith(".csv")
            ]
            if not csv_infos:
                return False, "ZIP archive contains no .csv entry"
            if all(info.file_size <= 0 for info in csv_infos):
                return False, "ZIP archive contains only empty .csv entries"
    except zipfile.BadZipFile as exc:
        return False, f"invalid ZIP archive: {exc}"
    except (OSError, RuntimeError, zlib.error) as exc:
        return False, f"ZIP read error: {exc}"

    return True, ""


def parse_bhavcopy_bytes(
    raw_bytes: bytes,
    symbols_filter: set[str] | None = None,
    *,
    include_metadata: bool = False,
) -> pd.DataFrame:
    """Parse NSE CM Bhavcopy ZIP or CSV bytes (UDiFF or legacy format).

    Returns a clean DataFrame with columns:
    `["symbol", "timestamp", "open", "high", "low", "close", "volume"]`
    (plus `"isin"` and `"prev_close"` when `include_metadata=True`).
    """
    out_cols = (
        ["symbol", *OHLCV_COLUMNS, "isin", "prev_close"]
        if include_metadata
        else ["symbol", *OHLCV_COLUMNS]
    )
    if not raw_bytes:
        return pd.DataFrame(columns=out_cols)

    csv_bytes = raw_bytes
    if raw_bytes[:2] == b"PK":
        if not raw_bytes.startswith(ZIP_MAGIC):
            raise zipfile.BadZipFile(
                "Payload starts with PK but lacks ZIP magic header PK\\x03\\x04"
            )
        with zipfile.ZipFile(io.BytesIO(raw_bytes)) as zf:
            bad_member = zf.testzip()
            if bad_member is not None:
                raise zipfile.BadZipFile(f"Corrupt ZIP member: {bad_member}")
            csv_infos = [
                info
                for info in zf.infolist()
                if not info.is_dir()
                and not info.filename.startswith("__MACOSX/")
                and info.filename.lower().endswith(".csv")
                and info.file_size > 0
            ]
            if not csv_infos:
                return pd.DataFrame(columns=out_cols)
            selected = sorted(csv_infos, key=lambda info: Path(info.filename).name.lower())[0]
            csv_bytes = zf.read(selected.filename)

    df = pd.read_csv(io.BytesIO(csv_bytes), low_memory=False)
    df.columns = [str(c).strip() for c in df.columns]

    if "TckrSymb" in df.columns and "ClsPric" in df.columns:
        parsed = _parse_udiff_df(df, include_metadata=include_metadata)
    elif "SYMBOL" in df.columns and "CLOSE" in df.columns:
        parsed = _parse_legacy_df(df, include_metadata=include_metadata)
    else:
        raise ValueError(f"Unrecognized Bhavcopy CSV columns: {list(df.columns)[:12]}")

    if symbols_filter is not None:
        normalized_filter = {normalize_symbol(s) for s in symbols_filter}
        parsed = parsed[parsed["symbol"].isin(normalized_filter)]

    return parsed.reset_index(drop=True)


def _parse_udiff_df(df: pd.DataFrame, *, include_metadata: bool = False) -> pd.DataFrame:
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
    if include_metadata:
        if "ISIN" in work.columns:
            work["isin"] = work["ISIN"].fillna("").astype(str).str.strip().str.upper()
        else:
            work["isin"] = ""
        if "PrvsClsgPric" in work.columns:
            work["prev_close"] = pd.to_numeric(work["PrvsClsgPric"], errors="coerce")
        else:
            work["prev_close"] = float("nan")

    work = work.dropna(subset=["symbol", "timestamp", "open", "high", "low", "close"])
    work = work[(work["open"] > 0) & (work["high"] > 0) & (work["low"] > 0) & (work["close"] > 0)]
    work = work.sort_values(["symbol", "timestamp", "_prio"]).drop_duplicates(
        subset=["symbol", "timestamp"], keep="first"
    )
    cols = (
        ["symbol", *OHLCV_COLUMNS, "isin", "prev_close"]
        if include_metadata
        else ["symbol", *OHLCV_COLUMNS]
    )
    return work[cols].reset_index(drop=True)


def _parse_legacy_df(df: pd.DataFrame, *, include_metadata: bool = False) -> pd.DataFrame:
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
    if include_metadata:
        if "ISIN" in work.columns:
            work["isin"] = work["ISIN"].fillna("").astype(str).str.strip().str.upper()
        else:
            work["isin"] = ""
        if "PREVCLOSE" in work.columns:
            work["prev_close"] = pd.to_numeric(work["PREVCLOSE"], errors="coerce")
        else:
            work["prev_close"] = float("nan")

    work = work.dropna(subset=["symbol", "timestamp", "open", "high", "low", "close"])
    work = work[(work["open"] > 0) & (work["high"] > 0) & (work["low"] > 0) & (work["close"] > 0)]
    work = work.sort_values(["symbol", "timestamp", "_prio"]).drop_duplicates(
        subset=["symbol", "timestamp"], keep="first"
    )
    cols = (
        ["symbol", *OHLCV_COLUMNS, "isin", "prev_close"]
        if include_metadata
        else ["symbol", *OHLCV_COLUMNS]
    )
    return work[cols].reset_index(drop=True)


class NSEBhavcopyFetcher:
    """Persistent session fetcher for official NSE CM Bhavcopy, holidays, and indices.

    Uses ``curl_cffi.requests.Session(impersonate="chrome")`` first for Akamai TLS
    compatibility, with an automatic fallback to ``requests.Session``. Always uses
    HTTP ``GET`` (never ``HEAD``).
    """

    def __init__(self, timeout: float = 20.0) -> None:
        self.timeout = timeout
        self._connect_timeout = min(15.0, float(timeout))
        self._read_timeout = float(timeout)
        self._backend = "curl_cffi" if _curl_requests is not None else "requests"
        self._session: Any = None
        self._primed = False
        self._cm_holidays_cache: dict[date, str] | None = None
        self._cm_holidays_fetched = False
        self._corporate_actions_cache: dict[tuple[date, date], list[dict[str, Any]]] = {}
        self.last_fetch_status: str = "ok"
        self.last_fetch_detail: str = ""
        self.last_retry_after: float | None = None
        self._open_session()

    def __enter__(self) -> NSEBhavcopyFetcher:
        return self

    def __exit__(self, *_exc_info: object) -> None:
        self.close()

    @property
    def backend(self) -> str:
        """Return the active HTTP backend name (`curl_cffi` or `requests`)."""
        return self._backend

    def _open_session(self) -> None:
        if self._backend == "curl_cffi" and _curl_requests is not None:
            try:
                self._session = _curl_requests.Session(impersonate="chrome")
                self._primed = False
                return
            except Exception as exc:  # pragma: no cover - defensive runtime fallback
                logger.warning("curl_cffi Session init failed (%s); falling back to requests.", exc)
                self._backend = "requests"

        session = requests.Session()
        session.headers.update(NSE_HEADERS)
        self._session = session
        self._primed = False

    def close(self) -> None:
        """Close the underlying HTTP session and release sockets/handles."""
        if self._session is not None and hasattr(self._session, "close"):
            try:
                self._session.close()
            except Exception as exc:  # pragma: no cover - defensive cleanup
                logger.debug("Error closing NSE HTTP session: %s", exc)
        self._session = None
        self._primed = False

    def reset_session(self) -> None:
        """Discard the active session (and Akamai cookies) and open a fresh session."""
        self.close()
        self._open_session()

    def _prepare_headers(self, extra_headers: dict[str, str] | None = None) -> dict[str, str]:
        headers = dict(NSE_HEADERS)
        if self._backend == "curl_cffi":
            # Let curl_cffi negotiate native compression (br/gzip/deflate).
            headers.pop("Accept-Encoding", None)
        if extra_headers:
            headers.update(extra_headers)
        return headers

    def _request_get(
        self,
        url: str,
        *,
        extra_headers: dict[str, str] | None = None,
        params: dict[str, Any] | None = None,
    ) -> FetchResponse:
        if self._session is None:
            self._open_session()

        headers = self._prepare_headers(extra_headers)
        timeout_arg = (self._connect_timeout, self._read_timeout)
        try:
            resp = self._session.get(
                url,
                headers=headers,
                params=params,
                timeout=timeout_arg,
                allow_redirects=True,
            )
        except (*_CURL_EXCEPTIONS, requests.RequestException) as exc:
            logger.debug("%s GET failed for %s: %s", self._backend, url, exc)
            return FetchResponse(status_code=0, content=b"", error=str(exc))

        norm_headers = {str(k).lower(): str(v) for k, v in resp.headers.items()}
        return FetchResponse(
            status_code=int(resp.status_code),
            content=bytes(resp.content or b""),
            content_type=norm_headers.get("content-type", ""),
            retry_after=_parse_retry_after(norm_headers.get("retry-after")),
        )

    def _prime_session(self) -> bool:
        if self._primed and self._session is not None:
            return True
        resp = self._request_get(NSE_HOME_URL, extra_headers=NSE_HOME_HEADERS)
        if 200 <= resp.status_code < 400:
            self._primed = True
            return True
        logger.debug(
            "NSE homepage warm-up failed via %s (status=%d, error=%s).",
            self._backend,
            resp.status_code,
            resp.error,
        )
        self._primed = False
        return False

    def _http_get(self, url: str, extra_headers: dict[str, str] | None = None) -> bytes | None:
        resp = self._request_get(url, extra_headers=extra_headers)
        if resp.status_code == 200 and resp.content:
            return resp.content
        if resp.status_code in (401, 403):
            self.reset_session()
            self._prime_session()
            retry_resp = self._request_get(url, extra_headers=extra_headers)
            if retry_resp.status_code == 200 and retry_resp.content:
                return retry_resp.content
        return None

    def fetch_cm_holidays(self, *, use_cache: bool = True) -> dict[date, str] | None:
        """Fetch NSE Capital Market (`CM`) trading holidays (`%d-%b-%Y`).

        Returns a mapping `{holiday_date: description}` on success, or `None` on
        HTTP 403, timeout, or invalid JSON so callers can degrade gracefully.
        """
        if use_cache and self._cm_holidays_fetched:
            return self._cm_holidays_cache

        self._prime_session()
        resp = self._request_get(NSE_HOLIDAY_API_URL, extra_headers=NSE_HOLIDAY_HEADERS)
        if resp.status_code == 403:
            logger.warning(
                "NSE holiday API returned HTTP 403 (Akamai/WAF); resetting session and "
                "degrading gracefully."
            )
            self.reset_session()
            self._cm_holidays_fetched = True
            self._cm_holidays_cache = None
            return None

        if resp.status_code != 200 or not resp.content:
            logger.warning(
                "NSE holiday API unavailable (status=%d, error=%s); degrading gracefully.",
                resp.status_code,
                resp.error,
            )
            self._cm_holidays_fetched = True
            self._cm_holidays_cache = None
            return None

        ct_lower = resp.content_type.lower()
        if "text/html" in ct_lower or "xhtml" in ct_lower:
            logger.warning(
                "NSE holiday API returned HTML (%s); resetting session and degrading gracefully.",
                resp.content_type,
            )
            self.reset_session()
            self._cm_holidays_fetched = True
            self._cm_holidays_cache = None
            return None

        try:
            payload = json.loads(resp.content.decode("utf-8", errors="replace"))
        except json.JSONDecodeError as exc:
            logger.warning("NSE holiday API returned invalid JSON (%s); degrading gracefully.", exc)
            self._cm_holidays_fetched = True
            self._cm_holidays_cache = None
            return None

        cm_entries = payload.get("CM") if isinstance(payload, dict) else None
        if not isinstance(cm_entries, list):
            logger.warning("NSE holiday API payload missing 'CM' list; degrading gracefully.")
            self._cm_holidays_fetched = True
            self._cm_holidays_cache = None
            return None

        holidays: dict[date, str] = {}
        for entry in cm_entries:
            if not isinstance(entry, dict):
                continue
            raw_date = str(entry.get("tradingDate", "")).strip()
            if not raw_date:
                continue
            try:
                parsed_date = datetime.strptime(raw_date, "%d-%b-%Y").date()
            except ValueError:
                logger.debug("Skipping unparseable NSE holiday date: %r", raw_date)
                continue
            description = str(entry.get("description", "")).strip() or "NSE CM Holiday"
            holidays[parsed_date] = description

        self._cm_holidays_fetched = True
        self._cm_holidays_cache = holidays
        return holidays

    def fetch_corporate_actions(
        self,
        from_date: date,
        to_date: date,
        *,
        use_cache: bool = True,
        chunk_days: int = 360,
    ) -> list[dict[str, Any]] | None:
        """Fetch official NSE equity corporate actions JSON over `[from_date, to_date]`.

        Chunks multi-year date spans automatically and degrades gracefully to `None` on
        HTTP 403/WAF, timeout, or invalid JSON so callers can fall back cleanly.
        """
        if from_date > to_date:
            return []
        cache_key = (from_date, to_date)
        if use_cache and cache_key in self._corporate_actions_cache:
            return list(self._corporate_actions_cache[cache_key])

        self._prime_session()
        collected: list[dict[str, Any]] = []
        cursor = from_date
        step = max(1, int(chunk_days))

        while cursor <= to_date:
            chunk_end = min(cursor + timedelta(days=step), to_date)
            params = {
                "index": "equities",
                "from_date": cursor.strftime("%d-%m-%Y"),
                "to_date": chunk_end.strftime("%d-%m-%Y"),
            }
            resp = self._request_get(
                NSE_CORPORATE_ACTIONS_URL,
                extra_headers=NSE_CORPORATE_ACTIONS_HEADERS,
                params=params,
            )
            if resp.status_code in (401, 403) or (
                resp.status_code == 200
                and ("text/html" in resp.content_type.lower() or "xhtml" in resp.content_type.lower())
            ):
                logger.warning(
                    "NSE corporate-actions API returned status=%d (%s) for %s..%s; "
                    "resetting session and retrying once.",
                    resp.status_code,
                    resp.content_type or "no content-type",
                    cursor.isoformat(),
                    chunk_end.isoformat(),
                )
                self.reset_session()
                self._prime_session()
                resp = self._request_get(
                    NSE_CORPORATE_ACTIONS_URL,
                    extra_headers=NSE_CORPORATE_ACTIONS_HEADERS,
                    params=params,
                )

            if resp.status_code != 200 or not resp.content:
                logger.warning(
                    "NSE corporate-actions API unavailable for %s..%s (status=%d, error=%s); "
                    "degrading gracefully.",
                    cursor.isoformat(),
                    chunk_end.isoformat(),
                    resp.status_code,
                    resp.error,
                )
                return None

            ct_lower = resp.content_type.lower()
            if "text/html" in ct_lower or "xhtml" in ct_lower:
                logger.warning(
                    "NSE corporate-actions API returned HTML (%s); degrading gracefully.",
                    resp.content_type,
                )
                self.reset_session()
                return None

            try:
                payload = json.loads(resp.content.decode("utf-8", errors="replace"))
            except json.JSONDecodeError as exc:
                logger.warning(
                    "NSE corporate-actions API returned invalid JSON (%s); degrading gracefully.",
                    exc,
                )
                return None

            if not isinstance(payload, list):
                logger.warning(
                    "NSE corporate-actions API payload was %s instead of list; degrading gracefully.",
                    type(payload).__name__,
                )
                return None

            for entry in payload:
                if isinstance(entry, dict):
                    collected.append(entry)

            cursor = chunk_end + timedelta(days=1)

        self._corporate_actions_cache[cache_key] = list(collected)
        return collected

    def fetch_date(
        self,
        target_date: date,
        symbols_filter: set[str] | None = None,
        *,
        allow_weekend: bool = False,
        retry_on_403: bool = True,
        include_metadata: bool = False,
    ) -> pd.DataFrame:
        """Fetch and parse NSE CM Bhavcopy for a single date.

        Uses `nsearchives.nseindia.com` primary and `archives.nseindia.com` fallback
        for UDiFF dates (`>= 2024-07-08`), and legacy URLs strictly before `2024-07-08`.
        Sets `self.last_fetch_status` to one of:
        `"ok"`, `"not_ready"`, `"forbidden"`, `"invalid_payload"`, `"transient"`, `"weekend"`.
        """
        self.last_retry_after = None
        empty_cols = (
            ["symbol", *OHLCV_COLUMNS, "isin", "prev_close"]
            if include_metadata
            else ["symbol", *OHLCV_COLUMNS]
        )
        if target_date.weekday() >= 5 and not allow_weekend:
            self.last_fetch_status = "weekend"
            self.last_fetch_detail = f"{target_date.isoformat()} is a weekend"
            return pd.DataFrame(columns=empty_cols)

        self._prime_session()
        urls = build_archive_urls(target_date)

        def _probe_urls() -> tuple[pd.DataFrame, str, str, float | None]:
            saw_not_ready = False
            saw_forbidden = False
            saw_invalid = False
            retry_after: float | None = None
            details: list[str] = []

            for url in urls:
                resp = self._request_get(url)
                status = resp.status_code
                if status == 200:
                    valid, reason = validate_bhavcopy_zip_bytes(resp.content, resp.content_type)
                    if not valid:
                        saw_invalid = True
                        detail = f"{url} returned invalid HTTP 200 archive: {reason}"
                        details.append(detail)
                        logger.warning("%s", detail)
                        continue
                    try:
                        parsed = parse_bhavcopy_bytes(
                            resp.content,
                            symbols_filter=symbols_filter,
                            include_metadata=include_metadata,
                        )
                        if not parsed.empty:
                            return parsed, "ok", f"downloaded from {url}", None
                        saw_invalid = True
                        detail = f"{url} parsed 0 matching equity rows"
                        details.append(detail)
                        logger.warning("%s", detail)
                    except (ValueError, zipfile.BadZipFile, KeyError) as exc:
                        saw_invalid = True
                        detail = f"Failed parsing Bhavcopy from {url}: {exc}"
                        details.append(detail)
                        logger.warning("%s", detail)
                    continue

                if status == 404:
                    saw_not_ready = True
                    details.append(f"{url} returned HTTP 404")
                    continue

                if status in (401, 403):
                    saw_forbidden = True
                    details.append(f"{url} returned HTTP {status}")
                    continue

                if status == 429 or 500 <= status <= 599:
                    if resp.retry_after is not None:
                        retry_after = (
                            resp.retry_after
                            if retry_after is None
                            else max(retry_after, resp.retry_after)
                        )
                    details.append(f"{url} returned HTTP {status}")
                    continue

                if status == 0:
                    details.append(f"{url} transport error: {resp.error}")
                else:
                    details.append(f"{url} returned HTTP {status}")

            combined = "; ".join(details) or "all archive hosts failed"
            empty = pd.DataFrame(columns=empty_cols)
            if saw_not_ready:
                return empty, "not_ready", combined, retry_after
            if saw_forbidden:
                return empty, "forbidden", combined, retry_after
            if saw_invalid:
                return empty, "invalid_payload", combined, retry_after
            return empty, "transient", combined, retry_after

        df, outcome, detail, retry_after = _probe_urls()
        if df.empty and outcome in ("forbidden", "invalid_payload") and retry_on_403:
            logger.warning(
                "Resetting NSE session after %s (%s) and retrying once.", outcome, detail
            )
            self.reset_session()
            self._prime_session()
            df, outcome, detail, retry_after = _probe_urls()

        self.last_fetch_status = outcome
        self.last_fetch_detail = detail
        self.last_retry_after = retry_after
        return df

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
        self._prime_session()
        headers = {
            "Accept": "application/json, text/plain, */*",
            "Referer": "https://www.nseindia.com/reports-indices-historical-index-data",
        }

        cur = start_date
        while cur <= end_date:
            nxt = min(cur + timedelta(days=chunk_days), end_date)
            params = {
                "indexType": nse_index_name,
                "from": cur.strftime("%d-%m-%Y"),
                "to": nxt.strftime("%d-%m-%Y"),
            }
            resp = self._request_get(
                NSE_INDEX_HISTORY_URL,
                extra_headers=headers,
                params=params,
            )
            if resp.status_code in (401, 403):
                self.reset_session()
                self._prime_session()
                resp = self._request_get(
                    NSE_INDEX_HISTORY_URL,
                    extra_headers=headers,
                    params=params,
                )
            if resp.status_code == 200 and resp.content:
                try:
                    payload = json.loads(resp.content.decode("utf-8", errors="replace"))
                    for rec in payload.get("data", []):
                        ts_key = str(rec.get("EOD_TIMESTAMP", ""))
                        if ts_key:
                            records_by_date[ts_key] = rec
                except (json.JSONDecodeError, ValueError) as exc:
                    logger.debug("Index history JSON failed for %s: %s", nse_index_name, exc)
            cur = nxt + timedelta(days=1)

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
        return (
            pd.DataFrame(rows, columns=OHLCV_COLUMNS)
            .sort_values("timestamp")
            .reset_index(drop=True)
        )


def _compute_poll_delay_seconds(
    status: str,
    *,
    poll_interval_seconds: int,
    consecutive_403: int,
    consecutive_transient: int,
    retry_after: float | None = None,
) -> float:
    """Compute a jittered delay separating 404 polling from 403 and 429/5xx backoff."""
    interval = max(1, int(poll_interval_seconds))
    if status == "not_ready":
        return max(1.0, interval * random.uniform(0.85, 1.15))

    base = float(min(max(interval, 5), 60))
    if status in ("forbidden", "invalid_payload"):
        exponent = min(max(consecutive_403 - 1, 0), 4)
        raw = min(base * (2**exponent), MAX_BACKOFF_403_SECONDS)
        return max(1.0, raw * random.uniform(0.8, 1.25))

    if retry_after is not None and retry_after > 0:
        return max(1.0, retry_after * random.uniform(1.0, 1.15))

    exponent = min(max(consecutive_transient - 1, 0), 4)
    raw = min(base * (2**exponent), MAX_BACKOFF_TRANSIENT_SECONDS)
    return max(1.0, raw * random.uniform(0.8, 1.25))


def _fetch_date_with_polling(
    fetcher: Any,
    day: date,
    *,
    symbols_filter: set[str] | None,
    allow_weekend: bool,
    wait_seconds: int,
    poll_interval_seconds: int,
    include_metadata: bool = False,
) -> tuple[pd.DataFrame, str, str]:
    """Fetch a trading day's official NSE Bhavcopy with bounded polling and backoff."""
    is_real_fetcher = isinstance(fetcher, NSEBhavcopyFetcher)
    bounded_wait = max(0, int(wait_seconds))
    interval = max(1, int(poll_interval_seconds))
    start_monotonic = time.monotonic()
    deadline = start_monotonic + float(bounded_wait)

    attempt = 0
    consecutive_403 = 0
    consecutive_transient = 0
    last_status = "not_ready"
    last_detail = ""

    while True:
        attempt += 1
        if is_real_fetcher:
            day_df = fetcher.fetch_date(
                day,
                symbols_filter=symbols_filter,
                allow_weekend=allow_weekend,
                retry_on_403=(bounded_wait == 0),
                include_metadata=include_metadata,
            )
            raw_status = getattr(fetcher, "last_fetch_status", None)
            last_status = raw_status if isinstance(raw_status, str) else "not_ready"
            raw_detail = getattr(fetcher, "last_fetch_detail", "")
            last_detail = raw_detail if isinstance(raw_detail, str) else ""
            raw_ra = getattr(fetcher, "last_retry_after", None)
            retry_after = raw_ra if isinstance(raw_ra, (int, float)) else None
        else:
            day_df = fetcher.fetch_date(day, symbols_filter=symbols_filter)
            raw_status = getattr(fetcher, "last_fetch_status", None)
            last_status = (
                raw_status
                if isinstance(raw_status, str)
                else ("ok" if not day_df.empty else "not_ready")
            )
            raw_detail = getattr(fetcher, "last_fetch_detail", "")
            last_detail = raw_detail if isinstance(raw_detail, str) else ""
            retry_after = None

        if not day_df.empty:
            return day_df, "ok", last_detail

        if last_status == "not_ready":
            consecutive_403 = 0
            consecutive_transient = 0
        elif last_status in ("forbidden", "invalid_payload"):
            consecutive_403 += 1
            consecutive_transient = 0
            if is_real_fetcher:
                fetcher.reset_session()
        else:
            consecutive_transient += 1
            if consecutive_transient >= 2 and is_real_fetcher:
                fetcher.reset_session()

        remaining = deadline - time.monotonic()
        if bounded_wait == 0 or remaining <= 0:
            break

        delay = _compute_poll_delay_seconds(
            last_status,
            poll_interval_seconds=interval,
            consecutive_403=consecutive_403,
            consecutive_transient=consecutive_transient,
            retry_after=retry_after,
        )
        if delay > remaining:
            if remaining < MIN_FINAL_POLL_SLEEP_SECONDS:
                break
            sleep_for = remaining
        else:
            sleep_for = delay

        logger.info(
            "NSE Bhavcopy for %s returned %s on attempt %d (%s); waiting %.1fs "
            "(%.1fs left in poll window).",
            day.isoformat(),
            last_status,
            attempt,
            last_detail or "no detail",
            sleep_for,
            remaining,
        )
        time.sleep(sleep_for)

    return pd.DataFrame(columns=["symbol", *OHLCV_COLUMNS]), last_status, last_detail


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
    store: MarketDataStore | None = None,
    detected_actions_out: list[CorporateAction] | None = None,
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
    ticker_by_sym = dict(pairs)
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
            if store is not None and detected_actions_out is not None and not cleaned.empty:
                stored_df = store.get_ohlcv(sym, "1D", fetch_if_missing=False)
                if not stored_df.empty:
                    overlap_acts = detect_actions_from_yfinance_overlap(
                        symbol=sym,
                        yf_ticker=ticker_by_sym.get(sym, f"{sym}.NS"),
                        incoming_df=cleaned,
                        stored_df=stored_df,
                        store=store,
                        is_hourly=False,
                    )
                    if overlap_acts:
                        detected_actions_out.extend(overlap_acts)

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
    allow_yfinance_fallback: bool = True,
    wait_seconds: int = 0,
    poll_interval_seconds: int = 45,
) -> dict[str, Any]:
    """Gap-free IST daily EOD sync using NSE CM Bhavcopy with optional bounded polling."""
    target_store = store or get_store()
    current_now = now_ist(now)
    current_today = current_now.date()
    synced_at = datetime.now(UTC).isoformat()

    # Cap automated runs before 15:35 IST to the previous calendar day so delayed runs
    # firing after midnight IST (18:30 UTC) never query a future pre-market date.
    if target_date is None:
        effective_end_date = (
            current_today
            if is_eod_finalized_ist(current_today, current_now)
            else current_today - timedelta(days=1)
        )
    else:
        effective_end_date = target_date

    universe = target_store.get_universe()
    stock_infos = [item for item in universe if item.asset_type == "stock"]
    stock_symbols = {item.symbol for item in stock_infos}
    index_symbols_in_store = [
        sym for sym in INDEX_SYMBOLS if target_store.get_symbol_info(sym) is not None
    ]

    stock_latest, index_latest, existing_by_sym = _inspect_store_dates(universe)
    official_latest = _parse_iso_date(target_store.get_meta(OFFICIAL_BHAVCOPY_META_KEY))
    yf_fallback_since = _parse_iso_date(target_store.get_meta(YFINANCE_FALLBACK_SINCE_META_KEY))

    # Keep any date synced only via yfinance_fallback eligible for an official NSE upgrade.
    if official_latest is not None and stock_latest is not None and official_latest < stock_latest:
        stock_official_latest: date | None = official_latest
    elif (
        official_latest is None
        and yf_fallback_since is not None
        and stock_latest is not None
        and yf_fallback_since <= stock_latest
    ):
        stock_official_latest = yf_fallback_since - timedelta(days=1)
    else:
        stock_official_latest = stock_latest

    latest_candidates = [d for d in (stock_official_latest, index_latest) if d is not None]
    min_latest = min(latest_candidates) if latest_candidates else None

    if target_date is None and not force:
        overall_missing = list_missing_weekdays(
            min_latest, effective_end_date, max_lookback_days=max_lookback_days
        )
        if not overall_missing:
            latest_str = target_store.get_health_summary().get("latest_date")
            return {
                "status": "ok",
                "source": "none",
                "already_up_to_date": True,
                "updated_symbols": 0,
                "rows_upserted": 0,
                "adjusted_symbols": 0,
                "corporate_actions_applied": [],
                "latest_date": latest_str,
                "official_bhavcopy_latest_date": target_store.get_meta(OFFICIAL_BHAVCOPY_META_KEY),
                "bhavcopy_date": None,
                "synced_dates": [],
                "message": (
                    f"Market data is already up to date through "
                    f"{latest_str or effective_end_date.isoformat()}."
                ),
                "synced_at": synced_at,
            }

    if target_date is not None:
        # Explicit target_date allows special weekend sessions (for example Budget Saturdays).
        stock_missing_days = [target_date]
        index_missing_days = [target_date]
        yfinance_missing_days = [target_date]
    else:
        stock_missing_days = list_missing_weekdays(
            stock_official_latest, effective_end_date, max_lookback_days=max_lookback_days
        )
        yfinance_missing_days = list_missing_weekdays(
            stock_latest, effective_end_date, max_lookback_days=max_lookback_days
        )
        index_missing_days = list_missing_weekdays(
            index_latest, effective_end_date, max_lookback_days=max_lookback_days
        )
        if force and not stock_missing_days:
            forced_day = _most_recent_weekday(effective_end_date)
            stock_missing_days = [forced_day]
            yfinance_missing_days = [forced_day]
        if force and not index_missing_days:
            index_missing_days = [_most_recent_weekday(effective_end_date)]

    upgrade_dates = {
        day for day in stock_missing_days if stock_latest is not None and day <= stock_latest
    }

    owns_fetcher = fetcher is None
    active_fetcher: Any = fetcher if fetcher is not None else NSEBhavcopyFetcher()
    try:
        # Check NSE CM holiday calendar on automated runs (bypassed for explicit target_date/force).
        skipped_holidays: list[tuple[date, str]] = []
        if target_date is None and not force and isinstance(active_fetcher, NSEBhavcopyFetcher):
            cm_holidays = active_fetcher.fetch_cm_holidays()
            if isinstance(cm_holidays, dict):
                filtered_stock_days: list[date] = []
                for day in stock_missing_days:
                    desc = cm_holidays.get(day)
                    if desc is not None and not is_muhurat_holiday_description(desc):
                        logger.info(
                            "Skipping %s (%s): confirmed NSE CM trading holiday.",
                            day.isoformat(),
                            desc,
                        )
                        skipped_holidays.append((day, desc))
                        continue
                    if desc is not None:
                        logger.info(
                            "NSE CM holiday calendar lists %s (%s) as a Muhurat session; "
                            "polling official archive.",
                            day.isoformat(),
                            desc,
                        )
                    filtered_stock_days.append(day)

                skipped_day_set = {day for day, _ in skipped_holidays}
                stock_missing_days = filtered_stock_days
                yfinance_missing_days = [
                    d for d in yfinance_missing_days if d not in skipped_day_set
                ]
                index_missing_days = [d for d in index_missing_days if d not in skipped_day_set]

                if skipped_holidays and not stock_missing_days and not index_missing_days:
                    latest_str = target_store.get_health_summary().get("latest_date")
                    holiday_summary = ", ".join(
                        f"{d.isoformat()} ({desc})" for d, desc in skipped_holidays
                    )
                    return {
                        "status": "holiday",
                        "source": "none",
                        "already_up_to_date": True,
                        "updated_symbols": 0,
                        "rows_upserted": 0,
                        "adjusted_symbols": 0,
                        "corporate_actions_applied": [],
                        "latest_date": latest_str,
                        "official_bhavcopy_latest_date": target_store.get_meta(
                            OFFICIAL_BHAVCOPY_META_KEY
                        ),
                        "bhavcopy_date": None,
                        "synced_dates": [],
                        "message": f"Skipped NSE CM trading holiday: {holiday_summary}.",
                        "synced_at": synced_at,
                    }

        frames_to_upsert: list[pd.DataFrame] = []
        pre_upsert_actions: list[CorporateAction] = []
        detected_actions: list[CorporateAction] = []
        official_equity_keys: set[tuple[str, date]] = set()
        official_index_keys: set[tuple[str, date]] = set()
        nse_bhav_dates: list[date] = []
        equity_source: str | None = None
        last_nse_status = "not_ready"
        last_nse_detail = ""

        # 1. Fetch official NSE CM Bhavcopy for every missing weekday (oldest to newest).
        bhav_frames: list[pd.DataFrame] = []
        latest_requested_day = max(stock_missing_days) if stock_missing_days else None
        for day in stock_missing_days:
            should_poll = wait_seconds > 0 and (
                target_date is not None or day == latest_requested_day
            )
            day_df, day_status, day_detail = _fetch_date_with_polling(
                active_fetcher,
                day,
                symbols_filter=stock_symbols or None,
                allow_weekend=(target_date is not None or force),
                wait_seconds=wait_seconds if should_poll else 0,
                poll_interval_seconds=poll_interval_seconds,
                include_metadata=True,
            )
            last_nse_status = day_status
            last_nse_detail = day_detail
            if not day_df.empty:
                bhav_frames.append(day_df)
                nse_bhav_dates.append(day)
                for row in day_df.itertuples(index=False):
                    official_equity_keys.add(
                        (str(row.symbol), pd.Timestamp(row.timestamp).date())
                    )

        if bhav_frames:
            bhav_combined = pd.concat(bhav_frames, ignore_index=True)
            frames_to_upsert.append(bhav_combined[["symbol", *OHLCV_COLUMNS]])
            equity_source = "nse_bhavcopy"

            # 1b. Primary corporate-action trigger: official NSE Corporate Actions API
            # over a rolling 14-day lookback window through max(nse_bhav_dates).
            ca_from = min(nse_bhav_dates) - timedelta(days=CORPORATE_ACTION_LOOKBACK_DAYS)
            ca_to = max(nse_bhav_dates)
            raw_ca: Any = None
            if isinstance(active_fetcher, NSEBhavcopyFetcher) or hasattr(
                active_fetcher, "fetch_corporate_actions"
            ):
                try:
                    raw_ca = active_fetcher.fetch_corporate_actions(ca_from, ca_to)
                except (OSError, RuntimeError, ValueError, KeyError, TypeError) as exc:
                    logger.warning("NSE corporate-actions fetch failed (%s); continuing.", exc)
                    raw_ca = None

            nse_ca_keys: set[tuple[str, str]] = set()
            if isinstance(raw_ca, list):
                nse_ca_actions = parse_nse_corporate_actions_payload(
                    raw_ca,
                    symbols_filter=stock_symbols or None,
                    from_date=ca_from,
                    to_date=ca_to,
                )
                # Enrich `new_isin` (on/after ex_date) and `bhavcopy_prev_close` (exact ex_date)
                # strictly from authoritative incoming Bhavcopy rows, never NSE CA's stale `isin`.
                bhav_isin_by_sym: dict[str, list[tuple[date, str]]] = {}
                bhav_prev_close_by_key: dict[tuple[str, date], float] = {}
                has_isin = "isin" in bhav_combined.columns
                has_prev = "prev_close" in bhav_combined.columns
                if has_isin or has_prev:
                    for row in bhav_combined.itertuples(index=False):
                        row_sym = str(row.symbol)
                        row_dt = pd.Timestamp(row.timestamp).date()
                        if has_isin:
                            row_isin = str(getattr(row, "isin", "") or "").strip().upper()
                            if row_isin:
                                bhav_isin_by_sym.setdefault(row_sym, []).append(
                                    (row_dt, row_isin)
                                )
                        if has_prev:
                            raw_pc = getattr(row, "prev_close", None)
                            if raw_pc is not None:
                                try:
                                    pc_val = float(raw_pc)
                                except (TypeError, ValueError):
                                    pc_val = float("nan")
                                if math.isfinite(pc_val) and pc_val > 0.0:
                                    bhav_prev_close_by_key[(row_sym, row_dt)] = pc_val
                for act in nse_ca_actions:
                    ex_dt_obj = date.fromisoformat(act.ex_date)
                    post_isins = [
                        (d, isin_val)
                        for d, isin_val in bhav_isin_by_sym.get(act.symbol, [])
                        if d >= ex_dt_obj
                    ]
                    new_isin_val = None
                    if post_isins:
                        post_isins.sort(key=lambda pair: pair[0])
                        new_isin_val = post_isins[-1][1]
                    bhav_prev_c = bhav_prev_close_by_key.get((act.symbol, ex_dt_obj))
                    if new_isin_val is not None or bhav_prev_c is not None:
                        act = replace(
                            act,
                            new_isin=new_isin_val,
                            bhavcopy_prev_close=bhav_prev_c,
                        )
                    detected_actions.append(act)
                    nse_ca_keys.add((act.symbol, act.ex_date))

            # 1c. Secondary fallback (runs even when `--no-yfinance-fallback` is passed for OHLCV
            # substitution on primary CI slots): catch ISIN changes or sustained open+close gaps
            # missed by NSE CA (e.g. HTTP 403), confirmed via yfinance `.splits`. Makes zero
            # network calls on normal days with no gap/ISIN change.
            gap_actions = detect_fallback_actions_from_daily_gap(
                bhav_combined,
                target_store,
                symbols_with_nse_ca=nse_ca_keys,
            )
            if gap_actions:
                detected_actions.extend(gap_actions)
        elif stock_missing_days and stock_infos:
            if not allow_yfinance_fallback:
                logger.info(
                    "Official NSE CM Bhavcopy returned 0 rows for %s (status=%s) and "
                    "allow_yfinance_fallback=False; skipping yfinance fallback.",
                    [d.isoformat() for d in stock_missing_days],
                    last_nse_status,
                )
                latest_str = target_store.get_health_summary().get("latest_date")
                outcome_status = (
                    "not_ready" if last_nse_status == "not_ready" else "error"
                )
                return {
                    "status": outcome_status,
                    "source": "none",
                    "already_up_to_date": False,
                    "updated_symbols": 0,
                    "rows_upserted": 0,
                    "adjusted_symbols": 0,
                    "corporate_actions_applied": [],
                    "latest_date": latest_str,
                    "official_bhavcopy_latest_date": target_store.get_meta(
                        OFFICIAL_BHAVCOPY_META_KEY
                    ),
                    "bhavcopy_date": None,
                    "synced_dates": [],
                    "message": (
                        f"Official NSE Bhavcopy not available for "
                        f"{', '.join(d.isoformat() for d in stock_missing_days)} "
                        f"({last_nse_status}: {last_nse_detail or 'no rows'}; "
                        "yfinance fallback disabled)."
                    ),
                    "synced_at": synced_at,
                }

            if yfinance_missing_days or force:
                # 2. Resilient yfinance daily fallback when NSE CM Bhavcopy returns 0 equity rows
                logger.warning(
                    "Official NSE CM Bhavcopy returned 0 rows for %s; trying batched "
                    "yfinance fallback.",
                    [d.isoformat() for d in stock_missing_days],
                )
                yf_eq_df = _fetch_recent_equities_yfinance(
                    stock_infos=stock_infos,
                    existing_latest_by_sym=existing_by_sym,
                    max_date=effective_end_date,
                    current_now=current_now,
                    official_keys=official_equity_keys,
                    target_date=target_date,
                    force=force,
                    period="10d",
                    batch_size=50,
                    store=target_store,
                    detected_actions_out=pre_upsert_actions,
                )
                if not yf_eq_df.empty:
                    frames_to_upsert.append(yf_eq_df)
                    equity_source = "yfinance_fallback"

        # 3. Fetch official NSE indices (latest snapshot + multi-day history backfill).
        # Also refresh index EOD closes if equities just synced/upgraded via official NSE.
        equity_synced_end_day = effective_end_date in nse_bhav_dates or (
            equity_source == "yfinance_fallback"
            and is_eod_finalized_ist(effective_end_date, current_now)
            and effective_end_date in stock_missing_days
        )
        effective_index_days = list(index_missing_days)
        force_index_refresh = False
        if equity_synced_end_day and effective_end_date not in effective_index_days:
            effective_index_days.append(effective_end_date)
            force_index_refresh = True
        for upg_day in sorted(upgrade_dates):
            if upg_day in nse_bhav_dates:
                if upg_day not in effective_index_days:
                    effective_index_days.append(upg_day)
                force_index_refresh = True

        idx_frames: list[pd.DataFrame] = []
        if effective_index_days:
            if len(effective_index_days) > 1 or (
                target_date is not None and target_date < current_today
            ):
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
                            max_date=effective_end_date,
                            target_date=target_date,
                            force=force or force_index_refresh,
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
                    max_date=effective_end_date,
                    target_date=target_date,
                    force=force or force_index_refresh,
                )
                if not filtered_latest.empty:
                    idx_frames.append(filtered_latest)
                    for row in filtered_latest.itertuples(index=False):
                        official_index_keys.add(
                            (str(row.symbol), pd.Timestamp(row.timestamp).date())
                        )

            if idx_frames:
                frames_to_upsert.append(pd.concat(idx_frames, ignore_index=True))

            # 4. Refresh SENSEX + any benchmark index still missing requested dates via yfinance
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
                    max_date=effective_end_date,
                    current_now=current_now,
                    official_keys=official_index_keys,
                    target_date=target_date,
                    force=force or force_index_refresh,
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
                "adjusted_symbols": 0,
                "corporate_actions_applied": [],
                "latest_date": latest_str,
                "official_bhavcopy_latest_date": target_store.get_meta(
                    OFFICIAL_BHAVCOPY_META_KEY
                ),
                "bhavcopy_date": None,
                "synced_dates": [],
                "message": (
                    "No new trading session data published "
                    "(market holiday, pre-close, or already current)."
                ),
                "synced_at": synced_at,
            }

        combined = pd.concat(frames_to_upsert, ignore_index=True)
        # Deduplicate keeping first so official NSE rows take precedence over any fallback row
        combined["timestamp"] = pd.to_datetime(combined["timestamp"]).dt.normalize()
        combined = combined.drop_duplicates(subset=["symbol", "timestamp"], keep="first")

        synced_dates = sorted({pd.Timestamp(ts).date() for ts in combined["timestamp"]})

        applied_ca_records: list[dict[str, Any]] = []
        adjusted_syms_set: set[str] = set()

        # Apply yfinance_overlap actions BEFORE upsert_daily_bars so that `force=True` on
        # yfinance_fallback (which overwrites the last 10d with already-adjusted Yahoo bars)
        # adjusts full stored history (< ex_date) first and never leaves a 10d-boundary cliff.
        if pre_upsert_actions:
            pre_ca_res = target_store.apply_corporate_actions(pre_upsert_actions)
            adjusted_syms_set.update(pre_ca_res.get("adjusted_symbols", []))
            for rec in pre_ca_res.get("applied", []):
                if (
                    rec.get("applied_1d")
                    or rec.get("applied_1h")
                    or rec.get("applied_fundamentals")
                ):
                    applied_ca_records.append(rec)

        result = target_store.upsert_daily_bars(combined, source="bhavcopy")

        if detected_actions:
            ca_res = target_store.apply_corporate_actions(detected_actions)
            adjusted_syms_set.update(ca_res.get("adjusted_symbols", []))
            for rec in ca_res.get("applied", []):
                if (
                    rec.get("applied_1d")
                    or rec.get("applied_1h")
                    or rec.get("applied_fundamentals")
                ):
                    applied_ca_records.append(rec)

        adjusted_syms = sorted(adjusted_syms_set)
        if applied_ca_records:
            logger.info(
                "Applied %d corporate action(s) across %d symbol(s): %s",
                len(applied_ca_records),
                len(adjusted_syms),
                ", ".join(
                    f"{r['symbol']}@{r['ex_date']}({r['action_type']} x{r['price_factor']:.4g})"
                    for r in applied_ca_records
                ),
            )

        bhav_date_str = max(nse_bhav_dates).isoformat() if nse_bhav_dates else None
        if equity_source == "nse_bhavcopy" and nse_bhav_dates:
            max_official_date = max(nse_bhav_dates)
            if official_latest is not None and official_latest > max_official_date:
                max_official_date = official_latest
            target_store.set_meta(OFFICIAL_BHAVCOPY_META_KEY, max_official_date.isoformat())
            resolved_source = "nse_bhavcopy"
            status = "ok"
            msg = (
                f"Synced official NSE Bhavcopy "
                f"({', '.join(d.isoformat() for d in sorted(nse_bhav_dates))}) "
                f"for {result['symbols_updated']} symbols ({result['rows_upserted']} bars)."
            )
        elif equity_source == "yfinance_fallback":
            if synced_dates:
                min_yf_date = min(synced_dates)
                if yf_fallback_since is None or min_yf_date < yf_fallback_since:
                    target_store.set_meta(
                        YFINANCE_FALLBACK_SINCE_META_KEY, min_yf_date.isoformat()
                    )
            resolved_source = "yfinance_fallback"
            status = "ok"
            msg = (
                f"Synced EOD bars via yfinance fallback "
                f"({', '.join(d.isoformat() for d in synced_dates)}) "
                f"for {result['symbols_updated']} symbols ({result['rows_upserted']} bars)."
            )
        else:
            resolved_source = "indices_only"
            status = "partial"
            msg = (
                f"Refreshed {result['symbols_updated']} index symbols; "
                "no new equity Bhavcopy rows were available."
            )

        if applied_ca_records:
            msg = f"{msg} Adjusted {len(applied_ca_records)} corporate action(s)."

        return {
            "status": status,
            "source": resolved_source,
            "already_up_to_date": False,
            "updated_symbols": int(result["symbols_updated"]),
            "rows_upserted": int(result["rows_upserted"]),
            "adjusted_symbols": len(adjusted_syms),
            "corporate_actions_applied": applied_ca_records,
            "latest_date": result["latest_date"],
            "official_bhavcopy_latest_date": target_store.get_meta(OFFICIAL_BHAVCOPY_META_KEY),
            "bhavcopy_date": bhav_date_str,
            "synced_dates": [d.isoformat() for d in synced_dates],
            "message": msg,
            "synced_at": result["synced_at"],
        }
    finally:
        if owns_fetcher and hasattr(active_fetcher, "close"):
            active_fetcher.close()


def sync_recent_hourly(
    store: MarketDataStore | None = None,
    period: str = "5d",
    batch_size: int = 50,
    pause_seconds: float = 0.2,
    max_bars_per_symbol: int = MAX_HOURLY_BARS_PER_SYMBOL,
    *,
    skip_during_market_hours: bool = False,
    now: datetime | None = None,
) -> dict[str, Any]:
    """Non-fatal recent 1H bar refresh into `ohlcv_1h.parquet` (skips write if unchanged)."""
    t0 = time.perf_counter()
    if skip_during_market_hours and is_market_hours_ist(now):
        return {
            "status": "skipped_market_hours",
            "updated_symbols": 0,
            "new_bars": 0,
            "adjusted_symbols": 0,
            "corporate_actions_applied": [],
            "elapsed_seconds": 0.0,
            "message": "Skipped 1H refresh during live NSE market hours (09:15-15:35 IST).",
        }

    target_store = store or get_store()

    try:
        import yfinance as yf
    except ImportError as exc:
        return {
            "status": "error",
            "updated_symbols": 0,
            "new_bars": 0,
            "adjusted_symbols": 0,
            "corporate_actions_applied": [],
            "elapsed_seconds": 0.0,
            "message": f"yfinance unavailable: {exc}",
        }

    universe = target_store.get_universe()
    pairs = [
        (item.symbol, item.yf_ticker or f"{item.symbol}.NS")
        for item in universe
    ]
    ticker_by_sym = dict(pairs)
    existing_hourly = dict(target_store.get_all_ohlcv("1H", min_bars=1))
    updated_symbols = 0
    total_new_bars = 0
    hourly_adjusted_syms: set[str] = set()
    hourly_applied_actions: list[dict[str, Any]] = []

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
                overlap_actions = detect_actions_from_yfinance_overlap(
                    symbol=sym,
                    yf_ticker=ticker_by_sym.get(sym, f"{sym}.NS"),
                    incoming_df=incoming,
                    stored_df=prev,
                    store=target_store,
                    is_hourly=True,
                )
                if overlap_actions:
                    ca_res = target_store.apply_corporate_actions(overlap_actions)
                    hourly_adjusted_syms.update(ca_res.get("adjusted_symbols", []))
                    for rec in ca_res.get("applied", []):
                        if (
                            rec.get("applied_1d")
                            or rec.get("applied_1h")
                            or rec.get("applied_fundamentals")
                        ):
                            hourly_applied_actions.append(rec)
                    refreshed_prev = target_store.get_ohlcv(sym, "1H", fetch_if_missing=False)
                    if not refreshed_prev.empty:
                        prev = refreshed_prev
                        existing_hourly[sym] = prev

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
    elif hourly_adjusted_syms:
        msg = (
            f"Adjusted 1H bars for {len(hourly_adjusted_syms)} symbol(s) after corporate actions "
            "(0 new bars)."
        )
    else:
        msg = "1H cache is already up to date (0 new bars)."

    return {
        "status": "ok",
        "updated_symbols": updated_symbols,
        "new_bars": total_new_bars,
        "adjusted_symbols": len(hourly_adjusted_syms),
        "corporate_actions_applied": hourly_applied_actions,
        "elapsed_seconds": round(time.perf_counter() - t0, 2),
        "message": msg,
    }
