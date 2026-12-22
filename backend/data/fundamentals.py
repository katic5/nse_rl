"""Fundamental data ingestion, unit normalization, daily price scaling, and CLI."""

from __future__ import annotations

import argparse
import concurrent.futures
import csv
import dataclasses
import io
import json
import logging
import math
import os
import random
import re
import time
from collections.abc import Callable, Mapping
from dataclasses import dataclass
from datetime import UTC, date, datetime, timedelta
from pathlib import Path
from typing import TYPE_CHECKING, Any, Literal
from urllib.parse import urlparse
from zoneinfo import ZoneInfo

if TYPE_CHECKING:
    from .storage import MarketDataStore

__all__ = [
    "DEFAULT_BATCH_SIZE",
    "DEFAULT_MAX_WORKERS",
    "DEFAULT_STALE_DAYS",
    "DEFAULT_STATEMENTS_STALE_DAYS",
    "DEFAULT_SUMMARY_MAX_CHARS",
    "FINANCIALS_LAST_SYNC_META_KEY",
    "FUNDAMENTALS_LAST_SYNC_META_KEY",
    "FUNDAMENTALS_SCHEMA_VERSION",
    "MAX_CONSECUTIVE_FAILURES",
    "PE_MAX_VALID",
    "PRICE_SCALE_MAX",
    "PRICE_SCALE_MIN",
    "FundamentalRecord",
    "FundamentalSource",
    "InstrumentType",
    "apply_price_adjustment",
    "build_metadata_only_record",
    "classify_instrument_type",
    "compute_yfinance_roce_pct",
    "normalize_yfinance_fundamentals",
    "sync_fundamentals",
    "trim_business_summary",
    "validate_website_url",
]

logger = logging.getLogger(__name__)

FUNDAMENTALS_SCHEMA_VERSION = 1
FUNDAMENTALS_LAST_SYNC_META_KEY = "fundamentals_last_sync"
FINANCIALS_LAST_SYNC_META_KEY = "financials_last_sync"
DEFAULT_SUMMARY_MAX_CHARS = 560
PRICE_SCALE_MIN = 0.65
PRICE_SCALE_MAX = 1.50
DEFAULT_STALE_DAYS = 6
DEFAULT_STATEMENTS_STALE_DAYS = 13
DEFAULT_MAX_WORKERS = 4
DEFAULT_BATCH_SIZE = 25
MAX_CONSECUTIVE_FAILURES = 10
PE_MAX_VALID = 5000.0
PB_MAX_VALID = 500.0

_RETRY_BACKOFF_SECONDS: tuple[float, ...] = (15.0, 45.0, 90.0)
_MAX_RETRIES_PER_SYMBOL = 2
_BATCH_PAUSE_MIN_SECONDS = 0.8
_BATCH_PAUSE_JITTER_SECONDS = 0.4

_IST = ZoneInfo("Asia/Kolkata")
_NSE_INDEX_CLOSE_URL_TEMPLATES: tuple[str, ...] = (
    "https://nsearchives.nseindia.com/content/indices/ind_close_all_{dmy}.csv",
    "https://archives.nseindia.com/content/indices/ind_close_all_{dmy}.csv",
)
_NSE_ARCHIVE_HEADERS: dict[str, str] = {
    "User-Agent": (
        "Mozilla/5.0 (Windows NT 10.0; Win64; x64) "
        "AppleWebKit/537.36 (KHTML, like Gecko) "
        "Chrome/131.0.0.0 Safari/537.36"
    ),
    "Accept": "text/csv,text/plain,*/*;q=0.8",
    "Accept-Language": "en-US,en;q=0.9",
    "Referer": "https://www.nseindia.com/",
}
_NSE_INDEX_CSV_NAME_MAP: dict[str, str] = {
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

_ABBREVIATION_SUFFIX_RE = re.compile(
    r"(?:\b(?:ltd|pvt|inc|co|corp|plc|llc|llp|mr|mrs|ms|dr|st|no|sr|jr|vs|rs)|"
    r"\b[a-z]\.[a-z])\.$",
    re.IGNORECASE,
)
_SENTENCE_END_RE = re.compile(r"[.!?](?=\s|$)")
_ETF_WORD_RE = re.compile(r"\betf\b", re.IGNORECASE)
_REIT_WORD_RE = re.compile(r"\breit\b", re.IGNORECASE)

InstrumentType = Literal["equity", "reit", "etf", "index"]
FundamentalSource = Literal[
    "yfinance", "yfinance_bo", "screener", "hybrid", "nse_index_archive", "metadata_only"
]

_VALID_INSTRUMENT_TYPES: set[str] = {"equity", "reit", "etf", "index"}
_VALID_SOURCES: set[str] = {
    "yfinance",
    "yfinance_bo",
    "screener",
    "hybrid",
    "nse_index_archive",
    "metadata_only",
}


def _utc_now_iso() -> str:
    return datetime.now(UTC).replace(microsecond=0).isoformat().replace("+00:00", "Z")


def _clean_finite_float(val: Any) -> float | None:
    if val is None or isinstance(val, bool):
        return None
    try:
        fval = float(val)
    except (TypeError, ValueError):
        return None
    if not math.isfinite(fval):
        return None
    return fval


def _clean_text(val: Any) -> str | None:
    if val is None:
        return None
    cleaned = re.sub(r"\s+", " ", str(val)).strip()
    return cleaned or None


def _get_field(obj: Any, key: str, default: Any = None) -> Any:
    if isinstance(obj, Mapping):
        return obj.get(key, default)
    return getattr(obj, key, default)


def _normalize_instrument_type_literal(val: Any) -> InstrumentType:
    cleaned = str(val or "").strip().lower()
    if cleaned in _VALID_INSTRUMENT_TYPES:
        return cleaned  # type: ignore[return-value]
    return "equity"


def _normalize_source_literal(val: Any) -> FundamentalSource:
    cleaned = str(val or "").strip().lower()
    if cleaned in _VALID_SOURCES:
        return cleaned  # type: ignore[return-value]
    return "metadata_only"


@dataclass
class FundamentalRecord:
    """Normalized company overview and curated 12-metric fundamental snapshot."""

    symbol: str
    name: str
    instrument_type: InstrumentType = "equity"
    sector: str = "Other"
    industry: str | None = None
    summary: str | None = None
    headquarters: str | None = None
    website: str | None = None
    market_cap_cr: float | None = None
    pe_ratio: float | None = None
    pb_ratio: float | None = None
    roe_pct: float | None = None
    debt_to_equity: float | None = None
    dividend_yield_pct: float | None = None
    eps_ttm: float | None = None
    profit_margin_pct: float | None = None
    roce_pct: float | None = None
    operating_margin_pct: float | None = None
    book_value: float | None = None
    sales_cagr_3y_pct: float | None = None
    ref_price: float | None = None
    source: FundamentalSource = "metadata_only"
    updated_at: str | None = None
    price_adjusted_date: str | None = None

    def to_public_dict(self) -> dict[str, Any]:
        """Return API and static-JSON payload dict (omits internal ref_price)."""
        return {
            "symbol": self.symbol,
            "name": self.name,
            "instrument_type": self.instrument_type,
            "sector": self.sector,
            "industry": self.industry,
            "summary": self.summary,
            "headquarters": self.headquarters,
            "website": self.website,
            "market_cap_cr": self.market_cap_cr,
            "pe_ratio": self.pe_ratio,
            "pb_ratio": self.pb_ratio,
            "roe_pct": self.roe_pct,
            "debt_to_equity": self.debt_to_equity,
            "dividend_yield_pct": self.dividend_yield_pct,
            "eps_ttm": self.eps_ttm,
            "profit_margin_pct": self.profit_margin_pct,
            "roce_pct": self.roce_pct,
            "operating_margin_pct": self.operating_margin_pct,
            "book_value": self.book_value,
            "sales_cagr_3y_pct": self.sales_cagr_3y_pct,
            "source": self.source,
            "updated_at": self.updated_at,
            "price_adjusted_date": self.price_adjusted_date,
        }

    def to_db_row(self) -> dict[str, Any]:
        """Return parameter dict matching the SQLite `fundamentals` table schema."""
        return {
            "symbol": self.symbol,
            "instrument_type": self.instrument_type,
            "industry": self.industry,
            "summary": self.summary,
            "headquarters": self.headquarters,
            "website": self.website,
            "market_cap_cr": self.market_cap_cr,
            "pe_ratio": self.pe_ratio,
            "pb_ratio": self.pb_ratio,
            "roe_pct": self.roe_pct,
            "debt_to_equity": self.debt_to_equity,
            "dividend_yield_pct": self.dividend_yield_pct,
            "eps_ttm": self.eps_ttm,
            "profit_margin_pct": self.profit_margin_pct,
            "roce_pct": self.roce_pct,
            "operating_margin_pct": self.operating_margin_pct,
            "book_value": self.book_value,
            "sales_cagr_3y_pct": self.sales_cagr_3y_pct,
            "ref_price": self.ref_price,
            "source": self.source,
            "updated_at": self.updated_at or _utc_now_iso(),
        }

    def populated_metric_count(self) -> int:
        """Count how many of the 12 core fundamental metrics are populated."""
        metrics = (
            self.market_cap_cr,
            self.pe_ratio,
            self.pb_ratio,
            self.roe_pct,
            self.debt_to_equity,
            self.dividend_yield_pct,
            self.eps_ttm,
            self.profit_margin_pct,
            self.roce_pct,
            self.operating_margin_pct,
            self.book_value,
            self.sales_cagr_3y_pct,
        )
        return sum(1 for m in metrics if m is not None)

    def has_core_data(self) -> bool:
        """Return True when the record holds overview text or at least one metric."""
        return bool(self.summary) or self.populated_metric_count() > 0

    @classmethod
    def from_db_row(cls, symbol_row: Any, db_row: Mapping[str, Any]) -> FundamentalRecord:
        """Reconstruct a FundamentalRecord by joining `symbols` metadata with a DB row."""
        symbol = str(_get_field(symbol_row, "symbol") or db_row["symbol"]).strip().upper()
        name = str(_get_field(symbol_row, "name") or symbol)
        sector = str(_get_field(symbol_row, "sector") or "Other")
        fallback_industry = _clean_text(_get_field(symbol_row, "industry")) or sector
        asset_type = _get_field(symbol_row, "asset_type", "stock")
        isin = _get_field(symbol_row, "isin", "")

        def _row_get(col: str) -> Any:
            try:
                return db_row[col]
            except (KeyError, IndexError):
                return None

        raw_inst = _row_get("instrument_type")
        instrument_type = (
            _normalize_instrument_type_literal(raw_inst)
            if raw_inst
            else classify_instrument_type(asset_type, isin, sector, name)
        )

        industry = _clean_text(_row_get("industry")) or fallback_industry
        return cls(
            symbol=symbol,
            name=name,
            instrument_type=instrument_type,
            sector=sector,
            industry=industry,
            summary=_clean_text(_row_get("summary")),
            headquarters=_clean_text(_row_get("headquarters")),
            website=validate_website_url(_row_get("website")),
            market_cap_cr=_clean_finite_float(_row_get("market_cap_cr")),
            pe_ratio=_clean_finite_float(_row_get("pe_ratio")),
            pb_ratio=_clean_finite_float(_row_get("pb_ratio")),
            roe_pct=_clean_finite_float(_row_get("roe_pct")),
            debt_to_equity=_clean_finite_float(_row_get("debt_to_equity")),
            dividend_yield_pct=_clean_finite_float(_row_get("dividend_yield_pct")),
            eps_ttm=_clean_finite_float(_row_get("eps_ttm")),
            profit_margin_pct=_clean_finite_float(_row_get("profit_margin_pct")),
            roce_pct=_clean_finite_float(_row_get("roce_pct")),
            operating_margin_pct=_clean_finite_float(_row_get("operating_margin_pct")),
            book_value=_clean_finite_float(_row_get("book_value")),
            sales_cagr_3y_pct=_clean_finite_float(_row_get("sales_cagr_3y_pct")),
            ref_price=_clean_finite_float(_row_get("ref_price")),
            source=_normalize_source_literal(_row_get("source")),
            updated_at=_clean_text(_row_get("updated_at")),
            price_adjusted_date=None,
        )


def classify_instrument_type(
    asset_type: str | None,
    isin: str | None = "",
    sector: str | None = "",
    name: str | None = "",
) -> InstrumentType:
    """Classify a universe symbol as index, etf, reit, or equity."""
    if (asset_type or "").strip().lower() == "index":
        return "index"

    isin_up = (isin or "").strip().upper()
    sec_low = (sector or "").strip().lower()
    name_str = (name or "").strip()
    name_low = name_str.lower()

    if (
        isin_up.startswith("INF")
        or sec_low == "gold etf"
        or "etf" in sec_low.split()
        or bool(_ETF_WORD_RE.search(name_str))
        or "gold bees" in name_low
    ):
        return "etf"

    if (
        (len(isin_up) >= 9 and isin_up[7:9] == "25")
        or bool(_REIT_WORD_RE.search(name_str))
        or "real estate investment trust" in name_low
        or "real estate trust" in name_low
    ):
        return "reit"

    return "equity"


def trim_business_summary(
    text: str | None,
    max_chars: int = DEFAULT_SUMMARY_MAX_CHARS,
) -> str | None:
    """Trim company overview cleanly at sentence boundaries without mid-word cuts."""
    cleaned = _clean_text(text)
    if not cleaned:
        return None
    if max_chars <= 0:
        return None
    if len(cleaned) <= max_chars:
        return cleaned

    best_end = -1
    for match in _SENTENCE_END_RE.finditer(cleaned):
        end_pos = match.end()
        if end_pos > max_chars:
            break
        prefix = cleaned[:end_pos]
        if _ABBREVIATION_SUFFIX_RE.search(prefix):
            continue
        best_end = end_pos

    if best_end >= min(120, max_chars // 2):
        return cleaned[:best_end].rstrip()

    # Fallback when the opening sentence itself exceeds max_chars: cut at word boundary.
    limit = max(1, max_chars - 1)
    cut = cleaned[:limit]
    if limit < len(cleaned) and not cleaned[limit].isspace():
        last_space = cut.rfind(" ")
        if last_space > 0:
            cut = cut[:last_space]
    cut = cut.rstrip(" ,;:-")
    if not cut:
        cut = cleaned[:limit].rstrip()
    if cut.endswith((".", "!", "?", "…")):
        return cut
    return f"{cut}…"


def validate_website_url(url: str | None) -> str | None:
    """Accept only valid http:// or https:// website URLs."""
    cleaned = _clean_text(url)
    if not cleaned:
        return None
    if any(ch.isspace() for ch in cleaned):
        return None
    try:
        parsed = urlparse(cleaned)
    except ValueError:
        return None
    if parsed.scheme.lower() not in ("http", "https"):
        return None
    if not parsed.netloc or "." not in parsed.netloc:
        return None
    return cleaned


def build_metadata_only_record(
    symbol_row: Any,
    *,
    updated_at: str | None = None,
) -> FundamentalRecord:
    """Create a deterministic metadata-only FundamentalRecord for any universe symbol."""
    symbol = str(_get_field(symbol_row, "symbol", "")).strip().upper()
    name = str(_get_field(symbol_row, "name") or symbol)
    sector = str(_get_field(symbol_row, "sector") or "Other")
    industry = _clean_text(_get_field(symbol_row, "industry")) or sector
    asset_type = _get_field(symbol_row, "asset_type", "stock")
    isin = _get_field(symbol_row, "isin", "")
    instrument_type = classify_instrument_type(asset_type, isin, sector, name)

    return FundamentalRecord(
        symbol=symbol,
        name=name,
        instrument_type=instrument_type,
        sector=sector,
        industry=industry,
        summary=None,
        headquarters=None,
        website=None,
        market_cap_cr=None,
        pe_ratio=None,
        pb_ratio=None,
        roe_pct=None,
        debt_to_equity=None,
        dividend_yield_pct=None,
        eps_ttm=None,
        profit_margin_pct=None,
        roce_pct=None,
        operating_margin_pct=None,
        book_value=None,
        sales_cagr_3y_pct=None,
        ref_price=None,
        source="metadata_only",
        updated_at=updated_at,
        price_adjusted_date=None,
    )


def _extract_ref_price(info: Mapping[str, Any]) -> float | None:
    for key in (
        "currentPrice",
        "regularMarketPrice",
        "previousClose",
        "regularMarketPreviousClose",
    ):
        val = _clean_finite_float(info.get(key))
        if val is not None and val > 0.0:
            return round(val, 4)
    return None


def _extract_dividend_yield_pct(
    info: Mapping[str, Any],
    ref_price: float | None,
) -> float | None:
    raw_yield = _clean_finite_float(info.get("dividendYield"))
    raw_rate = _clean_finite_float(info.get("dividendRate"))
    derived_pct: float | None = None
    if raw_rate is not None and raw_rate >= 0.0 and ref_price is not None and ref_price > 0.0:
        cand = (raw_rate / ref_price) * 100.0
        if 0.0 <= cand <= 50.0:
            derived_pct = cand

    if raw_yield is not None and 0.0 <= raw_yield <= 50.0:
        # Guard against legacy decimal dividendYield if a 100x mismatch vs dividendRate/price occurs.
        if (
            raw_yield > 0.0
            and derived_pct is not None
            and derived_pct > 0.0
            and 0.005 <= (raw_yield / derived_pct) <= 0.02
        ):
            return round(raw_yield * 100.0, 2)
        return round(raw_yield, 2)

    if derived_pct is not None:
        return round(derived_pct, 2)

    trailing_yield = _clean_finite_float(info.get("trailingAnnualDividendYield"))
    if trailing_yield is not None and 0.0 <= trailing_yield <= 0.50:
        return round(trailing_yield * 100.0, 2)

    return None


def _format_headquarters(info: Mapping[str, Any]) -> str | None:
    city = _clean_text(info.get("city"))
    country = _clean_text(info.get("country"))
    if city and country:
        if city.lower() == country.lower():
            return city
        return f"{city}, {country}"
    return city or country


def compute_yfinance_roce_pct(
    income_stmt: Any,
    balance_sheet: Any,
) -> float | None:
    """Compute non-BFSI ROCE % = EBIT / (Total Assets - Current Liabilities) * 100."""
    if income_stmt is None or balance_sheet is None:
        return None
    if getattr(income_stmt, "empty", True) or getattr(balance_sheet, "empty", True):
        return None

    def _latest_row_val(df: Any, candidates: tuple[str, ...]) -> float | None:
        idx = getattr(df, "index", None)
        if idx is None:
            return None
        lookup = {str(label).strip().lower(): label for label in idx}
        for name in candidates:
            actual = lookup.get(name.lower())
            if actual is None:
                continue
            series = df.loc[actual]
            for val in series:
                cleaned = _clean_finite_float(val)
                if cleaned is not None:
                    return cleaned
        return None

    ebit = _latest_row_val(income_stmt, ("EBIT", "Operating Income"))
    total_assets = _latest_row_val(balance_sheet, ("Total Assets",))
    current_liabilities = _latest_row_val(
        balance_sheet, ("Current Liabilities", "Total Current Liabilities")
    )
    if ebit is None or total_assets is None or current_liabilities is None:
        return None
    capital_employed = total_assets - current_liabilities
    if capital_employed <= 0.0:
        return None
    roce = (ebit / capital_employed) * 100.0
    if not (-500.0 <= roce <= 500.0):
        return None
    return round(roce, 2)


def normalize_yfinance_fundamentals(
    symbol_row: Any,
    info: Mapping[str, Any] | None,
    *,
    source: FundamentalSource = "yfinance",
    updated_at: str | None = None,
    income_stmt: Any = None,
    balance_sheet: Any = None,
) -> FundamentalRecord:
    """Normalize a raw yfinance `Ticker.info` dict into an Indian-unit FundamentalRecord.

    Enforces verified `yfinance` unit rules and avoids USD-distorted ratios
    (`priceToSalesTrailing12Months`, `enterpriseToEbitda`, raw revenue/debt totals).
    """
    ts = updated_at or _utc_now_iso()
    base = build_metadata_only_record(symbol_row, updated_at=ts)

    if base.instrument_type in ("index", "etf") or not info:
        return base

    trading_ccy = (_clean_text(info.get("currency")) or "INR").upper()
    is_inr_trading = trading_ccy == "INR"
    ref_price = _extract_ref_price(info) if is_inr_trading else None

    market_cap_cr: float | None = None
    if is_inr_trading:
        raw_mcap = _clean_finite_float(info.get("marketCap"))
        if raw_mcap is not None and raw_mcap > 0.0:
            market_cap_cr = round(raw_mcap / 1e7, 1)

    raw_pe = _clean_finite_float(info.get("trailingPE"))
    pe_ratio = round(raw_pe, 2) if (raw_pe is not None and 0.0 < raw_pe <= PE_MAX_VALID) else None

    raw_pb = _clean_finite_float(info.get("priceToBook"))
    pb_ratio = round(raw_pb, 2) if (raw_pb is not None and 0.0 < raw_pb <= PB_MAX_VALID) else None

    raw_roe = _clean_finite_float(info.get("returnOnEquity"))
    roe_pct = round(raw_roe * 100.0, 2) if (raw_roe is not None and -5.0 <= raw_roe <= 5.0) else None

    raw_d2e = _clean_finite_float(info.get("debtToEquity"))
    debt_to_equity = (
        round(raw_d2e / 100.0, 2)
        if (raw_d2e is not None and 0.0 <= raw_d2e <= 10000.0)
        else None
    )

    dividend_yield_pct = _extract_dividend_yield_pct(info, ref_price)

    eps_ttm: float | None = None
    if is_inr_trading:
        raw_eps = _clean_finite_float(info.get("trailingEps"))
        if raw_eps is not None and abs(raw_eps) <= 1_000_000.0:
            eps_ttm = round(raw_eps, 2)

    raw_pm = _clean_finite_float(info.get("profitMargins"))
    profit_margin_pct = (
        round(raw_pm * 100.0, 2) if (raw_pm is not None and -5.0 <= raw_pm <= 5.0) else None
    )

    raw_om = _clean_finite_float(info.get("operatingMargins"))
    operating_margin_pct = (
        round(raw_om * 100.0, 2) if (raw_om is not None and -5.0 <= raw_om <= 5.0) else None
    )

    book_value: float | None = None
    if is_inr_trading:
        raw_bv = _clean_finite_float(info.get("bookValue"))
        if raw_bv is not None and abs(raw_bv) <= 1_000_000.0:
            book_value = round(raw_bv, 2)

    roce_pct: float | None = None
    raw_roce = _clean_finite_float(info.get("roce_pct"))
    if raw_roce is not None and -500.0 <= raw_roce <= 500.0:
        roce_pct = round(raw_roce, 2)
    else:
        roce_pct = compute_yfinance_roce_pct(income_stmt, balance_sheet)

    sales_cagr_3y_pct: float | None = None
    raw_cagr = _clean_finite_float(info.get("sales_cagr_3y_pct"))
    if raw_cagr is not None and -100.0 <= raw_cagr <= 1000.0:
        sales_cagr_3y_pct = round(raw_cagr, 2)
    else:
        raw_rg = _clean_finite_float(info.get("revenueGrowth"))
        if raw_rg is not None and -1.0 <= raw_rg <= 10.0:
            sales_cagr_3y_pct = round(raw_rg * 100.0, 2)

    industry = _clean_text(info.get("industry")) or base.industry
    summary = trim_business_summary(info.get("longBusinessSummary"), max_chars=DEFAULT_SUMMARY_MAX_CHARS)
    headquarters = _format_headquarters(info)
    website = validate_website_url(info.get("website"))

    record = FundamentalRecord(
        symbol=base.symbol,
        name=base.name,
        instrument_type=base.instrument_type,
        sector=base.sector,
        industry=industry,
        summary=summary,
        headquarters=headquarters,
        website=website,
        market_cap_cr=market_cap_cr,
        pe_ratio=pe_ratio,
        pb_ratio=pb_ratio,
        roe_pct=roe_pct,
        debt_to_equity=debt_to_equity,
        dividend_yield_pct=dividend_yield_pct,
        eps_ttm=eps_ttm,
        profit_margin_pct=profit_margin_pct,
        roce_pct=roce_pct,
        operating_margin_pct=operating_margin_pct,
        book_value=book_value,
        sales_cagr_3y_pct=sales_cagr_3y_pct,
        ref_price=ref_price,
        source=source,
        updated_at=ts,
        price_adjusted_date=None,
    )
    if not record.has_core_data():
        return base
    return record


def apply_price_adjustment(
    record: FundamentalRecord,
    last_close: float | None,
    latest_date: str | None,
) -> FundamentalRecord:
    """Scale price-sensitive ratios daily from Bhavcopy close within a split-safe guard."""
    if record.instrument_type in ("index", "etf"):
        return dataclasses.replace(record, price_adjusted_date=None)

    ref_p = _clean_finite_float(record.ref_price)
    close_p = _clean_finite_float(last_close)
    if ref_p is None or close_p is None or ref_p <= 0.0 or close_p <= 0.0:
        return dataclasses.replace(record, price_adjusted_date=None)

    scale = close_p / ref_p
    if not (PRICE_SCALE_MIN <= scale <= PRICE_SCALE_MAX):
        return dataclasses.replace(record, price_adjusted_date=None)

    adj_mcap = round(record.market_cap_cr * scale, 1) if record.market_cap_cr is not None else None
    adj_pe = round(record.pe_ratio * scale, 2) if record.pe_ratio is not None else None
    if adj_pe is not None and (adj_pe <= 0.0 or adj_pe > PE_MAX_VALID):
        adj_pe = record.pe_ratio
    adj_pb = round(record.pb_ratio * scale, 2) if record.pb_ratio is not None else None
    adj_div = (
        round(record.dividend_yield_pct / scale, 2)
        if record.dividend_yield_pct is not None
        else None
    )
    adj_date = _clean_text(latest_date)

    return dataclasses.replace(
        record,
        market_cap_cr=adj_mcap,
        pe_ratio=adj_pe,
        pb_ratio=adj_pb,
        dividend_yield_pct=adj_div,
        price_adjusted_date=adj_date,
    )


def _is_sparse_yfinance_payload(
    record: FundamentalRecord,
    info: Mapping[str, Any] | None,
) -> bool:
    if not info:
        return True
    quote_type = (_clean_text(info.get("quoteType")) or "").upper()
    if quote_type and quote_type != "EQUITY":
        return True
    return record.summary is None and record.populated_metric_count() < 3


def _richness_score(record: FundamentalRecord, info: Mapping[str, Any] | None) -> int:
    score = record.populated_metric_count()
    if record.summary:
        score += 3
    if record.headquarters:
        score += 1
    if record.website:
        score += 1
    if info and (_clean_text(info.get("quoteType")) or "").upper() == "EQUITY":
        score += 2
    return score


def _is_rate_limit_error(exc: BaseException) -> bool:
    cls_name = type(exc).__name__.lower()
    if "ratelimit" in cls_name:
        return True
    msg = str(exc).lower()
    return "429" in msg or "too many requests" in msg or "rate limit" in msg


def _default_yfinance_info_fetcher(ticker: str) -> dict[str, Any] | None:
    import yfinance as yf

    info = yf.Ticker(ticker).info
    return dict(info) if isinstance(info, Mapping) else None


def _is_record_fresh(
    existing: FundamentalRecord | None,
    *,
    now_utc: datetime,
    stale_days: int,
    latest_action_date: date | None = None,
) -> bool:
    if existing is None:
        return False
    if existing.source not in ("yfinance", "yfinance_bo") or not existing.has_core_data():
        return False
    if not existing.updated_at:
        return False
    try:
        raw_ts = existing.updated_at.strip()
        if raw_ts.endswith("Z"):
            raw_ts = f"{raw_ts[:-1]}+00:00"
        updated_dt = datetime.fromisoformat(raw_ts)
        if updated_dt.tzinfo is None:
            updated_dt = updated_dt.replace(tzinfo=UTC)
    except ValueError:
        return False
    if latest_action_date is not None and updated_dt.astimezone(_IST).date() <= latest_action_date:
        return False
    return (now_utc - updated_dt) < timedelta(days=max(0, stale_days))


def _fetch_nse_index_valuations(
    timeout: float = 12.0,
    max_lookback_days: int = 7,
) -> tuple[dict[str, dict[str, float | None]], str | None]:
    """Best-effort 1-call download of NSE `ind_close_all` CSV for 10 NSE indices."""
    try:
        from curl_cffi import requests as http_client  # type: ignore[import-not-found]

        use_curl = True
    except ImportError:
        import requests as http_client  # type: ignore[no-redef]

        use_curl = False

    now_ist = datetime.now(_IST)
    cursor = now_ist.date()
    if (now_ist.hour, now_ist.minute) < (16, 30):
        cursor -= timedelta(days=1)

    checked = 0
    while checked < max_lookback_days:
        if cursor.weekday() >= 5:
            cursor -= timedelta(days=1)
            continue
        checked += 1
        dmy = cursor.strftime("%d%m%Y")
        for template in _NSE_INDEX_CLOSE_URL_TEMPLATES:
            url = template.format(dmy=dmy)
            try:
                if use_curl:
                    resp = http_client.get(
                        url,
                        headers=_NSE_ARCHIVE_HEADERS,
                        impersonate="chrome131",
                        timeout=timeout,
                    )
                else:
                    resp = http_client.get(
                        url,
                        headers=_NSE_ARCHIVE_HEADERS,
                        timeout=timeout,
                    )
                if getattr(resp, "status_code", 0) != 200:
                    continue
                content = getattr(resp, "content", b"")
                if not content:
                    continue
                parsed = _parse_nse_index_close_csv(content)
                if parsed:
                    return parsed, cursor.isoformat()
            except Exception as exc:
                logger.debug("NSE ind_close_all fetch skipped (%s): %s", url, exc)
                continue
        cursor -= timedelta(days=1)

    return {}, None


def _parse_nse_index_close_csv(raw_bytes: bytes) -> dict[str, dict[str, float | None]]:
    text = raw_bytes.decode("utf-8-sig", errors="replace")
    reader = csv.DictReader(io.StringIO(text))
    if not reader.fieldnames:
        return {}

    parsed: dict[str, dict[str, float | None]] = {}
    for row in reader:
        norm_row = {str(k).strip().lower(): (v or "").strip() for k, v in row.items() if k}
        idx_name = norm_row.get("index name", "").upper()
        canonical = _NSE_INDEX_CSV_NAME_MAP.get(idx_name)
        if not canonical:
            continue
        pe = _clean_finite_float(norm_row.get("p/e"))
        pb = _clean_finite_float(norm_row.get("p/b"))
        div_y = _clean_finite_float(norm_row.get("div yield"))
        parsed[canonical] = {
            "pe_ratio": round(pe, 2) if (pe is not None and 0.0 < pe <= PE_MAX_VALID) else None,
            "pb_ratio": round(pb, 2) if (pb is not None and 0.0 < pb <= PB_MAX_VALID) else None,
            "dividend_yield_pct": (
                round(div_y, 2) if (div_y is not None and 0.0 <= div_y <= 50.0) else None
            ),
        }
    return parsed


def _fetch_single_equity(
    symbol_row: Any,
    *,
    fetch_fn: Callable[[str], Mapping[str, Any] | None],
    updated_at: str,
) -> tuple[FundamentalRecord | None, bool]:
    """Fetch primary ticker (with 429 retry) and optional `.BO` fallback when sparse.

    Returns `(record_or_none, had_network_error)`.
    """
    sym = str(_get_field(symbol_row, "symbol", "")).strip().upper()
    primary_ticker = _clean_text(_get_field(symbol_row, "yf_ticker")) or f"{sym}.NS"
    primary_source: FundamentalSource = (
        "yfinance_bo" if primary_ticker.upper().endswith(".BO") else "yfinance"
    )

    def _call_with_retry(ticker: str) -> tuple[Mapping[str, Any] | None, bool]:
        for attempt in range(_MAX_RETRIES_PER_SYMBOL + 1):
            try:
                return fetch_fn(ticker), False
            except Exception as exc:
                if _is_rate_limit_error(exc) and attempt < _MAX_RETRIES_PER_SYMBOL:
                    delay = _RETRY_BACKOFF_SECONDS[min(attempt, len(_RETRY_BACKOFF_SECONDS) - 1)]
                    logger.warning(
                        "Rate limit on %s (%s), backoff %.1fs (attempt %d/%d).",
                        sym,
                        ticker,
                        delay,
                        attempt + 1,
                        _MAX_RETRIES_PER_SYMBOL,
                    )
                    if delay > 0:
                        time.sleep(delay)
                    continue
                logger.warning("Fundamentals fetch failed for %s (%s): %s", sym, ticker, exc)
                return None, True
        return None, True

    primary_info, primary_err = _call_with_retry(primary_ticker)
    primary_rec = (
        normalize_yfinance_fundamentals(
            symbol_row,
            primary_info,
            source=primary_source,
            updated_at=updated_at,
        )
        if primary_info
        else None
    )

    needs_bo_fallback = primary_ticker.upper().endswith(".NS") and (
        primary_rec is None or _is_sparse_yfinance_payload(primary_rec, primary_info)
    )
    if not needs_bo_fallback:
        return (primary_rec if (primary_rec and primary_rec.has_core_data()) else None), primary_err

    bo_ticker = f"{sym}.BO"
    bo_info, bo_err = _call_with_retry(bo_ticker)
    bo_rec = (
        normalize_yfinance_fundamentals(
            symbol_row,
            bo_info,
            source="yfinance_bo",
            updated_at=updated_at,
        )
        if bo_info
        else None
    )

    candidates: list[tuple[int, FundamentalRecord]] = []
    if primary_rec is not None and primary_rec.has_core_data():
        candidates.append((_richness_score(primary_rec, primary_info), primary_rec))
    if bo_rec is not None and bo_rec.has_core_data():
        candidates.append((_richness_score(bo_rec, bo_info), bo_rec))

    if not candidates:
        return None, (primary_err and bo_err)

    # Prefer higher richness; on ties, prefer primary_rec (first element).
    best = max(candidates, key=lambda pair: pair[0])[1]
    return best, False


def _load_existing_fundamentals(store: Any) -> dict[str, FundamentalRecord]:
    info_by_sym = {info.symbol: info for info in store.get_universe()}

    if hasattr(store, "get_stored_fundamentals"):
        raw_stored = store.get_stored_fundamentals()
        existing: dict[str, FundamentalRecord] = {}
        if isinstance(raw_stored, Mapping):
            for sym, row in raw_stored.items():
                norm_sym = str(sym).strip().upper()
                if isinstance(row, FundamentalRecord):
                    existing[norm_sym] = row
                elif isinstance(row, Mapping) and norm_sym in info_by_sym:
                    existing[norm_sym] = FundamentalRecord.from_db_row(info_by_sym[norm_sym], row)
        return existing

    if hasattr(store, "get_all_fundamentals"):
        try:
            raw = store.get_all_fundamentals(apply_daily_price_scale=False)
        except TypeError:
            raw = store.get_all_fundamentals()
        existing = {}
        if isinstance(raw, Mapping):
            for sym, val in raw.items():
                if isinstance(val, FundamentalRecord) and val.updated_at is not None:
                    existing[str(sym)] = val
        return existing

    # Fallback direct read if store does not expose fundamentals readers yet.
    meta_db = getattr(store, "meta_db_path", None)
    if meta_db is None or not Path(meta_db).is_file():
        return {}
    import sqlite3

    existing = {}
    conn = sqlite3.connect(meta_db)
    conn.row_factory = sqlite3.Row
    try:
        has_tbl = conn.execute(
            "SELECT 1 FROM sqlite_master WHERE type='table' AND name='fundamentals'"
        ).fetchone()
        if not has_tbl:
            return {}
        for row in conn.execute("SELECT * FROM fundamentals").fetchall():
            sym = str(row["symbol"]).strip().upper()
            if sym in info_by_sym:
                existing[sym] = FundamentalRecord.from_db_row(info_by_sym[sym], dict(row))
    finally:
        conn.close()
    return existing


def _persist_fundamentals(
    store: Any,
    records: list[FundamentalRecord],
    *,
    update_sync_meta: bool,
) -> int:
    if not records:
        return 0
    if hasattr(store, "save_fundamentals"):
        return int(store.save_fundamentals(records, update_sync_meta=update_sync_meta))

    # Defensive fallback if storage.save_fundamentals is unavailable.
    import sqlite3

    meta_db = getattr(store, "meta_db_path", None)
    if meta_db is None:
        raise RuntimeError("MarketDataStore does not expose save_fundamentals or meta_db_path.")
    with sqlite3.connect(meta_db) as conn:
        conn.executemany(
            """
            INSERT INTO fundamentals (
                symbol, instrument_type, industry, summary, headquarters, website,
                market_cap_cr, pe_ratio, pb_ratio, roe_pct, debt_to_equity,
                dividend_yield_pct, eps_ttm, profit_margin_pct,
                roce_pct, operating_margin_pct, book_value, sales_cagr_3y_pct,
                ref_price, source, updated_at
            )
            VALUES (
                :symbol, :instrument_type, :industry, :summary, :headquarters, :website,
                :market_cap_cr, :pe_ratio, :pb_ratio, :roe_pct, :debt_to_equity,
                :dividend_yield_pct, :eps_ttm, :profit_margin_pct,
                :roce_pct, :operating_margin_pct, :book_value, :sales_cagr_3y_pct,
                :ref_price, :source, :updated_at
            )
            ON CONFLICT(symbol) DO UPDATE SET
                instrument_type = excluded.instrument_type,
                industry = excluded.industry,
                summary = excluded.summary,
                headquarters = excluded.headquarters,
                website = excluded.website,
                market_cap_cr = excluded.market_cap_cr,
                pe_ratio = excluded.pe_ratio,
                pb_ratio = excluded.pb_ratio,
                roe_pct = excluded.roe_pct,
                debt_to_equity = excluded.debt_to_equity,
                dividend_yield_pct = excluded.dividend_yield_pct,
                eps_ttm = excluded.eps_ttm,
                profit_margin_pct = excluded.profit_margin_pct,
                roce_pct = excluded.roce_pct,
                operating_margin_pct = excluded.operating_margin_pct,
                book_value = excluded.book_value,
                sales_cagr_3y_pct = excluded.sales_cagr_3y_pct,
                ref_price = excluded.ref_price,
                source = excluded.source,
                updated_at = excluded.updated_at
            """,
            [rec.to_db_row() for rec in records],
        )
    if update_sync_meta and hasattr(store, "set_meta"):
        store.set_meta(FUNDAMENTALS_LAST_SYNC_META_KEY, _utc_now_iso())
    if hasattr(store, "reload"):
        store.reload()
    return len(records)


def _merge_preserved_screener_metrics(
    rec: FundamentalRecord,
    existing: FundamentalRecord | None,
    *,
    has_statements: bool,
    is_bank_statement: bool,
    had_post_update_ca: bool,
) -> FundamentalRecord:
    """Preserve Screener-derived ratios across alternating yfinance-only refreshes."""
    if existing is None:
        return rec

    merged_roce = rec.roce_pct if rec.roce_pct is not None else existing.roce_pct
    # Preserve Screener's authoritative 3Y Sales CAGR over yfinance's YoY revenueGrowth
    if has_statements and existing.sales_cagr_3y_pct is not None:
        merged_sales_cagr = existing.sales_cagr_3y_pct
    else:
        merged_sales_cagr = (
            rec.sales_cagr_3y_pct
            if rec.sales_cagr_3y_pct is not None
            else existing.sales_cagr_3y_pct
        )
    # Preserve Screener's P&L-aligned OPM % on non-banks; banks keep yfinance operatingMargins
    if has_statements and not is_bank_statement and existing.operating_margin_pct is not None:
        merged_opm = existing.operating_margin_pct
    else:
        merged_opm = (
            rec.operating_margin_pct
            if rec.operating_margin_pct is not None
            else existing.operating_margin_pct
        )
    # Book value is split-sensitive: do not keep stale pre-CA book value
    if rec.book_value is not None:
        merged_bv = rec.book_value
    elif not had_post_update_ca:
        merged_bv = existing.book_value
    else:
        merged_bv = None

    return dataclasses.replace(
        rec,
        roce_pct=merged_roce,
        operating_margin_pct=merged_opm,
        book_value=merged_bv,
        sales_cagr_3y_pct=merged_sales_cagr,
    )


def _statement_uses_bank_template(stmt_record: Mapping[str, Any] | None) -> bool:
    if not isinstance(stmt_record, Mapping):
        return False
    pl = stmt_record.get("profit_loss")
    if not isinstance(pl, Mapping):
        return False
    rows = pl.get("rows")
    if not isinstance(rows, list):
        return False
    for row in rows:
        if isinstance(row, Mapping):
            label = str(row.get("label") or "").strip().lower()
            if "financing profit" in label or "financing margin" in label:
                return True
    return False


def sync_fundamentals(
    store: MarketDataStore | None = None,
    *,
    symbols: list[str] | None = None,
    force: bool = False,
    stale_days: int = DEFAULT_STALE_DAYS,
    limit: int | None = None,
    max_workers: int = DEFAULT_MAX_WORKERS,
    batch_size: int = DEFAULT_BATCH_SIZE,
    fetch_index_archive: bool = True,
    fetcher: Callable[[str], Mapping[str, Any] | None] | None = None,
    include_statements: bool = False,
    statements_stale_days: int = DEFAULT_STATEMENTS_STALE_DAYS,
    statements_delay_seconds: float = 0.85,
) -> dict[str, Any]:
    """Sync fundamental profiles and ratios into SQLite with rate-limit safety."""
    from .storage import get_store, normalize_symbol

    t0 = time.perf_counter()
    target_store = store if store is not None else get_store()
    universe = target_store.get_universe()
    universe_by_sym = {info.symbol: info for info in universe}

    if symbols:
        target_infos = []
        seen: set[str] = set()
        for raw in symbols:
            cleaned = str(raw).strip()
            if not cleaned:
                continue
            canonical = normalize_symbol(cleaned)
            info = universe_by_sym.get(canonical)
            if info is None:
                logger.warning("Requested symbol %r (%s) not found in universe.", raw, canonical)
                continue
            if canonical not in seen:
                seen.add(canonical)
                target_infos.append(info)
    else:
        target_infos = list(universe)

    existing_map = _load_existing_fundamentals(target_store)
    existing_statements_map: dict[str, Any] = {}
    if hasattr(target_store, "get_all_financial_statements"):
        try:
            existing_statements_map = dict(target_store.get_all_financial_statements())
        except (OSError, RuntimeError, ValueError, KeyError):
            existing_statements_map = {}
    now_utc = datetime.now(UTC)
    now_iso = _utc_now_iso()

    index_targets = []
    etf_targets = []
    equity_targets = []
    for info in target_infos:
        inst_type = classify_instrument_type(info.asset_type, info.isin, info.sector, info.name)
        if inst_type == "index":
            index_targets.append(info)
        elif inst_type == "etf":
            etf_targets.append(info)
        else:
            equity_targets.append(info)

    records_to_save: list[FundamentalRecord] = []
    nse_index_archive_count = 0
    metadata_only_count = 0
    yfinance_primary_count = 0
    yfinance_bo_fallback_count = 0
    skipped_fresh_count = 0
    preserved_existing_count = 0
    failed_symbols: list[str] = []
    aborted_early = False

    # 1. Indices: optional best-effort 1-call NSE ind_close_all CSV; silent fallback to metadata_only.
    index_valuations: dict[str, dict[str, float | None]] = {}
    if index_targets and fetch_index_archive and fetcher is None:
        index_valuations, _ = _fetch_nse_index_valuations()

    for info in index_targets:
        existing = existing_map.get(info.symbol)
        vals = index_valuations.get(info.symbol)
        if vals and any(v is not None for v in vals.values()):
            base = build_metadata_only_record(info, updated_at=now_iso)
            rec = dataclasses.replace(
                base,
                pe_ratio=vals["pe_ratio"],
                pb_ratio=vals["pb_ratio"],
                dividend_yield_pct=vals["dividend_yield_pct"],
                source="nse_index_archive",
            )
            records_to_save.append(rec)
            nse_index_archive_count += 1
        elif existing is not None and existing.source == "nse_index_archive" and not force:
            preserved_existing_count += 1
        elif existing is None or existing.updated_at is None or force:
            records_to_save.append(build_metadata_only_record(info, updated_at=now_iso))
            metadata_only_count += 1

    # 2. ETFs: skip Yahoo network loop; store deterministic metadata_only record.
    for info in etf_targets:
        existing = existing_map.get(info.symbol)
        if existing is None or existing.updated_at is None or force:
            records_to_save.append(build_metadata_only_record(info, updated_at=now_iso))
            metadata_only_count += 1

    # 3. Equities & REITs: filter fresh rows unless force=True.
    to_fetch = []
    get_latest_ca = getattr(target_store, "get_latest_corporate_action_date", None)
    for info in equity_targets:
        existing = existing_map.get(info.symbol)
        latest_ca_date = get_latest_ca(info.symbol) if callable(get_latest_ca) else None
        if not force and _is_record_fresh(
            existing,
            now_utc=now_utc,
            stale_days=stale_days,
            latest_action_date=latest_ca_date,
        ):
            skipped_fresh_count += 1
            continue
        to_fetch.append(info)

    if limit is not None and limit > 0:
        to_fetch = to_fetch[:limit]

    using_default_fetcher = fetcher is None
    fetch_fn = fetcher if fetcher is not None else _default_yfinance_info_fetcher

    # Warm up Yahoo session and crumb once before worker threads start.
    if to_fetch and using_default_fetcher:
        try:
            _default_yfinance_info_fetcher("INR=X")
        except Exception as exc:
            logger.debug("Yahoo session warmup skipped: %s", exc)

    effective_batch = max(1, int(batch_size))
    effective_workers = max(1, int(max_workers))
    consecutive_failures = 0

    for start in range(0, len(to_fetch), effective_batch):
        batch = to_fetch[start : start + effective_batch]
        worker_count = min(effective_workers, len(batch))

        batch_results: list[tuple[Any, FundamentalRecord | None, bool]] = []
        if worker_count <= 1:
            for info in batch:
                rec, had_err = _fetch_single_equity(info, fetch_fn=fetch_fn, updated_at=now_iso)
                batch_results.append((info, rec, had_err))
        else:
            with concurrent.futures.ThreadPoolExecutor(max_workers=worker_count) as executor:
                ordered_futures = [
                    (
                        info,
                        executor.submit(
                            _fetch_single_equity,
                            info,
                            fetch_fn=fetch_fn,
                            updated_at=now_iso,
                        ),
                    )
                    for info in batch
                ]
                for info, fut in ordered_futures:
                    try:
                        rec, had_err = fut.result()
                    except Exception as exc:
                        logger.warning("Worker exception for %s: %s", info.symbol, exc)
                        rec, had_err = None, True
                    batch_results.append((info, rec, had_err))

        for info, rec, _had_err in batch_results:
            if rec is not None and rec.has_core_data():
                consecutive_failures = 0
                existing = existing_map.get(info.symbol)
                latest_ca_date = get_latest_ca(info.symbol) if callable(get_latest_ca) else None
                had_post_ca = False
                if existing is not None and existing.updated_at and latest_ca_date is not None:
                    try:
                        raw_ts = existing.updated_at.strip()
                        if raw_ts.endswith("Z"):
                            raw_ts = f"{raw_ts[:-1]}+00:00"
                        ex_dt = datetime.fromisoformat(raw_ts)
                        if ex_dt.tzinfo is None:
                            ex_dt = ex_dt.replace(tzinfo=UTC)
                        had_post_ca = ex_dt.astimezone(_IST).date() <= latest_ca_date
                    except ValueError:
                        had_post_ca = False
                stmt_rec = existing_statements_map.get(info.symbol)
                rec = _merge_preserved_screener_metrics(
                    rec,
                    existing,
                    has_statements=stmt_rec is not None,
                    is_bank_statement=_statement_uses_bank_template(stmt_rec),
                    had_post_update_ca=had_post_ca,
                )
                records_to_save.append(rec)
                if rec.source == "yfinance_bo":
                    yfinance_bo_fallback_count += 1
                else:
                    yfinance_primary_count += 1
            else:
                consecutive_failures += 1
                failed_symbols.append(info.symbol)
                existing = existing_map.get(info.symbol)
                if (
                    existing is not None
                    and existing.source in ("yfinance", "yfinance_bo")
                    and existing.has_core_data()
                ):
                    # Preserve last good cached snapshot on transient Yahoo error.
                    preserved_existing_count += 1
                elif existing is None or existing.updated_at is None:
                    records_to_save.append(build_metadata_only_record(info, updated_at=now_iso))
                    metadata_only_count += 1

        if consecutive_failures >= MAX_CONSECUTIVE_FAILURES:
            aborted_early = True
            logger.warning(
                "Aborting fundamentals sync early after %d consecutive failures.",
                consecutive_failures,
            )
            break

        if using_default_fetcher and (start + effective_batch) < len(to_fetch):
            pause = _BATCH_PAUSE_MIN_SECONDS + random.uniform(0.0, _BATCH_PAUSE_JITTER_SECONDS)
            time.sleep(pause)

    updated_symbols = 0
    has_rich_updates = (
        yfinance_primary_count + yfinance_bo_fallback_count + nse_index_archive_count
    ) > 0
    if records_to_save:
        updated_symbols = _persist_fundamentals(
            target_store,
            records_to_save,
            update_sync_meta=has_rich_updates or force,
        )

    statements_summary: dict[str, Any] | None = None
    if include_statements:
        try:
            from .financials import sync_financial_statements

            stmt_symbols = [info.symbol for info in target_infos] if symbols else None
            if limit is not None and limit > 0 and stmt_symbols is None:
                stmt_symbols = [info.symbol for info in equity_targets[:limit]]
            statements_summary = sync_financial_statements(
                target_store,
                symbols=stmt_symbols,
                force=force,
                stale_days=statements_stale_days,
                delay_seconds=statements_delay_seconds,
                update_fundamentals_metrics=True,
            )
        except ImportError as exc:
            logger.warning("Financial statements sync skipped (module unavailable): %s", exc)
        except (OSError, RuntimeError, ValueError, KeyError) as exc:
            logger.warning("Financial statements sync failed (continuing): %s", exc)
            statements_summary = {
                "status": "error",
                "updated_count": 0,
                "failed_count": 0,
                "message": str(exc),
            }

    if hasattr(target_store, "get_fundamentals_last_sync"):
        last_sync = target_store.get_fundamentals_last_sync()
    elif hasattr(target_store, "get_meta"):
        last_sync = target_store.get_meta(FUNDAMENTALS_LAST_SYNC_META_KEY)
    else:
        last_sync = None
    elapsed = round(time.perf_counter() - t0, 2)

    stmts_updated = int((statements_summary or {}).get("updated_count", 0))
    if not to_fetch and not records_to_save and stmts_updated == 0:
        status = "skipped"
    elif (
        aborted_early
        or failed_symbols
        or (statements_summary or {}).get("status") in ("error", "aborted", "partial")
    ):
        status = "partial"
    else:
        status = "ok"

    return {
        "status": status,
        "elapsed_seconds": elapsed,
        "total_universe": len(universe),
        "targets_considered": len(target_infos),
        "equities_queued": len(to_fetch),
        "updated_symbols": updated_symbols,
        "yfinance_primary_count": yfinance_primary_count,
        "yfinance_bo_fallback_count": yfinance_bo_fallback_count,
        "nse_index_archive_count": nse_index_archive_count,
        "metadata_only_count": metadata_only_count,
        "skipped_fresh_count": skipped_fresh_count,
        "preserved_existing_count": preserved_existing_count,
        "failed_count": len(failed_symbols),
        "failed_symbols": failed_symbols,
        "aborted_early": aborted_early,
        "fundamentals_last_sync": last_sync,
        "statements_updated_count": stmts_updated,
        "statements_summary": statements_summary,
    }


def _write_summary_atomic(path: Path, payload: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(f"{path.name}.tmp")
    tmp.write_text(json.dumps(payload, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    os.replace(tmp, path)


def _parse_symbols_arg(raw: str | None) -> list[str] | None:
    if not raw:
        return None
    parts = [part.strip() for part in raw.split(",") if part.strip()]
    return parts or None


def main(argv: list[str] | None = None) -> None:
    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s [%(levelname)s] %(name)s: %(message)s",
    )
    parser = argparse.ArgumentParser(
        description="Sync NSE company overview and key fundamentals into SQLite.",
    )
    parser.add_argument(
        "--refresh",
        action="store_true",
        help="Run fundamentals refresh from Yahoo Finance (with .BO fallback).",
    )
    parser.add_argument(
        "--force",
        action="store_true",
        help="Re-fetch fundamentals even if cached rows are newer than --stale-days.",
    )
    parser.add_argument(
        "--stale-days",
        type=int,
        default=DEFAULT_STALE_DAYS,
        help=f"Skip cached equities refreshed within N days (default: {DEFAULT_STALE_DAYS}).",
    )
    parser.add_argument(
        "--limit",
        type=int,
        default=None,
        help="Optional cap on number of equities fetched in this run.",
    )
    parser.add_argument(
        "--symbols",
        default=None,
        help="Optional comma-separated list of symbols to refresh (for example RELIANCE,INFY).",
    )
    parser.add_argument(
        "--max-workers",
        type=int,
        default=DEFAULT_MAX_WORKERS,
        help=f"Worker threads per batch (default: {DEFAULT_MAX_WORKERS}).",
    )
    parser.add_argument(
        "--batch-size",
        type=int,
        default=DEFAULT_BATCH_SIZE,
        help=f"Batch size between pauses (default: {DEFAULT_BATCH_SIZE}).",
    )
    parser.add_argument(
        "--db-dir",
        default=None,
        help="Optional custom market DB directory (defaults to backend/db).",
    )
    parser.add_argument(
        "--no-index-archive",
        action="store_true",
        help="Skip optional 1-call NSE ind_close_all CSV valuation lookup for indices.",
    )
    parser.add_argument(
        "--statements-stale-days",
        type=int,
        default=DEFAULT_STATEMENTS_STALE_DAYS,
        help=(
            "Skip cached 5-year financial statements refreshed within N days "
            f"(default: {DEFAULT_STATEMENTS_STALE_DAYS})."
        ),
    )
    parser.add_argument(
        "--statements-delay",
        type=float,
        default=0.85,
        help="Polite sequential delay in seconds between Screener requests (default: 0.85).",
    )
    parser.add_argument(
        "--skip-statements",
        action="store_true",
        help="Skip syncing 5-year consolidated financial statements and Screener ratios.",
    )
    parser.add_argument(
        "--summary-json",
        default=None,
        help="Optional path to write a structured JSON sync summary.",
    )
    args = parser.parse_args(argv)

    from .storage import MarketDataStore, get_store

    store = MarketDataStore(db_dir=args.db_dir) if args.db_dir else get_store()

    if not args.refresh and not args.force and not args.symbols:
        existing = _load_existing_fundamentals(store)
        populated = sum(1 for r in existing.values() if r.has_core_data())
        stmt_count = (
            len(store.get_all_financial_statements())
            if hasattr(store, "get_all_financial_statements")
            else 0
        )
        summary: dict[str, Any] = {
            "status": "info",
            "total_universe": len(store.get_universe()),
            "cached_rows": len(existing),
            "populated_rows": populated,
            "financial_statements_rows": stmt_count,
            "fundamentals_last_sync": store.get_meta(FUNDAMENTALS_LAST_SYNC_META_KEY),
            "financials_last_sync": store.get_meta(FINANCIALS_LAST_SYNC_META_KEY),
        }
        if args.summary_json:
            _write_summary_atomic(Path(args.summary_json), summary)
        logger.info("Fundamentals status: %s (pass --refresh to sync).", summary)
        return

    summary = sync_fundamentals(
        store=store,
        symbols=_parse_symbols_arg(args.symbols),
        force=args.force,
        stale_days=args.stale_days,
        limit=args.limit,
        max_workers=args.max_workers,
        batch_size=args.batch_size,
        fetch_index_archive=not args.no_index_archive,
        include_statements=not args.skip_statements,
        statements_stale_days=args.statements_stale_days,
        statements_delay_seconds=args.statements_delay,
    )
    if args.summary_json:
        _write_summary_atomic(Path(args.summary_json), summary)

    logger.info(
        "Fundamentals sync finished (%s) in %.2fs | updated=%d | yf=%d | bo=%d | idx=%d | fresh=%d | preserved=%d | failed=%d | stmts=%d",
        summary["status"],
        summary["elapsed_seconds"],
        summary["updated_symbols"],
        summary["yfinance_primary_count"],
        summary["yfinance_bo_fallback_count"],
        summary["nse_index_archive_count"],
        summary["skipped_fresh_count"],
        summary["preserved_existing_count"],
        summary["failed_count"],
        summary["statements_updated_count"],
    )


if __name__ == "__main__":
    main()
