"""Consolidated 5-year financial statement ingestion (Screener.in primary + yfinance fallback)."""

from __future__ import annotations

import argparse
import json
import logging
import math
import os
import random
import re
import time
import urllib.parse
from collections import Counter
from collections.abc import Mapping
from dataclasses import dataclass
from datetime import UTC, date, datetime, timedelta
from pathlib import Path
from typing import TYPE_CHECKING, Any, Literal
from zoneinfo import ZoneInfo

from bs4 import BeautifulSoup, FeatureNotFound, Tag

if TYPE_CHECKING:
    from .storage import MarketDataStore

__all__ = [
    "DEFAULT_BATCH_SIZE",
    "DEFAULT_DELAY_SECONDS",
    "DEFAULT_STATEMENTS_STALE_DAYS",
    "FINANCIALS_LAST_SYNC_META_KEY",
    "FINANCIALS_SCHEMA_VERSION",
    "MAX_CONSECUTIVE_FAILURES",
    "FinancialStatementRow",
    "FinancialStatementTable",
    "FinancialStatementsRecord",
    "FinancialsSource",
    "RowEmphasis",
    "ScreenerRatios",
    "StatementBasis",
    "StatementFormat",
    "fetch_company_financials",
    "parse_screener_html",
    "sync_financial_statements",
]

logger = logging.getLogger(__name__)

FINANCIALS_SCHEMA_VERSION = 1
FINANCIALS_LAST_SYNC_META_KEY = "financials_last_sync"
DEFAULT_STATEMENTS_STALE_DAYS = 13
DEFAULT_DELAY_SECONDS = 0.85
DEFAULT_BATCH_SIZE = 25
MAX_CONSECUTIVE_FAILURES = 10

_IST = ZoneInfo("Asia/Kolkata")
_SCREENER_BASE_URL = "https://www.screener.in"
_SCREENER_HEADERS: dict[str, str] = {
    "User-Agent": (
        "Mozilla/5.0 (Macintosh; Intel Mac OS X 10_15_7) "
        "AppleWebKit/537.36 (KHTML, like Gecko) "
        "Chrome/131.0.0.0 Safari/537.36"
    ),
    "Accept": "text/html,application/xhtml+xml,application/xml;q=0.9,*/*;q=0.8",
    "Accept-Language": "en-US,en;q=0.9",
}
_RETRY_BACKOFF_SECONDS: tuple[float, ...] = (10.0, 30.0, 60.0)
_MAX_YEARS = 5
_YF_MIN_NON_NULL_ROWS = 10
_ETF_WORD_RE = re.compile(r"\betf\b", re.IGNORECASE)
_PERIOD_RE = re.compile(
    r"^(Jan|Feb|Mar|Apr|May|Jun|Jul|Aug|Sep|Oct|Nov|Dec)\s+(\d{4})(?:\s+(\d+m))?$",
    re.IGNORECASE,
)
_MONTH_TO_NUM: dict[str, int] = {
    "jan": 1,
    "feb": 2,
    "mar": 3,
    "apr": 4,
    "may": 5,
    "jun": 6,
    "jul": 7,
    "aug": 8,
    "sep": 9,
    "oct": 10,
    "nov": 11,
    "dec": 12,
}

StatementBasis = Literal["consolidated", "standalone"]
StatementFormat = Literal["cr", "pct", "eps", "ratio"]
RowEmphasis = Literal["normal", "subtotal", "total"]
FinancialsSource = Literal["screener", "yfinance", "none"]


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


def _round_value(val: float | None, fmt: StatementFormat) -> float | None:
    cleaned = _clean_finite_float(val)
    if cleaned is None:
        return None
    if fmt == "eps":
        return round(cleaned, 2)
    if fmt in ("pct", "ratio"):
        return round(cleaned, 2)
    # ₹ Cr figures: keep 2 decimals for small figures (< 10 Cr), 1 decimal otherwise
    if abs(cleaned) < 10.0:
        return round(cleaned, 2)
    return round(cleaned, 1)


@dataclass
class FinancialStatementRow:
    """Single canonical line item across fiscal periods."""

    key: str
    label: str
    values: list[float | None]
    format: StatementFormat = "cr"
    emphasis: RowEmphasis = "normal"

    def to_dict(self) -> dict[str, Any]:
        return {
            "key": self.key,
            "label": self.label,
            "values": list(self.values),
            "format": self.format,
            "emphasis": self.emphasis,
        }


@dataclass
class FinancialStatementTable:
    """Normalized multi-year table for one financial statement (P&L, BS, or CF)."""

    basis: StatementBasis
    unit: str
    years: list[str]
    rows: list[FinancialStatementRow]

    def has_data(self) -> bool:
        if not self.years or not self.rows:
            return False
        return any(val is not None for row in self.rows for val in row.values)

    def to_dict(self) -> dict[str, Any]:
        return {
            "basis": self.basis,
            "unit": self.unit,
            "years": list(self.years),
            "rows": [row.to_dict() for row in self.rows],
        }


@dataclass
class FinancialStatementsRecord:
    """Complete 3-statement fundamental record for a single NSE symbol."""

    symbol: str
    basis: StatementBasis = "consolidated"
    unit: str = "₹ Cr"
    profit_loss: FinancialStatementTable | None = None
    balance_sheet: FinancialStatementTable | None = None
    cash_flow: FinancialStatementTable | None = None
    source: FinancialsSource = "none"
    updated_at: str | None = None

    def has_any_statement(self) -> bool:
        return any(
            tbl is not None and tbl.has_data()
            for tbl in (self.profit_loss, self.balance_sheet, self.cash_flow)
        )

    def to_dict(self) -> dict[str, Any]:
        return {
            "symbol": self.symbol,
            "basis": self.basis,
            "unit": self.unit,
            "profit_loss": self.profit_loss.to_dict() if self.profit_loss else None,
            "balance_sheet": self.balance_sheet.to_dict() if self.balance_sheet else None,
            "cash_flow": self.cash_flow.to_dict() if self.cash_flow else None,
            "source": self.source,
            "updated_at": self.updated_at,
        }

    def to_db_row(self) -> dict[str, Any]:
        """Return parameter dict matching the SQLite `financial_statements` table schema."""
        return {
            "symbol": self.symbol,
            "basis": self.basis,
            "unit": self.unit,
            "profit_loss_json": (
                json.dumps(self.profit_loss.to_dict(), separators=(",", ":"), ensure_ascii=False)
                if self.profit_loss is not None
                else None
            ),
            "balance_sheet_json": (
                json.dumps(self.balance_sheet.to_dict(), separators=(",", ":"), ensure_ascii=False)
                if self.balance_sheet is not None
                else None
            ),
            "cash_flow_json": (
                json.dumps(self.cash_flow.to_dict(), separators=(",", ":"), ensure_ascii=False)
                if self.cash_flow is not None
                else None
            ),
            "source": self.source,
            "updated_at": self.updated_at or _utc_now_iso(),
        }


@dataclass
class ScreenerRatios:
    """High-signal snapshot ratios extracted alongside 5-year statements."""

    roce_pct: float | None = None
    operating_margin_pct: float | None = None
    book_value: float | None = None
    sales_cagr_3y_pct: float | None = None
    is_bank_template: bool = False

    def to_dict(self) -> dict[str, Any]:
        return {
            "roce_pct": self.roce_pct,
            "operating_margin_pct": self.operating_margin_pct,
            "book_value": self.book_value,
            "sales_cagr_3y_pct": self.sales_cagr_3y_pct,
            "is_bank_template": self.is_bank_template,
        }

    def to_metric_updates(self) -> dict[str, float | None]:
        """Return non-None snapshot ratio fields safe to merge into `fundamentals`."""
        updates: dict[str, float | None] = {}
        if self.roce_pct is not None:
            updates["roce_pct"] = self.roce_pct
        if self.operating_margin_pct is not None:
            updates["operating_margin_pct"] = self.operating_margin_pct
        if self.book_value is not None:
            updates["book_value"] = self.book_value
        if self.sales_cagr_3y_pct is not None:
            updates["sales_cagr_3y_pct"] = self.sales_cagr_3y_pct
        return updates


def _make_soup(html: str) -> BeautifulSoup:
    try:
        return BeautifulSoup(html, "lxml")
    except FeatureNotFound:
        return BeautifulSoup(html, "html.parser")


def _parse_screener_number(raw: str | None) -> float | None:
    if raw is None:
        return None
    text = str(raw).strip()
    if not text or text in ("-", "--", "—", "N/A", "%", "₹", "Cr.", "₹ Cr."):
        return None
    # Handle unicode minus signs
    text = text.replace("−", "-").replace(",", "")
    # Extract first numeric token (handles "+5%", "₹ 329", "63.0 %", "-14.6 %")
    match = re.search(r"[+-]?\d+(?:\.\d+)?", text)
    if not match:
        return None
    return _clean_finite_float(match.group(0))


def _normalize_row_label(raw: str) -> str:
    cleaned = re.sub(r"\s+", " ", raw).strip()
    # Screener appends '+' on expandable rows (e.g. 'Sales +', 'Borrowings +')
    cleaned = re.sub(r"\s*\+$", "", cleaned).strip()
    return cleaned.lower()


def _clean_period_header(raw: str) -> tuple[str, bool]:
    """Return normalized header string and whether it carried Screener's `(S)` tag."""
    collapsed = re.sub(r"\s+", " ", raw).strip()
    has_standalone_tag = bool(re.search(r"\(S\)", collapsed, re.IGNORECASE))
    cleaned = re.sub(r"\s*\(S\)\s*", " ", collapsed, flags=re.IGNORECASE)
    cleaned = re.sub(r"\s+", " ", cleaned).strip()
    return cleaned, has_standalone_tag


def _parse_period_parts(header: str) -> tuple[int, int, str | None] | None:
    """Parse 'Mar 2026' or 'Mar 2026 18m' into (year, month_num, span_suffix)."""
    match = _PERIOD_RE.match(header.strip())
    if not match:
        return None
    month_num = _MONTH_TO_NUM[match.group(1).lower()]
    year_num = int(match.group(2))
    span = match.group(3)
    return year_num, month_num, span


def _format_display_period(header: str) -> str:
    """Shorten 'Mar 2026' -> 'Mar 26', 'Mar 2026 18m' -> 'Mar 26 18m', keep 'TTM'."""
    stripped = header.strip()
    if stripped.upper() == "TTM":
        return "TTM"
    match = _PERIOD_RE.match(stripped)
    if not match:
        return stripped
    month = match.group(1).title()
    yy = match.group(2)[-2:]
    span = match.group(3)
    return f"{month} {yy} {span}" if span else f"{month} {yy}"


def _count_recent_consecutive_annual_cols(annual_headers: list[str]) -> int:
    """Count consecutive recent annual columns (allowing 15m/18m transitions <= 2 yrs)."""
    years: list[int] = []
    for hdr in annual_headers:
        parts = _parse_period_parts(hdr)
        if parts is not None:
            years.append(parts[0])
    if not years:
        return 0
    streak = 1
    for i in range(len(years) - 1, 0, -1):
        diff = years[i] - years[i - 1]
        if 0 <= diff <= 2:
            streak += 1
        else:
            break
    return streak


def _extract_screener_section_table(
    soup: BeautifulSoup, section_id: str
) -> tuple[list[str], list[bool], dict[str, list[float | None]], str]:
    """Extract raw headers, `(S)` tags, normalized row map, and subtitle text from a section."""
    sec = soup.select_one(f"section#{section_id}")
    if sec is None:
        return [], [], {}, ""
    sub_el = sec.select_one("p.sub")
    subtitle = re.sub(r"\s+", " ", sub_el.get_text(" ", strip=True)) if sub_el else ""
    tbl = sec.select_one("table.data-table")
    if tbl is None:
        return [], [], {}, subtitle

    raw_ths = [th.get_text(" ", strip=True) for th in tbl.select("thead th")]
    if len(raw_ths) <= 1:
        return [], [], {}, subtitle

    headers: list[str] = []
    standalone_flags: list[bool] = []
    for raw_th in raw_ths[1:]:
        cleaned, has_s = _clean_period_header(raw_th)
        headers.append(cleaned)
        standalone_flags.append(has_s)

    n_cols = len(headers)
    rows_map: dict[str, list[float | None]] = {}
    for tr in tbl.select("tbody tr"):
        tds = tr.select("td")
        if len(tds) < 2:
            continue
        raw_label = tds[0].get_text(" ", strip=True)
        norm_label = _normalize_row_label(raw_label)
        if not norm_label:
            continue
        vals: list[float | None] = []
        for idx in range(n_cols):
            cell_txt = tds[idx + 1].get_text(" ", strip=True) if idx + 1 < len(tds) else ""
            vals.append(_parse_screener_number(cell_txt))
        # Preserve first match if duplicate label appears
        if norm_label not in rows_map:
            rows_map[norm_label] = vals

    return headers, standalone_flags, rows_map, subtitle


def _extract_top_ratios(soup: BeautifulSoup) -> dict[str, float | None]:
    ratios: dict[str, float | None] = {}
    for li in soup.select("#top-ratios li"):
        name_el = li.select_one(".name")
        val_el = li.select_one(".value")
        if name_el is None or val_el is None:
            continue
        name = re.sub(r"\s+", " ", name_el.get_text(" ", strip=True)).lower()
        val_txt = re.sub(r"\s+", " ", val_el.get_text(" ", strip=True))
        ratios[name] = _parse_screener_number(val_txt)
    return ratios


def _extract_cagr_ranges(soup: BeautifulSoup) -> dict[str, dict[str, float | None]]:
    ranges: dict[str, dict[str, float | None]] = {}
    for rtbl in soup.select("#profit-loss table.ranges-table"):
        th = rtbl.select_one("th")
        if th is None:
            continue
        title = re.sub(r"\s+", " ", th.get_text(" ", strip=True)).lower()
        entry: dict[str, float | None] = {}
        for tr in rtbl.select("tr")[1:]:
            tds = tr.select("td")
            if len(tds) == 2:
                k = re.sub(r"\s+", " ", tds[0].get_text(" ", strip=True)).rstrip(":").lower()
                entry[k] = _parse_screener_number(tds[1].get_text(" ", strip=True))
        ranges[title] = entry
    return ranges


def _section_has_view_standalone(soup: BeautifulSoup) -> bool:
    for anchor in soup.select("section#profit-loss a, .sub a, .company-links a"):
        if isinstance(anchor, Tag) and "view standalone" in anchor.get_text(" ", strip=True).lower():
            return True
    return False


def _pick_row_values(
    rows_map: Mapping[str, list[float | None]],
    candidates: tuple[str, ...],
    col_indices: list[int],
    fmt: StatementFormat,
) -> list[float | None]:
    for cand in candidates:
        series = rows_map.get(cand)
        if series is not None:
            return [
                _round_value(series[i], fmt) if i < len(series) else None
                for i in col_indices
            ]
    return [None for _ in col_indices]


def _sum_row_values(
    rows_map: Mapping[str, list[float | None]],
    parts: tuple[tuple[str, ...], ...],
    col_indices: list[int],
    fmt: StatementFormat = "cr",
) -> list[float | None]:
    extracted = [_pick_row_values(rows_map, cand, col_indices, fmt) for cand in parts]
    result: list[float | None] = []
    for idx in range(len(col_indices)):
        vals = [series[idx] for series in extracted if series[idx] is not None]
        if not vals:
            result.append(None)
        else:
            result.append(_round_value(sum(vals), fmt))
    return result


def _compute_3y_cagr_from_series(values: list[float | None]) -> float | None:
    """Compute 3-year CAGR % from an annual chronological revenue list (excluding TTM)."""
    if len(values) < 4:
        return None
    latest = values[-1]
    three_yr_ago = values[-4]
    if latest is None or three_yr_ago is None or latest <= 0 or three_yr_ago <= 0:
        return None
    try:
        cagr = ((latest / three_yr_ago) ** (1.0 / 3.0) - 1.0) * 100.0
    except (ZeroDivisionError, ValueError, OverflowError):
        return None
    if not math.isfinite(cagr) or cagr < -99.0 or cagr > 1000.0:
        return None
    return round(cagr, 1)


def _is_trailing_interim_bs_col(
    bs_headers: list[str],
    pl_annual_headers: list[str],
    cf_headers: list[str],
) -> bool:
    """Detect whether the rightmost Screener BS column is a half-year interim (e.g. Sep 26 / Jun 26)."""
    if len(bs_headers) < 2:
        return False
    last_hdr = bs_headers[-1]
    prev_hdr = bs_headers[-2]
    last_parts = _parse_period_parts(last_hdr)
    prev_parts = _parse_period_parts(prev_hdr)
    if last_parts is None or prev_parts is None:
        return False

    # Compare month-year pairs ignoring transitional suffixes ('Mar 2026 18m' -> (2026, 3))
    known_annual_ym: set[tuple[int, int]] = set()
    for hdr in pl_annual_headers + cf_headers:
        parts = _parse_period_parts(hdr)
        if parts is not None:
            known_annual_ym.add((parts[0], parts[1]))

    last_ym = (last_parts[0], last_parts[1])
    if last_ym in known_annual_ym:
        return False

    months_gap = (last_parts[0] - prev_parts[0]) * 12 + (last_parts[1] - prev_parts[1])
    if 3 <= months_gap <= 9:
        return True

    # Secondary check: recurring FY-end month across prior BS cols differs by ~6 months
    prior_months = [
        p[1]
        for hdr in bs_headers[:-1]
        if (p := _parse_period_parts(hdr)) is not None
    ]
    if len(prior_months) >= 2:
        mode_month, count = Counter(prior_months).most_common(1)[0]
        if count >= 2 and (last_parts[1] - mode_month) % 12 == 6 and months_gap <= 12:
            return True
    return False


def _filter_non_empty_indices(
    indices: list[int],
    rows_map: Mapping[str, list[float | None]],
    key_candidates: tuple[str, ...],
) -> list[int]:
    kept: list[int] = []
    for idx in indices:
        if any(
            idx < len(series) and series[idx] is not None
            for k in key_candidates
            if (series := rows_map.get(k)) is not None
        ):
            kept.append(idx)
    return kept


def parse_screener_html(
    html: str,
    symbol: str,
    *,
    default_basis: StatementBasis = "consolidated",
) -> tuple[FinancialStatementsRecord, ScreenerRatios, dict[str, Any]]:
    """Parse a Screener.in company HTML page into canonical 5Y statements and key ratios.

    Pure, deterministic function (no network I/O). Returns `(record, ratios, meta)` where
    `meta` carries diagnostic flags such as `needs_standalone_fallback`, `has_deposits`,
    and `recent_consecutive_years` so callers can cleanly fall back to standalone pages.
    """
    canonical_sym = str(symbol).strip().upper()
    soup = _make_soup(html)
    now_iso = _utc_now_iso()

    top_ratios = _extract_top_ratios(soup)
    cagr_ranges = _extract_cagr_ranges(soup)
    has_view_standalone = _section_has_view_standalone(soup)

    pl_headers, pl_s_flags, pl_map, pl_sub = _extract_screener_section_table(soup, "profit-loss")
    bs_headers, _bs_s_flags, bs_map, _bs_sub = _extract_screener_section_table(soup, "balance-sheet")
    cf_headers, _cf_s_flags, cf_map, _cf_sub = _extract_screener_section_table(soup, "cash-flow")

    is_bank_template = "financing profit" in pl_map or "financing margin %" in pl_map

    # Identify P&L annual vs TTM columns
    pl_annual_indices: list[int] = []
    pl_annual_headers: list[str] = []
    pl_annual_s_flags: list[bool] = []
    ttm_index: int | None = None
    for idx, hdr in enumerate(pl_headers):
        if hdr.upper() == "TTM":
            ttm_index = idx
        elif hdr:
            pl_annual_indices.append(idx)
            pl_annual_headers.append(hdr)
            pl_annual_s_flags.append(pl_s_flags[idx])

    pl_key_probe = (
        ("revenue", "financing profit", "net profit")
        if is_bank_template
        else ("sales", "operating profit", "net profit")
    )
    pl_annual_indices = _filter_non_empty_indices(pl_annual_indices, pl_map, pl_key_probe)
    pl_annual_headers = [pl_headers[i] for i in pl_annual_indices]
    pl_annual_s_flags = [pl_s_flags[i] for i in pl_annual_indices]

    recent_consecutive = _count_recent_consecutive_annual_cols(pl_annual_headers)
    latest_annual_year: int | None = None
    for hdr in reversed(pl_annual_headers):
        parts = _parse_period_parts(hdr)
        if parts is not None:
            latest_annual_year = parts[0]
            break
    current_year = datetime.now(UTC).year
    is_stale_consolidated = (
        default_basis == "consolidated"
        and latest_annual_year is not None
        and latest_annual_year <= current_year - 2
    )
    all_pl_standalone_tagged = bool(pl_annual_s_flags) and all(pl_annual_s_flags)
    roce_val = top_ratios.get("roce")
    bv_val = top_ratios.get("book value")

    # Determine actual basis of the parsed HTML
    actual_basis: StatementBasis
    if default_basis == "standalone":
        actual_basis = "standalone"
    elif (
        has_view_standalone
        or "consolidated" in pl_sub.lower()
    ) and not all_pl_standalone_tagged:
        actual_basis = "consolidated"
    else:
        actual_basis = "standalone"

    is_sparse_consolidated = (
        default_basis == "consolidated"
        and (len(pl_annual_indices) < _MAX_YEARS or recent_consecutive < 4)
    )
    is_standalone_stub_on_consolidated = (
        default_basis == "consolidated"
        and (
            not has_view_standalone
            or all_pl_standalone_tagged
            or (roce_val is None and bv_val is None and ttm_index is None)
        )
    )
    needs_standalone_fallback = (
        default_basis == "consolidated"
        and (
            is_standalone_stub_on_consolidated
            or is_sparse_consolidated
            or is_stale_consolidated
            or len(pl_annual_indices) == 0
        )
    )

    # Select last 5 completed FYs + optional non-empty TTM for Profit & Loss
    selected_pl_indices = pl_annual_indices[-_MAX_YEARS:]
    if ttm_index is not None:
        ttm_has_core = any(
            ttm_index < len(series) and series[ttm_index] is not None
            for k in pl_key_probe
            if (series := pl_map.get(k)) is not None
        )
        if ttm_has_core:
            selected_pl_indices = [*selected_pl_indices, ttm_index]

    pl_table: FinancialStatementTable | None = None
    if selected_pl_indices:
        pl_years = [_format_display_period(pl_headers[i]) for i in selected_pl_indices]
        if is_bank_template:
            pl_spec: list[tuple[str, str, tuple[str, ...], StatementFormat, RowEmphasis]] = [
                ("revenue", "Revenue", ("revenue", "sales"), "cr", "normal"),
                ("interest", "Interest", ("interest",), "cr", "normal"),
                ("expenses", "Expenses", ("expenses",), "cr", "normal"),
                (
                    "operating_profit",
                    "Financing Profit",
                    ("financing profit", "operating profit"),
                    "cr",
                    "subtotal",
                ),
                (
                    "opm_pct",
                    "Financing Margin %",
                    ("financing margin %", "opm %"),
                    "pct",
                    "normal",
                ),
                ("other_income", "Other Income", ("other income",), "cr", "normal"),
                ("pbt", "Profit Before Tax", ("profit before tax",), "cr", "normal"),
                ("net_profit", "Net Profit", ("net profit",), "cr", "total"),
                ("eps", "EPS (₹)", ("eps in rs",), "eps", "normal"),
            ]
        else:
            pl_spec = [
                ("revenue", "Sales", ("sales", "revenue"), "cr", "normal"),
                ("expenses", "Expenses", ("expenses",), "cr", "normal"),
                (
                    "operating_profit",
                    "Operating Profit",
                    ("operating profit",),
                    "cr",
                    "subtotal",
                ),
                ("opm_pct", "OPM %", ("opm %",), "pct", "normal"),
                ("other_income", "Other Income", ("other income",), "cr", "normal"),
                ("interest", "Interest", ("interest",), "cr", "normal"),
                ("pbt", "Profit Before Tax", ("profit before tax",), "cr", "normal"),
                ("net_profit", "Net Profit", ("net profit",), "cr", "total"),
                ("eps", "EPS (₹)", ("eps in rs",), "eps", "normal"),
            ]

        pl_rows: list[FinancialStatementRow] = []
        for key, label, cands, fmt, emph in pl_spec:
            vals = _pick_row_values(pl_map, cands, selected_pl_indices, fmt)
            if any(v is not None for v in vals):
                pl_rows.append(
                    FinancialStatementRow(
                        key=key,
                        label=label,
                        values=vals,
                        format=fmt,
                        emphasis=emph,
                    )
                )
        if pl_rows:
            pl_table = FinancialStatementTable(
                basis=actual_basis,
                unit="₹ Cr",
                years=pl_years,
                rows=pl_rows,
            )

    # Select Balance Sheet columns (last 5 completed annual FYs, dropping trailing H1 interim)
    bs_indices = [idx for idx, hdr in enumerate(bs_headers) if hdr]
    bs_indices = _filter_non_empty_indices(
        bs_indices, bs_map, ("total assets", "total liabilities", "equity capital", "reserves")
    )
    bs_clean_headers = [bs_headers[i] for i in bs_indices]
    if _is_trailing_interim_bs_col(bs_clean_headers, pl_annual_headers, cf_headers):
        bs_indices = bs_indices[:-1]
    selected_bs_indices = bs_indices[-_MAX_YEARS:]

    deposits_vals = _pick_row_values(bs_map, ("deposits",), selected_bs_indices, "cr")
    has_deposits = any(v is not None and abs(v) > 0 for v in deposits_vals)

    bs_table: FinancialStatementTable | None = None
    if selected_bs_indices:
        bs_years = [_format_display_period(bs_headers[i]) for i in selected_bs_indices]
        bs_rows: list[FinancialStatementRow] = []

        eq_res = _sum_row_values(
            bs_map, (("equity capital",), ("reserves",)), selected_bs_indices, "cr"
        )
        if any(v is not None for v in eq_res):
            bs_rows.append(
                FinancialStatementRow(
                    key="equity_reserves",
                    label="Equity & Reserves",
                    values=eq_res,
                    format="cr",
                    emphasis="normal",
                )
            )
        if has_deposits:
            bs_rows.append(
                FinancialStatementRow(
                    key="deposits",
                    label="Deposits",
                    values=deposits_vals,
                    format="cr",
                    emphasis="normal",
                )
            )
        for key, label, cands, emph in (
            ("borrowings", "Borrowings", ("borrowings", "borrowing"), "normal"),
            ("other_liabilities", "Other Liabilities", ("other liabilities",), "normal"),
            ("total_liabilities", "Total Liabilities", ("total liabilities",), "total"),
        ):
            vals = _pick_row_values(bs_map, cands, selected_bs_indices, "cr")
            if any(v is not None for v in vals):
                bs_rows.append(
                    FinancialStatementRow(
                        key=key, label=label, values=vals, format="cr", emphasis=emph
                    )
                )

        fixed_plus_cwip = _sum_row_values(
            bs_map, (("fixed assets",), ("cwip",)), selected_bs_indices, "cr"
        )
        if any(v is not None for v in fixed_plus_cwip):
            bs_rows.append(
                FinancialStatementRow(
                    key="fixed_assets",
                    label="Fixed Assets",
                    values=fixed_plus_cwip,
                    format="cr",
                    emphasis="normal",
                )
            )
        for key, label, cands, emph in (
            ("investments", "Investments", ("investments",), "normal"),
            ("other_assets", "Other Assets", ("other assets",), "normal"),
            ("total_assets", "Total Assets", ("total assets",), "total"),
        ):
            vals = _pick_row_values(bs_map, cands, selected_bs_indices, "cr")
            if any(v is not None for v in vals):
                bs_rows.append(
                    FinancialStatementRow(
                        key=key, label=label, values=vals, format="cr", emphasis=emph
                    )
                )

        if bs_rows:
            bs_table = FinancialStatementTable(
                basis=actual_basis,
                unit="₹ Cr",
                years=bs_years,
                rows=bs_rows,
            )

    # Select Cash Flow columns (last 5 completed annual FYs)
    cf_indices = [idx for idx, hdr in enumerate(cf_headers) if hdr]
    cf_indices = _filter_non_empty_indices(
        cf_indices,
        cf_map,
        (
            "cash from operating activity",
            "cash from investing activity",
            "cash from financing activity",
            "net cash flow",
            "free cash flow",
        ),
    )
    selected_cf_indices = cf_indices[-_MAX_YEARS:]

    cf_table: FinancialStatementTable | None = None
    if selected_cf_indices:
        cf_years = [_format_display_period(cf_headers[i]) for i in selected_cf_indices]
        cf_rows: list[FinancialStatementRow] = []
        for key, label, cands, emph in (
            ("cfo", "Operating Cash Flow", ("cash from operating activity",), "normal"),
            ("cfi", "Investing Cash Flow", ("cash from investing activity",), "normal"),
            ("cff", "Financing Cash Flow", ("cash from financing activity",), "normal"),
            ("net_cash_flow", "Net Cash Flow", ("net cash flow",), "subtotal"),
            ("free_cash_flow", "Free Cash Flow", ("free cash flow",), "total"),
        ):
            vals = _pick_row_values(cf_map, cands, selected_cf_indices, "cr")
            if any(v is not None for v in vals):
                cf_rows.append(
                    FinancialStatementRow(
                        key=key, label=label, values=vals, format="cr", emphasis=emph
                    )
                )
        if cf_rows:
            cf_table = FinancialStatementTable(
                basis=actual_basis,
                unit="₹ Cr",
                years=cf_years,
                rows=cf_rows,
            )

    # Extract high-signal ScreenerRatios
    opm_pct: float | None = None
    if pl_table is not None:
        opm_row = next((r for r in pl_table.rows if r.key == "opm_pct"), None)
        if opm_row is not None:
            for val in reversed(opm_row.values):
                if val is not None:
                    opm_pct = round(val, 1)
                    break

    # Banking fallback OPM if Financing Margin % is negative (fee/commission sits in Other Income)
    bank_adjusted_opm_pct: float | None = None
    if is_bank_template and selected_pl_indices:
        rev_series = _pick_row_values(pl_map, ("revenue", "sales"), selected_pl_indices, "cr")
        fp_series = _pick_row_values(
            pl_map, ("financing profit", "operating profit"), selected_pl_indices, "cr"
        )
        oi_series = _pick_row_values(pl_map, ("other income",), selected_pl_indices, "cr")
        for idx in range(len(selected_pl_indices) - 1, -1, -1):
            rev_v, fp_v, oi_v = rev_series[idx], fp_series[idx], oi_series[idx]
            if rev_v is not None and fp_v is not None and oi_v is not None:
                denom = rev_v + oi_v
                if denom > 0:
                    bank_adjusted_opm_pct = round(((fp_v + oi_v) / denom) * 100.0, 1)
                    break

    sales_cagr_3y = cagr_ranges.get("compounded sales growth", {}).get("3 years")
    if sales_cagr_3y is None and pl_annual_indices:
        rev_annual = _pick_row_values(
            pl_map,
            ("revenue", "sales") if is_bank_template else ("sales", "revenue"),
            pl_annual_indices,
            "cr",
        )
        sales_cagr_3y = _compute_3y_cagr_from_series(rev_annual)

    ratios = ScreenerRatios(
        roce_pct=round(roce_val, 2) if roce_val is not None else None,
        operating_margin_pct=opm_pct,
        book_value=round(bv_val, 2) if bv_val is not None else None,
        sales_cagr_3y_pct=round(sales_cagr_3y, 1) if sales_cagr_3y is not None else None,
        is_bank_template=is_bank_template,
    )

    has_any = any(
        t is not None and t.has_data() for t in (pl_table, bs_table, cf_table)
    )
    record = FinancialStatementsRecord(
        symbol=canonical_sym,
        basis=actual_basis,
        unit="₹ Cr",
        profit_loss=pl_table,
        balance_sheet=bs_table,
        cash_flow=cf_table,
        source="screener" if has_any else "none",
        updated_at=now_iso,
    )

    meta: dict[str, Any] = {
        "has_view_standalone": has_view_standalone,
        "all_pl_standalone_tagged": all_pl_standalone_tagged,
        "pl_annual_count": len(pl_annual_indices),
        "recent_consecutive_years": recent_consecutive,
        "latest_annual_year": latest_annual_year,
        "is_standalone_stub": is_standalone_stub_on_consolidated,
        "is_sparse_consolidated": is_sparse_consolidated,
        "is_stale_consolidated": is_stale_consolidated,
        "needs_standalone_fallback": needs_standalone_fallback,
        "has_deposits": has_deposits,
        "bank_adjusted_opm_pct": bank_adjusted_opm_pct,
    }
    return record, ratios, meta


def _create_screener_session() -> Any:
    try:
        from curl_cffi import requests as cffi_requests

        return cffi_requests.Session(impersonate="chrome131")
    except ImportError:
        import requests

        return requests.Session()


def _close_session_quietly(session: Any) -> None:
    if hasattr(session, "close"):
        try:
            session.close()
        except (OSError, RuntimeError) as exc:
            logger.debug("Ignoring session close error: %s", exc)


def _screener_get(
    session: Any,
    url: str,
    *,
    timeout: float = 20.0,
) -> tuple[int, str]:
    """Perform a Screener GET with exponential backoff on HTTP 429 or transient 5xx."""
    last_status = 0
    last_text = ""
    for attempt in range(len(_RETRY_BACKOFF_SECONDS) + 1):
        try:
            resp = session.get(
                url,
                headers=_SCREENER_HEADERS,
                timeout=timeout,
                allow_redirects=True,
            )
            last_status = int(resp.status_code)
            last_text = resp.text or ""
            if last_status in (200, 404):
                return last_status, last_text
            if (last_status == 429 or 500 <= last_status < 600) and attempt < len(
                _RETRY_BACKOFF_SECONDS
            ):
                wait = _RETRY_BACKOFF_SECONDS[attempt] + random.uniform(0.5, 2.5)
                logger.warning(
                    "Screener HTTP %d for %s (attempt %d/%d); backing off %.1fs",
                    last_status,
                    url,
                    attempt + 1,
                    len(_RETRY_BACKOFF_SECONDS) + 1,
                    wait,
                )
                time.sleep(wait)
                continue
            return last_status, last_text
        except Exception as exc:  # noqa: BLE001 — third-party curl_cffi/requests transport errors
            if attempt < len(_RETRY_BACKOFF_SECONDS):
                wait = _RETRY_BACKOFF_SECONDS[attempt] + random.uniform(0.5, 2.0)
                logger.warning(
                    "Screener request error for %s (%s); retrying in %.1fs",
                    url,
                    exc,
                    wait,
                )
                time.sleep(wait)
                continue
            logger.warning("Screener request failed permanently for %s: %s", url, exc)
            return 0, ""
    return last_status, last_text


def _search_screener_url(session: Any, symbol: str) -> str | None:
    """Resolve an alternate Screener company URL via Screener's autocomplete API on 404."""
    enc = urllib.parse.quote(symbol, safe="")
    status, text = _screener_get(session, f"{_SCREENER_BASE_URL}/api/company/search/?q={enc}")
    if status != 200 or not text:
        return None
    try:
        items = json.loads(text)
    except ValueError:
        return None
    if not isinstance(items, list) or not items:
        return None
    for item in items:
        if not isinstance(item, dict):
            continue
        url_path = str(item.get("url") or "").strip()
        if url_path.startswith("/company/"):
            return f"{_SCREENER_BASE_URL}{url_path}"
    return None


def _fetch_yfinance_info_fields(yf_ticker: str) -> dict[str, Any]:
    """Fetch lightweight yfinance Ticker.info dict (used for Bank OPM & BV fallback)."""
    try:
        import yfinance as yf

        info = yf.Ticker(yf_ticker).info
        return dict(info) if isinstance(info, Mapping) else {}
    except Exception as exc:  # noqa: BLE001 — yfinance raises varied HTTP/JSON errors
        logger.debug("yfinance info lookup failed for %s: %s", yf_ticker, exc)
        return {}


def _yf_df_clean_columns(df: Any) -> tuple[Any, list[Any]]:
    """Drop sparse Yahoo columns (< 10 non-null rows) and return oldest -> newest columns."""
    if df is None or getattr(df, "empty", True):
        return None, []
    valid_cols = [col for col in df.columns if int(df[col].notna().sum()) >= _YF_MIN_NON_NULL_ROWS]
    if not valid_cols:
        # Relax threshold slightly for very sparse tickers
        valid_cols = [col for col in df.columns if int(df[col].notna().sum()) >= 3]
    if not valid_cols:
        return None, []
    # Sort chronologically oldest -> newest
    valid_cols.sort(key=lambda c: str(c))
    return df[valid_cols], valid_cols[-_MAX_YEARS:]


def _yf_period_label(col: Any) -> str:
    if hasattr(col, "strftime"):
        return str(col.strftime("%b %y"))
    raw = str(col)[:10]
    try:
        dt = date.fromisoformat(raw)
        return dt.strftime("%b %y")
    except ValueError:
        return raw


def _yf_extract_row(
    df: Any,
    cols: list[Any],
    candidates: tuple[str, ...],
    *,
    scale: float = 1e-7,
    fmt: StatementFormat = "cr",
) -> list[float | None]:
    if df is None or not cols:
        return []
    index_set = set(df.index)
    for cand in candidates:
        if cand in index_set:
            vals: list[float | None] = []
            for col in cols:
                raw = df.loc[cand, col]
                fval = _clean_finite_float(raw)
                vals.append(_round_value(fval * scale, fmt) if fval is not None else None)
            if any(v is not None for v in vals):
                return vals
    return [None for _ in cols]


def _fetch_yfinance_financials(
    symbol: str, yf_ticker: str
) -> tuple[FinancialStatementsRecord, ScreenerRatios]:
    """Fallback 4-year financial statements and ratio extraction from yfinance."""
    canonical_sym = str(symbol).strip().upper()
    now_iso = _utc_now_iso()
    try:
        import yfinance as yf
    except ImportError as exc:
        logger.warning("yfinance import unavailable for fallback (%s): %s", canonical_sym, exc)
        return (
            FinancialStatementsRecord(symbol=canonical_sym, source="none", updated_at=now_iso),
            ScreenerRatios(),
        )

    tickers_to_try = [yf_ticker]
    if yf_ticker.endswith(".NS"):
        tickers_to_try.append(f"{yf_ticker[:-3]}.BO")

    info: dict[str, Any] = {}
    inc_df = bs_df = cf_df = None
    inc_cols: list[Any] = []
    bs_cols: list[Any] = []
    cf_cols: list[Any] = []

    for candidate_ticker in tickers_to_try:
        try:
            ticker = yf.Ticker(candidate_ticker)
            raw_info = ticker.info
            if isinstance(raw_info, Mapping) and raw_info:
                info = dict(raw_info)
            inc_df, inc_cols = _yf_df_clean_columns(ticker.income_stmt)
            bs_df, bs_cols = _yf_df_clean_columns(ticker.balance_sheet)
            cf_df, cf_cols = _yf_df_clean_columns(ticker.cashflow)
            if inc_cols or bs_cols or cf_cols:
                break
        except Exception as exc:  # noqa: BLE001 — yfinance raises varied HTTP/parsing errors
            logger.debug("yfinance statement fallback failed for %s: %s", candidate_ticker, exc)

    pl_table: FinancialStatementTable | None = None
    rev_vals: list[float | None] = []
    ebit_latest: float | None = None
    if inc_df is not None and inc_cols:
        years = [_yf_period_label(c) for c in inc_cols]
        rev_vals = _yf_extract_row(inc_df, inc_cols, ("Total Revenue", "Operating Revenue"))
        op_prof = _yf_extract_row(inc_df, inc_cols, ("EBITDA", "Normalized EBITDA", "Operating Income"))
        ebit_vals = _yf_extract_row(inc_df, inc_cols, ("EBIT", "Operating Income"))
        if ebit_vals:
            ebit_latest = next((v for v in reversed(ebit_vals) if v is not None), None)
        exp_vals: list[float | None] = [
            _round_value(r - o, "cr") if (r is not None and o is not None) else None
            for r, o in zip(rev_vals, op_prof, strict=False)
        ]
        opm_vals: list[float | None] = [
            round((o / r) * 100.0, 1) if (r is not None and o is not None and r > 0) else None
            for r, o in zip(rev_vals, op_prof, strict=False)
        ]
        other_inc = _yf_extract_row(
            inc_df, inc_cols, ("Other Income Expense", "Other Non Operating Income Expenses")
        )
        interest_vals = _yf_extract_row(
            inc_df, inc_cols, ("Interest Expense", "Interest Expense Non Operating")
        )
        pbt_vals = _yf_extract_row(inc_df, inc_cols, ("Pretax Income",))
        np_vals = _yf_extract_row(
            inc_df, inc_cols, ("Net Income", "Net Income Common Stockholders")
        )
        eps_vals = _yf_extract_row(
            inc_df, inc_cols, ("Diluted EPS", "Basic EPS"), scale=1.0, fmt="eps"
        )

        pl_rows: list[FinancialStatementRow] = []
        for key, label, vals, fmt, emph in (
            ("revenue", "Sales", rev_vals, "cr", "normal"),
            ("expenses", "Expenses", exp_vals, "cr", "normal"),
            ("operating_profit", "Operating Profit", op_prof, "cr", "subtotal"),
            ("opm_pct", "OPM %", opm_vals, "pct", "normal"),
            ("other_income", "Other Income", other_inc, "cr", "normal"),
            ("interest", "Interest", interest_vals, "cr", "normal"),
            ("pbt", "Profit Before Tax", pbt_vals, "cr", "normal"),
            ("net_profit", "Net Profit", np_vals, "cr", "total"),
            ("eps", "EPS (₹)", eps_vals, "eps", "normal"),
        ):
            if any(v is not None for v in vals):
                pl_rows.append(
                    FinancialStatementRow(
                        key=key, label=label, values=vals, format=fmt, emphasis=emph
                    )
                )
        if pl_rows:
            pl_table = FinancialStatementTable(
                basis="consolidated", unit="₹ Cr", years=years, rows=pl_rows
            )

    bs_table: FinancialStatementTable | None = None
    ta_latest: float | None = None
    cl_latest: float | None = None
    if bs_df is not None and bs_cols:
        years = [_yf_period_label(c) for c in bs_cols]
        eq_vals = _yf_extract_row(
            bs_df,
            bs_cols,
            ("Stockholders Equity", "Total Equity Gross Minority Interest", "Common Stock Equity"),
        )
        debt_vals = _yf_extract_row(bs_df, bs_cols, ("Total Debt",))
        ta_vals = _yf_extract_row(bs_df, bs_cols, ("Total Assets",))
        cl_vals = _yf_extract_row(bs_df, bs_cols, ("Current Liabilities", "Total Current Liabilities"))
        if ta_vals:
            ta_latest = next((v for v in reversed(ta_vals) if v is not None), None)
        if cl_vals:
            cl_latest = next((v for v in reversed(cl_vals) if v is not None), None)

        other_liab: list[float | None] = [
            _round_value(ta - eq - (d or 0.0), "cr")
            if (ta is not None and eq is not None)
            else None
            for ta, eq, d in zip(ta_vals, eq_vals, debt_vals, strict=False)
        ]
        fixed_vals = _yf_extract_row(bs_df, bs_cols, ("Net PPE", "Gross PPE"))
        inv_vals = _yf_extract_row(
            bs_df, bs_cols, ("Investments And Advances", "Long Term Equity Investment")
        )
        other_assets: list[float | None] = [
            _round_value(ta - (fa or 0.0) - (iv or 0.0), "cr") if ta is not None else None
            for ta, fa, iv in zip(ta_vals, fixed_vals, inv_vals, strict=False)
        ]

        bs_rows: list[FinancialStatementRow] = []
        for key, label, vals, emph in (
            ("equity_reserves", "Equity & Reserves", eq_vals, "normal"),
            ("borrowings", "Borrowings", debt_vals, "normal"),
            ("other_liabilities", "Other Liabilities", other_liab, "normal"),
            ("total_liabilities", "Total Liabilities", ta_vals, "total"),
            ("fixed_assets", "Fixed Assets", fixed_vals, "normal"),
            ("investments", "Investments", inv_vals, "normal"),
            ("other_assets", "Other Assets", other_assets, "normal"),
            ("total_assets", "Total Assets", ta_vals, "total"),
        ):
            if any(v is not None for v in vals):
                bs_rows.append(
                    FinancialStatementRow(
                        key=key, label=label, values=vals, format="cr", emphasis=emph
                    )
                )
        if bs_rows:
            bs_table = FinancialStatementTable(
                basis="consolidated", unit="₹ Cr", years=years, rows=bs_rows
            )

    cf_table: FinancialStatementTable | None = None
    if cf_df is not None and cf_cols:
        years = [_yf_period_label(c) for c in cf_cols]
        cfo_vals = _yf_extract_row(
            cf_df, cf_cols, ("Operating Cash Flow", "Cash Flow From Continuing Operating Activities")
        )
        cfi_vals = _yf_extract_row(
            cf_df, cf_cols, ("Investing Cash Flow", "Cash Flow From Continuing Investing Activities")
        )
        cff_vals = _yf_extract_row(
            cf_df, cf_cols, ("Financing Cash Flow", "Cash Flow From Continuing Financing Activities")
        )
        net_cf_vals = _yf_extract_row(cf_df, cf_cols, ("Changes In Cash",))
        fcf_vals = _yf_extract_row(cf_df, cf_cols, ("Free Cash Flow",))

        cf_rows: list[FinancialStatementRow] = []
        for key, label, vals, emph in (
            ("cfo", "Operating Cash Flow", cfo_vals, "normal"),
            ("cfi", "Investing Cash Flow", cfi_vals, "normal"),
            ("cff", "Financing Cash Flow", cff_vals, "normal"),
            ("net_cash_flow", "Net Cash Flow", net_cf_vals, "subtotal"),
            ("free_cash_flow", "Free Cash Flow", fcf_vals, "total"),
        ):
            if any(v is not None for v in vals):
                cf_rows.append(
                    FinancialStatementRow(
                        key=key, label=label, values=vals, format="cr", emphasis=emph
                    )
                )
        if cf_rows:
            cf_table = FinancialStatementTable(
                basis="consolidated", unit="₹ Cr", years=years, rows=cf_rows
            )

    roce_pct: float | None = None
    if ebit_latest is not None and ta_latest is not None and cl_latest is not None:
        cap_emp = ta_latest - cl_latest
        if cap_emp > 0:
            raw_roce = (ebit_latest / cap_emp) * 100.0
            if -200.0 <= raw_roce <= 500.0:
                roce_pct = round(raw_roce, 2)

    opm_raw = _clean_finite_float(info.get("operatingMargins"))
    opm_pct = round(opm_raw * 100.0, 1) if opm_raw is not None else None
    bv_raw = _clean_finite_float(info.get("bookValue"))
    book_value = round(bv_raw, 2) if bv_raw is not None else None
    sales_cagr_3y = _compute_3y_cagr_from_series(rev_vals)

    has_any = any(t is not None and t.has_data() for t in (pl_table, bs_table, cf_table))
    record = FinancialStatementsRecord(
        symbol=canonical_sym,
        basis="consolidated",
        unit="₹ Cr",
        profit_loss=pl_table,
        balance_sheet=bs_table,
        cash_flow=cf_table,
        source="yfinance" if has_any else "none",
        updated_at=now_iso,
    )
    ratios = ScreenerRatios(
        roce_pct=roce_pct,
        operating_margin_pct=opm_pct,
        book_value=book_value,
        sales_cagr_3y_pct=sales_cagr_3y,
        is_bank_template=False,
    )
    return record, ratios


def fetch_company_financials(
    symbol: str,
    yf_ticker: str | None = None,
    *,
    session: Any = None,
    allow_yfinance_fallback: bool = True,
) -> tuple[FinancialStatementsRecord, ScreenerRatios]:
    """Fetch 5-year consolidated (or standalone fallback) statements and key ratios for a stock.

    Uses Screener.in as the primary source (with standalone fallback for `(S)` standalone-only
    companies and sparse-consolidated firms like `ABB`), enriches Banking OPM via `yfinance`
    `operatingMargins` when Screener uses its negative bank-style `Financing Margin %`, and
    falls back to `yfinance` 4-year statements if Screener cannot serve the ticker.
    """
    canonical_sym = str(symbol).strip().upper()
    resolved_yf_ticker = (yf_ticker or f"{canonical_sym}.NS").strip()
    own_session = session is None
    sess = _create_screener_session() if own_session else session

    enc_sym = urllib.parse.quote(canonical_sym, safe="")
    cons_url = f"{_SCREENER_BASE_URL}/company/{enc_sym}/consolidated/"
    st_url = f"{_SCREENER_BASE_URL}/company/{enc_sym}/"

    record: FinancialStatementsRecord | None = None
    ratios: ScreenerRatios | None = None
    meta: dict[str, Any] = {}

    try:
        status_c, html_c = _screener_get(sess, cons_url)
        if status_c == 200 and html_c:
            rec_c, rat_c, meta_c = parse_screener_html(
                html_c, canonical_sym, default_basis="consolidated"
            )
            record, ratios, meta = rec_c, rat_c, meta_c

            if meta_c.get("needs_standalone_fallback"):
                time.sleep(0.4)
                status_s, html_s = _screener_get(sess, st_url)
                if status_s == 200 and html_s:
                    rec_s, rat_s, meta_s = parse_screener_html(
                        html_s, canonical_sym, default_basis="standalone"
                    )
                    # Choose standalone when consolidated was a (S) stub, empty, historically
                    # stale (company stopped filing consolidated e.g. COLPAL/TATAELXSI/RAILTEL),
                    # or clearly sparser than standalone (e.g. ABB's 12-year consolidated gap).
                    c_latest_yr = meta_c.get("latest_annual_year") or 0
                    s_latest_yr = meta_s.get("latest_annual_year") or 0
                    use_standalone = (
                        not rec_c.has_any_statement()
                        or bool(meta_c.get("is_standalone_stub"))
                        or (bool(meta_c.get("is_stale_consolidated")) and s_latest_yr > c_latest_yr)
                        or (
                            meta_s.get("recent_consecutive_years", 0)
                            > meta_c.get("recent_consecutive_years", 0)
                            and meta_s.get("pl_annual_count", 0) >= _MAX_YEARS
                        )
                    )
                    if use_standalone and rec_s.has_any_statement():
                        record, ratios, meta = rec_s, rat_s, meta_s
        elif status_c == 404:
            # Try standalone URL directly, then Screener search API
            time.sleep(0.35)
            status_s, html_s = _screener_get(sess, st_url)
            if status_s == 200 and html_s:
                record, ratios, meta = parse_screener_html(
                    html_s, canonical_sym, default_basis="standalone"
                )
            else:
                alt_url = _search_screener_url(sess, canonical_sym)
                if alt_url:
                    time.sleep(0.35)
                    alt_status, alt_html = _screener_get(sess, alt_url)
                    if alt_status == 200 and alt_html:
                        alt_basis: StatementBasis = (
                            "consolidated" if "/consolidated/" in alt_url else "standalone"
                        )
                        record, ratios, meta = parse_screener_html(
                            alt_html, canonical_sym, default_basis=alt_basis
                        )

        # Fallback to yfinance if Screener failed or returned empty statements
        if (record is None or not record.has_any_statement()) and allow_yfinance_fallback:
            logger.info("Falling back to yfinance statements for %s", canonical_sym)
            yf_rec, yf_rat = _fetch_yfinance_financials(canonical_sym, resolved_yf_ticker)
            if yf_rec.has_any_statement():
                return yf_rec, yf_rat
            if record is None:
                return yf_rec, yf_rat
            return record, ratios or yf_rat

        if record is None or ratios is None:
            return (
                FinancialStatementsRecord(
                    symbol=canonical_sym, source="none", updated_at=_utc_now_iso()
                ),
                ScreenerRatios(),
            )

        # Enrich Bank OPM (and blank Book Value) via yfinance so Banks don't show negative
        # Financing Margin % as OPM in the snapshot card.
        is_bank_needing_opm = ratios.is_bank_template and (
            bool(meta.get("has_deposits"))
            or (ratios.operating_margin_pct is not None and ratios.operating_margin_pct < 0.0)
        )
        needs_bv_fallback = ratios.book_value is None

        if is_bank_needing_opm or needs_bv_fallback:
            yf_info: dict[str, Any] = {}
            if allow_yfinance_fallback:
                yf_info = _fetch_yfinance_info_fields(resolved_yf_ticker)
                if not yf_info and resolved_yf_ticker.endswith(".NS"):
                    yf_info = _fetch_yfinance_info_fields(f"{resolved_yf_ticker[:-3]}.BO")

            if is_bank_needing_opm:
                yf_opm = _clean_finite_float(yf_info.get("operatingMargins"))
                if yf_opm is not None:
                    ratios.operating_margin_pct = round(yf_opm * 100.0, 1)
                elif meta.get("bank_adjusted_opm_pct") is not None:
                    ratios.operating_margin_pct = float(meta["bank_adjusted_opm_pct"])

            if needs_bv_fallback:
                yf_bv = _clean_finite_float(yf_info.get("bookValue"))
                if yf_bv is not None:
                    ratios.book_value = round(yf_bv, 2)

        return record, ratios
    finally:
        if own_session:
            _close_session_quietly(sess)


def _parse_iso_datetime(raw: str | None) -> datetime | None:
    if not raw:
        return None
    text = str(raw).strip()
    if text.endswith("Z"):
        text = text[:-1] + "+00:00"
    try:
        dt = datetime.fromisoformat(text)
    except ValueError:
        return None
    if dt.tzinfo is None:
        return dt.replace(tzinfo=UTC)
    return dt.astimezone(UTC)


def _get_field(obj: Any, key: str, default: Any = None) -> Any:
    if obj is None:
        return default
    if isinstance(obj, Mapping):
        return obj.get(key, default)
    return getattr(obj, key, default)


def _is_etf_instrument(
    symbol: str,
    name: str,
    existing_fundamental: Any,
) -> bool:
    if existing_fundamental is not None:
        itype = str(_get_field(existing_fundamental, "instrument_type") or "").strip().lower()
        if itype in ("etf", "index"):
            return True
    return bool(_ETF_WORD_RE.search(name) or symbol.upper().endswith("BEES"))


def _existing_statement_is_fresh(
    existing: Any,
    *,
    now_utc: datetime,
    stale_days: int,
    latest_action_date: date | None,
) -> bool:
    if not existing:
        return False
    source = str(_get_field(existing, "source") or "none").strip().lower()
    if source == "none":
        return False
    has_table = bool(
        _get_field(existing, "profit_loss")
        or _get_field(existing, "balance_sheet")
        or _get_field(existing, "cash_flow")
        or _get_field(existing, "profit_loss_json")
        or _get_field(existing, "balance_sheet_json")
        or _get_field(existing, "cash_flow_json")
    )
    if not has_table:
        return False
    updated_dt = _parse_iso_datetime(_get_field(existing, "updated_at"))
    if updated_dt is None:
        return False
    if latest_action_date is not None:
        updated_ist_date = updated_dt.astimezone(_IST).date()
        if updated_ist_date <= latest_action_date:
            return False
    return (now_utc - updated_dt) < timedelta(days=max(0, stale_days))


def _flush_checkpoint(
    store: MarketDataStore,
    pending_records: list[FinancialStatementsRecord],
    pending_metrics: dict[str, dict[str, float | None]],
    *,
    update_fundamentals_metrics: bool,
    last_sync_iso: str | None = None,
) -> int:
    """Persist buffered statements and ratio merges atomically into SQLite."""
    metrics_updated = 0
    if pending_records:
        store.save_financial_statements(pending_records, last_sync_iso=last_sync_iso)
        pending_records.clear()
    if update_fundamentals_metrics and pending_metrics:
        metrics_updated = int(store.update_fundamental_metrics(pending_metrics))
        pending_metrics.clear()
    return metrics_updated


def sync_financial_statements(
    store: MarketDataStore,
    *,
    symbols: list[str] | None = None,
    force: bool = False,
    stale_days: int = DEFAULT_STATEMENTS_STALE_DAYS,
    delay_seconds: float = DEFAULT_DELAY_SECONDS,
    update_fundamentals_metrics: bool = True,
    limit: int | None = None,
    batch_size: int = DEFAULT_BATCH_SIZE,
) -> dict[str, Any]:
    """Sync 5-year financial statements and Screener snapshot ratios into SQLite."""
    t0 = time.monotonic()
    now_utc = datetime.now(UTC)

    from .storage import normalize_symbol

    universe = store.get_universe()
    by_symbol = {
        normalize_symbol(str(_get_field(item, "symbol") or "")): item
        for item in universe
        if _get_field(item, "symbol")
    }

    if symbols:
        seen_requested: set[str] = set()
        target_infos: list[Any] = []
        for raw_sym in symbols:
            if not raw_sym or not str(raw_sym).strip():
                continue
            canonical = normalize_symbol(str(raw_sym))
            if canonical in seen_requested:
                continue
            seen_requested.add(canonical)
            if canonical in by_symbol:
                target_infos.append(by_symbol[canonical])
    else:
        target_infos = sorted(
            universe, key=lambda x: normalize_symbol(str(_get_field(x, "symbol") or ""))
        )

    existing_statements: dict[str, Any] = {}
    if hasattr(store, "get_all_financial_statements"):
        existing_statements = store.get_all_financial_statements()

    existing_fundamentals: dict[str, Any] = {}
    if hasattr(store, "get_all_fundamentals"):
        existing_fundamentals = store.get_all_fundamentals()

    to_fetch: list[Any] = []
    skipped_fresh = 0
    skipped_non_equity = 0

    for info in target_infos:
        sym = str(_get_field(info, "symbol") or "").strip().upper()
        if not sym:
            continue
        asset_type = str(_get_field(info, "asset_type") or "stock").strip().lower()
        name = str(_get_field(info, "name") or sym)
        if asset_type == "index" or _is_etf_instrument(sym, name, existing_fundamentals.get(sym)):
            skipped_non_equity += 1
            continue

        if not force:
            latest_action = (
                store.get_latest_corporate_action_date(sym)
                if hasattr(store, "get_latest_corporate_action_date")
                else None
            )
            if _existing_statement_is_fresh(
                existing_statements.get(sym),
                now_utc=now_utc,
                stale_days=stale_days,
                latest_action_date=latest_action,
            ):
                skipped_fresh += 1
                continue

        to_fetch.append(info)

    if limit is not None and limit >= 0:
        to_fetch = to_fetch[:limit]

    updated_count = 0
    failed_count = 0
    screener_count = 0
    yfinance_count = 0
    consolidated_count = 0
    standalone_count = 0
    metrics_updated_count = 0
    failed_symbols: list[str] = []
    aborted_early = False
    consecutive_failures = 0

    pending_records: list[FinancialStatementsRecord] = []
    pending_metrics: dict[str, dict[str, float | None]] = {}
    effective_batch = max(1, int(batch_size))

    session = _create_screener_session()
    try:
        total_queue = len(to_fetch)
        for idx, info in enumerate(to_fetch, start=1):
            sym = str(_get_field(info, "symbol") or "").strip().upper()
            yf_ticker = str(_get_field(info, "yf_ticker") or f"{sym}.NS").strip()

            try:
                rec, rat = fetch_company_financials(sym, yf_ticker, session=session)
            except Exception as exc:  # noqa: BLE001 — isolate per-symbol errors so batch continues
                logger.warning("Unexpected error fetching financials for %s: %s", sym, exc)
                rec = FinancialStatementsRecord(symbol=sym, source="none", updated_at=_utc_now_iso())
                rat = ScreenerRatios()

            if rec.has_any_statement():
                consecutive_failures = 0
                pending_records.append(rec)
                updated_count += 1
                if rec.source == "screener":
                    screener_count += 1
                elif rec.source == "yfinance":
                    yfinance_count += 1
                if rec.basis == "consolidated":
                    consolidated_count += 1
                else:
                    standalone_count += 1

                metric_updates = rat.to_metric_updates()
                if metric_updates:
                    pending_metrics[sym] = metric_updates
            else:
                # Preserve any prior good row in SQLite; only record failure
                failed_count += 1
                failed_symbols.append(sym)
                consecutive_failures += 1
                logger.warning(
                    "No financial statements available for %s (consecutive_failures=%d)",
                    sym,
                    consecutive_failures,
                )

            # Checkpoint commit every `batch_size` records
            if len(pending_records) >= effective_batch:
                metrics_updated_count += _flush_checkpoint(
                    store,
                    pending_records,
                    pending_metrics,
                    update_fundamentals_metrics=update_fundamentals_metrics,
                    last_sync_iso=_utc_now_iso(),
                )
                logger.info(
                    "Financials checkpoint [%d/%d]: updated=%d (screener=%d, yf=%d, cons=%d, st=%d) failed=%d",
                    idx,
                    total_queue,
                    updated_count,
                    screener_count,
                    yfinance_count,
                    consolidated_count,
                    standalone_count,
                    failed_count,
                )

            if consecutive_failures >= MAX_CONSECUTIVE_FAILURES:
                aborted_early = True
                logger.error(
                    "Circuit breaker tripped after %d consecutive failures at %s (%d/%d); stopping cleanly.",
                    consecutive_failures,
                    sym,
                    idx,
                    total_queue,
                )
                break

            if idx < total_queue and delay_seconds > 0:
                time.sleep(delay_seconds + random.uniform(0.0, 0.25))

        # Final checkpoint flush
        final_sync_iso = _utc_now_iso() if updated_count > 0 else None
        metrics_updated_count += _flush_checkpoint(
            store,
            pending_records,
            pending_metrics,
            update_fundamentals_metrics=update_fundamentals_metrics,
            last_sync_iso=final_sync_iso,
        )
    finally:
        _close_session_quietly(session)

    elapsed = round(time.monotonic() - t0, 2)
    status = "aborted" if aborted_early else ("partial" if failed_count > 0 else "ok")
    return {
        "status": status,
        "elapsed_seconds": elapsed,
        "total_universe": len(universe),
        "targets_queued": len(to_fetch),
        "updated_count": updated_count,
        "skipped_fresh": skipped_fresh,
        "skipped_non_equity": skipped_non_equity,
        "failed_count": failed_count,
        "screener_count": screener_count,
        "yfinance_count": yfinance_count,
        "consolidated_count": consolidated_count,
        "standalone_count": standalone_count,
        "metrics_updated_count": metrics_updated_count,
        "failed_symbols": failed_symbols,
        "aborted_early": aborted_early,
        "financials_last_sync": store.get_meta(FINANCIALS_LAST_SYNC_META_KEY),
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
        description="Sync 5-year consolidated financial statements and Screener ratios into SQLite.",
    )
    parser.add_argument(
        "--symbols",
        default=None,
        help="Optional comma-separated NSE symbols to sync (e.g. TCS,HDFCBANK,SBILIFE).",
    )
    parser.add_argument(
        "--force",
        action="store_true",
        help="Re-fetch statements even if cached rows are newer than --stale-days.",
    )
    parser.add_argument(
        "--stale-days",
        type=int,
        default=DEFAULT_STATEMENTS_STALE_DAYS,
        help=f"Skip statements synced within N days (default: {DEFAULT_STATEMENTS_STALE_DAYS}).",
    )
    parser.add_argument(
        "--delay",
        type=float,
        default=DEFAULT_DELAY_SECONDS,
        help=f"Base delay in seconds between symbols (default: {DEFAULT_DELAY_SECONDS}).",
    )
    parser.add_argument(
        "--limit",
        type=int,
        default=None,
        help="Optional cap on number of equities fetched in this run.",
    )
    parser.add_argument(
        "--batch-size",
        type=int,
        default=DEFAULT_BATCH_SIZE,
        help=f"SQLite checkpoint commit batch size (default: {DEFAULT_BATCH_SIZE}).",
    )
    parser.add_argument(
        "--no-metrics",
        action="store_true",
        help="Skip merging Screener snapshot ratios (ROCE/OPM/BV/3Y CAGR) into fundamentals.",
    )
    parser.add_argument(
        "--db-dir",
        default=None,
        help="Optional custom market DB directory (defaults to backend/db).",
    )
    parser.add_argument(
        "--summary-json",
        default=None,
        help="Optional path to write a structured JSON sync summary.",
    )
    args = parser.parse_args(argv)

    from .storage import MarketDataStore, get_store

    store = MarketDataStore(db_dir=args.db_dir) if args.db_dir else get_store()

    summary = sync_financial_statements(
        store=store,
        symbols=_parse_symbols_arg(args.symbols),
        force=args.force,
        stale_days=args.stale_days,
        delay_seconds=args.delay,
        update_fundamentals_metrics=not args.no_metrics,
        limit=args.limit,
        batch_size=args.batch_size,
    )
    if args.summary_json:
        _write_summary_atomic(Path(args.summary_json), summary)

    logger.info(
        "Financial statements sync finished (%s) in %.2fs | updated=%d (screener=%d, yf=%d, cons=%d, st=%d) | metrics=%d | fresh=%d | failed=%d",
        summary["status"],
        summary["elapsed_seconds"],
        summary["updated_count"],
        summary["screener_count"],
        summary["yfinance_count"],
        summary["consolidated_count"],
        summary["standalone_count"],
        summary["metrics_updated_count"],
        summary["skipped_fresh"],
        summary["failed_count"],
    )


if __name__ == "__main__":
    main()
