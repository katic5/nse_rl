"""Local market data storage, caching, and fast OHLCV access for NSE universe."""

from __future__ import annotations

import copy
import json
import logging
import math
import os
import sqlite3
import threading
import time
from collections.abc import Iterable, Mapping
from dataclasses import asdict, dataclass
from datetime import UTC, date, datetime
from pathlib import Path
from typing import Any, Literal
from zoneinfo import ZoneInfo

import numpy as np
import pandas as pd

from .corporate_actions import CorporateAction
from .fundamentals import (
    FINANCIALS_LAST_SYNC_META_KEY,
    FUNDAMENTALS_LAST_SYNC_META_KEY,
    FundamentalRecord,
    apply_price_adjustment,
    build_metadata_only_record,
)
from .universe import (
    BENCHMARK_FALLBACK_INDICES,
    DEFAULT_SYMBOL,
    EXTRA_UNIVERSE_DEFINITIONS,
    INDEX_DEFINITIONS,
    INDEX_STRIP_DEFINITIONS,
    INDEX_STRIP_SYMBOLS,
    INDEX_SYMBOLS,
    SYMBOL_ALIASES,
)

__all__ = [
    "BENCHMARK_FALLBACK_INDICES",
    "CORPORATE_ACTIONS_COLUMNS",
    "DEFAULT_DB_DIR",
    "DEFAULT_SYMBOL",
    "EXTRA_UNIVERSE_DEFINITIONS",
    "FINANCIAL_STATEMENTS_COLUMNS",
    "FUNDAMENTALS_COLUMNS",
    "INDEX_DEFINITIONS",
    "INDEX_STRIP_DEFINITIONS",
    "INDEX_STRIP_SYMBOLS",
    "INDEX_SYMBOLS",
    "OHLCV_COLUMNS",
    "SUPPORTED_TIMEFRAMES",
    "SYMBOL_ALIASES",
    "AssetType",
    "MarketDataStore",
    "SymbolInfo",
    "Timeframe",
    "df_to_candle_bars",
    "empty_ohlcv_df",
    "format_candle_time",
    "get_store",
    "normalize_symbol",
    "resample_weekly",
]

logger = logging.getLogger(__name__)

AssetType = Literal["index", "stock"]
Timeframe = Literal["1H", "1D", "1W"]

SUPPORTED_TIMEFRAMES: tuple[str, ...] = ("1H", "1D", "1W")
OHLCV_COLUMNS: list[str] = ["timestamp", "open", "high", "low", "close", "volume"]
FUNDAMENTALS_COLUMNS: tuple[str, ...] = (
    "symbol",
    "instrument_type",
    "industry",
    "summary",
    "headquarters",
    "website",
    "market_cap_cr",
    "pe_ratio",
    "pb_ratio",
    "roe_pct",
    "debt_to_equity",
    "dividend_yield_pct",
    "eps_ttm",
    "profit_margin_pct",
    "roce_pct",
    "operating_margin_pct",
    "book_value",
    "sales_cagr_3y_pct",
    "ref_price",
    "source",
    "updated_at",
)
_FUNDAMENTALS_MIGRATION_COLUMNS: tuple[tuple[str, str], ...] = (
    ("roce_pct", "REAL"),
    ("operating_margin_pct", "REAL"),
    ("book_value", "REAL"),
    ("sales_cagr_3y_pct", "REAL"),
)
_UPDATABLE_FUNDAMENTAL_METRICS: tuple[str, ...] = (
    "roce_pct",
    "operating_margin_pct",
    "book_value",
    "sales_cagr_3y_pct",
)
FINANCIAL_STATEMENTS_COLUMNS: tuple[str, ...] = (
    "symbol",
    "basis",
    "unit",
    "profit_loss_json",
    "balance_sheet_json",
    "cash_flow_json",
    "source",
    "updated_at",
)
CORPORATE_ACTIONS_COLUMNS: tuple[str, ...] = (
    "symbol",
    "ex_date",
    "cutoff_date",
    "action_type",
    "price_factor",
    "volume_factor",
    "raw_ratio",
    "prev_close_before",
    "ex_open_after",
    "source",
    "applied_1d",
    "applied_1h",
    "applied_fundamentals",
    "applied_at",
    "notes",
)

_IST = ZoneInfo("Asia/Kolkata")
DEFAULT_DB_DIR = Path(__file__).resolve().parent.parent / "db"


def _utc_now_iso_z() -> str:
    return datetime.now(UTC).replace(microsecond=0).isoformat().replace("+00:00", "Z")


def _coerce_fundamental_db_row(
    record: FundamentalRecord | Mapping[str, Any],
    default_updated_at: str,
) -> dict[str, Any]:
    if isinstance(record, FundamentalRecord):
        raw = record.to_db_row()
    elif hasattr(record, "to_db_row"):
        raw = dict(record.to_db_row())
    elif isinstance(record, Mapping):
        raw = dict(record)
    else:
        raise TypeError(f"Unsupported fundamental record type: {type(record)!r}")

    sym_raw = str(raw.get("symbol") or "").strip()
    if not sym_raw:
        raise ValueError("Fundamental record missing required 'symbol'.")
    canonical = normalize_symbol(sym_raw)

    row: dict[str, Any] = {col: raw.get(col) for col in FUNDAMENTALS_COLUMNS}
    row["symbol"] = canonical
    row["instrument_type"] = str(row.get("instrument_type") or "equity").strip().lower() or "equity"
    row["source"] = str(row.get("source") or "metadata_only").strip().lower() or "metadata_only"
    row["updated_at"] = str(row.get("updated_at") or default_updated_at).strip() or default_updated_at
    return row


def _serialize_statement_json(val: Any) -> str | None:
    if val is None:
        return None
    if isinstance(val, str):
        stripped = val.strip()
        return stripped or None
    if hasattr(val, "to_dict") and callable(val.to_dict):
        val = val.to_dict()
    elif hasattr(val, "model_dump") and callable(val.model_dump):
        val = val.model_dump()
    return json.dumps(val, separators=(",", ":"), ensure_ascii=False, allow_nan=False)


def _deserialize_statement_json(raw: Any) -> dict[str, Any] | None:
    if raw is None:
        return None
    if isinstance(raw, dict):
        return copy.deepcopy(raw)
    if not isinstance(raw, str):
        return None
    stripped = raw.strip()
    if not stripped:
        return None
    try:
        parsed = json.loads(stripped)
    except ValueError:
        return None
    return parsed if isinstance(parsed, dict) else None


def _coerce_financial_statements_db_row(
    record: Any,
    default_updated_at: str,
) -> dict[str, Any]:
    if hasattr(record, "to_db_row") and callable(record.to_db_row):
        raw = dict(record.to_db_row())
    elif hasattr(record, "to_dict") and callable(record.to_dict):
        raw = dict(record.to_dict())
    elif hasattr(record, "model_dump") and callable(record.model_dump):
        raw = dict(record.model_dump())
    elif isinstance(record, Mapping):
        raw = dict(record)
    else:
        raise TypeError(f"Unsupported financial statements record type: {type(record)!r}")

    sym_raw = str(raw.get("symbol") or "").strip()
    if not sym_raw:
        raise ValueError("Financial statements record missing required 'symbol'.")
    canonical = normalize_symbol(sym_raw)

    basis_raw = str(raw.get("basis") or "consolidated").strip().lower()
    basis = "standalone" if basis_raw == "standalone" else "consolidated"
    unit = str(raw.get("unit") or "₹ Cr").strip() or "₹ Cr"
    source_raw = str(raw.get("source") or "screener").strip().lower()
    source = source_raw if source_raw in ("screener", "yfinance", "none") else "screener"
    updated_at = str(raw.get("updated_at") or default_updated_at).strip() or default_updated_at

    pl_json = (
        _serialize_statement_json(raw["profit_loss_json"])
        if "profit_loss_json" in raw and raw["profit_loss_json"] is not None
        else _serialize_statement_json(raw.get("profit_loss"))
    )
    bs_json = (
        _serialize_statement_json(raw["balance_sheet_json"])
        if "balance_sheet_json" in raw and raw["balance_sheet_json"] is not None
        else _serialize_statement_json(raw.get("balance_sheet"))
    )
    cf_json = (
        _serialize_statement_json(raw["cash_flow_json"])
        if "cash_flow_json" in raw and raw["cash_flow_json"] is not None
        else _serialize_statement_json(raw.get("cash_flow"))
    )

    return {
        "symbol": canonical,
        "basis": basis,
        "unit": unit,
        "profit_loss_json": pl_json,
        "balance_sheet_json": bs_json,
        "cash_flow_json": cf_json,
        "source": source,
        "updated_at": updated_at,
    }


@dataclass
class SymbolInfo:
    """Metadata and latest snapshot statistics for a stock or benchmark index."""

    symbol: str
    name: str
    sector: str
    industry: str
    asset_type: AssetType
    isin: str = ""
    yf_ticker: str = ""
    last_close: float | None = None
    prev_close: float | None = None
    change_pct: float | None = None
    high_52w: float | None = None
    low_52w: float | None = None
    near_52w_high_pct: float | None = None
    latest_date: str | None = None

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


def empty_ohlcv_df() -> pd.DataFrame:
    """Return an empty OHLCV DataFrame with canonical column names and dtypes."""
    return pd.DataFrame(
        {
            "timestamp": pd.Series(dtype="datetime64[ns]"),
            "open": pd.Series(dtype="float64"),
            "high": pd.Series(dtype="float64"),
            "low": pd.Series(dtype="float64"),
            "close": pd.Series(dtype="float64"),
            "volume": pd.Series(dtype="float64"),
        }
    )


def normalize_symbol(symbol: str) -> str:
    """Normalize user or external ticker strings to canonical universe symbols."""
    cleaned = symbol.strip().upper()
    if cleaned in SYMBOL_ALIASES:
        return SYMBOL_ALIASES[cleaned]
    cleaned = cleaned.removesuffix(".NS").removesuffix(".BO")
    if cleaned in SYMBOL_ALIASES:
        return SYMBOL_ALIASES[cleaned]
    return cleaned


def _clean_ohlcv_df(df: pd.DataFrame) -> pd.DataFrame:
    """Standardize an OHLCV DataFrame: types, sorting, deduping, and NaN cleanup."""
    if df is None or df.empty:
        return empty_ohlcv_df()

    out = df[OHLCV_COLUMNS].copy()
    ts = pd.to_datetime(out["timestamp"], errors="coerce")
    if getattr(ts.dt, "tz", None) is not None:
        ts = ts.dt.tz_convert("Asia/Kolkata").dt.tz_localize(None)
    out["timestamp"] = ts

    for col in ("open", "high", "low", "close"):
        out[col] = pd.to_numeric(out[col], errors="coerce").astype("float64")
    out["volume"] = pd.to_numeric(out["volume"], errors="coerce").fillna(0.0).clip(lower=0.0).astype("float64")

    out = out.dropna(subset=["timestamp", "open", "high", "low", "close"])
    out = out[(out["open"] > 0) & (out["high"] > 0) & (out["low"] > 0) & (out["close"] > 0)]
    out = out.sort_values("timestamp").drop_duplicates(subset=["timestamp"], keep="last")
    return out.reset_index(drop=True)


def resample_weekly(df_1d: pd.DataFrame) -> pd.DataFrame:
    """Resample 1D OHLCV bars to Mon-Fri weekly candles anchored on Monday."""
    if df_1d is None or df_1d.empty:
        return empty_ohlcv_df()

    ts = pd.to_datetime(df_1d["timestamp"])
    week_monday = (ts - pd.to_timedelta(ts.dt.day_of_week, unit="D")).dt.normalize().to_numpy()
    o_arr = df_1d["open"].to_numpy(dtype=np.float64)
    h_arr = df_1d["high"].to_numpy(dtype=np.float64)
    l_arr = df_1d["low"].to_numpy(dtype=np.float64)
    c_arr = df_1d["close"].to_numpy(dtype=np.float64)
    v_arr = df_1d["volume"].to_numpy(dtype=np.float64)

    # Ensure chronological order before grouping contiguous week blocks
    if len(week_monday) > 1 and np.any(week_monday[1:] < week_monday[:-1]):
        order = np.argsort(ts.to_numpy(), kind="mergesort")
        week_monday = week_monday[order]
        o_arr = o_arr[order]
        h_arr = h_arr[order]
        l_arr = l_arr[order]
        c_arr = c_arr[order]
        v_arr = v_arr[order]

    change = np.empty(len(week_monday), dtype=bool)
    change[0] = True
    if len(week_monday) > 1:
        change[1:] = week_monday[1:] != week_monday[:-1]
    starts = np.flatnonzero(change)
    ends = np.append(starts[1:] - 1, len(week_monday) - 1)

    return pd.DataFrame(
        {
            "timestamp": week_monday[starts],
            "open": o_arr[starts],
            "high": np.maximum.reduceat(h_arr, starts),
            "low": np.minimum.reduceat(l_arr, starts),
            "close": c_arr[ends],
            "volume": np.add.reduceat(v_arr, starts),
        }
    )


def format_candle_time(ts: pd.Timestamp, timeframe: str) -> str | int:
    """Format a candle timestamp for TradingView lightweight-charts."""
    t = pd.Timestamp(ts)
    if timeframe.upper() == "1H":
        return int((t - pd.Timestamp("1970-01-01")) // pd.Timedelta(seconds=1))
    return t.strftime("%Y-%m-%d")


def df_to_candle_bars(df: pd.DataFrame, timeframe: str) -> list[dict[str, Any]]:
    """Convert an OHLCV DataFrame into lightweight-charts compatible dicts."""
    if df.empty:
        return []
    tf = timeframe.upper()
    bars: list[dict[str, Any]] = []
    for row in df.itertuples(index=False):
        bars.append(
            {
                "time": format_candle_time(row.timestamp, tf),
                "open": round(float(row.open), 4),
                "high": round(float(row.high), 4),
                "low": round(float(row.low), 4),
                "close": round(float(row.close), 4),
                "volume": round(float(row.volume), 2),
            }
        )
    return bars


def _parse_end_time(end_time: str | float | pd.Timestamp, timeframe: str) -> pd.Timestamp:
    if isinstance(end_time, pd.Timestamp):
        ts = end_time
    elif isinstance(end_time, (int, float)):
        ts = pd.to_datetime(int(end_time), unit="s")
    else:
        raw = str(end_time).strip()
        if raw.isdigit():
            ts = pd.to_datetime(int(raw), unit="s")
        else:
            ts = pd.to_datetime(raw)
    if ts.tzinfo is not None:
        ts = ts.tz_convert("Asia/Kolkata").tz_localize(None)
    if timeframe.upper() in ("1D", "1W"):
        ts = ts.normalize() + pd.Timedelta(hours=23, minutes=59, seconds=59)
    return ts


def _write_parquet_atomic(df: pd.DataFrame, path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp_path = path.with_suffix(".parquet.tmp")
    df.to_parquet(tmp_path, index=False, engine="pyarrow", compression="snappy")
    os.replace(tmp_path, path)


class MarketDataStore:
    """Fast local SQLite + Parquet market data store for NSE Nifty 500 and indices."""

    def __init__(self, db_dir: Path | str | None = None) -> None:
        self.db_dir = Path(db_dir) if db_dir is not None else DEFAULT_DB_DIR
        self.meta_db_path = self.db_dir / "market_meta.sqlite"
        self.ohlcv_1d_path = self.db_dir / "ohlcv_1d.parquet"
        self.ohlcv_1h_path = self.db_dir / "ohlcv_1h.parquet"

        self._lock = threading.RLock()
        self._universe: dict[str, SymbolInfo] = {}
        self._fundamentals: dict[str, dict[str, Any]] = {}
        self._financial_statements: dict[str, dict[str, Any]] = {}
        self._corporate_actions: dict[tuple[str, str], dict[str, Any]] = {}
        self._ohlcv_1d: dict[str, pd.DataFrame] = {}
        self._ohlcv_1w: dict[str, pd.DataFrame] = {}
        self._ohlcv_1h: dict[str, pd.DataFrame] = {}
        self._meta_kv: dict[str, str] = {}
        self._hourly_failed_at: dict[str, float] = {}
        self._loaded = False

        self.db_dir.mkdir(parents=True, exist_ok=True)
        self._ensure_meta_schema()
        self.reload()

    def _connect_meta(self) -> sqlite3.Connection:
        conn = sqlite3.connect(self.meta_db_path)
        conn.row_factory = sqlite3.Row
        return conn

    def _ensure_meta_schema(self) -> None:
        with self._connect_meta() as conn:
            conn.executescript(
                """
                CREATE TABLE IF NOT EXISTS symbols (
                    symbol TEXT PRIMARY KEY,
                    name TEXT NOT NULL,
                    sector TEXT NOT NULL,
                    industry TEXT NOT NULL,
                    asset_type TEXT NOT NULL,
                    isin TEXT DEFAULT '',
                    yf_ticker TEXT DEFAULT ''
                );
                CREATE TABLE IF NOT EXISTS sync_meta (
                    key TEXT PRIMARY KEY,
                    value TEXT NOT NULL
                );
                CREATE TABLE IF NOT EXISTS fundamentals (
                    symbol TEXT PRIMARY KEY REFERENCES symbols(symbol) ON DELETE CASCADE,
                    instrument_type TEXT NOT NULL DEFAULT 'equity',
                    industry TEXT,
                    summary TEXT,
                    headquarters TEXT,
                    website TEXT,
                    market_cap_cr REAL,
                    pe_ratio REAL,
                    pb_ratio REAL,
                    roe_pct REAL,
                    debt_to_equity REAL,
                    dividend_yield_pct REAL,
                    eps_ttm REAL,
                    profit_margin_pct REAL,
                    roce_pct REAL,
                    operating_margin_pct REAL,
                    book_value REAL,
                    sales_cagr_3y_pct REAL,
                    ref_price REAL,
                    source TEXT NOT NULL DEFAULT 'metadata_only',
                    updated_at TEXT NOT NULL
                );
                CREATE TABLE IF NOT EXISTS financial_statements (
                    symbol TEXT PRIMARY KEY REFERENCES symbols(symbol) ON DELETE CASCADE,
                    basis TEXT NOT NULL DEFAULT 'consolidated',
                    unit TEXT NOT NULL DEFAULT '₹ Cr',
                    profit_loss_json TEXT,
                    balance_sheet_json TEXT,
                    cash_flow_json TEXT,
                    source TEXT NOT NULL DEFAULT 'screener',
                    updated_at TEXT NOT NULL
                );
                CREATE TABLE IF NOT EXISTS corporate_actions (
                    symbol TEXT NOT NULL,
                    ex_date TEXT NOT NULL,
                    cutoff_date TEXT NOT NULL,
                    action_type TEXT NOT NULL,
                    price_factor REAL NOT NULL,
                    volume_factor REAL NOT NULL,
                    raw_ratio REAL,
                    prev_close_before REAL,
                    ex_open_after REAL,
                    source TEXT NOT NULL,
                    applied_1d INTEGER NOT NULL DEFAULT 0,
                    applied_1h INTEGER NOT NULL DEFAULT 0,
                    applied_fundamentals INTEGER NOT NULL DEFAULT 0,
                    applied_at TEXT NOT NULL,
                    notes TEXT DEFAULT '',
                    PRIMARY KEY (symbol, ex_date)
                );
                """
            )
            existing_fund_cols = {
                str(r["name"])
                for r in conn.execute("PRAGMA table_info(fundamentals)").fetchall()
            }
            for col_name, col_type in _FUNDAMENTALS_MIGRATION_COLUMNS:
                if col_name not in existing_fund_cols:
                    conn.execute(
                        f"ALTER TABLE fundamentals ADD COLUMN {col_name} {col_type}"
                    )

    def set_meta(self, key: str, value: str) -> None:
        with self._lock:
            with self._connect_meta() as conn:
                conn.execute(
                    "INSERT INTO sync_meta (key, value) VALUES (?, ?) "
                    "ON CONFLICT(key) DO UPDATE SET value = excluded.value",
                    (key, value),
                )
            self._meta_kv[key] = value

    def get_meta(self, key: str) -> str | None:
        return self._meta_kv.get(key)

    def save_universe_symbols(self, symbols: list[dict[str, Any]]) -> int:
        """Persist universe symbol metadata into SQLite and refresh memory."""
        with self._lock:
            with self._connect_meta() as conn:
                conn.executemany(
                    """
                    INSERT INTO symbols (symbol, name, sector, industry, asset_type, isin, yf_ticker)
                    VALUES (:symbol, :name, :sector, :industry, :asset_type, :isin, :yf_ticker)
                    ON CONFLICT(symbol) DO UPDATE SET
                        name = excluded.name,
                        sector = excluded.sector,
                        industry = excluded.industry,
                        asset_type = excluded.asset_type,
                        isin = excluded.isin,
                        yf_ticker = excluded.yf_ticker
                    """,
                    [
                        {
                            "symbol": normalize_symbol(str(item["symbol"])),
                            "name": str(item.get("name") or item["symbol"]),
                            "sector": str(item.get("sector") or item.get("industry") or "Other"),
                            "industry": str(item.get("industry") or item.get("sector") or "Other"),
                            "asset_type": str(item.get("asset_type") or "stock"),
                            "isin": str(item.get("isin") or ""),
                            "yf_ticker": str(item.get("yf_ticker") or ""),
                        }
                        for item in symbols
                    ],
                )
            self._load_universe_and_stats()
            return len(symbols)

    def reload(self) -> None:
        """Load SQLite metadata and Parquet OHLCV files into fast memory caches."""
        with self._lock:
            with self._connect_meta() as conn:
                meta_rows = conn.execute("SELECT key, value FROM sync_meta").fetchall()
                self._meta_kv = {str(r["key"]): str(r["value"]) for r in meta_rows}

            self._load_fundamentals()
            self._load_financial_statements()
            self._load_corporate_actions()
            self._ohlcv_1d = self._load_parquet_by_symbol(self.ohlcv_1d_path)
            self._ohlcv_1h = self._load_parquet_by_symbol(self.ohlcv_1h_path)
            self._ohlcv_1w = {}
            self._load_universe_and_stats()
            self._loaded = True

    def _load_parquet_by_symbol(self, path: Path) -> dict[str, pd.DataFrame]:
        if not path.exists():
            return {}
        try:
            full_df = pd.read_parquet(path, engine="pyarrow")
        except (OSError, ValueError) as exc:
            logger.warning("Failed to read parquet %s: %s", path, exc)
            return {}

        if full_df.empty or "symbol" not in full_df.columns:
            return {}

        syms = full_df["symbol"].to_numpy()
        ts_arr = pd.to_datetime(full_df["timestamp"]).to_numpy()
        o_arr = full_df["open"].to_numpy(dtype=np.float64)
        h_arr = full_df["high"].to_numpy(dtype=np.float64)
        l_arr = full_df["low"].to_numpy(dtype=np.float64)
        c_arr = full_df["close"].to_numpy(dtype=np.float64)
        v_arr = full_df["volume"].to_numpy(dtype=np.float64)

        n = len(syms)
        change = np.empty(n, dtype=bool)
        change[0] = True
        if n > 1:
            change[1:] = syms[1:] != syms[:-1]
        starts = np.flatnonzero(change)
        ends = np.append(starts[1:], n)

        grouped: dict[str, pd.DataFrame] = {}
        for s_idx, e_idx in zip(starts, ends, strict=True):
            sym = str(syms[s_idx])
            part = pd.DataFrame(
                {
                    "timestamp": ts_arr[s_idx:e_idx],
                    "open": o_arr[s_idx:e_idx],
                    "high": h_arr[s_idx:e_idx],
                    "low": l_arr[s_idx:e_idx],
                    "close": c_arr[s_idx:e_idx],
                    "volume": v_arr[s_idx:e_idx],
                }
            )
            if sym in grouped:
                grouped[sym] = _clean_ohlcv_df(pd.concat([grouped[sym], part], ignore_index=True))
            else:
                grouped[sym] = part
        return grouped

    def _load_universe_and_stats(self) -> None:
        with self._connect_meta() as conn:
            rows = conn.execute(
                "SELECT symbol, name, sector, industry, asset_type, isin, yf_ticker FROM symbols"
            ).fetchall()

        raw_infos: dict[str, SymbolInfo] = {}
        for row in rows:
            sym = str(row["symbol"])
            info = SymbolInfo(
                symbol=sym,
                name=str(row["name"]),
                sector=str(row["sector"]),
                industry=str(row["industry"]),
                asset_type="index" if row["asset_type"] == "index" else "stock",
                isin=str(row["isin"] or ""),
                yf_ticker=str(row["yf_ticker"] or ""),
            )
            self._attach_stats(info, self._ohlcv_1d.get(sym))
            raw_infos[sym] = info

        # Order indices in canonical order first, then stocks alphabetically
        ordered: dict[str, SymbolInfo] = {}
        for idx_sym in INDEX_SYMBOLS:
            if idx_sym in raw_infos:
                ordered[idx_sym] = raw_infos[idx_sym]
        for sym in sorted(raw_infos.keys()):
            if sym not in ordered:
                ordered[sym] = raw_infos[sym]
        self._universe = ordered

    def _attach_stats(self, info: SymbolInfo, df_1d: pd.DataFrame | None) -> None:
        if df_1d is None or df_1d.empty:
            return
        close_arr = df_1d["close"].to_numpy(dtype=float)
        high_arr = df_1d["high"].to_numpy(dtype=float)
        low_arr = df_1d["low"].to_numpy(dtype=float)

        last_close = float(close_arr[-1])
        prev_close = float(close_arr[-2]) if len(close_arr) >= 2 else last_close
        change_pct = ((last_close - prev_close) / prev_close * 100.0) if prev_close > 0 else 0.0

        lookback = min(252, len(close_arr))
        high_52w = float(np.max(high_arr[-lookback:]))
        low_52w = float(np.min(low_arr[-lookback:]))
        near_52w_high_pct = ((last_close - high_52w) / high_52w * 100.0) if high_52w > 0 else 0.0
        latest_ts = pd.Timestamp(df_1d["timestamp"].iloc[-1])

        info.last_close = round(last_close, 2)
        info.prev_close = round(prev_close, 2)
        info.change_pct = round(change_pct, 2)
        info.high_52w = round(high_52w, 2)
        info.low_52w = round(low_52w, 2)
        info.near_52w_high_pct = round(near_52w_high_pct, 2)
        info.latest_date = latest_ts.strftime("%Y-%m-%d")

    def get_universe(
        self,
        query: str | None = None,
        sector: str | None = None,
        asset_type: str | None = None,
    ) -> list[SymbolInfo]:
        """Return filtered universe symbols (indices first, then stocks)."""
        items = list(self._universe.values())
        if asset_type:
            at = asset_type.strip().lower()
            items = [item for item in items if item.asset_type == at]
        if sector:
            sec_lower = sector.strip().lower()
            items = [
                item
                for item in items
                if item.sector.lower() == sec_lower or item.industry.lower() == sec_lower
            ]
        if query:
            q = query.strip().lower()
            exact: list[SymbolInfo] = []
            prefix: list[SymbolInfo] = []
            substring: list[SymbolInfo] = []
            for item in items:
                sym_l = item.symbol.lower()
                name_l = item.name.lower()
                sec_l = item.sector.lower()
                if sym_l == q:
                    exact.append(item)
                elif sym_l.startswith(q) or name_l.startswith(q):
                    prefix.append(item)
                elif q in sym_l or q in name_l or q in sec_l:
                    substring.append(item)
            items = exact + prefix + substring
        return items

    def _load_fundamentals(self) -> None:
        cols = ", ".join(FUNDAMENTALS_COLUMNS)
        with self._connect_meta() as conn:
            rows = conn.execute(f"SELECT {cols} FROM fundamentals").fetchall()
        loaded: dict[str, dict[str, Any]] = {}
        for row in rows:
            sym = normalize_symbol(str(row["symbol"]))
            item = {col: row[col] for col in FUNDAMENTALS_COLUMNS}
            item["symbol"] = sym
            loaded[sym] = item
        self._fundamentals = loaded

    def save_fundamentals(
        self,
        records: Iterable[FundamentalRecord | Mapping[str, Any]],
        update_sync_meta: bool = True,
    ) -> int:
        """Atomically upsert fundamental snapshots without deleting untouched rows."""
        synced_at = _utc_now_iso_z()
        prepared = [_coerce_fundamental_db_row(rec, synced_at) for rec in records]
        if not prepared:
            return 0

        with self._lock:
            with self._connect_meta() as conn:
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
                    prepared,
                )
                if update_sync_meta:
                    conn.execute(
                        "INSERT INTO sync_meta (key, value) VALUES (?, ?) "
                        "ON CONFLICT(key) DO UPDATE SET value = excluded.value",
                        (FUNDAMENTALS_LAST_SYNC_META_KEY, synced_at),
                    )
            if update_sync_meta:
                self._meta_kv[FUNDAMENTALS_LAST_SYNC_META_KEY] = synced_at
            for row in prepared:
                self._fundamentals[row["symbol"]] = dict(row)
            return len(prepared)

    def update_fundamental_metrics(
        self,
        updates: Mapping[str, Any],
    ) -> int:
        """Merge non-None supplemental metrics into existing `fundamentals` rows."""
        if not updates:
            return 0
        synced_at = _utc_now_iso_z()
        updated_count = 0

        with self._lock:
            existing_updates: list[tuple[dict[str, float], str]] = []
            new_rows: list[dict[str, Any]] = []

            for raw_sym, metric_obj in updates.items():
                canonical = normalize_symbol(str(raw_sym))
                if not canonical:
                    continue
                fields: dict[str, float] = {}
                for col in _UPDATABLE_FUNDAMENTAL_METRICS:
                    if isinstance(metric_obj, Mapping):
                        val = metric_obj.get(col)
                    else:
                        val = getattr(metric_obj, col, None)
                    if val is None or isinstance(val, bool):
                        continue
                    try:
                        fval = float(val)
                    except (TypeError, ValueError):
                        continue
                    if math.isfinite(fval):
                        fields[col] = round(fval, 2)
                if not fields:
                    continue

                if canonical in self._fundamentals:
                    existing_updates.append((fields, canonical))
                elif canonical in self._universe:
                    base = build_metadata_only_record(
                        self._universe[canonical], updated_at=synced_at
                    )
                    row = base.to_db_row()
                    row["source"] = "screener"
                    row.update(fields)
                    new_rows.append(row)

            if not existing_updates and not new_rows:
                return 0

            with self._connect_meta() as conn:
                for fields, sym in existing_updates:
                    set_clause = ", ".join(f"{col} = ?" for col in fields)
                    params = [*fields.values(), sym]
                    conn.execute(
                        f"UPDATE fundamentals SET {set_clause} WHERE symbol = ?",
                        params,
                    )
                    updated_count += 1
                if new_rows:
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
                            roce_pct = COALESCE(excluded.roce_pct, fundamentals.roce_pct),
                            operating_margin_pct = COALESCE(excluded.operating_margin_pct, fundamentals.operating_margin_pct),
                            book_value = COALESCE(excluded.book_value, fundamentals.book_value),
                            sales_cagr_3y_pct = COALESCE(excluded.sales_cagr_3y_pct, fundamentals.sales_cagr_3y_pct)
                        """,
                        new_rows,
                    )
                    updated_count += len(new_rows)

            self._load_fundamentals()
            return updated_count

    def _load_financial_statements(self) -> None:
        cols = ", ".join(FINANCIAL_STATEMENTS_COLUMNS)
        with self._connect_meta() as conn:
            has_tbl = conn.execute(
                "SELECT 1 FROM sqlite_master WHERE type='table' AND name='financial_statements'"
            ).fetchone()
            if not has_tbl:
                self._financial_statements = {}
                return
            rows = conn.execute(f"SELECT {cols} FROM financial_statements").fetchall()
        loaded: dict[str, dict[str, Any]] = {}
        for row in rows:
            sym = normalize_symbol(str(row["symbol"]))
            loaded[sym] = {
                "symbol": sym,
                "basis": str(row["basis"] or "consolidated"),
                "unit": str(row["unit"] or "₹ Cr"),
                "profit_loss": _deserialize_statement_json(row["profit_loss_json"]),
                "balance_sheet": _deserialize_statement_json(row["balance_sheet_json"]),
                "cash_flow": _deserialize_statement_json(row["cash_flow_json"]),
                "source": str(row["source"] or "screener"),
                "updated_at": str(row["updated_at"]) if row["updated_at"] else None,
            }
        self._financial_statements = loaded

    def save_financial_statements(
        self,
        records: Iterable[Any],
        *,
        last_sync_iso: str | None = None,
        update_sync_meta: bool = True,
    ) -> int:
        """Atomically upsert 5-year financial statement bundles into SQLite."""
        synced_at = _utc_now_iso_z()
        prepared = [_coerce_financial_statements_db_row(rec, synced_at) for rec in records]
        if not prepared:
            return 0

        meta_ts = last_sync_iso.strip() if isinstance(last_sync_iso, str) and last_sync_iso.strip() else (
            synced_at if update_sync_meta else None
        )

        with self._lock:
            with self._connect_meta() as conn:
                conn.executemany(
                    """
                    INSERT INTO financial_statements (
                        symbol, basis, unit, profit_loss_json, balance_sheet_json,
                        cash_flow_json, source, updated_at
                    )
                    VALUES (
                        :symbol, :basis, :unit, :profit_loss_json, :balance_sheet_json,
                        :cash_flow_json, :source, :updated_at
                    )
                    ON CONFLICT(symbol) DO UPDATE SET
                        basis = excluded.basis,
                        unit = excluded.unit,
                        profit_loss_json = excluded.profit_loss_json,
                        balance_sheet_json = excluded.balance_sheet_json,
                        cash_flow_json = excluded.cash_flow_json,
                        source = excluded.source,
                        updated_at = excluded.updated_at
                    """,
                    prepared,
                )
                if meta_ts is not None:
                    conn.execute(
                        "INSERT INTO sync_meta (key, value) VALUES (?, ?) "
                        "ON CONFLICT(key) DO UPDATE SET value = excluded.value",
                        (FINANCIALS_LAST_SYNC_META_KEY, meta_ts),
                    )
            if meta_ts is not None:
                self._meta_kv[FINANCIALS_LAST_SYNC_META_KEY] = meta_ts
            for row in prepared:
                sym = row["symbol"]
                self._financial_statements[sym] = {
                    "symbol": sym,
                    "basis": row["basis"],
                    "unit": row["unit"],
                    "profit_loss": _deserialize_statement_json(row["profit_loss_json"]),
                    "balance_sheet": _deserialize_statement_json(row["balance_sheet_json"]),
                    "cash_flow": _deserialize_statement_json(row["cash_flow_json"]),
                    "source": row["source"],
                    "updated_at": row["updated_at"],
                }
            return len(prepared)

    def get_financial_statements(self, symbol: str) -> dict[str, Any] | None:
        """Return parsed financial statement bundle for a single symbol, or None."""
        canonical = normalize_symbol(symbol)
        with self._lock:
            rec = self._financial_statements.get(canonical)
            return copy.deepcopy(rec) if rec is not None else None

    def get_all_financial_statements(self) -> dict[str, dict[str, Any]]:
        """Return all stored financial statement bundles in canonical universe order."""
        with self._lock:
            ordered: dict[str, dict[str, Any]] = {}
            for info in self._universe.values():
                rec = self._financial_statements.get(info.symbol)
                if rec is not None:
                    ordered[info.symbol] = copy.deepcopy(rec)
            for sym, rec in self._financial_statements.items():
                if sym not in ordered:
                    ordered[sym] = copy.deepcopy(rec)
            return ordered

    def get_financials_last_sync(self) -> str | None:
        """Return the ISO-8601 UTC timestamp of the last financial statements refresh."""
        return self.get_meta(FINANCIALS_LAST_SYNC_META_KEY)

    def get_stored_fundamentals(self) -> dict[str, dict[str, Any]]:
        """Return raw SQLite fundamental rows (without synthesized fallbacks)."""
        with self._lock:
            return {sym: dict(row) for sym, row in self._fundamentals.items()}

    def get_fundamentals_last_sync(self) -> str | None:
        """Return the ISO-8601 UTC timestamp of the last fundamentals refresh."""
        return self.get_meta(FUNDAMENTALS_LAST_SYNC_META_KEY)

    def _build_fundamental_record(
        self,
        info: SymbolInfo,
        *,
        apply_daily_price_scale: bool,
    ) -> FundamentalRecord:
        raw_row = self._fundamentals.get(info.symbol)
        if raw_row is not None:
            record = FundamentalRecord.from_db_row(info, raw_row)
        else:
            record = build_metadata_only_record(info, updated_at=None)
        if apply_daily_price_scale:
            record = apply_price_adjustment(record, info.last_close, info.latest_date)
        return record

    def get_fundamentals(
        self,
        symbol: str,
        apply_daily_price_scale: bool = True,
    ) -> FundamentalRecord | None:
        """Return a normalized FundamentalRecord for a universe symbol, or None if unknown."""
        canonical = normalize_symbol(symbol)
        with self._lock:
            info = self._universe.get(canonical)
            if info is None:
                return None
            return self._build_fundamental_record(
                info,
                apply_daily_price_scale=apply_daily_price_scale,
            )

    def get_all_fundamentals(
        self,
        apply_daily_price_scale: bool = True,
    ) -> dict[str, FundamentalRecord]:
        """Return normalized FundamentalRecords for every symbol in canonical universe order."""
        with self._lock:
            return {
                info.symbol: self._build_fundamental_record(
                    info,
                    apply_daily_price_scale=apply_daily_price_scale,
                )
                for info in self._universe.values()
            }

    def get_symbol_info(self, symbol: str) -> SymbolInfo | None:
        """Return SymbolInfo for a canonical or aliased symbol."""
        canonical = normalize_symbol(symbol)
        return self._universe.get(canonical)

    def get_sectors(self) -> list[str]:
        """Return sorted unique stock sector names."""
        sectors = {
            item.sector
            for item in self._universe.values()
            if item.asset_type == "stock" and item.sector
        }
        return sorted(sectors)

    def _get_weekly_cached(self, symbol: str) -> pd.DataFrame:
        cached = self._ohlcv_1w.get(symbol)
        if cached is not None:
            return cached
        df_1d = self._ohlcv_1d.get(symbol)
        if df_1d is None or df_1d.empty:
            return empty_ohlcv_df()
        df_1w = resample_weekly(df_1d)
        self._ohlcv_1w[symbol] = df_1w
        return df_1w

    def get_ohlcv(
        self,
        symbol: str,
        timeframe: str = "1D",
        bars: int | None = None,
        end_time: str | float | pd.Timestamp | None = None,
        fetch_if_missing: bool = True,
    ) -> pd.DataFrame:
        """Return OHLCV DataFrame for a symbol and timeframe (`1H`, `1D`, `1W`)."""
        canonical = normalize_symbol(symbol)
        tf = timeframe.strip().upper()
        if tf not in SUPPORTED_TIMEFRAMES:
            raise ValueError(f"Unsupported timeframe {timeframe!r}. Supported: {SUPPORTED_TIMEFRAMES}")

        if tf == "1D":
            df = self._ohlcv_1d.get(canonical, empty_ohlcv_df())
        elif tf == "1W":
            df = self._get_weekly_cached(canonical)
        else:
            df = self._ohlcv_1h.get(canonical)
            if (df is None or df.empty) and fetch_if_missing:
                df = self._fetch_and_cache_hourly_symbol(canonical)
            if df is None:
                df = empty_ohlcv_df()

        if df.empty:
            return empty_ohlcv_df()

        result = df
        if end_time is not None:
            cutoff = _parse_end_time(end_time, tf)
            result = result[result["timestamp"] <= cutoff]

        if bars is not None and bars > 0 and len(result) > bars:
            result = result.iloc[-bars:]

        return result.reset_index(drop=True)

    def get_all_ohlcv(
        self,
        timeframe: str = "1D",
        bars: int | None = None,
        symbols: list[str] | None = None,
        min_bars: int = 1,
    ) -> dict[str, pd.DataFrame]:
        """Fast batch OHLCV accessor across the cached universe for scans."""
        tf = timeframe.strip().upper()
        if tf not in SUPPORTED_TIMEFRAMES:
            raise ValueError(f"Unsupported timeframe {timeframe!r}. Supported: {SUPPORTED_TIMEFRAMES}")

        target_symbols = (
            [normalize_symbol(s) for s in symbols]
            if symbols is not None
            else list(self._universe.keys())
        )
        out: dict[str, pd.DataFrame] = {}
        for sym in target_symbols:
            if tf == "1D":
                df = self._ohlcv_1d.get(sym)
            elif tf == "1W":
                df = self._get_weekly_cached(sym)
            else:
                df = self._ohlcv_1h.get(sym)

            if df is None or len(df) < min_bars:
                continue
            if bars is not None and bars > 0 and len(df) > bars:
                out[sym] = df.iloc[-bars:].reset_index(drop=True)
            else:
                out[sym] = df
        return out

    def _fetch_and_cache_hourly_symbol(self, canonical: str) -> pd.DataFrame:
        """On-demand yfinance 60m fetch and local cache for a single symbol."""
        now = time.monotonic()
        last_fail = self._hourly_failed_at.get(canonical)
        if last_fail is not None and (now - last_fail) < 600.0:
            return empty_ohlcv_df()

        info = self._universe.get(canonical)
        yf_ticker = info.yf_ticker if (info and info.yf_ticker) else f"{canonical}.NS"

        try:
            import yfinance as yf

            raw = yf.download(
                yf_ticker,
                period="60d",
                interval="60m",
                progress=False,
                auto_adjust=False,
                threads=False,
            )
            cleaned = _normalize_yfinance_frame(raw)
        except (OSError, ValueError, RuntimeError, KeyError) as exc:
            logger.warning("On-demand 1H fetch failed for %s (%s): %s", canonical, yf_ticker, exc)
            self._hourly_failed_at[canonical] = now
            return empty_ohlcv_df()

        if cleaned.empty:
            self._hourly_failed_at[canonical] = now
            return empty_ohlcv_df()

        with self._lock:
            self._ohlcv_1h[canonical] = cleaned
            self._hourly_failed_at.pop(canonical, None)
            self._persist_hourly_parquet()
        return cleaned

    def save_daily_dataset(self, data_by_symbol: dict[str, pd.DataFrame]) -> dict[str, Any]:
        """Write a complete 1D dataset to Parquet and refresh in-memory caches."""
        with self._lock:
            frames: list[pd.DataFrame] = []
            cleaned_map: dict[str, pd.DataFrame] = {}
            for sym, raw_df in data_by_symbol.items():
                canonical = normalize_symbol(sym)
                cleaned = _clean_ohlcv_df(raw_df)
                if cleaned.empty:
                    continue
                cleaned_map[canonical] = cleaned
                part = cleaned.copy()
                part.insert(0, "symbol", canonical)
                frames.append(part)

            combined = (
                pd.concat(frames, ignore_index=True)
                if frames
                else pd.DataFrame(columns=["symbol", *OHLCV_COLUMNS])
            )
            _write_parquet_atomic(combined, self.ohlcv_1d_path)
            self._ohlcv_1d = cleaned_map
            self._ohlcv_1w = {}
            self._load_universe_and_stats()
            latest = self._compute_latest_date()
            return {
                "symbols_saved": len(cleaned_map),
                "total_rows": len(combined),
                "latest_date": latest,
            }

    def save_hourly_dataset(self, data_by_symbol: dict[str, pd.DataFrame]) -> dict[str, Any]:
        """Write a complete 1H dataset to Parquet and refresh in-memory cache."""
        with self._lock:
            cleaned_map: dict[str, pd.DataFrame] = {}
            for sym, raw_df in data_by_symbol.items():
                canonical = normalize_symbol(sym)
                cleaned = _clean_ohlcv_df(raw_df)
                if not cleaned.empty:
                    cleaned_map[canonical] = cleaned
            self._ohlcv_1h = cleaned_map
            total_rows = self._persist_hourly_parquet()
            return {
                "symbols_saved": len(cleaned_map),
                "total_rows": total_rows,
            }

    def _persist_hourly_parquet(self) -> int:
        frames: list[pd.DataFrame] = []
        for sym, df in self._ohlcv_1h.items():
            if df.empty:
                continue
            part = df.copy()
            part.insert(0, "symbol", sym)
            frames.append(part)
        combined = (
            pd.concat(frames, ignore_index=True)
            if frames
            else pd.DataFrame(columns=["symbol", *OHLCV_COLUMNS])
        )
        _write_parquet_atomic(combined, self.ohlcv_1h_path)
        return len(combined)

    def upsert_daily_bars(
        self,
        bars_df: pd.DataFrame,
        source: str = "bhavcopy",
    ) -> dict[str, Any]:
        """Merge new 1D OHLCV rows into Parquet storage and refresh caches."""
        if bars_df is None or bars_df.empty:
            return {
                "rows_upserted": 0,
                "symbols_updated": 0,
                "latest_date": self._compute_latest_date(),
                "synced_at": datetime.now(UTC).isoformat(),
            }

        required = {"symbol", *OHLCV_COLUMNS}
        missing = required - set(bars_df.columns)
        if missing:
            raise ValueError(f"bars_df missing required columns: {sorted(missing)}")

        with self._lock:
            work = bars_df[["symbol", *OHLCV_COLUMNS]].copy()
            work["symbol"] = work["symbol"].astype(str).map(normalize_symbol)

            updated_symbols = 0
            rows_upserted = 0
            for sym, grp in work.groupby("symbol", sort=False):
                incoming = _clean_ohlcv_df(grp[OHLCV_COLUMNS])
                if incoming.empty:
                    continue
                existing = self._ohlcv_1d.get(sym)
                if existing is not None and not existing.empty:
                    merged = _clean_ohlcv_df(pd.concat([existing, incoming], ignore_index=True))
                else:
                    merged = incoming
                self._ohlcv_1d[sym] = merged
                self._ohlcv_1w.pop(sym, None)
                updated_symbols += 1
                rows_upserted += len(incoming)

            frames: list[pd.DataFrame] = []
            for sym, df in self._ohlcv_1d.items():
                part = df.copy()
                part.insert(0, "symbol", sym)
                frames.append(part)
            combined = (
                pd.concat(frames, ignore_index=True)
                if frames
                else pd.DataFrame(columns=["symbol", *OHLCV_COLUMNS])
            )
            _write_parquet_atomic(combined, self.ohlcv_1d_path)
            self._load_universe_and_stats()

            synced_at = datetime.now(UTC).isoformat()
            self.set_meta(f"{source}_last_sync", synced_at)
            if source == "bhavcopy":
                self.set_meta("bhavcopy_last_sync", synced_at)

            latest = self._compute_latest_date()
            return {
                "rows_upserted": rows_upserted,
                "symbols_updated": updated_symbols,
                "latest_date": latest,
                "synced_at": synced_at,
            }

    def _load_corporate_actions(self) -> None:
        cols = ", ".join(CORPORATE_ACTIONS_COLUMNS)
        with self._connect_meta() as conn:
            has_tbl = conn.execute(
                "SELECT 1 FROM sqlite_master WHERE type='table' AND name='corporate_actions'"
            ).fetchone()
            if not has_tbl:
                self._corporate_actions = {}
                return
            rows = conn.execute(f"SELECT {cols} FROM corporate_actions").fetchall()
        loaded: dict[tuple[str, str], dict[str, Any]] = {}
        for row in rows:
            sym = normalize_symbol(str(row["symbol"]))
            ex_date_str = str(row["ex_date"]).strip()[:10]
            item = {col: row[col] for col in CORPORATE_ACTIONS_COLUMNS}
            item["symbol"] = sym
            item["ex_date"] = ex_date_str
            loaded[(sym, ex_date_str)] = item
        self._corporate_actions = loaded

    def get_corporate_actions(self, symbol: str | None = None) -> list[dict[str, Any]]:
        """Return persisted corporate actions sorted chronologically by `(ex_date, symbol)`."""
        with self._lock:
            if symbol is not None:
                canonical = normalize_symbol(symbol)
                items = [
                    dict(row)
                    for (sym, _ex), row in self._corporate_actions.items()
                    if sym == canonical
                ]
            else:
                items = [dict(row) for row in self._corporate_actions.values()]
        items.sort(key=lambda r: (str(r["ex_date"]), str(r["symbol"])))
        return items

    def has_corporate_action(self, symbol: str, ex_date: str | date) -> bool:
        """Return True if `(symbol, ex_date)` is already recorded in `corporate_actions`."""
        canonical = normalize_symbol(symbol)
        ex_str = ex_date.isoformat() if isinstance(ex_date, date) else str(ex_date).strip()[:10]
        with self._lock:
            return (canonical, ex_str) in self._corporate_actions

    def get_latest_corporate_action_date(self, symbol: str) -> date | None:
        """Return the latest recorded corporate-action `ex_date` for `symbol`, if any."""
        canonical = normalize_symbol(symbol)
        latest: date | None = None
        with self._lock:
            for sym, ex_str in self._corporate_actions:
                if sym != canonical:
                    continue
                try:
                    parsed = date.fromisoformat(ex_str[:10])
                except ValueError:
                    continue
                if latest is None or parsed > latest:
                    latest = parsed
        return latest

    @staticmethod
    def _coerce_corporate_action(item: CorporateAction | Mapping[str, Any]) -> CorporateAction:
        if isinstance(item, Mapping):
            raw: Mapping[str, Any] = item
        elif isinstance(item, CorporateAction) or (
            hasattr(item, "symbol")
            and hasattr(item, "ex_date")
            and hasattr(item, "price_factor")
        ):
            raw = {
                "symbol": item.symbol,
                "ex_date": item.ex_date,
                "cutoff_date": getattr(item, "effective_cutoff_date", None)
                or getattr(item, "cutoff_date", None),
                "action_type": getattr(item, "action_type", "split_or_bonus"),
                "price_factor": item.price_factor,
                "volume_factor": getattr(item, "volume_factor", 1.0 / float(item.price_factor)),
                "raw_ratio": getattr(item, "raw_ratio", None),
                "prev_close_before": getattr(item, "prev_close_before", None),
                "ex_open_after": getattr(item, "ex_open_after", None),
                "bhavcopy_prev_close": getattr(item, "bhavcopy_prev_close", None),
                "source": getattr(item, "source", "nse_corp_action"),
                "new_isin": getattr(item, "new_isin", None),
                "notes": getattr(item, "notes", ""),
            }
        else:
            raise TypeError(f"Unsupported corporate action type: {type(item)!r}")

        sym = normalize_symbol(str(raw["symbol"]))
        ex_raw = raw["ex_date"]
        ex_str = ex_raw.isoformat() if isinstance(ex_raw, date) else str(ex_raw).strip()[:10]
        cut_raw = raw.get("cutoff_date") or ex_str
        cut_str = cut_raw.isoformat() if isinstance(cut_raw, date) else str(cut_raw).strip()[:10]
        pf = float(raw["price_factor"])
        vf = float(raw.get("volume_factor", 1.0 / pf))
        return CorporateAction(
            symbol=sym,
            ex_date=ex_str,
            cutoff_date=cut_str,
            action_type=str(raw.get("action_type") or "split_or_bonus").strip().lower(),
            price_factor=pf,
            volume_factor=vf,
            raw_ratio=(
                float(raw["raw_ratio"]) if raw.get("raw_ratio") is not None else None
            ),
            prev_close_before=(
                float(raw["prev_close_before"])
                if raw.get("prev_close_before") is not None
                else None
            ),
            ex_open_after=(
                float(raw["ex_open_after"])
                if raw.get("ex_open_after") is not None
                else None
            ),
            bhavcopy_prev_close=(
                float(raw["bhavcopy_prev_close"])
                if raw.get("bhavcopy_prev_close") is not None
                else None
            ),
            source=str(raw.get("source") or "nse_corp_action").strip(),
            new_isin=(str(raw["new_isin"]).strip().upper() if raw.get("new_isin") else None),
            notes=str(raw.get("notes") or "").strip(),
        )

    @staticmethod
    def _parse_updated_ist_date(raw_ts: Any) -> date | None:
        if not raw_ts:
            return None
        text = str(raw_ts).strip()
        if not text:
            return None
        if text.endswith("Z"):
            text = f"{text[:-1]}+00:00"
        try:
            dt = datetime.fromisoformat(text)
        except ValueError:
            try:
                return date.fromisoformat(text[:10])
            except ValueError:
                return None
        if dt.tzinfo is None:
            dt = dt.replace(tzinfo=UTC)
        return dt.astimezone(_IST).date()

    def apply_corporate_actions(
        self,
        actions: Iterable[CorporateAction | Mapping[str, Any]],
        *,
        force: bool = False,
        recheck_recorded: bool = False,
    ) -> dict[str, Any]:
        """Idempotently apply backward corporate-action adjustments across 1D, 1H, 1W, and fundamentals.

        Guards against double-adjustment via BOTH the `corporate_actions(symbol, ex_date)` SQLite
        primary key AND log-space continuity/scale verification on 1D, 1H, and `fundamentals.ref_price`.
        When `recheck_recorded=True` (for example after full re-ingest overwrites `ohlcv_1d.parquet`),
        previously recorded `(symbol, ex_date)` rows are re-evaluated through the continuity guards
        instead of blindly skipping or blindly scaling.
        """
        coerced = [self._coerce_corporate_action(a) for a in actions]
        if not coerced:
            return {"applied": [], "skipped": [], "adjusted_symbols": []}

        coerced.sort(key=lambda a: (a.effective_cutoff_date, a.ex_date, a.symbol))
        applied_at = _utc_now_iso_z()

        with self._lock:
            dirty_1d = False
            dirty_1h = False
            dirty_fundamentals = False
            dirty_statements = False
            dirty_symbols = False

            ledger_rows_to_write: list[dict[str, Any]] = []
            fund_updates: list[tuple[float, float | None, float | None, str]] = []
            statement_pl_updates: list[tuple[str, str]] = []
            isin_updates: list[tuple[str, str]] = []
            applied_summaries: list[dict[str, Any]] = []
            skipped_summaries: list[dict[str, Any]] = []
            adjusted_symbols: set[str] = set()

            for act in coerced:
                sym = act.symbol
                ex_str = act.ex_date
                cut_str = act.effective_cutoff_date
                pf = act.price_factor
                vf = act.volume_factor

                if (
                    not math.isfinite(pf)
                    or not math.isfinite(vf)
                    or pf <= 0.0
                    or vf <= 0.0
                    or abs(pf - 1.0) <= 1e-6
                ):
                    skipped_summaries.append(
                        {"symbol": sym, "ex_date": ex_str, "reason": "invalid_factor"}
                    )
                    continue

                if not force and not recheck_recorded and (sym, ex_str) in self._corporate_actions:
                    skipped_summaries.append(
                        {"symbol": sym, "ex_date": ex_str, "reason": "already_recorded"}
                    )
                    continue

                cutoff_ts = pd.Timestamp(cut_str)
                note_parts = [act.notes] if act.notes else []

                df_1d = self._ohlcv_1d.get(sym)
                has_1d = df_1d is not None and not df_1d.empty
                pre_mask_1d = (df_1d["timestamp"] < cutoff_ts) if has_1d else pd.Series(dtype=bool)
                post_mask_1d = (
                    (df_1d["timestamp"] >= cutoff_ts) if has_1d else pd.Series(dtype=bool)
                )

                prev_close_before = (
                    float(df_1d.loc[pre_mask_1d, "close"].iloc[-1])
                    if (has_1d and bool(pre_mask_1d.any()))
                    else act.prev_close_before
                )
                ex_open_after = (
                    float(df_1d.loc[post_mask_1d, "open"].iloc[0])
                    if (has_1d and bool(post_mask_1d.any()))
                    else act.ex_open_after
                )

                # Defer unapplied actions whose post-cutoff trading bar has not arrived yet
                # (for example, a stock suspended/untraded on ex-date) unless forced.
                if not force and not bool(post_mask_1d.any()) and ex_open_after is None:
                    skipped_summaries.append(
                        {"symbol": sym, "ex_date": ex_str, "reason": "post_cutoff_bar_missing"}
                    )
                    continue

                raw_ratio = (
                    round(ex_open_after / prev_close_before, 6)
                    if (
                        prev_close_before is not None
                        and ex_open_after is not None
                        and prev_close_before > 0.0
                        and ex_open_after > 0.0
                    )
                    else act.raw_ratio
                )

                # 1. Scale-guarded 1D adjustment
                applied_1d = 0
                if has_1d and bool(pre_mask_1d.any()):
                    should_scale_1d = force
                    if not should_scale_1d:
                        bhav_prev = act.bhavcopy_prev_close
                        if (
                            cut_str == ex_str
                            and bhav_prev is not None
                            and math.isfinite(bhav_prev)
                            and bhav_prev > 0.0
                            and prev_close_before is not None
                            and prev_close_before > 0.0
                        ):
                            # Official NSE Bhavcopy `PrvsClsgPric` on ex-date is the unadjusted
                            # prior-session close; comparing `prev_close_before` against it is
                            # completely immune to ex-date morning open gaps (critical for small
                            # bonuses like 1:10 / 1:7 / 1:5).
                            dist_stored_is_unadj = abs(math.log(prev_close_before / bhav_prev))
                            dist_stored_is_adj = abs(
                                math.log(prev_close_before / (bhav_prev * pf))
                            )
                            should_scale_1d = dist_stored_is_unadj < dist_stored_is_adj
                        elif (
                            prev_close_before is not None
                            and ex_open_after is not None
                            and prev_close_before > 0.0
                            and ex_open_after > 0.0
                        ):
                            dist_adj = abs(math.log(ex_open_after / (prev_close_before * pf)))
                            dist_unadj = abs(math.log(ex_open_after / prev_close_before))
                            should_scale_1d = dist_adj < dist_unadj
                        else:
                            should_scale_1d = False

                    if should_scale_1d:
                        df_copy = df_1d.copy()
                        for col in ("open", "high", "low", "close"):
                            df_copy.loc[pre_mask_1d, col] = df_copy.loc[pre_mask_1d, col] * pf
                        df_copy.loc[pre_mask_1d, "volume"] = df_copy.loc[pre_mask_1d, "volume"] * vf
                        self._ohlcv_1d[sym] = df_copy
                        self._ohlcv_1w.pop(sym, None)
                        dirty_1d = True
                        applied_1d = 1
                        adjusted_symbols.add(sym)
                    else:
                        note_parts.append("already_adjusted")

                # 2. Scale-guarded 1H adjustment (compare pre-cutoff 1H close against post-adjusted 1D)
                applied_1h = 0
                df_1h = self._ohlcv_1h.get(sym)
                if df_1h is not None and not df_1h.empty:
                    pre_mask_1h = df_1h["timestamp"] < cutoff_ts
                    if bool(pre_mask_1h.any()):
                        should_scale_1h = force
                        if not should_scale_1h:
                            last_1h_ts = pd.Timestamp(df_1h.loc[pre_mask_1h, "timestamp"].iloc[-1])
                            last_1h_close = float(df_1h.loc[pre_mask_1h, "close"].iloc[-1])
                            post_1d_ref: float | None = None
                            cur_1d = self._ohlcv_1d.get(sym)
                            if cur_1d is not None and not cur_1d.empty:
                                cur_1d_days = cur_1d["timestamp"].dt.normalize()
                                same_day = cur_1d[cur_1d_days == last_1h_ts.normalize()]
                                if not same_day.empty:
                                    post_1d_ref = float(same_day["close"].iloc[-1])
                                else:
                                    prior_1d = cur_1d[cur_1d["timestamp"] < cutoff_ts]
                                    if not prior_1d.empty:
                                        post_1d_ref = float(prior_1d["close"].iloc[-1])

                            if post_1d_ref is not None and post_1d_ref > 0.0 and last_1h_close > 0.0:
                                expected_unadj = post_1d_ref / pf
                                dist_unadj_1h = abs(math.log(last_1h_close / expected_unadj))
                                dist_post_1h = abs(math.log(last_1h_close / post_1d_ref))
                                should_scale_1h = dist_unadj_1h < dist_post_1h
                            else:
                                # Fallback to 1H continuity across cutoff_ts if 1D is unavailable
                                post_mask_1h = df_1h["timestamp"] >= cutoff_ts
                                if bool(post_mask_1h.any()) and last_1h_close > 0.0:
                                    first_post_1h_open = float(
                                        df_1h.loc[post_mask_1h, "open"].iloc[0]
                                    )
                                    if first_post_1h_open > 0.0:
                                        should_scale_1h = abs(
                                            math.log(first_post_1h_open / (last_1h_close * pf))
                                        ) < abs(math.log(first_post_1h_open / last_1h_close))

                        if should_scale_1h:
                            h_copy = df_1h.copy()
                            for col in ("open", "high", "low", "close"):
                                h_copy.loc[pre_mask_1h, col] = h_copy.loc[pre_mask_1h, col] * pf
                            h_copy.loc[pre_mask_1h, "volume"] = (
                                h_copy.loc[pre_mask_1h, "volume"] * vf
                            )
                            self._ohlcv_1h[sym] = h_copy
                            dirty_1h = True
                            applied_1h = 1
                            adjusted_symbols.add(sym)
                        else:
                            note_parts.append("1h_already_adjusted")

                # 3. Scale-guarded fundamentals adjustment (ref_price, eps_ttm & book_value if pre-action)
                applied_fundamentals = 0
                try:
                    ex_dt_obj: date | None = date.fromisoformat(ex_str)
                except ValueError:
                    ex_dt_obj = None
                fund_row = self._fundamentals.get(sym)
                if fund_row is not None:
                    raw_ref = fund_row.get("ref_price")
                    updated_ist = self._parse_updated_ist_date(fund_row.get("updated_at"))
                    if (
                        raw_ref is not None
                        and float(raw_ref) > 0.0
                        and updated_ist is not None
                        and ex_dt_obj is not None
                        and updated_ist <= ex_dt_obj
                    ):
                        ref_p = float(raw_ref)
                        # Compare ref_price against post-adjusted vs unadjusted 1D close
                        # near `updated_ist` (falling back to `< ex_date`, then `< cutoff_date`)
                        # so Jan-1 cutoff repairs still compare against the relevant date.
                        post_ref_1d: float | None = None
                        cur_1d = self._ohlcv_1d.get(sym)
                        if cur_1d is not None and not cur_1d.empty:
                            at_updated = cur_1d[cur_1d["timestamp"] <= pd.Timestamp(updated_ist)]
                            if not at_updated.empty:
                                post_ref_1d = float(at_updated["close"].iloc[-1])
                            else:
                                pre_ex_cur = cur_1d[cur_1d["timestamp"] < pd.Timestamp(ex_str)]
                                if not pre_ex_cur.empty:
                                    post_ref_1d = float(pre_ex_cur["close"].iloc[-1])
                                else:
                                    pre_cur = cur_1d[cur_1d["timestamp"] < cutoff_ts]
                                    if not pre_cur.empty:
                                        post_ref_1d = float(pre_cur["close"].iloc[-1])
                        if post_ref_1d is not None and post_ref_1d > 0.0:
                            unadj_ref_1d = post_ref_1d / pf
                            if abs(math.log(ref_p / unadj_ref_1d)) < abs(
                                math.log(ref_p / post_ref_1d)
                            ):
                                new_ref = round(ref_p * pf, 4)
                                raw_eps = fund_row.get("eps_ttm")
                                new_eps = (
                                    round(float(raw_eps) * pf, 2)
                                    if raw_eps is not None
                                    else None
                                )
                                raw_bv = fund_row.get("book_value")
                                new_bv = (
                                    round(float(raw_bv) * pf, 2)
                                    if raw_bv is not None
                                    else None
                                )
                                fund_row["ref_price"] = new_ref
                                fund_row["eps_ttm"] = new_eps
                                fund_row["book_value"] = new_bv
                                fund_updates.append((new_ref, new_eps, new_bv, sym))
                                dirty_fundamentals = True
                                applied_fundamentals = 1
                                adjusted_symbols.add(sym)

                # 3b. Scale P&L per-share EPS row in financial_statements if pre-action
                stmt_row = self._financial_statements.get(sym)
                if (
                    stmt_row is not None
                    and cut_str == ex_str
                    and (applied_1d == 1 or applied_fundamentals == 1)
                    and ex_dt_obj is not None
                ):
                    stmt_updated_ist = self._parse_updated_ist_date(stmt_row.get("updated_at"))
                    pl_table = stmt_row.get("profit_loss")
                    if (
                        stmt_updated_ist is not None
                        and stmt_updated_ist <= ex_dt_obj
                        and isinstance(pl_table, dict)
                        and isinstance(pl_table.get("rows"), list)
                    ):
                        pl_copy = copy.deepcopy(pl_table)
                        eps_modified = False
                        for r_item in pl_copy["rows"]:
                            if isinstance(r_item, dict) and r_item.get("key") == "eps":
                                vals = r_item.get("values")
                                if isinstance(vals, list):
                                    new_vals: list[float | None] = []
                                    for v in vals:
                                        if v is not None and not isinstance(v, bool):
                                            try:
                                                fv = float(v)
                                                if math.isfinite(fv):
                                                    new_vals.append(round(fv * pf, 2))
                                                    eps_modified = True
                                                    continue
                                            except (TypeError, ValueError):
                                                pass
                                        new_vals.append(None)
                                    r_item["values"] = new_vals
                        if eps_modified:
                            pl_json = _serialize_statement_json(pl_copy)
                            if pl_json is not None:
                                stmt_row["profit_loss"] = pl_copy
                                statement_pl_updates.append((pl_json, sym))
                                dirty_statements = True
                                adjusted_symbols.add(sym)

                # 4. Update symbols.isin if an updated ISIN was supplied (e.g., face-value split)
                if act.new_isin:
                    sym_info = self._universe.get(sym)
                    if sym_info is not None and sym_info.isin != act.new_isin:
                        isin_updates.append((act.new_isin, sym))
                        dirty_symbols = True

                ledger_row: dict[str, Any] = {
                    "symbol": sym,
                    "ex_date": ex_str,
                    "cutoff_date": cut_str,
                    "action_type": act.action_type,
                    "price_factor": pf,
                    "volume_factor": vf,
                    "raw_ratio": raw_ratio,
                    "prev_close_before": prev_close_before,
                    "ex_open_after": ex_open_after,
                    "source": act.source,
                    "applied_1d": applied_1d,
                    "applied_1h": applied_1h,
                    "applied_fundamentals": applied_fundamentals,
                    "applied_at": applied_at,
                    "notes": "; ".join(p for p in note_parts if p),
                }
                ledger_rows_to_write.append(ledger_row)
                self._corporate_actions[(sym, ex_str)] = dict(ledger_row)
                applied_summaries.append(dict(ledger_row))

            # Persist modified parquets atomically once per batch
            if dirty_1d:
                frames_1d: list[pd.DataFrame] = []
                for sym, df in self._ohlcv_1d.items():
                    if df.empty:
                        continue
                    part = df.copy()
                    part.insert(0, "symbol", sym)
                    frames_1d.append(part)
                combined_1d = (
                    pd.concat(frames_1d, ignore_index=True)
                    if frames_1d
                    else pd.DataFrame(columns=["symbol", *OHLCV_COLUMNS])
                )
                _write_parquet_atomic(combined_1d, self.ohlcv_1d_path)

            if dirty_1h:
                self._persist_hourly_parquet()

            if ledger_rows_to_write or fund_updates or statement_pl_updates or isin_updates:
                with self._connect_meta() as conn:
                    if ledger_rows_to_write:
                        conn.executemany(
                            """
                            INSERT INTO corporate_actions (
                                symbol, ex_date, cutoff_date, action_type,
                                price_factor, volume_factor, raw_ratio,
                                prev_close_before, ex_open_after, source,
                                applied_1d, applied_1h, applied_fundamentals,
                                applied_at, notes
                            )
                            VALUES (
                                :symbol, :ex_date, :cutoff_date, :action_type,
                                :price_factor, :volume_factor, :raw_ratio,
                                :prev_close_before, :ex_open_after, :source,
                                :applied_1d, :applied_1h, :applied_fundamentals,
                                :applied_at, :notes
                            )
                            ON CONFLICT(symbol, ex_date) DO UPDATE SET
                                cutoff_date = excluded.cutoff_date,
                                action_type = excluded.action_type,
                                price_factor = excluded.price_factor,
                                volume_factor = excluded.volume_factor,
                                raw_ratio = excluded.raw_ratio,
                                prev_close_before = excluded.prev_close_before,
                                ex_open_after = excluded.ex_open_after,
                                source = excluded.source,
                                applied_1d = excluded.applied_1d,
                                applied_1h = excluded.applied_1h,
                                applied_fundamentals = excluded.applied_fundamentals,
                                applied_at = excluded.applied_at,
                                notes = excluded.notes
                            """,
                            ledger_rows_to_write,
                        )
                    if fund_updates:
                        conn.executemany(
                            "UPDATE fundamentals SET ref_price = ?, eps_ttm = ?, book_value = ? WHERE symbol = ?",
                            fund_updates,
                        )
                    if statement_pl_updates:
                        conn.executemany(
                            "UPDATE financial_statements SET profit_loss_json = ? WHERE symbol = ?",
                            statement_pl_updates,
                        )
                    if isin_updates:
                        conn.executemany(
                            "UPDATE symbols SET isin = ? WHERE symbol = ?",
                            isin_updates,
                        )

            if dirty_1d or dirty_symbols:
                self._load_universe_and_stats()
            if dirty_fundamentals:
                self._load_fundamentals()
            if dirty_statements:
                self._load_financial_statements()

            return {
                "applied": applied_summaries,
                "skipped": skipped_summaries,
                "adjusted_symbols": sorted(adjusted_symbols),
            }

    def _compute_latest_date(self) -> str | None:
        latest: str | None = None
        for info in self._universe.values():
            if info.latest_date and (latest is None or info.latest_date > latest):
                latest = info.latest_date
        return latest

    def get_health_summary(self) -> dict[str, Any]:
        """Return operational health metadata for /api/health."""
        indices_loaded = [
            sym
            for sym in INDEX_SYMBOLS
            if sym in self._ohlcv_1d and not self._ohlcv_1d[sym].empty
        ]
        stocks_loaded = sum(
            1
            for sym, info in self._universe.items()
            if info.asset_type == "stock" and sym in self._ohlcv_1d and not self._ohlcv_1d[sym].empty
        )
        timeframes_available: list[str] = []
        if self._ohlcv_1d:
            timeframes_available.extend(["1D", "1W"])
        if self._ohlcv_1h:
            timeframes_available.append("1H")

        return {
            "status": "ok" if (stocks_loaded > 0 and DEFAULT_SYMBOL in indices_loaded) else "empty",
            "universe_size": len(self._universe),
            "stocks_loaded": stocks_loaded,
            "indices_loaded": indices_loaded,
            "latest_date": self._compute_latest_date(),
            "timeframes_available": timeframes_available,
            "hourly_cached_count": len(self._ohlcv_1h),
            "bhavcopy_last_sync": self.get_meta("bhavcopy_last_sync"),
            "fundamentals_last_sync": self.get_fundamentals_last_sync(),
            "financials_last_sync": self.get_financials_last_sync(),
        }


def _normalize_yfinance_frame(raw: pd.DataFrame | None) -> pd.DataFrame:
    """Convert a yfinance single-ticker DataFrame into canonical OHLCV format."""
    if raw is None or raw.empty:
        return empty_ohlcv_df()

    df = raw.copy()
    if isinstance(df.columns, pd.MultiIndex):
        df.columns = [str(c[0]) for c in df.columns]

    df = df.reset_index()
    col_map: dict[str, str] = {}
    for col in df.columns:
        low = str(col).strip().lower()
        if low in ("date", "datetime", "index", "timestamp"):
            col_map[col] = "timestamp"
        elif low == "open":
            col_map[col] = "open"
        elif low == "high":
            col_map[col] = "high"
        elif low == "low":
            col_map[col] = "low"
        elif low == "close":
            col_map[col] = "close"
        elif low == "volume":
            col_map[col] = "volume"
    df = df.rename(columns=col_map)
    if not set(OHLCV_COLUMNS).issubset(df.columns):
        return empty_ohlcv_df()
    return _clean_ohlcv_df(df[OHLCV_COLUMNS])


_DEFAULT_STORE: MarketDataStore | None = None
_STORE_LOCK = threading.Lock()


def get_store(db_dir: Path | str | None = None) -> MarketDataStore:
    """Return the process-wide MarketDataStore singleton (or a custom dir store)."""
    if db_dir is not None:
        return MarketDataStore(db_dir=db_dir)
    global _DEFAULT_STORE
    if _DEFAULT_STORE is None:
        with _STORE_LOCK:
            if _DEFAULT_STORE is None:
                _DEFAULT_STORE = MarketDataStore()
    return _DEFAULT_STORE
