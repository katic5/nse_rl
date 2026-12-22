"""Market runtime cache and REST endpoints for health, universe, charts, and Bhavcopy refresh."""

from __future__ import annotations

import dataclasses
import json
import logging
import math
import threading
from collections.abc import Iterable
from datetime import UTC, datetime
from typing import Annotated, Any

import numpy as np
import pandas as pd
from fastapi import APIRouter, HTTPException, Query, Request

from backend.api.db import AppStateDB
from backend.api.schemas import (
    AssetType,
    CandleBar,
    ChartResponse,
    ChartStats,
    FundamentalSource,
    HealthResponse,
    IndicatorConfig,
    IndicatorPane,
    IndicatorPoint,
    IndicatorSeries,
    InstrumentType,
    MiniIndicatorSeries,
    RefreshBhavcopyResponse,
    Timeframe,
    UniverseItem,
    UniverseResponse,
    VolumePoint,
)
from backend.data import indicators as ind_calc

router = APIRouter(prefix="/api", tags=["charts"])
logger = logging.getLogger(__name__)

DEFAULT_COLORS: dict[str, str] = {
    "sma": "#38bdf8",
    "ema": "#f59e0b",
    "volume": "#64748b",
    "rsi": "#a855f7",
    "macd": "#22d3ee",
    "bb": "#94a3b8",
}

SYMBOL_ALIASES: dict[str, str] = {
    "NIFTY50": "NIFTY 50",
    "NIFTY": "NIFTY 50",
    "^NSEI": "NIFTY 50",
    "NIFTYBANK": "NIFTY BANK",
    "BANKNIFTY": "NIFTY BANK",
    "^NSEBANK": "NIFTY BANK",
    "^BSESN": "SENSEX",
    "BSE SENSEX": "SENSEX",
    "NIFTYSMLCAP50": "NIFTY SMLCAP 50",
    "NIFTY SMALLCAP 50": "NIFTY SMLCAP 50",
    "NIFTYSMALLCAP50": "NIFTY SMLCAP 50",
    "NIFTYMIDCAP50": "NIFTY MIDCAP 50",
}

MINI_BARS_DEFAULT = 45
SNAPSHOT_BARS_DEFAULT = 60

_VALID_INSTRUMENT_TYPES: frozenset[str] = frozenset({"equity", "reit", "etf", "index"})
_VALID_FUNDAMENTAL_SOURCES: frozenset[str] = frozenset(
    {"yfinance", "yfinance_bo", "screener", "hybrid", "nse_index_archive", "metadata_only"}
)
_VALID_FINANCIAL_SOURCES: frozenset[str] = frozenset({"screener", "yfinance", "none"})
_PRICE_ADJUST_MIN_SCALE = 0.65
_PRICE_ADJUST_MAX_SCALE = 1.50


def _infer_instrument_type(meta: dict[str, Any]) -> InstrumentType:
    """Classify a universe symbol as equity, reit, etf, or index."""
    asset_type = str(meta.get("asset_type") or "stock")
    isin = str(meta.get("isin") or "")
    sector = str(meta.get("sector") or "")
    name = str(meta.get("name") or "")
    try:
        from backend.data.fundamentals import classify_instrument_type

        classified = classify_instrument_type(
            asset_type=asset_type,
            isin=isin,
            sector=sector,
            name=name,
        )
        if classified in _VALID_INSTRUMENT_TYPES:
            return classified  # type: ignore[return-value]
    except (ImportError, TypeError, ValueError):
        pass

    if asset_type.strip().lower() == "index":
        return "index"
    isin_upper = isin.strip().upper()
    sector_lower = sector.strip().lower()
    name_lower = name.strip().lower()
    if isin_upper.startswith("INF") or sector_lower == "gold etf" or "etf" in sector_lower:
        return "etf"
    if (
        (len(isin_upper) >= 9 and isin_upper[7:9] == "25")
        or "reit" in name_lower
        or "real estate investment trust" in name_lower
        or "real estate trust" in name_lower
    ):
        return "reit"
    return "equity"


def _build_metadata_only_fundamental(sym: str, meta: dict[str, Any]) -> dict[str, Any]:
    """Synthesize a clean metadata_only FundamentalRecord dict from universe metadata."""
    return {
        "symbol": sym,
        "name": str(meta.get("name") or sym),
        "instrument_type": _infer_instrument_type(meta),
        "sector": str(meta.get("sector") or "Other"),
        "industry": meta.get("industry") or meta.get("sector"),
        "summary": None,
        "headquarters": None,
        "website": None,
        "market_cap_cr": None,
        "pe_ratio": None,
        "pb_ratio": None,
        "roe_pct": None,
        "debt_to_equity": None,
        "dividend_yield_pct": None,
        "eps_ttm": None,
        "profit_margin_pct": None,
        "roce_pct": None,
        "operating_margin_pct": None,
        "book_value": None,
        "sales_cagr_3y_pct": None,
        "source": "metadata_only",
        "updated_at": None,
        "price_adjusted_date": None,
        "statements": None,
    }


def _empty_financial_statements(sym: str) -> dict[str, Any]:
    return {
        "symbol": sym,
        "basis": "consolidated",
        "unit": "₹ Cr",
        "profit_loss": None,
        "balance_sheet": None,
        "cash_flow": None,
        "source": "none",
        "updated_at": None,
    }


def _normalize_financial_record(sym: str, raw: Any) -> dict[str, Any]:
    if hasattr(raw, "to_dict") and callable(raw.to_dict):
        data = dict(raw.to_dict())
    elif hasattr(raw, "model_dump") and callable(raw.model_dump):
        data = dict(raw.model_dump())
    elif isinstance(raw, dict):
        data = dict(raw)
    else:
        return _empty_financial_statements(sym)

    basis_raw = str(data.get("basis") or "consolidated").strip().lower()
    basis = "standalone" if basis_raw == "standalone" else "consolidated"
    unit = str(data.get("unit") or "₹ Cr").strip() or "₹ Cr"
    source_raw = str(data.get("source") or "screener").strip().lower()
    source = source_raw if source_raw in _VALID_FINANCIAL_SOURCES else "screener"
    return {
        "symbol": sym,
        "basis": basis,
        "unit": unit,
        "profit_loss": data.get("profit_loss") if isinstance(data.get("profit_loss"), dict) else None,
        "balance_sheet": (
            data.get("balance_sheet") if isinstance(data.get("balance_sheet"), dict) else None
        ),
        "cash_flow": data.get("cash_flow") if isinstance(data.get("cash_flow"), dict) else None,
        "source": source,
        "updated_at": str(data["updated_at"]) if data.get("updated_at") else None,
    }


def _clean_metric_float(val: Any, decimals: int = 2) -> float | None:
    if val is None or isinstance(val, bool):
        return None
    return _clean_optional_float(val, decimals=decimals)


def _record_to_public_dict(
    raw: Any,
    *,
    sym: str,
    meta: dict[str, Any],
    apply_scale_if_needed: bool = False,
    latest_date_fallback: str | None = None,
) -> dict[str, Any]:
    """Normalize a storage FundamentalRecord or dict into the 19-field API contract."""
    candidate = raw
    if apply_scale_if_needed and not isinstance(candidate, dict):
        last_close = _clean_metric_float(meta.get("last_close"), decimals=4)
        latest_date = meta.get("latest_date") or latest_date_fallback
        ref_price = _clean_metric_float(getattr(candidate, "ref_price", None), decimals=4)
        if (
            ref_price is not None
            and ref_price > 0
            and last_close is not None
            and last_close > 0
            and getattr(candidate, "price_adjusted_date", None) is None
        ):
            try:
                from backend.data.fundamentals import apply_price_adjustment

                candidate = apply_price_adjustment(candidate, last_close, latest_date)
                apply_scale_if_needed = False
            except (ImportError, TypeError, ValueError):
                pass

    if hasattr(candidate, "to_public_dict") and callable(candidate.to_public_dict):
        data = dict(candidate.to_public_dict())
        raw_ref_price = _clean_metric_float(getattr(candidate, "ref_price", None), decimals=4)
    elif dataclasses.is_dataclass(candidate) and not isinstance(candidate, type):
        data = dataclasses.asdict(candidate)
        raw_ref_price = _clean_metric_float(data.get("ref_price"), decimals=4)
    elif hasattr(candidate, "model_dump") and callable(candidate.model_dump):
        data = dict(candidate.model_dump())
        raw_ref_price = _clean_metric_float(data.get("ref_price"), decimals=4)
    else:
        data = dict(candidate)
        raw_ref_price = _clean_metric_float(data.get("ref_price"), decimals=4)

    market_cap_cr = _clean_metric_float(data.get("market_cap_cr"), decimals=1)
    pe_ratio = _clean_metric_float(data.get("pe_ratio"), decimals=2)
    pb_ratio = _clean_metric_float(data.get("pb_ratio"), decimals=2)
    roe_pct = _clean_metric_float(data.get("roe_pct"), decimals=2)
    debt_to_equity = _clean_metric_float(data.get("debt_to_equity"), decimals=2)
    dividend_yield_pct = _clean_metric_float(data.get("dividend_yield_pct"), decimals=2)
    eps_ttm = _clean_metric_float(data.get("eps_ttm"), decimals=2)
    profit_margin_pct = _clean_metric_float(data.get("profit_margin_pct"), decimals=2)
    roce_pct = _clean_metric_float(data.get("roce_pct"), decimals=2)
    operating_margin_pct = _clean_metric_float(data.get("operating_margin_pct"), decimals=2)
    book_value = _clean_metric_float(data.get("book_value"), decimals=2)
    sales_cagr_3y_pct = _clean_metric_float(data.get("sales_cagr_3y_pct"), decimals=2)
    price_adjusted_date = (
        str(data["price_adjusted_date"]) if data.get("price_adjusted_date") else None
    )

    if apply_scale_if_needed and price_adjusted_date is None:
        last_close = _clean_metric_float(meta.get("last_close"), decimals=4)
        latest_date = meta.get("latest_date") or latest_date_fallback
        if (
            raw_ref_price is not None
            and raw_ref_price > 0
            and last_close is not None
            and last_close > 0
        ):
            scale = last_close / raw_ref_price
            if _PRICE_ADJUST_MIN_SCALE <= scale <= _PRICE_ADJUST_MAX_SCALE:
                if market_cap_cr is not None:
                    market_cap_cr = round(market_cap_cr * scale, 1)
                if pe_ratio is not None:
                    pe_ratio = round(pe_ratio * scale, 2)
                if pb_ratio is not None:
                    pb_ratio = round(pb_ratio * scale, 2)
                if dividend_yield_pct is not None:
                    dividend_yield_pct = round(dividend_yield_pct / scale, 2)
                price_adjusted_date = str(latest_date) if latest_date else None

    raw_instrument_type = str(data.get("instrument_type") or "").strip().lower()
    instrument_type: InstrumentType = (
        raw_instrument_type  # type: ignore[assignment]
        if raw_instrument_type in _VALID_INSTRUMENT_TYPES
        else _infer_instrument_type(meta)
    )
    raw_source = str(data.get("source") or "metadata_only").strip().lower()
    source: FundamentalSource = (
        raw_source  # type: ignore[assignment]
        if raw_source in _VALID_FUNDAMENTAL_SOURCES
        else "metadata_only"
    )

    return {
        "symbol": sym,
        "name": str(data.get("name") or meta.get("name") or sym),
        "instrument_type": instrument_type,
        "sector": str(data.get("sector") or meta.get("sector") or "Other"),
        "industry": (
            str(data["industry"])
            if data.get("industry")
            else (str(meta["industry"]) if meta.get("industry") else None)
        ),
        "summary": str(data["summary"]) if data.get("summary") else None,
        "headquarters": str(data["headquarters"]) if data.get("headquarters") else None,
        "website": str(data["website"]) if data.get("website") else None,
        "market_cap_cr": market_cap_cr,
        "pe_ratio": pe_ratio,
        "pb_ratio": pb_ratio,
        "roe_pct": roe_pct,
        "debt_to_equity": debt_to_equity,
        "dividend_yield_pct": dividend_yield_pct,
        "eps_ttm": eps_ttm,
        "profit_margin_pct": profit_margin_pct,
        "roce_pct": roce_pct,
        "operating_margin_pct": operating_margin_pct,
        "book_value": book_value,
        "sales_cagr_3y_pct": sales_cagr_3y_pct,
        "source": source,
        "updated_at": str(data["updated_at"]) if data.get("updated_at") else None,
        "price_adjusted_date": price_adjusted_date,
        "statements": None,
    }


def _utc_now_iso() -> str:
    return datetime.now(UTC).replace(microsecond=0).isoformat().replace("+00:00", "Z")


def _clean_float(val: Any, default: float = 0.0, decimals: int = 4) -> float:
    try:
        fval = float(val)
        if math.isnan(fval) or math.isinf(fval):
            return default
        return round(fval, decimals)
    except (TypeError, ValueError):
        return default


def _clean_optional_float(val: Any, decimals: int = 4) -> float | None:
    try:
        fval = float(val)
        if math.isnan(fval) or math.isinf(fval):
            return None
        return round(fval, decimals)
    except (TypeError, ValueError):
        return None


def _extract_timestamps(df: pd.DataFrame) -> pd.DatetimeIndex:
    """Extract a DatetimeIndex from an OHLCV DataFrame regardless of index/column layout."""
    if df.empty:
        return pd.DatetimeIndex([])
    if isinstance(df.index, pd.DatetimeIndex):
        return df.index
    for col in ("timestamp", "date", "datetime", "time"):
        if col in df.columns:
            return pd.DatetimeIndex(pd.to_datetime(df[col]))
    return pd.DatetimeIndex(pd.to_datetime(df.index))


def _format_bar_time(ts: pd.Timestamp, timeframe: Timeframe) -> int | str:
    """Format a candle timestamp for TradingView lightweight-charts."""
    if timeframe == "1H":
        if ts.tzinfo is None:
            return int(ts.replace(tzinfo=UTC).timestamp())
        return int(ts.tz_convert(UTC).timestamp())
    return ts.strftime("%Y-%m-%d")


def get_window_end(df: pd.DataFrame, timeframe: Timeframe) -> str:
    """Return canonical window_end identifier for the final bar of `df`."""
    if df.empty:
        return ""
    ts = _extract_timestamps(df)[-1]
    if timeframe == "1H":
        if ts.tzinfo is not None:
            ts = ts.tz_convert(UTC).tz_localize(None)
        return ts.strftime("%Y-%m-%dT%H:%M:%S")
    return ts.strftime("%Y-%m-%d")


def slice_df_to_window_end(
    df: pd.DataFrame,
    timeframe: Timeframe,
    window_end: str | None,
) -> pd.DataFrame:
    """Slice `df` up to and including `window_end` if provided."""
    if df.empty or not window_end:
        return df
    timestamps = _extract_timestamps(df)
    try:
        target = pd.Timestamp(window_end)
    except (TypeError, ValueError):
        return df

    if timestamps.tz is not None and target.tzinfo is None:
        target = target.tz_localize(timestamps.tz)
    elif timestamps.tz is None and target.tzinfo is not None:
        target = target.tz_convert(UTC).tz_localize(None)

    if timeframe in ("1D", "1W") and len(window_end) <= 10:
        # Compare by date so intraday timestamps on daily rows never exclude the target day
        mask = timestamps.normalize() <= target.normalize()
    else:
        mask = timestamps <= target

    sliced = df.loc[mask]
    return sliced if not sliced.empty else df


def df_to_candles(
    df: pd.DataFrame,
    timeframe: Timeframe,
    tail_bars: int | None = None,
) -> list[CandleBar]:
    """Convert an OHLCV DataFrame into TradingView lightweight-charts candles."""
    if df.empty:
        return []
    sub = df.iloc[-tail_bars:] if (tail_bars is not None and tail_bars > 0) else df
    timestamps = _extract_timestamps(sub)
    opens = sub["open"].to_numpy(dtype=float)
    highs = sub["high"].to_numpy(dtype=float)
    lows = sub["low"].to_numpy(dtype=float)
    closes = sub["close"].to_numpy(dtype=float)
    volumes = (
        sub["volume"].to_numpy(dtype=float)
        if "volume" in sub.columns
        else np.zeros(len(sub), dtype=float)
    )

    candles: list[CandleBar] = []
    for i in range(len(sub)):
        o = _clean_float(opens[i], decimals=2)
        h = _clean_float(highs[i], decimals=2)
        low_v = _clean_float(lows[i], decimals=2)
        c = _clean_float(closes[i], decimals=2)
        v = _clean_float(volumes[i], decimals=2)
        candles.append(
            CandleBar(
                time=_format_bar_time(timestamps[i], timeframe),
                open=o,
                high=h,
                low=low_v,
                close=c,
                volume=v,
            )
        )
    return candles


def _indicator_pane(indicator_type: str) -> IndicatorPane:
    if indicator_type == "volume":
        return "volume"
    if indicator_type == "rsi":
        return "rsi"
    if indicator_type == "macd":
        return "macd"
    return "main"


def _normalize_indicator_configs(
    active_indicators: list[IndicatorConfig],
) -> list[IndicatorConfig]:
    """Ensure every visible indicator config has canonical id, label, and color."""
    normalized: list[IndicatorConfig] = []
    for ind in active_indicators:
        if not ind.visible:
            continue
        cid = ind.canonical_id()
        label = ind.display_label()
        color = ind.color or DEFAULT_COLORS.get(ind.type, "#38bdf8")
        normalized.append(
            ind.model_copy(update={"id": cid, "label": label, "color": color})
        )
    return normalized


def compute_chart_indicators(
    df: pd.DataFrame,
    timeframe: Timeframe,
    active_indicators: list[IndicatorConfig],
    tail_bars: int | None = None,
) -> list[IndicatorSeries]:
    """Compute active indicator series on full history, then slice to `tail_bars`."""
    if df.empty or not active_indicators:
        return []

    configs = _normalize_indicator_configs(active_indicators)
    if not configs:
        return []

    sub = df.iloc[-tail_bars:] if (tail_bars is not None and tail_bars > 0) else df
    sub_idx = sub.index
    timestamps = _extract_timestamps(sub)
    bar_times = [_format_bar_time(ts, timeframe) for ts in timestamps]
    opens = sub["open"].to_numpy(dtype=float)
    closes = sub["close"].to_numpy(dtype=float)

    results: list[IndicatorSeries] = []
    for cfg in configs:
        computed = ind_calc.compute_indicator(df, cfg.type, dict(cfg.params))
        pane = _indicator_pane(cfg.type)
        lines: dict[str, list[IndicatorPoint]] = {}
        histogram: list[VolumePoint] = []

        if cfg.type in ("sma", "ema"):
            vals = computed["value"].loc[sub_idx].to_numpy(dtype=float)
            lines["value"] = [
                IndicatorPoint(time=bar_times[i], value=_clean_optional_float(vals[i], 2))
                for i in range(len(bar_times))
            ]
        elif cfg.type == "rsi":
            vals = computed["value"].loc[sub_idx].to_numpy(dtype=float)
            lines["rsi"] = [
                IndicatorPoint(time=bar_times[i], value=_clean_optional_float(vals[i], 2))
                for i in range(len(bar_times))
            ]
        elif cfg.type == "bb":
            for key in ("upper", "middle", "lower"):
                vals = computed[key].loc[sub_idx].to_numpy(dtype=float)
                lines[key] = [
                    IndicatorPoint(time=bar_times[i], value=_clean_optional_float(vals[i], 2))
                    for i in range(len(bar_times))
                ]
        elif cfg.type == "macd":
            for key in ("macd", "signal"):
                vals = computed[key].loc[sub_idx].to_numpy(dtype=float)
                lines[key] = [
                    IndicatorPoint(time=bar_times[i], value=_clean_optional_float(vals[i], 4))
                    for i in range(len(bar_times))
                ]
            hist_vals = computed["histogram"].loc[sub_idx].to_numpy(dtype=float)
            for i in range(len(bar_times)):
                val = _clean_optional_float(hist_vals[i], 4)
                color = "#22c55e88" if (val is not None and val >= 0) else "#ef444488"
                histogram.append(VolumePoint(time=bar_times[i], value=val, color=color))
        elif cfg.type == "volume":
            vol_vals = computed["volume"].loc[sub_idx].to_numpy(dtype=float)
            ma_vals = computed["volume_ma"].loc[sub_idx].to_numpy(dtype=float)
            lines["vol_ma"] = [
                IndicatorPoint(time=bar_times[i], value=_clean_optional_float(ma_vals[i], 2))
                for i in range(len(bar_times))
            ]
            for i in range(len(bar_times)):
                val = _clean_optional_float(vol_vals[i], 2)
                is_up = closes[i] >= opens[i]
                color = "#22c55e70" if is_up else "#ef444470"
                histogram.append(VolumePoint(time=bar_times[i], value=val, color=color))

        results.append(
            IndicatorSeries(
                id=cfg.id or cfg.canonical_id(),
                type=cfg.type,
                label=cfg.label or cfg.display_label(),
                pane=pane,
                params=dict(cfg.params),
                color=cfg.color,
                lines=lines,
                histogram=histogram,
            )
        )
    return results


def compute_mini_indicators(
    df: pd.DataFrame,
    active_indicators: list[IndicatorConfig],
    tail_bars: int = MINI_BARS_DEFAULT,
) -> list[MiniIndicatorSeries]:
    """Compute compact 1:1 aligned indicator overlays for mini-chart previews."""
    if df.empty or not active_indicators:
        return []

    configs = _normalize_indicator_configs(active_indicators)
    if not configs:
        return []

    sub_idx = df.index[-tail_bars:] if tail_bars > 0 else df.index
    output: list[MiniIndicatorSeries] = []

    def _to_list(series: pd.Series, decimals: int = 2) -> list[float | None]:
        arr = series.loc[sub_idx].to_numpy(dtype=float)
        return [_clean_optional_float(v, decimals) for v in arr]

    def _last_non_null(values: list[float | None]) -> float | None:
        for v in reversed(values):
            if v is not None:
                return v
        return None

    for cfg in configs:
        computed = ind_calc.compute_indicator(df, cfg.type, dict(cfg.params))
        pane = _indicator_pane(cfg.type)

        if cfg.type in ("sma", "ema", "rsi"):
            vals = _to_list(computed["value"], 2)
            output.append(
                MiniIndicatorSeries(
                    id=cfg.id or cfg.canonical_id(),
                    type=cfg.type,
                    label=cfg.label or cfg.display_label(),
                    pane=pane,
                    color=cfg.color,
                    values=vals,
                    latest_value=_last_non_null(vals),
                )
            )
        elif cfg.type == "volume":
            vals = _to_list(computed["volume"], 2)
            vol_ma = _to_list(computed["volume_ma"], 2)
            rel_vol = _to_list(computed["rel_volume"], 2)
            output.append(
                MiniIndicatorSeries(
                    id=cfg.id or cfg.canonical_id(),
                    type=cfg.type,
                    label=cfg.label or cfg.display_label(),
                    pane=pane,
                    color=cfg.color,
                    values=vals,
                    extra_lines={"vol_ma": vol_ma, "rel_volume": rel_vol},
                    latest_value=_last_non_null(rel_vol),
                )
            )
        elif cfg.type == "macd":
            macd_vals = _to_list(computed["macd"], 4)
            sig_vals = _to_list(computed["signal"], 4)
            hist_vals = _to_list(computed["histogram"], 4)
            output.append(
                MiniIndicatorSeries(
                    id=cfg.id or cfg.canonical_id(),
                    type=cfg.type,
                    label=cfg.label or cfg.display_label(),
                    pane=pane,
                    color=cfg.color,
                    values=macd_vals,
                    extra_lines={"signal": sig_vals, "histogram": hist_vals},
                    latest_value=_last_non_null(hist_vals),
                )
            )
        elif cfg.type == "bb":
            mid_vals = _to_list(computed["middle"], 2)
            up_vals = _to_list(computed["upper"], 2)
            low_vals = _to_list(computed["lower"], 2)
            pct_b = _to_list(computed["pct_b"], 3)
            output.append(
                MiniIndicatorSeries(
                    id=cfg.id or cfg.canonical_id(),
                    type=cfg.type,
                    label=cfg.label or cfg.display_label(),
                    pane=pane,
                    color=cfg.color,
                    values=mid_vals,
                    extra_lines={"upper": up_vals, "lower": low_vals},
                    latest_value=_last_non_null(pct_b),
                )
            )
    return output


def compute_chart_stats(
    df: pd.DataFrame,
    timeframe: Timeframe,
    daily_df: pd.DataFrame | None = None,
) -> ChartStats:
    """Compute price change, 52W high/low proximity, and relative volume statistics."""
    if df.empty:
        return ChartStats(
            last_close=0.0,
            prev_close=0.0,
            change=0.0,
            change_pct=0.0,
            high_52w=0.0,
            low_52w=0.0,
            near_52w_high_pct=0.0,
            volume=0.0,
            avg_volume_20=0.0,
            rel_volume=1.0,
        )

    closes = df["close"].astype(float)
    last_close = _clean_float(closes.iloc[-1], decimals=2)
    prev_close = _clean_float(closes.iloc[-2], decimals=2) if len(closes) >= 2 else last_close
    change = round(last_close - prev_close, 2)
    change_pct = round((change / prev_close) * 100.0, 2) if prev_close > 0 else 0.0

    ref_df = daily_df if (daily_df is not None and not daily_df.empty) else df
    ref_tf = "1D" if (daily_df is not None and not daily_df.empty) else timeframe
    metrics_52w = ind_calc.high_52w_metrics(ref_df, window=ind_calc.default_52w_window(ref_tf))
    high_52w = _clean_float(metrics_52w["high_52w"].iloc[-1], default=last_close, decimals=2)
    low_52w = _clean_float(metrics_52w["low_52w"].iloc[-1], default=last_close, decimals=2)
    if high_52w > 0:
        near_52w_high_pct = round(((last_close / high_52w) - 1.0) * 100.0, 2)
    else:
        near_52w_high_pct = 0.0

    vol_data = ind_calc.volume_metrics(df, ma_period=20)
    last_vol = _clean_float(vol_data["volume"].iloc[-1], default=0.0, decimals=2)
    avg_vol = _clean_float(vol_data["volume_ma"].iloc[-1], default=0.0, decimals=2)
    rel_vol = _clean_float(vol_data["rel_volume"].iloc[-1], default=1.0, decimals=2)

    return ChartStats(
        last_close=last_close,
        prev_close=prev_close,
        change=change,
        change_pct=change_pct,
        high_52w=high_52w,
        low_52w=low_52w,
        near_52w_high_pct=near_52w_high_pct,
        volume=last_vol,
        avg_volume_20=avg_vol,
        rel_volume=rel_vol,
    )


class MarketRuntime:
    """In-memory market data and ML feature cache shared across API routers."""

    def __init__(
        self,
        db: AppStateDB,
        storage: Any | None = None,
        engine: Any | None = None,
    ) -> None:
        self.db = db
        self._storage = storage
        self._engine = engine
        self._lock = threading.RLock()

        self.universe_meta: dict[str, dict[str, Any]] = {}
        self.ohlcv_cache: dict[tuple[Timeframe, str], pd.DataFrame] = {}
        self.fundamentals_cache: dict[str, dict[str, Any]] = {}
        self.financials_cache: dict[str, dict[str, Any]] = {}
        self.feature_cache: Any = None
        self.timeframes_available: list[Timeframe] = ["1D", "1W", "1H"]
        self.latest_date: str | None = None
        self.bhavcopy_last_sync: str | None = db.get_meta("bhavcopy_last_sync")
        self.fundamentals_last_sync: str | None = None
        self.financials_last_sync: str | None = None
        self.cache_ready: bool = False

    def _resolve_storage(self) -> Any:
        if self._storage is not None:
            return self._storage
        try:
            from backend.data import storage as storage_mod

            if hasattr(storage_mod, "get_store"):
                self._storage = storage_mod.get_store()
            elif hasattr(storage_mod, "MarketDataStore"):
                self._storage = storage_mod.MarketDataStore()
            else:
                self._storage = storage_mod
        except (ImportError, OSError, RuntimeError) as exc:
            logger.warning("Failed to resolve market storage: %s", exc)
            self._storage = None
        return self._storage

    def _resolve_engine(self) -> Any:
        if self._engine is not None:
            return self._engine
        try:
            from backend import engine as engine_mod

            self._engine = engine_mod
        except (ImportError, RuntimeError) as exc:
            logger.warning("Failed to resolve ML engine: %s", exc)
            self._engine = None
        return self._engine

    def normalize_symbol(self, raw_symbol: str) -> str:
        """Normalize incoming symbol strings and common benchmark index aliases."""
        cleaned = " ".join(raw_symbol.strip().upper().split())
        if cleaned in self.universe_meta:
            return cleaned
        canonical = ""
        try:
            from backend.data.storage import normalize_symbol as storage_normalize

            canonical = storage_normalize(raw_symbol)
            if canonical in self.universe_meta:
                return canonical
        except (ImportError, ValueError, TypeError):
            canonical = ""
        stripped = cleaned.removesuffix(".NS").removesuffix(".BO")
        if stripped in self.universe_meta:
            return stripped
        alias = SYMBOL_ALIASES.get(
            stripped.replace(" ", ""),
            SYMBOL_ALIASES.get(
                stripped,
                SYMBOL_ALIASES.get(cleaned.replace(" ", ""), SYMBOL_ALIASES.get(cleaned)),
            ),
        )
        if alias and alias in self.universe_meta:
            return alias
        return canonical or alias or stripped

    def warm_caches(self) -> None:
        """Pre-warm universe metadata, OHLCV tables, fundamentals, and candlestick features."""
        with self._lock:
            storage = self._resolve_storage()
            if storage is None:
                self.cache_ready = False
                return

            self.universe_meta.clear()
            self.ohlcv_cache.clear()
            self.fundamentals_cache.clear()
            self.financials_cache.clear()
            self.fundamentals_last_sync = None
            self.financials_last_sync = None
            self.clear_feature_caches()

            # Load universe metadata
            universe_rows = self._load_universe_from_storage(storage)
            for row in universe_rows:
                sym = str(row["symbol"]).strip().upper()
                self.universe_meta[sym] = {
                    "symbol": sym,
                    "name": str(row.get("name") or sym),
                    "sector": str(row.get("sector") or row.get("industry") or "Other"),
                    "industry": row.get("industry") or row.get("sector"),
                    "asset_type": "index" if str(row.get("asset_type", "")).lower() == "index" else "stock",
                    "isin": str(row.get("isin") or ""),
                    "last_close": _clean_float(row.get("last_close"), 0.0, 2),
                    "change_pct": _clean_float(row.get("change_pct"), 0.0, 2),
                    "high_52w": _clean_optional_float(row.get("high_52w"), 2),
                    "low_52w": _clean_optional_float(row.get("low_52w"), 2),
                    "near_52w_high_pct": _clean_float(row.get("near_52w_high_pct"), 0.0, 2),
                    "latest_date": row.get("latest_date"),
                }

            # Pre-load 1D, 1W, and cached 1H OHLCV
            for tf in ("1D", "1W", "1H"):
                frames = self._load_all_ohlcv_from_storage(storage, tf)  # type: ignore[arg-type]
                for sym, df in frames.items():
                    norm_sym = sym.strip().upper()
                    if df is not None and not df.empty:
                        self.ohlcv_cache[(tf, norm_sym)] = df  # type: ignore[index]

            # Fill in missing summary metrics and latest_date from 1D data
            latest_ts: pd.Timestamp | None = None
            for sym, meta in self.universe_meta.items():
                daily_df = self.ohlcv_cache.get(("1D", sym))
                if daily_df is not None and not daily_df.empty:
                    stats = compute_chart_stats(daily_df, "1D")
                    meta["last_close"] = stats.last_close
                    meta["change_pct"] = stats.change_pct
                    meta["high_52w"] = stats.high_52w
                    meta["low_52w"] = stats.low_52w
                    meta["near_52w_high_pct"] = stats.near_52w_high_pct
                    ts = _extract_timestamps(daily_df)[-1]
                    meta["latest_date"] = ts.strftime("%Y-%m-%d")
                    if latest_ts is None or ts > latest_ts:
                        latest_ts = ts

            if latest_ts is not None:
                self.latest_date = latest_ts.strftime("%Y-%m-%d")
            elif hasattr(storage, "get_latest_date"):
                self.latest_date = storage.get_latest_date()

            if hasattr(storage, "get_health_summary"):
                try:
                    summary = storage.get_health_summary()
                    if self.bhavcopy_last_sync is None:
                        self.bhavcopy_last_sync = summary.get("bhavcopy_last_sync")
                    if self.latest_date is None:
                        self.latest_date = summary.get("latest_date")
                    if summary.get("fundamentals_last_sync") is not None:
                        self.fundamentals_last_sync = str(summary["fundamentals_last_sync"])
                    if summary.get("financials_last_sync") is not None:
                        self.financials_last_sync = str(summary["financials_last_sync"])
                except (OSError, RuntimeError, ValueError, KeyError) as exc:
                    logger.warning("Could not read storage health summary: %s", exc)
            elif self.bhavcopy_last_sync is None and hasattr(storage, "get_last_sync"):
                self.bhavcopy_last_sync = storage.get_last_sync()

            if self.fundamentals_last_sync is None:
                self.fundamentals_last_sync = self._read_fundamentals_last_sync(storage)
            if self.financials_last_sync is None:
                self.financials_last_sync = self._read_financials_last_sync(storage)

            self._load_fundamentals_cache(storage)
            self._load_financials_cache(storage)
            self._warm_engine_features()
            self.cache_ready = len(self.universe_meta) > 0

    def _load_universe_from_storage(self, storage: Any) -> list[dict[str, Any]]:
        if hasattr(storage, "get_universe"):
            raw = storage.get_universe()
        elif hasattr(storage, "list_universe"):
            raw = storage.list_universe()
        else:
            return []

        if isinstance(raw, pd.DataFrame):
            return raw.to_dict(orient="records")
        if isinstance(raw, list):
            rows: list[dict[str, Any]] = []
            for item in raw:
                if dataclasses.is_dataclass(item) and not isinstance(item, type):
                    rows.append(dataclasses.asdict(item))
                elif hasattr(item, "model_dump"):
                    rows.append(item.model_dump())
                else:
                    rows.append(dict(item))
            return rows
        return []

    def _load_all_ohlcv_from_storage(
        self,
        storage: Any,
        timeframe: Timeframe,
    ) -> dict[str, pd.DataFrame]:
        if hasattr(storage, "load_all_ohlcv"):
            try:
                return dict(storage.load_all_ohlcv(timeframe=timeframe))
            except TypeError:
                return dict(storage.load_all_ohlcv(timeframe))
        if hasattr(storage, "get_all_ohlcv"):
            try:
                return dict(storage.get_all_ohlcv(timeframe=timeframe))
            except TypeError:
                return dict(storage.get_all_ohlcv(timeframe))
        return {}

    def _get_or_create_feature_cache(self) -> Any:
        if self.feature_cache is None:
            from backend.engine.features import UniverseFeatureCache

            self.feature_cache = UniverseFeatureCache()
        return self.feature_cache

    def _build_universe_entries(self, timeframe: Timeframe) -> list[Any]:
        from backend.engine.features import UniverseEntry

        entries: list[UniverseEntry] = []
        tf_frames = self.get_timeframe_frames(timeframe)
        for sym, df in tf_frames.items():
            if len(df) < 5:
                continue
            meta = self.universe_meta.get(sym, {})
            entries.append(
                UniverseEntry(
                    symbol=sym,
                    name=str(meta.get("name") or sym),
                    sector=str(meta.get("sector") or "Other"),
                    industry=meta.get("industry") or meta.get("sector"),
                    asset_type=str(meta.get("asset_type") or "stock"),
                    df=df,
                )
            )
        return entries

    def ensure_feature_index(self, timeframe: Timeframe) -> Any:
        """Return a warmed UniverseFeatureCache with `timeframe` ready."""
        with self._lock:
            cache = self._get_or_create_feature_cache()
            existing = cache.get_timeframe_index(timeframe)
            if existing is not None and len(existing.bases) > 0:
                return cache
            entries = self._build_universe_entries(timeframe)
            if entries:
                cache.build_timeframe(timeframe=timeframe, entries=entries)
            return cache

    def _warm_engine_features(self) -> None:
        """Build cached candlestick feature matrices via backend.engine.features."""
        try:
            cache = self._get_or_create_feature_cache()
        except ImportError as exc:
            logger.warning("Engine feature cache unavailable: %s", exc)
            return
        for tf in ("1D", "1W", "1H"):
            entries = self._build_universe_entries(tf)  # type: ignore[arg-type]
            if entries:
                cache.build_timeframe(timeframe=tf, entries=entries)

    def get_timeframe_frames(self, timeframe: Timeframe) -> dict[str, pd.DataFrame]:
        """Return all cached OHLCV DataFrames for a timeframe."""
        with self._lock:
            return {
                sym: df
                for (tf, sym), df in self.ohlcv_cache.items()
                if tf == timeframe and not df.empty
            }

    def get_ohlcv(self, symbol: str, timeframe: Timeframe) -> pd.DataFrame | None:
        """Fetch OHLCV DataFrame from memory cache or lazily from storage (for 1H on-demand)."""
        norm_sym = self.normalize_symbol(symbol)
        with self._lock:
            cached = self.ohlcv_cache.get((timeframe, norm_sym))
            if cached is not None and not cached.empty:
                return cached

        storage = self._resolve_storage()
        if storage is None:
            return None

        df: pd.DataFrame | None = None
        if hasattr(storage, "get_ohlcv"):
            try:
                df = storage.get_ohlcv(norm_sym, timeframe=timeframe)
            except TypeError:
                df = storage.get_ohlcv(norm_sym, timeframe)
        elif hasattr(storage, "load_ohlcv"):
            try:
                df = storage.load_ohlcv(norm_sym, timeframe=timeframe)
            except TypeError:
                df = storage.load_ohlcv(norm_sym, timeframe)

        if df is not None and not df.empty:
            with self._lock:
                self.ohlcv_cache[(timeframe, norm_sym)] = df
                if self.feature_cache is not None and hasattr(self.feature_cache, "invalidate"):
                    self.feature_cache.invalidate(timeframe)
            return df
        return None

    def get_symbol_meta(self, symbol: str) -> dict[str, Any] | None:
        norm_sym = self.normalize_symbol(symbol)
        with self._lock:
            return self.universe_meta.get(norm_sym)

    def _read_fundamentals_last_sync(self, storage: Any) -> str | None:
        if storage is None:
            return None
        if hasattr(storage, "get_fundamentals_last_sync"):
            try:
                val = storage.get_fundamentals_last_sync()
                if val:
                    return str(val)
            except (OSError, RuntimeError, ValueError, KeyError) as exc:
                logger.warning("Could not read fundamentals_last_sync: %s", exc)
        if hasattr(storage, "get_health_summary"):
            try:
                summary = storage.get_health_summary()
                val = summary.get("fundamentals_last_sync")
                if val:
                    return str(val)
            except (OSError, RuntimeError, ValueError, KeyError):
                pass
        if hasattr(storage, "get_meta"):
            try:
                val = storage.get_meta("fundamentals_last_sync")
                if val:
                    return str(val)
            except (OSError, RuntimeError, ValueError, KeyError):
                pass
        return None

    def get_fundamentals_last_sync(self) -> str | None:
        """Return ISO-8601 UTC timestamp of the last fundamentals refresh, if known."""
        with self._lock:
            if self.fundamentals_last_sync is not None:
                return self.fundamentals_last_sync
            storage = self._resolve_storage()
            if storage is not None:
                self.fundamentals_last_sync = self._read_fundamentals_last_sync(storage)
            return self.fundamentals_last_sync

    def _load_fundamentals_cache(self, storage: Any) -> None:
        """Load and normalize fundamentals records into memory with daily price scaling."""
        raw_map: dict[str, Any] = {}
        storage_applied_scale = False
        if storage is not None and hasattr(storage, "get_all_fundamentals"):
            try:
                raw_map = dict(storage.get_all_fundamentals(apply_daily_price_scale=True))
                storage_applied_scale = True
            except TypeError:
                try:
                    raw_map = dict(storage.get_all_fundamentals())
                except (OSError, RuntimeError, ValueError, KeyError) as exc:
                    logger.warning("Could not load fundamentals from storage: %s", exc)
            except (OSError, RuntimeError, ValueError, KeyError) as exc:
                logger.warning("Could not load fundamentals from storage: %s", exc)

        cache: dict[str, dict[str, Any]] = {}
        for sym, meta in self.universe_meta.items():
            raw = raw_map.get(sym)
            row_scaled = storage_applied_scale
            if raw is None and not raw_map and storage is not None and hasattr(storage, "get_fundamentals"):
                try:
                    raw = storage.get_fundamentals(sym, apply_daily_price_scale=True)
                    row_scaled = True
                except TypeError:
                    try:
                        raw = storage.get_fundamentals(sym)
                        row_scaled = False
                    except (OSError, RuntimeError, ValueError, KeyError):
                        raw = None
                except (OSError, RuntimeError, ValueError, KeyError):
                    raw = None

            if raw is not None:
                cache[sym] = _record_to_public_dict(
                    raw,
                    sym=sym,
                    meta=meta,
                    apply_scale_if_needed=not row_scaled,
                    latest_date_fallback=self.latest_date,
                )
            else:
                cache[sym] = _build_metadata_only_fundamental(sym, meta)

        self.fundamentals_cache = cache

    def _ensure_fundamentals_cache_locked(self) -> None:
        if not self.fundamentals_cache and self.universe_meta:
            storage = self._resolve_storage()
            self._load_fundamentals_cache(storage)
            if self.fundamentals_last_sync is None and storage is not None:
                self.fundamentals_last_sync = self._read_fundamentals_last_sync(storage)

    def _read_financials_last_sync(self, storage: Any) -> str | None:
        if storage is None:
            return None
        if hasattr(storage, "get_financials_last_sync"):
            try:
                val = storage.get_financials_last_sync()
                if val:
                    return str(val)
            except (OSError, RuntimeError, ValueError, KeyError) as exc:
                logger.warning("Could not read financials_last_sync: %s", exc)
        if hasattr(storage, "get_meta"):
            try:
                val = storage.get_meta("financials_last_sync")
                if val:
                    return str(val)
            except (OSError, RuntimeError, ValueError, KeyError):
                pass
        return None

    def get_financials_last_sync(self) -> str | None:
        """Return ISO-8601 UTC timestamp of the last financial statements refresh, if known."""
        with self._lock:
            if self.financials_last_sync is not None:
                return self.financials_last_sync
            storage = self._resolve_storage()
            if storage is not None:
                self.financials_last_sync = self._read_financials_last_sync(storage)
            return self.financials_last_sync

    def _load_financials_cache(self, storage: Any) -> None:
        """Load stored 5-year financial statement bundles into memory."""
        raw_map: dict[str, Any] = {}
        if storage is not None and hasattr(storage, "get_all_financial_statements"):
            try:
                raw_map = dict(storage.get_all_financial_statements())
            except (OSError, RuntimeError, ValueError, KeyError) as exc:
                logger.warning("Could not load financial statements from storage: %s", exc)

        cache: dict[str, dict[str, Any]] = {}
        for raw_sym, raw_val in raw_map.items():
            norm_sym = self.normalize_symbol(str(raw_sym))
            if raw_val is not None:
                cache[norm_sym] = _normalize_financial_record(norm_sym, raw_val)
        self.financials_cache = cache

    def _ensure_financials_cache_locked(self) -> None:
        if not self.financials_cache and self.universe_meta:
            storage = self._resolve_storage()
            if storage is not None and hasattr(storage, "get_all_financial_statements"):
                self._load_financials_cache(storage)
                if self.financials_last_sync is None:
                    self.financials_last_sync = self._read_financials_last_sync(storage)

    def get_fundamentals(
        self,
        symbol: str,
        *,
        include_statements: bool = True,
    ) -> dict[str, Any]:
        """Return normalized public fundamental record for one known universe symbol."""
        norm_sym = self.normalize_symbol(symbol)
        with self._lock:
            if norm_sym not in self.universe_meta:
                raise KeyError(f"Unknown symbol: {symbol}")
            self._ensure_fundamentals_cache_locked()
            cached = self.fundamentals_cache.get(norm_sym)
            if cached is not None:
                out = dict(cached)
            else:
                fallback = _build_metadata_only_fundamental(norm_sym, self.universe_meta[norm_sym])
                self.fundamentals_cache[norm_sym] = fallback
                out = dict(fallback)
            if include_statements:
                self._ensure_financials_cache_locked()
                stmt = self.financials_cache.get(norm_sym)
                out["statements"] = dict(stmt) if stmt is not None else None
            else:
                out["statements"] = None
            return out

    def get_all_fundamentals(
        self,
        symbols: Iterable[str] | str | None = None,
        *,
        include_statements: bool = False,
    ) -> dict[str, Any]:
        """Return a FundamentalsBundleResponse-compatible dict for all or selected symbols."""
        with self._lock:
            self._ensure_fundamentals_cache_locked()
            if include_statements:
                self._ensure_financials_cache_locked()
            items: dict[str, dict[str, Any]] = {}

            filter_list: list[str] | None
            if symbols is None:
                filter_list = None
            elif isinstance(symbols, str):
                parsed = [part.strip() for part in symbols.split(",") if part.strip()]
                filter_list = parsed if parsed else None
            else:
                filter_list = [str(part).strip() for part in symbols if str(part).strip()]

            if filter_list is None:
                for sym, meta in self.universe_meta.items():
                    rec = self.fundamentals_cache.get(sym)
                    if rec is None:
                        rec = _build_metadata_only_fundamental(sym, meta)
                        self.fundamentals_cache[sym] = rec
                    row_out = dict(rec)
                    if include_statements:
                        stmt = self.financials_cache.get(sym)
                        row_out["statements"] = dict(stmt) if stmt is not None else None
                    else:
                        row_out["statements"] = None
                    items[sym] = row_out
            else:
                for raw_sym in filter_list:
                    norm_sym = self.normalize_symbol(raw_sym)
                    if norm_sym in items or norm_sym not in self.universe_meta:
                        continue
                    rec = self.fundamentals_cache.get(norm_sym)
                    if rec is None:
                        rec = _build_metadata_only_fundamental(norm_sym, self.universe_meta[norm_sym])
                        self.fundamentals_cache[norm_sym] = rec
                    row_out = dict(rec)
                    if include_statements:
                        stmt = self.financials_cache.get(norm_sym)
                        row_out["statements"] = dict(stmt) if stmt is not None else None
                    else:
                        row_out["statements"] = None
                    items[norm_sym] = row_out

            return {
                "version": 1,
                "generated_at": _utc_now_iso(),
                "fundamentals_last_sync": self.get_fundamentals_last_sync(),
                "count": len(items),
                "items": items,
            }

    def get_financials(self, symbol: str) -> dict[str, Any]:
        """Return 5-year financial statements for one known universe symbol."""
        norm_sym = self.normalize_symbol(symbol)
        with self._lock:
            if norm_sym not in self.universe_meta:
                raise KeyError(f"Unknown symbol: {symbol}")
            self._ensure_financials_cache_locked()
            cached = self.financials_cache.get(norm_sym)
            if cached is not None:
                return dict(cached)
            return _empty_financial_statements(norm_sym)

    def get_all_financials(
        self,
        symbols: Iterable[str] | str | None = None,
    ) -> dict[str, Any]:
        """Return a FinancialsBundleResponse-compatible dict for all or selected symbols."""
        with self._lock:
            self._ensure_financials_cache_locked()
            items: dict[str, dict[str, Any]] = {}

            filter_list: list[str] | None
            if symbols is None:
                filter_list = None
            elif isinstance(symbols, str):
                parsed = [part.strip() for part in symbols.split(",") if part.strip()]
                filter_list = parsed if parsed else None
            else:
                filter_list = [str(part).strip() for part in symbols if str(part).strip()]

            if filter_list is None:
                for sym in self.universe_meta:
                    stmt = self.financials_cache.get(sym)
                    if stmt is not None:
                        items[sym] = dict(stmt)
                for sym, stmt in self.financials_cache.items():
                    if sym not in items:
                        items[sym] = dict(stmt)
            else:
                for raw_sym in filter_list:
                    norm_sym = self.normalize_symbol(raw_sym)
                    if norm_sym in items or norm_sym not in self.universe_meta:
                        continue
                    stmt = self.financials_cache.get(norm_sym)
                    if stmt is not None:
                        items[norm_sym] = dict(stmt)

            return {
                "version": 1,
                "generated_at": _utc_now_iso(),
                "financials_last_sync": self.get_financials_last_sync(),
                "count": len(items),
                "items": items,
            }

    def clear_feature_caches(self) -> None:
        with self._lock:
            if self.feature_cache is not None and hasattr(self.feature_cache, "invalidate"):
                self.feature_cache.invalidate()

    def refresh_bhavcopy(self) -> RefreshBhavcopyResponse:
        """Invoke NSE Bhavcopy sync, clear caches, and reload market data."""
        synced_at = _utc_now_iso()
        updated_symbols = 0
        status_val: str = "ok"
        message = "Refreshed market data."

        try:
            from backend.data import bhavcopy as bhavcopy_mod  # type: ignore[import-not-found]

            refresh_fn = (
                getattr(bhavcopy_mod, "refresh_latest_bhavcopy", None)
                or getattr(bhavcopy_mod, "sync_latest_bhavcopy", None)
                or getattr(bhavcopy_mod, "update_from_bhavcopy", None)
                or getattr(bhavcopy_mod, "refresh_bhavcopy", None)
            )
            if refresh_fn is None:
                status_val = "partial"
                message = "Bhavcopy refresh helper not exposed; cleared and reloaded local caches."
            else:
                storage = self._resolve_storage()
                try:
                    res = refresh_fn(store=storage)
                except TypeError:
                    res = refresh_fn()
                if isinstance(res, dict):
                    updated_symbols = int(
                        res.get("updated_symbols", res.get("rows_updated", res.get("count", 0)))
                    )
                    status_val = str(res.get("status", "ok"))
                    if status_val not in ("ok", "partial", "error"):
                        status_val = "ok"
                    message = str(res.get("message", message))
                    if res.get("synced_at"):
                        synced_at = str(res["synced_at"])
                elif isinstance(res, int):
                    updated_symbols = res
                    message = f"Updated {updated_symbols} symbols from NSE Bhavcopy."
        except (ImportError, OSError, RuntimeError, ValueError) as exc:
            status_val = "partial"
            message = f"Bhavcopy network fetch skipped or failed ({exc}); reloaded cached data."

        storage = self._resolve_storage()
        if storage is not None and hasattr(storage, "reload"):
            try:
                storage.reload()
            except (OSError, RuntimeError) as exc:
                logger.warning("Storage reload failed after Bhavcopy refresh: %s", exc)

        self.clear_feature_caches()
        self.warm_caches()
        self.bhavcopy_last_sync = synced_at
        self.db.set_meta("bhavcopy_last_sync", synced_at)

        return RefreshBhavcopyResponse(
            status=status_val,  # type: ignore[arg-type]
            updated_symbols=updated_symbols,
            latest_date=self.latest_date,
            message=message,
            synced_at=synced_at,
        )


def _get_runtime(request: Request) -> MarketRuntime:
    return request.app.state.runtime


def _parse_indicators_query(indicators: str | None) -> list[IndicatorConfig]:
    if not indicators or not indicators.strip():
        return []
    try:
        raw = json.loads(indicators)
    except json.JSONDecodeError as exc:
        raise HTTPException(
            status_code=400,
            detail=f"Invalid JSON in 'indicators' query parameter: {exc.msg}",
        ) from exc
    if not isinstance(raw, list):
        raise HTTPException(
            status_code=400,
            detail="'indicators' query parameter must be a JSON array.",
        )
    try:
        return [IndicatorConfig.model_validate(item) for item in raw]
    except Exception as exc:
        raise HTTPException(
            status_code=400,
            detail=f"Invalid indicator configuration: {exc}",
        ) from exc


@router.get("/health", response_model=HealthResponse)
def get_health(request: Request) -> HealthResponse:
    """Return service status, loaded universe counts, indices, and sync timestamps."""
    runtime = _get_runtime(request)
    indices = sorted(
        sym for sym, meta in runtime.universe_meta.items() if meta["asset_type"] == "index"
    )
    stocks_loaded = sum(
        1 for meta in runtime.universe_meta.values() if meta["asset_type"] == "stock"
    )
    status_val = "ok" if runtime.cache_ready else "degraded"
    return HealthResponse(
        status=status_val,
        universe_size=len(runtime.universe_meta),
        stocks_loaded=stocks_loaded,
        indices_loaded=indices,
        latest_date=runtime.latest_date,
        timeframes_available=runtime.timeframes_available,
        bhavcopy_last_sync=runtime.bhavcopy_last_sync,
        fundamentals_last_sync=runtime.get_fundamentals_last_sync(),
        financials_last_sync=runtime.get_financials_last_sync(),
        cache_ready=runtime.cache_ready,
    )


@router.get("/universe", response_model=UniverseResponse)
def get_universe(
    request: Request,
    q: Annotated[
        str, Query(description="Search query for symbol, company name, or sector")
    ] = "",
    sector: Annotated[str, Query(description="Optional sector filter")] = "",
    asset_type: Annotated[
        AssetType | None, Query(description="Filter by index or stock")
    ] = None,
    limit: Annotated[int | None, Query(ge=1, le=1000)] = None,
) -> UniverseResponse:
    """Return searchable Nifty 500 stocks and benchmark indices."""
    runtime = _get_runtime(request)
    query = q.strip().lower()
    sector_filter = sector.strip().lower()

    all_sectors = sorted(
        {
            str(meta["sector"])
            for meta in runtime.universe_meta.values()
            if meta.get("sector") and meta["asset_type"] == "stock"
        }
    )

    scored: list[tuple[int, int, str, UniverseItem]] = []
    for meta in runtime.universe_meta.values():
        if asset_type is not None and meta["asset_type"] != asset_type:
            continue
        if sector_filter and sector_filter != "all":
            meta_sector = str(meta.get("sector", "")).lower()
            meta_industry = str(meta.get("industry", "")).lower()
            if sector_filter != meta_sector and sector_filter != meta_industry:
                continue

        sym_lower = str(meta["symbol"]).lower()
        name_lower = str(meta["name"]).lower()
        sec_lower = str(meta.get("sector", "")).lower()
        ind_lower = str(meta.get("industry", "")).lower()

        rank = 5
        if query:
            if sym_lower == query:
                rank = 0
            elif sym_lower.startswith(query):
                rank = 1
            elif name_lower.startswith(query):
                rank = 2
            elif query in sym_lower:
                rank = 3
            elif query in name_lower or query in sec_lower or query in ind_lower:
                rank = 4
            else:
                continue
        else:
            rank = 0 if meta["asset_type"] == "index" else 1

        is_stock_order = 0 if meta["asset_type"] == "index" else 1
        item = UniverseItem(
            symbol=meta["symbol"],
            name=meta["name"],
            sector=meta["sector"],
            industry=meta.get("industry"),
            asset_type=meta["asset_type"],
            last_close=meta["last_close"],
            change_pct=meta["change_pct"],
            near_52w_high_pct=meta["near_52w_high_pct"],
            high_52w=meta.get("high_52w"),
            low_52w=meta.get("low_52w"),
        )
        scored.append((rank, is_stock_order, meta["symbol"], item))

    scored.sort(key=lambda tup: (tup[0], tup[1], tup[2]))
    total = len(scored)
    items = [tup[3] for tup in (scored[:limit] if limit is not None else scored)]
    return UniverseResponse(items=items, total=total, sectors=all_sectors)


@router.get("/chart/{symbol:path}", response_model=ChartResponse)
def get_chart(
    symbol: str,
    request: Request,
    timeframe: Annotated[Timeframe, Query()] = "1D",
    bars: Annotated[int, Query(ge=20, le=1000)] = 180,
    indicators: Annotated[
        str | None,
        Query(description="URL-encoded JSON array of IndicatorConfig objects"),
    ] = None,
) -> ChartResponse:
    """Return OHLCV bars, computed indicator series, 52W stats, and current feedback."""
    runtime = _get_runtime(request)
    norm_sym = runtime.normalize_symbol(symbol)
    meta = runtime.get_symbol_meta(norm_sym)
    df = runtime.get_ohlcv(norm_sym, timeframe)

    if df is None or df.empty:
        raise HTTPException(
            status_code=404,
            detail=f"Chart data for symbol '{symbol}' on timeframe '{timeframe}' not found.",
        )

    active_indicators = _normalize_indicator_configs(_parse_indicators_query(indicators))
    candles = df_to_candles(df, timeframe=timeframe, tail_bars=bars)
    indicator_series = compute_chart_indicators(
        df,
        timeframe=timeframe,
        active_indicators=active_indicators,
        tail_bars=bars,
    )
    daily_df = runtime.get_ohlcv(norm_sym, "1D") if timeframe != "1D" else df
    stats = compute_chart_stats(df, timeframe=timeframe, daily_df=daily_df)
    window_end = get_window_end(df, timeframe=timeframe)
    current_feedback = runtime.db.get_feedback_for_moment(norm_sym, timeframe, window_end)

    return ChartResponse(
        symbol=norm_sym,
        name=meta["name"] if meta else norm_sym,
        sector=meta["sector"] if meta else "Other",
        industry=meta.get("industry") if meta else None,
        asset_type=meta["asset_type"] if meta else "stock",
        timeframe=timeframe,
        window_end=window_end,
        candles=candles,
        active_indicators=active_indicators,
        indicators=indicator_series,
        stats=stats,
        current_feedback=current_feedback,
    )


@router.post("/data/refresh-bhavcopy", response_model=RefreshBhavcopyResponse)
def refresh_bhavcopy(request: Request) -> RefreshBhavcopyResponse:
    """Invoke the NSE Bhavcopy updater and clear feature caches."""
    runtime = _get_runtime(request)
    return runtime.refresh_bhavcopy()
