"""Vectorized technical indicator calculations for NSE OHLCV market data."""

from __future__ import annotations

from typing import Any

import numpy as np
import pandas as pd

INDICATOR_ALIASES: dict[str, str] = {
    "sma": "ma",
    "ma": "ma",
    "ema": "ema",
    "vol": "volume",
    "volume": "volume",
    "rsi": "rsi",
    "macd": "macd",
    "bb": "bollinger",
    "bbands": "bollinger",
    "bollinger": "bollinger",
    "bollinger_bands": "bollinger",
    "atr": "atr",
}

OVERLAY_INDICATORS = {"ma", "ema", "bollinger"}
SUBPANE_INDICATORS = {"volume", "rsi", "macd", "atr"}


def normalize_indicator_type(indicator_type: str) -> str:
    """Normalize an indicator type alias to its canonical name."""
    key = indicator_type.strip().lower()
    if key not in INDICATOR_ALIASES:
        supported = ", ".join(sorted(set(INDICATOR_ALIASES.values())))
        raise ValueError(f"Unsupported indicator type {indicator_type!r}. Supported: {supported}")
    return INDICATOR_ALIASES[key]


def default_52w_window(timeframe: str) -> int:
    """Return the bar count corresponding to roughly 52 weeks for a timeframe."""
    tf = timeframe.upper()
    if tf == "1W":
        return 52
    if tf == "1H":
        return 252 * 6
    return 252


def sma(series: pd.Series, period: int = 20) -> pd.Series:
    """Simple Moving Average over `period` bars."""
    if period < 1:
        raise ValueError("period must be >= 1")
    values = series.astype(float)
    return values.rolling(window=period, min_periods=period).mean()


def ema(series: pd.Series, period: int = 20) -> pd.Series:
    """Exponential Moving Average over `period` bars."""
    if period < 1:
        raise ValueError("period must be >= 1")
    values = series.astype(float)
    return values.ewm(span=period, adjust=False, min_periods=period).mean()


def volume_metrics(df: pd.DataFrame, ma_period: int = 20) -> dict[str, pd.Series]:
    """Compute volume, moving average of volume, and relative volume ratio."""
    if ma_period < 1:
        raise ValueError("ma_period must be >= 1")
    vol = df["volume"].astype(float).fillna(0.0)
    vol_ma = vol.rolling(window=ma_period, min_periods=1).mean()
    rel_vol = vol / vol_ma.replace(0.0, np.nan)
    return {
        "volume": vol,
        "volume_ma": vol_ma,
        "rel_volume": rel_vol,
    }


def rsi(series: pd.Series, period: int = 14) -> pd.Series:
    """Relative Strength Index using Wilder's RMA smoothing (TradingView-compatible)."""
    if period < 1:
        raise ValueError("period must be >= 1")
    close = series.astype(float)
    delta = close.diff()
    gain = delta.clip(lower=0.0)
    loss = (-delta).clip(lower=0.0)

    avg_gain = gain.ewm(alpha=1.0 / period, adjust=False, min_periods=period).mean()
    avg_loss = loss.ewm(alpha=1.0 / period, adjust=False, min_periods=period).mean()

    rs = avg_gain / avg_loss.replace(0.0, np.nan)
    rsi_series = 100.0 - (100.0 / (1.0 + rs))

    both_zero = (avg_loss == 0.0) & (avg_gain == 0.0)
    only_gain = (avg_loss == 0.0) & (avg_gain > 0.0)
    rsi_series = rsi_series.mask(only_gain, 100.0).mask(both_zero, 50.0)
    return rsi_series


def macd(
    series: pd.Series,
    fast: int = 12,
    slow: int = 26,
    signal: int = 9,
) -> dict[str, pd.Series]:
    """Moving Average Convergence Divergence (line, signal, histogram)."""
    if fast < 1 or slow < 1 or signal < 1:
        raise ValueError("fast, slow, and signal periods must be >= 1")
    close = series.astype(float)
    ema_fast = close.ewm(span=fast, adjust=False, min_periods=fast).mean()
    ema_slow = close.ewm(span=slow, adjust=False, min_periods=slow).mean()
    macd_line = ema_fast - ema_slow
    signal_line = macd_line.ewm(span=signal, adjust=False, min_periods=signal).mean()
    histogram = macd_line - signal_line
    return {
        "macd": macd_line,
        "signal": signal_line,
        "histogram": histogram,
    }


def bollinger_bands(
    series: pd.Series,
    period: int = 20,
    std_dev: float = 2.0,
) -> dict[str, pd.Series]:
    """Bollinger Bands (upper, middle, lower, %B, bandwidth)."""
    if period < 1:
        raise ValueError("period must be >= 1")
    close = series.astype(float)
    middle = sma(close, period=period)
    std = close.rolling(window=period, min_periods=period).std(ddof=0)
    upper = middle + std_dev * std
    lower = middle - std_dev * std
    band_span = upper - lower
    pct_b = (close - lower) / band_span.replace(0.0, np.nan)
    bandwidth = band_span / middle.replace(0.0, np.nan)
    return {
        "upper": upper,
        "middle": middle,
        "lower": lower,
        "pct_b": pct_b,
        "bandwidth": bandwidth,
    }


def atr(df: pd.DataFrame, period: int = 14) -> pd.Series:
    """Average True Range using Wilder's RMA smoothing."""
    if period < 1:
        raise ValueError("period must be >= 1")
    high = df["high"].astype(float)
    low = df["low"].astype(float)
    prev_close = df["close"].astype(float).shift(1)
    tr = pd.concat(
        [
            (high - low).abs(),
            (high - prev_close).abs(),
            (low - prev_close).abs(),
        ],
        axis=1,
    ).max(axis=1)
    return tr.ewm(alpha=1.0 / period, adjust=False, min_periods=period).mean()


def high_52w_metrics(df: pd.DataFrame, window: int = 252) -> dict[str, pd.Series]:
    """Rolling 52-week high/low and close proximity metrics.

    `pct_from_52w_high` is `((close / high_52w) - 1.0) * 100.0`, so 0.0 is at
    the 52-week high and -3.0 means 3% below the 52-week high.
    """
    if window < 1:
        raise ValueError("window must be >= 1")
    high = df["high"].astype(float)
    low = df["low"].astype(float)
    close = df["close"].astype(float)

    high_52w = high.rolling(window=window, min_periods=1).max()
    low_52w = low.rolling(window=window, min_periods=1).min()
    ratio_high = close / high_52w.replace(0.0, np.nan)
    pct_from_high = (ratio_high - 1.0) * 100.0
    pct_from_low = ((close / low_52w.replace(0.0, np.nan)) - 1.0) * 100.0
    return {
        "high_52w": high_52w,
        "low_52w": low_52w,
        "pct_from_52w_high": pct_from_high,
        "pct_from_52w_low": pct_from_low,
        "near_52w_high_ratio": ratio_high,
    }


def compute_indicator(
    df: pd.DataFrame,
    indicator_type: str,
    params: dict[str, Any] | None = None,
) -> dict[str, pd.Series]:
    """Compute one indicator from an OHLCV DataFrame and return named Series."""
    canonical = normalize_indicator_type(indicator_type)
    p = params or {}

    if df.empty:
        empty = pd.Series(dtype=float)
        if canonical in ("ma", "ema", "rsi", "atr"):
            return {"value": empty}
        if canonical == "volume":
            return {"volume": empty, "volume_ma": empty, "rel_volume": empty}
        if canonical == "macd":
            return {"macd": empty, "signal": empty, "histogram": empty}
        return {"upper": empty, "middle": empty, "lower": empty, "pct_b": empty, "bandwidth": empty}

    if canonical == "ma":
        period = int(p.get("period", 20))
        return {"value": sma(df["close"], period=period)}
    if canonical == "ema":
        period = int(p.get("period", 20))
        return {"value": ema(df["close"], period=period)}
    if canonical == "volume":
        ma_period = int(p.get("ma_period", p.get("period", 20)))
        return volume_metrics(df, ma_period=ma_period)
    if canonical == "rsi":
        period = int(p.get("period", 14))
        return {"value": rsi(df["close"], period=period)}
    if canonical == "macd":
        fast = int(p.get("fast", 12))
        slow = int(p.get("slow", 26))
        signal = int(p.get("signal", 9))
        return macd(df["close"], fast=fast, slow=slow, signal=signal)
    if canonical == "bollinger":
        period = int(p.get("period", 20))
        std_dev = float(p.get("std_dev", p.get("std", 2.0)))
        return bollinger_bands(df["close"], period=period, std_dev=std_dev)
    if canonical == "atr":
        period = int(p.get("period", 14))
        return {"value": atr(df, period=period)}
    raise ValueError(f"Unsupported indicator type: {indicator_type!r}")


def _default_spec_id(canonical: str, params: dict[str, Any]) -> str:
    if canonical in ("ma", "ema", "rsi", "atr"):
        default_p = 14 if canonical in ("rsi", "atr") else 20
        return f"{canonical}_{int(params.get('period', default_p))}"
    if canonical == "volume":
        return f"volume_{int(params.get('ma_period', params.get('period', 20)))}"
    if canonical == "macd":
        return (
            f"macd_{int(params.get('fast', 12))}_"
            f"{int(params.get('slow', 26))}_{int(params.get('signal', 9))}"
        )
    if canonical == "bollinger":
        return f"bb_{int(params.get('period', 20))}_{float(params.get('std_dev', params.get('std', 2.0))):g}"
    return canonical


def _series_to_clean_list(series: pd.Series, decimals: int = 4) -> list[float | None]:
    result: list[float | None] = []
    for val in series.to_numpy(dtype=float):
        if np.isnan(val) or np.isinf(val):
            result.append(None)
        else:
            result.append(round(float(val), decimals))
    return result


def compute_indicators_series(
    df: pd.DataFrame,
    specs: list[dict[str, Any]],
) -> dict[str, dict[str, pd.Series]]:
    """Compute multiple indicators and return `{spec_id: {line_name: Series}}`."""
    outputs: dict[str, dict[str, pd.Series]] = {}
    for spec in specs:
        if spec.get("visible", True) is False:
            continue
        canonical = normalize_indicator_type(str(spec["type"]))
        params = dict(spec.get("params") or {})
        spec_id = str(spec.get("id") or _default_spec_id(canonical, params))
        outputs[spec_id] = compute_indicator(df, canonical, params)
    return outputs


def compute_indicators_payload(
    df: pd.DataFrame,
    specs: list[dict[str, Any]],
    tail_bars: int | None = None,
) -> list[dict[str, Any]]:
    """Compute indicators on full `df` history, then slice to `tail_bars` for JSON output.

    Computing on full history before slicing avoids warmup NaN gaps on displayed charts.
    """
    payloads: list[dict[str, Any]] = []
    if df.empty or not specs:
        return payloads

    sliced_index = df.index[-tail_bars:] if (tail_bars is not None and tail_bars > 0) else df.index
    for spec in specs:
        if spec.get("visible", True) is False:
            continue
        canonical = normalize_indicator_type(str(spec["type"]))
        params = dict(spec.get("params") or {})
        spec_id = str(spec.get("id") or _default_spec_id(canonical, params))
        computed = compute_indicator(df, canonical, params)
        series_dict = {
            name: _series_to_clean_list(ser.loc[sliced_index])
            for name, ser in computed.items()
        }
        payloads.append(
            {
                "id": spec_id,
                "type": canonical,
                "pane": "overlay" if canonical in OVERLAY_INDICATORS else "subpane",
                "params": params,
                "color": spec.get("color"),
                "series": series_dict,
            }
        )
    return payloads
