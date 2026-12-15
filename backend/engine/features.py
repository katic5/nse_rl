"""Vectorized candlestick, structural factor, and semantic indicator features.

All geometric and moving-average/MACD features are strictly scale-invariant
(normalized by log returns or ATR), whereas RSI preserves absolute value/regime
and Volume captures relative surge/dry-up dynamics.
"""

from __future__ import annotations

import logging
import math
from dataclasses import dataclass, field
from typing import Any

import numpy as np
import pandas as pd

logger = logging.getLogger(__name__)

EPS = 1e-8
LOOKBACK_BARS = 50
TRAJ_GRID_LEN = 30
RECENT_BARS = 15
MAX_STORED_BARS = 260

STRUCTURAL_FACTORS: list[tuple[str, str]] = [
    ("breakout_strength", "Breakout Strength"),
    ("tight_base_before", "Tight Base / Coil"),
    ("volume_surge", "Volume Surge"),
    ("near_52w_high", "Near 52W High"),
    ("trend_momentum", "Trend Momentum"),
    ("ma_support_alignment", "MA Support & Alignment"),
    ("rsi_extremity", "RSI Momentum / Extremity"),
    ("candle_bullish_thrust", "Bullish Candle Thrust"),
    ("pullback_setup", "Uptrend Pullback"),
    ("oversold_reversal", "Oversold Reversal"),
    ("upper_wick_rejection", "Long Upper Wicks"),
    ("lower_wick_demand", "Long Lower Wicks"),
    ("clean_candle_bodies", "Clean Candle Bodies"),
    ("trend_smoothness", "Smooth Trend Action"),
    ("extension_from_ma", "Extended Above MA"),
    ("gap_activity", "Recent Price Gaps"),
    ("volatility_expansion", "Wide Range Bars"),
    ("weak_close_fade", "Intraday Fade / Weak Close"),
]

FACTOR_KEYS: list[str] = [k for k, _ in STRUCTURAL_FACTORS]
FACTOR_LABELS: dict[str, str] = dict(STRUCTURAL_FACTORS)

_INDICATOR_ALIASES: dict[str, str] = {
    "ma": "sma",
    "sma": "sma",
    "ema": "ema",
    "vol": "volume",
    "volume": "volume",
    "rsi": "rsi",
    "macd": "macd",
    "bb": "bb",
    "bollinger": "bb",
    "bollinger_bands": "bb",
}


def _sigmoid(x: float | np.ndarray) -> float | np.ndarray:
    """Numerically stable logistic sigmoid."""
    arr = np.clip(x, -30.0, 30.0)
    res = 1.0 / (1.0 + np.exp(-arr))
    return float(res) if np.isscalar(x) else res


def _safe_tanh(x: float | np.ndarray) -> float | np.ndarray:
    """Numerically safe hyperbolic tangent."""
    res = np.tanh(np.clip(x, -20.0, 20.0))
    return float(res) if np.isscalar(x) else res


@dataclass(frozen=True)
class NormalizedIndicator:
    """Normalized active indicator configuration."""

    id: str
    type: str  # "sma" | "ema" | "volume" | "rsi" | "macd" | "bb"
    params: dict[str, float | int | str]
    label: str
    visible: bool = True


def _parse_string_indicator(spec: str) -> NormalizedIndicator | None:
    """Parse shorthand indicator strings such as 'MA20', 'EMA50', 'RSI14', 'Volume'."""
    raw = spec.strip()
    if not raw:
        return None
    low = raw.lower()
    if low in ("volume", "vol"):
        return NormalizedIndicator(
            id="volume_20", type="volume", params={"ma_period": 20}, label="Volume"
        )
    if low.startswith("macd"):
        return NormalizedIndicator(
            id="macd_12_26_9",
            type="macd",
            params={"fast": 12, "slow": 26, "signal": 9},
            label="MACD(12,26,9)",
        )
    if low.startswith(("bb", "bollinger")):
        return NormalizedIndicator(
            id="bb_20_2",
            type="bb",
            params={"period": 20, "std": 2.0},
            label="BB(20,2)",
        )
    if low.startswith("rsi"):
        digits = "".join(ch for ch in low[3:] if ch.isdigit())
        period = int(digits) if digits else 14
        return NormalizedIndicator(
            id=f"rsi_{period}",
            type="rsi",
            params={"period": period},
            label=f"RSI({period})",
        )
    if low.startswith("ema"):
        digits = "".join(ch for ch in low[3:] if ch.isdigit())
        period = int(digits) if digits else 20
        return NormalizedIndicator(
            id=f"ema_{period}",
            type="ema",
            params={"period": period},
            label=f"EMA{period}",
        )
    if low.startswith(("sma", "ma")):
        prefix_len = 3 if low.startswith("sma") else 2
        digits = "".join(ch for ch in low[prefix_len:] if ch.isdigit())
        period = int(digits) if digits else 20
        return NormalizedIndicator(
            id=f"sma_{period}",
            type="sma",
            params={"period": period},
            label=f"MA{period}",
        )
    return None


def normalize_indicators(active_indicators: list[Any] | None) -> list[NormalizedIndicator]:
    """Normalize heterogeneous indicator configs into deduplicated visible specs."""
    if not active_indicators:
        return []

    seen: set[str] = set()
    normalized: list[NormalizedIndicator] = []

    for item in active_indicators:
        if isinstance(item, NormalizedIndicator):
            if not item.visible or item.id in seen:
                continue
            seen.add(item.id)
            normalized.append(item)
            continue

        if isinstance(item, str):
            parsed = _parse_string_indicator(item)
            if parsed and parsed.id not in seen:
                seen.add(parsed.id)
                normalized.append(parsed)
            continue

        if hasattr(item, "model_dump"):
            data = item.model_dump()
        elif isinstance(item, dict):
            data = item
        else:
            continue

        visible = bool(data.get("visible", True))
        if not visible:
            continue

        raw_type = str(data.get("type", "")).strip().lower()
        ind_type = _INDICATOR_ALIASES.get(raw_type)
        if not ind_type:
            continue

        raw_params = dict(data.get("params") or {})
        raw_id = data.get("id")
        raw_label = data.get("label")

        if ind_type in ("sma", "ema"):
            period = max(2, int(raw_params.get("period", data.get("period", 20))))
            params: dict[str, float | int | str] = {"period": period}
            cid = str(raw_id) if raw_id else f"{ind_type}_{period}"
            prefix = "MA" if ind_type == "sma" else "EMA"
            label = str(raw_label) if raw_label else f"{prefix}{period}"
        elif ind_type == "rsi":
            period = max(2, int(raw_params.get("period", data.get("period", 14))))
            params = {"period": period}
            cid = str(raw_id) if raw_id else f"rsi_{period}"
            label = str(raw_label) if raw_label else f"RSI({period})"
        elif ind_type == "macd":
            fast = max(2, int(raw_params.get("fast", 12)))
            slow = max(fast + 1, int(raw_params.get("slow", 26)))
            signal = max(2, int(raw_params.get("signal", 9)))
            params = {"fast": fast, "slow": slow, "signal": signal}
            cid = str(raw_id) if raw_id else f"macd_{fast}_{slow}_{signal}"
            label = str(raw_label) if raw_label else f"MACD({fast},{slow},{signal})"
        elif ind_type == "bb":
            period = max(5, int(raw_params.get("period", 20)))
            std = max(0.5, float(raw_params.get("std", 2.0)))
            params = {"period": period, "std": std}
            cid = str(raw_id) if raw_id else f"bb_{period}_{std:g}"
            label = str(raw_label) if raw_label else f"BB({period},{std:g})"
        else:  # volume
            ma_period = max(5, int(raw_params.get("ma_period", 20)))
            params = {"ma_period": ma_period}
            cid = str(raw_id) if raw_id else f"volume_{ma_period}"
            label = str(raw_label) if raw_label else "Volume"

        if cid in seen:
            continue
        seen.add(cid)
        normalized.append(
            NormalizedIndicator(
                id=cid,
                type=ind_type,
                params=params,
                label=label,
                visible=True,
            )
        )

    return normalized


# ---------------------------------------------------------------------------
# Fast vectorized pure-numpy technical indicators
# ---------------------------------------------------------------------------


def compute_sma(values: np.ndarray, period: int) -> np.ndarray:
    """Compute simple moving average with graceful warm-up."""
    n = len(values)
    p = max(1, min(int(period), n))
    out = np.empty(n, dtype=np.float64)
    csum = np.cumsum(values, dtype=np.float64)
    for i in range(p - 1):
        out[i] = csum[i] / (i + 1)
    out[p - 1] = csum[p - 1] / p
    if n > p:
        out[p:] = (csum[p:] - csum[:-p]) / p
    return out


def compute_ema(values: np.ndarray, period: int) -> np.ndarray:
    """Compute standard exponential moving average (alpha = 2 / (period + 1))."""
    n = len(values)
    p = max(1, int(period))
    alpha = 2.0 / (p + 1.0)
    out = np.empty(n, dtype=np.float64)
    out[0] = values[0]
    one_minus = 1.0 - alpha
    for i in range(1, n):
        out[i] = alpha * values[i] + one_minus * out[i - 1]
    return out


def compute_rma(values: np.ndarray, period: int) -> np.ndarray:
    """Compute Wilder's smoothing RMA (alpha = 1 / period)."""
    n = len(values)
    p = max(1, int(period))
    alpha = 1.0 / p
    out = np.empty(n, dtype=np.float64)
    out[0] = values[0]
    one_minus = 1.0 - alpha
    for i in range(1, n):
        out[i] = alpha * values[i] + one_minus * out[i - 1]
    return out


def compute_atr(
    high: np.ndarray, low: np.ndarray, close: np.ndarray, period: int = 14
) -> np.ndarray:
    """Compute Wilder ATR with a tiny positive price-scaled floor."""
    n = len(close)
    tr = np.empty(n, dtype=np.float64)
    tr[0] = max(high[0] - low[0], EPS)
    if n > 1:
        prev_c = close[:-1]
        tr[1:] = np.maximum(
            high[1:] - low[1:],
            np.maximum(np.abs(high[1:] - prev_c), np.abs(low[1:] - prev_c)),
        )
    atr = compute_rma(tr, period)
    floor = np.maximum(np.abs(close) * 1e-4, 1e-6)
    return np.maximum(atr, floor)


def compute_rsi(close: np.ndarray, period: int = 14) -> np.ndarray:
    """Compute TradingView-compatible Wilder RSI in [0, 100]."""
    n = len(close)
    if n < 2:
        return np.full(n, 50.0, dtype=np.float64)
    deltas = np.diff(close, prepend=close[0])
    gains = np.where(deltas > 0.0, deltas, 0.0)
    losses = np.where(deltas < 0.0, -deltas, 0.0)
    avg_gain = compute_rma(gains, period)
    avg_loss = compute_rma(losses, period)

    rsi = np.full(n, 50.0, dtype=np.float64)
    both_zero = (avg_gain <= EPS) & (avg_loss <= EPS)
    loss_zero = (avg_loss <= EPS) & (~both_zero)
    normal = (~both_zero) & (~loss_zero)
    rsi[loss_zero] = 100.0
    rs = avg_gain[normal] / avg_loss[normal]
    rsi[normal] = 100.0 - (100.0 / (1.0 + rs))
    return np.clip(rsi, 0.0, 100.0)


def compute_macd(
    close: np.ndarray, fast: int = 12, slow: int = 26, signal: int = 9
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Compute MACD line, signal line, and histogram."""
    ema_fast = compute_ema(close, fast)
    ema_slow = compute_ema(close, slow)
    macd_line = ema_fast - ema_slow
    signal_line = compute_ema(macd_line, signal)
    histogram = macd_line - signal_line
    return macd_line, signal_line, histogram


def compute_bollinger(
    close: np.ndarray, period: int = 20, num_std: float = 2.0
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Compute Bollinger upper, middle, lower, %B, and relative bandwidth."""
    n = len(close)
    p = max(2, min(int(period), n))
    mid = compute_sma(close, p)
    std = np.empty(n, dtype=np.float64)
    for i in range(n):
        start = max(0, i - p + 1)
        std[i] = float(np.std(close[start : i + 1]))
    upper = mid + num_std * std
    lower = mid - num_std * std
    width = np.maximum(upper - lower, np.abs(mid) * 1e-4 + EPS)
    pct_b = (close - lower) / width
    bandwidth = width / np.maximum(np.abs(mid), EPS)
    return upper, mid, lower, pct_b, bandwidth


# ---------------------------------------------------------------------------
# DataFrame extraction & window slicing
# ---------------------------------------------------------------------------


def _extract_ohlcv_arrays(
    df: pd.DataFrame,
    timeframe: str = "1D",
    window_end: str | int | None = None,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray, str]:
    """Extract clean float64 OHLCV arrays sliced up to window_end (if given)."""
    if df is None or len(df) == 0:
        raise ValueError("Empty OHLCV DataFrame")

    col_map = {str(c).lower(): c for c in df.columns}
    for req in ("open", "high", "low", "close"):
        if req not in col_map:
            raise ValueError(f"Missing required OHLCV column: {req}")

    # Determine time axis for window_end slicing and formatting.
    time_col = None
    for cand in ("time", "date", "timestamp", "datetime"):
        if cand in col_map:
            time_col = col_map[cand]
            break

    work = df
    if time_col is not None:
        raw_times = work[time_col]
    elif isinstance(work.index, pd.DatetimeIndex):
        raw_times = pd.Series(work.index, index=work.index)
    else:
        raw_times = pd.Series(work.index.astype(str), index=work.index)

    if window_end is not None and str(window_end).strip() != "":
        target_str = str(window_end).strip()
        try:
            if pd.api.types.is_integer_dtype(raw_times) or pd.api.types.is_float_dtype(
                raw_times
            ):
                if target_str.isdigit():
                    mask = raw_times.astype(np.int64) <= int(target_str)
                else:
                    ts = int(pd.Timestamp(target_str).timestamp())
                    mask = raw_times.astype(np.int64) <= ts
            else:
                ts_series = pd.to_datetime(raw_times, utc=False, errors="coerce")
                if target_str.isdigit():
                    target_ts = pd.Timestamp(int(target_str), unit="s")
                else:
                    target_ts = pd.Timestamp(target_str)
                if getattr(ts_series.dt, "tz", None) is not None and target_ts.tzinfo is None:
                    target_ts = target_ts.tz_localize(ts_series.dt.tz)
                elif getattr(ts_series.dt, "tz", None) is None and target_ts.tzinfo is not None:
                    target_ts = target_ts.tz_localize(None)
                mask = ts_series <= target_ts
            sliced = work.loc[mask]
            if len(sliced) >= 5:
                work = sliced
                raw_times = raw_times.loc[mask]
        except (ValueError, TypeError, OverflowError) as exc:
            logger.debug("Skipping window_end slice '%s': %s", target_str, exc)

    if len(work) > MAX_STORED_BARS:
        work = work.iloc[-MAX_STORED_BARS:]
        raw_times = raw_times.iloc[-MAX_STORED_BARS:]

    o = np.asarray(work[col_map["open"]], dtype=np.float64)
    h = np.asarray(work[col_map["high"]], dtype=np.float64)
    lo = np.asarray(work[col_map["low"]], dtype=np.float64)
    c = np.asarray(work[col_map["close"]], dtype=np.float64)
    if "volume" in col_map:
        v = np.asarray(work[col_map["volume"]], dtype=np.float64)
    else:
        v = np.zeros(len(c), dtype=np.float64)

    valid = np.isfinite(o) & np.isfinite(h) & np.isfinite(lo) & np.isfinite(c) & (c > 0)
    if not np.all(valid):
        o, h, lo, c = o[valid], h[valid], lo[valid], c[valid]
        v = v[valid]
        raw_times = raw_times.iloc[valid]

    v = np.where(np.isfinite(v) & (v >= 0), v, 0.0)
    if len(c) < 2:
        raise ValueError("OHLCV DataFrame has fewer than 2 valid bars")

    last_t = raw_times.iloc[-1]
    if isinstance(last_t, (pd.Timestamp, np.datetime64)):
        ts_val = pd.Timestamp(last_t)
        resolved_end = (
            ts_val.strftime("%Y-%m-%d")
            if timeframe in ("1D", "1W")
            else ts_val.strftime("%Y-%m-%dT%H:%M:%S")
        )
    elif isinstance(last_t, (int, np.integer, float, np.floating)):
        if timeframe == "1H":
            resolved_end = str(int(last_t))
        else:
            try:
                resolved_end = pd.Timestamp(int(last_t), unit="s").strftime("%Y-%m-%d")
            except (ValueError, OverflowError, OSError):
                resolved_end = str(last_t)
    else:
        resolved_end = str(last_t)[:19]
        if timeframe in ("1D", "1W") and len(resolved_end) >= 10:
            resolved_end = resolved_end[:10]

    return o, h, lo, c, v, resolved_end


# ---------------------------------------------------------------------------
# Feature dataclasses
# ---------------------------------------------------------------------------


@dataclass
class ChartBaseFeatures:
    """Scale-invariant candlestick representation + 10 interpretable structural factors."""

    symbol: str
    timeframe: str
    window_end: str
    last_close: float
    prev_close: float
    change_pct: float
    high_52w: float
    low_52w: float
    near_52w_high_pct: float
    has_volume: bool
    atr: float
    atr_pct: float
    traj_vector: np.ndarray
    morph_vector: np.ndarray
    regime_vector: np.ndarray
    base_vector: np.ndarray
    factor_scores: dict[str, float]
    candle_tags: dict[str, float]
    raw_arrays: dict[str, np.ndarray] = field(repr=False)


@dataclass
class IndicatorSemanticFeature:
    """Semantic feature vector and diagnostic tags for one active indicator."""

    id: str
    type: str
    label: str
    vector: np.ndarray
    tags: dict[str, float]
    valid: bool = True


@dataclass
class IndicatorFeatureBundle:
    """All semantic indicator features (plus inter-MA pair relations) for a chart."""

    per_indicator: dict[str, IndicatorSemanticFeature]
    inter_ma_pairs: dict[str, IndicatorSemanticFeature]


# ---------------------------------------------------------------------------
# Base Candlestick & Structural Factor Extraction
# ---------------------------------------------------------------------------


def _resample_1d(arr: np.ndarray, target_len: int) -> np.ndarray:
    """Linearly resample a 1D array to a fixed canonical length."""
    if len(arr) == target_len:
        return arr.astype(np.float64, copy=False)
    if len(arr) == 1:
        return np.full(target_len, float(arr[0]), dtype=np.float64)
    src_x = np.linspace(0.0, 1.0, len(arr))
    dst_x = np.linspace(0.0, 1.0, target_len)
    return np.interp(dst_x, src_x, arr).astype(np.float64)


def _trend_slope_and_r2(log_close: np.ndarray, atr_pct: float) -> tuple[float, float]:
    """Compute volatility-normalized log-price slope and trend R-squared."""
    n = len(log_close)
    if n < 3:
        return 0.0, 0.0
    x = np.arange(n, dtype=np.float64)
    x_mean = x.mean()
    y_mean = log_close.mean()
    dx = x - x_mean
    dy = log_close - y_mean
    denom = float(np.dot(dx, dx))
    if denom <= EPS:
        return 0.0, 0.0
    slope = float(np.dot(dx, dy) / denom)
    y_hat = y_mean + slope * dx
    ss_res = float(np.sum((log_close - y_hat) ** 2))
    ss_tot = float(np.sum(dy**2))
    r2 = 0.0 if ss_tot <= 1e-12 else max(0.0, min(1.0, 1.0 - ss_res / ss_tot))
    norm_slope = float(_safe_tanh((slope * n) / (max(atr_pct, 0.005) * math.sqrt(n) * 1.4)))
    return norm_slope, r2


def extract_base_features(
    df: pd.DataFrame,
    symbol: str = "",
    timeframe: str = "1D",
    window_end: str | int | None = None,
) -> ChartBaseFeatures:
    """Extract scale-invariant candlestick geometry and structural factor scores."""
    o, h, lo, c, v, resolved_end = _extract_ohlcv_arrays(df, timeframe, window_end)
    n = len(c)
    atr_arr = compute_atr(h, lo, c, period=14)
    atr_now = float(atr_arr[-1])
    last_close = float(c[-1])
    prev_close = float(c[-2]) if n >= 2 else last_close
    change_pct = ((last_close - prev_close) / max(prev_close, EPS)) * 100.0
    atr_pct = atr_now / max(last_close, EPS)

    # 52-week stats (252 daily bars, 52 weekly bars, or available window)
    if timeframe == "1W":
        w_52 = min(n, 52)
    elif timeframe == "1H":
        w_52 = n
    else:
        w_52 = min(n, 252)
    high_52w = float(np.max(h[-w_52:]))
    low_52w = float(np.min(lo[-w_52:]))
    near_52w_high_pct = ((last_close - high_52w) / max(high_52w, EPS)) * 100.0
    near_52w_high_pct = min(0.0, near_52w_high_pct)

    # ------------------------------------------------------------------
    # 1. Scale-invariant Price Trajectory (40-50 bar shape + recent 15 bars)
    # ------------------------------------------------------------------
    w_len = min(n, LOOKBACK_BARS)
    c_win = c[-w_len:]
    h_win = h[-w_len:]
    l_win = lo[-w_len:]

    log_c = np.log(np.maximum(c_win, EPS))
    log_std = float(np.std(log_c))
    if log_std < 1e-6:
        z_path = np.zeros(TRAJ_GRID_LEN, dtype=np.float64)
    else:
        z_raw = np.clip((log_c - float(np.mean(log_c))) / log_std, -3.5, 3.5)
        z_path = _resample_1d(z_raw, TRAJ_GRID_LEN)

    # Recency weighting: recent third of lookback carries ~2x weight
    recency_w = np.linspace(0.65, 1.55, TRAJ_GRID_LEN, dtype=np.float64)
    weighted_z_path = z_path * recency_w

    # ATR-scaled recent 15-bar relative trajectory (preserves move magnitude vs noise)
    r_len = min(n, RECENT_BARS)
    c_rec = c[-r_len:]
    atr_rec_scale = max(atr_now * math.sqrt(r_len) * 0.9, EPS)
    rec_rel = _safe_tanh((c_rec - c_rec[0]) / atr_rec_scale)
    rec_path = _resample_1d(rec_rel, RECENT_BARS) * np.linspace(0.85, 1.45, RECENT_BARS)

    # Multi-horizon volatility-normalized returns (1, 3, 5, 10, 20, 40 bars)
    horizons = (1, 3, 5, 10, 20, 40)
    ret_feats = []
    for k in horizons:
        idx = max(0, n - 1 - k)
        span = max(1, n - 1 - idx)
        ret_val = (c[-1] - c[idx]) / (atr_now * math.sqrt(span) + EPS)
        ret_feats.append(float(_safe_tanh(ret_val * 0.85)))
    ret_vec = np.asarray(ret_feats, dtype=np.float64)

    traj_vector = np.concatenate([weighted_z_path, rec_path * 1.4, ret_vec * 1.3])

    # ------------------------------------------------------------------
    # 2. Candle Morphology (body, upper/lower wicks, range, close location)
    # ------------------------------------------------------------------
    m_len = min(n, 10)
    o_m, h_m, l_m, c_m = o[-m_len:], h[-m_len:], lo[-m_len:], c[-m_len:]
    bar_rng = np.maximum(h_m - l_m, atr_now * 0.05)
    signed_body = np.clip((c_m - o_m) / bar_rng, -1.0, 1.0)
    upper_wick = np.clip((h_m - np.maximum(o_m, c_m)) / bar_rng, 0.0, 1.0)
    lower_wick = np.clip((np.minimum(o_m, c_m) - l_m) / bar_rng, 0.0, 1.0)
    close_loc = np.clip((c_m - l_m) / bar_rng, 0.0, 1.0)
    rel_range = _safe_tanh((h_m - l_m) / (atr_now * 2.2 + EPS))

    # Last 5 bars sequence (padded on left if shorter)
    seq_feats = []
    for offset in range(-5, 0):
        idx = m_len + offset
        if idx < 0:
            seq_feats.extend([0.0, 0.25, 0.25, 0.5, 0.4])
        else:
            weight = 1.35 if offset >= -2 else 0.95
            seq_feats.extend(
                [
                    float(signed_body[idx]) * weight,
                    float(upper_wick[idx]) * weight,
                    float(lower_wick[idx]) * weight,
                    float(close_loc[idx] - 0.5) * 1.5 * weight,
                    float(rel_range[idx]) * weight,
                ]
            )

    # Aggregate 5-bar and 10-bar candle character
    bull_frac_5 = float(np.mean(c_m[-5:] > o_m[-5:]))
    bull_frac_10 = float(np.mean(c_m > o_m))
    avg_body_3 = float(np.mean(signed_body[-3:]))
    avg_body_5 = float(np.mean(signed_body[-5:]))
    avg_lower_wick_3 = float(np.mean(lower_wick[-3:]))
    avg_upper_wick_3 = float(np.mean(upper_wick[-3:]))
    avg_range_3 = float(np.mean(rel_range[-3:]))
    avg_close_loc_3 = float(np.mean(close_loc[-3:]))

    morph_summary = np.array(
        [
            (bull_frac_5 - 0.5) * 2.0,
            (bull_frac_10 - 0.5) * 1.5,
            avg_body_3 * 1.4,
            avg_body_5 * 1.1,
            avg_lower_wick_3 * 1.2,
            avg_upper_wick_3 * 1.2,
            avg_range_3 * 1.2,
            (avg_close_loc_3 - 0.5) * 2.0,
        ],
        dtype=np.float64,
    )
    morph_vector = np.concatenate([np.asarray(seq_feats, dtype=np.float64), morph_summary])

    # ------------------------------------------------------------------
    # 3. Structural Regime & Pattern Geometry (Breakout / Tight Base / Pullback)
    # ------------------------------------------------------------------
    # Prior consolidation zone vs recent 1-4 bars
    if n >= 16:
        prior_start = max(0, n - 26)
        prior_end = n - 4
        prior_high = float(np.max(h[prior_start:prior_end]))
        prior_low = float(np.min(lo[prior_start:prior_end]))
        prior_close_max = float(np.max(c[prior_start:prior_end]))
        prior_close_min = float(np.min(c[prior_start:prior_end]))
    else:
        split = max(1, n - 2)
        prior_high = float(np.max(h[:split]))
        prior_low = float(np.min(lo[:split]))
        prior_close_max = float(np.max(c[:split]))
        prior_close_min = float(np.min(c[:split]))

    # Breakout above prior resistance (continuous + freshness check)
    bo_atr_dist = (last_close - prior_high) / (atr_now + EPS)
    bo_close_dist = (last_close - prior_close_max) / (atr_now + EPS)
    was_below_before = float(c[max(0, n - 5)] <= prior_high + 0.15 * atr_now)
    breakout_raw = 0.6 * float(_sigmoid((bo_atr_dist - 0.15) / 0.55)) + 0.4 * float(
        _sigmoid((bo_close_dist - 0.35) / 0.65)
    )
    # Reward genuine breakout over already-stale runaway
    fresh_boost = 1.0 if was_below_before > 0.5 else 0.72
    breakout_strength = float(np.clip(breakout_raw * fresh_boost, 0.0, 1.0))

    # Breakdown below prior support
    bd_atr_dist = (prior_low - last_close) / (atr_now + EPS)
    bd_close_dist = (prior_close_min - last_close) / (atr_now + EPS)
    breakdown_strength = float(
        np.clip(
            0.6 * float(_sigmoid((bd_atr_dist - 0.15) / 0.55))
            + 0.4 * float(_sigmoid((bd_close_dist - 0.35) / 0.65)),
            0.0,
            1.0,
        )
    )

    # Tight base / volatility contraction:
    # Measure BOTH current coil tightness (last 12 bars) AND pre-breakout base tightness ([-22:-4])
    def _tightness_score(hi_slice: np.ndarray, lo_slice: np.ndarray, c_slice: np.ndarray) -> float:
        if len(c_slice) < 4:
            return 0.3
        span_atr = (float(np.max(hi_slice)) - float(np.min(lo_slice))) / (atr_now + EPS)
        span_pct = (float(np.max(hi_slice)) - float(np.min(lo_slice))) / max(
            float(np.mean(c_slice)), EPS
        )
        # Normalize span_atr by sqrt(len): tight coil has span_atr / sqrt(len) < 1.35
        norm_span = span_atr / math.sqrt(len(c_slice))
        s_atr = float(_sigmoid((1.65 - norm_span) / 0.42))
        s_pct = float(_sigmoid((0.095 - span_pct) / 0.032))
        return float(np.clip(0.65 * s_atr + 0.35 * s_pct, 0.0, 1.0))

    coil_now_len = min(n, 12)
    tight_now = _tightness_score(h[-coil_now_len:], lo[-coil_now_len:], c[-coil_now_len:])
    if n >= 16:
        b_start = max(0, n - 22)
        b_end = n - 4
        tight_prior = _tightness_score(h[b_start:b_end], lo[b_start:b_end], c[b_start:b_end])
    else:
        tight_prior = tight_now

    # Volatility contraction ratio vs earlier window
    if n >= 30:
        early_rng = float(np.mean(h[-30:-12] - lo[-30:-12]))
        recent_rng = float(np.mean(h[-12:] - lo[-12:]))
        vol_contraction = float(_sigmoid((0.88 - recent_rng / max(early_rng, EPS)) / 0.22))
    else:
        vol_contraction = 0.4

    tight_base_before = float(
        np.clip(max(tight_now, tight_prior) * 0.8 + vol_contraction * 0.2, 0.0, 1.0)
    )

    # Trend slope & smoothness over 20 and 50 bars
    log_c_20 = np.log(np.maximum(c[-min(n, 20) :], EPS))
    slope_20, r2_20 = _trend_slope_and_r2(log_c_20, atr_pct)
    slope_50, r2_50 = _trend_slope_and_r2(log_c, atr_pct)

    # Position in 50-bar range
    win_hi = float(np.max(h_win))
    win_lo = float(np.min(l_win))
    pos_in_50 = float(np.clip((last_close - win_lo) / max(win_hi - win_lo, EPS), 0.0, 1.0))

    # Near 52-week high factor (1.0 at 52W high, ~0.8 at -3%, ~0.5 at -8%, ~0.1 at -20%)
    dist_52w = abs(near_52w_high_pct) / 100.0
    near_52w_factor = float(np.clip(math.exp(-((dist_52w / 0.095) ** 1.6)), 0.0, 1.0))

    # Pullback setup in an uptrend:
    # Prior rally in [-40:-8], modest retracement in [-10:] (not crashing), stabilizing last 2 bars
    if n >= 20:
        rally_end = n - 6
        rally_start = max(0, n - 40)
        rally_gain = (c[rally_end] - c[rally_start]) / (atr_now * math.sqrt(max(1, rally_end - rally_start)) + EPS)
        peak_recent = float(np.max(h[max(0, n - 18) :]))
        trough_prior = float(np.min(lo[rally_start:rally_end]))
        retrace = (peak_recent - last_close) / max(peak_recent - trough_prior, atr_now)
        in_sweet_retrace = float(
            math.exp(-(((retrace - 0.32) / 0.22) ** 2)) if 0.06 <= retrace <= 0.72 else 0.0
        )
        prior_uptrend = float(_sigmoid((rally_gain - 0.8) / 0.7))
        stabilizing = float(_sigmoid((avg_body_3 + 0.15) / 0.35))
        pullback_setup = float(
            np.clip(prior_uptrend * in_sweet_retrace * (0.55 + 0.45 * stabilizing), 0.0, 1.0)
        )
    else:
        pullback_setup = 0.0

    # Baseline MA20/MA50 + RSI14 + Volume dynamics for the 10 interpretable structural factors
    # (Used by the Preference Recommender regardless of which chart overlays are toggled)
    ma20 = compute_sma(c, 20)
    ma50 = compute_sma(c, 50)
    rsi14 = compute_rsi(c, 14)

    ma20_dist = (last_close - ma20[-1]) / (atr_now + EPS)
    ma50_dist = (last_close - ma50[-1]) / (atr_now + EPS)
    ma20_gt_ma50 = float(_sigmoid((ma20[-1] - ma50[-1]) / (0.6 * atr_now + EPS)))

    # Support near MA20 or MA50
    recent_lows_4 = lo[-min(n, 4) :]
    d_low_ma20 = float(np.min(np.abs(recent_lows_4 - ma20[-len(recent_lows_4) :]))) / (atr_now + EPS)
    d_low_ma50 = float(np.min(np.abs(recent_lows_4 - ma50[-len(recent_lows_4) :]))) / (atr_now + EPS)
    holding_ma20 = float(_sigmoid((ma20_dist + 0.2) / 0.35)) * float(_sigmoid((1.8 - ma20_dist) / 0.6))
    holding_ma50 = float(_sigmoid((ma50_dist + 0.2) / 0.35)) * float(_sigmoid((1.8 - ma50_dist) / 0.6))
    near_ma_support = max(
        holding_ma20 * float(_sigmoid((0.85 - d_low_ma20) / 0.3)),
        holding_ma50 * float(_sigmoid((0.85 - d_low_ma50) / 0.3)),
    )
    ma_support_alignment = float(
        np.clip(0.50 * ma20_gt_ma50 + 0.50 * max(near_ma_support, holding_ma20 * 0.7), 0.0, 1.0)
    )

    # Volume surge factor
    vol_recent_mean = float(np.mean(v[-min(n, 20) :]))
    has_volume = vol_recent_mean > 0.0
    if has_volume:
        base_slice = v[max(0, n - 25) : max(1, n - 4)]
        pos_base = base_slice[base_slice > 0]
        vol_base = float(np.median(pos_base)) if len(pos_base) > 0 else vol_recent_mean
        recent_vol_3 = float(np.mean(v[-min(n, 3) :]))
        recent_vol_1 = float(v[-1])
        rvol_peak = max(recent_vol_3 / max(vol_base, EPS), recent_vol_1 / max(vol_base, EPS) * 0.85)
        volume_surge = float(_sigmoid((rvol_peak - 1.55) / 0.42))
    else:
        rvol_peak = 1.0
        volume_surge = 0.35

    # RSI extremity & oversold reversal
    rsi_now = float(rsi14[-1])
    rsi_slope_5 = float(rsi14[-1] - rsi14[max(0, n - 6)])
    rsi_overbought = float(_sigmoid((rsi_now - 68.0) / 6.0))
    rsi_oversold = float(_sigmoid((34.0 - rsi_now) / 5.5))
    rsi_extremity = float(np.clip(max(rsi_overbought, rsi_oversold), 0.0, 1.0))

    oversold_reversal = float(
        np.clip(
            float(_sigmoid((38.0 - float(np.min(rsi14[-min(n, 5) :]))) / 5.5))
            * (0.45 + 0.55 * float(_sigmoid((rsi_slope_5 + avg_body_3 * 8.0) / 4.5))),
            0.0,
            1.0,
        )
    )

    # Trend momentum factor
    trend_momentum = float(
        np.clip(
            0.55 * float(_sigmoid((slope_20 - 0.05) / 0.35))
            + 0.30 * float(_sigmoid((slope_50 - 0.05) / 0.35))
            + 0.15 * max(r2_20, r2_50) * (1.0 if slope_20 > 0 else 0.2),
            0.0,
            1.0,
        )
    )

    # Bullish candle thrust factor
    candle_bullish_thrust = float(
        np.clip(
            0.40 * float(_sigmoid((avg_body_3 - 0.15) / 0.28))
            + 0.30 * float(_sigmoid((avg_close_loc_3 - 0.58) / 0.16))
            + 0.15 * bull_frac_5
            + 0.15 * float(_sigmoid((ret_feats[1] - 0.2) / 0.35)),
            0.0,
            1.0,
        )
    )

    # ------------------------------------------------------------------
    # 4. Subtle Candle & Price-Action Factors (8 additional interpretable factors)
    # ------------------------------------------------------------------
    k3 = min(m_len, 3)
    k5 = min(m_len, 5)
    o_r, h_r, l_r, c_r = o_m[-k3:], h_m[-k3:], l_m[-k3:], c_m[-k3:]

    # 11. Long Upper Wicks (upper rejection shadows gated by ATR so tiny flat dojis stay low)
    u_abs = np.maximum(h_r - np.maximum(o_r, c_r), 0.0)
    u_frac = upper_wick[-k3:]
    u_atr = u_abs / (atr_now + EPS)
    u_bar = _sigmoid((u_frac - 0.34) / 0.11) * _sigmoid((u_atr - 0.38) / 0.18)
    upper_wick_rejection = float(
        np.clip(0.55 * float(np.max(u_bar)) + 0.45 * float(u_bar[-1]), 0.0, 1.0)
    )

    # 12. Long Lower Wicks (lower demand / hammer tails gated by ATR)
    l_abs = np.maximum(np.minimum(o_r, c_r) - l_r, 0.0)
    l_frac = lower_wick[-k3:]
    l_atr = l_abs / (atr_now + EPS)
    l_bar = _sigmoid((l_frac - 0.34) / 0.11) * _sigmoid((l_atr - 0.38) / 0.18)
    lower_wick_demand = float(
        np.clip(0.55 * float(np.max(l_bar)) + 0.45 * float(l_bar[-1]), 0.0, 1.0)
    )

    # 13. Clean Candle Bodies (decisive full bodies with minimal wick clutter over 3-5 bars)
    abs_body_3 = float(np.mean(np.abs(signed_body[-k3:])))
    abs_body_5 = float(np.mean(np.abs(signed_body[-k5:])))
    tot_wick_3 = float(np.mean(upper_wick[-k3:] + lower_wick[-k3:]))
    tot_wick_5 = float(np.mean(upper_wick[-k5:] + lower_wick[-k5:]))
    body_score = 0.65 * abs_body_3 + 0.35 * abs_body_5
    low_wick_score = 1.0 - (0.65 * tot_wick_3 + 0.35 * tot_wick_5)
    avg_rng_atr_3 = float(np.mean((h_r - l_r) / (atr_now + EPS)))
    active_gate = float(_sigmoid((avg_rng_atr_3 - 0.30) / 0.18))
    raw_clean = 0.50 * float(_sigmoid((body_score - 0.52) / 0.14)) + 0.50 * float(
        _sigmoid((low_wick_score - 0.52) / 0.14)
    )
    clean_candle_bodies = float(np.clip(raw_clean * (0.25 + 0.75 * active_gate), 0.0, 1.0))

    # 14. Smooth Trend Action (R^2 + Kaufman efficiency ratio + low bar-to-bar overlap over 15-20 bars)
    s_len = min(n, 20)
    c_s, h_s, l_s = c[-s_len:], h[-s_len:], lo[-s_len:]
    if s_len >= 4:
        dc_s = np.diff(c_s)
        eff_ratio = float(abs(c_s[-1] - c_s[0]) / (float(np.sum(np.abs(dc_s))) + EPS))
        hi_min = np.minimum(h_s[1:], h_s[:-1])
        lo_max = np.maximum(l_s[1:], l_s[:-1])
        hi_max = np.maximum(h_s[1:], h_s[:-1])
        lo_min = np.minimum(l_s[1:], l_s[:-1])
        ov_num = np.maximum(0.0, hi_min - lo_max)
        ov_den = np.maximum(hi_max - lo_min, EPS)
        non_overlap = 1.0 - float(np.mean(ov_num / ov_den))
        trend_smoothness = float(
            np.clip(0.45 * r2_20 + 0.35 * eff_ratio + 0.20 * non_overlap, 0.0, 1.0)
        )
    else:
        trend_smoothness = 0.5

    # 15. Extended Above MA (how stretched price is above MA20 in ATR units)
    extension_from_ma = float(np.clip(_sigmoid((ma20_dist - 1.90) / 0.65), 0.0, 1.0))

    # 16. Recent Price Gaps (open-vs-prior-close gap magnitude in ATR units across last 3-5 bars)
    g_len = min(n - 1, 5)
    if g_len >= 1:
        gaps_atr = np.abs(o[-g_len:] - c[-g_len - 1 : -1]) / (atr_now + EPS)
        max_gap_5 = float(np.max(gaps_atr))
        max_gap_3 = float(np.max(gaps_atr[-min(g_len, 3) :]))
        gap_metric = 0.65 * max_gap_3 + 0.35 * max_gap_5
        gap_activity = float(np.clip(_sigmoid((gap_metric - 0.65) / 0.28), 0.0, 1.0))
    else:
        gap_activity = 0.0

    # 17. Wide Range Bars (abnormal range expansion in latest 1-3 bars relative to ATR)
    rng_atr_3 = (h_r - l_r) / (atr_now + EPS)
    rng_metric = 0.60 * float(np.max(rng_atr_3)) + 0.40 * float(rng_atr_3[-1])
    volatility_expansion = float(np.clip(_sigmoid((rng_metric - 1.45) / 0.38), 0.0, 1.0))

    # 18. Intraday Fade / Weak Close (closing near bar lows after trading higher intraday)
    fade_frac = 1.0 - close_loc[-k3:]
    fade_bar = _sigmoid((fade_frac - 0.58) / 0.13) * _sigmoid((rng_atr_3 - 0.65) / 0.28)
    weak_close_fade = float(
        np.clip(0.55 * float(np.max(fade_bar)) + 0.45 * float(fade_bar[-1]), 0.0, 1.0)
    )

    regime_vector = np.array(
        [
            breakout_strength * 1.5,
            breakdown_strength * 1.5,
            tight_now * 1.2,
            tight_prior * 1.2,
            vol_contraction,
            slope_20 * 1.4,
            slope_50 * 1.2,
            r2_20,
            r2_50,
            (pos_in_50 - 0.5) * 2.0,
            near_52w_factor * 1.2,
            pullback_setup * 1.3,
        ],
        dtype=np.float64,
    )

    factor_scores: dict[str, float] = {
        "breakout_strength": round(breakout_strength, 4),
        "tight_base_before": round(tight_base_before, 4),
        "volume_surge": round(volume_surge, 4),
        "near_52w_high": round(near_52w_factor, 4),
        "trend_momentum": round(trend_momentum, 4),
        "ma_support_alignment": round(ma_support_alignment, 4),
        "rsi_extremity": round(rsi_extremity, 4),
        "candle_bullish_thrust": round(candle_bullish_thrust, 4),
        "pullback_setup": round(pullback_setup, 4),
        "oversold_reversal": round(oversold_reversal, 4),
        "upper_wick_rejection": round(upper_wick_rejection, 4),
        "lower_wick_demand": round(lower_wick_demand, 4),
        "clean_candle_bodies": round(clean_candle_bodies, 4),
        "trend_smoothness": round(trend_smoothness, 4),
        "extension_from_ma": round(extension_from_ma, 4),
        "gap_activity": round(gap_activity, 4),
        "volatility_expansion": round(volatility_expansion, 4),
        "weak_close_fade": round(weak_close_fade, 4),
    }

    candle_tags: dict[str, float] = {
        "breakout": breakout_strength,
        "breakdown": breakdown_strength,
        "tight_now": tight_now,
        "tight_prior": tight_prior,
        "pullback": pullback_setup,
        "near_52w_high": near_52w_factor,
        "bullish_thrust": candle_bullish_thrust,
        "slope_20": slope_20,
        "slope_50": slope_50,
        "oversold_reversal": oversold_reversal,
        "rvol_peak": rvol_peak,
        "rsi14": rsi_now,
        "upper_wick_rejection": upper_wick_rejection,
        "lower_wick_demand": lower_wick_demand,
        "clean_candle_bodies": clean_candle_bodies,
        "trend_smoothness": trend_smoothness,
        "extension_from_ma": extension_from_ma,
        "gap_activity": gap_activity,
        "volatility_expansion": volatility_expansion,
        "weak_close_fade": weak_close_fade,
    }

    # Unit-normalized concatenated base vector for persistent snapshot storage
    def _l2(arr: np.ndarray) -> np.ndarray:
        norm = float(np.linalg.norm(arr))
        return arr / norm if norm > EPS else np.zeros_like(arr)

    base_vector = np.concatenate(
        [
            _l2(traj_vector) * 0.55,
            _l2(morph_vector) * 0.25,
            _l2(regime_vector) * 0.20,
        ]
    )

    return ChartBaseFeatures(
        symbol=symbol,
        timeframe=timeframe,
        window_end=resolved_end,
        last_close=last_close,
        prev_close=prev_close,
        change_pct=round(change_pct, 3),
        high_52w=high_52w,
        low_52w=low_52w,
        near_52w_high_pct=round(near_52w_high_pct, 3),
        has_volume=has_volume,
        atr=atr_now,
        atr_pct=atr_pct,
        traj_vector=traj_vector,
        morph_vector=morph_vector,
        regime_vector=regime_vector,
        base_vector=base_vector,
        factor_scores=factor_scores,
        candle_tags=candle_tags,
        raw_arrays={
            "open": o,
            "high": h,
            "low": lo,
            "close": c,
            "volume": v,
            "atr": atr_arr,
        },
    )


# ---------------------------------------------------------------------------
# Semantic Indicator Feature Extraction (CRITICAL SEMANTIC RULES)
# ---------------------------------------------------------------------------


def _extract_single_ma_feature(
    base: ChartBaseFeatures, ind: NormalizedIndicator
) -> tuple[IndicatorSemanticFeature, np.ndarray]:
    """Extract purely relative candle-to-MA semantics (NEVER absolute MA levels)."""
    c = base.raw_arrays["close"]
    h = base.raw_arrays["high"]
    lo = base.raw_arrays["low"]
    atr_arr = base.raw_arrays["atr"]
    n = len(c)
    period = int(ind.params.get("period", 20))

    ma = compute_sma(c, period) if ind.type == "sma" else compute_ema(c, period)
    atr_now = max(float(atr_arr[-1]), EPS)

    # Normalized signed distance at t, t-3, t-7
    dist_0 = (c[-1] - ma[-1]) / atr_now
    dist_3 = (c[max(0, n - 4)] - ma[max(0, n - 4)]) / max(float(atr_arr[max(0, n - 4)]), EPS)
    dist_7 = (c[max(0, n - 8)] - ma[max(0, n - 8)]) / max(float(atr_arr[max(0, n - 8)]), EPS)

    # Regime: above vs below MA
    above_regime = float(_safe_tanh(dist_0 / 0.6))

    # Recent cross-up / breakout above MA (within last 1-5 bars)
    look = min(n - 1, 5)
    prev_diffs = (c[-look - 1 : -1] - ma[-look - 1 : -1]) / atr_now if look >= 1 else np.array([dist_0])
    min_prev_diff = float(np.min(prev_diffs))
    max_prev_diff = float(np.max(prev_diffs))

    # Cross-up: currently above MA, and within last 5 bars close was at or below MA
    cross_up = float(
        _sigmoid((dist_0 - 0.05) / 0.28)
        * _sigmoid((0.20 - min_prev_diff) / 0.32)
        * _sigmoid(((dist_0 - min_prev_diff) - 0.35) / 0.35)
    )
    # Cross-down: currently below MA, and within last 5 bars close was at or above MA
    cross_down = float(
        _sigmoid((-dist_0 - 0.05) / 0.28)
        * _sigmoid((max_prev_diff + 0.20) / 0.32)
        * _sigmoid(((max_prev_diff - dist_0) - 0.35) / 0.35)
    )

    # Support at / slightly above MA:
    # Close holds above MA (0 to +1.85 ATR), recent lows touched/neared MA, mostly stayed above MA recently
    sup_win = min(n, 5)
    low_to_ma = (lo[-sup_win:] - ma[-sup_win:]) / atr_now
    min_low_gap = float(np.min(np.abs(low_to_ma)))
    low_touched_zone = float(
        _sigmoid((0.85 - min_low_gap) / 0.28)
        * _sigmoid((float(np.min(low_to_ma)) + 0.95) / 0.30)
    )
    close_holds_above = float(
        _sigmoid((dist_0 + 0.05) / 0.25) * _sigmoid((1.95 - dist_0) / 0.48)
    )
    prior_above_frac = float(np.mean(c[-min(n, 8) :] >= ma[-min(n, 8) :] - 0.25 * atr_now))
    # Distinguish support bounce from fresh upward crossover from below
    support_score = float(
        np.clip(
            low_touched_zone
            * close_holds_above
            * (0.45 + 0.55 * prior_above_frac)
            * (1.0 - 0.55 * cross_up),
            0.0,
            1.0,
        )
    )

    # Resistance at / slightly below MA:
    high_to_ma = (h[-sup_win:] - ma[-sup_win:]) / atr_now
    min_high_gap = float(np.min(np.abs(high_to_ma)))
    high_touched_zone = float(
        _sigmoid((0.85 - min_high_gap) / 0.28)
        * _sigmoid((0.95 - float(np.max(high_to_ma))) / 0.30)
    )
    close_holds_below = float(
        _sigmoid((-dist_0 + 0.05) / 0.25) * _sigmoid((1.95 + dist_0) / 0.48)
    )
    prior_below_frac = float(np.mean(c[-min(n, 8) :] <= ma[-min(n, 8) :] + 0.25 * atr_now))
    resistance_score = float(
        np.clip(
            high_touched_zone
            * close_holds_below
            * (0.45 + 0.55 * prior_below_frac)
            * (1.0 - 0.55 * cross_down),
            0.0,
            1.0,
        )
    )

    # MA slope relative to volatility
    s_look = min(n - 1, 5)
    ma_slope = (
        float(_safe_tanh(((ma[-1] - ma[-1 - s_look]) / (s_look * atr_now + EPS)) * 3.2))
        if s_look >= 1
        else 0.0
    )

    vec = np.array(
        [
            float(_safe_tanh(dist_0 / 2.5)) * 1.2,
            float(_safe_tanh(dist_3 / 2.5)) * 0.8,
            float(_safe_tanh(dist_7 / 2.5)) * 0.6,
            above_regime * 1.1,
            cross_up * 2.2,
            cross_down * 2.2,
            support_score * 2.2,
            resistance_score * 2.0,
            ma_slope * 1.1,
        ],
        dtype=np.float64,
    )

    tags = {
        "dist_atr": float(dist_0),
        "above_regime": above_regime,
        "cross_up": cross_up,
        "cross_down": cross_down,
        "support": support_score,
        "resistance": resistance_score,
        "slope": ma_slope,
    }
    return (
        IndicatorSemanticFeature(
            id=ind.id,
            type=ind.type,
            label=ind.label,
            vector=vec,
            tags=tags,
            valid=True,
        ),
        ma,
    )


def _extract_inter_ma_feature(
    fast_ind: NormalizedIndicator,
    fast_ma: np.ndarray,
    slow_ind: NormalizedIndicator,
    slow_ma: np.ndarray,
    atr_arr: np.ndarray,
) -> IndicatorSemanticFeature:
    """Extract inter-MA ordering, spread, convergence, and golden/death cross semantics."""
    n = len(fast_ma)
    atr_now = max(float(atr_arr[-1]), EPS)
    diff_now = (fast_ma[-1] - slow_ma[-1]) / atr_now
    look = min(n - 1, 6)
    diff_prev = (
        (fast_ma[-1 - look] - slow_ma[-1 - look]) / max(float(atr_arr[-1 - look]), EPS)
        if look >= 1
        else diff_now
    )

    alignment = float(_safe_tanh(diff_now / 0.8))  # +1 if fast > slow, -1 if fast < slow
    spread = float(_safe_tanh(diff_now / 3.0))
    spread_delta = float(_safe_tanh((diff_now - diff_prev) / 1.2))

    # Recent golden / death cross within last 8 bars
    c_look = min(n - 1, 8)
    recent_diffs = (fast_ma[-c_look - 1 :] - slow_ma[-c_look - 1 :]) / atr_now
    golden_cross = float(
        _sigmoid((diff_now - 0.02) / 0.25)
        * _sigmoid((-float(np.min(recent_diffs[:-1])) + 0.08) / 0.25)
        if len(recent_diffs) > 1
        else 0.0
    )
    death_cross = float(
        _sigmoid((-diff_now - 0.02) / 0.25)
        * _sigmoid((float(np.max(recent_diffs[:-1])) + 0.08) / 0.25)
        if len(recent_diffs) > 1
        else 0.0
    )

    pair_id = f"pair:{fast_ind.id}:{slow_ind.id}"
    pair_label = f"{fast_ind.label}/{slow_ind.label}"
    vec = np.array(
        [
            alignment * 2.2,
            spread * 1.2,
            spread_delta * 1.0,
            golden_cross * 1.8,
            death_cross * 1.8,
        ],
        dtype=np.float64,
    )
    tags = {
        "fast_label": 1.0,
        "diff_atr": float(diff_now),
        "alignment": alignment,
        "spread_delta": spread_delta,
        "golden_cross": golden_cross,
        "death_cross": death_cross,
    }
    return IndicatorSemanticFeature(
        id=pair_id,
        type="inter_ma",
        label=pair_label,
        vector=vec,
        tags=tags,
        valid=True,
    )


def _extract_rsi_feature(
    base: ChartBaseFeatures, ind: NormalizedIndicator
) -> IndicatorSemanticFeature:
    """Extract RSI feature emphasizing ABSOLUTE value and extreme regimes (>80, <30)."""
    c = base.raw_arrays["close"]
    n = len(c)
    period = int(ind.params.get("period", 14))
    rsi = compute_rsi(c, period)
    rsi_now = float(rsi[-1])
    rsi_avg3 = float(np.mean(rsi[-min(n, 3) :]))
    rsi_slope = float(_safe_tanh((rsi[-1] - rsi[max(0, n - 6)]) / 14.0))

    overbought_80 = float(_sigmoid((rsi_now - 80.0) / 2.8))
    overbought_70 = float(_sigmoid((rsi_now - 70.0) / 3.8))
    bull_55 = float(_sigmoid((rsi_now - 55.0) / 6.0))
    oversold_30 = float(_sigmoid((30.0 - rsi_now) / 3.8))
    oversold_20 = float(_sigmoid((20.0 - rsi_now) / 2.8))

    vec = np.array(
        [
            rsi_now / 100.0,
            rsi_avg3 / 100.0,
            overbought_80,
            overbought_70,
            bull_55,
            oversold_30,
            oversold_20,
            rsi_slope,
        ],
        dtype=np.float64,
    )
    tags = {
        "rsi": rsi_now,
        "rsi_avg3": rsi_avg3,
        "rsi_slope": rsi_slope,
        "overbought_80": overbought_80,
        "overbought_70": overbought_70,
        "oversold_30": oversold_30,
    }
    return IndicatorSemanticFeature(
        id=ind.id,
        type="rsi",
        label=ind.label,
        vector=vec,
        tags=tags,
        valid=True,
    )


def _extract_volume_feature(
    base: ChartBaseFeatures, ind: NormalizedIndicator
) -> IndicatorSemanticFeature:
    """Extract RELATIVE volume dynamics (surge vs dry-up, up/down candle balance)."""
    v = base.raw_arrays["volume"]
    c = base.raw_arrays["close"]
    o = base.raw_arrays["open"]
    n = len(v)
    ma_period = int(ind.params.get("ma_period", 20))

    if not base.has_volume:
        return IndicatorSemanticFeature(
            id=ind.id,
            type="volume",
            label=ind.label,
            vector=np.zeros(8, dtype=np.float64),
            tags={"has_volume": 0.0, "rvol_3": 1.0, "rvol_1": 1.0, "surge": 0.0, "dryup": 0.0, "up_balance": 0.0},
            valid=False,
        )

    base_start = max(0, n - ma_period - 4)
    base_end = max(1, n - 4)
    base_slice = v[base_start:base_end]
    pos_base = base_slice[base_slice > 0]
    vol_base = float(np.median(pos_base)) if len(pos_base) > 0 else float(np.mean(v[-min(n, ma_period) :]))
    vol_base = max(vol_base, EPS)

    rvol_1 = float(v[-1] / vol_base)
    rvol_3 = float(np.mean(v[-min(n, 3) :]) / vol_base)
    rvol_5 = float(np.mean(v[-min(n, 5) :]) / vol_base)
    rvol_max3 = float(np.max(v[-min(n, 3) :]) / vol_base)

    # Surge vs dry-up scores
    peak_ratio = max(rvol_3, rvol_1 * 0.9)
    surge_score = float(_sigmoid((peak_ratio - 1.60) / 0.42))
    dryup_score = float(_sigmoid((0.75 - rvol_3) / 0.18))

    # Up-candle vs down-candle volume balance over last 5 bars
    k = min(n, 5)
    up_mask = c[-k:] >= o[-k:]
    up_vol = float(np.sum(v[-k:][up_mask]))
    down_vol = float(np.sum(v[-k:][~up_mask]))
    up_balance = (up_vol - down_vol) / max(up_vol + down_vol, EPS)

    # Volume acceleration (last 5 vs prior 10)
    prior_10 = float(np.mean(v[max(0, n - 15) : max(1, n - 5)]))
    vol_trend = float(_safe_tanh((float(np.mean(v[-k:])) - prior_10) / vol_base))

    vec = np.array(
        [
            math.log1p(min(rvol_1, 12.0)),
            math.log1p(min(rvol_3, 12.0)) * 1.4,
            math.log1p(min(rvol_5, 12.0)),
            math.log1p(min(rvol_max3, 12.0)) * 1.2,
            surge_score * 2.0,
            dryup_score * 1.8,
            up_balance * 1.1,
            vol_trend * 1.1,
        ],
        dtype=np.float64,
    )
    tags = {
        "has_volume": 1.0,
        "rvol_1": rvol_1,
        "rvol_3": rvol_3,
        "rvol_5": rvol_5,
        "surge": surge_score,
        "dryup": dryup_score,
        "up_balance": up_balance,
    }
    return IndicatorSemanticFeature(
        id=ind.id,
        type="volume",
        label=ind.label,
        vector=vec,
        tags=tags,
        valid=True,
    )


def _extract_macd_feature(
    base: ChartBaseFeatures, ind: NormalizedIndicator
) -> IndicatorSemanticFeature:
    """Extract ATR-normalized MACD crossover, histogram dynamics, and zero-line regime."""
    c = base.raw_arrays["close"]
    atr_now = max(float(base.raw_arrays["atr"][-1]), EPS)
    n = len(c)
    fast = int(ind.params.get("fast", 12))
    slow = int(ind.params.get("slow", 26))
    sig = int(ind.params.get("signal", 9))

    macd_line, signal_line, hist = compute_macd(c, fast, slow, sig)
    macd_norm = float(_safe_tanh(macd_line[-1] / (2.0 * atr_now)))
    hist_norm = float(_safe_tanh(hist[-1] / (1.0 * atr_now)))
    above_signal = float(_safe_tanh((macd_line[-1] - signal_line[-1]) / (0.45 * atr_now)))
    above_zero = float(_safe_tanh(macd_line[-1] / (0.65 * atr_now)))

    # Histogram expansion / contraction
    h_prev = hist[max(0, n - 4)]
    hist_slope = float(_safe_tanh((hist[-1] - h_prev) / (0.65 * atr_now)))

    # Recent bullish / bearish signal crossover within last 4 bars
    look = min(n - 1, 4)
    prev_h = hist[-look - 1 : -1] / atr_now if look >= 1 else np.array([hist[-1] / atr_now])
    bull_cross = float(
        _sigmoid((hist[-1] / atr_now - 0.02) / 0.18)
        * _sigmoid((-float(np.min(prev_h)) + 0.05) / 0.18)
    )
    bear_cross = float(
        _sigmoid((-hist[-1] / atr_now - 0.02) / 0.18)
        * _sigmoid((float(np.max(prev_h)) + 0.05) / 0.18)
    )

    vec = np.array(
        [
            macd_norm,
            hist_norm * 1.3,
            above_signal * 1.4,
            above_zero * 1.2,
            hist_slope * 1.2,
            bull_cross * 2.0,
            bear_cross * 2.0,
        ],
        dtype=np.float64,
    )
    tags = {
        "above_signal": above_signal,
        "above_zero": above_zero,
        "hist_norm": hist_norm,
        "hist_slope": hist_slope,
        "bull_cross": bull_cross,
        "bear_cross": bear_cross,
    }
    return IndicatorSemanticFeature(
        id=ind.id,
        type="macd",
        label=ind.label,
        vector=vec,
        tags=tags,
        valid=True,
    )


def _extract_bb_feature(
    base: ChartBaseFeatures, ind: NormalizedIndicator
) -> IndicatorSemanticFeature:
    """Extract Bollinger Bands %B position, band breakout, and bandwidth squeeze."""
    c = base.raw_arrays["close"]
    n = len(c)
    period = int(ind.params.get("period", 20))
    std = float(ind.params.get("std", 2.0))

    _, _, _, pct_b, bw = compute_bollinger(c, period, std)
    pct_b_now = float(np.clip(pct_b[-1], -0.5, 1.5))
    pct_b_delta = float(_safe_tanh((pct_b_now - float(np.clip(pct_b[max(0, n - 6)], -0.5, 1.5))) * 2.0))

    bw_hist = bw[-min(n, 60) :]
    bw_med = max(float(np.median(bw_hist)), EPS)
    rel_bw = float(bw[-1] / bw_med)
    squeeze = float(_sigmoid((0.76 - rel_bw) / 0.16))
    upper_break = float(_sigmoid((pct_b_now - 0.94) / 0.12))
    lower_break = float(_sigmoid((0.06 - pct_b_now) / 0.12))

    vec = np.array(
        [
            (pct_b_now - 0.5) * 2.0,
            pct_b_delta,
            float(_safe_tanh((rel_bw - 1.0) * 1.5)),
            squeeze * 1.8,
            upper_break * 1.8,
            lower_break * 1.8,
        ],
        dtype=np.float64,
    )
    tags = {
        "pct_b": pct_b_now,
        "rel_bw": rel_bw,
        "squeeze": squeeze,
        "upper_break": upper_break,
        "lower_break": lower_break,
    }
    return IndicatorSemanticFeature(
        id=ind.id,
        type="bb",
        label=ind.label,
        vector=vec,
        tags=tags,
        valid=True,
    )


def extract_indicator_features(
    base: ChartBaseFeatures,
    indicators: list[NormalizedIndicator],
) -> IndicatorFeatureBundle:
    """Compute semantic indicator features and inter-MA pair relations."""
    per_ind: dict[str, IndicatorSemanticFeature] = {}
    ma_series: list[tuple[int, NormalizedIndicator, np.ndarray]] = []

    for ind in indicators:
        if ind.type in ("sma", "ema"):
            feat, series = _extract_single_ma_feature(base, ind)
            per_ind[ind.id] = feat
            ma_series.append((int(ind.params.get("period", 20)), ind, series))
        elif ind.type == "rsi":
            per_ind[ind.id] = _extract_rsi_feature(base, ind)
        elif ind.type == "volume":
            per_ind[ind.id] = _extract_volume_feature(base, ind)
        elif ind.type == "macd":
            per_ind[ind.id] = _extract_macd_feature(base, ind)
        elif ind.type == "bb":
            per_ind[ind.id] = _extract_bb_feature(base, ind)

    inter_pairs: dict[str, IndicatorSemanticFeature] = {}
    if len(ma_series) >= 2:
        ma_series.sort(key=lambda item: (item[0], item[1].type))
        atr_arr = base.raw_arrays["atr"]
        # Compare adjacent pairs plus fastest vs slowest when 3+ MAs are active
        pair_indices: list[tuple[int, int]] = [(i, i + 1) for i in range(len(ma_series) - 1)]
        if len(ma_series) >= 3:
            pair_indices.append((0, len(ma_series) - 1))
        for i, j in pair_indices:
            _, fast_ind, fast_arr = ma_series[i]
            _, slow_ind, slow_arr = ma_series[j]
            pair_feat = _extract_inter_ma_feature(fast_ind, fast_arr, slow_ind, slow_arr, atr_arr)
            inter_pairs[pair_feat.id] = pair_feat

    return IndicatorFeatureBundle(per_indicator=per_ind, inter_ma_pairs=inter_pairs)


def extract_snapshot_features(
    df: pd.DataFrame,
    active_indicators: list[Any] | None = None,
    symbol: str = "",
    timeframe: str = "1D",
    window_end: str | int | None = None,
) -> dict[str, Any]:
    """Extract frozen snapshot features for POST /api/feedback persistence."""
    base = extract_base_features(df, symbol=symbol, timeframe=timeframe, window_end=window_end)
    norm_inds = normalize_indicators(active_indicators)
    ind_bundle = extract_indicator_features(base, norm_inds) if norm_inds else None
    ind_summary = (
        {
            k: {tk: round(float(tv), 4) for tk, tv in v.tags.items()}
            for k, v in ind_bundle.per_indicator.items()
        }
        if ind_bundle
        else {}
    )
    return {
        "window_end": base.window_end,
        "last_close": round(base.last_close, 4),
        "change_pct": round(base.change_pct, 3),
        "near_52w_high_pct": round(base.near_52w_high_pct, 3),
        "feature_vector": [round(float(x), 6) for x in base.base_vector.tolist()],
        "factor_scores": dict(base.factor_scores),
        "indicator_summary": ind_summary,
    }


# ---------------------------------------------------------------------------
# Cached Universe Index for <50ms Vectorized Scanning Across 500 Stocks
# ---------------------------------------------------------------------------


@dataclass
class UniverseEntry:
    """Metadata and OHLCV DataFrame for a single stock or index."""

    symbol: str
    name: str
    sector: str
    industry: str | None = None
    asset_type: str = "stock"
    df: pd.DataFrame | None = None


@dataclass
class TimeframeFeatureIndex:
    """Precomputed vectorized matrices for one timeframe."""

    timeframe: str
    symbols: list[str]
    symbol_to_idx: dict[str, int]
    meta: list[UniverseEntry]
    bases: list[ChartBaseFeatures]
    traj_unit: np.ndarray  # (N, D_traj)
    morph_unit: np.ndarray  # (N, D_morph)
    regime_unit: np.ndarray  # (N, D_regime)
    regime_raw: np.ndarray  # (N, D_regime)
    base_unit: np.ndarray  # (N, D_base)
    factor_matrix: np.ndarray  # (N, 10)
    last_closes: np.ndarray  # (N,)
    indicator_cache: dict[str, list[IndicatorSemanticFeature]] = field(default_factory=dict)
    inter_ma_cache: dict[str, list[IndicatorSemanticFeature]] = field(default_factory=dict)


def _normalize_rows(mat: np.ndarray) -> np.ndarray:
    """L2-normalize every row of a 2D array safely."""
    norms = np.linalg.norm(mat, axis=1, keepdims=True)
    return np.divide(mat, norms, out=np.zeros_like(mat), where=norms > EPS)


def _coerce_entry(raw: UniverseEntry | dict[str, Any]) -> UniverseEntry:
    """Coerce dict or UniverseEntry into a normalized UniverseEntry."""
    if isinstance(raw, UniverseEntry):
        return raw
    sector = str(raw.get("sector") or raw.get("industry") or "Unknown")
    industry = raw.get("industry") or sector
    asset_type = str(raw.get("asset_type") or ("index" if sector.lower() == "index" else "stock"))
    return UniverseEntry(
        symbol=str(raw["symbol"]),
        name=str(raw.get("name") or raw["symbol"]),
        sector=sector,
        industry=str(industry),
        asset_type=asset_type,
        df=raw.get("df"),
    )


class UniverseFeatureCache:
    """In-memory vectorized feature store for fast similarity and For You scans."""

    def __init__(self) -> None:
        self._indices: dict[str, TimeframeFeatureIndex] = {}

    def build_timeframe(
        self,
        timeframe: str,
        entries: list[UniverseEntry | dict[str, Any]],
    ) -> TimeframeFeatureIndex:
        """Precompute base candlestick matrices and factor vectors for a timeframe."""
        symbols: list[str] = []
        meta_list: list[UniverseEntry] = []
        bases: list[ChartBaseFeatures] = []

        for raw in entries:
            entry = _coerce_entry(raw)
            if entry.df is None or len(entry.df) < 5:
                continue
            try:
                base = extract_base_features(entry.df, symbol=entry.symbol, timeframe=timeframe)
            except (ValueError, TypeError, KeyError) as exc:
                logger.debug("Skipping symbol '%s' on %s: %s", entry.symbol, timeframe, exc)
                continue
            symbols.append(entry.symbol)
            meta_list.append(entry)
            bases.append(base)

        if not bases:
            empty = TimeframeFeatureIndex(
                timeframe=timeframe,
                symbols=[],
                symbol_to_idx={},
                meta=[],
                bases=[],
                traj_unit=np.zeros((0, 1), dtype=np.float64),
                morph_unit=np.zeros((0, 1), dtype=np.float64),
                regime_unit=np.zeros((0, 1), dtype=np.float64),
                regime_raw=np.zeros((0, 1), dtype=np.float64),
                base_unit=np.zeros((0, 1), dtype=np.float64),
                factor_matrix=np.zeros((0, len(FACTOR_KEYS)), dtype=np.float64),
                last_closes=np.zeros((0,), dtype=np.float64),
            )
            self._indices[timeframe] = empty
            return empty

        traj_mat = np.vstack([b.traj_vector for b in bases])
        morph_mat = np.vstack([b.morph_vector for b in bases])
        regime_mat = np.vstack([b.regime_vector for b in bases])
        base_mat = np.vstack([b.base_vector for b in bases])
        factor_mat = np.asarray(
            [[b.factor_scores[k] for k in FACTOR_KEYS] for b in bases], dtype=np.float64
        )
        closes = np.asarray([b.last_close for b in bases], dtype=np.float64)

        index = TimeframeFeatureIndex(
            timeframe=timeframe,
            symbols=symbols,
            symbol_to_idx={s: i for i, s in enumerate(symbols)},
            meta=meta_list,
            bases=bases,
            traj_unit=_normalize_rows(traj_mat),
            morph_unit=_normalize_rows(morph_mat),
            regime_unit=_normalize_rows(regime_mat),
            regime_raw=regime_mat,
            base_unit=_normalize_rows(base_mat),
            factor_matrix=factor_mat,
            last_closes=closes,
        )
        self._indices[timeframe] = index
        return index

    def get_timeframe_index(self, timeframe: str) -> TimeframeFeatureIndex | None:
        """Return precomputed timeframe index if built."""
        return self._indices.get(timeframe)

    def get_or_compute_indicator_column(
        self, index: TimeframeFeatureIndex, ind: NormalizedIndicator
    ) -> list[IndicatorSemanticFeature]:
        """Return cached semantic indicator features across all symbols in timeframe."""
        cached = index.indicator_cache.get(ind.id)
        if cached is not None:
            return cached

        feats: list[IndicatorSemanticFeature] = []
        for base in index.bases:
            if ind.type in ("sma", "ema"):
                feat, _ = _extract_single_ma_feature(base, ind)
            elif ind.type == "rsi":
                feat = _extract_rsi_feature(base, ind)
            elif ind.type == "volume":
                feat = _extract_volume_feature(base, ind)
            elif ind.type == "macd":
                feat = _extract_macd_feature(base, ind)
            else:
                feat = _extract_bb_feature(base, ind)
            feats.append(feat)
        index.indicator_cache[ind.id] = feats
        return feats

    def get_or_compute_inter_ma_column(
        self,
        index: TimeframeFeatureIndex,
        fast_ind: NormalizedIndicator,
        slow_ind: NormalizedIndicator,
    ) -> list[IndicatorSemanticFeature]:
        """Return cached inter-MA pair semantic features across all symbols."""
        pair_id = f"pair:{fast_ind.id}:{slow_ind.id}"
        cached = index.inter_ma_cache.get(pair_id)
        if cached is not None:
            return cached

        fast_p = int(fast_ind.params.get("period", 20))
        slow_p = int(slow_ind.params.get("period", 50))
        feats: list[IndicatorSemanticFeature] = []
        for base in index.bases:
            c = base.raw_arrays["close"]
            fast_arr = compute_sma(c, fast_p) if fast_ind.type == "sma" else compute_ema(c, fast_p)
            slow_arr = compute_sma(c, slow_p) if slow_ind.type == "sma" else compute_ema(c, slow_p)
            feats.append(
                _extract_inter_ma_feature(
                    fast_ind, fast_arr, slow_ind, slow_arr, base.raw_arrays["atr"]
                )
            )
        index.inter_ma_cache[pair_id] = feats
        return feats

    def build_from_store(
        self,
        store: Any,
        timeframe: str,
        bars: int = MAX_STORED_BARS,
        min_bars: int = 10,
    ) -> TimeframeFeatureIndex:
        """Build a timeframe feature index directly from a MarketDataStore."""
        universe_infos = store.get_universe()
        ohlcv_map = store.get_all_ohlcv(timeframe=timeframe, bars=bars, min_bars=min_bars)
        entries: list[UniverseEntry] = []
        for info in universe_infos:
            sym = info.symbol if hasattr(info, "symbol") else info["symbol"]
            df = ohlcv_map.get(sym)
            if df is None or len(df) < min_bars:
                continue
            entries.append(
                UniverseEntry(
                    symbol=sym,
                    name=info.name if hasattr(info, "name") else str(info.get("name", sym)),
                    sector=info.sector if hasattr(info, "sector") else str(info.get("sector", "Unknown")),
                    industry=(
                        info.industry
                        if hasattr(info, "industry")
                        else info.get("industry")
                    ),
                    asset_type=(
                        info.asset_type
                        if hasattr(info, "asset_type")
                        else str(info.get("asset_type", "stock"))
                    ),
                    df=df,
                )
            )
        return self.build_timeframe(timeframe=timeframe, entries=entries)

    def invalidate(self, timeframe: str | None = None) -> None:
        """Clear cached features after market data or Bhavcopy refresh."""
        if timeframe is None:
            self._indices.clear()
        else:
            self._indices.pop(timeframe, None)
