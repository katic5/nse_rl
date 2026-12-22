"""Export compact static JSON + binary Float32 bundles for GitHub Pages deployment."""

from __future__ import annotations

import argparse
import gzip
import json
import logging
import os
import struct
import sys
import time
from datetime import UTC, date, datetime
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from .bhavcopy import (
    OFFICIAL_BHAVCOPY_META_KEY,
    sync_latest_bhavcopy,
    sync_recent_hourly,
)
from .fundamentals import FUNDAMENTALS_SCHEMA_VERSION, sync_fundamentals
from .indicators import high_52w_metrics, volume_metrics
from .storage import (
    DEFAULT_DB_DIR,
    DEFAULT_SYMBOL,
    INDEX_STRIP_SYMBOLS,
    OHLCV_COLUMNS,
    MarketDataStore,
    SymbolInfo,
    format_candle_time,
)

logger = logging.getLogger(__name__)

SCHEMA_VERSION = 1
FINANCIALS_SCHEMA_VERSION = 1
FINANCIALS_SHARD_VERSION = 2
FINANCIALS_SHARD_COUNT = 16
BOOTSTRAP_SYMBOL = DEFAULT_SYMBOL
BOOTSTRAP_TIMEFRAME = "1D"
BOOTSTRAP_CHART_BARS = 180
BOOTSTRAP_SIMILAR_LIMIT = 12
BOOTSTRAP_MINI_BARS = 45
FEED_BOOTSTRAP_LIMIT = 24
FEED_BOOTSTRAP_MINI_BARS = 65
OHLCV_V2_MAGIC = b"NPV2"
OHLCV_V2_VERSION = 2
OHLCV_V2_ENCODING = "v2_delta_i32_shuf"
_FIN_BASIS_LIST: tuple[str, ...] = ("consolidated", "standalone")
_FIN_SOURCE_LIST: tuple[str, ...] = ("screener", "yfinance", "none")
_FIN_FORMAT_LIST: tuple[str, ...] = ("cr", "pct", "eps", "ratio")
_FIN_EMPHASIS_LIST: tuple[str, ...] = ("normal", "subtotal", "total")
BASE_VECTOR_WEIGHTS: list[float] = [0.55, 0.25, 0.20]
CANDLE_TAG_KEYS: list[str] = [
    "breakout",
    "breakdown",
    "tight_now",
    "tight_prior",
    "pullback",
    "near_52w_high",
    "bullish_thrust",
    "slope_20",
    "slope_50",
    "oversold_reversal",
    "rvol_peak",
    "rsi14",
]

DEFAULT_BAR_LIMITS: dict[str, int] = {
    "1D": 252,
    "1W": 104,
    "1H": 68,
}


def _import_engine_components() -> dict[str, Any]:
    """Import feature extraction and similarity engine primitives from backend.engine."""
    try:
        from backend.engine.features import (
            FACTOR_KEYS,
            FACTOR_LABELS,
            TimeframeFeatureIndex,
            UniverseEntry,
            UniverseFeatureCache,
            extract_base_features,
        )
        from backend.engine.recommender import get_taste_profile, recommend_for_you
        from backend.engine.similarity import find_similar
    except ModuleNotFoundError:
        repo_root = str(Path(__file__).resolve().parents[2])
        if repo_root not in sys.path:
            sys.path.insert(0, repo_root)
        from backend.engine.features import (
            FACTOR_KEYS,
            FACTOR_LABELS,
            TimeframeFeatureIndex,
            UniverseEntry,
            UniverseFeatureCache,
            extract_base_features,
        )
        from backend.engine.recommender import get_taste_profile, recommend_for_you
        from backend.engine.similarity import find_similar
    return {
        "factor_keys": list(FACTOR_KEYS),
        "factor_labels": dict(FACTOR_LABELS),
        "extract_base_features": extract_base_features,
        "TimeframeFeatureIndex": TimeframeFeatureIndex,
        "UniverseEntry": UniverseEntry,
        "UniverseFeatureCache": UniverseFeatureCache,
        "find_similar": find_similar,
        "get_taste_profile": get_taste_profile,
        "recommend_for_you": recommend_for_you,
    }


def _round_float(val: float, ndigits: int = 4, default: float = 0.0) -> float:
    f = float(val)
    if not np.isfinite(f):
        return default
    rounded = round(f, ndigits)
    return 0.0 if rounded == 0.0 else rounded


def _round_array(arr: np.ndarray, ndigits: int = 4) -> list[float]:
    return [_round_float(x, ndigits) for x in arr.tolist()]


def encode_time_runs(indices: list[int]) -> list[int]:
    """Run-length encode monotonically increasing index sequences as [start, len, ...]."""
    if not indices:
        return []
    runs: list[int] = []
    start = indices[0]
    length = 1
    for idx in indices[1:]:
        if idx == start + length:
            length += 1
        else:
            runs.extend((start, length))
            start = idx
            length = 1
    runs.extend((start, length))
    return runs


def decode_time_runs(runs: list[int]) -> list[int]:
    """Expand [start, len, ...] run-length pairs back into index integers."""
    indices: list[int] = []
    for pos in range(0, len(runs), 2):
        start = runs[pos]
        length = runs[pos + 1]
        indices.extend(range(start, start + length))
    return indices


def financials_shard_id(symbol: str) -> str:
    """Return deterministic 16-bucket shard ID ('0'..'f') via FNV-1a 32-bit."""
    canonical = symbol.strip().upper()
    h = 0x811C9DC5
    for byte in canonical.encode("utf-8"):
        h ^= byte
        h = (h * 0x01000193) & 0xFFFFFFFF
    return f"{h & 0x0F:x}"


def _shuffle_u32_channel(arr: np.ndarray) -> bytes:
    """Transpose 4-byte elements into 4 contiguous byte planes for higher gzip compression."""
    n = len(arr)
    if n == 0:
        return b""
    return np.ascontiguousarray(arr.view(np.uint8).reshape(n, 4).T).tobytes()


def _unshuffle_u32_channel(buf: memoryview, n: int, dtype: str) -> np.ndarray:
    """Invert `_shuffle_u32_channel` back into a 1D typed numpy array."""
    if n == 0:
        return np.empty(0, dtype=dtype)
    planes = np.frombuffer(buf, dtype=np.uint8).reshape(4, n)
    return np.ascontiguousarray(planes.T).view(dtype).reshape(n)


def encode_ohlcv_v2(chunks: list[np.ndarray]) -> bytes:
    """Encode OHLCV chunks into compact v2 delta-paise + byte-shuffled binary format.

    Layout:
      - 16-byte header: magic 'NPV2' (4B), version=2 (u32), total_bars N (u32), num_symbols S (u32)
      - S * u32 per-symbol bar counts
      - 4 byte-shuffled i32 delta channels (d0=O[0]/O[t]-C[t-1], d1=H-max(O,C),
        d2=min(O,C)-L, d3=C-O) in paise (price * 100)
      - 1 byte-shuffled f32 volume channel (avoids int32 overflow on high-volume weekly bars)
    """
    counts = np.asarray([int(chunk.shape[0]) for chunk in chunks], dtype="<u4")
    num_symbols = int(len(counts))
    total_bars = int(counts.sum()) if num_symbols else 0
    header = struct.pack(
        "<4sIII",
        OHLCV_V2_MAGIC,
        OHLCV_V2_VERSION,
        total_bars,
        num_symbols,
    )
    if total_bars == 0:
        return header + counts.tobytes()

    d0 = np.empty(total_bars, dtype="<i4")
    d1 = np.empty(total_bars, dtype="<i4")
    d2 = np.empty(total_bars, dtype="<i4")
    d3 = np.empty(total_bars, dtype="<i4")
    vol = np.empty(total_bars, dtype="<f4")

    pos = 0
    for chunk in chunks:
        cnt = int(chunk.shape[0])
        if cnt == 0:
            continue
        mat64 = np.nan_to_num(
            np.asarray(chunk, dtype=np.float64),
            nan=0.0,
            posinf=0.0,
            neginf=0.0,
        )
        o = np.rint(mat64[:, 0] * 100.0).astype("<i4")
        h = np.rint(mat64[:, 1] * 100.0).astype("<i4")
        l_arr = np.rint(mat64[:, 2] * 100.0).astype("<i4")
        cl = np.rint(mat64[:, 3] * 100.0).astype("<i4")

        d0[pos] = o[0]
        if cnt > 1:
            d0[pos + 1 : pos + cnt] = o[1:] - cl[:-1]
        hi_oc = np.maximum(o, cl)
        lo_oc = np.minimum(o, cl)
        d1[pos : pos + cnt] = h - hi_oc
        d2[pos : pos + cnt] = lo_oc - l_arr
        d3[pos : pos + cnt] = cl - o
        vol[pos : pos + cnt] = mat64[:, 4].astype("<f4")
        pos += cnt

    return b"".join(
        (
            header,
            counts.tobytes(),
            _shuffle_u32_channel(d0),
            _shuffle_u32_channel(d1),
            _shuffle_u32_channel(d2),
            _shuffle_u32_channel(d3),
            _shuffle_u32_channel(vol),
        )
    )


def decode_ohlcv_v2(payload: bytes) -> np.ndarray:
    """Decode `encode_ohlcv_v2` payload back into an (N, 5) Float32 OHLCV matrix."""
    if len(payload) < 16:
        raise ValueError("OHLCV v2 payload too short for header.")
    magic, version, total_bars, num_symbols = struct.unpack_from("<4sIII", payload, 0)
    if magic != OHLCV_V2_MAGIC or version != OHLCV_V2_VERSION:
        raise ValueError(f"Unsupported OHLCV v2 header: magic={magic!r} version={version}")
    counts_end = 16 + num_symbols * 4
    expected_len = counts_end + total_bars * 20
    if len(payload) != expected_len:
        raise ValueError(
            f"OHLCV v2 byte length mismatch: got {len(payload)}, expected {expected_len}"
        )
    if total_bars == 0:
        return np.empty((0, 5), dtype="<f4")

    view = memoryview(payload)
    counts = np.frombuffer(view[16:counts_end], dtype="<u4")
    if int(counts.sum()) != total_bars:
        raise ValueError("OHLCV v2 symbol bar counts do not sum to total_bars.")

    ch_bytes = total_bars * 4
    d0 = _unshuffle_u32_channel(view[counts_end : counts_end + ch_bytes], total_bars, "<i4")
    d1 = _unshuffle_u32_channel(
        view[counts_end + ch_bytes : counts_end + 2 * ch_bytes], total_bars, "<i4"
    )
    d2 = _unshuffle_u32_channel(
        view[counts_end + 2 * ch_bytes : counts_end + 3 * ch_bytes], total_bars, "<i4"
    )
    d3 = _unshuffle_u32_channel(
        view[counts_end + 3 * ch_bytes : counts_end + 4 * ch_bytes], total_bars, "<i4"
    )
    vol = _unshuffle_u32_channel(
        view[counts_end + 4 * ch_bytes : counts_end + 5 * ch_bytes], total_bars, "<f4"
    )

    out = np.empty((total_bars, 5), dtype="<f4")
    pos = 0
    for cnt_u32 in counts:
        cnt = int(cnt_u32)
        if cnt == 0:
            continue
        prev_c = 0
        for k in range(cnt):
            idx = pos + k
            o_int = int(d0[idx]) if k == 0 else prev_c + int(d0[idx])
            c_int = o_int + int(d3[idx])
            hi_oc = o_int if o_int >= c_int else c_int
            lo_oc = o_int if o_int <= c_int else c_int
            h_int = hi_oc + int(d1[idx])
            l_int = lo_oc - int(d2[idx])
            prev_c = c_int
            out[idx, 0] = o_int / 100.0
            out[idx, 1] = h_int / 100.0
            out[idx, 2] = l_int / 100.0
            out[idx, 3] = c_int / 100.0
        pos += cnt
    out[:, 4] = vol
    return out


def _write_bytes_atomic(path: Path, payload: bytes) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(f"{path.name}.tmp")
    tmp.write_bytes(payload)
    os.replace(tmp, path)


def _export_timeframe(
    store: MarketDataStore,
    timeframe: str,
    max_bars: int,
    out_dir: Path,
    factor_keys: list[str],
    extract_base_features: Any,
    retain_artifacts: bool = False,
) -> dict[str, Any]:
    tf_upper = timeframe.upper()
    tf_lower = tf_upper.lower()
    bin_name = f"ohlcv_{tf_lower}.bin"
    bin_gz_name = f"{bin_name}.gz"
    bin_v2_gz_name = f"ohlcv_{tf_lower}_v2.bin.gz"
    json_name = f"tf_{tf_lower}.json"

    all_dfs = store.get_all_ohlcv(timeframe=tf_upper, bars=max_bars, min_bars=2)
    ordered_symbols = [
        info.symbol for info in store.get_universe() if info.symbol in all_dfs
    ]
    for sym in all_dfs:
        if sym not in ordered_symbols:
            ordered_symbols.append(sym)

    # First pass: collect formatted timestamps across all symbols to build shared table
    formatted_times_by_sym: dict[str, list[str | int]] = {}
    unique_times: set[str | int] = set()
    for sym in ordered_symbols:
        df = all_dfs[sym]
        times_list = [format_candle_time(ts, tf_upper) for ts in df["timestamp"]]
        formatted_times_by_sym[sym] = times_list
        unique_times.update(times_list)

    sorted_times: list[str | int] = sorted(unique_times)
    time_to_idx: dict[str | int, int] = {t: i for i, t in enumerate(sorted_times)}

    # Second pass: pack Float32 OHLCV chunks, v2 delta-paise chunks, and compute ChartBaseFeatures
    bin_chunks: list[np.ndarray] = []
    v2_chunks: list[np.ndarray] = []
    symbol_entries: list[dict[str, Any]] = []
    bases_by_sym: dict[str, Any] = {}
    offset = 0

    for sym in ordered_symbols:
        df = all_dfs[sym]
        if len(df) < 2:
            continue
        try:
            feats = extract_base_features(df, symbol=sym, timeframe=tf_upper)
        except ValueError as exc:
            logger.debug("Skipping %s (%s) feature extraction: %s", sym, tf_upper, exc)
            continue

        if retain_artifacts:
            bases_by_sym[sym] = feats

        ohlcv_f64 = df[OHLCV_COLUMNS[1:]].to_numpy(dtype=np.float64, copy=False)
        ohlcv_mat = np.ascontiguousarray(ohlcv_f64, dtype="<f4")
        count = int(ohlcv_mat.shape[0])

        time_indices = [time_to_idx[t] for t in formatted_times_by_sym[sym]]
        time_runs = encode_time_runs(time_indices)

        bin_chunks.append(ohlcv_mat)
        v2_chunks.append(ohlcv_f64)
        symbol_entries.append(
            {
                "symbol": sym,
                "offset": offset,
                "count": count,
                "time_runs": time_runs,
                "window_end": feats.window_end,
                "last_close": _round_float(feats.last_close, 2),
                "prev_close": _round_float(feats.prev_close, 2),
                "change_pct": _round_float(feats.change_pct, 2),
                "high_52w": _round_float(feats.high_52w, 2),
                "low_52w": _round_float(feats.low_52w, 2),
                "near_52w_high_pct": _round_float(feats.near_52w_high_pct, 2),
                "has_volume": bool(feats.has_volume),
                "atr": _round_float(feats.atr, 2),
                "atr_pct": _round_float(feats.atr_pct, 5),
                "traj": _round_array(feats.traj_vector, 4),
                "morph": _round_array(feats.morph_vector, 4),
                "regime": _round_array(feats.regime_vector, 4),
                "factors": [
                    _round_float(feats.factor_scores.get(k, 0.0), 4) for k in factor_keys
                ],
                "tags": [
                    _round_float(feats.candle_tags.get(k, 0.0), 4) for k in CANDLE_TAG_KEYS
                ],
            }
        )
        offset += count

    if bin_chunks:
        packed = np.ascontiguousarray(np.vstack(bin_chunks), dtype="<f4")
        bin_bytes = packed.tobytes(order="C")
    else:
        bin_bytes = b""

    bin_gz_bytes = gzip.compress(bin_bytes, compresslevel=9, mtime=0)
    bin_v2_bytes = encode_ohlcv_v2(v2_chunks)
    bin_v2_gz_bytes = gzip.compress(bin_v2_bytes, compresslevel=9, mtime=0)

    tf_payload: dict[str, Any] = {
        "version": SCHEMA_VERSION,
        "timeframe": tf_upper,
        "binary_file": bin_name,
        "binary_v2_file": bin_v2_gz_name,
        "ohlcv_encoding": OHLCV_V2_ENCODING,
        "stride": 5,
        "fields": OHLCV_COLUMNS[1:],
        "total_bars": offset,
        "factor_keys": factor_keys,
        "tag_keys": CANDLE_TAG_KEYS,
        "vector_dims": {
            "traj": len(symbol_entries[0]["traj"]) if symbol_entries else 51,
            "morph": len(symbol_entries[0]["morph"]) if symbol_entries else 33,
            "regime": len(symbol_entries[0]["regime"]) if symbol_entries else 12,
        },
        "base_weights": BASE_VECTOR_WEIGHTS,
        "times": sorted_times,
        "symbols": symbol_entries,
    }
    json_bytes = json.dumps(tf_payload, separators=(",", ":"), ensure_ascii=False).encode("utf-8")

    bin_path = out_dir / bin_name
    bin_gz_path = out_dir / bin_gz_name
    bin_v2_gz_path = out_dir / bin_v2_gz_name
    json_path = out_dir / json_name
    _write_bytes_atomic(bin_path, bin_bytes)
    _write_bytes_atomic(bin_gz_path, bin_gz_bytes)
    _write_bytes_atomic(bin_v2_gz_path, bin_v2_gz_bytes)
    _write_bytes_atomic(json_path, json_bytes)

    result: dict[str, Any] = {
        "timeframe": tf_upper,
        "symbols_exported": len(symbol_entries),
        "total_bars": offset,
        "unique_times": len(sorted_times),
        "files": {
            json_name: {
                "raw_bytes": len(json_bytes),
                "gzip_bytes": len(gzip.compress(json_bytes, compresslevel=6)),
            },
            bin_name: {
                "raw_bytes": len(bin_bytes),
                "gzip_bytes": len(bin_gz_bytes),
            },
            bin_gz_name: {
                "raw_bytes": len(bin_gz_bytes),
                "gzip_bytes": len(bin_gz_bytes),
            },
            bin_v2_gz_name: {
                "raw_bytes": len(bin_v2_gz_bytes),
                "gzip_bytes": len(bin_v2_gz_bytes),
            },
        },
    }
    if retain_artifacts:
        result["_artifacts"] = {
            "ordered_symbols": ordered_symbols,
            "all_dfs": all_dfs,
            "bases_by_sym": bases_by_sym,
            "formatted_times_by_sym": formatted_times_by_sym,
        }
    return result


def _normalize_rows(mat: np.ndarray) -> np.ndarray:
    norms = np.linalg.norm(mat, axis=1, keepdims=True)
    return np.divide(mat, norms, out=np.zeros_like(mat), where=norms > 1e-8)


def _df_to_compact_candles(
    df: pd.DataFrame,
    timeframe: str,
    tail_bars: int,
    formatted_times: list[str | int] | None = None,
) -> list[dict[str, Any]]:
    if df.empty:
        return []
    total = len(df)
    start = max(0, total - tail_bars) if tail_bars > 0 else 0
    sub = df.iloc[start:]
    if formatted_times is not None and len(formatted_times) == total:
        times = formatted_times[start:]
    else:
        times = [format_candle_time(ts, timeframe) for ts in sub["timestamp"]]

    opens = sub["open"].to_numpy(dtype=float)
    highs = sub["high"].to_numpy(dtype=float)
    lows = sub["low"].to_numpy(dtype=float)
    closes = sub["close"].to_numpy(dtype=float)
    volumes = sub["volume"].to_numpy(dtype=float)

    return [
        {
            "time": times[i],
            "open": _round_float(opens[i], 2),
            "high": _round_float(highs[i], 2),
            "low": _round_float(lows[i], 2),
            "close": _round_float(closes[i], 2),
            "volume": _round_float(volumes[i], 2),
        }
        for i in range(len(sub))
    ]


def _compute_bootstrap_chart_stats(df: pd.DataFrame) -> dict[str, float]:
    if df.empty:
        return {
            "last_close": 0.0,
            "prev_close": 0.0,
            "change": 0.0,
            "change_pct": 0.0,
            "high_52w": 0.0,
            "low_52w": 0.0,
            "near_52w_high_pct": 0.0,
            "volume": 0.0,
            "avg_volume_20": 0.0,
            "rel_volume": 1.0,
        }

    closes = df["close"].to_numpy(dtype=float)
    last_close = _round_float(closes[-1], 2)
    prev_close = _round_float(closes[-2], 2) if len(closes) >= 2 else last_close
    change = _round_float(last_close - prev_close, 2)
    change_pct = _round_float((change / prev_close) * 100.0, 2) if prev_close > 0 else 0.0

    metrics_52w = high_52w_metrics(df, window=252)
    high_52w = _round_float(metrics_52w["high_52w"].iloc[-1], 2, default=last_close)
    low_52w = _round_float(metrics_52w["low_52w"].iloc[-1], 2, default=last_close)
    near_52w_high_pct = (
        _round_float(((last_close / high_52w) - 1.0) * 100.0, 2) if high_52w > 0 else 0.0
    )

    vol_data = volume_metrics(df, ma_period=20)
    last_vol = _round_float(vol_data["volume"].iloc[-1], 2)
    avg_vol = _round_float(vol_data["volume_ma"].iloc[-1], 2)
    rel_vol = _round_float(vol_data["rel_volume"].iloc[-1], 2)

    return {
        "last_close": last_close,
        "prev_close": prev_close,
        "change": change,
        "change_pct": change_pct,
        "high_52w": high_52w,
        "low_52w": low_52w,
        "near_52w_high_pct": near_52w_high_pct,
        "volume": last_vol,
        "avg_volume_20": avg_vol,
        "rel_volume": rel_vol,
    }


def _build_index_strip(universe_infos: list[SymbolInfo]) -> list[dict[str, Any]]:
    info_by_symbol = {info.symbol: info for info in universe_infos}
    selected: list[SymbolInfo] = []
    seen: set[str] = set()

    for sym in INDEX_STRIP_SYMBOLS:
        info = info_by_symbol.get(sym)
        if info is not None and sym not in seen:
            selected.append(info)
            seen.add(sym)

    for info in universe_infos:
        if info.symbol not in seen and (
            info.asset_type == "index" or info.symbol == "GOLDBEES"
        ):
            selected.append(info)
            seen.add(info.symbol)

    return [
        {
            "symbol": info.symbol,
            "name": info.name,
            "sector": info.sector,
            "industry": info.industry,
            "asset_type": info.asset_type,
            "last_close": _round_float(
                info.last_close if info.last_close is not None else 0.0, 2
            ),
            "change_pct": _round_float(
                info.change_pct if info.change_pct is not None else 0.0, 2
            ),
            "near_52w_high_pct": _round_float(
                info.near_52w_high_pct if info.near_52w_high_pct is not None else 0.0, 2
            ),
        }
        for info in selected
    ]


def _build_1d_feature_index(
    universe_infos: list[SymbolInfo],
    artifacts_1d: dict[str, Any],
    engine: dict[str, Any],
) -> tuple[Any, Any] | tuple[None, None]:
    """Build a shared 1D TimeframeFeatureIndex and PrebuiltFeatureCache for bootstrap exports."""
    info_by_symbol = {info.symbol: info for info in universe_infos}
    ordered_symbols: list[str] = artifacts_1d["ordered_symbols"]
    all_dfs: dict[str, pd.DataFrame] = artifacts_1d["all_dfs"]
    bases_by_sym: dict[str, Any] = artifacts_1d["bases_by_sym"]

    factor_keys: list[str] = engine["factor_keys"]
    TimeframeFeatureIndex = engine["TimeframeFeatureIndex"]
    UniverseEntry = engine["UniverseEntry"]
    UniverseFeatureCache = engine["UniverseFeatureCache"]

    idx_symbols: list[str] = []
    idx_meta: list[Any] = []
    idx_bases: list[Any] = []
    for sym in ordered_symbols:
        df = all_dfs.get(sym)
        base = bases_by_sym.get(sym)
        if df is None or base is None or len(df) < 5:
            continue
        info = info_by_symbol.get(sym)
        idx_symbols.append(sym)
        idx_meta.append(
            UniverseEntry(
                symbol=sym,
                name=info.name if info else sym,
                sector=info.sector if info else "Other",
                industry=info.industry if info else "Other",
                asset_type=info.asset_type if info else "stock",
                df=df,
            )
        )
        idx_bases.append(base)

    if not idx_symbols:
        return None, None

    traj_mat = np.vstack([b.traj_vector for b in idx_bases])
    morph_mat = np.vstack([b.morph_vector for b in idx_bases])
    regime_mat = np.vstack([b.regime_vector for b in idx_bases])
    base_mat = np.vstack([b.base_vector for b in idx_bases])
    factor_mat = np.asarray(
        [[b.factor_scores[k] for k in factor_keys] for b in idx_bases],
        dtype=np.float64,
    )
    closes = np.asarray([b.last_close for b in idx_bases], dtype=np.float64)

    tf_index = TimeframeFeatureIndex(
        timeframe=BOOTSTRAP_TIMEFRAME,
        symbols=idx_symbols,
        symbol_to_idx={s: i for i, s in enumerate(idx_symbols)},
        meta=idx_meta,
        bases=idx_bases,
        traj_unit=_normalize_rows(traj_mat),
        morph_unit=_normalize_rows(morph_mat),
        regime_unit=_normalize_rows(regime_mat),
        regime_raw=regime_mat,
        base_unit=_normalize_rows(base_mat),
        factor_matrix=factor_mat,
        last_closes=closes,
    )

    class _PrebuiltFeatureCache(UniverseFeatureCache):
        def __init__(self, prebuilt: Any) -> None:
            super().__init__()
            self._prebuilt = {prebuilt.timeframe: prebuilt}

        def get_timeframe_index(self, timeframe: str) -> Any:
            return self._prebuilt.get(timeframe)

    return tf_index, _PrebuiltFeatureCache(tf_index)


def _build_bootstrap_payload(
    *,
    generated_at: str,
    health_payload: dict[str, Any],
    universe_infos: list[SymbolInfo],
    artifacts_1d: dict[str, Any],
    engine: dict[str, Any],
    prebuilt_index: tuple[Any, Any] | None = None,
    financials_last_sync: str | None = None,
) -> dict[str, Any]:
    info_by_symbol = {info.symbol: info for info in universe_infos}
    index_strip = _build_index_strip(universe_infos)

    all_dfs: dict[str, pd.DataFrame] = artifacts_1d["all_dfs"]
    bases_by_sym: dict[str, Any] = artifacts_1d["bases_by_sym"]
    formatted_times_by_sym: dict[str, list[str | int]] = artifacts_1d[
        "formatted_times_by_sym"
    ]

    default_chart: dict[str, Any] | None = None
    default_similar: dict[str, Any] | None = None

    query_df = all_dfs.get(BOOTSTRAP_SYMBOL)
    query_base = bases_by_sym.get(BOOTSTRAP_SYMBOL)
    if query_df is not None and not query_df.empty and query_base is not None:
        q_info = info_by_symbol.get(BOOTSTRAP_SYMBOL)
        default_chart = {
            "symbol": q_info.symbol if q_info else BOOTSTRAP_SYMBOL,
            "name": q_info.name if q_info else BOOTSTRAP_SYMBOL,
            "sector": q_info.sector if q_info else "Benchmark Index",
            "industry": q_info.industry if q_info else "Benchmark Index",
            "asset_type": q_info.asset_type if q_info else "index",
            "timeframe": BOOTSTRAP_TIMEFRAME,
            "window_end": str(query_base.window_end),
            "candles": _df_to_compact_candles(
                query_df,
                timeframe=BOOTSTRAP_TIMEFRAME,
                tail_bars=BOOTSTRAP_CHART_BARS,
                formatted_times=formatted_times_by_sym.get(BOOTSTRAP_SYMBOL),
            ),
            "active_indicators": [],
            "indicators": [],
            "stats": _compute_bootstrap_chart_stats(query_df),
            "current_feedback": None,
        }

        if len(query_df) >= 5:
            tf_index, prebuilt_cache = (
                prebuilt_index
                if prebuilt_index is not None
                else _build_1d_feature_index(universe_infos, artifacts_1d, engine)
            )
            if (
                tf_index is not None
                and prebuilt_cache is not None
                and BOOTSTRAP_SYMBOL in tf_index.symbol_to_idx
            ):
                find_similar = engine["find_similar"]
                sim_res = find_similar(
                    query_symbol=BOOTSTRAP_SYMBOL,
                    timeframe=BOOTSTRAP_TIMEFRAME,
                    active_indicators=[],
                    limit=BOOTSTRAP_SIMILAR_LIMIT,
                    cache=prebuilt_cache,
                )

                matches: list[dict[str, Any]] = []
                for raw in sim_res["matches"]:
                    cand_sym = str(raw["symbol"])
                    cand_df = all_dfs.get(cand_sym)
                    mini_candles = (
                        _df_to_compact_candles(
                            cand_df,
                            timeframe=BOOTSTRAP_TIMEFRAME,
                            tail_bars=BOOTSTRAP_MINI_BARS,
                            formatted_times=formatted_times_by_sym.get(cand_sym),
                        )
                        if cand_df is not None and not cand_df.empty
                        else []
                    )
                    ind_score = raw.get("indicator_score")
                    matches.append(
                        {
                            "symbol": cand_sym,
                            "name": str(raw["name"]),
                            "sector": str(raw["sector"]),
                            "asset_type": str(raw["asset_type"]),
                            "timeframe": BOOTSTRAP_TIMEFRAME,
                            "window_end": str(raw["window_end"]),
                            "similarity_score": _round_float(raw["similarity_score"], 1),
                            "candle_score": _round_float(raw["candle_score"], 1),
                            "indicator_score": (
                                _round_float(ind_score, 1)
                                if ind_score is not None
                                else None
                            ),
                            "is_fallback": bool(raw.get("is_fallback", False)),
                            "fallback_reason": raw.get("fallback_reason"),
                            "reasons": [str(r) for r in raw.get("reasons", [])],
                            "last_close": _round_float(raw["last_close"], 2),
                            "change_pct": _round_float(raw["change_pct"], 2),
                            "near_52w_high_pct": _round_float(
                                raw["near_52w_high_pct"], 2
                            ),
                            "mini_candles": mini_candles,
                            "mini_indicators": [],
                            "current_feedback": None,
                        }
                    )

                default_similar = {
                    "query_symbol": str(sim_res["query_symbol"]),
                    "query_timeframe": BOOTSTRAP_TIMEFRAME,
                    "query_window_end": str(sim_res["query_window_end"]),
                    "candle_weight": _round_float(sim_res["candle_weight"], 4),
                    "indicator_weight": _round_float(sim_res["indicator_weight"], 4),
                    "active_indicator_labels": [
                        str(lbl) for lbl in sim_res.get("active_indicator_labels", [])
                    ],
                    "matches": matches,
                    "compute_ms": _round_float(sim_res.get("compute_ms", 0.0), 2),
                }

    return {
        "version": SCHEMA_VERSION,
        "generated_at": generated_at,
        "bhavcopy_last_sync": health_payload.get("bhavcopy_last_sync"),
        "financials_last_sync": financials_last_sync,
        "health": health_payload,
        "index_strip": index_strip,
        "default_chart": default_chart,
        "default_similar": default_similar,
    }


def _build_feed_bootstrap_payload(
    *,
    generated_at: str,
    health_payload: dict[str, Any],
    universe_infos: list[SymbolInfo],
    artifacts_1d: dict[str, Any],
    engine: dict[str, Any],
    prebuilt_index: tuple[Any, Any] | None = None,
    financials_last_sync: str | None = None,
) -> dict[str, Any]:
    """Precompute cold-start top-24 1D Feed payload for instant `/#feed/1D` first paint."""
    index_strip = _build_index_strip(universe_infos)
    all_dfs: dict[str, pd.DataFrame] = artifacts_1d["all_dfs"]
    formatted_times_by_sym: dict[str, list[str | int]] = artifacts_1d[
        "formatted_times_by_sym"
    ]

    tf_index, prebuilt_cache = (
        prebuilt_index
        if prebuilt_index is not None
        else _build_1d_feature_index(universe_infos, artifacts_1d, engine)
    )

    if tf_index is not None and prebuilt_cache is not None:
        recommend_for_you = engine["recommend_for_you"]
        raw_feed = recommend_for_you(
            feedback_snapshots=[],
            timeframe=BOOTSTRAP_TIMEFRAME,
            limit=FEED_BOOTSTRAP_LIMIT,
            mode="all",
            offset=0,
            cache=prebuilt_cache,
        )
        items: list[dict[str, Any]] = []
        for raw in raw_feed.get("items", []):
            cand_sym = str(raw["symbol"])
            cand_df = all_dfs.get(cand_sym)
            mini_candles = (
                _df_to_compact_candles(
                    cand_df,
                    timeframe=BOOTSTRAP_TIMEFRAME,
                    tail_bars=FEED_BOOTSTRAP_MINI_BARS,
                    formatted_times=formatted_times_by_sym.get(cand_sym),
                )
                if cand_df is not None and not cand_df.empty
                else []
            )
            raw_factors = raw.get("factor_scores") or {}
            items.append(
                {
                    "symbol": cand_sym,
                    "name": str(raw["name"]),
                    "sector": str(raw["sector"]),
                    "asset_type": str(raw["asset_type"]),
                    "timeframe": BOOTSTRAP_TIMEFRAME,
                    "window_end": str(raw["window_end"]),
                    "affinity_score": _round_float(raw["affinity_score"], 1),
                    "recommendation_type": str(raw["recommendation_type"]),
                    "cluster_id": raw.get("cluster_id"),
                    "cluster_label": raw.get("cluster_label"),
                    "probe_hypothesis": raw.get("probe_hypothesis"),
                    "explanation": str(raw["explanation"]),
                    "reasons": [str(r) for r in raw.get("reasons", [])],
                    "factor_scores": {
                        str(k): _round_float(v, 4) for k, v in raw_factors.items()
                    },
                    "last_close": _round_float(raw["last_close"], 4),
                    "change_pct": _round_float(raw["change_pct"], 3),
                    "near_52w_high_pct": _round_float(raw["near_52w_high_pct"], 3),
                    "mini_candles": mini_candles,
                    "mini_indicators": [],
                    "current_feedback": None,
                }
            )
        feed_payload: dict[str, Any] = {
            "timeframe": BOOTSTRAP_TIMEFRAME,
            "mode": "all",
            "items": items,
            "total_eligible": int(raw_feed.get("total_eligible", len(items))),
            "offset": 0,
            "has_more": bool(raw_feed.get("has_more", False)),
            "taste_profile": raw_feed["taste_profile"],
            "compute_ms": _round_float(raw_feed.get("compute_ms", 0.0), 2),
        }
    else:
        get_taste_profile = engine["get_taste_profile"]
        feed_payload = {
            "timeframe": BOOTSTRAP_TIMEFRAME,
            "mode": "all",
            "items": [],
            "total_eligible": 0,
            "offset": 0,
            "has_more": False,
            "taste_profile": get_taste_profile([]),
            "compute_ms": 0.0,
        }

    return {
        "version": SCHEMA_VERSION,
        "generated_at": generated_at,
        "bhavcopy_last_sync": health_payload.get("bhavcopy_last_sync"),
        "financials_last_sync": financials_last_sync,
        "financials_shards": True,
        "health": health_payload,
        "index_strip": index_strip,
        "feed": feed_payload,
    }


def _build_fundamentals_payload(
    store: MarketDataStore,
    *,
    generated_at: str,
) -> dict[str, Any]:
    records = store.get_all_fundamentals(apply_daily_price_scale=True)
    return {
        "version": FUNDAMENTALS_SCHEMA_VERSION,
        "generated_at": generated_at,
        "fundamentals_last_sync": store.get_fundamentals_last_sync(),
        "count": len(records),
        "items": {sym: rec.to_public_dict() for sym, rec in records.items()},
    }


def _build_financials_payload(
    store: MarketDataStore,
    *,
    generated_at: str,
) -> dict[str, Any]:
    statements = (
        store.get_all_financial_statements()
        if hasattr(store, "get_all_financial_statements")
        else {}
    )
    last_sync = (
        store.get_financials_last_sync()
        if hasattr(store, "get_financials_last_sync")
        else None
    )
    return {
        "version": FINANCIALS_SCHEMA_VERSION,
        "generated_at": generated_at,
        "financials_last_sync": last_sync,
        "count": len(statements),
        "items": statements,
    }


def _encode_enum(value: Any, table: tuple[str, ...]) -> int | str:
    s = str(value) if value is not None else table[0]
    try:
        return table.index(s)
    except ValueError:
        return s


def _decode_enum(code: Any, table: tuple[str, ...]) -> str:
    if isinstance(code, int) and 0 <= code < len(table):
        return table[code]
    if isinstance(code, str) and code:
        return code
    return table[0]


def _intern_str(val: str, tbl: list[str], mapping: dict[str, int]) -> int:
    idx = mapping.get(val)
    if idx is None:
        idx = len(tbl)
        tbl.append(val)
        mapping[val] = idx
    return idx


def _build_single_financials_shard(
    shard_id: str,
    entries: list[tuple[str, dict[str, Any]]],
    *,
    generated_at: str,
    last_sync: str | None,
) -> dict[str, Any]:
    """Encode a single bucket of financial statements into compact dictionary-encoded format."""
    keys_tbl: list[str] = []
    key_to_idx: dict[str, int] = {}
    labels_tbl: list[str] = []
    label_to_idx: dict[str, int] = {}
    years_tbl: list[str] = []
    year_to_idx: dict[str, int] = {}
    units_tbl: list[str] = []
    unit_to_idx: dict[str, int] = {}

    def _encode_table(tbl_obj: Any) -> list[Any] | None:
        if not isinstance(tbl_obj, dict):
            return None
        t_basis = _encode_enum(tbl_obj.get("basis", "consolidated"), _FIN_BASIS_LIST)
        t_unit = _intern_str(str(tbl_obj.get("unit") or "₹ Cr"), units_tbl, unit_to_idx)
        y_indices = [
            _intern_str(str(yr), years_tbl, year_to_idx)
            for yr in (tbl_obj.get("years") or [])
        ]
        rows_out: list[list[Any]] = []
        for row in tbl_obj.get("rows") or []:
            if not isinstance(row, dict):
                continue
            k_idx = _intern_str(str(row.get("key") or ""), keys_tbl, key_to_idx)
            l_idx = _intern_str(str(row.get("label") or ""), labels_tbl, label_to_idx)
            fmt_code = _encode_enum(row.get("format", "cr"), _FIN_FORMAT_LIST)
            emph_code = _encode_enum(row.get("emphasis", "normal"), _FIN_EMPHASIS_LIST)
            vals = [
                None if (v is None or (isinstance(v, float) and not np.isfinite(v))) else v
                for v in (row.get("values") or [])
            ]
            rows_out.append([k_idx, l_idx, fmt_code, emph_code, vals])
        return [t_basis, t_unit, y_indices, rows_out]

    compact_items: dict[str, dict[str, Any]] = {}
    for sym, rec in entries:
        item_out: dict[str, Any] = {
            "b": _encode_enum(rec.get("basis", "consolidated"), _FIN_BASIS_LIST),
            "u": _intern_str(str(rec.get("unit") or "₹ Cr"), units_tbl, unit_to_idx),
            "s": _encode_enum(rec.get("source", "none"), _FIN_SOURCE_LIST),
            "t": rec.get("updated_at"),
        }
        pl = _encode_table(rec.get("profit_loss"))
        bs = _encode_table(rec.get("balance_sheet"))
        cf = _encode_table(rec.get("cash_flow"))
        if pl is not None:
            item_out["pl"] = pl
        if bs is not None:
            item_out["bs"] = bs
        if cf is not None:
            item_out["cf"] = cf
        compact_items[sym] = item_out

    return {
        "v": FINANCIALS_SHARD_VERSION,
        "shard": shard_id,
        "generated_at": generated_at,
        "financials_last_sync": last_sync,
        "k": keys_tbl,
        "l": labels_tbl,
        "y": years_tbl,
        "u": units_tbl,
        "items": compact_items,
    }


def _build_financials_shards(
    statements: dict[str, dict[str, Any]],
    *,
    generated_at: str,
    last_sync: str | None,
) -> dict[str, dict[str, Any]]:
    """Partition financial statements into 16 compact dictionary-encoded shards ('0'..'f')."""
    buckets: dict[str, list[tuple[str, dict[str, Any]]]] = {
        f"{i:x}": [] for i in range(FINANCIALS_SHARD_COUNT)
    }
    for sym in sorted(statements):
        rec = statements[sym]
        if not isinstance(rec, dict):
            continue
        buckets[financials_shard_id(sym)].append((sym, rec))

    return {
        shard_id: _build_single_financials_shard(
            shard_id,
            entries,
            generated_at=generated_at,
            last_sync=last_sync,
        )
        for shard_id, entries in buckets.items()
    }


def decode_financials_shard(payload: dict[str, Any]) -> dict[str, dict[str, Any]]:
    """Expand a compact v2 financials shard back into canonical FinancialStatementsRecord dicts."""
    keys_tbl: list[str] = payload.get("k") or []
    labels_tbl: list[str] = payload.get("l") or []
    years_tbl: list[str] = payload.get("y") or []
    units_tbl: list[str] = payload.get("u") or ["₹ Cr"]

    def _decode_table(raw_tbl: Any) -> dict[str, Any] | None:
        if not isinstance(raw_tbl, list) or len(raw_tbl) < 4:
            return None
        t_basis = _decode_enum(raw_tbl[0], _FIN_BASIS_LIST)
        u_idx = raw_tbl[1]
        t_unit = (
            units_tbl[u_idx]
            if isinstance(u_idx, int) and 0 <= u_idx < len(units_tbl)
            else str(u_idx or "₹ Cr")
        )
        years = [years_tbl[i] for i in raw_tbl[2]]
        rows: list[dict[str, Any]] = []
        for r in raw_tbl[3]:
            rows.append(
                {
                    "key": keys_tbl[r[0]],
                    "label": labels_tbl[r[1]],
                    "format": _decode_enum(r[2], _FIN_FORMAT_LIST),
                    "emphasis": _decode_enum(r[3], _FIN_EMPHASIS_LIST),
                    "values": list(r[4]),
                }
            )
        return {
            "basis": t_basis,
            "unit": t_unit,
            "years": years,
            "rows": rows,
        }

    out: dict[str, dict[str, Any]] = {}
    for sym, rec in (payload.get("items") or {}).items():
        u_idx = rec.get("u", 0)
        unit = (
            units_tbl[u_idx]
            if isinstance(u_idx, int) and 0 <= u_idx < len(units_tbl)
            else str(u_idx or "₹ Cr")
        )
        out[sym] = {
            "symbol": sym,
            "basis": _decode_enum(rec.get("b", 0), _FIN_BASIS_LIST),
            "unit": unit,
            "profit_loss": _decode_table(rec.get("pl")),
            "balance_sheet": _decode_table(rec.get("bs")),
            "cash_flow": _decode_table(rec.get("cf")),
            "source": _decode_enum(rec.get("s", 2), _FIN_SOURCE_LIST),
            "updated_at": rec.get("t"),
        }
    return out


def _parse_cli_target_date(raw_date: date | str | None) -> date | None:
    """Parse an optional YYYY-MM-DD target date (empty strings count as omitted)."""
    if raw_date is None:
        return None
    if isinstance(raw_date, datetime):
        return raw_date.date()
    if isinstance(raw_date, date):
        return raw_date

    cleaned = raw_date.strip()
    if not cleaned:
        return None
    if len(cleaned) != 10:
        raise ValueError(f"Invalid --target-date {raw_date!r}; expected YYYY-MM-DD.")
    try:
        return datetime.strptime(cleaned, "%Y-%m-%d").date()
    except ValueError as exc:
        raise ValueError(f"Invalid --target-date {raw_date!r}; expected valid YYYY-MM-DD.") from exc


def export_static_bundle(
    out_dir: Path | str,
    db_dir: Path | str | None = None,
    refresh_bhavcopy: bool = False,
    refresh_hourly: bool = False,
    summary_json: Path | str | None = None,
    bars_1d: int = DEFAULT_BAR_LIMITS["1D"],
    bars_1w: int = DEFAULT_BAR_LIMITS["1W"],
    bars_1h: int = DEFAULT_BAR_LIMITS["1H"],
    target_date: date | str | None = None,
    force_bhavcopy: bool = False,
    wait_bhavcopy_seconds: int = 0,
    poll_interval_seconds: int = 45,
    allow_yfinance_fallback: bool = True,
    skip_hourly_during_market: bool = False,
    skip_export_if_unchanged: bool = False,
    refresh_fundamentals: bool = False,
) -> dict[str, Any]:
    """Export static market data and precomputed features into `out_dir`."""
    t0 = time.perf_counter()
    resolved_target_date = _parse_cli_target_date(target_date)
    if wait_bhavcopy_seconds < 0:
        raise ValueError(f"wait_bhavcopy_seconds must be >= 0 (got {wait_bhavcopy_seconds}).")
    if poll_interval_seconds < 1:
        raise ValueError(f"poll_interval_seconds must be >= 1 (got {poll_interval_seconds}).")

    target_out = Path(out_dir)
    store = MarketDataStore(db_dir=db_dir if db_dir is not None else DEFAULT_DB_DIR)
    bhavcopy_summary: dict[str, Any] | None = None
    hourly_summary: dict[str, Any] | None = None
    fundamentals_summary: dict[str, Any] | None = None

    if refresh_bhavcopy:
        try:
            bhavcopy_summary = sync_latest_bhavcopy(
                store=store,
                target_date=resolved_target_date,
                max_lookback_days=14,
                force=force_bhavcopy,
                allow_yfinance_fallback=allow_yfinance_fallback,
                wait_seconds=wait_bhavcopy_seconds,
                poll_interval_seconds=poll_interval_seconds,
            )
            if bhavcopy_summary.get("status") == "error":
                logger.warning(
                    "Bhavcopy refresh did not update data (continuing with existing DB): %s",
                    bhavcopy_summary.get("message"),
                )
            else:
                logger.info("Bhavcopy refresh: %s", bhavcopy_summary.get("message"))
        except (OSError, RuntimeError, ValueError, KeyError, TimeoutError) as exc:
            logger.warning(
                "Bhavcopy refresh failed (continuing with existing DB): %s", exc
            )
            bhavcopy_summary = {
                "status": "skipped_on_error",
                "source": "none",
                "already_up_to_date": False,
                "updated_symbols": 0,
                "rows_upserted": 0,
                "latest_date": store.get_health_summary().get("latest_date"),
                "official_bhavcopy_latest_date": store.get_meta(OFFICIAL_BHAVCOPY_META_KEY),
                "message": str(exc),
            }

    if refresh_hourly:
        try:
            hourly_summary = sync_recent_hourly(
                store=store,
                period="5d",
                skip_during_market_hours=skip_hourly_during_market,
            )
            logger.info("Hourly refresh: %s", hourly_summary.get("message"))
        except (OSError, RuntimeError, ValueError, KeyError, TimeoutError) as exc:
            logger.warning("Hourly refresh failed (continuing with existing 1H cache): %s", exc)
            hourly_summary = {
                "status": "skipped_on_error",
                "updated_symbols": 0,
                "new_bars": 0,
                "message": str(exc),
            }

    if refresh_fundamentals:
        try:
            fundamentals_summary = sync_fundamentals(store=store)
            logger.info(
                "Fundamentals refresh: status=%s updated=%d",
                fundamentals_summary.get("status"),
                int(fundamentals_summary.get("updated_symbols", 0)),
            )
        except (OSError, RuntimeError, ValueError, KeyError, TimeoutError) as exc:
            logger.warning(
                "Fundamentals refresh failed (continuing with existing DB): %s", exc
            )
            fundamentals_summary = {
                "status": "skipped_on_error",
                "updated_symbols": 0,
                "fundamentals_last_sync": store.get_fundamentals_last_sync(),
                "message": str(exc),
            }

    bhavcopy_ca = list((bhavcopy_summary or {}).get("corporate_actions_applied") or [])
    hourly_ca = list((hourly_summary or {}).get("corporate_actions_applied") or [])
    combined_ca: list[dict[str, Any]] = []
    seen_ca_keys: set[tuple[str, str]] = set()
    for rec in (*bhavcopy_ca, *hourly_ca):
        key = (str(rec.get("symbol", "")), str(rec.get("ex_date", "")))
        if key not in seen_ca_keys:
            seen_ca_keys.add(key)
            combined_ca.append(rec)

    adjusted_symbols_count = max(
        int((bhavcopy_summary or {}).get("adjusted_symbols", 0)),
        int((hourly_summary or {}).get("adjusted_symbols", 0)),
        len({str(r.get("symbol", "")) for r in combined_ca if r.get("symbol")}),
    )

    bhavcopy_updated = (
        int((bhavcopy_summary or {}).get("rows_upserted", 0)) > 0
        or int((bhavcopy_summary or {}).get("updated_symbols", 0)) > 0
        or int((bhavcopy_summary or {}).get("adjusted_symbols", 0)) > 0
    )
    hourly_updated = (
        int((hourly_summary or {}).get("new_bars", 0)) > 0
        or int((hourly_summary or {}).get("updated_symbols", 0)) > 0
        or int((hourly_summary or {}).get("adjusted_symbols", 0)) > 0
    )
    fundamentals_updated = (
        int((fundamentals_summary or {}).get("updated_symbols", 0)) > 0
        or int((fundamentals_summary or {}).get("statements_updated_count", 0)) > 0
    )
    db_updated = bhavcopy_updated or hourly_updated or fundamentals_updated or adjusted_symbols_count > 0

    health_raw = store.get_health_summary()
    official_bhavcopy_latest = store.get_meta(OFFICIAL_BHAVCOPY_META_KEY)

    if skip_export_if_unchanged and not db_updated:
        elapsed = round(time.perf_counter() - t0, 2)
        summary: dict[str, Any] = {
            "out_dir": str(target_out),
            "elapsed_seconds": elapsed,
            "db_updated": False,
            "export_skipped": True,
            "latest_date": health_raw["latest_date"],
            "official_bhavcopy_latest_date": official_bhavcopy_latest,
            "updated_symbols": int((bhavcopy_summary or {}).get("updated_symbols", 0)),
            "adjusted_symbols": adjusted_symbols_count,
            "corporate_actions_applied": combined_ca,
            "already_up_to_date": bool((bhavcopy_summary or {}).get("already_up_to_date", False)),
            "bhavcopy": bhavcopy_summary,
            "hourly": hourly_summary,
            "fundamentals": fundamentals_summary,
            "timeframes": {},
            "files": {},
            "bootstrap_bytes": 0,
            "bootstrap_gzip_bytes": 0,
            "feed_bootstrap_bytes": 0,
            "feed_bootstrap_gzip_bytes": 0,
            "fundamentals_bytes": 0,
            "fundamentals_gzip_bytes": 0,
            "financials_bytes": 0,
            "financials_gzip_bytes": 0,
            "financials_shards_bytes": 0,
            "financials_shards_gzip_bytes": 0,
            "total_raw_bytes": 0,
            "total_gzip_bytes": 0,
            "total_raw_mb": 0.0,
            "total_gzip_mb": 0.0,
        }
        if summary_json is not None:
            summary_path = Path(summary_json)
            summary_bytes = json.dumps(summary, indent=2, ensure_ascii=False).encode("utf-8")
            _write_bytes_atomic(summary_path, summary_bytes)
        return summary

    target_out.mkdir(parents=True, exist_ok=True)
    engine = _import_engine_components()
    factor_keys: list[str] = engine["factor_keys"]
    factor_labels: dict[str, str] = engine["factor_labels"]
    extract_base_features = engine["extract_base_features"]
    generated_at = datetime.now(UTC).isoformat()
    financials_last_sync = (
        store.get_financials_last_sync()
        if hasattr(store, "get_financials_last_sync")
        else None
    )

    health_payload: dict[str, Any] = {
        "status": health_raw["status"],
        "universe_size": health_raw["universe_size"],
        "stocks_loaded": health_raw["stocks_loaded"],
        "indices_loaded": health_raw["indices_loaded"],
        "latest_date": health_raw["latest_date"],
        "timeframes_available": health_raw["timeframes_available"],
        "bhavcopy_last_sync": health_raw["bhavcopy_last_sync"],
        "cache_ready": True,
        "static_mode": True,
    }

    universe_infos = store.get_universe()
    universe_payload = [
        {
            "symbol": info.symbol,
            "name": info.name,
            "sector": info.sector,
            "industry": info.industry,
            "asset_type": info.asset_type,
            "last_close": info.last_close,
            "prev_close": info.prev_close,
            "change_pct": info.change_pct,
            "high_52w": info.high_52w,
            "low_52w": info.low_52w,
            "near_52w_high_pct": info.near_52w_high_pct,
        }
        for info in universe_infos
    ]

    meta_payload: dict[str, Any] = {
        "version": SCHEMA_VERSION,
        "generated_at": generated_at,
        "bhavcopy_last_sync": health_payload["bhavcopy_last_sync"],
        "financials_last_sync": financials_last_sync,
        "financials_shards": True,
        "health": health_payload,
        "index_strip_symbols": list(INDEX_STRIP_SYMBOLS),
        "factor_keys": factor_keys,
        "factor_labels": factor_labels,
        "sectors": store.get_sectors(),
        "universe": universe_payload,
    }
    meta_bytes = json.dumps(meta_payload, separators=(",", ":"), ensure_ascii=False).encode("utf-8")
    _write_bytes_atomic(target_out / "meta.json", meta_bytes)

    file_stats: dict[str, dict[str, int]] = {
        "meta.json": {
            "raw_bytes": len(meta_bytes),
            "gzip_bytes": len(gzip.compress(meta_bytes, compresslevel=6)),
        }
    }

    tf_summaries: dict[str, Any] = {}
    artifacts_1d: dict[str, Any] | None = None
    for tf, limit in (("1D", bars_1d), ("1W", bars_1w), ("1H", bars_1h)):
        tf_res = _export_timeframe(
            store=store,
            timeframe=tf,
            max_bars=limit,
            out_dir=target_out,
            factor_keys=factor_keys,
            extract_base_features=extract_base_features,
            retain_artifacts=(tf == BOOTSTRAP_TIMEFRAME),
        )
        if tf == BOOTSTRAP_TIMEFRAME:
            artifacts_1d = tf_res.pop("_artifacts", None)
        tf_summaries[tf] = {
            "symbols_exported": tf_res["symbols_exported"],
            "total_bars": tf_res["total_bars"],
            "unique_times": tf_res["unique_times"],
        }
        file_stats.update(tf_res["files"])

    resolved_artifacts_1d = artifacts_1d or {
        "ordered_symbols": [],
        "all_dfs": {},
        "bases_by_sym": {},
        "formatted_times_by_sym": {},
    }
    prebuilt_1d_index = _build_1d_feature_index(
        universe_infos=universe_infos,
        artifacts_1d=resolved_artifacts_1d,
        engine=engine,
    )

    bootstrap_payload = _build_bootstrap_payload(
        generated_at=generated_at,
        health_payload=health_payload,
        universe_infos=universe_infos,
        artifacts_1d=resolved_artifacts_1d,
        engine=engine,
        prebuilt_index=prebuilt_1d_index,
        financials_last_sync=financials_last_sync,
    )
    bootstrap_bytes = json.dumps(
        bootstrap_payload,
        separators=(",", ":"),
        ensure_ascii=False,
        allow_nan=False,
    ).encode("utf-8")
    bootstrap_gzip_bytes = len(gzip.compress(bootstrap_bytes, compresslevel=6))
    _write_bytes_atomic(target_out / "bootstrap.json", bootstrap_bytes)
    file_stats["bootstrap.json"] = {
        "raw_bytes": len(bootstrap_bytes),
        "gzip_bytes": bootstrap_gzip_bytes,
    }

    feed_bootstrap_payload = _build_feed_bootstrap_payload(
        generated_at=generated_at,
        health_payload=health_payload,
        universe_infos=universe_infos,
        artifacts_1d=resolved_artifacts_1d,
        engine=engine,
        prebuilt_index=prebuilt_1d_index,
        financials_last_sync=financials_last_sync,
    )
    feed_bootstrap_bytes = json.dumps(
        feed_bootstrap_payload,
        separators=(",", ":"),
        ensure_ascii=False,
        allow_nan=False,
    ).encode("utf-8")
    feed_bootstrap_gzip_bytes = len(gzip.compress(feed_bootstrap_bytes, compresslevel=6))
    _write_bytes_atomic(target_out / "feed_bootstrap.json", feed_bootstrap_bytes)
    file_stats["feed_bootstrap.json"] = {
        "raw_bytes": len(feed_bootstrap_bytes),
        "gzip_bytes": feed_bootstrap_gzip_bytes,
    }

    fundamentals_payload = _build_fundamentals_payload(store, generated_at=generated_at)
    fundamentals_bytes = json.dumps(
        fundamentals_payload,
        separators=(",", ":"),
        ensure_ascii=False,
        allow_nan=False,
    ).encode("utf-8")
    fundamentals_gzip_bytes = len(gzip.compress(fundamentals_bytes, compresslevel=6))
    _write_bytes_atomic(target_out / "fundamentals.json", fundamentals_bytes)
    file_stats["fundamentals.json"] = {
        "raw_bytes": len(fundamentals_bytes),
        "gzip_bytes": fundamentals_gzip_bytes,
    }

    financials_payload = _build_financials_payload(store, generated_at=generated_at)
    financials_bytes = json.dumps(
        financials_payload,
        separators=(",", ":"),
        ensure_ascii=False,
        allow_nan=False,
    ).encode("utf-8")
    financials_gzip_bytes = len(gzip.compress(financials_bytes, compresslevel=6))
    _write_bytes_atomic(target_out / "financials.json", financials_bytes)
    file_stats["financials.json"] = {
        "raw_bytes": len(financials_bytes),
        "gzip_bytes": financials_gzip_bytes,
    }

    financials_shards = _build_financials_shards(
        financials_payload["items"],
        generated_at=generated_at,
        last_sync=financials_payload.get("financials_last_sync"),
    )
    financials_shards_bytes = 0
    financials_shards_gzip_bytes = 0
    for shard_id, shard_payload in financials_shards.items():
        shard_bytes = json.dumps(
            shard_payload,
            separators=(",", ":"),
            ensure_ascii=False,
            allow_nan=False,
        ).encode("utf-8")
        shard_gzip_bytes = len(gzip.compress(shard_bytes, compresslevel=6))
        rel_name = f"financials/b_{shard_id}.json"
        _write_bytes_atomic(target_out / rel_name, shard_bytes)
        file_stats[rel_name] = {
            "raw_bytes": len(shard_bytes),
            "gzip_bytes": shard_gzip_bytes,
        }
        financials_shards_bytes += len(shard_bytes)
        financials_shards_gzip_bytes += shard_gzip_bytes

    total_raw = sum(v["raw_bytes"] for v in file_stats.values())
    total_gzip = sum(
        v["gzip_bytes"] for name, v in file_stats.items() if not name.endswith(".gz")
    )
    elapsed = round(time.perf_counter() - t0, 2)

    summary = {
        "out_dir": str(target_out),
        "elapsed_seconds": elapsed,
        "db_updated": db_updated,
        "export_skipped": False,
        "latest_date": health_payload["latest_date"],
        "official_bhavcopy_latest_date": official_bhavcopy_latest,
        "updated_symbols": int((bhavcopy_summary or {}).get("updated_symbols", 0)),
        "adjusted_symbols": adjusted_symbols_count,
        "corporate_actions_applied": combined_ca,
        "already_up_to_date": bool((bhavcopy_summary or {}).get("already_up_to_date", False)),
        "bhavcopy": bhavcopy_summary,
        "hourly": hourly_summary,
        "fundamentals": fundamentals_summary,
        "timeframes": tf_summaries,
        "files": file_stats,
        "bootstrap_bytes": len(bootstrap_bytes),
        "bootstrap_gzip_bytes": bootstrap_gzip_bytes,
        "feed_bootstrap_bytes": len(feed_bootstrap_bytes),
        "feed_bootstrap_gzip_bytes": feed_bootstrap_gzip_bytes,
        "fundamentals_bytes": len(fundamentals_bytes),
        "fundamentals_gzip_bytes": fundamentals_gzip_bytes,
        "financials_bytes": len(financials_bytes),
        "financials_gzip_bytes": financials_gzip_bytes,
        "financials_shards_bytes": financials_shards_bytes,
        "financials_shards_gzip_bytes": financials_shards_gzip_bytes,
        "total_raw_bytes": total_raw,
        "total_gzip_bytes": total_gzip,
        "total_raw_mb": round(total_raw / (1024 * 1024), 3),
        "total_gzip_mb": round(total_gzip / (1024 * 1024), 3),
    }

    if summary_json is not None:
        summary_path = Path(summary_json)
        summary_bytes = json.dumps(summary, indent=2, ensure_ascii=False).encode("utf-8")
        _write_bytes_atomic(summary_path, summary_bytes)

    return summary


def main(argv: list[str] | None = None) -> None:
    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s [%(levelname)s] %(name)s: %(message)s",
    )
    parser = argparse.ArgumentParser(
        description="Export static JSON + binary Float32 bundles for GitHub Pages."
    )
    parser.add_argument(
        "--out",
        default="frontend/public/static-data",
        help="Output directory for generated static bundles.",
    )
    parser.add_argument(
        "--db-dir",
        default=None,
        help="Optional custom market DB directory (defaults to backend/db).",
    )
    parser.add_argument(
        "--refresh-bhavcopy",
        action="store_true",
        help="Attempt NSE Bhavcopy refresh before exporting (warns without failing if blocked).",
    )
    parser.add_argument(
        "--refresh-hourly",
        action="store_true",
        help="Attempt recent 1H bar refresh before exporting (non-fatal on rate limits).",
    )
    parser.add_argument(
        "--refresh-fundamentals",
        action="store_true",
        help=(
            "Attempt Yahoo Finance fundamentals refresh before exporting "
            "(disabled by default during weekday Bhavcopy runs)."
        ),
    )
    parser.add_argument(
        "--target-date",
        default=None,
        help=(
            "Optional YYYY-MM-DD date override for Bhavcopy sync "
            "(bypasses holiday and weekend checks for backfills or special sessions)."
        ),
    )
    parser.add_argument(
        "--force-bhavcopy",
        action="store_true",
        help="Force Bhavcopy re-sync even if the database appears up to date.",
    )
    parser.add_argument(
        "--wait-bhavcopy-seconds",
        type=int,
        default=0,
        help="Maximum seconds to poll NSE Bhavcopy when HTTP 404/403 occurs (default: 0).",
    )
    parser.add_argument(
        "--poll-interval-seconds",
        type=int,
        default=45,
        help="Base poll interval in seconds for Bhavcopy polling with jitter (default: 45).",
    )
    parser.add_argument(
        "--no-yfinance-fallback",
        action="store_true",
        help="Disable yfinance equity fallback when official NSE Bhavcopy is unavailable.",
    )
    parser.add_argument(
        "--skip-hourly-during-market",
        action="store_true",
        help="Skip 1H yfinance refresh during live NSE market hours (09:15-15:35 IST).",
    )
    parser.add_argument(
        "--skip-export-if-unchanged",
        action="store_true",
        help=(
            "Skip writing static bundles if neither Bhavcopy nor hourly sync updated "
            "backend/db (still writes --summary-json with db_updated=false)."
        ),
    )
    parser.add_argument(
        "--summary-json",
        default=None,
        help="Optional path to write a structured JSON export and sync summary.",
    )
    parser.add_argument("--bars-1d", type=int, default=DEFAULT_BAR_LIMITS["1D"])
    parser.add_argument("--bars-1w", type=int, default=DEFAULT_BAR_LIMITS["1W"])
    parser.add_argument("--bars-1h", type=int, default=DEFAULT_BAR_LIMITS["1H"])
    args = parser.parse_args(argv)

    summary = export_static_bundle(
        out_dir=args.out,
        db_dir=args.db_dir,
        refresh_bhavcopy=args.refresh_bhavcopy,
        refresh_hourly=args.refresh_hourly,
        summary_json=args.summary_json,
        bars_1d=args.bars_1d,
        bars_1w=args.bars_1w,
        bars_1h=args.bars_1h,
        target_date=args.target_date,
        force_bhavcopy=args.force_bhavcopy,
        wait_bhavcopy_seconds=args.wait_bhavcopy_seconds,
        poll_interval_seconds=args.poll_interval_seconds,
        allow_yfinance_fallback=not args.no_yfinance_fallback,
        skip_hourly_during_market=args.skip_hourly_during_market,
        skip_export_if_unchanged=args.skip_export_if_unchanged,
        refresh_fundamentals=args.refresh_fundamentals,
    )
    if summary.get("export_skipped"):
        logger.info(
            "Skipped static bundle export in %.2fs (no DB updates; latest_date=%s).",
            summary["elapsed_seconds"],
            summary["latest_date"],
        )
        return

    logger.info(
        "Exported static bundles to %s in %.2fs | raw=%.3f MB | gzip=%.3f MB",
        summary["out_dir"],
        summary["elapsed_seconds"],
        summary["total_raw_mb"],
        summary["total_gzip_mb"],
    )
    for fname, sizes in summary["files"].items():
        logger.info(
            "  %-18s raw=%7.1f KB  gzip=%7.1f KB",
            fname,
            sizes["raw_bytes"] / 1024.0,
            sizes["gzip_bytes"] / 1024.0,
        )


if __name__ == "__main__":
    main()
