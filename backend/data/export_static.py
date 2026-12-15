"""Export compact static JSON + binary Float32 bundles for GitHub Pages deployment."""

from __future__ import annotations

import argparse
import gzip
import json
import logging
import os
import sys
import time
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import numpy as np

from .bhavcopy import sync_latest_bhavcopy, sync_recent_hourly
from .storage import (
    DEFAULT_DB_DIR,
    INDEX_STRIP_SYMBOLS,
    OHLCV_COLUMNS,
    MarketDataStore,
    format_candle_time,
)

logger = logging.getLogger(__name__)

SCHEMA_VERSION = 1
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


def _import_feature_extractor() -> tuple[list[str], dict[str, str], Any]:
    """Import FACTOR_KEYS, FACTOR_LABELS, and extract_base_features from backend.engine."""
    try:
        from backend.engine.features import (
            FACTOR_KEYS,
            FACTOR_LABELS,
            extract_base_features,
        )
    except ModuleNotFoundError:
        repo_root = str(Path(__file__).resolve().parents[2])
        if repo_root not in sys.path:
            sys.path.insert(0, repo_root)
        from backend.engine.features import (
            FACTOR_KEYS,
            FACTOR_LABELS,
            extract_base_features,
        )
    return list(FACTOR_KEYS), dict(FACTOR_LABELS), extract_base_features


def _round_float(val: float, ndigits: int = 4) -> float:
    f = float(val)
    if not np.isfinite(f):
        return 0.0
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
) -> dict[str, Any]:
    tf_upper = timeframe.upper()
    tf_lower = tf_upper.lower()
    bin_name = f"ohlcv_{tf_lower}.bin"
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

    # Second pass: pack Float32 OHLCV chunks and compute ChartBaseFeatures
    bin_chunks: list[np.ndarray] = []
    symbol_entries: list[dict[str, Any]] = []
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

        ohlcv_mat = df[OHLCV_COLUMNS[1:]].to_numpy(dtype="<f4", copy=True)
        ohlcv_mat = np.ascontiguousarray(ohlcv_mat, dtype="<f4")
        count = int(ohlcv_mat.shape[0])

        time_indices = [time_to_idx[t] for t in formatted_times_by_sym[sym]]
        time_runs = encode_time_runs(time_indices)

        bin_chunks.append(ohlcv_mat)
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

    tf_payload: dict[str, Any] = {
        "version": SCHEMA_VERSION,
        "timeframe": tf_upper,
        "binary_file": bin_name,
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
    json_path = out_dir / json_name
    _write_bytes_atomic(bin_path, bin_bytes)
    _write_bytes_atomic(json_path, json_bytes)

    return {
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
                "gzip_bytes": len(gzip.compress(bin_bytes, compresslevel=6)),
            },
        },
    }


def export_static_bundle(
    out_dir: Path | str,
    db_dir: Path | str | None = None,
    refresh_bhavcopy: bool = False,
    refresh_hourly: bool = False,
    summary_json: Path | str | None = None,
    bars_1d: int = DEFAULT_BAR_LIMITS["1D"],
    bars_1w: int = DEFAULT_BAR_LIMITS["1W"],
    bars_1h: int = DEFAULT_BAR_LIMITS["1H"],
) -> dict[str, Any]:
    """Export static market data and precomputed features into `out_dir`."""
    t0 = time.perf_counter()
    target_out = Path(out_dir)
    target_out.mkdir(parents=True, exist_ok=True)

    store = MarketDataStore(db_dir=db_dir if db_dir is not None else DEFAULT_DB_DIR)
    bhavcopy_summary: dict[str, Any] | None = None
    hourly_summary: dict[str, Any] | None = None

    if refresh_bhavcopy:
        try:
            bhavcopy_summary = sync_latest_bhavcopy(store=store, max_lookback_days=14)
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
                "message": str(exc),
            }

    if refresh_hourly:
        try:
            hourly_summary = sync_recent_hourly(store=store, period="5d")
            logger.info("Hourly refresh: %s", hourly_summary.get("message"))
        except (OSError, RuntimeError, ValueError, KeyError, TimeoutError) as exc:
            logger.warning("Hourly refresh failed (continuing with existing 1H cache): %s", exc)
            hourly_summary = {
                "status": "skipped_on_error",
                "updated_symbols": 0,
                "new_bars": 0,
                "message": str(exc),
            }

    factor_keys, factor_labels, extract_base_features = _import_feature_extractor()

    health_raw = store.get_health_summary()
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
        for info in store.get_universe()
    ]

    meta_payload: dict[str, Any] = {
        "version": SCHEMA_VERSION,
        "generated_at": datetime.now(UTC).isoformat(),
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
    for tf, limit in (("1D", bars_1d), ("1W", bars_1w), ("1H", bars_1h)):
        tf_res = _export_timeframe(
            store=store,
            timeframe=tf,
            max_bars=limit,
            out_dir=target_out,
            factor_keys=factor_keys,
            extract_base_features=extract_base_features,
        )
        tf_summaries[tf] = {
            "symbols_exported": tf_res["symbols_exported"],
            "total_bars": tf_res["total_bars"],
            "unique_times": tf_res["unique_times"],
        }
        file_stats.update(tf_res["files"])

    total_raw = sum(v["raw_bytes"] for v in file_stats.values())
    total_gzip = sum(v["gzip_bytes"] for v in file_stats.values())
    elapsed = round(time.perf_counter() - t0, 2)

    summary: dict[str, Any] = {
        "out_dir": str(target_out),
        "elapsed_seconds": elapsed,
        "latest_date": health_payload["latest_date"],
        "updated_symbols": int((bhavcopy_summary or {}).get("updated_symbols", 0)),
        "already_up_to_date": bool((bhavcopy_summary or {}).get("already_up_to_date", False)),
        "bhavcopy": bhavcopy_summary,
        "hourly": hourly_summary,
        "timeframes": tf_summaries,
        "files": file_stats,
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


def main() -> None:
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
        "--summary-json",
        default=None,
        help="Optional path to write a structured JSON export and sync summary.",
    )
    parser.add_argument("--bars-1d", type=int, default=DEFAULT_BAR_LIMITS["1D"])
    parser.add_argument("--bars-1w", type=int, default=DEFAULT_BAR_LIMITS["1W"])
    parser.add_argument("--bars-1h", type=int, default=DEFAULT_BAR_LIMITS["1H"])
    args = parser.parse_args()

    summary = export_static_bundle(
        out_dir=args.out,
        db_dir=args.db_dir,
        refresh_bhavcopy=args.refresh_bhavcopy,
        refresh_hourly=args.refresh_hourly,
        summary_json=args.summary_json,
        bars_1d=args.bars_1d,
        bars_1w=args.bars_1w,
        bars_1h=args.bars_1h,
    )
    logger.info(
        "Exported static bundles to %s in %.2fs | raw=%.3f MB | gzip=%.3f MB",
        summary["out_dir"],
        summary["elapsed_seconds"],
        summary["total_raw_mb"],
        summary["total_gzip_mb"],
    )
    for fname, sizes in summary["files"].items():
        logger.info(
            "  %-16s raw=%7.1f KB  gzip=%7.1f KB",
            fname,
            sizes["raw_bytes"] / 1024.0,
            sizes["gzip_bytes"] / 1024.0,
        )


if __name__ == "__main__":
    main()
