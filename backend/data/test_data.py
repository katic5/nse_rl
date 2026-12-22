"""Unit and data-quality tests for backend/data (storage, indicators, bhavcopy, fundamentals)."""

from __future__ import annotations

import gzip
import io
import json
import time
import zipfile
from datetime import UTC, date, datetime, timedelta
from pathlib import Path
from unittest.mock import MagicMock, patch
from zoneinfo import ZoneInfo

import numpy as np
import pandas as pd
import pytest

from . import bhavcopy as bhavcopy_mod
from . import export_static as export_static_mod
from . import fundamentals as fundamentals_mod
from .bhavcopy import (
    IST,
    OFFICIAL_BHAVCOPY_META_KEY,
    FetchResponse,
    NSEBhavcopyFetcher,
    build_archive_urls,
    build_legacy_url,
    build_udiff_fallback_url,
    build_udiff_url,
    is_eod_finalized_ist,
    is_market_hours_ist,
    list_missing_weekdays,
    parse_bhavcopy_bytes,
    sync_latest_bhavcopy,
    sync_recent_hourly,
    today_ist,
    validate_bhavcopy_zip_bytes,
)
from .export_static import (
    CANDLE_TAG_KEYS,
    decode_time_runs,
    encode_time_runs,
    export_static_bundle,
)
from .fundamentals import (
    DEFAULT_SUMMARY_MAX_CHARS,
    FUNDAMENTALS_SCHEMA_VERSION,
    MAX_CONSECUTIVE_FAILURES,
    FundamentalRecord,
    apply_price_adjustment,
    classify_instrument_type,
    normalize_yfinance_fundamentals,
    sync_fundamentals,
    trim_business_summary,
    validate_website_url,
)
from .indicators import (
    atr,
    bollinger_bands,
    compute_indicator,
    compute_indicators_payload,
    compute_indicators_series,
    ema,
    high_52w_metrics,
    macd,
    rsi,
    sma,
    volume_metrics,
)
from .storage import (
    BENCHMARK_FALLBACK_INDICES,
    DEFAULT_SYMBOL,
    INDEX_STRIP_SYMBOLS,
    INDEX_SYMBOLS,
    OHLCV_COLUMNS,
    MarketDataStore,
    df_to_candle_bars,
    format_candle_time,
    get_store,
    normalize_symbol,
    resample_weekly,
)


def _make_synthetic_ohlcv(n: int = 300, start: str = "2024-01-01", seed: int = 42) -> pd.DataFrame:
    rng = np.random.default_rng(seed)
    dates = pd.bdate_range(start=start, periods=n)
    returns = rng.normal(0.0005, 0.015, size=n)
    close = 100.0 * np.exp(np.cumsum(returns))
    open_p = close * (1.0 + rng.normal(0.0, 0.004, size=n))
    high = np.maximum(open_p, close) * (1.0 + np.abs(rng.normal(0.005, 0.004, size=n)))
    low = np.minimum(open_p, close) * (1.0 - np.abs(rng.normal(0.005, 0.004, size=n)))
    volume = rng.integers(100_000, 2_000_000, size=n).astype(float)
    return pd.DataFrame(
        {
            "timestamp": dates,
            "open": open_p,
            "high": high,
            "low": low,
            "close": close,
            "volume": volume,
        }
    )


class TestIndicators:
    def test_sma_and_ema_accuracy(self) -> None:
        s = pd.Series([10.0, 20.0, 30.0, 40.0, 50.0])
        ma3 = sma(s, period=3)
        assert pd.isna(ma3.iloc[0])
        assert pd.isna(ma3.iloc[1])
        assert ma3.iloc[2] == pytest.approx(20.0)
        assert ma3.iloc[3] == pytest.approx(30.0)
        assert ma3.iloc[4] == pytest.approx(40.0)

        e3 = ema(s, period=3)
        assert pd.isna(e3.iloc[1])
        assert e3.iloc[4] > ma3.iloc[4] - 5.0

    def test_rsi_bounds_and_extremes(self) -> None:
        up = pd.Series(np.linspace(100.0, 200.0, 40))
        down = pd.Series(np.linspace(200.0, 100.0, 40))
        flat = pd.Series([100.0] * 40)

        assert rsi(up, 14).iloc[-1] == pytest.approx(100.0)
        assert rsi(down, 14).iloc[-1] == pytest.approx(0.0)
        assert rsi(flat, 14).iloc[-1] == pytest.approx(50.0)

        df = _make_synthetic_ohlcv(120)
        r = rsi(df["close"], 14).dropna()
        assert len(r) > 80
        assert (r >= 0.0).all()
        assert (r <= 100.0).all()

    def test_macd_bollinger_atr_volume_and_52w(self) -> None:
        df = _make_synthetic_ohlcv(300)

        m = macd(df["close"], fast=12, slow=26, signal=9)
        assert set(m.keys()) == {"macd", "signal", "histogram"}
        valid_idx = m["histogram"].dropna().index
        assert np.allclose(
            m["macd"].loc[valid_idx] - m["signal"].loc[valid_idx],
            m["histogram"].loc[valid_idx],
        )

        bb = bollinger_bands(df["close"], period=20, std_dev=2.0)
        assert set(bb.keys()) == {"upper", "middle", "lower", "pct_b", "bandwidth"}
        v_idx = bb["upper"].dropna().index
        assert (bb["upper"].loc[v_idx] >= bb["middle"].loc[v_idx]).all()
        assert (bb["middle"].loc[v_idx] >= bb["lower"].loc[v_idx]).all()

        a = atr(df, period=14).dropna()
        assert len(a) > 250
        assert (a > 0).all()

        vm = volume_metrics(df, ma_period=20)
        assert set(vm.keys()) == {"volume", "volume_ma", "rel_volume"}
        assert vm["rel_volume"].iloc[-1] > 0

        w52 = high_52w_metrics(df, window=252)
        assert (w52["pct_from_52w_high"].dropna() <= 1e-9).all()
        assert (w52["pct_from_52w_low"].dropna() >= -1e-9).all()

    def test_compute_indicators_dispatch_and_tail_warmup(self) -> None:
        df = _make_synthetic_ohlcv(300)
        specs = [
            {"id": "ma_200", "type": "ma", "params": {"period": 200}},
            {"id": "ema_20", "type": "ema", "params": {"period": 20}},
            {"id": "rsi_14", "type": "rsi", "params": {"period": 14}},
            {"id": "macd_std", "type": "macd", "params": {"fast": 12, "slow": 26, "signal": 9}},
            {"id": "bb_20", "type": "bb", "params": {"period": 20, "std": 2}},
            {"id": "vol_20", "type": "volume", "params": {"period": 20}},
            {"id": "hidden", "type": "sma", "params": {"period": 50}, "visible": False},
        ]
        series_map = compute_indicators_series(df, specs)
        assert "ma_200" in series_map
        assert "hidden" not in series_map
        assert "value" in compute_indicator(df, "sma", {"period": 20})

        payload = compute_indicators_payload(df, specs, tail_bars=60)
        assert len(payload) == 6
        ma200_item = next(p for p in payload if p["id"] == "ma_200")
        assert len(ma200_item["series"]["value"]) == 60
        # Full-history warmup ensures zero NaNs on the 60-bar displayed tail
        assert all(v is not None for v in ma200_item["series"]["value"])


class TestBhavcopyParser:
    def test_udiff_zip_parsing_prefers_eq_series(self) -> None:
        csv_text = (
            "TradDt,BizDt,Sgmt,Src,FinInstrmTp,FinInstrmId,ISIN,TckrSymb,SctySrs,"
            "OpnPric,HghPric,LwPric,ClsPric,TtlTradgVol\n"
            "2026-12-11,2026-12-11,CM,NSE,STK,1,INE002A01018,RELIANCE,EQ,1400.0,1425.5,1395.0,1420.0,9500000\n"
            "2026-12-11,2026-12-11,CM,NSE,STK,2,INE002A01018,RELIANCE,BE,1390.0,1400.0,1380.0,1395.0,1000\n"
            "2026-12-11,2026-12-11,CM,NSE,STK,3,INE467B01029,TCS,EQ,4100.0,4150.0,4080.0,4140.0,2100000\n"
            "2026-12-11,2026-12-11,CM,NSE,DEB,4,INE999999999,BONDX,N1,1000.0,1005.0,995.0,1002.0,500\n"
        )
        buf = io.BytesIO()
        with zipfile.ZipFile(buf, "w", compression=zipfile.ZIP_DEFLATED) as zf:
            zf.writestr("BhavCopy_NSE_CM_0_0_0_20261211_F_0000.csv", csv_text)

        parsed = parse_bhavcopy_bytes(buf.getvalue(), symbols_filter={"RELIANCE", "TCS"})
        assert len(parsed) == 2
        rel = parsed[parsed["symbol"] == "RELIANCE"].iloc[0]
        assert rel["close"] == pytest.approx(1420.0)
        assert rel["volume"] == pytest.approx(9_500_000.0)
        assert pd.Timestamp(rel["timestamp"]).strftime("%Y-%m-%d") == "2026-12-11"

    def test_legacy_csv_parsing_and_url_builders(self) -> None:
        csv_bytes = (
            b"SYMBOL,SERIES,OPEN,HIGH,LOW,CLOSE,LAST,PREVCLOSE,TOTTRDQTY,TOTTRDVAL,TIMESTAMP\n"
            b"INFY,EQ,1800,1850,1790,1840,1840,1810,5000000,9000000000,11-DEC-2026\n"
        )
        parsed = parse_bhavcopy_bytes(csv_bytes)
        assert len(parsed) == 1
        assert parsed.iloc[0]["symbol"] == "INFY"
        assert parsed.iloc[0]["close"] == pytest.approx(1840.0)

        d = date(2026, 12, 11)
        assert "20261211" in build_udiff_url(d)
        assert "cm11DEC2026bhav.csv.zip" in build_legacy_url(d)


class TestStorageUnit:
    def test_symbol_normalization_and_weekly_resampling(self) -> None:
        assert normalize_symbol("nifty50") == "NIFTY 50"
        assert normalize_symbol("^NSEI") == "NIFTY 50"
        assert normalize_symbol("reliance.ns") == "RELIANCE"
        assert normalize_symbol("nifty smallcap 50") == "NIFTY SMLCAP 50"
        assert normalize_symbol("^NSMIDCP") == "NIFTY NEXT 50"
        assert normalize_symbol("^CNXIT") == "NIFTY IT"
        assert normalize_symbol("^CNXAUTO") == "NIFTY AUTO"
        assert normalize_symbol("^CNXREALTY") == "NIFTY REALTY"
        assert normalize_symbol("^CNXPHARMA") == "NIFTY PHARMA"
        assert normalize_symbol("^CNXMETAL") == "NIFTY METAL"
        assert normalize_symbol("goldbees.ns") == "GOLDBEES"

        # 10 business days = 2 full Mon-Fri weeks
        dates = pd.bdate_range("2026-01-05", periods=10)  # 2026-01-05 is Monday
        df_1d = pd.DataFrame(
            {
                "timestamp": dates,
                "open": [100 + i for i in range(10)],
                "high": [105 + i for i in range(10)],
                "low": [95 + i for i in range(10)],
                "close": [102 + i for i in range(10)],
                "volume": [1000.0] * 10,
            }
        )
        df_1w = resample_weekly(df_1d)
        assert len(df_1w) == 2
        assert df_1w.iloc[0]["open"] == pytest.approx(100.0)
        assert df_1w.iloc[0]["high"] == pytest.approx(109.0)
        assert df_1w.iloc[0]["low"] == pytest.approx(95.0)
        assert df_1w.iloc[0]["close"] == pytest.approx(106.0)
        assert df_1w.iloc[0]["volume"] == pytest.approx(5000.0)
        assert pd.Timestamp(df_1w.iloc[0]["timestamp"]).weekday() == 0

    def test_isolated_store_roundtrip_and_upsert(self, tmp_path: Path) -> None:
        store = MarketDataStore(db_dir=tmp_path)
        store.save_universe_symbols(
            [
                {
                    "symbol": "NIFTY 50",
                    "name": "Nifty 50",
                    "sector": "Benchmark Index",
                    "industry": "Benchmark Index",
                    "asset_type": "index",
                    "yf_ticker": "^NSEI",
                },
                {
                    "symbol": "TESTCO",
                    "name": "Test Co Ltd.",
                    "sector": "Information Technology",
                    "industry": "Information Technology",
                    "asset_type": "stock",
                    "yf_ticker": "TESTCO.NS",
                },
            ]
        )
        df = _make_synthetic_ohlcv(100, start="2025-01-01")
        store.save_daily_dataset({"NIFTY 50": df, "TESTCO": df})

        reloaded = MarketDataStore(db_dir=tmp_path)
        assert len(reloaded.get_universe()) == 2
        got = reloaded.get_ohlcv("TESTCO", timeframe="1D", bars=30)
        assert len(got) == 30
        assert list(got.columns) == OHLCV_COLUMNS

        # Upsert one newer bar
        new_bar = pd.DataFrame(
            [
                {
                    "symbol": "TESTCO",
                    "timestamp": pd.Timestamp("2026-12-14"),
                    "open": 250.0,
                    "high": 260.0,
                    "low": 248.0,
                    "close": 258.0,
                    "volume": 500_000.0,
                }
            ]
        )
        up = reloaded.upsert_daily_bars(new_bar, source="bhavcopy")
        assert up["symbols_updated"] == 1
        assert reloaded.get_ohlcv("TESTCO", "1D", bars=1).iloc[0]["close"] == pytest.approx(258.0)

        # Format check for 1D vs 1H timestamps
        ts_1h = pd.Timestamp("2026-12-14 09:15:00")
        epoch = format_candle_time(ts_1h, "1H")
        assert isinstance(epoch, int)
        assert pd.to_datetime(epoch, unit="s") == ts_1h
        assert format_candle_time(ts_1h, "1D") == "2026-12-14"
        bars = df_to_candle_bars(got.tail(3), "1D")
        assert len(bars) == 3
        assert isinstance(bars[0]["time"], str)

        # Verify end_time slicing and graceful empty return for uncached 1H when fetch disabled
        mid_date = pd.Timestamp(df["timestamp"].iloc[49]).strftime("%Y-%m-%d")
        sliced = reloaded.get_ohlcv("TESTCO", "1D", bars=20, end_time=mid_date)
        assert len(sliced) == 20
        assert pd.Timestamp(sliced["timestamp"].iloc[-1]).strftime("%Y-%m-%d") == mid_date

        missing_1h = reloaded.get_ohlcv("TESTCO", "1H", fetch_if_missing=False)
        assert missing_1h.empty
        assert list(missing_1h.columns) == OHLCV_COLUMNS


class TestPopulatedDatabaseQuality:
    """Data-quality checks against the real populated backend/db/ dataset."""

    def test_universe_size_sectors_and_indices(self) -> None:
        t0 = time.perf_counter()
        store = MarketDataStore()
        load_ms = (time.perf_counter() - t0) * 1000.0
        assert load_ms < 1000.0, f"Store startup took too long: {load_ms:.1f}ms"

        health = store.get_health_summary()
        assert health["status"] == "ok"
        assert health["universe_size"] == 512
        assert health["stocks_loaded"] >= 500, f"Expected 500+ stocks/ETFs, got {health['stocks_loaded']}"
        assert len(INDEX_STRIP_SYMBOLS) == 12
        for idx in (DEFAULT_SYMBOL, *BENCHMARK_FALLBACK_INDICES, *INDEX_SYMBOLS):
            assert idx in health["indices_loaded"], f"Missing required index: {idx}"
        assert store.get_symbol_info("GOLDBEES") is not None
        assert store.get_symbol_info("GOLDBEES").sector == "Gold ETF"
        assert set(health["timeframes_available"]) >= {"1D", "1W", "1H"}
        assert health["hourly_cached_count"] >= 500

        sectors = store.get_sectors()
        assert len(sectors) >= 12, f"Expected real NSE sectors, got {len(sectors)}"

    def test_real_ohlcv_depth_across_timeframes(self) -> None:
        store = get_store()

        for sym in (*INDEX_STRIP_SYMBOLS, "RELIANCE", "TCS", "HDFCBANK"):
            df_1d = store.get_ohlcv(sym, "1D")
            assert len(df_1d) >= 350, f"{sym} 1D has too few bars: {len(df_1d)}"
            assert (df_1d["close"] > 0).all()
            assert (df_1d["high"] >= df_1d["low"]).all()

            df_1w = store.get_ohlcv(sym, "1W")
            assert len(df_1w) >= 70, f"{sym} 1W has too few bars: {len(df_1w)}"
            assert df_1w["timestamp"].is_monotonic_increasing

            df_1h = store.get_ohlcv(sym, "1H", fetch_if_missing=False)
            assert len(df_1h) >= 40, f"{sym} 1H has too few cached bars: {len(df_1h)}"
            assert df_1h["timestamp"].is_monotonic_increasing

    def test_batch_universe_scan_speed(self) -> None:
        store = get_store()
        t0 = time.perf_counter()
        all_1d = store.get_all_ohlcv("1D", bars=260, min_bars=60)
        elapsed_ms = (time.perf_counter() - t0) * 1000.0
        assert len(all_1d) >= 480
        assert elapsed_ms < 500.0, f"Batch 1D scan took {elapsed_ms:.1f}ms"


class TestStaticExport:
    def test_time_runs_roundtrip(self) -> None:
        seq = [0, 1, 2, 3, 7, 8, 12]
        runs = encode_time_runs(seq)
        assert runs == [0, 4, 7, 2, 12, 1]
        assert decode_time_runs(runs) == seq
        assert encode_time_runs([]) == []
        assert decode_time_runs([]) == []

    def test_export_static_bundle_isolated_and_bhavcopy_resilience(self, tmp_path: Path) -> None:
        db_dir = tmp_path / "db"
        out_dir = tmp_path / "static-data"
        store = MarketDataStore(db_dir=db_dir)
        store.save_universe_symbols(
            [
                {
                    "symbol": "NIFTY 50",
                    "name": "Nifty 50",
                    "sector": "Benchmark Index",
                    "industry": "Benchmark Index",
                    "asset_type": "index",
                    "yf_ticker": "^NSEI",
                },
                {
                    "symbol": "RELIANCE",
                    "name": "Reliance Industries Ltd.",
                    "sector": "Oil Gas & Consumable Fuels",
                    "industry": "Oil Gas & Consumable Fuels",
                    "asset_type": "stock",
                    "yf_ticker": "RELIANCE.NS",
                },
            ]
        )
        df_1d = _make_synthetic_ohlcv(260, start="2025-01-01", seed=7)
        df_1h = _make_synthetic_ohlcv(90, start="2026-09-01", seed=11)
        df_1h["timestamp"] = pd.date_range("2026-10-01 09:15:00", periods=90, freq="h")
        store.save_daily_dataset({"NIFTY 50": df_1d, "RELIANCE": df_1d})
        store.save_hourly_dataset({"NIFTY 50": df_1h, "RELIANCE": df_1h})

        # Verify --refresh-bhavcopy, --refresh-hourly, and --summary-json resilience
        summary_file = tmp_path / "export_summary.json"
        with (
            patch.object(
                export_static_mod,
                "sync_latest_bhavcopy",
                side_effect=OSError("NSE blocked runner IP"),
            ),
            patch.object(
                export_static_mod,
                "sync_recent_hourly",
                side_effect=OSError("yfinance rate limited"),
            ),
        ):
            summary = export_static_bundle(
                out_dir=out_dir,
                db_dir=db_dir,
                refresh_bhavcopy=True,
                refresh_hourly=True,
                summary_json=summary_file,
                bars_1d=252,
                bars_1w=104,
                bars_1h=68,
            )

        assert summary["bhavcopy"]["status"] == "skipped_on_error"
        assert summary["hourly"]["status"] == "skipped_on_error"
        assert summary_file.exists()
        written_summary = json.loads(summary_file.read_text())
        assert written_summary["latest_date"] == summary["latest_date"]
        assert written_summary["updated_symbols"] == 0
        assert written_summary["already_up_to_date"] is False
        assert written_summary["bhavcopy"]["status"] == "skipped_on_error"
        meta = json.loads((out_dir / "meta.json").read_text())
        assert meta["health"]["static_mode"] is True
        assert meta["health"]["cache_ready"] is True
        assert meta["index_strip_symbols"] == list(INDEX_STRIP_SYMBOLS)
        assert len(meta["factor_keys"]) == 18
        assert "upper_wick_rejection" in meta["factor_keys"]
        assert len(meta["factor_labels"]) == 18
        assert len(meta["universe"]) == 2

        for tf_lower, max_bars in (("1d", 252), ("1w", 104), ("1h", 68)):
            tf_doc = json.loads((out_dir / f"tf_{tf_lower}.json").read_text())
            bin_bytes = (out_dir / f"ohlcv_{tf_lower}.bin").read_bytes()
            bin_gz_bytes = (out_dir / f"ohlcv_{tf_lower}.bin.gz").read_bytes()
            assert bin_gz_bytes[:2] == b"\x1f\x8b"
            assert bin_gz_bytes[4:8] == b"\x00\x00\x00\x00"
            assert gzip.decompress(bin_gz_bytes) == bin_bytes
            f32 = np.frombuffer(bin_bytes, dtype="<f4")
            assert len(f32) == tf_doc["total_bars"] * 5
            assert len(tf_doc["factor_keys"]) == 18
            assert tf_doc["factor_keys"] == meta["factor_keys"]
            assert tf_doc["tag_keys"] == CANDLE_TAG_KEYS
            assert tf_doc["base_weights"] == [0.55, 0.25, 0.20]

            first = tf_doc["symbols"][0]
            assert 50 <= first["count"] <= max_bars
            expanded_idx = decode_time_runs(first["time_runs"])
            assert len(expanded_idx) == first["count"]
            assert len(first["traj"]) == 51
            assert len(first["morph"]) == 33
            assert len(first["regime"]) == 12
            assert len(first["factors"]) == 18
            assert len(first["tags"]) == 12

            last_bar_offset = (first["offset"] + first["count"] - 1) * 5
            last_close_bin = float(f32[last_bar_offset + 3])
            assert last_close_bin == pytest.approx(first["last_close"], rel=1e-3)

    def test_export_bootstrap_and_gzipped_binaries(self, tmp_path: Path) -> None:
        from backend.api.schemas import (
            ChartResponse,
            HealthResponse,
            SimilarResponse,
            UniverseItem,
        )

        db_dir = tmp_path / "db"
        out_dir = tmp_path / "static-data"
        store = MarketDataStore(db_dir=db_dir)

        universe_rows: list[dict[str, str]] = [
            {
                "symbol": "NIFTY 50",
                "name": "Nifty 50",
                "sector": "Benchmark Index",
                "industry": "Benchmark Index",
                "asset_type": "index",
                "yf_ticker": "^NSEI",
            },
            {
                "symbol": "NIFTY BANK",
                "name": "Nifty Bank",
                "sector": "Benchmark Index",
                "industry": "Benchmark Index",
                "asset_type": "index",
                "yf_ticker": "^NSEBANK",
            },
            {
                "symbol": "SENSEX",
                "name": "BSE SENSEX",
                "sector": "Benchmark Index",
                "industry": "Benchmark Index",
                "asset_type": "index",
                "yf_ticker": "^BSESN",
            },
            {
                "symbol": "GOLDBEES",
                "name": "Nippon India ETF Gold BeES",
                "sector": "Gold ETF",
                "industry": "Gold ETF",
                "asset_type": "stock",
                "yf_ticker": "GOLDBEES.NS",
            },
        ]
        for idx in range(1, 13):
            sym = f"STOCK{idx:02d}"
            universe_rows.append(
                {
                    "symbol": sym,
                    "name": f"Synthetic Stock {idx:02d} Ltd.",
                    "sector": "Information Technology",
                    "industry": "IT Services",
                    "asset_type": "stock",
                    "yf_ticker": f"{sym}.NS",
                }
            )
        store.save_universe_symbols(universe_rows)

        daily_map: dict[str, pd.DataFrame] = {}
        hourly_map: dict[str, pd.DataFrame] = {}
        for seed_i, row in enumerate(universe_rows, start=1):
            sym = row["symbol"]
            daily_map[sym] = _make_synthetic_ohlcv(260, start="2025-01-01", seed=seed_i * 13)
            df_h = _make_synthetic_ohlcv(80, start="2026-09-01", seed=seed_i * 17)
            df_h["timestamp"] = pd.date_range("2026-10-01 09:15:00", periods=80, freq="h")
            hourly_map[sym] = df_h
        store.save_daily_dataset(daily_map)
        store.save_hourly_dataset(hourly_map)

        summary = export_static_bundle(out_dir=out_dir, db_dir=db_dir)

        bootstrap_path = out_dir / "bootstrap.json"
        assert bootstrap_path.exists()
        assert summary["bootstrap_bytes"] == bootstrap_path.stat().st_size
        assert "bootstrap.json" in summary["files"]

        bootstrap = json.loads(bootstrap_path.read_text())
        assert bootstrap["version"] == 1
        assert isinstance(bootstrap["generated_at"], str)

        health = HealthResponse.model_validate(bootstrap["health"])
        assert health.status == "ok"
        assert health.cache_ready is True
        assert bootstrap["health"]["static_mode"] is True

        strip = [UniverseItem.model_validate(item) for item in bootstrap["index_strip"]]
        assert [item.symbol for item in strip] == ["NIFTY 50", "NIFTY BANK", "SENSEX", "GOLDBEES"]

        chart = ChartResponse.model_validate(bootstrap["default_chart"])
        assert chart.symbol == "NIFTY 50"
        assert chart.timeframe == "1D"
        assert len(chart.candles) == 180
        assert chart.active_indicators == []
        assert chart.indicators == []
        assert chart.current_feedback is None
        assert chart.stats.last_close > 0
        assert chart.window_end == chart.candles[-1].time

        similar = SimilarResponse.model_validate(bootstrap["default_similar"])
        assert similar.query_symbol == "NIFTY 50"
        assert similar.query_timeframe == "1D"
        assert similar.query_window_end == chart.window_end
        assert similar.candle_weight == pytest.approx(1.0)
        assert similar.indicator_weight == pytest.approx(0.0)
        assert similar.active_indicator_labels == []
        assert len(similar.matches) == 12
        assert all(m.symbol != "NIFTY 50" for m in similar.matches)
        for match in similar.matches:
            assert match.timeframe == "1D"
            assert len(match.mini_candles) == 45
            assert match.mini_indicators == []
            assert match.current_feedback is None
            assert 0.0 <= match.similarity_score <= 100.0
            assert len(match.reasons) >= 1

        for tf_lower in ("1d", "1w", "1h"):
            bin_bytes = (out_dir / f"ohlcv_{tf_lower}.bin").read_bytes()
            gz_path = out_dir / f"ohlcv_{tf_lower}.bin.gz"
            assert gz_path.exists()
            gz_bytes = gz_path.read_bytes()
            assert gz_bytes[:2] == b"\x1f\x8b"
            assert gz_bytes[4:8] == b"\x00\x00\x00\x00"
            assert gzip.decompress(gz_bytes) == bin_bytes
            assert len(gz_bytes) < len(bin_bytes)

    def test_generated_frontend_static_bundle_integrity(self) -> None:
        from backend.api.schemas import (
            ChartResponse,
            HealthResponse,
            SimilarResponse,
            UniverseItem,
        )

        static_dir = Path(__file__).resolve().parents[2] / "frontend" / "public" / "static-data"
        if not (static_dir / "meta.json").exists():
            pytest.skip("frontend/public/static-data not generated yet")

        expected_files = [
            "meta.json",
            "tf_1d.json",
            "ohlcv_1d.bin",
            "tf_1w.json",
            "ohlcv_1w.bin",
            "tf_1h.json",
            "ohlcv_1h.bin",
        ]
        total_bytes = 0
        for name in expected_files:
            p = static_dir / name
            assert p.exists(), f"Missing static bundle file: {name}"
            total_bytes += p.stat().st_size

        assert total_bytes < 7 * 1024 * 1024, f"Static bundle exceeds 7 MB raw: {total_bytes}"

        bootstrap_path = static_dir / "bootstrap.json"
        assert bootstrap_path.exists(), "Missing static bundle file: bootstrap.json"
        bootstrap_raw = bootstrap_path.read_bytes()
        assert len(bootstrap_raw) < 100 * 1024, f"bootstrap.json too large: {len(bootstrap_raw)}"
        bootstrap_gz = gzip.compress(bootstrap_raw, compresslevel=6)
        assert len(bootstrap_gz) < 25 * 1024, f"bootstrap.json gzip too large: {len(bootstrap_gz)}"

        bootstrap = json.loads(bootstrap_raw)
        assert bootstrap["version"] == 1
        HealthResponse.model_validate(bootstrap["health"])
        strip = [UniverseItem.model_validate(item) for item in bootstrap["index_strip"]]
        assert [item.symbol for item in strip] == list(INDEX_STRIP_SYMBOLS)
        chart = ChartResponse.model_validate(bootstrap["default_chart"])
        assert chart.symbol == "NIFTY 50"
        assert chart.timeframe == "1D"
        assert len(chart.candles) == 180
        similar = SimilarResponse.model_validate(bootstrap["default_similar"])
        assert similar.query_symbol == "NIFTY 50"
        assert similar.query_timeframe == "1D"
        assert len(similar.matches) == 12
        assert all(len(m.mini_candles) == 45 for m in similar.matches)

        meta = json.loads((static_dir / "meta.json").read_text())
        assert meta["health"]["static_mode"] is True
        assert meta["health"]["universe_size"] == 512
        assert meta["index_strip_symbols"] == list(INDEX_STRIP_SYMBOLS)
        assert len(meta["factor_keys"]) == 18
        assert {
            "upper_wick_rejection",
            "lower_wick_demand",
            "clean_candle_bodies",
            "trend_smoothness",
            "extension_from_ma",
            "gap_activity",
            "volatility_expansion",
            "weak_close_fade",
        }.issubset(set(meta["factor_keys"]))
        assert len(meta["sectors"]) >= 18

        for tf_lower, min_syms in (("1d", 510), ("1w", 510), ("1h", 505)):
            tf_doc = json.loads((static_dir / f"tf_{tf_lower}.json").read_text())
            bin_bytes = (static_dir / f"ohlcv_{tf_lower}.bin").read_bytes()
            gz_bytes = (static_dir / f"ohlcv_{tf_lower}.bin.gz").read_bytes()
            assert gzip.decompress(gz_bytes) == bin_bytes
            assert len(gz_bytes) < len(bin_bytes)
            assert len(bin_bytes) == tf_doc["total_bars"] * 5 * 4
            assert len(tf_doc["factor_keys"]) == 18
            assert tf_doc["factor_keys"] == meta["factor_keys"]
            assert len(tf_doc["symbols"]) >= min_syms
            by_sym = {s["symbol"]: s for s in tf_doc["symbols"]}
            for strip_sym in INDEX_STRIP_SYMBOLS:
                assert strip_sym in by_sym, f"{strip_sym} missing from tf_{tf_lower}.json"
            nifty = by_sym["NIFTY 50"]
            assert len(nifty["factors"]) == 18
            assert len(decode_time_runs(nifty["time_runs"])) == nifty["count"]
            f32 = np.frombuffer(bin_bytes, dtype="<f4")
            last_close_bin = float(f32[(nifty["offset"] + nifty["count"] - 1) * 5 + 3])
            assert last_close_bin == pytest.approx(nifty["last_close"], rel=1e-3)

        from backend.api.schemas import FundamentalsBundleResponse

        fund_path = static_dir / "fundamentals.json"
        assert fund_path.exists(), "Missing static bundle file: fundamentals.json"
        fund_raw = fund_path.read_bytes()
        assert len(fund_raw) < 1200 * 1024, f"fundamentals.json too large: {len(fund_raw)}"
        fund_gz = gzip.compress(fund_raw, compresslevel=6)
        assert len(fund_gz) < 200 * 1024, f"fundamentals.json gzip too large: {len(fund_gz)}"
        fund_doc = json.loads(fund_raw)
        assert all("ref_price" not in item for item in fund_doc["items"].values())
        fund_bundle = FundamentalsBundleResponse.model_validate(fund_doc)
        assert fund_bundle.version == FUNDAMENTALS_SCHEMA_VERSION
        assert fund_bundle.count == 512
        assert fund_bundle.items["NIFTY 50"].instrument_type == "index"
        assert fund_bundle.items["GOLDBEES"].instrument_type == "etf"
        assert fund_bundle.items["EMBASSY"].instrument_type == "reit"


def _make_mini_store(tmp_path: Path, last_date: str = "2026-12-08") -> MarketDataStore:
    store = MarketDataStore(db_dir=tmp_path / "db")
    store.save_universe_symbols(
        [
            {
                "symbol": "NIFTY 50",
                "name": "Nifty 50",
                "sector": "Benchmark Index",
                "industry": "Benchmark Index",
                "asset_type": "index",
                "yf_ticker": "^NSEI",
            },
            {
                "symbol": "SENSEX",
                "name": "BSE SENSEX",
                "sector": "Benchmark Index",
                "industry": "Benchmark Index",
                "asset_type": "index",
                "yf_ticker": "^BSESN",
            },
            {
                "symbol": "RELIANCE",
                "name": "Reliance Industries Ltd.",
                "sector": "Oil Gas & Consumable Fuels",
                "industry": "Oil Gas & Consumable Fuels",
                "asset_type": "stock",
                "yf_ticker": "RELIANCE.NS",
            },
            {
                "symbol": "GOLDBEES",
                "name": "Nippon India ETF Gold BeES",
                "sector": "Gold ETF",
                "industry": "Gold ETF",
                "asset_type": "stock",
                "yf_ticker": "GOLDBEES.NS",
            },
        ]
    )
    dates = pd.bdate_range(end=last_date, periods=10)
    base_df = pd.DataFrame(
        {
            "timestamp": dates,
            "open": [100.0 + i for i in range(10)],
            "high": [102.0 + i for i in range(10)],
            "low": [99.0 + i for i in range(10)],
            "close": [101.0 + i for i in range(10)],
            "volume": [1_000_000.0] * 10,
        }
    )
    store.save_daily_dataset(
        {
            "NIFTY 50": base_df,
            "SENSEX": base_df,
            "RELIANCE": base_df,
            "GOLDBEES": base_df,
        }
    )
    return store


class TestDailyBhavcopySync:
    def test_ist_calendar_and_eod_finalization(self) -> None:
        # 2026-12-15 20:00 UTC == 2026-12-16 01:30 IST (next calendar day in India)
        utc_late = datetime(2026, 12, 15, 20, 0, tzinfo=UTC)
        assert today_ist(utc_late) == date(2026, 12, 16)

        # Intraday before 15:35 IST must NOT finalize today's bar, but past dates are finalized
        intraday_ist = datetime(2026, 12, 15, 15, 30, tzinfo=IST)
        after_close_ist = datetime(2026, 12, 15, 15, 35, tzinfo=IST)
        assert is_eod_finalized_ist(date(2026, 12, 14), intraday_ist) is True
        assert is_eod_finalized_ist(date(2026, 12, 15), intraday_ist) is False
        assert is_eod_finalized_ist(date(2026, 12, 15), after_close_ist) is True
        assert is_eod_finalized_ist(date(2026, 12, 16), after_close_ist) is False

        # Missing weekdays skip weekends and respect lookback cap
        missing = list_missing_weekdays(date(2026, 12, 11), date(2026, 12, 15))
        assert missing == [date(2026, 12, 14), date(2026, 12, 15)]
        assert list_missing_weekdays(date(2026, 12, 11), date(2026, 12, 13)) == []
        assert list_missing_weekdays(date(2026, 12, 15), date(2026, 12, 15)) == []
        capped = list_missing_weekdays(date(2026, 11, 1), date(2026, 12, 15), max_lookback_days=7)
        assert capped[0] >= date(2026, 12, 8)

    def test_multiday_gap_backfill_and_idempotent_noop(self, tmp_path: Path) -> None:
        # Store has data through Tue 2026-12-08; Wed/Thu/Fri (9, 10, 11) are missing
        store = _make_mini_store(tmp_path, last_date="2026-12-08")
        fetched_dates: list[date] = []

        def fake_fetch_date(d: date, symbols_filter: set[str] | None = None) -> pd.DataFrame:
            fetched_dates.append(d)
            day_offset = (d - date(2026, 12, 8)).days
            rows = [
                {
                    "symbol": sym,
                    "timestamp": pd.Timestamp(d),
                    "open": 120.0 + day_offset,
                    "high": 122.0 + day_offset,
                    "low": 119.0 + day_offset,
                    "close": 121.0 + day_offset,
                    "volume": 2_000_000.0,
                }
                for sym in ("RELIANCE", "GOLDBEES")
                if symbols_filter is None or sym in symbols_filter
            ]
            return pd.DataFrame(rows, columns=["symbol", *OHLCV_COLUMNS])

        def fake_index_history(
            nse_index_name: str, start_d: date, end_d: date
        ) -> pd.DataFrame:
            assert nse_index_name == "NIFTY 50"
            days = [date(2026, 12, 9), date(2026, 12, 10), date(2026, 12, 11)]
            return pd.DataFrame(
                [
                    {
                        "timestamp": pd.Timestamp(d),
                        "open": 25000.0 + i * 50,
                        "high": 25100.0 + i * 50,
                        "low": 24950.0 + i * 50,
                        "close": 25050.0 + i * 50,
                        "volume": 0.0,
                    }
                    for i, d in enumerate(days)
                    if start_d <= d <= end_d
                ],
                columns=OHLCV_COLUMNS,
            )

        def fake_yf_indices(
            _store: MarketDataStore, symbols: list[str], **_kwargs: object
        ) -> pd.DataFrame:
            assert "SENSEX" in symbols
            return pd.DataFrame(
                [
                    {
                        "symbol": "SENSEX",
                        "timestamp": pd.Timestamp(d),
                        "open": 84000.0 + i * 100,
                        "high": 84200.0 + i * 100,
                        "low": 83900.0 + i * 100,
                        "close": 84100.0 + i * 100,
                        "volume": 0.0,
                    }
                    for i, d in enumerate((date(2026, 12, 9), date(2026, 12, 10), date(2026, 12, 11)))
                ],
                columns=["symbol", *OHLCV_COLUMNS],
            )

        mock_fetcher = MagicMock()
        mock_fetcher.fetch_date.side_effect = fake_fetch_date
        mock_fetcher.fetch_nse_index_history.side_effect = fake_index_history
        mock_fetcher.fetch_nse_indices_latest.return_value = pd.DataFrame(
            columns=["symbol", *OHLCV_COLUMNS]
        )

        fri_evening = datetime(2026, 12, 11, 19, 30, tzinfo=ZoneInfo("Asia/Kolkata"))
        with patch.object(
            bhavcopy_mod, "_fetch_recent_indices_yfinance", side_effect=fake_yf_indices
        ):
            res = sync_latest_bhavcopy(store=store, now=fri_evening, fetcher=mock_fetcher)

        assert res["status"] == "ok"
        assert res["source"] == "nse_bhavcopy"
        assert res["already_up_to_date"] is False
        assert res["updated_symbols"] == 4
        assert res["latest_date"] == "2026-12-11"
        assert res["synced_dates"] == ["2026-12-09", "2026-12-10", "2026-12-11"]
        assert fetched_dates == [date(2026, 12, 9), date(2026, 12, 10), date(2026, 12, 11)]
        assert len(store.get_ohlcv("RELIANCE", "1D")) == 13
        assert len(store.get_ohlcv("GOLDBEES", "1D")) == 13
        assert len(store.get_ohlcv("NIFTY 50", "1D")) == 13
        assert len(store.get_ohlcv("SENSEX", "1D")) == 13

        # Idempotent 9:00 PM IST retry and weekend run must do zero fetches & zero DB writes
        mock_fetcher.fetch_date.reset_mock()
        mtime_before = store.ohlcv_1d_path.stat().st_mtime_ns
        retry_res = sync_latest_bhavcopy(
            store=store,
            now=datetime(2026, 12, 11, 21, 0, tzinfo=IST),
            fetcher=mock_fetcher,
        )
        assert retry_res["status"] == "ok"
        assert retry_res["already_up_to_date"] is True
        assert retry_res["updated_symbols"] == 0
        assert retry_res["source"] == "none"
        mock_fetcher.fetch_date.assert_not_called()
        assert store.ohlcv_1d_path.stat().st_mtime_ns == mtime_before

        sat_res = sync_latest_bhavcopy(
            store=store,
            now=datetime(2026, 12, 12, 11, 0, tzinfo=IST),
            fetcher=mock_fetcher,
        )
        assert sat_res["already_up_to_date"] is True
        assert sat_res["updated_symbols"] == 0

    def test_yfinance_equity_fallback_and_intraday_guard(self, tmp_path: Path) -> None:
        store = _make_mini_store(tmp_path, last_date="2026-12-14")
        empty_bars = pd.DataFrame(columns=["symbol", *OHLCV_COLUMNS])

        mock_fetcher = MagicMock()
        mock_fetcher.fetch_date.return_value = empty_bars
        mock_fetcher.fetch_nse_indices_latest.return_value = empty_bars
        mock_fetcher.fetch_nse_index_history.return_value = pd.DataFrame(columns=OHLCV_COLUMNS)

        # Fake yfinance returning 2026-12-14 (already stored) and 2026-12-15 (today)
        idx_dates = pd.to_datetime(["2026-12-14", "2026-12-15"])

        def fake_yf_download(tickers: object, **_kwargs: object) -> pd.DataFrame:
            if isinstance(tickers, list):
                cols = pd.MultiIndex.from_product(
                    [tickers, ["Open", "High", "Low", "Close", "Volume"]]
                )
                data = []
                for row_i in range(2):
                    vals: list[float] = []
                    for _ in tickers:
                        vals.extend(
                            [150.0 + row_i, 155.0 + row_i, 149.0 + row_i, 154.0 + row_i, 500_000.0]
                        )
                    data.append(vals)
                return pd.DataFrame(data, index=idx_dates, columns=cols)
            return pd.DataFrame(
                {
                    "Open": [26000.0, 26100.0],
                    "High": [26150.0, 26250.0],
                    "Low": [25950.0, 26050.0],
                    "Close": [26100.0, 26200.0],
                    "Volume": [0.0, 0.0],
                },
                index=idx_dates,
            )

        with patch("yfinance.download", side_effect=fake_yf_download):
            # Before 15:35 IST: partial intraday bar for 2026-12-15 must NOT be saved
            pre_close = sync_latest_bhavcopy(
                store=store,
                now=datetime(2026, 12, 15, 13, 0, tzinfo=IST),
                fetcher=mock_fetcher,
            )
            assert pre_close["already_up_to_date"] is True
            assert pre_close["updated_symbols"] == 0
            assert store.get_symbol_info("RELIANCE").latest_date == "2026-12-14"

            # After 15:35 IST: finalized EOD bar for 2026-12-15 IS saved via yfinance fallback
            post_close = sync_latest_bhavcopy(
                store=store,
                now=datetime(2026, 12, 15, 19, 30, tzinfo=IST),
                fetcher=mock_fetcher,
            )
            assert post_close["status"] == "ok"
            assert post_close["source"] == "yfinance_fallback"
            assert post_close["already_up_to_date"] is False
            assert post_close["updated_symbols"] == 4
            assert post_close["latest_date"] == "2026-12-15"
            assert store.get_symbol_info("RELIANCE").latest_date == "2026-12-15"
            assert store.get_symbol_info("GOLDBEES").latest_date == "2026-12-15"

    def test_market_holiday_noop_does_not_dirty_db(self, tmp_path: Path) -> None:
        store = _make_mini_store(tmp_path, last_date="2026-12-14")
        empty_bars = pd.DataFrame(columns=["symbol", *OHLCV_COLUMNS])
        mon_only_indices = pd.DataFrame(
            [
                {
                    "symbol": "NIFTY 50",
                    "timestamp": pd.Timestamp("2026-12-14"),
                    "open": 26000.0,
                    "high": 26100.0,
                    "low": 25900.0,
                    "close": 26050.0,
                    "volume": 0.0,
                }
            ],
            columns=["symbol", *OHLCV_COLUMNS],
        )

        mock_fetcher = MagicMock()
        mock_fetcher.fetch_date.return_value = empty_bars
        mock_fetcher.fetch_nse_indices_latest.return_value = mon_only_indices
        mock_fetcher.fetch_nse_index_history.return_value = pd.DataFrame(columns=OHLCV_COLUMNS)

        mon_idx = pd.to_datetime(["2026-12-14"])

        def fake_holiday_yf(tickers: object, **_kwargs: object) -> pd.DataFrame:
            if isinstance(tickers, list):
                cols = pd.MultiIndex.from_product(
                    [tickers, ["Open", "High", "Low", "Close", "Volume"]]
                )
                vals: list[float] = []
                for _ in tickers:
                    vals.extend([150.0, 155.0, 149.0, 154.0, 500_000.0])
                return pd.DataFrame([vals], index=mon_idx, columns=cols)
            return pd.DataFrame(
                {"Open": [84000.0], "High": [84200.0], "Low": [83900.0], "Close": [84100.0], "Volume": [0.0]},
                index=mon_idx,
            )

        mtime_before = store.ohlcv_1d_path.stat().st_mtime_ns
        with patch("yfinance.download", side_effect=fake_holiday_yf):
            res = sync_latest_bhavcopy(
                store=store,
                now=datetime(2026, 12, 15, 19, 30, tzinfo=IST),
                fetcher=mock_fetcher,
            )

        assert res["status"] == "ok"
        assert res["already_up_to_date"] is True
        assert res["updated_symbols"] == 0
        assert res["rows_upserted"] == 0
        assert res["source"] == "none"
        assert store.ohlcv_1d_path.stat().st_mtime_ns == mtime_before

    def test_sync_recent_hourly_appends_only_new_bars(self, tmp_path: Path) -> None:
        store = _make_mini_store(tmp_path, last_date="2026-12-14")
        h_init = pd.DataFrame(
            {
                "timestamp": pd.date_range("2026-12-14 09:15:00", periods=3, freq="h"),
                "open": [100.0, 101.0, 102.0],
                "high": [101.0, 102.0, 103.0],
                "low": [99.0, 100.0, 101.0],
                "close": [100.5, 101.5, 102.5],
                "volume": [1000.0, 1000.0, 1000.0],
            }
        )
        store.save_hourly_dataset(
            {"NIFTY 50": h_init, "SENSEX": h_init, "RELIANCE": h_init, "GOLDBEES": h_init}
        )

        # Returning same timestamps -> no-op, parquet untouched
        same_idx = pd.date_range("2026-12-14 09:15:00", periods=3, freq="h")

        def make_batch(ts_idx: pd.DatetimeIndex):
            def _dl(tickers: list[str], **_kwargs: object) -> pd.DataFrame:
                cols = pd.MultiIndex.from_product(
                    [tickers, ["Open", "High", "Low", "Close", "Volume"]]
                )
                rows = []
                for i in range(len(ts_idx)):
                    vals: list[float] = []
                    for _ in tickers:
                        vals.extend([100.0 + i, 102.0 + i, 99.0 + i, 101.0 + i, 5000.0])
                    rows.append(vals)
                return pd.DataFrame(rows, index=ts_idx, columns=cols)

            return _dl

        mtime_before = store.ohlcv_1h_path.stat().st_mtime_ns
        with patch("yfinance.download", side_effect=make_batch(same_idx)):
            r1 = sync_recent_hourly(store=store, period="5d")
        assert r1["status"] == "ok"
        assert r1["new_bars"] == 0
        assert store.ohlcv_1h_path.stat().st_mtime_ns == mtime_before

        # Returning 2 newer bars -> appends cleanly
        newer_idx = pd.date_range("2026-12-14 11:15:00", periods=3, freq="h")
        with patch("yfinance.download", side_effect=make_batch(newer_idx)):
            r2 = sync_recent_hourly(store=store, period="5d")
        assert r2["status"] == "ok"
        assert r2["updated_symbols"] == 4
        assert r2["new_bars"] == 8
        assert len(store.get_ohlcv("RELIANCE", "1H", fetch_if_missing=False)) == 5

    def test_sync_recent_hourly_skips_during_market_hours(self, tmp_path: Path) -> None:
        store = _make_mini_store(tmp_path, last_date="2026-12-14")
        assert is_market_hours_ist(datetime(2026, 12, 15, 12, 30, tzinfo=IST)) is True
        assert is_market_hours_ist(datetime(2026, 12, 15, 15, 35, tzinfo=IST)) is False
        assert is_market_hours_ist(datetime(2026, 12, 15, 8, 59, tzinfo=IST)) is False
        assert is_market_hours_ist(datetime(2026, 12, 19, 12, 0, tzinfo=IST)) is False

        with patch("yfinance.download") as mock_yf:
            skipped = sync_recent_hourly(
                store=store,
                skip_during_market_hours=True,
                now=datetime(2026, 12, 15, 12, 30, tzinfo=IST),
            )
        assert skipped["status"] == "skipped_market_hours"
        assert skipped["new_bars"] == 0
        assert skipped["updated_symbols"] == 0
        mock_yf.assert_not_called()

    def test_midnight_ist_rollover_caps_end_date_to_previous_day(self, tmp_path: Path) -> None:
        # Store already has 2026-12-16; delayed cron fires at 22:42 UTC (04:12 IST on Dec 17)
        store = _make_mini_store(tmp_path, last_date="2026-12-16")
        delayed_utc = datetime(2026, 12, 16, 22, 42, tzinfo=UTC)
        assert today_ist(delayed_utc) == date(2026, 12, 17)

        mock_fetcher = MagicMock()
        with patch("yfinance.download") as mock_yf:
            res = sync_latest_bhavcopy(store=store, now=delayed_utc, fetcher=mock_fetcher)

        assert res["status"] == "ok"
        assert res["already_up_to_date"] is True
        assert res["updated_symbols"] == 0
        mock_fetcher.fetch_date.assert_not_called()
        mock_yf.assert_not_called()

        # If store only has 2026-12-15, delayed cron at 04:12 IST Dec 17 fetches ONLY Dec 16
        store_behind = _make_mini_store(tmp_path / "behind", last_date="2026-12-15")
        queried_dates: list[date] = []

        def fake_fetch(d: date, symbols_filter: set[str] | None = None) -> pd.DataFrame:
            queried_dates.append(d)
            return pd.DataFrame(
                [
                    {
                        "symbol": sym,
                        "timestamp": pd.Timestamp(d),
                        "open": 130.0,
                        "high": 132.0,
                        "low": 129.0,
                        "close": 131.0,
                        "volume": 1_500_000.0,
                    }
                    for sym in ("RELIANCE", "GOLDBEES")
                    if symbols_filter is None or sym in symbols_filter
                ],
                columns=["symbol", *OHLCV_COLUMNS],
            )

        mock_fetcher2 = MagicMock()
        mock_fetcher2.fetch_date.side_effect = fake_fetch
        mock_fetcher2.fetch_nse_indices_latest.return_value = pd.DataFrame(
            columns=["symbol", *OHLCV_COLUMNS]
        )
        mock_fetcher2.fetch_nse_index_history.return_value = pd.DataFrame(columns=OHLCV_COLUMNS)

        with patch.object(
            bhavcopy_mod,
            "_fetch_recent_indices_yfinance",
            return_value=pd.DataFrame(columns=["symbol", *OHLCV_COLUMNS]),
        ):
            res2 = sync_latest_bhavcopy(
                store=store_behind, now=delayed_utc, fetcher=mock_fetcher2
            )

        assert queried_dates == [date(2026, 12, 16)]
        assert res2["source"] == "nse_bhavcopy"
        assert res2["official_bhavcopy_latest_date"] == "2026-12-16"
        assert store_behind.get_meta(OFFICIAL_BHAVCOPY_META_KEY) == "2026-12-16"


def _make_udiff_zip_bytes(trade_date: date, close_price: float = 1420.0) -> bytes:
    csv_text = (
        "TradDt,BizDt,Sgmt,Src,FinInstrmTp,FinInstrmId,ISIN,TckrSymb,SctySrs,"
        "OpnPric,HghPric,LwPric,ClsPric,TtlTradgVol\n"
        f"{trade_date.isoformat()},{trade_date.isoformat()},CM,NSE,STK,1,INE002A01018,"
        f"RELIANCE,EQ,{close_price - 10.0},{close_price + 5.0},{close_price - 15.0},"
        f"{close_price},9500000\n"
        f"{trade_date.isoformat()},{trade_date.isoformat()},CM,NSE,STK,2,INF204KB17I5,"
        f"GOLDBEES,EQ,75.0,76.0,74.5,75.5,1200000\n"
    )
    buf = io.BytesIO()
    with zipfile.ZipFile(buf, "w", compression=zipfile.ZIP_DEFLATED) as zf:
        zf.writestr(f"BhavCopy_NSE_CM_0_0_0_{trade_date.strftime('%Y%m%d')}_F_0000.csv", csv_text)
    return buf.getvalue()


class TestUpgradedFetcherPollingAndHolidays:
    def test_archive_url_routing_and_zip_validation(self) -> None:
        post_udiff = date(2026, 12, 21)
        assert build_archive_urls(post_udiff) == [
            build_udiff_url(post_udiff),
            build_udiff_fallback_url(post_udiff),
        ]
        assert all("cm21DEC2026bhav" not in u for u in build_archive_urls(post_udiff))

        pre_udiff = date(2024, 7, 5)
        assert build_archive_urls(pre_udiff) == [build_legacy_url(pre_udiff)]

        valid_zip = _make_udiff_zip_bytes(post_udiff)
        assert validate_bhavcopy_zip_bytes(valid_zip, "application/zip") == (True, "")

        ok_html, reason_html = validate_bhavcopy_zip_bytes(valid_zip, "text/html; charset=utf-8")
        assert ok_html is False
        assert "HTML" in reason_html

        ok_magic, reason_magic = validate_bhavcopy_zip_bytes(b"<html>403</html>", "application/zip")
        assert ok_magic is False
        assert "magic" in reason_magic

        # Corrupt a byte inside the compressed payload to force CRC failure in ZipFile.testzip()
        corrupted = bytearray(valid_zip)
        corrupted[len(corrupted) // 2] ^= 0xFF
        ok_crc, _ = validate_bhavcopy_zip_bytes(bytes(corrupted), "application/zip")
        assert ok_crc is False

    def test_fetcher_host_fallback_and_status_separation(self) -> None:
        target = date(2026, 12, 21)
        valid_zip = _make_udiff_zip_bytes(target, close_price=1510.0)

        with NSEBhavcopyFetcher() as fetcher:
            called_urls: list[str] = []

            def fake_request(
                url: str,
                *,
                extra_headers: dict[str, str] | None = None,
                params: dict[str, object] | None = None,
            ) -> FetchResponse:
                called_urls.append(url)
                if url == bhavcopy_mod.NSE_HOME_URL:
                    return FetchResponse(status_code=200, content=b"ok", content_type="text/html")
                if "nsearchives.nseindia.com" in url:
                    return FetchResponse(status_code=503, content=b"", content_type="text/plain")
                if "archives.nseindia.com" in url:
                    return FetchResponse(
                        status_code=200, content=valid_zip, content_type="application/zip"
                    )
                return FetchResponse(status_code=404, content=b"")

            with patch.object(fetcher, "_request_get", side_effect=fake_request):
                df = fetcher.fetch_date(target, symbols_filter={"RELIANCE"})

            assert fetcher.last_fetch_status == "ok"
            assert len(df) == 1
            assert df.iloc[0]["close"] == pytest.approx(1510.0)
            assert any("nsearchives.nseindia.com" in u for u in called_urls)
            assert any("archives.nseindia.com" in u for u in called_urls)

            # Reject HTTP 200 HTML WAF challenge page
            def fake_html_200(url: str, **_kwargs: object) -> FetchResponse:
                if url == bhavcopy_mod.NSE_HOME_URL:
                    return FetchResponse(status_code=200, content=b"ok", content_type="text/html")
                return FetchResponse(
                    status_code=200,
                    content=b"<html>Access Denied</html>",
                    content_type="text/html",
                )

            with (
                patch.object(fetcher, "_request_get", side_effect=fake_html_200),
                patch.object(fetcher, "reset_session") as mock_reset,
            ):
                df_bad = fetcher.fetch_date(target, retry_on_403=True)

            assert df_bad.empty
            assert fetcher.last_fetch_status == "invalid_payload"
            mock_reset.assert_called_once()

    def test_holiday_skip_muhurat_poll_graceful_fallback_and_explicit_override(
        self, tmp_path: Path
    ) -> None:
        # 1. Regular NSE CM holiday -> skipped with status="holiday" and zero archive requests
        store_hol = _make_mini_store(tmp_path / "hol", last_date="2026-01-23")
        holiday_json = json.dumps(
            {
                "CM": [
                    {
                        "tradingDate": "26-Jan-2026",
                        "weekDay": "Monday",
                        "description": "Republic Day",
                        "Sr_no": 1,
                    },
                    {
                        "tradingDate": "08-Nov-2026",
                        "weekDay": "Sunday",
                        "description": "Diwali Laxmi Pujan*",
                        "Sr_no": 2,
                    },
                    {
                        "tradingDate": "09-Nov-2026",
                        "weekDay": "Monday",
                        "description": "Diwali Muhurat Trading",
                        "Sr_no": 3,
                    },
                ]
            }
        ).encode("utf-8")

        with NSEBhavcopyFetcher() as fetcher:
            requested_urls: list[str] = []

            def fake_req_hol(url: str, **_kwargs: object) -> FetchResponse:
                requested_urls.append(url)
                if url == bhavcopy_mod.NSE_HOME_URL:
                    return FetchResponse(status_code=200, content=b"ok", content_type="text/html")
                if url == bhavcopy_mod.NSE_HOLIDAY_API_URL:
                    return FetchResponse(
                        status_code=200, content=holiday_json, content_type="application/json"
                    )
                return FetchResponse(status_code=404, content=b"")

            with patch.object(fetcher, "_request_get", side_effect=fake_req_hol):
                hol_res = sync_latest_bhavcopy(
                    store=store_hol,
                    now=datetime(2026, 1, 26, 17, 30, tzinfo=IST),
                    fetcher=fetcher,
                    allow_yfinance_fallback=False,
                )

            assert hol_res["status"] == "holiday"
            assert hol_res["already_up_to_date"] is True
            assert hol_res["updated_symbols"] == 0
            assert not any("BhavCopy_NSE_CM" in u for u in requested_urls)

        # 2. Muhurat entry ("Diwali Muhurat Trading") -> still polls archive and syncs
        store_muh = _make_mini_store(tmp_path / "muh", last_date="2026-11-06")
        muh_zip = _make_udiff_zip_bytes(date(2026, 11, 9), close_price=1605.0)
        with NSEBhavcopyFetcher() as fetcher_muh:

            def fake_req_muh(url: str, **_kwargs: object) -> FetchResponse:
                if url == bhavcopy_mod.NSE_HOME_URL:
                    return FetchResponse(status_code=200, content=b"ok", content_type="text/html")
                if url == bhavcopy_mod.NSE_HOLIDAY_API_URL:
                    return FetchResponse(
                        status_code=200, content=holiday_json, content_type="application/json"
                    )
                if "BhavCopy_NSE_CM_0_0_0_20261109" in url:
                    return FetchResponse(
                        status_code=200, content=muh_zip, content_type="application/zip"
                    )
                return FetchResponse(status_code=404, content=b"")

            with (
                patch.object(fetcher_muh, "_request_get", side_effect=fake_req_muh),
                patch.object(
                    bhavcopy_mod,
                    "_fetch_recent_indices_yfinance",
                    return_value=pd.DataFrame(columns=["symbol", *OHLCV_COLUMNS]),
                ),
            ):
                muh_res = sync_latest_bhavcopy(
                    store=store_muh,
                    now=datetime(2026, 11, 9, 20, 30, tzinfo=IST),
                    fetcher=fetcher_muh,
                    allow_yfinance_fallback=False,
                )

            assert muh_res["status"] == "ok"
            assert muh_res["source"] == "nse_bhavcopy"
            assert muh_res["official_bhavcopy_latest_date"] == "2026-11-09"

        # 3. Holiday API HTTP 403 -> degrades gracefully and still fetches official archive
        store_deg = _make_mini_store(tmp_path / "deg", last_date="2026-12-18")
        dec21_zip = _make_udiff_zip_bytes(date(2026, 12, 21), close_price=1444.0)
        with NSEBhavcopyFetcher() as fetcher_deg:

            def fake_req_403_hol(url: str, **_kwargs: object) -> FetchResponse:
                if url == bhavcopy_mod.NSE_HOME_URL:
                    return FetchResponse(status_code=200, content=b"ok", content_type="text/html")
                if url == bhavcopy_mod.NSE_HOLIDAY_API_URL:
                    return FetchResponse(status_code=403, content=b"blocked")
                if "BhavCopy_NSE_CM_0_0_0_20261221" in url:
                    return FetchResponse(
                        status_code=200, content=dec21_zip, content_type="application/zip"
                    )
                return FetchResponse(status_code=404, content=b"")

            with (
                patch.object(fetcher_deg, "_request_get", side_effect=fake_req_403_hol),
                patch.object(
                    bhavcopy_mod,
                    "_fetch_recent_indices_yfinance",
                    return_value=pd.DataFrame(columns=["symbol", *OHLCV_COLUMNS]),
                ),
            ):
                deg_res = sync_latest_bhavcopy(
                    store=store_deg,
                    now=datetime(2026, 12, 21, 17, 15, tzinfo=IST),
                    fetcher=fetcher_deg,
                    allow_yfinance_fallback=False,
                )

            assert deg_res["status"] == "ok"
            assert deg_res["source"] == "nse_bhavcopy"
            assert deg_res["official_bhavcopy_latest_date"] == "2026-12-21"

        # 4. Explicit target_date on a special Saturday session bypasses weekend & holiday checks
        store_sat = _make_mini_store(tmp_path / "sat", last_date="2026-01-30")
        sat_budget = date(2026, 1, 31)  # Saturday
        sat_zip = _make_udiff_zip_bytes(sat_budget, close_price=1488.0)
        with NSEBhavcopyFetcher() as fetcher_sat:
            seen_hol = False

            def fake_req_sat(url: str, **_kwargs: object) -> FetchResponse:
                nonlocal seen_hol
                if url == bhavcopy_mod.NSE_HOLIDAY_API_URL:
                    seen_hol = True
                if url == bhavcopy_mod.NSE_HOME_URL:
                    return FetchResponse(status_code=200, content=b"ok", content_type="text/html")
                if "BhavCopy_NSE_CM_0_0_0_20260131" in url:
                    return FetchResponse(
                        status_code=200, content=sat_zip, content_type="application/zip"
                    )
                return FetchResponse(status_code=404, content=b"")

            with (
                patch.object(fetcher_sat, "_request_get", side_effect=fake_req_sat),
                patch.object(
                    bhavcopy_mod,
                    "_fetch_recent_indices_yfinance",
                    return_value=pd.DataFrame(columns=["symbol", *OHLCV_COLUMNS]),
                ),
            ):
                sat_res = sync_latest_bhavcopy(
                    store=store_sat,
                    target_date=sat_budget,
                    now=datetime(2026, 1, 31, 18, 0, tzinfo=IST),
                    fetcher=fetcher_sat,
                    allow_yfinance_fallback=False,
                )

            assert seen_hol is False
            assert sat_res["status"] == "ok"
            assert sat_res["source"] == "nse_bhavcopy"
            assert sat_res["official_bhavcopy_latest_date"] == "2026-01-31"

    def test_bounded_polling_404_to_200_and_403_reset_and_no_fallback_not_ready(
        self, tmp_path: Path
    ) -> None:
        # 1. Poll 404 -> 404 -> 200 succeeds within wait_seconds
        store = _make_mini_store(tmp_path / "poll", last_date="2026-12-18")
        target = date(2026, 12, 21)
        valid_zip = _make_udiff_zip_bytes(target, close_price=1525.0)
        archive_calls = 0

        with NSEBhavcopyFetcher() as fetcher:

            def fake_req(url: str, **_kwargs: object) -> FetchResponse:
                nonlocal archive_calls
                if url == bhavcopy_mod.NSE_HOME_URL:
                    return FetchResponse(status_code=200, content=b"ok", content_type="text/html")
                if url == bhavcopy_mod.NSE_HOLIDAY_API_URL:
                    return FetchResponse(
                        status_code=200, content=b'{"CM": []}', content_type="application/json"
                    )
                if "BhavCopy_NSE_CM_0_0_0_20261221" in url:
                    if "nsearchives.nseindia.com" in url:
                        archive_calls += 1
                    if archive_calls >= 3:
                        return FetchResponse(
                            status_code=200, content=valid_zip, content_type="application/zip"
                        )
                    return FetchResponse(status_code=404, content=b"")
                return FetchResponse(status_code=404, content=b"")

            fake_clock = [0.0]
            sleeps: list[float] = []

            def fake_sleep(sec: float) -> None:
                sleeps.append(sec)
                fake_clock[0] += sec

            with (
                patch.object(fetcher, "_request_get", side_effect=fake_req),
                patch.object(bhavcopy_mod.time, "monotonic", side_effect=lambda: fake_clock[0]),
                patch.object(bhavcopy_mod.time, "sleep", side_effect=fake_sleep),
                patch.object(
                    bhavcopy_mod,
                    "_fetch_recent_indices_yfinance",
                    return_value=pd.DataFrame(columns=["symbol", *OHLCV_COLUMNS]),
                ),
            ):
                res = sync_latest_bhavcopy(
                    store=store,
                    now=datetime(2026, 12, 21, 16, 40, tzinfo=IST),
                    fetcher=fetcher,
                    allow_yfinance_fallback=False,
                    wait_seconds=300,
                    poll_interval_seconds=30,
                )

        assert archive_calls == 3
        assert len(sleeps) == 2
        assert res["status"] == "ok"
        assert res["source"] == "nse_bhavcopy"
        assert res["official_bhavcopy_latest_date"] == "2026-12-21"
        assert store.get_ohlcv("RELIANCE", "1D", bars=1).iloc[0]["close"] == pytest.approx(1525.0)

        # 2. Persistent 404 with allow_yfinance_fallback=False -> status="not_ready", zero DB writes
        store_nr = _make_mini_store(tmp_path / "nr", last_date="2026-12-18")
        mtime_before = store_nr.ohlcv_1d_path.stat().st_mtime_ns
        with NSEBhavcopyFetcher() as fetcher_nr:

            def fake_always_404(url: str, **_kwargs: object) -> FetchResponse:
                if url == bhavcopy_mod.NSE_HOME_URL:
                    return FetchResponse(status_code=200, content=b"ok", content_type="text/html")
                if url == bhavcopy_mod.NSE_HOLIDAY_API_URL:
                    return FetchResponse(
                        status_code=200, content=b'{"CM": []}', content_type="application/json"
                    )
                return FetchResponse(status_code=404, content=b"")

            nr_clock = [0.0]

            def nr_sleep(sec: float) -> None:
                nr_clock[0] += sec

            with (
                patch.object(fetcher_nr, "_request_get", side_effect=fake_always_404),
                patch.object(bhavcopy_mod.time, "monotonic", side_effect=lambda: nr_clock[0]),
                patch.object(bhavcopy_mod.time, "sleep", side_effect=nr_sleep),
                patch("yfinance.download") as mock_yf,
            ):
                nr_res = sync_latest_bhavcopy(
                    store=store_nr,
                    now=datetime(2026, 12, 21, 16, 40, tzinfo=IST),
                    fetcher=fetcher_nr,
                    allow_yfinance_fallback=False,
                    wait_seconds=60,
                    poll_interval_seconds=25,
                )

        assert nr_res["status"] == "not_ready"
        assert nr_res["source"] == "none"
        assert nr_res["already_up_to_date"] is False
        assert nr_res["updated_symbols"] == 0
        assert store_nr.ohlcv_1d_path.stat().st_mtime_ns == mtime_before
        mock_yf.assert_not_called()

        # 3. Poll 403 -> reset_session + exponential backoff -> 200 succeeds
        store_403 = _make_mini_store(tmp_path / "retry403", last_date="2026-12-18")
        calls_403 = 0
        with NSEBhavcopyFetcher() as fetcher_403:

            def fake_403_then_200(url: str, **_kwargs: object) -> FetchResponse:
                nonlocal calls_403
                if url == bhavcopy_mod.NSE_HOME_URL:
                    return FetchResponse(status_code=200, content=b"ok", content_type="text/html")
                if url == bhavcopy_mod.NSE_HOLIDAY_API_URL:
                    return FetchResponse(
                        status_code=200, content=b'{"CM": []}', content_type="application/json"
                    )
                if "BhavCopy_NSE_CM_0_0_0_20261221" in url:
                    if "nsearchives.nseindia.com" in url:
                        calls_403 += 1
                    if calls_403 == 1:
                        return FetchResponse(status_code=403, content=b"blocked")
                    return FetchResponse(
                        status_code=200, content=valid_zip, content_type="application/zip"
                    )
                return FetchResponse(status_code=404, content=b"")

            clock_403 = [0.0]

            def sleep_403(sec: float) -> None:
                clock_403[0] += sec

            with (
                patch.object(fetcher_403, "_request_get", side_effect=fake_403_then_200),
                patch.object(
                    fetcher_403, "reset_session", wraps=fetcher_403.reset_session
                ) as spy_reset,
                patch.object(bhavcopy_mod.time, "monotonic", side_effect=lambda: clock_403[0]),
                patch.object(bhavcopy_mod.time, "sleep", side_effect=sleep_403),
                patch.object(
                    bhavcopy_mod,
                    "_fetch_recent_indices_yfinance",
                    return_value=pd.DataFrame(columns=["symbol", *OHLCV_COLUMNS]),
                ),
            ):
                res_403 = sync_latest_bhavcopy(
                    store=store_403,
                    now=datetime(2026, 12, 21, 16, 40, tzinfo=IST),
                    fetcher=fetcher_403,
                    allow_yfinance_fallback=False,
                    wait_seconds=120,
                    poll_interval_seconds=10,
                )

        assert calls_403 == 2
        assert spy_reset.call_count >= 1
        assert res_403["status"] == "ok"
        assert res_403["source"] == "nse_bhavcopy"
        assert res_403["official_bhavcopy_latest_date"] == "2026-12-21"

    def test_official_nse_upgrades_prior_yfinance_fallback_and_preserves_monotonic_meta(
        self, tmp_path: Path
    ) -> None:
        store = _make_mini_store(tmp_path, last_date="2026-12-14")
        empty_bars = pd.DataFrame(columns=["symbol", *OHLCV_COLUMNS])
        idx_dates = pd.to_datetime(["2026-12-14", "2026-12-15"])

        def fake_yf_download(tickers: object, **_kwargs: object) -> pd.DataFrame:
            if isinstance(tickers, list):
                cols = pd.MultiIndex.from_product(
                    [tickers, ["Open", "High", "Low", "Close", "Volume"]]
                )
                data = []
                for row_i in range(2):
                    vals: list[float] = []
                    for _ in tickers:
                        vals.extend(
                            [150.0 + row_i, 155.0 + row_i, 149.0 + row_i, 154.0 + row_i, 500_000.0]
                        )
                    data.append(vals)
                return pd.DataFrame(data, index=idx_dates, columns=cols)
            return pd.DataFrame(
                {
                    "Open": [26000.0, 26100.0],
                    "High": [26150.0, 26250.0],
                    "Low": [25950.0, 26050.0],
                    "Close": [26100.0, 26200.0],
                    "Volume": [0.0, 0.0],
                },
                index=idx_dates,
            )

        # Step 1: Fallback sync writes 2026-12-15 with close=155.0 (no official_bhavcopy_latest_date)
        fallback_fetcher = MagicMock()
        fallback_fetcher.fetch_date.return_value = empty_bars
        fallback_fetcher.fetch_nse_indices_latest.return_value = empty_bars
        fallback_fetcher.fetch_nse_index_history.return_value = pd.DataFrame(columns=OHLCV_COLUMNS)

        with patch("yfinance.download", side_effect=fake_yf_download):
            fb_res = sync_latest_bhavcopy(
                store=store,
                now=datetime(2026, 12, 15, 20, 15, tzinfo=IST),
                fetcher=fallback_fetcher,
                allow_yfinance_fallback=True,
            )
        assert fb_res["source"] == "yfinance_fallback"
        assert fb_res["latest_date"] == "2026-12-15"
        assert store.get_meta(OFFICIAL_BHAVCOPY_META_KEY) is None
        assert store.get_ohlcv("RELIANCE", "1D", bars=1).iloc[0]["close"] == pytest.approx(155.0)

        # Step 2: Later run when official NSE Bhavcopy lands MUST upgrade 2026-12-15 (close=161.25)
        official_rows = pd.DataFrame(
            [
                {
                    "symbol": "RELIANCE",
                    "timestamp": pd.Timestamp("2026-12-15"),
                    "open": 152.0,
                    "high": 162.0,
                    "low": 151.0,
                    "close": 161.25,
                    "volume": 8_000_000.0,
                },
                {
                    "symbol": "GOLDBEES",
                    "timestamp": pd.Timestamp("2026-12-15"),
                    "open": 75.0,
                    "high": 76.5,
                    "low": 74.8,
                    "close": 76.1,
                    "volume": 900_000.0,
                },
            ],
            columns=["symbol", *OHLCV_COLUMNS],
        )
        official_fetcher = MagicMock()
        official_fetcher.fetch_date.return_value = official_rows
        official_fetcher.fetch_nse_indices_latest.return_value = empty_bars
        official_fetcher.fetch_nse_index_history.return_value = pd.DataFrame(columns=OHLCV_COLUMNS)

        with patch.object(
            bhavcopy_mod,
            "_fetch_recent_indices_yfinance",
            return_value=empty_bars,
        ):
            upg_res = sync_latest_bhavcopy(
                store=store,
                now=datetime(2026, 12, 15, 21, 0, tzinfo=IST),
                fetcher=official_fetcher,
                allow_yfinance_fallback=False,
            )

        assert upg_res["status"] == "ok"
        assert upg_res["source"] == "nse_bhavcopy"
        assert upg_res["already_up_to_date"] is False
        assert upg_res["official_bhavcopy_latest_date"] == "2026-12-15"
        assert store.get_meta(OFFICIAL_BHAVCOPY_META_KEY) == "2026-12-15"
        assert store.get_ohlcv("RELIANCE", "1D", bars=1).iloc[0]["close"] == pytest.approx(161.25)

        # Step 3: Subsequent automated run is now a clean idempotent no-op
        official_fetcher.fetch_date.reset_mock()
        noop_res = sync_latest_bhavcopy(
            store=store,
            now=datetime(2026, 12, 15, 21, 15, tzinfo=IST),
            fetcher=official_fetcher,
            allow_yfinance_fallback=False,
        )
        assert noop_res["already_up_to_date"] is True
        official_fetcher.fetch_date.assert_not_called()

        # Step 4: Older manual target_date backfill does NOT downgrade official_bhavcopy_latest_date
        old_rows = pd.DataFrame(
            [
                {
                    "symbol": "RELIANCE",
                    "timestamp": pd.Timestamp("2026-12-10"),
                    "open": 100.0,
                    "high": 105.0,
                    "low": 99.0,
                    "close": 104.0,
                    "volume": 1_000_000.0,
                }
            ],
            columns=["symbol", *OHLCV_COLUMNS],
        )
        official_fetcher.fetch_date.return_value = old_rows
        with patch.object(
            bhavcopy_mod,
            "_fetch_recent_indices_yfinance",
            return_value=empty_bars,
        ):
            backfill_res = sync_latest_bhavcopy(
                store=store,
                target_date=date(2026, 12, 10),
                now=datetime(2026, 12, 15, 21, 20, tzinfo=IST),
                fetcher=official_fetcher,
                allow_yfinance_fallback=False,
            )
        assert backfill_res["source"] == "nse_bhavcopy"
        assert store.get_meta(OFFICIAL_BHAVCOPY_META_KEY) == "2026-12-15"

    def test_export_static_cli_flags_and_skip_export_if_unchanged(self, tmp_path: Path) -> None:
        store = _make_mini_store(tmp_path, last_date="2026-12-18")
        store.set_meta(OFFICIAL_BHAVCOPY_META_KEY, "2026-12-18")
        out_dir = tmp_path / "static-out"
        summary_path = tmp_path / "export_summary.json"

        captured_bhav_kwargs: dict[str, object] = {}
        captured_hourly_kwargs: dict[str, object] = {}

        def fake_sync_bhav(**kwargs: object) -> dict[str, object]:
            captured_bhav_kwargs.update(kwargs)
            return {
                "status": "not_ready",
                "source": "none",
                "already_up_to_date": False,
                "updated_symbols": 0,
                "rows_upserted": 0,
                "latest_date": "2026-12-18",
                "official_bhavcopy_latest_date": "2026-12-18",
                "message": "Not ready yet.",
            }

        def fake_sync_hourly(**kwargs: object) -> dict[str, object]:
            captured_hourly_kwargs.update(kwargs)
            return {
                "status": "skipped_market_hours",
                "updated_symbols": 0,
                "new_bars": 0,
                "message": "Skipped during market hours.",
            }

        with (
            patch.object(export_static_mod, "sync_latest_bhavcopy", side_effect=fake_sync_bhav),
            patch.object(export_static_mod, "sync_recent_hourly", side_effect=fake_sync_hourly),
        ):
            export_static_mod.main(
                [
                    "--out",
                    str(out_dir),
                    "--db-dir",
                    str(store.db_dir),
                    "--refresh-bhavcopy",
                    "--refresh-hourly",
                    "--target-date",
                    "2026-12-21",
                    "--force-bhavcopy",
                    "--wait-bhavcopy-seconds",
                    "600",
                    "--poll-interval-seconds",
                    "45",
                    "--no-yfinance-fallback",
                    "--skip-hourly-during-market",
                    "--skip-export-if-unchanged",
                    "--summary-json",
                    str(summary_path),
                ]
            )

        assert captured_bhav_kwargs["target_date"] == date(2026, 12, 21)
        assert captured_bhav_kwargs["force"] is True
        assert captured_bhav_kwargs["wait_seconds"] == 600
        assert captured_bhav_kwargs["poll_interval_seconds"] == 45
        assert captured_bhav_kwargs["allow_yfinance_fallback"] is False
        assert captured_hourly_kwargs["skip_during_market_hours"] is True

        # Export was skipped cleanly (no meta.json written), while summary JSON was written
        assert not (out_dir / "meta.json").exists()
        assert summary_path.exists()
        doc = json.loads(summary_path.read_text())
        assert doc["db_updated"] is False
        assert doc["export_skipped"] is True
        assert doc["latest_date"] == "2026-12-18"
        assert doc["official_bhavcopy_latest_date"] == "2026-12-18"
        assert doc["bhavcopy"]["status"] == "not_ready"
        assert doc["hourly"]["status"] == "skipped_market_hours"

        # When DB updates occur, --skip-export-if-unchanged still exports the full static bundle
        def fake_sync_bhav_updated(**kwargs: object) -> dict[str, object]:
            target_store = kwargs["store"]
            assert isinstance(target_store, MarketDataStore)
            target_store.set_meta(OFFICIAL_BHAVCOPY_META_KEY, "2026-12-21")
            return {
                "status": "ok",
                "source": "nse_bhavcopy",
                "already_up_to_date": False,
                "updated_symbols": 4,
                "rows_upserted": 4,
                "latest_date": "2026-12-21",
                "official_bhavcopy_latest_date": "2026-12-21",
                "message": "Synced official NSE Bhavcopy.",
            }

        summary_path_2 = tmp_path / "export_summary_updated.json"
        with (
            patch.object(
                export_static_mod, "sync_latest_bhavcopy", side_effect=fake_sync_bhav_updated
            ),
            patch.object(export_static_mod, "sync_recent_hourly", side_effect=fake_sync_hourly),
        ):
            summary_updated = export_static_bundle(
                out_dir=out_dir,
                db_dir=store.db_dir,
                refresh_bhavcopy=True,
                refresh_hourly=True,
                skip_export_if_unchanged=True,
                summary_json=summary_path_2,
            )

        assert summary_updated["db_updated"] is True
        assert summary_updated["export_skipped"] is False
        assert summary_updated["official_bhavcopy_latest_date"] == "2026-12-21"
        assert (out_dir / "meta.json").exists()
        assert (out_dir / "bootstrap.json").exists()


def _make_fundamentals_test_store(
    tmp_path: Path,
    *,
    last_date: str = "2026-12-18",
    reliance_close: float = 1320.0,
    hdfcbank_close: float = 800.0,
) -> MarketDataStore:
    """Build an isolated MarketDataStore with equities, bank, REITs, ETF, and index."""
    store = MarketDataStore(db_dir=tmp_path / "db")
    store.save_universe_symbols(
        [
            {
                "symbol": "NIFTY 50",
                "name": "Nifty 50",
                "sector": "Benchmark Index",
                "industry": "Benchmark Index",
                "asset_type": "index",
                "isin": "",
                "yf_ticker": "^NSEI",
            },
            {
                "symbol": "GOLDBEES",
                "name": "Nippon India ETF Gold BeES",
                "sector": "Gold ETF",
                "industry": "Gold ETF",
                "asset_type": "stock",
                "isin": "INF204KB17I5",
                "yf_ticker": "GOLDBEES.NS",
            },
            {
                "symbol": "RELIANCE",
                "name": "Reliance Industries Ltd.",
                "sector": "Oil Gas & Consumable Fuels",
                "industry": "Oil Gas & Consumable Fuels",
                "asset_type": "stock",
                "isin": "INE002A01018",
                "yf_ticker": "RELIANCE.NS",
            },
            {
                "symbol": "HDFCBANK",
                "name": "HDFC Bank Ltd.",
                "sector": "Financial Services",
                "industry": "Financial Services",
                "asset_type": "stock",
                "isin": "INE040A01034",
                "yf_ticker": "HDFCBANK.NS",
            },
            {
                "symbol": "EMBASSY",
                "name": "Embassy Office Parks REIT",
                "sector": "Realty",
                "industry": "Realty",
                "asset_type": "stock",
                "isin": "INE041025011",
                "yf_ticker": "EMBASSY.NS",
            },
            {
                "symbol": "BIRET",
                "name": "Brookfield India Real Estate Trust",
                "sector": "Realty",
                "industry": "Realty",
                "asset_type": "stock",
                "isin": "INE0FDU25010",
                "yf_ticker": "BIRET.NS",
            },
            {
                "symbol": "UNPOPULATED",
                "name": "Unpopulated Equity Ltd.",
                "sector": "Capital Goods",
                "industry": "Capital Goods",
                "asset_type": "stock",
                "isin": "INE999A01019",
                "yf_ticker": "UNPOPULATED.NS",
            },
        ]
    )

    def _df_ending_at(target_close: float, seed: int) -> pd.DataFrame:
        df = _make_synthetic_ohlcv(80, start="2026-08-01", seed=seed)
        df["timestamp"] = pd.bdate_range(end=last_date, periods=len(df))
        ratio = target_close / float(df["close"].iloc[-1])
        for col in ("open", "high", "low", "close"):
            df[col] = df[col] * ratio
        df.loc[df.index[-1], "close"] = target_close
        df.loc[df.index[-1], "high"] = max(float(df["high"].iloc[-1]), target_close)
        df.loc[df.index[-1], "low"] = min(float(df["low"].iloc[-1]), target_close)
        return df

    daily_map = {
        "NIFTY 50": _df_ending_at(25000.0, seed=1),
        "GOLDBEES": _df_ending_at(76.0, seed=2),
        "RELIANCE": _df_ending_at(reliance_close, seed=3),
        "HDFCBANK": _df_ending_at(hdfcbank_close, seed=4),
        "EMBASSY": _df_ending_at(410.0, seed=5),
        "BIRET": _df_ending_at(310.0, seed=6),
        "UNPOPULATED": _df_ending_at(500.0, seed=7),
    }
    hourly_map: dict[str, pd.DataFrame] = {}
    for idx, sym in enumerate(daily_map, start=1):
        df_h = _make_synthetic_ohlcv(60, start="2026-10-01", seed=100 + idx)
        df_h["timestamp"] = pd.date_range("2026-12-01 09:15:00", periods=60, freq="h")
        hourly_map[sym] = df_h

    store.save_daily_dataset(daily_map)
    store.save_hourly_dataset(hourly_map)
    return store


class TestFundamentalsNormalizationAndGuards:
    def test_yfinance_unit_normalization_and_dividend_fallbacks(self) -> None:
        sym_row = {
            "symbol": "RELIANCE",
            "name": "Reliance Industries Ltd.",
            "sector": "Oil Gas & Consumable Fuels",
            "industry": "Oil Gas & Consumable Fuels",
            "asset_type": "stock",
            "isin": "INE002A01018",
        }
        info = {
            "quoteType": "EQUITY",
            "currency": "INR",
            "financialCurrency": "INR",
            "sector": "Energy",  # US Yahoo taxonomy must NOT override canonical NSE sector
            "industry": "Oil & Gas Refining & Marketing",
            "longBusinessSummary": "Reliance Industries operates across energy, retail, and telecom.",
            "city": "Mumbai",
            "country": "India",
            "website": "https://www.ril.com",
            "currentPrice": 1240.5,
            "marketCap": 16_719_452_000_000,
            "trailingPE": 20.334,
            "priceToBook": 1.772,
            "returnOnEquity": 0.08759,
            "debtToEquity": 44.325,
            "dividendYield": 0.48,
            "trailingAnnualDividendYield": 0.0,
            "trailingEps": 60.781,
            "profitMargins": 0.06848,
        }
        rec = normalize_yfinance_fundamentals(sym_row, info, updated_at="2026-12-20T02:40:00Z")
        assert rec.symbol == "RELIANCE"
        assert rec.instrument_type == "equity"
        assert rec.sector == "Oil Gas & Consumable Fuels"
        assert rec.industry == "Oil & Gas Refining & Marketing"
        assert rec.headquarters == "Mumbai, India"
        assert rec.website == "https://www.ril.com"
        assert rec.market_cap_cr == pytest.approx(1_671_945.2)
        assert rec.pe_ratio == pytest.approx(20.33)
        assert rec.pb_ratio == pytest.approx(1.77)
        assert rec.roe_pct == pytest.approx(8.76)
        assert rec.debt_to_equity == pytest.approx(0.44)
        assert rec.dividend_yield_pct == pytest.approx(0.48)
        assert rec.eps_ttm == pytest.approx(60.78)
        assert rec.profit_margin_pct == pytest.approx(6.85)
        assert rec.ref_price == pytest.approx(1240.5)
        assert rec.source == "yfinance"
        assert "ref_price" not in rec.to_public_dict()
        assert rec.to_db_row()["ref_price"] == pytest.approx(1240.5)

        # Fallback 1: dividendRate / currentPrice * 100 when dividendYield is missing
        rec_rate = normalize_yfinance_fundamentals(
            sym_row,
            {
                "currency": "INR",
                "currentPrice": 1000.0,
                "dividendRate": 15.0,
                "trailingPE": 18.0,
            },
        )
        assert rec_rate.dividend_yield_pct == pytest.approx(1.5)

        # Fallback 2: legacy decimal dividendYield corrected when 100x smaller than dividendRate/price
        rec_legacy_dec = normalize_yfinance_fundamentals(
            sym_row,
            {
                "currency": "INR",
                "currentPrice": 1000.0,
                "dividendRate": 12.0,
                "dividendYield": 0.012,
                "trailingPE": 18.0,
            },
        )
        assert rec_legacy_dec.dividend_yield_pct == pytest.approx(1.2)

        # Fallback 3: trailingAnnualDividendYield * 100 when dividendYield and dividendRate absent
        rec_trailing = normalize_yfinance_fundamentals(
            sym_row,
            {
                "currency": "INR",
                "currentPrice": 500.0,
                "trailingAnnualDividendYield": 0.0723,
                "trailingPE": 15.0,
            },
        )
        assert rec_trailing.dividend_yield_pct == pytest.approx(7.23)

        # Reject absurd trailingAnnualDividendYield (> 0.50), negative/absurd P/E & P/B, non-finite floats
        rec_bad = normalize_yfinance_fundamentals(
            sym_row,
            {
                "currency": "INR",
                "currentPrice": 500.0,
                "marketCap": 100_000_000_000,
                "trailingPE": -12.4,
                "priceToBook": 999.0,
                "returnOnEquity": float("nan"),
                "debtToEquity": -10.0,
                "dividendYield": 85.0,
                "trailingAnnualDividendYield": 0.9,
                "profitMargins": float("inf"),
            },
        )
        assert rec_bad.market_cap_cr == pytest.approx(10_000.0)
        assert rec_bad.pe_ratio is None
        assert rec_bad.pb_ratio is None
        assert rec_bad.roe_pct is None
        assert rec_bad.debt_to_equity is None
        assert rec_bad.dividend_yield_pct is None
        assert rec_bad.profit_margin_pct is None

        rec_absurd_pe = normalize_yfinance_fundamentals(
            sym_row,
            {"currency": "INR", "marketCap": 50_000_000_000, "trailingPE": 5001.0},
        )
        assert rec_absurd_pe.pe_ratio is None

        # Bank omitting debtToEquity preserves None (never coerces to 0)
        bank_row = {
            "symbol": "HDFCBANK",
            "name": "HDFC Bank Ltd.",
            "sector": "Financial Services",
            "industry": "Financial Services",
            "asset_type": "stock",
            "isin": "INE040A01034",
        }
        rec_bank = normalize_yfinance_fundamentals(
            bank_row,
            {
                "currency": "INR",
                "currentPrice": 1682.1,
                "marketCap": 13_405_565_000_000,
                "trailingPE": 19.0,
                "priceToBook": 2.2,
                "returnOnEquity": 0.1101,
                "debtToEquity": None,
                "dividendYield": 1.48,
                "trailingEps": 45.7,
                "profitMargins": 0.2653,
            },
        )
        assert rec_bank.debt_to_equity is None
        assert rec_bank.roe_pct == pytest.approx(11.01)

    def test_usd_financial_currency_adr_safety_infy(self) -> None:
        infy_row = {
            "symbol": "INFY",
            "name": "Infosys Ltd.",
            "sector": "Information Technology",
            "industry": "Information Technology",
            "asset_type": "stock",
            "isin": "INE009A01021",
        }
        infy_info = {
            "quoteType": "EQUITY",
            "currency": "INR",
            "financialCurrency": "USD",
            "industry": "Information Technology Services",
            "longBusinessSummary": "Infosys Limited provides consulting and IT services worldwide.",
            "city": "Bengaluru",
            "country": "India",
            "website": "https://www.infosys.com",
            "currentPrice": 1115.3,
            "marketCap": 4_516_486_000_000,
            "trailingPE": 14.80,
            "priceToBook": 4.63,
            "returnOnEquity": 0.2995,
            "debtToEquity": 8.567,
            "dividendYield": 4.75,
            "trailingEps": 75.36,
            "profitMargins": 0.1622,
            # USD-distorted Yahoo fields (~85x inflated) must never enter FundamentalRecord
            "priceToSalesTrailing12Months": 221.76,
            "enterpriseToEbitda": 921.42,
            "totalRevenue": 19_000_000_000,
            "totalDebt": 900_000_000,
        }
        rec = normalize_yfinance_fundamentals(infy_row, infy_info)
        pub = rec.to_public_dict()
        assert rec.market_cap_cr == pytest.approx(451_648.6)
        assert rec.eps_ttm == pytest.approx(75.36)
        assert rec.pe_ratio == pytest.approx(14.8)
        assert rec.pb_ratio == pytest.approx(4.63)
        assert rec.roe_pct == pytest.approx(29.95)
        assert rec.debt_to_equity == pytest.approx(0.09)
        assert rec.dividend_yield_pct == pytest.approx(4.75)
        assert rec.profit_margin_pct == pytest.approx(16.22)
        assert "priceToSalesTrailing12Months" not in pub
        assert "enterpriseToEbitda" not in pub
        assert "totalRevenue" not in pub

        # If trading currency itself is USD (non-INR listing), currency-denominated fields stay None
        non_inr = normalize_yfinance_fundamentals(
            infy_row,
            {
                "currency": "USD",
                "currentPrice": 18.5,
                "marketCap": 75_000_000_000,
                "trailingEps": 0.90,
                "trailingPE": 20.5,
                "returnOnEquity": 0.2995,
            },
        )
        assert non_inr.market_cap_cr is None
        assert non_inr.eps_ttm is None
        assert non_inr.ref_price is None
        assert non_inr.pe_ratio == pytest.approx(20.5)
        assert non_inr.roe_pct == pytest.approx(29.95)

    def test_instrument_classification_equity_reit_etf_index(self) -> None:
        assert (
            classify_instrument_type("stock", "INE002A01018", "Oil Gas & Consumable Fuels", "Reliance Industries Ltd.")
            == "equity"
        )
        # REITs via 1-based ISIN positions 8-9 (isin[7:9] == "25") and via name
        assert classify_instrument_type("stock", "INE041025011", "Realty", "Embassy Office Parks") == "reit"
        assert classify_instrument_type("stock", "INE0FDU25010", "Realty", "Brookfield India") == "reit"
        assert classify_instrument_type("stock", "INE2OVN25015", "Realty", "Bagmane") == "reit"
        assert classify_instrument_type("stock", "", "Realty", "Mindspace Business Parks REIT") == "reit"
        # ETF via ISIN prefix INF or Gold ETF sector
        assert classify_instrument_type("stock", "INF204KB17I5", "Gold ETF", "Nippon India ETF Gold BeES") == "etf"
        assert classify_instrument_type("stock", "INF109K01Z48", "Financial Services", "Nifty BeES") == "etf"
        assert classify_instrument_type("stock", "", "Gold ETF", "Gold Fund") == "etf"
        # Index via asset_type == "index"
        assert classify_instrument_type("index", "", "Benchmark Index", "Nifty 50") == "index"

        # Normalizer always returns metadata_only with null metrics for ETF and Index
        etf_rec = normalize_yfinance_fundamentals(
            {
                "symbol": "GOLDBEES",
                "name": "Nippon India ETF Gold BeES",
                "sector": "Gold ETF",
                "industry": "Gold ETF",
                "asset_type": "stock",
                "isin": "INF204KB17I5",
            },
            {"currency": "INR", "marketCap": 100_000_000_000, "trailingPE": 15.0},
        )
        assert etf_rec.instrument_type == "etf"
        assert etf_rec.source == "metadata_only"
        assert etf_rec.market_cap_cr is None
        assert etf_rec.pe_ratio is None

    def test_trim_business_summary_sentence_boundary_and_url_validation(self) -> None:
        assert trim_business_summary(None) is None
        assert trim_business_summary("   ") is None
        short = "Reliance Industries operates refining and telecom."
        assert trim_business_summary(short) == short

        # Multi-sentence text exceeding 560 chars must end cleanly on a sentence boundary
        # and must not break prematurely at abbreviations like "Ltd." or "Inc."
        s1 = (
            "Acme Global Holdings Ltd. designs industrial automation platforms for energy, "
            "logistics, and manufacturing facilities across India and Southeast Asia."
        )
        s2 = (
            "Its engineering division collaborates with Precision Robotics Inc. to supply "
            "power-grid switchgear, smart metering telemetry, and predictive maintenance software."
        )
        s3 = (
            "The company also operates five domestic fabrication centers in Pune, Chennai, "
            "and Bengaluru serving utility and railway infrastructure projects."
        )
        s4 = (
            "Founded in 1984 and headquartered in Mumbai, the group maintains long-term "
            "service contracts with public-sector enterprises and private industrial parks worldwide."
        )
        long_text = f"{s1} {s2} {s3} {s4}"
        assert len(long_text) > DEFAULT_SUMMARY_MAX_CHARS
        trimmed = trim_business_summary(long_text, max_chars=DEFAULT_SUMMARY_MAX_CHARS)
        assert trimmed is not None
        assert len(trimmed) <= DEFAULT_SUMMARY_MAX_CHARS
        assert trimmed.endswith(".")
        assert trimmed == f"{s1} {s2} {s3}"

        # Single massive sentence with no sentence break falls back to clean word boundary
        run_on = " ".join(f"industrialword{i}" for i in range(60))
        trimmed_run_on = trim_business_summary(run_on, max_chars=200)
        assert trimmed_run_on is not None
        assert len(trimmed_run_on) <= 200
        assert trimmed_run_on.endswith("…")
        last_word = trimmed_run_on[:-1].split()[-1]
        assert last_word in run_on.split()

        # Website URL scheme validation
        assert validate_website_url("https://www.ril.com") == "https://www.ril.com"
        assert validate_website_url("http://example.co.in/investors") == "http://example.co.in/investors"
        assert validate_website_url("javascript:alert(1)") is None
        assert validate_website_url("JAVASCRIPT:void(0)") is None
        assert validate_website_url("data:text/html,<script>alert(1)</script>") is None
        assert validate_website_url("ftp://files.example.com") is None
        assert validate_website_url("www.ril.com") is None
        assert validate_website_url("https://localhost") is None
        assert validate_website_url("https://bad host.com") is None
        assert validate_website_url("") is None
        assert validate_website_url(None) is None

        # End-to-end check inside normalizer rejects javascript: URL
        rec_xss = normalize_yfinance_fundamentals(
            {
                "symbol": "TESTCO",
                "name": "Test Co",
                "sector": "IT",
                "industry": "IT",
                "asset_type": "stock",
            },
            {
                "currency": "INR",
                "marketCap": 100_000_000_000,
                "website": "javascript:alert(document.cookie)",
            },
        )
        assert rec_xss.website is None

    def test_apply_price_adjustment_split_guard(self) -> None:
        base = FundamentalRecord(
            symbol="RELIANCE",
            name="Reliance Industries Ltd.",
            instrument_type="equity",
            sector="Oil Gas & Consumable Fuels",
            industry="Oil & Gas Refining & Marketing",
            market_cap_cr=100_000.0,
            pe_ratio=20.0,
            pb_ratio=2.0,
            roe_pct=12.5,
            debt_to_equity=0.45,
            dividend_yield_pct=1.10,
            eps_ttm=50.0,
            profit_margin_pct=8.4,
            ref_price=1000.0,
            source="yfinance",
            updated_at="2026-12-20T02:40:00Z",
        )

        # In-range scale = 1.10 (within [0.65, 1.50]) scales the 4 price-sensitive metrics
        scaled = apply_price_adjustment(base, last_close=1100.0, latest_date="2026-12-21")
        assert scaled.market_cap_cr == pytest.approx(110_000.0)
        assert scaled.pe_ratio == pytest.approx(22.0)
        assert scaled.pb_ratio == pytest.approx(2.2)
        assert scaled.dividend_yield_pct == pytest.approx(1.0)
        assert scaled.price_adjusted_date == "2026-12-21"
        # Non-price-sensitive ratios and original record stay untouched
        assert scaled.roe_pct == pytest.approx(12.5)
        assert scaled.debt_to_equity == pytest.approx(0.45)
        assert scaled.eps_ttm == pytest.approx(50.0)
        assert scaled.profit_margin_pct == pytest.approx(8.4)
        assert base.market_cap_cr == pytest.approx(100_000.0)
        assert base.price_adjusted_date is None

        # Exact guard boundaries (0.65 and 1.50) are allowed
        low_edge = apply_price_adjustment(base, last_close=650.0, latest_date="2026-12-21")
        assert low_edge.price_adjusted_date == "2026-12-21"
        assert low_edge.pe_ratio == pytest.approx(13.0)
        high_edge = apply_price_adjustment(base, last_close=1500.0, latest_date="2026-12-21")
        assert high_edge.price_adjusted_date == "2026-12-21"
        assert high_edge.pe_ratio == pytest.approx(30.0)

        # Outside range (2:1 stock split scale=0.50, or reverse split scale=1.60) skips scaling
        split_down = apply_price_adjustment(base, last_close=500.0, latest_date="2026-12-21")
        assert split_down.market_cap_cr == pytest.approx(100_000.0)
        assert split_down.pe_ratio == pytest.approx(20.0)
        assert split_down.pb_ratio == pytest.approx(2.0)
        assert split_down.dividend_yield_pct == pytest.approx(1.10)
        assert split_down.price_adjusted_date is None

        split_up = apply_price_adjustment(base, last_close=1600.0, latest_date="2026-12-21")
        assert split_up.market_cap_cr == pytest.approx(100_000.0)
        assert split_up.pe_ratio == pytest.approx(20.0)
        assert split_up.price_adjusted_date is None

        # Missing ref_price or index/etf instrument types never scale
        no_ref = apply_price_adjustment(
            FundamentalRecord(
                symbol="TEST",
                name="Test",
                pe_ratio=20.0,
                ref_price=None,
            ),
            last_close=1100.0,
            latest_date="2026-12-21",
        )
        assert no_ref.pe_ratio == pytest.approx(20.0)
        assert no_ref.price_adjusted_date is None

        idx_rec = FundamentalRecord(
            symbol="NIFTY 50",
            name="Nifty 50",
            instrument_type="index",
            pe_ratio=22.0,
            ref_price=24000.0,
            source="nse_index_archive",
        )
        idx_adj = apply_price_adjustment(idx_rec, last_close=25000.0, latest_date="2026-12-21")
        assert idx_adj.pe_ratio == pytest.approx(22.0)
        assert idx_adj.price_adjusted_date is None


class TestFundamentalsSyncStorageAndExport:
    def test_sync_bo_fallback_skips_etf_and_index_and_preserves_last_good_row(
        self, tmp_path: Path
    ) -> None:
        store = _make_fundamentals_test_store(tmp_path)
        queried_tickers: list[str] = []

        def fake_fetcher(ticker: str) -> dict[str, object] | None:
            queried_tickers.append(ticker)
            if ticker == "RELIANCE.NS":
                return {
                    "quoteType": "EQUITY",
                    "currency": "INR",
                    "industry": "Oil & Gas Refining & Marketing",
                    "longBusinessSummary": "Reliance Industries operates across energy, retail, and telecom.",
                    "city": "Mumbai",
                    "country": "India",
                    "website": "https://www.ril.com",
                    "currentPrice": 1200.0,
                    "marketCap": 16_000_000_000_000,
                    "trailingPE": 20.0,
                    "priceToBook": 1.8,
                    "returnOnEquity": 0.09,
                    "debtToEquity": 44.0,
                    "dividendYield": 0.50,
                    "trailingEps": 60.0,
                    "profitMargins": 0.07,
                }
            if ticker == "EMBASSY.NS":
                # Sparse MUTUALFUND payload forces automatic .BO retry
                return {
                    "quoteType": "MUTUALFUND",
                    "currency": "INR",
                    "marketCap": 350_000_000_000,
                    "trailingPE": 36.13,
                }
            if ticker == "EMBASSY.BO":
                return {
                    "quoteType": "EQUITY",
                    "currency": "INR",
                    "industry": "REIT - Office",
                    "longBusinessSummary": "Embassy Office Parks REIT owns Grade-A office parks in India.",
                    "city": "Bengaluru",
                    "country": "India",
                    "website": "https://www.embassyofficeparks.com",
                    "currentPrice": 400.0,
                    "marketCap": 400_352_000_000,
                    "trailingPE": 41.25,
                    "priceToBook": 1.94,
                    "returnOnEquity": 0.0458,
                    "debtToEquity": 118.977,
                    "dividendYield": 6.20,
                    "trailingEps": 10.24,
                    "profitMargins": 0.1949,
                }
            if ticker == "BIRET.NS":
                # Sparse payload without summary and fewer than 3 metrics forces .BO retry
                return {
                    "quoteType": "EQUITY",
                    "currency": "INR",
                    "marketCap": 218_665_000_000,
                    "trailingPE": 32.73,
                }
            if ticker == "BIRET.BO":
                return {
                    "quoteType": "EQUITY",
                    "currency": "INR",
                    "industry": "REIT - Office",
                    "longBusinessSummary": "Brookfield India Real Estate Trust manages commercial office campuses.",
                    "city": "Mumbai",
                    "country": "India",
                    "website": "https://www.brookfieldindiareit.in",
                    "currentPrice": 300.0,
                    "marketCap": 264_284_000_000,
                    "trailingPE": 39.51,
                    "priceToBook": 1.35,
                    "returnOnEquity": 0.0392,
                    "debtToEquity": 72.03,
                    "dividendYield": 7.16,
                    "trailingEps": 8.06,
                    "profitMargins": 0.1696,
                }
            return None

        res = sync_fundamentals(
            store=store,
            symbols=["NIFTY 50", "GOLDBEES", "RELIANCE", "EMBASSY", "BIRET"],
            fetch_index_archive=False,
            fetcher=fake_fetcher,
            max_workers=1,
        )
        assert res["status"] == "ok"
        assert res["yfinance_primary_count"] == 1
        assert res["yfinance_bo_fallback_count"] == 2
        assert res["failed_count"] == 0
        # ETF and Index must never hit Yahoo fetcher; RELIANCE must not retry .BO
        assert "GOLDBEES.NS" not in queried_tickers
        assert "^NSEI" not in queried_tickers
        assert "RELIANCE.BO" not in queried_tickers
        assert "EMBASSY.NS" in queried_tickers and "EMBASSY.BO" in queried_tickers
        assert "BIRET.NS" in queried_tickers and "BIRET.BO" in queried_tickers

        embassy = store.get_fundamentals("EMBASSY", apply_daily_price_scale=False)
        assert embassy is not None
        assert embassy.source == "yfinance_bo"
        assert embassy.instrument_type == "reit"
        assert embassy.roe_pct == pytest.approx(4.58)
        assert embassy.debt_to_equity == pytest.approx(1.19)
        assert embassy.dividend_yield_pct == pytest.approx(6.2)

        biret = store.get_fundamentals("BIRET", apply_daily_price_scale=False)
        assert biret is not None
        assert biret.source == "yfinance_bo"
        assert biret.instrument_type == "reit"
        assert biret.eps_ttm == pytest.approx(8.06)

        gold = store.get_fundamentals("GOLDBEES")
        assert gold is not None
        assert gold.instrument_type == "etf"
        assert gold.source == "metadata_only"

        nifty = store.get_fundamentals("NIFTY 50")
        assert nifty is not None
        assert nifty.instrument_type == "index"
        assert nifty.source == "metadata_only"

        # Fresh rows are skipped when stale_days=6 and force=False
        queried_tickers.clear()
        res_fresh = sync_fundamentals(
            store=store,
            symbols=["RELIANCE", "EMBASSY"],
            stale_days=6,
            force=False,
            fetch_index_archive=False,
            fetcher=fake_fetcher,
            max_workers=1,
        )
        assert res_fresh["skipped_fresh_count"] == 2
        assert queried_tickers == []

        # Preserve-last-good-row protection: make RELIANCE stale, then simulate transient Yahoo failure
        stale_ts = (datetime.now(UTC) - timedelta(days=10)).replace(microsecond=0).isoformat().replace("+00:00", "Z")
        existing_rel = store.get_fundamentals("RELIANCE", apply_daily_price_scale=False)
        assert existing_rel is not None
        stale_rel = FundamentalRecord(
            **{**existing_rel.__dict__, "updated_at": stale_ts}
        )
        store.save_fundamentals([stale_rel], update_sync_meta=False)

        def transient_error_fetcher(ticker: str) -> dict[str, object] | None:
            raise RuntimeError(f"Transient upstream timeout for {ticker}")

        res_fail = sync_fundamentals(
            store=store,
            symbols=["RELIANCE"],
            stale_days=6,
            fetch_index_archive=False,
            fetcher=transient_error_fetcher,
            max_workers=1,
        )
        assert res_fail["status"] == "partial"
        assert res_fail["preserved_existing_count"] == 1
        assert res_fail["failed_symbols"] == ["RELIANCE"]

        # Reload fresh store from SQLite to confirm the last good row survived untouched
        reloaded = MarketDataStore(db_dir=store.db_dir)
        kept = reloaded.get_fundamentals("RELIANCE", apply_daily_price_scale=False)
        assert kept is not None
        assert kept.source == "yfinance"
        assert kept.market_cap_cr == pytest.approx(1_600_000.0)
        assert kept.pe_ratio == pytest.approx(20.0)
        assert kept.summary == existing_rel.summary
        assert kept.updated_at == stale_ts

    def test_sync_rate_limit_retry_and_early_abort_after_consecutive_failures(
        self, tmp_path: Path
    ) -> None:
        # 1. Verify HTTP 429 exponential backoff retry succeeds cleanly
        store = _make_fundamentals_test_store(tmp_path / "retry")
        attempts = 0
        sleeps: list[float] = []

        def flaky_429_fetcher(ticker: str) -> dict[str, object] | None:
            nonlocal attempts
            attempts += 1
            if attempts == 1:
                raise RuntimeError("HTTP 429 Too Many Requests")
            return {
                "quoteType": "EQUITY",
                "currency": "INR",
                "currentPrice": 1200.0,
                "marketCap": 16_000_000_000_000,
                "trailingPE": 20.0,
                "priceToBook": 1.8,
                "returnOnEquity": 0.09,
                "longBusinessSummary": "Recovered cleanly after transient rate limit.",
            }

        with patch.object(fundamentals_mod.time, "sleep", side_effect=sleeps.append):
            res_ok = sync_fundamentals(
                store=store,
                symbols=["RELIANCE"],
                fetch_index_archive=False,
                fetcher=flaky_429_fetcher,
                max_workers=1,
            )
        assert res_ok["status"] == "ok"
        assert res_ok["yfinance_primary_count"] == 1
        assert attempts == 2
        assert sleeps == [15.0]

        # 2. Verify early abort after MAX_CONSECUTIVE_FAILURES across batches
        abort_store = MarketDataStore(db_dir=tmp_path / "abort_db")
        total_equities = MAX_CONSECUTIVE_FAILURES + 4
        abort_store.save_universe_symbols(
            [
                {
                    "symbol": f"FAIL{i:02d}",
                    "name": f"Fail Corp {i:02d}",
                    "sector": "IT",
                    "industry": "IT",
                    "asset_type": "stock",
                    "yf_ticker": f"FAIL{i:02d}.NS",
                }
                for i in range(total_equities)
            ]
        )
        seen_symbols: set[str] = set()

        def always_fail(ticker: str) -> dict[str, object] | None:
            seen_symbols.add(ticker.split(".")[0])
            raise RuntimeError("Network unreachable")

        res_abort = sync_fundamentals(
            store=abort_store,
            fetch_index_archive=False,
            fetcher=always_fail,
            max_workers=1,
            batch_size=5,
        )
        assert res_abort["aborted_early"] is True
        assert res_abort["status"] == "partial"
        assert res_abort["failed_count"] == MAX_CONSECUTIVE_FAILURES
        assert len(seen_symbols) == MAX_CONSECUTIVE_FAILURES

        # 3. Verify NSE ind_close_all CSV parser maps index valuations cleanly
        csv_bytes = (
            b"Index Name,Index Date,Open Index Value,High Index Value,Low Index Value,"
            b"Closing Index Value,Points Change,Change(%),Volume,Turnover (Rs. Cr.),"
            b"P/E,P/B,Div Yield\n"
            b"Nifty 50,18-12-2026,24900,25100,24850,25000,100,0.4,1000,5000,22.45,3.55,1.25\n"
            b"Nifty Smallcap 50,18-12-2026,8000,8100,7950,8050,50,0.6,500,1000,28.10,4.12,-1.0\n"
        )
        parsed_idx = fundamentals_mod._parse_nse_index_close_csv(csv_bytes)
        assert parsed_idx["NIFTY 50"] == {
            "pe_ratio": 22.45,
            "pb_ratio": 3.55,
            "dividend_yield_pct": 1.25,
        }
        assert parsed_idx["NIFTY SMLCAP 50"] == {
            "pe_ratio": 28.1,
            "pb_ratio": 4.12,
            "dividend_yield_pct": None,
        }

    def test_sqlite_roundtrip_and_static_export_preserves_bootstrap(
        self, tmp_path: Path
    ) -> None:
        from backend.api.schemas import FundamentalsBundleResponse

        # RELIANCE last_close=1320 vs ref_price=1200 -> scale=1.10 (in guard [0.65, 1.50])
        # HDFCBANK last_close=800 vs ref_price=1600 -> scale=0.50 (outside guard -> unscaled)
        store = _make_fundamentals_test_store(
            tmp_path,
            last_date="2026-12-18",
            reliance_close=1320.0,
            hdfcbank_close=800.0,
        )

        # Export baseline static bundle BEFORE saving any fundamentals rows
        out_before = tmp_path / "static-before"
        with patch.object(
            export_static_mod,
            "sync_fundamentals",
            side_effect=AssertionError("sync_fundamentals must not run by default"),
        ):
            summary_before = export_static_bundle(out_dir=out_before, db_dir=store.db_dir)
        bootstrap_before = json.loads((out_before / "bootstrap.json").read_text())
        meta_before = json.loads((out_before / "meta.json").read_text())
        assert "fundamentals" not in bootstrap_before
        assert "fundamentals_last_sync" not in bootstrap_before["health"]
        assert "fundamentals_last_sync" not in meta_before["health"]
        assert (out_before / "fundamentals.json").exists()
        assert summary_before["fundamentals_bytes"] > 0

        # Persist rich rows into SQLite fundamentals table
        rel_rec = FundamentalRecord(
            symbol="RELIANCE",
            name="Reliance Industries Ltd.",
            instrument_type="equity",
            sector="Oil Gas & Consumable Fuels",
            industry="Oil & Gas Refining & Marketing",
            summary="Reliance Industries operates refining, retail, and digital services.",
            headquarters="Mumbai, India",
            website="https://www.ril.com",
            market_cap_cr=1_600_000.0,
            pe_ratio=20.0,
            pb_ratio=1.80,
            roe_pct=8.8,
            debt_to_equity=0.44,
            dividend_yield_pct=0.55,
            eps_ttm=60.0,
            profit_margin_pct=6.9,
            ref_price=1200.0,
            source="yfinance",
            updated_at="2026-12-17T02:40:00Z",
        )
        hdfc_rec = FundamentalRecord(
            symbol="HDFCBANK",
            name="HDFC Bank Ltd.",
            instrument_type="equity",
            sector="Financial Services",
            industry="Banks - Regional",
            summary="HDFC Bank provides banking and financial services across India.",
            headquarters="Mumbai, India",
            website="https://www.hdfcbank.com",
            market_cap_cr=1_300_000.0,
            pe_ratio=19.0,
            pb_ratio=2.20,
            roe_pct=11.0,
            debt_to_equity=None,
            dividend_yield_pct=1.50,
            eps_ttm=45.7,
            profit_margin_pct=26.5,
            ref_price=1600.0,
            source="yfinance",
            updated_at="2026-12-17T02:40:00Z",
        )
        emb_rec = FundamentalRecord(
            symbol="EMBASSY",
            name="Embassy Office Parks REIT",
            instrument_type="reit",
            sector="Realty",
            industry="REIT - Office",
            summary="Embassy Office Parks REIT operates commercial office parks.",
            headquarters="Bengaluru, India",
            website="https://www.embassyofficeparks.com",
            market_cap_cr=40_000.0,
            pe_ratio=41.0,
            pb_ratio=1.90,
            roe_pct=4.6,
            debt_to_equity=1.19,
            dividend_yield_pct=6.2,
            eps_ttm=10.24,
            profit_margin_pct=19.5,
            ref_price=400.0,
            source="yfinance_bo",
            updated_at="2026-12-17T02:40:00Z",
        )
        saved_count = store.save_fundamentals([rel_rec, hdfc_rec], update_sync_meta=True)
        assert saved_count == 2
        # Partial upsert of EMBASSY must NOT delete RELIANCE or HDFCBANK
        assert store.save_fundamentals([emb_rec], update_sync_meta=False) == 1

        # Fresh reload from SQLite verifies persistence + price scaling + metadata_only synthesis
        reloaded = MarketDataStore(db_dir=store.db_dir)
        last_sync = reloaded.get_fundamentals_last_sync()
        assert last_sync is not None
        assert reloaded.get_health_summary()["fundamentals_last_sync"] == last_sync
        assert set(reloaded.get_stored_fundamentals().keys()) == {"RELIANCE", "HDFCBANK", "EMBASSY"}

        rel_unscaled = reloaded.get_fundamentals("RELIANCE.NS", apply_daily_price_scale=False)
        assert rel_unscaled is not None
        assert rel_unscaled.market_cap_cr == pytest.approx(1_600_000.0)
        assert rel_unscaled.price_adjusted_date is None

        rel_scaled = reloaded.get_fundamentals("RELIANCE", apply_daily_price_scale=True)
        assert rel_scaled is not None
        assert rel_scaled.market_cap_cr == pytest.approx(1_760_000.0)
        assert rel_scaled.pe_ratio == pytest.approx(22.0)
        assert rel_scaled.pb_ratio == pytest.approx(1.98)
        assert rel_scaled.dividend_yield_pct == pytest.approx(0.5)
        assert rel_scaled.price_adjusted_date == "2026-12-18"

        hdfc_guarded = reloaded.get_fundamentals("HDFCBANK", apply_daily_price_scale=True)
        assert hdfc_guarded is not None
        assert hdfc_guarded.market_cap_cr == pytest.approx(1_300_000.0)
        assert hdfc_guarded.pe_ratio == pytest.approx(19.0)
        assert hdfc_guarded.debt_to_equity is None
        assert hdfc_guarded.price_adjusted_date is None

        emb_loaded = reloaded.get_fundamentals("EMBASSY.BO", apply_daily_price_scale=False)
        assert emb_loaded is not None
        assert emb_loaded.symbol == "EMBASSY"
        assert emb_loaded.instrument_type == "reit"
        assert emb_loaded.source == "yfinance_bo"

        unpop = reloaded.get_fundamentals("UNPOPULATED")
        assert unpop is not None
        assert unpop.source == "metadata_only"
        assert unpop.updated_at is None
        assert unpop.market_cap_cr is None
        assert reloaded.get_fundamentals("DOES_NOT_EXIST_XYZ") is None

        # Export static bundle AFTER saving fundamentals (zero network calls)
        out_after = tmp_path / "static-after"
        with patch.object(
            export_static_mod,
            "sync_fundamentals",
            side_effect=AssertionError("sync_fundamentals must not run when refresh_fundamentals=False"),
        ):
            summary_after = export_static_bundle(out_dir=out_after, db_dir=store.db_dir)

        fund_path = out_after / "fundamentals.json"
        assert fund_path.exists()
        assert summary_after["fundamentals_bytes"] == fund_path.stat().st_size
        assert summary_after["files"]["fundamentals.json"]["raw_bytes"] == fund_path.stat().st_size
        assert summary_after["fundamentals_gzip_bytes"] > 0

        raw_fund = json.loads(fund_path.read_text())
        validated = FundamentalsBundleResponse.model_validate(raw_fund)
        assert validated.version == FUNDAMENTALS_SCHEMA_VERSION
        assert validated.fundamentals_last_sync == last_sync
        assert validated.count == len(reloaded.get_universe())
        assert all("ref_price" not in item for item in raw_fund["items"].values())

        assert validated.items["RELIANCE"].market_cap_cr == pytest.approx(1_760_000.0)
        assert validated.items["RELIANCE"].price_adjusted_date == "2026-12-18"
        assert validated.items["HDFCBANK"].market_cap_cr == pytest.approx(1_300_000.0)
        assert validated.items["HDFCBANK"].debt_to_equity is None
        assert validated.items["HDFCBANK"].price_adjusted_date is None
        assert validated.items["EMBASSY"].instrument_type == "reit"
        assert validated.items["EMBASSY"].source == "yfinance_bo"
        assert validated.items["GOLDBEES"].instrument_type == "etf"
        assert validated.items["GOLDBEES"].source == "metadata_only"
        assert validated.items["NIFTY 50"].instrument_type == "index"
        assert validated.items["UNPOPULATED"].source == "metadata_only"

        # Confirm bootstrap.json and meta.json stay completely untouched by fundamentals data
        bootstrap_after = json.loads((out_after / "bootstrap.json").read_text())
        meta_after = json.loads((out_after / "meta.json").read_text())

        def _strip_volatile(doc: dict[str, object]) -> dict[str, object]:
            out = {k: v for k, v in doc.items() if k != "generated_at"}
            if isinstance(out.get("default_similar"), dict):
                out["default_similar"] = {
                    k: v for k, v in out["default_similar"].items() if k != "compute_ms"
                }
            return out

        assert _strip_volatile(bootstrap_after) == _strip_volatile(bootstrap_before)
        assert _strip_volatile(meta_after) == _strip_volatile(meta_before)
        assert abs(summary_after["bootstrap_bytes"] - summary_before["bootstrap_bytes"]) <= 16

        # Optional --refresh-fundamentals CLI flag invokes sync_fundamentals explicitly
        out_cli = tmp_path / "static-cli-fund"
        with patch.object(
            export_static_mod,
            "sync_fundamentals",
            return_value={"status": "ok", "updated_symbols": 1},
        ) as mock_sync_fund:
            export_static_mod.main(
                [
                    "--out",
                    str(out_cli),
                    "--db-dir",
                    str(store.db_dir),
                    "--refresh-fundamentals",
                ]
            )
        mock_sync_fund.assert_called_once()
        assert (out_cli / "fundamentals.json").exists()
