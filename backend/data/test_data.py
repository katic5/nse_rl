"""Unit and data-quality tests for backend/data (storage, indicators, bhavcopy)."""

from __future__ import annotations

import gzip
import io
import json
import time
import zipfile
from datetime import UTC, date, datetime
from pathlib import Path
from unittest.mock import MagicMock, patch
from zoneinfo import ZoneInfo

import numpy as np
import pandas as pd
import pytest

from . import bhavcopy as bhavcopy_mod
from . import export_static as export_static_mod
from .bhavcopy import (
    IST,
    build_legacy_url,
    build_udiff_url,
    is_eod_finalized_ist,
    list_missing_weekdays,
    parse_bhavcopy_bytes,
    sync_latest_bhavcopy,
    sync_recent_hourly,
    today_ist,
)
from .export_static import (
    CANDLE_TAG_KEYS,
    decode_time_runs,
    encode_time_runs,
    export_static_bundle,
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
