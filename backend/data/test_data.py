"""Unit and data-quality tests for backend/data (storage, indicators, bhavcopy)."""

from __future__ import annotations

import io
import json
import time
import zipfile
from datetime import date
from pathlib import Path
from unittest.mock import patch

import numpy as np
import pandas as pd
import pytest

from . import export_static as export_static_mod
from .bhavcopy import (
    build_legacy_url,
    build_udiff_url,
    parse_bhavcopy_bytes,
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

        # Verify --refresh-bhavcopy warns cleanly without failing on network block
        with patch.object(
            export_static_mod,
            "sync_latest_bhavcopy",
            side_effect=OSError("NSE blocked runner IP"),
        ):
            summary = export_static_bundle(
                out_dir=out_dir,
                db_dir=db_dir,
                refresh_bhavcopy=True,
                bars_1d=252,
                bars_1w=104,
                bars_1h=68,
            )

        assert summary["bhavcopy"]["status"] == "skipped_on_error"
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

    def test_generated_frontend_static_bundle_integrity(self) -> None:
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

        assert total_bytes < 6 * 1024 * 1024, f"Static bundle exceeds 6 MB raw: {total_bytes}"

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
            bin_size = (static_dir / f"ohlcv_{tf_lower}.bin").stat().st_size
            assert bin_size == tf_doc["total_bars"] * 5 * 4
            assert len(tf_doc["factor_keys"]) == 18
            assert tf_doc["factor_keys"] == meta["factor_keys"]
            assert len(tf_doc["symbols"]) >= min_syms
            by_sym = {s["symbol"]: s for s in tf_doc["symbols"]}
            for strip_sym in INDEX_STRIP_SYMBOLS:
                assert strip_sym in by_sym, f"{strip_sym} missing from tf_{tf_lower}.json"
            nifty = by_sym["NIFTY 50"]
            assert len(nifty["factors"]) == 18
            assert len(decode_time_runs(nifty["time_runs"])) == nifty["count"]
            f32 = np.frombuffer((static_dir / f"ohlcv_{tf_lower}.bin").read_bytes(), dtype="<f4")
            last_close_bin = float(f32[(nifty["offset"] + nifty["count"] - 1) * 5 + 3])
            assert last_close_bin == pytest.approx(nifty["last_close"], rel=1e-3)
