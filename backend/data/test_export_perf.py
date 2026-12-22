"""Regression tests for Wave 5 static export formats: feed_bootstrap, OHLCV v2, and sharded financials."""

from __future__ import annotations

import gzip
import json
import struct
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import pytest

from backend.api.schemas import ForYouResponse, HealthResponse, UniverseItem

from .export_static import (
    FEED_BOOTSTRAP_LIMIT,
    FEED_BOOTSTRAP_MINI_BARS,
    FINANCIALS_SHARD_COUNT,
    FINANCIALS_SHARD_VERSION,
    OHLCV_V2_ENCODING,
    OHLCV_V2_MAGIC,
    OHLCV_V2_VERSION,
    SCHEMA_VERSION,
    _build_financials_shards,
    decode_financials_shard,
    decode_ohlcv_v2,
    encode_ohlcv_v2,
    export_static_bundle,
    financials_shard_id,
)
from .financials import (
    FinancialStatementRow,
    FinancialStatementsRecord,
    FinancialStatementTable,
)
from .storage import DEFAULT_DB_DIR, MarketDataStore


def _ref_fnv1a_32_nibble(symbol: str) -> str:
    """Independent reference implementation of 32-bit FNV-1a low-nibble shard ID."""
    h = 0x811C9DC5
    for byte in symbol.strip().upper().encode("utf-8"):
        h ^= byte
        h = (h * 0x01000193) & 0xFFFFFFFF
    return format(h & 0x0F, "x")


def _make_statement_dict(
    symbol: str,
    *,
    basis: str = "consolidated",
    source: str = "screener",
    unit: str = "₹ Cr",
    is_bank: bool = False,
    include_cf: bool = True,
) -> dict[str, Any]:
    pl_rows = [
        {
            "key": "revenue",
            "label": "Revenue" if is_bank else "Sales",
            "values": [1000.0, 1150.5, 1320.25, 1480.0, 1690.75, 1740.0],
            "format": "cr",
            "emphasis": "normal",
        },
        {
            "key": "operating_profit",
            "label": "Financing Profit" if is_bank else "Operating Profit",
            "values": [-50.0, -40.0, 210.0, 240.0, 290.5, 305.0],
            "format": "cr",
            "emphasis": "subtotal",
        },
        {
            "key": "opm_pct",
            "label": "Financing Margin %" if is_bank else "OPM %",
            "values": [-5.0, -3.5, 15.9, 16.2, 17.2, 17.5],
            "format": "pct",
            "emphasis": "normal",
        },
        {
            "key": "net_profit",
            "label": "Net Profit",
            "values": [110.0, 130.0, 155.0, 182.5, 215.0, 224.0],
            "format": "cr",
            "emphasis": "total",
        },
        {
            "key": "eps",
            "label": "EPS (₹)",
            "values": [12.34, None, 18.9, 22.15, 26.4, 27.5],
            "format": "eps",
            "emphasis": "normal",
        },
    ]
    bs_rows = [
        {
            "key": "equity_reserves",
            "label": "Equity & Reserves",
            "values": [500.0, 620.0, 760.0, 910.0, 1080.0],
            "format": "cr",
            "emphasis": "normal",
        },
        {
            "key": "total_liabilities",
            "label": "Total Liabilities",
            "values": [900.0, 1020.0, 1180.0, 1350.0, 1520.0],
            "format": "cr",
            "emphasis": "total",
        },
        {
            "key": "total_assets",
            "label": "Total Assets",
            "values": [900.0, 1020.0, 1180.0, 1350.0, 1520.0],
            "format": "cr",
            "emphasis": "total",
        },
    ]
    if is_bank:
        bs_rows.insert(
            1,
            {
                "key": "deposits",
                "label": "Deposits",
                "values": [200.0, 220.0, 240.0, 260.0, 280.0],
                "format": "cr",
                "emphasis": "normal",
            },
        )
    cf_tbl = (
        {
            "basis": basis,
            "unit": unit,
            "years": ["Mar 22", "Mar 23", "Mar 24", "Mar 25", "Mar 26"],
            "rows": [
                {
                    "key": "cfo",
                    "label": "Operating Cash Flow",
                    "values": [140.0, 160.0, 185.0, 210.0, 245.0],
                    "format": "cr",
                    "emphasis": "normal",
                },
                {
                    "key": "cfi",
                    "label": "Investing Cash Flow",
                    "values": [-60.0, -55.0, -70.0, -80.0, -90.0],
                    "format": "cr",
                    "emphasis": "normal",
                },
                {
                    "key": "free_cash_flow",
                    "label": "Free Cash Flow",
                    "values": [80.0, 105.0, 115.0, 130.0, 155.0],
                    "format": "cr",
                    "emphasis": "total",
                },
            ],
        }
        if include_cf
        else None
    )
    return {
        "symbol": symbol,
        "basis": basis,
        "unit": unit,
        "profit_loss": {
            "basis": basis,
            "unit": unit,
            "years": ["Mar 22", "Mar 23", "Mar 24", "Mar 25", "Mar 26", "TTM"],
            "rows": pl_rows,
        },
        "balance_sheet": {
            "basis": basis,
            "unit": unit,
            "years": ["Mar 22", "Mar 23", "Mar 24", "Mar 25", "Mar 26"],
            "rows": bs_rows,
        },
        "cash_flow": cf_tbl,
        "source": source,
        "updated_at": "2026-12-22T06:00:00Z",
    }


def _make_statement_record(symbol: str, *, basis: str = "consolidated") -> FinancialStatementsRecord:
    raw = _make_statement_dict(symbol, basis=basis)

    def _to_tbl(d: dict[str, Any] | None) -> FinancialStatementTable | None:
        if d is None:
            return None
        return FinancialStatementTable(
            basis=d["basis"],
            unit=d["unit"],
            years=d["years"],
            rows=[
                FinancialStatementRow(
                    key=r["key"],
                    label=r["label"],
                    values=r["values"],
                    format=r["format"],
                    emphasis=r["emphasis"],
                )
                for r in d["rows"]
            ],
        )

    return FinancialStatementsRecord(
        symbol=symbol,
        basis="standalone" if basis == "standalone" else "consolidated",
        unit=raw["unit"],
        profit_loss=_to_tbl(raw["profit_loss"]),
        balance_sheet=_to_tbl(raw["balance_sheet"]),
        cash_flow=_to_tbl(raw["cash_flow"]),
        source="screener",
        updated_at=raw["updated_at"],
    )


def _make_synthetic_ohlcv_df(
    dates: pd.DatetimeIndex,
    seed: int,
    base_price: float,
    base_vol: float,
    *,
    huge_last_volume: float | None = None,
) -> pd.DataFrame:
    rng = np.random.default_rng(seed)
    n = len(dates)
    rets = rng.normal(loc=0.0006, scale=0.014, size=n)
    closes = base_price * np.cumprod(1.0 + rets)
    opens = np.empty(n, dtype=np.float64)
    opens[0] = base_price
    opens[1:] = closes[:-1] * (1.0 + rng.normal(0.0, 0.004, size=n - 1))
    spreads = np.abs(rng.normal(0.008, 0.004, size=n))
    highs = np.maximum(opens, closes) * (1.0 + spreads)
    lows = np.minimum(opens, closes) * np.maximum(0.5, 1.0 - spreads)
    if base_vol == 0.0:
        vols = np.zeros(n, dtype=np.float64)
    else:
        vols = np.round(base_vol * rng.uniform(0.5, 2.2, size=n))
    if huge_last_volume is not None and n > 0:
        vols[-1] = huge_last_volume
    return pd.DataFrame(
        {
            "timestamp": dates,
            "open": np.round(opens, 2),
            "high": np.round(highs, 2),
            "low": np.round(lows, 2),
            "close": np.round(closes, 2),
            "volume": vols,
        }
    )


class TestOHLCVBinaryV2:
    def test_roundtrip_precision_large_volumes_and_edge_cases(self) -> None:
        # Multi-symbol chunks exercising MRF-scale prices, low penny prices, dojis,
        # >2B Int32-overflow volumes, zero/tiny volumes, single-bar & empty chunks, and NaN/Inf.
        chunk_normal = np.array(
            [
                [12.35, 13.05, 12.10, 12.80, 0.0],
                [12.85, 12.85, 12.85, 12.85, 1.0],  # Doji + tiny volume
                [142895.75, 144120.40, 141990.15, 143500.60, 3_500_000_000.0],  # > 2^31-1 vol
                [143000.00, 143900.25, 142500.00, 142750.55, 12_400_000_000.0],  # > 12B weekly vol
            ],
            dtype=np.float64,
        )
        chunk_single = np.array([[501.25, 515.80, 495.05, 510.95, 42.0]], dtype=np.float64)
        chunk_empty = np.empty((0, 5), dtype=np.float64)
        chunk_special = np.array(
            [
                [0.0, 0.0, 0.0, 0.0, 0.0],
                [np.nan, np.inf, -np.inf, 100.1234, np.nan],
            ],
            dtype=np.float64,
        )

        chunks = [chunk_normal, chunk_single, chunk_empty, chunk_special]
        payload = encode_ohlcv_v2(chunks)

        # Verify 16-byte self-describing little-endian NPV2 header + exact byte length
        magic, version, total_bars, num_symbols = struct.unpack_from("<4sIII", payload, 0)
        assert magic == OHLCV_V2_MAGIC == b"NPV2"
        assert version == OHLCV_V2_VERSION == 2
        assert total_bars == 7
        assert num_symbols == 4
        assert len(payload) == 16 + 4 * num_symbols + 20 * total_bars

        decoded = decode_ohlcv_v2(payload)
        assert decoded.shape == (7, 5)
        assert decoded.dtype == np.dtype("<f4")
        assert np.all(np.isfinite(decoded))

        expected = np.vstack([c for c in chunks if c.shape[0] > 0])
        expected = np.nan_to_num(expected, nan=0.0, posinf=0.0, neginf=0.0)

        # OHLC precision <= 0.01 INR (rounded to paise + Float32 representation)
        ohlc_diff = np.abs(decoded[:, :4].astype(np.float64) - expected[:, :4])
        assert float(ohlc_diff.max()) <= 0.01

        # Volume preserved with exact Float32 fidelity including > 2^31-1 share counts
        expected_vol_f32 = expected[:, 4].astype("<f4")
        assert np.array_equal(decoded[:, 4], expected_vol_f32)
        assert float(decoded[2, 4]) > 3_000_000_000.0
        assert float(decoded[3, 4]) > 12_000_000_000.0

    def test_byte_shuffle_integrity_compression_gain_and_error_guards(self) -> None:
        # 25 realistic symbols x 252 daily bars
        dates = pd.bdate_range("2025-12-01", periods=252)
        chunks_f64 = [
            _make_synthetic_ohlcv_df(dates, seed=100 + i, base_price=150.0 + i * 75.0, base_vol=800_000.0)
            .iloc[:, 1:]
            .to_numpy(dtype=np.float64)
            for i in range(25)
        ]

        v2_raw = encode_ohlcv_v2(chunks_f64)
        v1_raw = np.ascontiguousarray(np.vstack(chunks_f64), dtype="<f4").tobytes(order="C")

        # Verify byte-shuffle plane structure on channel 0 (d0)
        total_bars = sum(c.shape[0] for c in chunks_f64)
        counts_end = 16 + len(chunks_f64) * 4
        d0_plane0 = v2_raw[counts_end : counts_end + total_bars]
        d0_plane3 = v2_raw[counts_end + 3 * total_bars : counts_end + 4 * total_bars]
        first_open_paise = round(float(chunks_f64[0][0, 0]) * 100.0)
        expected_le = struct.pack("<i", first_open_paise)
        assert d0_plane0[0] == expected_le[0]
        assert d0_plane3[0] == expected_le[3]

        # Round-trip accuracy across all 6,300 bars
        decoded = decode_ohlcv_v2(v2_raw)
        expected_all = np.vstack(chunks_f64)
        assert float(np.abs(decoded[:, :4].astype(np.float64) - expected_all[:, :4]).max()) <= 0.01
        assert np.array_equal(decoded[:, 4], expected_all[:, 4].astype("<f4"))

        # Significant gzip compression improvement over legacy Float32 v1
        v1_gz = gzip.compress(v1_raw, compresslevel=9, mtime=0)
        v2_gz = gzip.compress(v2_raw, compresslevel=9, mtime=0)
        assert len(v2_gz) < len(v1_gz) * 0.85, (
            f"Expected v2 gzip ({len(v2_gz)}B) to compress materially better than v1 ({len(v1_gz)}B)"
        )

        # Header / framing corruption raises ValueError cleanly
        with pytest.raises(ValueError, match="too short"):
            decode_ohlcv_v2(b"NPV2")
        with pytest.raises(ValueError, match="Unsupported OHLCV v2 header"):
            decode_ohlcv_v2(b"BAD!" + v2_raw[4:])
        with pytest.raises(ValueError, match="byte length mismatch"):
            decode_ohlcv_v2(v2_raw[:-1])
        bad_counts = bytearray(v2_raw)
        struct.pack_into("<I", bad_counts, 16, 999_999)
        with pytest.raises(ValueError, match="do not sum to total_bars"):
            decode_ohlcv_v2(bytes(bad_counts))

    def test_empty_chunks_roundtrip(self) -> None:
        assert decode_ohlcv_v2(encode_ohlcv_v2([])).shape == (0, 5)
        assert decode_ohlcv_v2(encode_ohlcv_v2([np.empty((0, 5), dtype=np.float64)])).shape == (0, 5)


class TestFinancialsShardingV2:
    def test_fnv1a_32_shard_id_determinism_and_special_symbols(self) -> None:
        test_symbols = [
            "TCS",
            "RELIANCE",
            "HDFCBANK",
            "CHOICEIN",
            "M&M",
            "J&KBANK",
            "ARE&M",
            "GVT&D",
            "M&MFIN",
            "BAJAJ-AUTO",
            "NAM-INDIA",
            "MCDOWELL-N",
        ]
        for sym in test_symbols:
            sid = financials_shard_id(sym)
            assert sid == _ref_fnv1a_32_nibble(sym)
            assert sid in "0123456789abcdef"
            # Case- and whitespace-insensitive canonicalization
            assert financials_shard_id(f"  {sym.lower()}  ") == sid

    def test_compact_shard_dictionary_roundtrip_lossless(self) -> None:
        statements: dict[str, dict[str, Any]] = {
            "TCS": _make_statement_dict("TCS", basis="consolidated", source="screener"),
            "HDFCBANK": _make_statement_dict("HDFCBANK", basis="consolidated", is_bank=True),
            "M&M": _make_statement_dict("M&M", basis="consolidated"),
            "J&KBANK": _make_statement_dict("J&KBANK", basis="standalone", is_bank=True),
            "BAJAJ-AUTO": _make_statement_dict("BAJAJ-AUTO", basis="consolidated", source="yfinance"),
            "NOCFCO": _make_statement_dict("NOCFCO", basis="standalone", include_cf=False),
        }

        shards = _build_financials_shards(
            statements,
            generated_at="2026-12-22T06:30:00Z",
            last_sync="2026-12-22T06:25:00Z",
        )
        assert len(shards) == FINANCIALS_SHARD_COUNT == 16
        assert set(shards.keys()) == {f"{i:x}" for i in range(16)}

        expanded_all: dict[str, dict[str, Any]] = {}
        for shard_id, payload in shards.items():
            assert payload["v"] == FINANCIALS_SHARD_VERSION == 2
            assert payload["shard"] == shard_id
            assert payload["financials_last_sync"] == "2026-12-22T06:25:00Z"
            decoded = decode_financials_shard(payload)
            for sym, rec in decoded.items():
                assert financials_shard_id(sym) == shard_id
                assert sym not in expanded_all
                expanded_all[sym] = rec

        assert expanded_all == statements

    def test_500_symbol_distribution_across_all_16_shards(self) -> None:
        special = ["M&M", "J&KBANK", "BAJAJ-AUTO", "ARE&M", "GVT&D", "M&MFIN", "NAM-INDIA"]
        symbols = special + [f"EQ{i:04d}" for i in range(500 - len(special))]
        statements = {sym: _make_statement_dict(sym) for sym in symbols}

        shards = _build_financials_shards(
            statements,
            generated_at="2026-12-22T06:30:00Z",
            last_sync="2026-12-22T06:25:00Z",
        )
        assert len(shards) == 16
        non_empty_shards = [sid for sid, p in shards.items() if p["items"]]
        assert len(non_empty_shards) == 16

        decoded_count = 0
        for sid, payload in shards.items():
            decoded = decode_financials_shard(payload)
            decoded_count += len(decoded)
            for sym, rec in decoded.items():
                assert financials_shard_id(sym) == sid
                assert rec == statements[sym]
        assert decoded_count == 500


class TestExportStaticPerfBundle:
    def test_isolated_export_feed_bootstrap_ohlcv_v2_and_sharded_financials(
        self, tmp_path: Path
    ) -> None:
        db_dir = tmp_path / "db"
        out_dir = tmp_path / "static_out"
        days = pd.bdate_range("2026-08-01", periods=95)
        hours = pd.date_range("2026-12-14 09:15:00", periods=40, freq="h")

        equity_symbols = [
            "RELIANCE",
            "TCS",
            "HDFCBANK",
            "M&M",
            "J&KBANK",
            "BAJAJ-AUTO",
            *[f"STOCK{i:02d}" for i in range(1, 25)],
        ]  # 30 equities -> guarantees > FEED_BOOTSTRAP_LIMIT (24) eligible stocks
        universe = [
            {
                "symbol": "NIFTY 50",
                "name": "Nifty 50",
                "sector": "Benchmark Index",
                "industry": "Benchmark Index",
                "asset_type": "index",
                "isin": "",
                "yf_ticker": "^NSEI",
            },
            *[
                {
                    "symbol": sym,
                    "name": f"{sym} Ltd.",
                    "sector": "Financial Services" if "BANK" in sym else "Information Technology",
                    "industry": "Banks" if "BANK" in sym else "IT Services",
                    "asset_type": "stock",
                    "isin": f"INE{idx:03d}A01010",
                    "yf_ticker": f"{sym}.NS",
                }
                for idx, sym in enumerate(equity_symbols, start=1)
            ],
        ]

        store = MarketDataStore(db_dir=db_dir)
        store.save_universe_symbols(universe)

        daily_frames: dict[str, pd.DataFrame] = {
            "NIFTY 50": _make_synthetic_ohlcv_df(days, seed=1, base_price=24000.0, base_vol=0.0)
        }
        hourly_frames: dict[str, pd.DataFrame] = {
            "NIFTY 50": _make_synthetic_ohlcv_df(hours, seed=2, base_price=24000.0, base_vol=0.0)
        }
        for idx, sym in enumerate(equity_symbols, start=1):
            daily_frames[sym] = _make_synthetic_ohlcv_df(
                days,
                seed=50 + idx,
                base_price=200.0 + idx * 55.0,
                base_vol=1_500_000.0,
                huge_last_volume=3_200_000_000.0 if sym == "RELIANCE" else None,
            )
            hourly_frames[sym] = _make_synthetic_ohlcv_df(
                hours,
                seed=500 + idx,
                base_price=200.0 + idx * 55.0,
                base_vol=250_000.0,
            )

        store.save_daily_dataset(daily_frames)
        store.save_hourly_dataset(hourly_frames)
        store.set_meta("bhavcopy_last_sync", "2026-12-21T14:00:00Z")
        store.save_financial_statements(
            [
                _make_statement_record(sym, basis="standalone" if sym == "J&KBANK" else "consolidated")
                for sym in equity_symbols
            ],
            last_sync_iso="2026-12-22T06:15:00Z",
        )

        summary = export_static_bundle(
            out_dir=out_dir,
            db_dir=db_dir,
            refresh_bhavcopy=False,
            refresh_hourly=False,
        )
        assert summary["export_skipped"] is False
        assert summary["feed_bootstrap_bytes"] > 0
        assert summary["feed_bootstrap_gzip_bytes"] > 0
        assert summary["financials_shards_bytes"] > 0
        assert summary["financials_shards_gzip_bytes"] > 0

        # 1. feed_bootstrap.json + meta.json + bootstrap.json contract
        fb = json.loads((out_dir / "feed_bootstrap.json").read_text(encoding="utf-8"))
        assert fb["version"] == SCHEMA_VERSION
        assert isinstance(fb["generated_at"], str) and fb["generated_at"]
        assert fb["bhavcopy_last_sync"] == "2026-12-21T14:00:00Z"
        assert fb["financials_last_sync"] == "2026-12-22T06:15:00Z"
        assert fb["financials_shards"] is True

        HealthResponse.model_validate(fb["health"])
        strip = [UniverseItem.model_validate(item) for item in fb["index_strip"]]
        assert any(item.symbol == "NIFTY 50" for item in strip)

        feed = ForYouResponse.model_validate(fb["feed"])
        assert feed.timeframe == "1D"
        assert feed.mode == "all"
        assert feed.offset == 0
        assert len(feed.items) == FEED_BOOTSTRAP_LIMIT == 24
        assert feed.total_eligible == len(equity_symbols)
        assert feed.has_more is True
        assert all(item.symbol != "NIFTY 50" for item in feed.items)
        assert all(0 < len(item.mini_candles) <= FEED_BOOTSTRAP_MINI_BARS for item in feed.items)

        meta = json.loads((out_dir / "meta.json").read_text(encoding="utf-8"))
        assert meta["bhavcopy_last_sync"] == "2026-12-21T14:00:00Z"
        assert meta["financials_last_sync"] == "2026-12-22T06:15:00Z"
        assert meta["financials_shards"] is True

        boot = json.loads((out_dir / "bootstrap.json").read_text(encoding="utf-8"))
        assert boot["bhavcopy_last_sync"] == "2026-12-21T14:00:00Z"
        assert boot["financials_last_sync"] == "2026-12-22T06:15:00Z"

        # 2. OHLCV Binary v2 files across 1D / 1W / 1H
        for tf_lower in ("1d", "1w", "1h"):
            tf_json = json.loads((out_dir / f"tf_{tf_lower}.json").read_text(encoding="utf-8"))
            assert tf_json["ohlcv_encoding"] == OHLCV_V2_ENCODING
            assert tf_json["binary_v2_file"] == f"ohlcv_{tf_lower}_v2.bin.gz"

            v1_mat = np.frombuffer(
                (out_dir / f"ohlcv_{tf_lower}.bin").read_bytes(), dtype="<f4"
            ).reshape(-1, 5)
            v2_gz_bytes = (out_dir / f"ohlcv_{tf_lower}_v2.bin.gz").read_bytes()
            v2_mat = decode_ohlcv_v2(gzip.decompress(v2_gz_bytes))
            assert v2_mat.shape == v1_mat.shape
            assert float(np.abs(v2_mat[:, :4].astype(np.float64) - v1_mat[:, :4].astype(np.float64)).max()) <= 0.01
            assert np.array_equal(v2_mat[:, 4], v1_mat[:, 4])

            v1_gz_bytes = (out_dir / f"ohlcv_{tf_lower}.bin.gz").read_bytes()
            assert len(v2_gz_bytes) < len(v1_gz_bytes)

        # 3. 16-bucket compact sharded financials match monolithic financials.json losslessly
        mono_fin = json.loads((out_dir / "financials.json").read_text(encoding="utf-8"))
        expanded_from_shards: dict[str, dict[str, Any]] = {}
        for i in range(FINANCIALS_SHARD_COUNT):
            sid = f"{i:x}"
            shard_path = out_dir / "financials" / f"b_{sid}.json"
            assert shard_path.is_file(), f"Missing shard file {shard_path.name}"
            shard_payload = json.loads(shard_path.read_text(encoding="utf-8"))
            assert shard_payload["v"] == FINANCIALS_SHARD_VERSION
            assert shard_payload["shard"] == sid
            decoded = decode_financials_shard(shard_payload)
            for sym, rec in decoded.items():
                assert financials_shard_id(sym) == sid
                expanded_from_shards[sym] = rec

        assert expanded_from_shards == mono_fin["items"]
        assert {"M&M", "J&KBANK", "BAJAJ-AUTO"}.issubset(expanded_from_shards.keys())

        # 4. skip_export_if_unchanged=True returns 0 defaults for new byte metrics
        skipped = export_static_bundle(
            out_dir=out_dir,
            db_dir=db_dir,
            refresh_bhavcopy=False,
            refresh_hourly=False,
            skip_export_if_unchanged=True,
        )
        assert skipped["export_skipped"] is True
        assert skipped["feed_bootstrap_bytes"] == 0
        assert skipped["feed_bootstrap_gzip_bytes"] == 0
        assert skipped["financials_shards_bytes"] == 0
        assert skipped["financials_shards_gzip_bytes"] == 0


_STATIC_DATA_DIR = Path(__file__).resolve().parents[2] / "frontend" / "public" / "static-data"


@pytest.mark.skipif(
    not (_STATIC_DATA_DIR / "feed_bootstrap.json").is_file()
    or not (_STATIC_DATA_DIR / "financials" / "b_0.json").is_file(),
    reason="Wave 5 static-data artifacts not generated in frontend/public/static-data",
)
class TestPopulatedStaticPerfArtifacts:
    def test_generated_feed_bootstrap_ohlcv_v2_and_500_stock_shards(self) -> None:
        # 1. feed_bootstrap.json integrity & size budget
        fb_raw = (_STATIC_DATA_DIR / "feed_bootstrap.json").read_bytes()
        fb_gz = gzip.compress(fb_raw, compresslevel=6)
        assert len(fb_gz) < 60 * 1024, f"feed_bootstrap.json gzip too large: {len(fb_gz)} bytes"
        fb = json.loads(fb_raw.decode("utf-8"))
        assert fb["version"] == SCHEMA_VERSION
        assert fb["financials_shards"] is True
        HealthResponse.model_validate(fb["health"])
        [UniverseItem.model_validate(item) for item in fb["index_strip"]]
        feed = ForYouResponse.model_validate(fb["feed"])
        assert feed.timeframe == "1D"
        assert feed.mode == "all"
        assert feed.offset == 0
        assert len(feed.items) == FEED_BOOTSTRAP_LIMIT
        assert feed.has_more is True

        # 2. OHLCV Binary v2 accuracy & compression across all 3 real timeframes
        for tf_lower in ("1d", "1w", "1h"):
            tf_json = json.loads((_STATIC_DATA_DIR / f"tf_{tf_lower}.json").read_text(encoding="utf-8"))
            assert tf_json["ohlcv_encoding"] == OHLCV_V2_ENCODING
            assert tf_json["binary_v2_file"] == f"ohlcv_{tf_lower}_v2.bin.gz"

            v1_mat = np.frombuffer(
                (_STATIC_DATA_DIR / f"ohlcv_{tf_lower}.bin").read_bytes(), dtype="<f4"
            ).reshape(-1, 5)
            v1_gz_size = (_STATIC_DATA_DIR / f"ohlcv_{tf_lower}.bin.gz").stat().st_size
            v2_gz_bytes = (_STATIC_DATA_DIR / f"ohlcv_{tf_lower}_v2.bin.gz").read_bytes()
            v2_mat = decode_ohlcv_v2(gzip.decompress(v2_gz_bytes))

            assert v2_mat.shape == v1_mat.shape
            assert float(np.abs(v2_mat[:, :4].astype(np.float64) - v1_mat[:, :4].astype(np.float64)).max()) <= 0.01
            assert np.array_equal(v2_mat[:, 4], v1_mat[:, 4])
            assert len(v2_gz_bytes) < v1_gz_size * 0.80, (
                f"{tf_lower}: expected >=20% gzip savings, got {len(v2_gz_bytes)} vs {v1_gz_size}"
            )

        # 3. Full 500-stock coverage & lossless parity across all 16 compact shards
        mono_fin = json.loads((_STATIC_DATA_DIR / "financials.json").read_text(encoding="utf-8"))
        expanded_all: dict[str, dict[str, Any]] = {}
        for i in range(FINANCIALS_SHARD_COUNT):
            sid = f"{i:x}"
            shard_bytes = (_STATIC_DATA_DIR / "financials" / f"b_{sid}.json").read_bytes()
            shard_gz = gzip.compress(shard_bytes, compresslevel=6)
            assert len(shard_gz) < 30 * 1024, f"Shard b_{sid}.json gzip too large: {len(shard_gz)} bytes"
            payload = json.loads(shard_bytes.decode("utf-8"))
            assert payload["v"] == FINANCIALS_SHARD_VERSION
            assert payload["shard"] == sid
            assert payload["items"], f"Shard b_{sid}.json unexpectedly empty"
            decoded = decode_financials_shard(payload)
            for sym, rec in decoded.items():
                assert financials_shard_id(sym) == sid
                assert sym not in expanded_all
                expanded_all[sym] = rec

        assert len(expanded_all) >= 485
        assert expanded_all == mono_fin["items"]
        for sym in ("TCS", "HDFCBANK", "CHOICEIN", "M&M", "J&KBANK", "BAJAJ-AUTO"):
            assert sym in expanded_all

        # Confirm DB count matches exported shard count
        if (DEFAULT_DB_DIR / "market_meta.sqlite").is_file():
            store = MarketDataStore(db_dir=DEFAULT_DB_DIR)
            assert len(expanded_all) == len(store.get_all_financial_statements())
