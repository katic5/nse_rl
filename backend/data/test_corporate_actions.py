"""Comprehensive offline unit, E2E, and populated-DB tests for corporate actions handling."""

from __future__ import annotations

import io
import json
import subprocess
import sys
import zipfile
from datetime import UTC, date, datetime
from pathlib import Path
from unittest.mock import MagicMock, patch

import pandas as pd
import pytest

from backend.api import main as api_main_mod

from . import bhavcopy as bhavcopy_mod
from . import export_static as export_static_mod
from . import ingest as ingest_mod
from .bhavcopy import parse_bhavcopy_bytes, sync_latest_bhavcopy, sync_recent_hourly
from .corporate_actions import (
    CorporateAction,
    detect_actions_from_yfinance_overlap,
    detect_fallback_actions_from_daily_gap,
    detect_yahoo_year_boundary_cliffs,
    parse_manual_action_spec,
    parse_nse_corporate_action_subject,
    parse_nse_corporate_actions_payload,
    repair_store_corporate_actions,
    scan_store_corporate_actions,
)
from .export_static import export_static_bundle
from .fundamentals import FundamentalRecord, _is_record_fresh
from .storage import DEFAULT_DB_DIR, MarketDataStore


def _make_udiff_zip(rows: list[dict[str, object]]) -> bytes:
    header = (
        "TradDt,BizDt,Sgmt,Src,FinInstrmTp,FinInstrmId,ISIN,TckrSymb,SctySrs,"
        "OpnPric,HghPric,LwPric,ClsPric,PrvsClsgPric,TtlTradgVol"
    )
    lines = [header]
    for idx, r in enumerate(rows, start=1):
        lines.append(
            f"{r['date']},{r['date']},CM,NSE,STK,{idx},{r.get('isin', 'INE000A01010')},"
            f"{r['symbol']},{r.get('series', 'EQ')},{r['open']},{r['high']},{r['low']},"
            f"{r['close']},{r.get('prev_close', r['close'])},{r['volume']}"
        )
    buf = io.BytesIO()
    with zipfile.ZipFile(buf, "w", compression=zipfile.ZIP_DEFLATED) as zf:
        zf.writestr("BhavCopy_NSE_CM_0_0_0_test_F_0000.csv", "\n".join(lines) + "\n")
    return buf.getvalue()


def _make_stock_store(
    tmp_path: Path,
    symbols: list[dict[str, str]],
    daily_by_sym: dict[str, pd.DataFrame],
    hourly_by_sym: dict[str, pd.DataFrame] | None = None,
    fundamentals: list[dict[str, object]] | None = None,
) -> MarketDataStore:
    store = MarketDataStore(db_dir=tmp_path)
    store.save_universe_symbols(symbols)
    store.save_daily_dataset(daily_by_sym)
    if hourly_by_sym:
        store.save_hourly_dataset(hourly_by_sym)
    if fundamentals:
        store.save_fundamentals(fundamentals, update_sync_meta=False)
    return store


def _make_flat_daily(
    dates: pd.DatetimeIndex,
    price: float,
    volume: float = 1_000_000.0,
) -> pd.DataFrame:
    return pd.DataFrame(
        {
            "timestamp": dates,
            "open": [price] * len(dates),
            "high": [price * 1.02] * len(dates),
            "low": [price * 0.98] * len(dates),
            "close": [price] * len(dates),
            "volume": [volume] * len(dates),
        }
    )


def _make_hourly_for_days(
    days: pd.DatetimeIndex,
    price: float,
    volume: float = 100_000.0,
) -> pd.DataFrame:
    rows: list[dict[str, object]] = []
    for d in days:
        for hr in (9, 10, 11, 12, 13, 14, 15):
            rows.append(
                {
                    "timestamp": pd.Timestamp(d.year, d.month, d.day, hr, 15),
                    "open": price,
                    "high": price * 1.01,
                    "low": price * 0.99,
                    "close": price,
                    "volume": volume,
                }
            )
    return pd.DataFrame(rows)


class _StubBhavcopyFetcher:
    """Offline stub mimicking NSEBhavcopyFetcher for deterministic sync tests."""

    def __init__(
        self,
        *,
        daily_frames: dict[date, pd.DataFrame] | None = None,
        ca_entries: list[dict[str, object]] | None = None,
        index_rows: dict[date, pd.DataFrame] | None = None,
        holidays: set[date] | None = None,
    ) -> None:
        self._daily_frames = daily_frames or {}
        self._ca_entries = ca_entries
        self._index_rows = index_rows or {}
        self._holidays = holidays or set()
        self.ca_calls: list[tuple[date, date]] = []

    def fetch_cm_holidays(self, year: int | None = None) -> set[date]:
        return set(self._holidays)

    def fetch_date(
        self,
        target_date: date,
        symbols_filter: set[str] | None = None,
        *,
        allow_weekend: bool = False,
        retry_on_403: bool = True,
        include_metadata: bool = True,
    ) -> pd.DataFrame:
        df = self._daily_frames.get(target_date)
        if df is None or df.empty:
            self.last_fetch_status = "not_ready"
            self.last_fetch_detail = "stub_not_ready"
            return pd.DataFrame()
        out = df.copy()
        if symbols_filter is not None:
            out = out[out["symbol"].isin(symbols_filter)].reset_index(drop=True)
        if not include_metadata:
            cols = [
                c
                for c in ("symbol", "timestamp", "open", "high", "low", "close", "volume")
                if c in out.columns
            ]
            out = out[cols]
        self.last_fetch_status = "ok"
        self.last_fetch_detail = "stub_ok"
        return out

    def fetch_corporate_actions(
        self,
        from_date: date,
        to_date: date,
        *,
        use_cache: bool = True,
    ) -> list[dict[str, object]] | None:
        self.ca_calls.append((from_date, to_date))
        if self._ca_entries is None:
            return None
        return list(self._ca_entries)

    def fetch_nse_indices_latest(self) -> pd.DataFrame:
        return pd.DataFrame()

    def fetch_nse_index_history(
        self,
        index_name: str,
        from_date: date,
        to_date: date,
    ) -> pd.DataFrame:
        return pd.DataFrame()

    def close(self) -> None:
        return None


class TestNSESubjectParser:
    @pytest.mark.parametrize(
        ("subject", "a", "b"),
        [
            ("Bonus 1:1", 1, 1),
            ("Bonus 2:1", 2, 1),
            ("Bonus 1:2", 1, 2),
            ("Bonus 4:1", 4, 1),
            ("Bonus 3:1", 3, 1),
            ("Bonus 1:3", 1, 3),
            ("Bonus 1:4", 1, 4),
            ("Bonus 1:5", 1, 5),
            ("Bonus 2:5", 2, 5),
            ("Bonus 5:1", 5, 1),
            ("Bonus 10:1", 10, 1),
            ("Bonus 1:10", 1, 10),
            ("Bonus 3:2", 3, 2),
            ("Bonus 13:10", 13, 10),
            ("Bonus 17:25", 17, 25),
            ("Bonus 1:7", 1, 7),
            ("Bonus 2:9", 2, 9),
            ("Bonus 4:5", 4, 5),
            ("Bonus 5:7", 5, 7),
            ("Bonus 6:11", 6, 11),
            ("Bonus 7:5", 7, 5),
            ("Bonus 9:1", 9, 1),
        ],
    )
    def test_all_22_observed_nse_bonus_subjects(self, subject: str, a: int, b: int) -> None:
        spec = parse_nse_corporate_action_subject(subject)
        assert spec is not None
        assert spec.action_type == "bonus"
        assert spec.price_factor == pytest.approx(b / (a + b))
        assert spec.volume_factor == pytest.approx((a + b) / b)

    @pytest.mark.parametrize(
        ("subject", "old_fv", "new_fv"),
        [
            ("Face Value Split (Sub-Division) - From Rs 10/- Per Share To Re 1/- Per Share", 10, 1),
            ("Face Value Split (Sub-Division) - From Rs 10/- Per Share To Rs 1/- Per Share", 10, 1),
            ("Face Value Split (Sub-Division) - From Rs 10/- Per Share To Rs 2/- Per Share", 10, 2),
            ("Face Value Split (Sub-Division) - From Rs 10/- Per Share To Rs 5/- Per Share", 10, 5),
            ("Face Value Split (Sub-Division) - From Rs 2/- Per Share To Re 1/- Per Share", 2, 1),
            ("Face Value Split (Sub-Division) - From Rs 4/- Per Share To Rs 2/- Per Share", 4, 2),
            ("Face Value Split (Sub-Division) - From Rs 5 /- Per Share To Re 1/- Per Share", 5, 1),
            ("Face Value Split (Sub-Division) - From Rs 5/- Per Share To Re 1/- Per Share", 5, 1),
            ("Face Value Split (Sub-Division) - From Rs 5/- Per Share To Rs 2/- Per Share", 5, 2),
            ("Face Value Split (Sub-Division) - From Rs 6/- Per Share To Re 1/- Per Share", 6, 1),
            ("Face Value Split (Sub-Division) - From Rs10/- Per Share To Re 1/- Per Share", 10, 1),
            ("Face Value Split (Sub-Division) - From Rs10/- Per Share To Rs 5/- Per Share", 10, 5),
        ],
    )
    def test_all_12_observed_nse_split_subjects(
        self,
        subject: str,
        old_fv: int,
        new_fv: int,
    ) -> None:
        spec = parse_nse_corporate_action_subject(subject)
        assert spec is not None
        assert spec.action_type == "split"
        assert spec.price_factor == pytest.approx(new_fv / old_fv)
        assert spec.volume_factor == pytest.approx(old_fv / new_fv)

    def test_consolidation_and_compound_subjects(self) -> None:
        cons = parse_nse_corporate_action_subject(
            "Consolidation Of Equity Shares From Re 1 Per Share To Rs 10 Per Share"
        )
        assert cons is not None
        assert cons.action_type == "consolidation"
        assert cons.price_factor == pytest.approx(10.0)
        assert cons.volume_factor == pytest.approx(0.1)

        bonus_div = parse_nse_corporate_action_subject("Bonus 1:1 / Dividend - Rs 5 Per Share")
        assert bonus_div is not None
        assert bonus_div.action_type == "bonus"
        assert bonus_div.price_factor == pytest.approx(0.5)

        combo = parse_nse_corporate_action_subject(
            "Face Value Split (Sub-Division) - From Rs 10/- Per Share To Rs 2/- Per Share / Bonus 1:1"
        )
        assert combo is not None
        assert combo.action_type == "split+bonus"
        assert combo.price_factor == pytest.approx(0.1)
        assert combo.volume_factor == pytest.approx(10.0)

    @pytest.mark.parametrize(
        "subject",
        [
            "Bonus Ncrps 1:116",
            "Scheme Of Arrangement - Bonus Ncrps 4:1",
            "Scheme Of Arrangement - Bonus Ncrps 1:10",
            "Scheme Of Arrangement - Bonus Ncrps 3:1",
            "Scheme Of Arrangement - Bonus Ncrps 46:1",
            "Bonus Debenture 1:1",
            "Bonus Preference Shares 1:2",
            "Demerger",
            "Buy Back",
            "Capital Reduction",
            "Rights 1:1 @ Premium Rs 0/-",
            "Rights - 7 Ccps And 7 Warrants:40",
            "Rights 1:50 @ Premium Rs 690/- With 17 Warrants For 50 Equity Shares",
            "Dividend - Rs 10 Per Share",
            "Interim Dividend - Rs 5 Per Share",
            "Special Dividend - Rs 25 Per Share",
            "Annual General Meetingdividend - Rs  6 Per Share",
            "Distribution - Rs 2.82 Per Unit Comprising Of Return Of Capital - Rs 2.82 Per Unit",
            "",
            None,
        ],
    )
    def test_exclusion_traps_return_none(self, subject: str | None) -> None:
        assert parse_nse_corporate_action_subject(subject) is None

    def test_payload_grouping_same_day_split_plus_bonus_and_stale_isin_safety(self) -> None:
        entries = [
            {
                "symbol": "BAJFINANCE",
                "series": "EQ",
                "exDate": "16-Jun-2025",
                "subject": "Bonus 4:1",
                "isin": "INE296A01016",
            },
            {
                "symbol": "BAJFINANCE",
                "series": "EQ",
                "exDate": "16-Jun-2025",
                "subject": "Face Value Split (Sub-Division) - From Rs 2/- Per Share To Re 1/- Per Share",
                "isin": "INE296A01016",
            },
            # Exact duplicate row must NOT double-multiply
            {
                "symbol": "BAJFINANCE",
                "series": "EQ",
                "exDate": "16-Jun-2025",
                "subject": "Bonus 4:1",
                "isin": "INE296A01016",
            },
            # Non-equity series (InvIT) must be ignored
            {
                "symbol": "CAPINVIT",
                "series": "IV",
                "exDate": "16-Jun-2025",
                "subject": "Bonus 1:1",
                "isin": "INE0Z8Z23013",
            },
            # Bonus NCRPS must be ignored
            {
                "symbol": "TVSMOTOR",
                "series": "EQ",
                "exDate": "25-Aug-2025",
                "subject": "Scheme Of Arrangement - Bonus Ncrps 4:1",
                "isin": "INE494B01023",
            },
            # Stale historical ISIN in NSE CA API must NOT overwrite symbols.isin
            {
                "symbol": "TRENT",
                "series": "EQ",
                "exDate": "04-Jun-2026",
                "subject": "Bonus 1:2",
                "isin": "INE849A01012",
            },
        ]
        actions = parse_nse_corporate_actions_payload(entries)
        assert len(actions) == 2

        baj = next(a for a in actions if a.symbol == "BAJFINANCE")
        assert baj.ex_date == "2025-06-16"
        assert baj.action_type == "split+bonus"
        assert baj.price_factor == pytest.approx(0.1)
        assert baj.volume_factor == pytest.approx(10.0)
        assert baj.new_isin is None

        trent = next(a for a in actions if a.symbol == "TRENT")
        assert trent.ex_date == "2026-06-04"
        assert trent.price_factor == pytest.approx(2.0 / 3.0)
        assert trent.volume_factor == pytest.approx(1.5)
        assert trent.new_isin is None

    def test_manual_action_spec_parser(self) -> None:
        a1 = parse_manual_action_spec("CHOICEIN:2026-12-18:0.5:bonus")
        assert a1.symbol == "CHOICEIN"
        assert a1.ex_date == "2026-12-18"
        assert a1.effective_cutoff_date == "2026-12-18"
        assert a1.price_factor == pytest.approx(0.5)
        assert a1.volume_factor == pytest.approx(2.0)

        a2 = parse_manual_action_spec("TRENT:2026-06-04:2/3:bonus:2026-01-01")
        assert a2.symbol == "TRENT"
        assert a2.ex_date == "2026-06-04"
        assert a2.effective_cutoff_date == "2026-01-01"
        assert a2.price_factor == pytest.approx(2.0 / 3.0)
        assert a2.volume_factor == pytest.approx(1.5)

        for bad in ("CHOICEIN:2026-12-18:1.0", "CHOICEIN:2026-12-18:0", "BADSPEC", "CHOICEIN:not-a-date:0.5"):
            with pytest.raises(ValueError):
                parse_manual_action_spec(bad)


class TestSyntheticSyncCorporateActionsE2E:
    def test_sync_latest_bhavcopy_adjusts_bonus_split_consolidation_and_combo(
        self,
        tmp_path: Path,
    ) -> None:
        pre_days = pd.bdate_range("2026-12-07", "2026-12-17")
        ex_day = date(2026, 12, 18)

        syms = [
            {
                "symbol": "BON11",
                "name": "Bonus 1:1 Co",
                "sector": "Tech",
                "industry": "Tech",
                "asset_type": "stock",
                "isin": "INE100A01010",
                "yf_ticker": "BON11.NS",
            },
            {
                "symbol": "BON12",
                "name": "Bonus 1:2 Co",
                "sector": "Retail",
                "industry": "Retail",
                "asset_type": "stock",
                "isin": "INE200A01010",
                "yf_ticker": "BON12.NS",
            },
            {
                "symbol": "SPL5",
                "name": "Split 10->2 Co",
                "sector": "Finance",
                "industry": "Finance",
                "asset_type": "stock",
                "isin": "INE300A01010",
                "yf_ticker": "SPL5.NS",
            },
            {
                "symbol": "CONS10",
                "name": "Consol 1->10 Co",
                "sector": "Media",
                "industry": "Media",
                "asset_type": "stock",
                "isin": "INE400A01010",
                "yf_ticker": "CONS10.NS",
            },
            {
                "symbol": "COMBO",
                "name": "Split+Bonus Co",
                "sector": "NBFC",
                "industry": "NBFC",
                "asset_type": "stock",
                "isin": "INE500A01010",
                "yf_ticker": "COMBO.NS",
            },
        ]

        daily = {
            "BON11": _make_flat_daily(pre_days, 800.0, 1_000_000.0),
            "BON12": _make_flat_daily(pre_days, 3000.0, 500_000.0),
            "SPL5": _make_flat_daily(pre_days, 2000.0, 400_000.0),
            "CONS10": _make_flat_daily(pre_days, 12.0, 2_000_000.0),
            "COMBO": _make_flat_daily(pre_days, 9000.0, 300_000.0),
        }
        hourly = {
            "BON11": _make_hourly_for_days(pre_days[-4:], 800.0, 100_000.0),
            "SPL5": _make_hourly_for_days(pre_days[-4:], 2000.0, 50_000.0),
        }
        # BON11 has PRE-action fundamentals (updated Dec 17 IST) -> SHOULD scale ref_price & eps_ttm
        # BON12 has POST-action fundamentals (updated Dec 19 IST) -> MUST NOT scale
        fundamentals = [
            {
                "symbol": "BON11",
                "market_cap_cr": 16000.0,
                "pe_ratio": 40.0,
                "pb_ratio": 8.0,
                "eps_ttm": 20.0,
                "ref_price": 800.0,
                "source": "yfinance",
                "updated_at": "2026-12-17T10:00:00Z",
            },
            {
                "symbol": "BON12",
                "market_cap_cr": 50000.0,
                "pe_ratio": 60.0,
                "pb_ratio": 12.0,
                "eps_ttm": 33.33,
                "ref_price": 2000.0,
                "source": "yfinance",
                "updated_at": "2026-12-19T04:00:00Z",
            },
        ]

        store = _make_stock_store(tmp_path, syms, daily, hourly, fundamentals)
        # Warm weekly cache before sync to verify invalidation
        assert store.get_ohlcv("BON11", "1W")["close"].iloc[-1] == pytest.approx(800.0)

        bhav_df = pd.DataFrame(
            [
                {
                    "symbol": "BON11",
                    "timestamp": pd.Timestamp(ex_day),
                    "open": 405.0,
                    "high": 412.0,
                    "low": 395.0,
                    "close": 402.0,
                    "volume": 2_100_000.0,
                    "isin": "INE100A01010",
                },
                {
                    "symbol": "BON12",
                    "timestamp": pd.Timestamp(ex_day),
                    "open": 2010.0,
                    "high": 2030.0,
                    "low": 1980.0,
                    "close": 2005.0,
                    "volume": 760_000.0,
                    "isin": "INE200A01010",
                },
                {
                    "symbol": "SPL5",
                    "timestamp": pd.Timestamp(ex_day),
                    "open": 404.0,
                    "high": 410.0,
                    "low": 396.0,
                    "close": 401.0,
                    "volume": 2_050_000.0,
                    "isin": "INE300A01028",  # New post-split ISIN from live Bhavcopy
                },
                {
                    "symbol": "CONS10",
                    "timestamp": pd.Timestamp(ex_day),
                    "open": 121.0,
                    "high": 124.0,
                    "low": 118.0,
                    "close": 120.5,
                    "volume": 210_000.0,
                    "isin": "INE400A01028",
                },
                {
                    "symbol": "COMBO",
                    "timestamp": pd.Timestamp(ex_day),
                    "open": 905.0,
                    "high": 920.0,
                    "low": 890.0,
                    "close": 910.0,
                    "volume": 3_100_000.0,
                    "isin": "INE500A01028",
                },
            ]
        )
        ca_entries = [
            {"symbol": "BON11", "series": "EQ", "exDate": "18-Dec-2026", "subject": "Bonus 1:1", "isin": "INE100A01010"},
            {"symbol": "BON12", "series": "EQ", "exDate": "18-Dec-2026", "subject": "Bonus 1:2", "isin": "INE200A01001"},
            {
                "symbol": "SPL5",
                "series": "EQ",
                "exDate": "18-Dec-2026",
                "subject": "Face Value Split (Sub-Division) - From Rs 10/- Per Share To Rs 2/- Per Share",
                "isin": "INE300A01010",  # Stale pre-split ISIN from NSE CA API
            },
            {
                "symbol": "CONS10",
                "series": "EQ",
                "exDate": "18-Dec-2026",
                "subject": "Consolidation Of Equity Shares From Re 1 Per Share To Rs 10 Per Share",
                "isin": "INE400A01010",
            },
            {"symbol": "COMBO", "series": "EQ", "exDate": "18-Dec-2026", "subject": "Bonus 4:1", "isin": "INE500A01010"},
            {
                "symbol": "COMBO",
                "series": "EQ",
                "exDate": "18-Dec-2026",
                "subject": "Face Value Split (Sub-Division) - From Rs 2/- Per Share To Re 1/- Per Share",
                "isin": "INE500A01010",
            },
        ]

        fetcher = _StubBhavcopyFetcher(daily_frames={ex_day: bhav_df}, ca_entries=ca_entries)
        res = sync_latest_bhavcopy(
            store=store,
            target_date=ex_day,
            allow_yfinance_fallback=False,
            fetcher=fetcher,
        )
        assert res["status"] == "ok"
        assert res["adjusted_symbols"] == 5
        assert len(res["corporate_actions_applied"]) == 5

        # Verify 1D pre-ex adjustments
        bon11_1d = store.get_ohlcv("BON11", "1D")
        assert bon11_1d.iloc[-2]["close"] == pytest.approx(400.0)
        assert bon11_1d.iloc[-2]["volume"] == pytest.approx(2_000_000.0)
        assert bon11_1d.iloc[-1]["close"] == pytest.approx(402.0)

        bon12_1d = store.get_ohlcv("BON12", "1D")
        assert bon12_1d.iloc[-2]["close"] == pytest.approx(2000.0)
        assert bon12_1d.iloc[-2]["volume"] == pytest.approx(750_000.0)

        spl5_1d = store.get_ohlcv("SPL5", "1D")
        assert spl5_1d.iloc[-2]["close"] == pytest.approx(400.0)
        assert spl5_1d.iloc[-2]["volume"] == pytest.approx(2_000_000.0)

        cons10_1d = store.get_ohlcv("CONS10", "1D")
        assert cons10_1d.iloc[-2]["close"] == pytest.approx(120.0)
        assert cons10_1d.iloc[-2]["volume"] == pytest.approx(200_000.0)

        combo_1d = store.get_ohlcv("COMBO", "1D")
        assert combo_1d.iloc[-2]["close"] == pytest.approx(900.0)
        assert combo_1d.iloc[-2]["volume"] == pytest.approx(3_000_000.0)

        # Verify 1H adjusted cleanly
        bon11_1h = store.get_ohlcv("BON11", "1H", fetch_if_missing=False)
        assert bon11_1h["close"].iloc[-1] == pytest.approx(400.0)
        assert bon11_1h["volume"].iloc[-1] == pytest.approx(200_000.0)

        spl5_1h = store.get_ohlcv("SPL5", "1H", fetch_if_missing=False)
        assert spl5_1h["close"].iloc[-1] == pytest.approx(400.0)
        assert spl5_1h["volume"].iloc[-1] == pytest.approx(250_000.0)

        # Verify 1W cache invalidated & recomputed cleanly
        bon11_1w = store.get_ohlcv("BON11", "1W")
        assert bon11_1w["high"].max() == pytest.approx(412.0)

        # Verify 52W stats recomputed
        info_bon11 = store.get_symbol_info("BON11")
        assert info_bon11 is not None
        assert info_bon11.high_52w == pytest.approx(412.0)
        assert info_bon11.last_close == pytest.approx(402.0)
        assert info_bon11.prev_close == pytest.approx(400.0)

        # Verify fundamentals: BON11 pre-action scaled, BON12 post-action untouched
        raw_funds = store.get_stored_fundamentals()
        assert raw_funds["BON11"]["ref_price"] == pytest.approx(400.0)
        assert raw_funds["BON11"]["eps_ttm"] == pytest.approx(10.0)
        assert raw_funds["BON11"]["pe_ratio"] == pytest.approx(40.0)
        assert raw_funds["BON11"]["market_cap_cr"] == pytest.approx(16000.0)

        assert raw_funds["BON12"]["ref_price"] == pytest.approx(2000.0)
        assert raw_funds["BON12"]["eps_ttm"] == pytest.approx(33.33)

        # Verify ISIN: BON12 NOT overwritten by stale NSE CA ISIN; SPL5 updated to live Bhavcopy ISIN
        assert store.get_symbol_info("BON12").isin == "INE200A01010"  # type: ignore[union-attr]
        assert store.get_symbol_info("SPL5").isin == "INE300A01028"  # type: ignore[union-attr]

        # Verify persistence across fresh store reload
        reloaded = MarketDataStore(db_dir=tmp_path)
        assert reloaded.has_corporate_action("BON11", "2026-12-18")
        assert reloaded.get_ohlcv("BON11", "1D").iloc[-2]["close"] == pytest.approx(400.0)
        assert reloaded.get_ohlcv("BON11", "1H", fetch_if_missing=False).iloc[-1]["close"] == pytest.approx(400.0)


class TestIdempotencyAndGuards:
    def test_force_resync_and_already_adjusted_guards(self, tmp_path: Path) -> None:
        pre_days = pd.bdate_range("2026-12-07", "2026-12-17")
        ex_day = date(2026, 12, 18)
        syms = [
            {
                "symbol": "CHOICEIN",
                "name": "Choice Intl",
                "sector": "Finance",
                "industry": "Finance",
                "asset_type": "stock",
                "isin": "INE102B01014",
                "yf_ticker": "CHOICEIN.NS",
            },
            {
                "symbol": "SMOOTH",
                "name": "Already Smooth Co",
                "sector": "Tech",
                "industry": "Tech",
                "asset_type": "stock",
                "isin": "INE999A01010",
                "yf_ticker": "SMOOTH.NS",
            },
        ]
        daily = {
            "CHOICEIN": _make_flat_daily(pre_days, 780.0, 1_000_000.0),
            # Already split-adjusted before ex_day
            "SMOOTH": _make_flat_daily(pd.bdate_range("2026-12-07", "2026-12-18"), 390.0, 2_000_000.0),
        }
        # CHOICEIN 1H is ALREADY adjusted from Yahoo while 1D is unadjusted
        hourly = {
            "CHOICEIN": _make_hourly_for_days(pre_days[-3:], 390.0, 150_000.0),
            "SMOOTH": _make_hourly_for_days(pre_days[-3:], 390.0, 150_000.0),
        }
        store = _make_stock_store(tmp_path, syms, daily, hourly)

        bhav_df = pd.DataFrame(
            [
                {
                    "symbol": "CHOICEIN",
                    "timestamp": pd.Timestamp(ex_day),
                    "open": 395.0,
                    "high": 399.0,
                    "low": 380.0,
                    "close": 391.0,
                    "volume": 2_200_000.0,
                    "isin": "INE102B01014",
                },
                {
                    "symbol": "SMOOTH",
                    "timestamp": pd.Timestamp(ex_day),
                    "open": 392.0,
                    "high": 398.0,
                    "low": 385.0,
                    "close": 394.0,
                    "volume": 2_100_000.0,
                    "isin": "INE999A01010",
                },
            ]
        )
        ca_entries = [
            {"symbol": "CHOICEIN", "series": "EQ", "exDate": "18-Dec-2026", "subject": "Bonus 1:1"},
            {"symbol": "SMOOTH", "series": "EQ", "exDate": "18-Dec-2026", "subject": "Bonus 1:1"},
        ]
        fetcher = _StubBhavcopyFetcher(daily_frames={ex_day: bhav_df}, ca_entries=ca_entries)

        res1 = sync_latest_bhavcopy(
            store=store,
            target_date=ex_day,
            allow_yfinance_fallback=False,
            fetcher=fetcher,
        )
        # CHOICEIN 1D adjusted, but CHOICEIN 1H was ALREADY at 390 -> NOT double-halved!
        assert store.get_ohlcv("CHOICEIN", "1D").iloc[-2]["close"] == pytest.approx(390.0)
        assert store.get_ohlcv("CHOICEIN", "1H", fetch_if_missing=False).iloc[-1]["close"] == pytest.approx(390.0)
        choice_ledger = store.get_corporate_actions("CHOICEIN")[0]
        assert choice_ledger["applied_1d"] == 1
        assert choice_ledger["applied_1h"] == 0

        # SMOOTH was already continuous -> recorded with applied_1d=0 and NOT double-halved!
        assert store.get_ohlcv("SMOOTH", "1D").iloc[-2]["close"] == pytest.approx(390.0)
        smooth_ledger = store.get_corporate_actions("SMOOTH")[0]
        assert smooth_ledger["applied_1d"] == 0
        assert "already_adjusted" in smooth_ledger["notes"]
        assert res1["adjusted_symbols"] == 1

        # Re-running with force=True must be 100% idempotent
        res2 = sync_latest_bhavcopy(
            store=store,
            target_date=ex_day,
            force=True,
            allow_yfinance_fallback=False,
            fetcher=fetcher,
        )
        assert res2["adjusted_symbols"] == 0
        assert store.get_ohlcv("CHOICEIN", "1D").iloc[-2]["close"] == pytest.approx(390.0)
        assert store.get_ohlcv("SMOOTH", "1D").iloc[-2]["close"] == pytest.approx(390.0)

    def test_deferred_action_when_post_cutoff_bar_missing_then_applied(self, tmp_path: Path) -> None:
        pre_days = pd.bdate_range("2026-12-07", "2026-12-17")
        syms = [
            {
                "symbol": "UNTRADED",
                "name": "Untraded Ex Co",
                "sector": "Tech",
                "industry": "Tech",
                "asset_type": "stock",
                "isin": "INE777A01010",
                "yf_ticker": "UNTRADED.NS",
            }
        ]
        store = _make_stock_store(tmp_path, syms, {"UNTRADED": _make_flat_daily(pre_days, 500.0)})
        action = CorporateAction(
            symbol="UNTRADED",
            ex_date="2026-12-18",
            action_type="bonus",
            price_factor=0.5,
            volume_factor=2.0,
        )

        # Before Dec 18 bar arrives, action is deferred (not recorded)
        r1 = store.apply_corporate_actions([action])
        assert r1["adjusted_symbols"] == []
        assert r1["skipped"][0]["reason"] == "post_cutoff_bar_missing"
        assert not store.has_corporate_action("UNTRADED", "2026-12-18")
        assert store.get_ohlcv("UNTRADED", "1D").iloc[-1]["close"] == pytest.approx(500.0)

        # Once trading resumes on Dec 21 at post-bonus price, applying works cleanly
        store.upsert_daily_bars(
            pd.DataFrame(
                [
                    {
                        "symbol": "UNTRADED",
                        "timestamp": pd.Timestamp("2026-12-21"),
                        "open": 252.0,
                        "high": 256.0,
                        "low": 248.0,
                        "close": 255.0,
                        "volume": 2_000_000.0,
                    }
                ]
            )
        )
        r2 = store.apply_corporate_actions([action])
        assert r2["adjusted_symbols"] == ["UNTRADED"]
        assert store.has_corporate_action("UNTRADED", "2026-12-18")
        assert store.get_ohlcv("UNTRADED", "1D").iloc[-2]["close"] == pytest.approx(250.0)

    def test_yfinance_fallback_to_official_nse_upgrade_no_double_adjust(self, tmp_path: Path) -> None:
        pre_days = pd.bdate_range("2026-12-07", "2026-12-17")
        ex_day = date(2026, 12, 18)
        syms = [
            {
                "symbol": "CHOICEIN",
                "name": "Choice Intl",
                "sector": "Finance",
                "industry": "Finance",
                "asset_type": "stock",
                "isin": "INE102B01014",
                "yf_ticker": "CHOICEIN.NS",
            }
        ]
        store = _make_stock_store(tmp_path, syms, {"CHOICEIN": _make_flat_daily(pre_days, 780.0, 1_000_000.0)})

        # Step 1: NSE unavailable -> yfinance_fallback returns split-adjusted overlapping 10d frame
        yf_days = pd.bdate_range("2026-12-14", "2026-12-18")
        yf_df = pd.DataFrame(
            {
                "timestamp": yf_days,
                "open": [390.0, 390.0, 390.0, 390.0, 395.0],
                "high": [395.0, 395.0, 395.0, 395.0, 399.0],
                "low": [385.0, 385.0, 385.0, 385.0, 380.0],
                "close": [390.0, 390.0, 390.0, 390.0, 391.0],
                "volume": [2_000_000.0] * 5,
            }
        )
        fetcher_down = _StubBhavcopyFetcher(daily_frames={}, ca_entries=None)
        with (
            patch("yfinance.download", return_value=pd.DataFrame()),
            patch.object(bhavcopy_mod, "_extract_yf_batch_frames", return_value={"CHOICEIN": yf_df}),
            patch("backend.data.corporate_actions.fetch_yfinance_splits", return_value={ex_day: 2.0}),
        ):
            r_fb = sync_latest_bhavcopy(
                store=store,
                target_date=ex_day,
                allow_yfinance_fallback=True,
                fetcher=fetcher_down,
            )
        assert r_fb["source"] == "yfinance_fallback"
        assert r_fb["adjusted_symbols"] == 1
        assert store.get_ohlcv("CHOICEIN", "1D").iloc[-2]["close"] == pytest.approx(390.0)

        # Step 2: Official NSE Bhavcopy + CA API publish later -> upgrade must NOT double-adjust!
        bhav_df = pd.DataFrame(
            [
                {
                    "symbol": "CHOICEIN",
                    "timestamp": pd.Timestamp(ex_day),
                    "open": 395.0,
                    "high": 399.0,
                    "low": 379.0,
                    "close": 390.75,
                    "volume": 2_219_374.0,
                    "isin": "INE102B01014",
                }
            ]
        )
        fetcher_up = _StubBhavcopyFetcher(
            daily_frames={ex_day: bhav_df},
            ca_entries=[{"symbol": "CHOICEIN", "series": "EQ", "exDate": "18-Dec-2026", "subject": "Bonus 1:1"}],
        )
        r_up = sync_latest_bhavcopy(
            store=store,
            target_date=ex_day,
            allow_yfinance_fallback=False,
            fetcher=fetcher_up,
        )
        assert r_up["source"] == "nse_bhavcopy"
        assert r_up["adjusted_symbols"] == 0
        assert store.get_ohlcv("CHOICEIN", "1D").iloc[-2]["close"] == pytest.approx(390.0)
        assert store.get_ohlcv("CHOICEIN", "1D").iloc[-1]["close"] == pytest.approx(390.75)


class TestSecondaryFallbacksAndFalsePositives:
    def test_parse_bhavcopy_bytes_include_metadata_preserves_isin_and_prev_close(self) -> None:
        raw_zip = _make_udiff_zip(
            [
                {
                    "date": "2026-12-18",
                    "symbol": "CHOICEIN",
                    "open": 395.0,
                    "high": 398.95,
                    "low": 379.05,
                    "close": 390.75,
                    "prev_close": 773.25,
                    "volume": 2_219_374,
                    "isin": "INE102B01014",
                }
            ]
        )
        default_df = parse_bhavcopy_bytes(raw_zip)
        assert "isin" not in default_df.columns
        assert "prev_close" not in default_df.columns

        meta_df = parse_bhavcopy_bytes(raw_zip, include_metadata=True)
        assert meta_df.iloc[0]["isin"] == "INE102B01014"
        assert meta_df.iloc[0]["prev_close"] == pytest.approx(773.25)

    def test_daily_gap_and_isin_fallback_with_false_positive_guards(self, tmp_path: Path) -> None:
        pre_days = pd.bdate_range("2026-12-07", "2026-12-17")
        ex_day = date(2026, 12, 18)
        syms = [
            {
                "symbol": "SPLX",
                "name": "ISIN Split Co",
                "sector": "Finance",
                "industry": "Finance",
                "asset_type": "stock",
                "isin": "INE111A01010",
                "yf_ticker": "SPLX.NS",
            },
            {
                "symbol": "BONX",
                "name": "Gap Bonus Co",
                "sector": "Finance",
                "industry": "Finance",
                "asset_type": "stock",
                "isin": "INE222A01010",
                "yf_ticker": "BONX.NS",
            },
            {
                "symbol": "POLICYBZR",
                "name": "Crash Stock",
                "sector": "Fintech",
                "industry": "Fintech",
                "asset_type": "stock",
                "isin": "INE333A01010",
                "yf_ticker": "POLICYBZR.NS",
            },
            {
                "symbol": "HEGAM",
                "name": "Demerger Stock",
                "sector": "Materials",
                "industry": "Materials",
                "asset_type": "stock",
                "isin": "INE444A01010",
                "yf_ticker": "HEGAM.NS",
            },
        ]
        daily = {
            "SPLX": _make_flat_daily(pre_days, 1000.0),
            "BONX": _make_flat_daily(pre_days, 800.0),
            "POLICYBZR": _make_flat_daily(pre_days, 1886.3),
            "HEGAM": _make_flat_daily(pre_days, 728.25),
        }
        store = _make_stock_store(tmp_path, syms, daily)

        incoming = pd.DataFrame(
            [
                # Face-value split: ISIN changed + price 1/5
                {"symbol": "SPLX", "timestamp": pd.Timestamp(ex_day), "open": 202.0, "high": 205.0, "low": 198.0, "close": 201.0, "volume": 5_000_000.0, "isin": "INE111A01028"},
                # 1:1 bonus: ISIN unchanged, sustained open+close gap
                {"symbol": "BONX", "timestamp": pd.Timestamp(ex_day), "open": 404.0, "high": 410.0, "low": 396.0, "close": 401.0, "volume": 2_000_000.0, "isin": "INE222A01010"},
                # Genuine -36% intraday crash (open -10%, close -36%) -> must NOT trigger
                {"symbol": "POLICYBZR", "timestamp": pd.Timestamp(ex_day), "open": 1697.7, "high": 1697.7, "low": 1207.2, "close": 1207.2, "volume": 27_000_000.0, "isin": "INE333A01010"},
                # Genuine -63% demerger (no yfinance split) -> must NOT trigger
                {"symbol": "HEGAM", "timestamp": pd.Timestamp(ex_day), "open": 260.0, "high": 273.0, "low": 250.0, "close": 272.2, "volume": 3_600_000.0, "isin": "INE444A01010"},
            ]
        )

        mock_splits = {
            "SPLX.NS": {ex_day: 5.0},
            "BONX.NS": {ex_day: 2.0},
            "POLICYBZR.NS": {},
            "HEGAM.NS": {},
        }
        actions = detect_fallback_actions_from_daily_gap(
            incoming,
            store,
            yf_splits_fetcher=lambda t: mock_splits.get(t, {}),
        )
        by_sym = {a.symbol: a for a in actions}
        assert set(by_sym.keys()) == {"SPLX", "BONX"}
        assert by_sym["SPLX"].price_factor == pytest.approx(0.2)
        assert by_sym["SPLX"].new_isin == "INE111A01028"
        assert by_sym["BONX"].price_factor == pytest.approx(0.5)
        assert "POLICYBZR" not in by_sym
        assert "HEGAM" not in by_sym

    def test_sync_recent_hourly_overlap_detects_and_adjusts_1d_and_1h(self, tmp_path: Path) -> None:
        days_1d = pd.bdate_range("2026-12-07", "2026-12-18")
        ex_day = date(2026, 12, 18)
        syms = [
            {
                "symbol": "CHOICEIN",
                "name": "Choice Intl",
                "sector": "Finance",
                "industry": "Finance",
                "asset_type": "stock",
                "isin": "INE102B01014",
                "yf_ticker": "CHOICEIN.NS",
            }
        ]
        # Store has unadjusted pre-Dec-18 1D + post-bonus Dec-18 1D, and unadjusted 1H through Dec-17
        df_1d = _make_flat_daily(days_1d, 780.0, 1_000_000.0)
        df_1d.loc[df_1d["timestamp"] == pd.Timestamp(ex_day), ["open", "high", "low", "close"]] = [
            395.0,
            399.0,
            380.0,
            391.0,
        ]
        df_1h_stored = _make_hourly_for_days(days_1d[:-1][-4:], 780.0, 100_000.0)
        store = _make_stock_store(tmp_path, syms, {"CHOICEIN": df_1d}, {"CHOICEIN": df_1h_stored})

        # Incoming 5d yfinance 1H has already-halved Dec 14-17 bars + new Dec 18 bars
        df_1h_incoming = _make_hourly_for_days(days_1d[-5:], 390.0, 100_000.0)

        # Direct unit check of overlap detector
        overlap = detect_actions_from_yfinance_overlap(
            symbol="CHOICEIN",
            yf_ticker="CHOICEIN.NS",
            incoming_df=df_1h_incoming,
            stored_df=df_1h_stored,
            store=store,
            is_hourly=True,
            yf_splits_fetcher=lambda _: {ex_day: 2.0},
        )
        assert len(overlap) == 1
        assert overlap[0].price_factor == pytest.approx(0.5)

        # E2E sync_recent_hourly call
        with (
            patch("yfinance.download", return_value=pd.DataFrame()),
            patch.object(bhavcopy_mod, "_extract_yf_batch_frames", return_value={"CHOICEIN": df_1h_incoming}),
            patch("backend.data.corporate_actions.fetch_yfinance_splits", return_value={ex_day: 2.0}),
        ):
            h_res = sync_recent_hourly(store=store, pause_seconds=0.0)

        assert h_res["status"] == "ok"
        assert h_res["adjusted_symbols"] == 1
        assert store.get_ohlcv("CHOICEIN", "1D").iloc[-2]["close"] == pytest.approx(390.0)
        h_after = store.get_ohlcv("CHOICEIN", "1H", fetch_if_missing=False)
        assert h_after[h_after["timestamp"] < pd.Timestamp(ex_day)]["close"].iloc[-1] == pytest.approx(390.0)
        assert h_after[h_after["timestamp"] >= pd.Timestamp(ex_day)]["close"].iloc[0] == pytest.approx(390.0)


class TestDownstreamIntegrations:
    def test_ingest_year_boundary_cliff_detection_and_repair(self, tmp_path: Path) -> None:
        days_2025 = pd.bdate_range("2025-12-15", "2025-12-31")
        days_2026 = pd.bdate_range("2026-01-01", "2026-06-12")
        # Yahoo calendar-year bug: 2025 unadjusted (4200), 2026 adjusted by 2/3 (2800), smooth on 2026-06-04
        df_2025 = _make_flat_daily(days_2025, 4200.0, 400_000.0)
        df_2026 = _make_flat_daily(days_2026, 2800.0, 600_000.0)
        df_trent = pd.concat([df_2025, df_2026], ignore_index=True)

        cliffs = detect_yahoo_year_boundary_cliffs(
            "TRENT",
            df_trent,
            {date(2026, 6, 4): 1.5},
        )
        assert len(cliffs) == 1
        assert cliffs[0].ex_date == "2026-06-04"
        assert cliffs[0].effective_cutoff_date == "2026-01-01"
        assert cliffs[0].price_factor == pytest.approx(2.0 / 3.0)
        assert cliffs[0].volume_factor == pytest.approx(1.5)

        with patch.object(ingest_mod, "fetch_yfinance_splits", return_value={date(2026, 6, 4): 1.5}):
            detected = ingest_mod._detect_ingest_year_boundary_cliffs(
                stock_daily={"TRENT": df_trent},
                ticker_by_sym={"TRENT": "TRENT.NS"},
            )
        assert len(detected) == 1

        store = _make_stock_store(
            tmp_path,
            [
                {
                    "symbol": "TRENT",
                    "name": "Trent Ltd.",
                    "sector": "Retail",
                    "industry": "Retail",
                    "asset_type": "stock",
                    "isin": "INE849A01020",
                    "yf_ticker": "TRENT.NS",
                }
            ],
            {"TRENT": df_trent},
        )
        rep = store.apply_corporate_actions(detected)
        assert rep["adjusted_symbols"] == ["TRENT"]
        repaired = store.get_ohlcv("TRENT", "1D")
        dec31 = repaired[repaired["timestamp"] == pd.Timestamp("2025-12-31")].iloc[0]
        jan01 = repaired[repaired["timestamp"] == pd.Timestamp("2026-01-01")].iloc[0]
        assert dec31["close"] == pytest.approx(2800.0)
        assert dec31["volume"] == pytest.approx(600_000.0)
        assert jan01["open"] == pytest.approx(2800.0)

    def test_fundamentals_freshness_invalidated_by_corporate_action_ist(self) -> None:
        now_utc = datetime(2026, 12, 19, 10, 0, tzinfo=UTC)
        action_dt = date(2026, 12, 18)

        def _rec(updated_at: str) -> FundamentalRecord:
            return FundamentalRecord(
                symbol="CHOICEIN",
                name="Choice International Ltd.",
                sector="Financial Services",
                industry="Capital Markets",
                instrument_type="equity",
                market_cap_cr=17000.0,
                pe_ratio=64.0,
                ref_price=387.25,
                source="yfinance",
                updated_at=updated_at,
            )

        # 2026-12-18 18:00 UTC == 2026-12-18 23:30 IST (<= action_dt) -> STALE!
        assert not _is_record_fresh(
            _rec("2026-12-18T18:00:00Z"),
            now_utc=now_utc,
            stale_days=6,
            latest_action_date=action_dt,
        )
        # 2026-12-18 19:00 UTC == 2026-12-19 00:30 IST (> action_dt) -> FRESH!
        assert _is_record_fresh(
            _rec("2026-12-18T19:00:00Z"),
            now_utc=now_utc,
            stale_days=6,
            latest_action_date=action_dt,
        )

    def test_export_static_does_not_skip_when_adjusted_symbols_nonzero(self, tmp_path: Path) -> None:
        db_dir = tmp_path / "db"
        out_dir = tmp_path / "static_out"
        summary_path = tmp_path / "summary.json"
        days = pd.bdate_range("2026-09-01", "2026-12-18")
        _make_stock_store(
            db_dir,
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
                    "symbol": "CHOICEIN",
                    "name": "Choice International Ltd.",
                    "sector": "Financial Services",
                    "industry": "Financial Services",
                    "asset_type": "stock",
                    "isin": "INE102B01014",
                    "yf_ticker": "CHOICEIN.NS",
                },
            ],
            {
                "NIFTY 50": _make_flat_daily(days, 24000.0, 0.0),
                "CHOICEIN": _make_flat_daily(days, 390.0, 1_500_000.0),
            },
        )
        fake_bhav = {
            "status": "ok",
            "source": "nse_bhavcopy",
            "already_up_to_date": True,
            "updated_symbols": 0,
            "rows_upserted": 0,
            "adjusted_symbols": 1,
            "corporate_actions_applied": [
                {"symbol": "CHOICEIN", "ex_date": "2026-12-18", "price_factor": 0.5}
            ],
            "latest_date": "2026-12-18",
        }
        with patch.object(export_static_mod, "sync_latest_bhavcopy", return_value=fake_bhav):
            summary = export_static_bundle(
                out_dir=out_dir,
                db_dir=db_dir,
                refresh_bhavcopy=True,
                refresh_hourly=False,
                skip_export_if_unchanged=True,
                summary_json=summary_path,
            )

        assert summary["export_skipped"] is False
        assert summary["db_updated"] is True
        assert summary["adjusted_symbols"] == 1
        assert len(summary["corporate_actions_applied"]) == 1
        assert (out_dir / "meta.json").is_file()
        assert json.loads(summary_path.read_text(encoding="utf-8"))["adjusted_symbols"] == 1

    def test_scheduled_bhavcopy_sync_reloads_caches_when_only_adjusted_nonzero(self) -> None:
        mock_storage = MagicMock()
        mock_runtime = MagicMock()
        mock_runtime._resolve_storage.return_value = mock_storage

        fake_result = {
            "status": "ok",
            "updated_symbols": 0,
            "adjusted_symbols": 1,
            "synced_at": "2026-12-18T14:00:00+00:00",
        }
        with patch("backend.data.bhavcopy.sync_latest_bhavcopy", return_value=fake_result):
            updated = api_main_mod._run_scheduled_bhavcopy_sync(mock_runtime)

        assert updated == 0
        mock_storage.reload.assert_called_once()
        mock_runtime.clear_feature_caches.assert_called_once()
        mock_runtime.warm_caches.assert_called_once()
        mock_runtime.db.set_meta.assert_called_once_with(
            "bhavcopy_last_sync", "2026-12-18T14:00:00+00:00"
        )

    def test_scan_and_repair_cli_helpers_offline_manual_idempotency(self, tmp_path: Path) -> None:
        days = pd.bdate_range("2026-12-07", "2026-12-18")
        df_1d = _make_flat_daily(days, 780.0, 1_000_000.0)
        df_1d.loc[df_1d["timestamp"] == pd.Timestamp("2026-12-18"), ["open", "high", "low", "close"]] = [
            395.0,
            399.0,
            380.0,
            391.0,
        ]
        store = _make_stock_store(
            tmp_path,
            [
                {
                    "symbol": "CHOICEIN",
                    "name": "Choice Intl",
                    "sector": "Finance",
                    "industry": "Finance",
                    "asset_type": "stock",
                    "isin": "INE102B01014",
                    "yf_ticker": "CHOICEIN.NS",
                }
            ],
            {"CHOICEIN": df_1d},
        )
        scan_dry = scan_store_corporate_actions(store, use_nse=False, use_yfinance=False)
        assert len(scan_dry["unconfirmed_discontinuities"]) == 1

        dry_res = repair_store_corporate_actions(
            store,
            manual_specs=["CHOICEIN:2026-12-18:0.5:bonus"],
            apply=False,
        )
        assert dry_res["mode"] == "dry_run"
        assert dry_res["planned_count"] == 1
        assert store.get_ohlcv("CHOICEIN", "1D").iloc[-2]["close"] == pytest.approx(780.0)

        app_res = repair_store_corporate_actions(
            store,
            manual_specs=["CHOICEIN:2026-12-18:0.5:bonus"],
            apply=True,
        )
        assert app_res["mode"] == "applied"
        assert app_res["adjusted_symbols"] == ["CHOICEIN"]
        assert store.get_ohlcv("CHOICEIN", "1D").iloc[-2]["close"] == pytest.approx(390.0)

        # Second repair run is a no-op
        app_res2 = repair_store_corporate_actions(
            store,
            manual_specs=["CHOICEIN:2026-12-18:0.5:bonus"],
            apply=True,
        )
        assert app_res2["adjusted_symbols"] == []
        assert app_res2["skipped_count"] == 1

    def test_cli_module_invocation_manual_repair_apply(self, tmp_path: Path) -> None:
        """Regression test for `python -m backend.data.corporate_actions` (__main__.CorporateAction)."""
        days = pd.bdate_range("2026-12-07", "2026-12-18")
        df_1d = _make_flat_daily(days, 780.0, 1_000_000.0)
        df_1d.loc[df_1d["timestamp"] == pd.Timestamp("2026-12-18"), ["open", "high", "low", "close"]] = [
            395.0,
            399.0,
            380.0,
            391.0,
        ]
        _make_stock_store(
            tmp_path,
            [
                {
                    "symbol": "CHOICEIN",
                    "name": "Choice Intl",
                    "sector": "Finance",
                    "industry": "Finance",
                    "asset_type": "stock",
                    "isin": "INE102B01014",
                    "yf_ticker": "CHOICEIN.NS",
                }
            ],
            {"CHOICEIN": df_1d},
        )
        proc = subprocess.run(
            [
                sys.executable,
                "-m",
                "backend.data.corporate_actions",
                "--db-dir",
                str(tmp_path),
                "--offline",
                "--manual",
                "CHOICEIN:2026-12-18:0.5:bonus",
                "--apply",
            ],
            capture_output=True,
            text=True,
            check=False,
        )
        assert proc.returncode == 0, f"CLI failed: {proc.stderr}"
        payload = json.loads(proc.stdout)
        assert payload["mode"] == "applied"
        assert payload["adjusted_symbols"] == ["CHOICEIN"]
        reloaded = MarketDataStore(db_dir=tmp_path)
        assert reloaded.get_ohlcv("CHOICEIN", "1D").iloc[-2]["close"] == pytest.approx(390.0)


@pytest.mark.skipif(
    not (DEFAULT_DB_DIR / "ohlcv_1d.parquet").exists(),
    reason="Populated market DB not present",
)
class TestPopulatedDBCorporateActions:
    def test_choicein_trent_concor_repaired_and_ledger_recorded(self) -> None:
        store = MarketDataStore(db_dir=DEFAULT_DB_DIR)

        # 1. Ledger contains all 3 repaired actions
        assert store.has_corporate_action("CHOICEIN", "2026-12-18")
        assert store.has_corporate_action("TRENT", "2026-06-04")
        assert store.has_corporate_action("CONCOR", "2025-07-04")

        # 2. CHOICEIN 1D smooth across Dec 17 -> Dec 18 + corrected 52W stats
        c1d = store.get_ohlcv("CHOICEIN", "1D")
        dec17 = c1d[c1d["timestamp"] == pd.Timestamp("2026-12-17")].iloc[0]
        dec18 = c1d[c1d["timestamp"] == pd.Timestamp("2026-12-18")].iloc[0]
        assert dec17["close"] == pytest.approx(386.625, rel=1e-4)
        assert dec17["volume"] == pytest.approx(2_590_538.0, rel=1e-4)
        assert dec18["open"] == pytest.approx(395.0, rel=1e-4)
        assert 0.95 <= (dec18["open"] / dec17["close"]) <= 1.06

        c_info = store.get_symbol_info("CHOICEIN")
        assert c_info is not None
        assert c_info.last_close is not None
        assert c_info.high_52w is not None
        c1d_as_of_dec21 = c1d[c1d["timestamp"] <= pd.Timestamp("2026-12-21")].tail(252)
        assert float(c1d_as_of_dec21["high"].max()) == pytest.approx(430.25, abs=0.05)
        assert float(c1d_as_of_dec21["low"].min()) == pytest.approx(284.35, abs=0.05)
        assert c_info.high_52w == pytest.approx(round(float(c1d["high"].tail(252).max()), 2), abs=0.05)
        assert c_info.isin == "INE102B01014"

        # 3. CHOICEIN 1H smooth across Dec 17 15:15 -> Dec 18 09:15 (while in 450-bar rolling window)
        c1h = store.get_ohlcv("CHOICEIN", "1H", fetch_if_missing=False)
        pre_1h_rows = c1h[c1h["timestamp"] < pd.Timestamp("2026-12-18")]
        post_1h_rows = c1h[c1h["timestamp"] >= pd.Timestamp("2026-12-18")]
        if not pre_1h_rows.empty and not post_1h_rows.empty:
            pre_1h = pre_1h_rows.iloc[-1]
            post_1h = post_1h_rows.iloc[0]
            assert pre_1h["close"] == pytest.approx(386.625, rel=1e-4)
            assert 0.95 <= (post_1h["open"] / pre_1h["close"]) <= 1.06

        # 4. CHOICEIN fundamentals stay on post-bonus scale (consistent with last_close, never halved)
        c_fund = store.get_stored_fundamentals()["CHOICEIN"]
        assert c_fund["ref_price"] is not None and float(c_fund["ref_price"]) > 0.0
        assert 0.65 <= (c_info.last_close / float(c_fund["ref_price"])) <= 1.50
        assert c_fund["eps_ttm"] is not None and float(c_fund["eps_ttm"]) > 0.0

        # 5. TRENT smooth across Dec 31 2025 -> Jan 1 2026 + valid ISIN preserved
        t1d = store.get_ohlcv("TRENT", "1D")
        t_dec31 = t1d[t1d["timestamp"] == pd.Timestamp("2025-12-31")].iloc[0]
        t_jan01 = t1d[t1d["timestamp"] == pd.Timestamp("2026-01-01")].iloc[0]
        assert 0.98 <= (t_jan01["open"] / t_dec31["close"]) <= 1.02
        t1d_as_of_dec21 = t1d[t1d["timestamp"] <= pd.Timestamp("2026-12-21")].tail(252)
        assert float(t1d_as_of_dec21["high"].max()) == pytest.approx(3465.0, abs=0.5)
        t_info = store.get_symbol_info("TRENT")
        assert t_info is not None
        assert t_info.high_52w == pytest.approx(round(float(t1d["high"].tail(252).max()), 2), abs=0.05)
        assert t_info.isin == "INE849A01020"

        # 6. CONCOR smooth across Dec 31 2024 -> Jan 1 2025 + valid ISIN preserved
        k1d = store.get_ohlcv("CONCOR", "1D")
        k_dec31 = k1d[k1d["timestamp"] == pd.Timestamp("2024-12-31")].iloc[0]
        k_jan01 = k1d[k1d["timestamp"] == pd.Timestamp("2025-01-01")].iloc[0]
        assert 0.98 <= (k_jan01["open"] / k_dec31["close"]) <= 1.02
        k_info = store.get_symbol_info("CONCOR")
        assert k_info is not None
        assert k_info.isin == "INE111A01025"

        # 7. Historical crashes and demergers were NOT adjusted
        for untouched_sym, untouched_dt in (
            ("POLICYBZR", "2026-09-24"),
            ("IEX", "2025-07-24"),
            ("INDUSINDBK", "2025-03-11"),
            ("HEGAM", "2026-09-07"),
            ("VEDL", "2026-04-30"),
            ("TMPV", "2025-10-14"),
            ("STLTECH", "2025-04-24"),
        ):
            assert not store.has_corporate_action(untouched_sym, untouched_dt)
        pb = store.get_ohlcv("POLICYBZR", "1D")
        assert pb[pb["timestamp"] == pd.Timestamp("2026-09-23")].iloc[0]["close"] == pytest.approx(1886.3, abs=0.1)
        assert pb[pb["timestamp"] == pd.Timestamp("2026-09-24")].iloc[0]["close"] == pytest.approx(1207.2, abs=0.1)
