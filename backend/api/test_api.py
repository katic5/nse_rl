"""Integration tests for the NSE Chart Similarity & Preference-Learning FastAPI backend."""

from __future__ import annotations

import json
import time
from datetime import UTC, datetime
from pathlib import Path
from typing import Any
from unittest.mock import patch
from zoneinfo import ZoneInfo

import numpy as np
import pandas as pd
import pytest
from fastapi.testclient import TestClient

from backend.api.db import AppStateDB
from backend.api.main import create_app, next_bhavcopy_sync_ist
from backend.api.routes_charts import MarketRuntime
from backend.api.schemas import FundamentalRecord as ApiFundamentalRecord
from backend.api.schemas import FundamentalsBundleResponse
from backend.data.fundamentals import FundamentalRecord as StoreFundamentalRecord
from backend.data.storage import MarketDataStore


def _make_ohlcv_df(
    closes: list[float],
    volumes: list[float] | None = None,
    start: str = "2025-01-01",
    freq: str = "B",
) -> pd.DataFrame:
    """Create a deterministic synthetic OHLCV DataFrame for fallback/unit tests."""
    n = len(closes)
    dates = pd.date_range(start=start, periods=n, freq=freq)
    c = np.asarray(closes, dtype=float)
    o = np.roll(c, 1)
    o[0] = c[0] * 0.995
    h = np.maximum(o, c) * 1.012
    low = np.minimum(o, c) * 0.988
    v = (
        np.asarray(volumes, dtype=float)
        if volumes is not None
        else np.full(n, 1_000_000.0, dtype=float)
    )
    return pd.DataFrame(
        {
            "timestamp": dates,
            "open": o,
            "high": h,
            "low": low,
            "close": c,
            "volume": v,
        }
    )


class _SyntheticStorage:
    """Minimal in-memory storage double for deterministic fallback tests."""

    def __init__(
        self,
        universe: list[dict[str, Any]],
        frames_1d: dict[str, pd.DataFrame],
    ) -> None:
        self._universe = universe
        self._frames_1d = frames_1d

    def get_universe(self) -> list[dict[str, Any]]:
        return self._universe

    def get_all_ohlcv(self, timeframe: str = "1D") -> dict[str, pd.DataFrame]:
        if timeframe == "1D":
            return dict(self._frames_1d)
        return {}

    def get_ohlcv(self, symbol: str, timeframe: str = "1D") -> pd.DataFrame | None:
        if timeframe == "1D":
            return self._frames_1d.get(symbol)
        return None


@pytest.fixture(scope="module")
def shared_runtime(tmp_path_factory: pytest.TempPathFactory) -> MarketRuntime:
    """Load real market data once per test module so tests stay fast."""
    temp_dir = tmp_path_factory.mktemp("shared_warmup")
    temp_db = AppStateDB(db_path=temp_dir / "readonly_warmup.db")
    runtime = MarketRuntime(db=temp_db)
    runtime.warm_caches()
    return runtime


@pytest.fixture()
def client(tmp_path: Path, shared_runtime: MarketRuntime) -> TestClient:
    """Create a TestClient with isolated SQLite app_state.db and shared warmed market cache."""
    db = AppStateDB(db_path=tmp_path / "app_state.db")
    runtime = MarketRuntime(db=db, storage=shared_runtime._storage)
    runtime.universe_meta = dict(shared_runtime.universe_meta)
    runtime.ohlcv_cache = dict(shared_runtime.ohlcv_cache)
    runtime.fundamentals_cache = dict(shared_runtime.fundamentals_cache)
    runtime.feature_cache = shared_runtime.feature_cache
    runtime.latest_date = shared_runtime.latest_date
    runtime.bhavcopy_last_sync = shared_runtime.bhavcopy_last_sync
    runtime.fundamentals_last_sync = shared_runtime.fundamentals_last_sync
    runtime.cache_ready = shared_runtime.cache_ready

    app = create_app(db=db, runtime=runtime, warm_on_startup=False)
    with TestClient(app) as test_client:
        yield test_client


# ---------------------------------------------------------------------------
# Health & Universe
# ---------------------------------------------------------------------------


def test_health_endpoint(client: TestClient) -> None:
    resp = client.get("/api/health")
    assert resp.status_code == 200
    data = resp.json()
    assert data["status"] == "ok"
    assert data["cache_ready"] is True
    assert data["universe_size"] >= 500
    assert data["stocks_loaded"] >= 495
    for idx in ("NIFTY 50", "NIFTY BANK", "SENSEX", "NIFTY SMLCAP 50"):
        assert idx in data["indices_loaded"]
    assert data["latest_date"] is not None
    assert set(data["timeframes_available"]) >= {"1D", "1W", "1H"}
    assert "fundamentals_last_sync" in data
    assert data["fundamentals_last_sync"] is None or isinstance(
        data["fundamentals_last_sync"], str
    )


def test_universe_search_and_filters(client: TestClient) -> None:
    full_resp = client.get("/api/universe")
    assert full_resp.status_code == 200
    full = full_resp.json()
    assert full["total"] >= 500
    assert len(full["sectors"]) >= 10

    idx_resp = client.get("/api/universe", params={"asset_type": "index"})
    assert idx_resp.status_code == 200
    idx_syms = {item["symbol"] for item in idx_resp.json()["items"]}
    assert {"NIFTY 50", "NIFTY BANK", "SENSEX", "NIFTY SMLCAP 50"}.issubset(idx_syms)

    q_resp = client.get("/api/universe", params={"q": "RELIANCE"})
    assert q_resp.status_code == 200
    assert q_resp.json()["items"][0]["symbol"] == "RELIANCE"
    assert q_resp.json()["items"][0]["near_52w_high_pct"] <= 0.01

    first_sector = full["sectors"][0]
    sec_resp = client.get("/api/universe", params={"sector": first_sector})
    assert sec_resp.status_code == 200
    assert sec_resp.json()["total"] > 0
    assert all(item["sector"] == first_sector for item in sec_resp.json()["items"])


# ---------------------------------------------------------------------------
# Charts & Technical Indicators
# ---------------------------------------------------------------------------


def test_chart_nifty50_default_and_timeframes(client: TestClient) -> None:
    # 1D default clean candlesticks
    r_1d = client.get("/api/chart/NIFTY 50", params={"timeframe": "1D", "bars": 180})
    assert r_1d.status_code == 200
    d1 = r_1d.json()
    assert d1["symbol"] == "NIFTY 50"
    assert d1["asset_type"] == "index"
    assert d1["timeframe"] == "1D"
    assert len(d1["candles"]) == 180
    assert isinstance(d1["candles"][-1]["time"], str)
    assert len(d1["candles"][-1]["time"]) == 10  # YYYY-MM-DD
    assert d1["active_indicators"] == []
    assert d1["indicators"] == []
    assert d1["stats"]["high_52w"] >= d1["stats"]["last_close"] * 0.99
    assert d1["current_feedback"] is None

    # Symbol alias resolution
    r_alias = client.get("/api/chart/NIFTY50", params={"timeframe": "1D", "bars": 60})
    assert r_alias.status_code == 200
    assert r_alias.json()["symbol"] == "NIFTY 50"

    # 1W timeframe
    r_1w = client.get("/api/chart/NIFTY 50", params={"timeframe": "1W", "bars": 80})
    assert r_1w.status_code == 200
    d_w = r_1w.json()
    assert d_w["timeframe"] == "1W"
    assert len(d_w["candles"]) >= 50
    assert isinstance(d_w["candles"][-1]["time"], str)

    # 1H timeframe uses integer Unix epoch seconds for lightweight-charts
    r_1h = client.get("/api/chart/NIFTY 50", params={"timeframe": "1H", "bars": 120})
    assert r_1h.status_code == 200
    d_h = r_1h.json()
    assert d_h["timeframe"] == "1H"
    assert len(d_h["candles"]) >= 50
    assert isinstance(d_h["candles"][-1]["time"], int)


def test_chart_all_indicators_and_error_handling(client: TestClient) -> None:
    indicators = [
        {"type": "ma", "params": {"period": 20}, "color": "#38bdf8"},
        {"type": "ema", "params": {"period": 50}, "color": "#f59e0b"},
        {"type": "volume", "params": {"ma_period": 20}},
        {"type": "rsi", "params": {"period": 14}, "color": "#a855f7"},
        {"type": "macd", "params": {"fast": 12, "slow": 26, "signal": 9}},
        {"type": "bb", "params": {"period": 20, "std": 2}},
    ]
    resp = client.get(
        "/api/chart/RELIANCE",
        params={"timeframe": "1D", "bars": 120, "indicators": json.dumps(indicators)},
    )
    assert resp.status_code == 200
    data = resp.json()
    assert len(data["indicators"]) == 6
    by_type = {s["type"]: s for s in data["indicators"]}
    assert by_type["sma"]["pane"] == "main"
    assert "value" in by_type["sma"]["lines"]
    assert by_type["ema"]["pane"] == "main"
    assert by_type["volume"]["pane"] == "volume"
    assert len(by_type["volume"]["histogram"]) == 120
    assert by_type["rsi"]["pane"] == "rsi"
    assert "rsi" in by_type["rsi"]["lines"]
    assert by_type["macd"]["pane"] == "macd"
    assert {"macd", "signal"} <= set(by_type["macd"]["lines"].keys())
    assert len(by_type["macd"]["histogram"]) == 120
    assert by_type["bb"]["pane"] == "main"
    assert {"upper", "middle", "lower"} <= set(by_type["bb"]["lines"].keys())

    # Special character symbols like M&M
    r_mm = client.get("/api/chart/M&M", params={"timeframe": "1D", "bars": 60})
    assert r_mm.status_code == 200
    assert r_mm.json()["symbol"] == "M&M"

    # Bad JSON indicators -> 400
    r_bad = client.get("/api/chart/RELIANCE", params={"indicators": "{not-valid-json"})
    assert r_bad.status_code == 400

    # Unknown symbol -> 404
    r_404 = client.get("/api/chart/NONEXISTENT_TICKER_XYZ")
    assert r_404.status_code == 404


# ---------------------------------------------------------------------------
# Similarity Search & Fallbacks
# ---------------------------------------------------------------------------


def test_similar_standard_and_indicator_aware(client: TestClient) -> None:
    # Standard candlesticks on NIFTY 50 1D
    t0 = time.perf_counter()
    r_std = client.post(
        "/api/similar",
        json={"symbol": "NIFTY 50", "timeframe": "1D", "active_indicators": [], "limit": 10},
    )
    elapsed_ms = (time.perf_counter() - t0) * 1000.0
    assert r_std.status_code == 200
    std_data = r_std.json()
    assert std_data["query_symbol"] == "NIFTY 50"
    assert std_data["candle_weight"] == 1.0
    assert std_data["indicator_weight"] == 0.0
    assert len(std_data["matches"]) == 10
    assert elapsed_ms < 500.0
    for match in std_data["matches"]:
        assert match["symbol"] != "NIFTY 50"
        assert 0.0 <= match["similarity_score"] <= 100.0
        assert match["indicator_score"] is None
        assert len(match["mini_candles"]) > 20
        assert match["mini_indicators"] == []

    # Timeframe switch (1W & 1H)
    r_1w = client.post(
        "/api/similar",
        json={"symbol": "NIFTY 50", "timeframe": "1W", "active_indicators": [], "limit": 6},
    )
    assert r_1w.status_code == 200
    assert r_1w.json()["query_timeframe"] == "1W"
    assert len(r_1w.json()["matches"]) == 6

    r_1h = client.post(
        "/api/similar",
        json={"symbol": "NIFTY 50", "timeframe": "1H", "active_indicators": [], "limit": 6},
    )
    assert r_1h.status_code == 200
    assert r_1h.json()["query_timeframe"] == "1H"
    assert isinstance(r_1h.json()["matches"][0]["mini_candles"][-1]["time"], int)

    # Indicator-aware similarity keeps candlesticks as majority weight (>0.5)
    inds = [
        {"type": "sma", "params": {"period": 20}},
        {"type": "sma", "params": {"period": 50}},
        {"type": "rsi", "params": {"period": 14}},
        {"type": "volume", "params": {"ma_period": 20}},
    ]
    r_ind = client.post(
        "/api/similar",
        json={
            "symbol": "RELIANCE",
            "timeframe": "1D",
            "active_indicators": inds,
            "limit": 8,
        },
    )
    assert r_ind.status_code == 200
    ind_data = r_ind.json()
    assert ind_data["candle_weight"] > 0.5
    assert ind_data["indicator_weight"] > 0.0
    assert len(ind_data["active_indicator_labels"]) == 4
    assert len(ind_data["matches"]) == 8
    first_match = ind_data["matches"][0]
    assert first_match["indicator_score"] is not None
    assert len(first_match["mini_indicators"]) == 4
    assert len(first_match["mini_indicators"][0]["values"]) == len(first_match["mini_candles"])


def test_similar_worst_case_fallbacks(tmp_path: Path) -> None:
    """Verify benchmark index fallback for NIFTY 50 and sector-first fallback for stocks."""
    bars = 90
    x = np.linspace(0, 1, bars)
    crash_down = (20000.0 * np.exp(-1.4 * x)).tolist()
    steady_up = (1000.0 * np.exp(0.9 * x)).tolist()
    parabolic_up = (500.0 * np.exp(1.1 * (x**1.6))).tolist()

    # 1. NIFTY 50 has no strong structural match anywhere -> falls back to benchmark indices
    idx_universe = [
        {"symbol": "NIFTY 50", "name": "Nifty 50", "sector": "Index", "industry": "Index", "asset_type": "index"},
        {"symbol": "NIFTY BANK", "name": "Nifty Bank", "sector": "Index", "industry": "Index", "asset_type": "index"},
        {"symbol": "SENSEX", "name": "BSE Sensex", "sector": "Index", "industry": "Index", "asset_type": "index"},
        {"symbol": "NIFTY SMLCAP 50", "name": "Nifty Smallcap 50", "sector": "Index", "industry": "Index", "asset_type": "index"},
        {"symbol": "ITPEER", "name": "IT Peer Ltd", "sector": "IT", "industry": "IT Services", "asset_type": "stock"},
    ]
    idx_frames = {
        "NIFTY 50": _make_ohlcv_df(crash_down),
        "NIFTY BANK": _make_ohlcv_df(steady_up),
        "SENSEX": _make_ohlcv_df(steady_up),
        "NIFTY SMLCAP 50": _make_ohlcv_df(parabolic_up),
        "ITPEER": _make_ohlcv_df(steady_up),
    }
    db1 = AppStateDB(db_path=tmp_path / "fallback_idx.db")
    rt1 = MarketRuntime(db=db1, storage=_SyntheticStorage(idx_universe, idx_frames))
    rt1.warm_caches()
    with TestClient(create_app(db=db1, runtime=rt1, warm_on_startup=False)) as tc1:
        r_idx = tc1.post(
            "/api/similar",
            json={"symbol": "NIFTY 50", "timeframe": "1D", "limit": 3},
        )
        assert r_idx.status_code == 200
        idx_matches = r_idx.json()["matches"]
        assert [m["symbol"] for m in idx_matches] == [
            "NIFTY BANK",
            "SENSEX",
            "NIFTY SMLCAP 50",
        ]
        assert all(m["is_fallback"] is True for m in idx_matches)

    # 2. Unique stock has no structural match -> falls back to same industry/sector first
    stk_universe = [
        {"symbol": "OUTLIER", "name": "Outlier Tech", "sector": "IT", "industry": "IT Services", "asset_type": "stock"},
        {"symbol": "ITPEER", "name": "IT Peer Ltd", "sector": "IT", "industry": "IT Services", "asset_type": "stock"},
        {"symbol": "BANKPEER", "name": "Bank Peer Ltd", "sector": "Financials", "industry": "Banks", "asset_type": "stock"},
    ]
    stk_frames = {
        "OUTLIER": _make_ohlcv_df(crash_down),
        "ITPEER": _make_ohlcv_df(steady_up),
        "BANKPEER": _make_ohlcv_df(steady_up),
    }
    db2 = AppStateDB(db_path=tmp_path / "fallback_stk.db")
    rt2 = MarketRuntime(db=db2, storage=_SyntheticStorage(stk_universe, stk_frames))
    rt2.warm_caches()
    with TestClient(create_app(db=db2, runtime=rt2, warm_on_startup=False)) as tc2:
        r_stk = tc2.post(
            "/api/similar",
            json={"symbol": "OUTLIER", "timeframe": "1D", "limit": 2},
        )
        assert r_stk.status_code == 200
        stk_matches = r_stk.json()["matches"]
        assert stk_matches[0]["symbol"] == "ITPEER"
        assert stk_matches[0]["is_fallback"] is True
        assert "industry" in (stk_matches[0]["fallback_reason"] or "").lower()


# ---------------------------------------------------------------------------
# Feedback Snapshots & For You Learning Loop
# ---------------------------------------------------------------------------


def test_feedback_snapshots_and_for_you_updates(client: TestClient) -> None:
    # Cold start For You
    r_cold = client.get("/api/for-you", params={"timeframe": "1D", "limit": 12, "mode": "all"})
    assert r_cold.status_code == 200
    cold = r_cold.json()
    assert cold["taste_profile"]["learning_stage"] == "cold_start"
    assert cold["taste_profile"]["total_likes"] == 0
    assert len(cold["items"]) == 12
    assert all(item["recommendation_type"] == "cold_start" for item in cold["items"])
    assert len(cold["items"][0]["mini_candles"]) > 20

    # Like first cold-start setup with active indicators, Dislike another
    liked_sym = cold["items"][0]["symbol"]
    disliked_sym = cold["items"][1]["symbol"]
    inds = [{"type": "sma", "params": {"period": 20}}, {"type": "rsi", "params": {"period": 14}}]

    r_like = client.post(
        "/api/feedback",
        json={
            "symbol": liked_sym,
            "timeframe": "1D",
            "action": "like",
            "active_indicators": inds,
        },
    )
    assert r_like.status_code == 201
    like_data = r_like.json()
    snap = like_data["snapshot"]
    assert snap["symbol"] == liked_sym
    assert snap["action"] == "like"
    assert len(snap["ohlcv_snapshot"]) >= 40
    assert len(snap["indicator_snapshot"]) == 2
    assert len(snap["feature_vector"]) > 10
    assert len(snap["factor_scores"]) >= 8
    assert like_data["taste_profile"]["total_likes"] == 1

    # Chart endpoint reflects current_feedback for exact rated moment
    r_chart = client.get(f"/api/chart/{liked_sym}", params={"timeframe": "1D"})
    assert r_chart.status_code == 200
    assert r_chart.json()["current_feedback"]["action"] == "like"
    assert r_chart.json()["current_feedback"]["id"] == snap["id"]

    # Record a dislike
    r_dislike = client.post(
        "/api/feedback",
        json={
            "symbol": disliked_sym,
            "timeframe": "1D",
            "action": "dislike",
            "active_indicators": [],
        },
    )
    assert r_dislike.status_code == 201
    dislike_id = r_dislike.json()["snapshot"]["id"]
    assert r_dislike.json()["taste_profile"]["total_dislikes"] == 1

    # List feedback returns newest first
    r_list = client.get("/api/feedback")
    assert r_list.status_code == 200
    listed = r_list.json()
    assert listed["total"] == 2
    assert listed["likes"] == 1
    assert listed["dislikes"] == 1
    assert listed["items"][0]["id"] == dislike_id

    # For You now shifts from cold_start to active learning with exploit + explore
    t0 = time.perf_counter()
    r_fy = client.get("/api/for-you", params={"timeframe": "1D", "limit": 12, "mode": "all"})
    fy_ms = (time.perf_counter() - t0) * 1000.0
    assert r_fy.status_code == 200
    assert fy_ms < 500.0
    fy = r_fy.json()
    assert fy["taste_profile"]["learning_stage"] != "cold_start"
    rec_types = {item["recommendation_type"] for item in fy["items"]}
    assert "exploit" in rec_types
    assert "explore" in rec_types
    # Exact rated (symbol, timeframe, window_end) snapshots are suppressed
    returned_keys = {(item["symbol"], item["timeframe"], item["window_end"]) for item in fy["items"]}
    assert (liked_sym, "1D", snap["window_end"]) not in returned_keys
    # Feed charts default to pure candlesticks without auto-inheriting liked indicators
    assert fy["items"][0]["mini_indicators"] == []

    # Mode filters: exploit only and explore only
    r_exp = client.get("/api/for-you", params={"timeframe": "1D", "limit": 6, "mode": "exploit"})
    assert r_exp.status_code == 200
    assert all(item["recommendation_type"] == "exploit" for item in r_exp.json()["items"])

    r_probe = client.get("/api/for-you", params={"timeframe": "1D", "limit": 6, "mode": "explore"})
    assert r_probe.status_code == 200
    assert all(item["recommendation_type"] == "explore" for item in r_probe.json()["items"])
    assert any(item["probe_hypothesis"] for item in r_probe.json()["items"])

    # Delete feedback snapshot
    r_del = client.delete(f"/api/feedback/{dislike_id}")
    assert r_del.status_code == 200
    assert r_del.json()["deleted"] is True
    assert r_del.json()["taste_profile"]["total_dislikes"] == 0

    assert client.delete("/api/feedback/does-not-exist").status_code == 404


def test_stateless_firestore_bridge_endpoints(client: TestClient) -> None:
    """Verify snapshot-preview, POST /api/for-you, and POST /api/taste-profile stay stateless."""
    inds = [{"type": "sma", "params": {"period": 20}}, {"type": "rsi", "params": {"period": 14}}]

    r_prev = client.post(
        "/api/snapshot-preview",
        json={
            "symbol": "RELIANCE",
            "timeframe": "1D",
            "action": "like",
            "active_indicators": inds,
        },
    )
    assert r_prev.status_code == 200
    snap = r_prev.json()
    assert snap["id"]
    assert snap["created_at"]
    assert snap["symbol"] == "RELIANCE"
    assert snap["action"] == "like"
    assert len(snap["ohlcv_snapshot"]) <= 120
    assert len(snap["feature_vector"]) <= 128
    assert len(snap["factor_scores"]) <= 20

    # Local SQLite must remain untouched
    assert client.get("/api/feedback").json()["total"] == 0

    # Sanitize snapshot to match exact Firestore hasOnly schema (dropping asset_type & change_pct)
    firestore_snap = {
        k: snap[k]
        for k in (
            "id",
            "symbol",
            "name",
            "sector",
            "timeframe",
            "action",
            "window_end",
            "last_close",
            "active_indicators",
            "ohlcv_snapshot",
            "indicator_snapshot",
            "feature_vector",
            "factor_scores",
            "created_at",
        )
    }

    r_tp = client.post("/api/taste-profile", json={"feedback_snapshots": [firestore_snap]})
    assert r_tp.status_code == 200
    tp = r_tp.json()
    assert tp["total_likes"] == 1
    assert tp["total_dislikes"] == 0
    assert tp["learning_stage"] != "cold_start"

    r_fy = client.post(
        "/api/for-you",
        json={
            "timeframe": "1D",
            "mode": "all",
            "limit": 10,
            "feedback_snapshots": [firestore_snap],
        },
    )
    assert r_fy.status_code == 200
    fy = r_fy.json()
    assert fy["taste_profile"]["total_likes"] == 1
    assert len(fy["items"]) == 10
    assert {"exploit", "explore"} <= {item["recommendation_type"] for item in fy["items"]}
    returned_keys = {(item["symbol"], item["timeframe"], item["window_end"]) for item in fy["items"]}
    assert ("RELIANCE", "1D", snap["window_end"]) not in returned_keys

    # Guest GET /api/for-you still sees 0 SQLite snapshots (cold start)
    r_guest = client.get("/api/for-you", params={"timeframe": "1D", "limit": 6})
    assert r_guest.status_code == 200
    assert r_guest.json()["taste_profile"]["learning_stage"] == "cold_start"
    assert client.get("/api/feedback").json()["total"] == 0


def test_feed_full_universe_pagination_and_12_index_strip(client: TestClient) -> None:
    """Verify full-universe Feed pagination aliases and all 12 index strip symbols."""
    index_strip = [
        "NIFTY 50",
        "NIFTY BANK",
        "SENSEX",
        "NIFTY NEXT 50",
        "NIFTY MIDCAP 50",
        "NIFTY SMLCAP 50",
        "NIFTY IT",
        "NIFTY AUTO",
        "NIFTY REALTY",
        "NIFTY PHARMA",
        "NIFTY METAL",
        "GOLDBEES",
    ]
    universe_syms = {item["symbol"] for item in client.get("/api/universe").json()["items"]}
    for sym in index_strip:
        assert sym in universe_syms, f"Missing index strip symbol: {sym}"
        r_chart = client.get(f"/api/chart/{sym}", params={"timeframe": "1D", "bars": 60})
        assert r_chart.status_code == 200
        assert len(r_chart.json()["candles"]) >= 40

    # Paginate across the entire eligible stock-only universe via GET /api/feed with zero duplicates
    seen: list[str] = []
    offset = 0
    page_size = 150
    total_eligible = None
    while True:
        r_page = client.get(
            "/api/feed",
            params={"timeframe": "1D", "mode": "all", "limit": page_size, "offset": offset},
        )
        assert r_page.status_code == 200
        page = r_page.json()
        if total_eligible is None:
            total_eligible = page["total_eligible"]
            assert total_eligible == 500
            assert len(page["items"][0]["mini_candles"]) == 65
        assert page["offset"] == offset
        assert page["total_eligible"] == total_eligible
        for item in page["items"]:
            assert item["asset_type"] == "stock"
            assert item["symbol"] != "GOLDBEES"
            assert item["sector"] != "Gold ETF"
        seen.extend(item["symbol"] for item in page["items"])
        offset += len(page["items"])
        if not page["has_more"]:
            break
    assert len(seen) == total_eligible == 500
    assert len(set(seen)) == 500

    # Out-of-bounds offset returns empty slice cleanly
    r_oob = client.get("/api/for-you", params={"timeframe": "1D", "limit": 24, "offset": 9999})
    assert r_oob.status_code == 200
    assert r_oob.json()["items"] == []
    assert r_oob.json()["has_more"] is False

    # Stateless POST /api/feed alias supports offset pagination with descending exploit scores
    snap = client.post(
        "/api/snapshot-preview",
        json={"symbol": "RELIANCE", "timeframe": "1D", "action": "like", "active_indicators": []},
    ).json()
    p1 = client.post(
        "/api/feed",
        json={
            "timeframe": "1D",
            "mode": "exploit",
            "limit": 24,
            "offset": 0,
            "feedback_snapshots": [snap],
        },
    ).json()
    p2 = client.post(
        "/api/feed",
        json={
            "timeframe": "1D",
            "mode": "exploit",
            "limit": 24,
            "offset": 24,
            "feedback_snapshots": [snap],
        },
    ).json()
    assert p1["has_more"] is True
    assert p1["total_eligible"] == p2["total_eligible"]
    assert p1["items"][-1]["affinity_score"] >= p2["items"][0]["affinity_score"]
    assert {i["symbol"] for i in p1["items"]}.isdisjoint({i["symbol"] for i in p2["items"]})


# ---------------------------------------------------------------------------
# Layouts CRUD & Persistence Across Restarts
# ---------------------------------------------------------------------------


def test_layouts_crud_and_persistence_across_restarts(
    tmp_path: Path,
    shared_runtime: MarketRuntime,
) -> None:
    db_file = tmp_path / "persistent_state.db"

    def _build_client() -> TestClient:
        db = AppStateDB(db_path=db_file)
        rt = MarketRuntime(db=db, storage=shared_runtime._storage)
        rt.universe_meta = dict(shared_runtime.universe_meta)
        rt.ohlcv_cache = dict(shared_runtime.ohlcv_cache)
        rt.feature_cache = shared_runtime.feature_cache
        rt.latest_date = shared_runtime.latest_date
        rt.cache_ready = True
        return TestClient(create_app(db=db, runtime=rt, warm_on_startup=False))

    # Session 1: verify seeded layouts, create custom layout + feedback snapshot
    with _build_client() as tc1:
        r_init = tc1.get("/api/layouts")
        assert r_init.status_code == 200
        layouts = r_init.json()["items"]
        assert len(layouts) == 2
        default_layout = next(lay for lay in layouts if lay["is_default"])
        assert default_layout["name"] == "Standard Candlesticks"
        assert default_layout["indicators"] == []

        r_create = tc1.post(
            "/api/layouts",
            json={
                "name": "Breakout Scanner",
                "is_default": True,
                "timeframe": "1W",
                "indicators": [
                    {"type": "ema", "params": {"period": 20}, "color": "#22c55e"},
                    {"type": "volume", "params": {"ma_period": 20}},
                ],
                "chart_options": {"logScale": True},
            },
        )
        assert r_create.status_code == 201
        created = r_create.json()
        layout_id = created["id"]
        assert created["is_default"] is True

        r_upd = tc1.put(
            f"/api/layouts/{layout_id}",
            json={"name": "Weekly Breakout Pro", "timeframe": "1W"},
        )
        assert r_upd.status_code == 200
        assert r_upd.json()["name"] == "Weekly Breakout Pro"

        r_fb = tc1.post(
            "/api/feedback",
            json={
                "symbol": "TCS",
                "timeframe": "1D",
                "action": "like",
                "active_indicators": [{"type": "sma", "params": {"period": 50}}],
            },
        )
        assert r_fb.status_code == 201
        fb_id = r_fb.json()["snapshot"]["id"]

    # Session 2: brand new app/DB instance reading the same SQLite file
    with _build_client() as tc2:
        r_layouts2 = tc2.get("/api/layouts")
        assert r_layouts2.status_code == 200
        layouts2 = r_layouts2.json()["items"]
        assert layouts2[0]["id"] == layout_id
        assert layouts2[0]["name"] == "Weekly Breakout Pro"
        assert layouts2[0]["is_default"] is True
        assert sum(1 for lay in layouts2 if lay["is_default"]) == 1

        r_fb2 = tc2.get("/api/feedback")
        assert r_fb2.status_code == 200
        assert r_fb2.json()["total"] == 1
        assert r_fb2.json()["items"][0]["id"] == fb_id
        assert r_fb2.json()["items"][0]["symbol"] == "TCS"

        # Delete custom layout and verify another layout becomes default
        r_del = tc2.delete(f"/api/layouts/{layout_id}")
        assert r_del.status_code == 200
        assert r_del.json()["deleted"] is True
        remaining = tc2.get("/api/layouts").json()["items"]
        assert all(lay["id"] != layout_id for lay in remaining)
        assert any(lay["is_default"] for lay in remaining)

        assert tc2.delete("/api/layouts/missing-id").status_code == 404


# ---------------------------------------------------------------------------
# Watchlist CRUD & Persistence Across Restarts
# ---------------------------------------------------------------------------


def test_watchlist_crud_and_persistence(
    tmp_path: Path,
    shared_runtime: MarketRuntime,
) -> None:
    db_file = tmp_path / "watchlist_state.db"

    def _build_client() -> TestClient:
        db = AppStateDB(db_path=db_file)
        rt = MarketRuntime(db=db, storage=shared_runtime._storage)
        rt.universe_meta = dict(shared_runtime.universe_meta)
        rt.ohlcv_cache = dict(shared_runtime.ohlcv_cache)
        rt.feature_cache = shared_runtime.feature_cache
        rt.latest_date = shared_runtime.latest_date
        rt.cache_ready = True
        return TestClient(create_app(db=db, runtime=rt, warm_on_startup=False))

    with _build_client() as tc1:
        assert tc1.get("/api/watchlist").json()["items"] == []

        # Whitespace-only symbol is rejected with 400
        r_ws = tc1.post(
            "/api/watchlist",
            json={"symbol": "   ", "timeframe": "1D"},
        )
        assert r_ws.status_code == 400
        assert r_ws.json()["detail"] == "Symbol cannot be empty"

        r_add1 = tc1.post(
            "/api/watchlist",
            json={"symbol": "RELIANCE", "timeframe": "1D"},
        )
        assert r_add1.status_code == 201
        d1 = r_add1.json()
        assert d1["symbol"] == "RELIANCE"
        assert d1["timeframe"] == "1D"
        assert d1["last_close"] > 0

        r_add2 = tc1.post(
            "/api/watchlist",
            json={"symbol": "M&M", "timeframe": "1W"},
        )
        assert r_add2.status_code == 201
        assert r_add2.json()["symbol"] == "M&M"

        # Symbol with space (NIFTY 50) and alias resolution (NIFTY50 -> NIFTY 50)
        r_add_idx = tc1.post(
            "/api/watchlist",
            json={"symbol": "NIFTY 50", "timeframe": "1D"},
        )
        assert r_add_idx.status_code == 201
        idx_data = r_add_idx.json()
        assert idx_data["symbol"] == "NIFTY 50"
        assert idx_data["asset_type"] == "index"
        assert idx_data["last_close"] > 0

        r_alias = tc1.post(
            "/api/watchlist",
            json={"symbol": "NIFTY50", "timeframe": "1W"},
        )
        assert r_alias.status_code == 201
        assert r_alias.json()["symbol"] == "NIFTY 50"
        assert r_alias.json()["timeframe"] == "1W"

        # Re-adding RELIANCE upserts cleanly without duplicates
        r_upd = tc1.post(
            "/api/watchlist",
            json={"symbol": "RELIANCE", "timeframe": "1H"},
        )
        assert r_upd.status_code == 201
        assert r_upd.json()["timeframe"] == "1H"

        listed = tc1.get("/api/watchlist").json()["items"]
        assert len(listed) == 3
        assert {item["symbol"] for item in listed} == {"RELIANCE", "M&M", "NIFTY 50"}
        assert next(i for i in listed if i["symbol"] == "NIFTY 50")["timeframe"] == "1W"

    # Persistence across restart + delete special symbols, spaces, aliases, and whitespace check
    with _build_client() as tc2:
        listed2 = tc2.get("/api/watchlist").json()["items"]
        assert len(listed2) == 3
        assert next(i for i in listed2 if i["symbol"] == "RELIANCE")["timeframe"] == "1H"
        assert next(i for i in listed2 if i["symbol"] == "NIFTY 50")["timeframe"] == "1W"

        r_del_ws = tc2.delete("/api/watchlist/%20%20%20")
        assert r_del_ws.status_code == 400
        assert r_del_ws.json()["detail"] == "Symbol cannot be empty"

        r_del = tc2.delete("/api/watchlist/M%26M")
        assert r_del.status_code == 200
        assert r_del.json() == {"deleted": True, "symbol": "M&M"}

        # Delete NIFTY 50 via URL-encoded space
        r_del_space = tc2.delete("/api/watchlist/NIFTY%2050")
        assert r_del_space.status_code == 200
        assert r_del_space.json() == {"deleted": True, "symbol": "NIFTY 50"}

        # Re-add via alias and delete via alias
        r_readd_alias = tc2.post(
            "/api/watchlist",
            json={"symbol": "nifty50", "timeframe": "1D"},
        )
        assert r_readd_alias.status_code == 201
        assert r_readd_alias.json()["symbol"] == "NIFTY 50"

        r_del_alias = tc2.delete("/api/watchlist/NIFTY50")
        assert r_del_alias.status_code == 200
        assert r_del_alias.json() == {"deleted": True, "symbol": "NIFTY 50"}

        remaining = tc2.get("/api/watchlist").json()["items"]
        assert [item["symbol"] for item in remaining] == ["RELIANCE"]

        assert tc2.delete("/api/watchlist/NOT_SAVED").status_code == 404


# ---------------------------------------------------------------------------
# Bhavcopy Refresh Endpoint
# ---------------------------------------------------------------------------


def test_refresh_bhavcopy_endpoint(tmp_path: Path) -> None:
    universe = [
        {"symbol": "NIFTY 50", "name": "Nifty 50", "sector": "Index", "industry": "Index", "asset_type": "index"},
        {"symbol": "RELIANCE", "name": "Reliance Industries", "sector": "Oil Gas", "industry": "Oil Gas", "asset_type": "stock"},
    ]
    frames = {
        "NIFTY 50": _make_ohlcv_df([25000.0 + i * 10 for i in range(60)]),
        "RELIANCE": _make_ohlcv_df([1200.0 + i * 2 for i in range(60)]),
    }
    db = AppStateDB(db_path=tmp_path / "refresh.db")
    runtime = MarketRuntime(db=db, storage=_SyntheticStorage(universe, frames))
    runtime.warm_caches()
    app = create_app(db=db, runtime=runtime, warm_on_startup=False)

    fake_sync_result = {
        "status": "ok",
        "updated_symbols": 497,
        "latest_date": "2026-12-14",
        "message": "Synced 497 symbols from NSE Bhavcopy.",
        "synced_at": "2026-12-14T10:30:00Z",
    }

    with (
        patch("backend.data.bhavcopy.sync_latest_bhavcopy", return_value=fake_sync_result),
        TestClient(app) as tc,
    ):
        resp = tc.post("/api/data/refresh-bhavcopy")
        assert resp.status_code == 200
        body = resp.json()
        assert body["status"] == "ok"
        assert body["updated_symbols"] == 497
        assert body["synced_at"] == "2026-12-14T10:30:00Z"

        health = tc.get("/api/health").json()
        assert health["bhavcopy_last_sync"] == "2026-12-14T10:30:00Z"


def test_next_bhavcopy_sync_ist_schedule() -> None:
    """Verify next_bhavcopy_sync_ist computes the next weekday 19:30 IST across edge cases."""
    ist = ZoneInfo("Asia/Kolkata")

    # Weekday before 19:30 IST -> same day at 19:30 IST (Wed 2026-12-16)
    wed_afternoon = datetime(2026, 12, 16, 15, 45, tzinfo=ist)
    assert next_bhavcopy_sync_ist(wed_afternoon) == datetime(2026, 12, 16, 19, 30, tzinfo=ist)

    # Weekday at or after 19:30 IST -> next weekday at 19:30 IST (Thu 2026-12-17)
    wed_exact = datetime(2026, 12, 16, 19, 30, tzinfo=ist)
    wed_late = datetime(2026, 12, 16, 21, 5, tzinfo=ist)
    assert next_bhavcopy_sync_ist(wed_exact) == datetime(2026, 12, 17, 19, 30, tzinfo=ist)
    assert next_bhavcopy_sync_ist(wed_late) == datetime(2026, 12, 17, 19, 30, tzinfo=ist)

    # Friday evening -> Monday 19:30 IST (Fri 2026-12-18 -> Mon 2026-12-21)
    fri_evening = datetime(2026, 12, 18, 20, 0, tzinfo=ist)
    assert next_bhavcopy_sync_ist(fri_evening) == datetime(2026, 12, 21, 19, 30, tzinfo=ist)

    # Saturday and Sunday -> Monday 19:30 IST
    sat_morning = datetime(2026, 12, 19, 10, 0, tzinfo=ist)
    sun_evening = datetime(2026, 12, 20, 22, 0, tzinfo=ist)
    assert next_bhavcopy_sync_ist(sat_morning) == datetime(2026, 12, 21, 19, 30, tzinfo=ist)
    assert next_bhavcopy_sync_ist(sun_evening) == datetime(2026, 12, 21, 19, 30, tzinfo=ist)

    # UTC input converts accurately to IST (Wed 13:00 UTC == Wed 18:30 IST)
    wed_utc = datetime(2026, 12, 16, 13, 0, tzinfo=UTC)
    assert next_bhavcopy_sync_ist(wed_utc) == datetime(2026, 12, 16, 19, 30, tzinfo=ist)


# ---------------------------------------------------------------------------
# Fundamentals Endpoints & Health Sync Metadata
# ---------------------------------------------------------------------------


def test_fundamentals_endpoints_full_universe_and_aliases(client: TestClient) -> None:
    """Verify GET /api/fundamentals and GET /api/fundamentals/{symbol:path} on the 512-symbol universe."""
    # 1. Full bundle returns all universe symbols with valid schema and zero ref_price leakage
    r_all = client.get("/api/fundamentals")
    assert r_all.status_code == 200
    raw_bundle = r_all.json()
    bundle = FundamentalsBundleResponse.model_validate(raw_bundle)
    assert bundle.version == 1
    assert bundle.count == len(bundle.items)
    assert bundle.count >= 512
    assert all("ref_price" not in item for item in raw_bundle["items"].values())

    # 2. Comma-separated filter with URL-encoded ampersand (?symbols=RELIANCE,M%26M)
    r_filtered = client.get("/api/fundamentals?symbols=RELIANCE,M%26M")
    assert r_filtered.status_code == 200
    filtered = FundamentalsBundleResponse.model_validate(r_filtered.json())
    assert filtered.count == 2
    assert set(filtered.items.keys()) == {"RELIANCE", "M&M"}
    assert filtered.items["M&M"].symbol == "M&M"

    # 3. Filter normalizes aliases/.NS/.BO suffixes, deduplicates, and ignores unknown symbols
    r_norm = client.get(
        "/api/fundamentals?symbols=reliance.ns,RELIANCE.BO,NIFTY50,UNKNOWN_TICKER_XYZ"
    )
    assert r_norm.status_code == 200
    norm_bundle = FundamentalsBundleResponse.model_validate(r_norm.json())
    assert norm_bundle.count == 2
    assert set(norm_bundle.items.keys()) == {"RELIANCE", "NIFTY 50"}

    # 4. Single-symbol lookups: standard, ampersand, hyphen, ETF, index, REIT, and aliases
    r_rel = client.get("/api/fundamentals/RELIANCE")
    assert r_rel.status_code == 200
    assert "ref_price" not in r_rel.json()
    rel = ApiFundamentalRecord.model_validate(r_rel.json())
    assert rel.symbol == "RELIANCE"
    assert rel.instrument_type == "equity"

    for path_sym in ("M&M", "M%26M", "M%26M.NS"):
        r_mm = client.get(f"/api/fundamentals/{path_sym}")
        assert r_mm.status_code == 200
        mm = ApiFundamentalRecord.model_validate(r_mm.json())
        assert mm.symbol == "M&M"
        assert mm.instrument_type == "equity"

    r_bajaj = client.get("/api/fundamentals/BAJAJ-AUTO")
    assert r_bajaj.status_code == 200
    bajaj = ApiFundamentalRecord.model_validate(r_bajaj.json())
    assert bajaj.symbol == "BAJAJ-AUTO"
    assert bajaj.instrument_type == "equity"

    r_gold = client.get("/api/fundamentals/GOLDBEES")
    assert r_gold.status_code == 200
    gold = ApiFundamentalRecord.model_validate(r_gold.json())
    assert gold.symbol == "GOLDBEES"
    assert gold.instrument_type == "etf"
    assert gold.source == "metadata_only"
    assert gold.market_cap_cr is None
    assert gold.pe_ratio is None

    for idx_path in ("NIFTY 50", "NIFTY%2050", "NIFTY50", "^NSEI"):
        r_idx = client.get(f"/api/fundamentals/{idx_path}")
        assert r_idx.status_code == 200
        idx = ApiFundamentalRecord.model_validate(r_idx.json())
        assert idx.symbol == "NIFTY 50"
        assert idx.instrument_type == "index"
        assert idx.market_cap_cr is None
        assert idx.roe_pct is None
        assert idx.debt_to_equity is None

    for alias_path, expected in (
        ("RELIANCE.NS", "RELIANCE"),
        ("RELIANCE.BO", "RELIANCE"),
        ("EMBASSY.BO", "EMBASSY"),
        ("GOLDBEES.NS", "GOLDBEES"),
    ):
        r_alias = client.get(f"/api/fundamentals/{alias_path}")
        assert r_alias.status_code == 200
        alias_rec = ApiFundamentalRecord.model_validate(r_alias.json())
        assert alias_rec.symbol == expected
        if expected == "EMBASSY":
            assert alias_rec.instrument_type == "reit"

    # 5. Unknown ticker returns HTTP 404
    r_404 = client.get("/api/fundamentals/NONEXISTENT_TICKER_XYZ")
    assert r_404.status_code == 404


def test_fundamentals_endpoints_isolated_store_scaling_and_health_sync(
    tmp_path: Path,
) -> None:
    """Verify populated fundamentals, daily Bhavcopy scaling, and /api/health sync timestamp."""
    store = MarketDataStore(db_dir=tmp_path / "market_db")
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
                "symbol": "M&M",
                "name": "Mahindra & Mahindra Ltd.",
                "sector": "Automobile and Auto Components",
                "industry": "Automobile and Auto Components",
                "asset_type": "stock",
                "isin": "INE101A01026",
                "yf_ticker": "M&M.NS",
            },
            {
                "symbol": "BAJAJ-AUTO",
                "name": "Bajaj Auto Ltd.",
                "sector": "Automobile and Auto Components",
                "industry": "Automobile and Auto Components",
                "asset_type": "stock",
                "isin": "INE917I01010",
                "yf_ticker": "BAJAJ-AUTO.NS",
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
        ]
    )

    def _series_ending(final_close: float) -> pd.DataFrame:
        closes = [final_close * 0.95 + (final_close * 0.05) * (i / 59.0) for i in range(60)]
        closes[-1] = final_close
        return _make_ohlcv_df(closes, start="2026-09-25")

    store.save_daily_dataset(
        {
            "NIFTY 50": _series_ending(25000.0),
            "GOLDBEES": _series_ending(76.0),
            "RELIANCE": _series_ending(1320.0),  # 1320 / 1200 = 1.10 -> scales daily
            "M&M": _series_ending(3000.0),
            "BAJAJ-AUTO": _series_ending(9000.0),
            "HDFCBANK": _series_ending(800.0),  # 800 / 1600 = 0.50 -> split guard skips
            "EMBASSY": _series_ending(410.0),
        }
    )
    latest_date = store.get_symbol_info("RELIANCE").latest_date

    # Before fundamentals sync: /api/health reports fundamentals_last_sync as None
    db_empty = AppStateDB(db_path=tmp_path / "state_empty.db")
    rt_empty = MarketRuntime(db=db_empty, storage=store)
    rt_empty.warm_caches()
    with TestClient(create_app(db=db_empty, runtime=rt_empty, warm_on_startup=False)) as tc_empty:
        h_empty = tc_empty.get("/api/health").json()
        assert h_empty["fundamentals_last_sync"] is None
        r_meta = tc_empty.get("/api/fundamentals/RELIANCE")
        assert r_meta.status_code == 200
        assert r_meta.json()["source"] == "metadata_only"

    # Save populated fundamentals rows and reload store
    store.save_fundamentals(
        [
            StoreFundamentalRecord(
                symbol="RELIANCE",
                name="Reliance Industries Ltd.",
                instrument_type="equity",
                sector="Oil Gas & Consumable Fuels",
                industry="Oil & Gas Refining & Marketing",
                summary="Reliance Industries operates refining, retail, and telecom.",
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
                updated_at="2026-12-20T02:40:00Z",
            ),
            StoreFundamentalRecord(
                symbol="M&M",
                name="Mahindra & Mahindra Ltd.",
                instrument_type="equity",
                sector="Automobile and Auto Components",
                industry="Auto Manufacturers",
                summary="Mahindra & Mahindra manufactures SUVs, tractors, and farm equipment.",
                headquarters="Mumbai, India",
                website="https://www.mahindra.com",
                market_cap_cr=418_417.6,
                pe_ratio=20.36,
                pb_ratio=3.98,
                roe_pct=20.07,
                debt_to_equity=1.33,
                dividend_yield_pct=0.94,
                eps_ttm=171.15,
                profit_margin_pct=8.56,
                ref_price=3000.0,
                source="yfinance",
                updated_at="2026-12-20T02:40:00Z",
            ),
            StoreFundamentalRecord(
                symbol="HDFCBANK",
                name="HDFC Bank Ltd.",
                instrument_type="equity",
                sector="Financial Services",
                industry="Banks - Regional",
                summary="HDFC Bank provides retail and corporate banking across India.",
                headquarters="Mumbai, India",
                website="https://www.hdfcbank.com",
                market_cap_cr=1_300_000.0,
                pe_ratio=19.0,
                pb_ratio=2.20,
                roe_pct=11.0,
                debt_to_equity=None,
                dividend_yield_pct=1.48,
                eps_ttm=45.7,
                profit_margin_pct=26.5,
                ref_price=1600.0,
                source="yfinance",
                updated_at="2026-12-20T02:40:00Z",
            ),
            StoreFundamentalRecord(
                symbol="EMBASSY",
                name="Embassy Office Parks REIT",
                instrument_type="reit",
                sector="Realty",
                industry="REIT - Office",
                summary="Embassy Office Parks REIT owns and operates business parks.",
                headquarters="Bengaluru, India",
                website="https://www.embassyofficeparks.com",
                market_cap_cr=40_035.2,
                pe_ratio=41.25,
                pb_ratio=1.94,
                roe_pct=4.58,
                debt_to_equity=1.19,
                dividend_yield_pct=6.20,
                eps_ttm=10.24,
                profit_margin_pct=19.49,
                ref_price=410.0,
                source="yfinance_bo",
                updated_at="2026-12-20T02:40:00Z",
            ),
        ],
        update_sync_meta=True,
    )
    expected_sync = store.get_fundamentals_last_sync()
    assert expected_sync is not None

    db_pop = AppStateDB(db_path=tmp_path / "state_pop.db")
    rt_pop = MarketRuntime(db=db_pop, storage=store)
    rt_pop.warm_caches()
    with TestClient(create_app(db=db_pop, runtime=rt_pop, warm_on_startup=False)) as tc:
        # Health exposes exact fundamentals_last_sync timestamp
        health = tc.get("/api/health").json()
        assert health["fundamentals_last_sync"] == expected_sync

        # Bundle returns all 7 symbols with expected sync metadata
        all_resp = tc.get("/api/fundamentals")
        assert all_resp.status_code == 200
        bundle = all_resp.json()
        assert bundle["count"] == 7
        assert bundle["fundamentals_last_sync"] == expected_sync
        assert all("ref_price" not in rec for rec in bundle["items"].values())

        # RELIANCE scaled by 1.10x from daily Bhavcopy close
        rel = tc.get("/api/fundamentals/RELIANCE.NS").json()
        assert rel["symbol"] == "RELIANCE"
        assert rel["market_cap_cr"] == pytest.approx(1_760_000.0)
        assert rel["pe_ratio"] == pytest.approx(22.0)
        assert rel["pb_ratio"] == pytest.approx(1.98)
        assert rel["dividend_yield_pct"] == pytest.approx(0.5)
        assert rel["price_adjusted_date"] == latest_date

        # HDFCBANK split guard (scale=0.50) keeps raw metrics and preserves bank null D/E
        hdfc = tc.get("/api/fundamentals/HDFCBANK").json()
        assert hdfc["market_cap_cr"] == pytest.approx(1_300_000.0)
        assert hdfc["pe_ratio"] == pytest.approx(19.0)
        assert hdfc["debt_to_equity"] is None
        assert hdfc["price_adjusted_date"] is None

        # Filtered query with M%26M + RELIANCE
        filt = tc.get("/api/fundamentals?symbols=RELIANCE,M%26M").json()
        assert filt["count"] == 2
        assert set(filt["items"].keys()) == {"RELIANCE", "M&M"}
        assert filt["items"]["M&M"]["pe_ratio"] == pytest.approx(20.36)

        # REIT via .BO alias, hyphenated symbol fallback, ETF, Index, and 404
        emb = tc.get("/api/fundamentals/EMBASSY.BO").json()
        assert emb["symbol"] == "EMBASSY"
        assert emb["instrument_type"] == "reit"
        assert emb["source"] == "yfinance_bo"

        bajaj = tc.get("/api/fundamentals/BAJAJ-AUTO").json()
        assert bajaj["symbol"] == "BAJAJ-AUTO"
        assert bajaj["source"] == "metadata_only"

        gold = tc.get("/api/fundamentals/GOLDBEES").json()
        assert gold["instrument_type"] == "etf"
        assert gold["source"] == "metadata_only"

        nifty = tc.get("/api/fundamentals/NIFTY%2050").json()
        assert nifty["symbol"] == "NIFTY 50"
        assert nifty["instrument_type"] == "index"
        assert nifty["source"] == "metadata_only"

        assert tc.get("/api/fundamentals/UNKNOWN_SYMBOL_404").status_code == 404
