"""Comprehensive quantitative unit tests for backend/engine."""

from __future__ import annotations

import numpy as np
import pandas as pd

from backend.engine import (
    UniverseEntry,
    UniverseFeatureCache,
    compute_weights,
    extract_base_features,
    extract_snapshot_features,
    find_similar,
    get_taste_profile,
    normalize_indicators,
    recommend_for_you,
)
from backend.engine.features import compute_rsi

# ---------------------------------------------------------------------------
# Deterministic synthetic OHLCV chart pattern builders
# ---------------------------------------------------------------------------


def _make_df(
    closes: np.ndarray,
    opens: np.ndarray | None = None,
    highs: np.ndarray | None = None,
    lows: np.ndarray | None = None,
    volumes: np.ndarray | None = None,
    end_date: str = "2026-01-15",
) -> pd.DataFrame:
    """Create a realistic OHLCV DataFrame from price arrays."""
    n = len(closes)
    c = np.asarray(closes, dtype=np.float64)
    if opens is None:
        o = np.empty(n, dtype=np.float64)
        o[0] = c[0] * 0.998
        o[1:] = c[:-1]
    else:
        o = np.asarray(opens, dtype=np.float64)

    body_hi = np.maximum(o, c)
    body_lo = np.minimum(o, c)
    spread = np.maximum(np.abs(c - o), c * 0.006)
    h = np.asarray(highs, dtype=np.float64) if highs is not None else body_hi + spread * 0.25
    lo = np.asarray(lows, dtype=np.float64) if lows is not None else body_lo - spread * 0.25
    h = np.maximum(h, body_hi)
    lo = np.minimum(lo, body_lo)
    v = (
        np.asarray(volumes, dtype=np.float64)
        if volumes is not None
        else np.full(n, 500_000.0, dtype=np.float64)
    )
    dates = pd.bdate_range(end=end_date, periods=n)
    return pd.DataFrame(
        {
            "timestamp": dates,
            "open": o,
            "high": h,
            "low": lo,
            "close": c,
            "volume": v,
        }
    )


def _pattern_ma20_breakout(
    base_price: float = 100.0,
    vol_base: float = 400_000.0,
    vol_surge_mult: float = 1.0,
    end_date: str = "2026-01-15",
) -> pd.DataFrame:
    """Flat-to-slightly-dipping consolidation below MA20, then crisp 3-bar breakout above MA20."""
    n = 120
    c = np.empty(n, dtype=np.float64)
    # Earlier steady rise then gentle pullback below MA20
    c[:85] = base_price * np.linspace(0.84, 1.00, 85)
    c[85:116] = base_price * (0.985 + 0.008 * np.sin(np.linspace(0, 4.0, 31)))
    c[112:117] = base_price * np.array([0.976, 0.974, 0.975, 0.977, 0.980])
    # Last 3 bars: strong bullish breakout cleanly above MA20 and prior range
    c[117:] = base_price * np.array([1.015, 1.045, 1.078])

    o = np.empty(n, dtype=np.float64)
    o[0] = c[0]
    o[1:] = c[:-1]
    o[117:] = c[116:119] * 0.999
    h = np.maximum(o, c) * 1.004
    lo = np.minimum(o, c) * 0.996
    v = np.full(n, vol_base, dtype=np.float64)
    v[117:] = vol_base * vol_surge_mult
    return _make_df(c, o, h, lo, v, end_date=end_date)


def _pattern_tight_base_near_52w(
    base_price: float = 200.0,
    vol_base: float = 350_000.0,
    end_date: str = "2026-01-15",
) -> pd.DataFrame:
    """Strong prior uptrend followed by a very tight 16-bar coil right under 52W high (NO breakout yet)."""
    n = 120
    c = np.empty(n, dtype=np.float64)
    c[:98] = base_price * np.linspace(0.62, 1.00, 98)
    # Very tight sideways coil around 0.988-0.995 of 52W high
    coil = np.array([0.992, 0.990, 0.993, 0.989, 0.991, 0.994, 0.990, 0.992,
                     0.991, 0.993, 0.990, 0.992, 0.991, 0.993, 0.991, 0.992,
                     0.991, 0.992, 0.990, 0.992, 0.991, 0.992])
    c[98:] = base_price * coil
    o = np.empty(n, dtype=np.float64)
    o[0] = c[0]
    o[1:] = c[:-1]
    h = np.maximum(o, c) * 1.003
    lo = np.minimum(o, c) * 0.997
    h[97] = base_price * 1.005  # 52W high right overhead
    v = np.full(n, vol_base, dtype=np.float64)
    v[105:] = vol_base * 0.65  # dry-up inside tight base
    return _make_df(c, o, h, lo, v, end_date=end_date)


def _pattern_ma50_support(
    base_price: float = 500.0,
    bullish_ma_align: bool = True,
    end_date: str = "2026-01-15",
) -> pd.DataFrame:
    """Uptrend where MA20 > MA50 and recent candle lows touch MA50 then hold above it."""
    n = 140
    c = np.empty(n, dtype=np.float64)
    if bullish_ma_align:
        # Strong uptrend so MA20 stays cleanly above MA50, then shallow pullback right onto MA50
        c[:128] = base_price * np.linspace(0.72, 1.24, 128)
        # Compute exact MA50 level ahead of pullback (~1.11 * base_price)
        ma50_target = float(np.mean(c[86:128])) * 1.01
        c[128:136] = np.linspace(base_price * 1.23, ma50_target * 1.018, 8)
        c[136:] = ma50_target * np.array([1.012, 1.008, 1.014, 1.022])
        o = np.empty(n, dtype=np.float64)
        o[0] = c[0]
        o[1:] = c[:-1]
        h = np.maximum(o, c) * 1.008
        lo = np.minimum(o, c) * 0.994
        # Exact intraday wick touch onto MA50 on last 2 bars while closes hold cleanly above MA50
        ma50_exact = float(np.mean(c[-50:]))
        lo[137] = ma50_exact * 0.999
        lo[138] = ma50_exact * 1.001
        c[138] = ma50_exact * 1.010
        o[139] = ma50_exact * 1.009
        lo[139] = ma50_exact * 1.003
        c[139] = ma50_exact * 1.015
        h[139] = ma50_exact * 1.020
    else:
        # Bearish alignment MA20 < MA50, trading below MA50
        c[:90] = base_price * np.linspace(1.25, 1.05, 90)
        c[90:136] = base_price * np.linspace(1.04, 0.88, 46)
        c[136:] = base_price * np.array([0.875, 0.870, 0.865, 0.858])
        o = np.empty(n, dtype=np.float64)
        o[0] = c[0]
        o[1:] = c[:-1]
        h = np.maximum(o, c) * 1.006
        lo = np.minimum(o, c) * 0.992
    return _make_df(c, o, h, lo, end_date=end_date)


def _pattern_downtrend_crash(
    base_price: float = 100.0,
    vol_base: float = 400_000.0,
    vol_surge_mult: float = 1.0,
    end_date: str = "2026-01-15",
) -> pd.DataFrame:
    """Steady breakdown / downtrend below MAs."""
    n = 120
    c = base_price * np.linspace(1.30, 0.88, n)
    c[-4:] = base_price * np.array([0.86, 0.83, 0.79, 0.75])
    o = np.empty(n, dtype=np.float64)
    o[0] = c[0]
    o[1:] = c[:-1]
    h = np.maximum(o, c) * 1.005
    lo = np.minimum(o, c) * 0.994
    v = np.full(n, vol_base, dtype=np.float64)
    v[-3:] = vol_base * vol_surge_mult
    return _make_df(c, o, h, lo, v, end_date=end_date)


def _pattern_rsi_extreme_high(base_price: float = 300.0) -> pd.DataFrame:
    """Relentless bullish run pushing RSI(14) cleanly above 82."""
    n = 120
    c = np.empty(n, dtype=np.float64)
    c[:95] = base_price * np.linspace(0.95, 1.02, 95)
    # 25 consecutive green bars pushing RSI > 84
    c[95:] = base_price * 1.02 * np.cumprod(np.full(25, 1.015))
    return _make_df(c)


def _pattern_rsi_neutral(base_price: float = 300.0) -> pd.DataFrame:
    """Gentle alternating drift with RSI(14) around ~50."""
    n = 120
    t = np.arange(n, dtype=np.float64)
    c = base_price * (1.0 + 0.015 * np.sin(t * 0.7) + 0.0002 * t)
    return _make_df(c)


def _pattern_rsi_oversold(base_price: float = 300.0) -> pd.DataFrame:
    """Sharp selloff pushing RSI(14) below 25."""
    n = 120
    c = np.empty(n, dtype=np.float64)
    c[:95] = base_price * np.linspace(1.05, 1.00, 95)
    c[95:] = base_price * np.cumprod(np.full(25, 0.985))
    return _make_df(c)


def _pattern_exotic_unique(base_price: float = 1500.0) -> pd.DataFrame:
    """Wild alternating gap-crash-spike shape that does not resemble smooth trends."""
    n = 120
    c = np.full(n, base_price, dtype=np.float64)
    # Dramatic V-crash, then vertical spike, then massive sudden reversal
    c[70:85] = base_price * np.linspace(1.0, 0.55, 15)
    c[85:100] = base_price * np.linspace(0.55, 1.45, 15)
    c[100:112] = base_price * np.linspace(1.45, 0.70, 12)
    c[112:] = base_price * np.array([1.15, 0.72, 1.18, 0.68, 1.22, 0.65, 1.25, 0.62])
    o = np.roll(c, 1)
    o[0] = c[0]
    h = np.maximum(o, c) * 1.04
    lo = np.minimum(o, c) * 0.96
    return _make_df(c, o, h, lo)


# ---------------------------------------------------------------------------
# PART 1: Similarity & Semantic Indicator Tests
# ---------------------------------------------------------------------------


def test_standard_candlestick_similarity_scale_invariant():
    """No indicators -> 100% candlestick weight and identical scores across ₹100 vs ₹5000."""
    universe = [
        UniverseEntry("Q_100", "Query 100", "Capital Goods", "Industrial", "stock", _pattern_ma20_breakout(100.0)),
        UniverseEntry("MATCH_5000", "Match 5000", "IT", "Software", "stock", _pattern_ma20_breakout(5000.0)),
        UniverseEntry("DOWN_100", "Down 100", "Capital Goods", "Industrial", "stock", _pattern_downtrend_crash(100.0)),
    ]
    res = find_similar("Q_100", universe=universe, timeframe="1D", active_indicators=[], limit=5)

    assert res["candle_weight"] == 1.0
    assert res["indicator_weight"] == 0.0
    assert res["matches"][0]["symbol"] == "MATCH_5000"
    assert res["matches"][0]["similarity_score"] >= 90.0
    assert res["matches"][0]["indicator_score"] is None
    assert res["matches"][0]["similarity_score"] > res["matches"][1]["similarity_score"] + 35.0


def test_ma20_breakout_matches_regardless_of_stock_price():
    """MA20 breakout at ₹100 MUST match MA20 breakout at ₹5000, NOT flat/bearish ₹100 stock."""
    universe = [
        UniverseEntry("BO_100", "Breakout 100", "Auto", "Auto", "stock", _pattern_ma20_breakout(100.0)),
        UniverseEntry("BO_5000", "Breakout 5000", "Pharma", "Pharma", "stock", _pattern_ma20_breakout(5000.0)),
        UniverseEntry("BEAR_100", "Bear 100", "Auto", "Auto", "stock", _pattern_downtrend_crash(100.0)),
        UniverseEntry("NEUT_100", "Neutral 100", "Auto", "Auto", "stock", _pattern_rsi_neutral(100.0)),
    ]
    inds = [{"type": "sma", "params": {"period": 20}, "visible": True}]
    res = find_similar("BO_100", universe=universe, timeframe="1D", active_indicators=inds, limit=4)

    assert 0.60 <= res["candle_weight"] <= 0.65
    assert abs(res["candle_weight"] + res["indicator_weight"] - 1.0) < 1e-6

    top = res["matches"][0]
    assert top["symbol"] == "BO_5000"
    assert top["similarity_score"] >= 90.0
    assert top["indicator_score"] is not None and top["indicator_score"] >= 90.0
    assert any("Breaking above MA20" in r for r in top["reasons"])


def test_ma50_support_and_ma20_gt_ma50_alignment_boost():
    """MA50 support matches MA50 support across prices & MA20 > MA50 alignment boosts score."""
    q_df = _pattern_ma50_support(base_price=400.0, bullish_ma_align=True)
    match_df = _pattern_ma50_support(base_price=3600.0, bullish_ma_align=True)
    bear_df = _pattern_ma50_support(base_price=400.0, bullish_ma_align=False)
    flat_df = _pattern_rsi_neutral(base_price=400.0)

    universe = [
        UniverseEntry("Q_SUP", "Query Sup", "Banks", "Banks", "stock", q_df),
        UniverseEntry("MATCH_SUP", "Match Sup", "FMCG", "FMCG", "stock", match_df),
        UniverseEntry("BEAR_MA", "Bear MA", "Banks", "Banks", "stock", bear_df),
        UniverseEntry("FLAT_MA", "Flat MA", "Banks", "Banks", "stock", flat_df),
    ]
    inds = [
        {"type": "sma", "params": {"period": 20}, "visible": True},
        {"type": "sma", "params": {"period": 50}, "visible": True},
    ]
    res = find_similar("Q_SUP", universe=universe, timeframe="1D", active_indicators=inds, limit=4)

    top = res["matches"][0]
    assert top["symbol"] == "MATCH_SUP"
    assert top["similarity_score"] >= 90.0
    assert any("MA20 > MA50" in r for r in top["reasons"])
    assert any("Support near MA50" in r for r in top["reasons"])

    scores = {m["symbol"]: m["similarity_score"] for m in res["matches"]}
    assert scores["MATCH_SUP"] > scores["FLAT_MA"] + 20.0
    assert scores["MATCH_SUP"] > scores["BEAR_MA"] + 35.0


def test_rsi_above_80_matches_rsi_above_80():
    """Absolute RSI value/regime (>80) must rank RSI > 80 decisively above neutral/oversold."""
    q_df = _pattern_rsi_extreme_high(250.0)
    hi_df = _pattern_rsi_extreme_high(4200.0)
    neut_df = _pattern_rsi_neutral(250.0)
    low_df = _pattern_rsi_oversold(250.0)

    # Confirm test fixtures genuinely exceed RSI 80
    assert compute_rsi(q_df["close"].to_numpy(), 14)[-1] > 80.0
    assert compute_rsi(hi_df["close"].to_numpy(), 14)[-1] > 80.0
    assert 40.0 <= compute_rsi(neut_df["close"].to_numpy(), 14)[-1] <= 60.0
    assert compute_rsi(low_df["close"].to_numpy(), 14)[-1] < 30.0

    universe = [
        UniverseEntry("Q_RSI80", "Query RSI80", "Metals", "Metals", "stock", q_df),
        UniverseEntry("HI_RSI80", "High RSI80", "IT", "IT", "stock", hi_df),
        UniverseEntry("NEUT_RSI", "Neutral RSI", "Metals", "Metals", "stock", neut_df),
        UniverseEntry("LOW_RSI", "Low RSI", "Metals", "Metals", "stock", low_df),
    ]
    inds = [{"type": "rsi", "params": {"period": 14}, "visible": True}]
    res = find_similar("Q_RSI80", universe=universe, timeframe="1D", active_indicators=inds, limit=4)

    top = res["matches"][0]
    assert top["symbol"] == "HI_RSI80"
    assert top["indicator_score"] >= 95.0
    assert any("RSI > 80" in r for r in top["reasons"])
    scores = {m["symbol"]: m["indicator_score"] for m in res["matches"]}
    assert scores["HI_RSI80"] > scores["NEUT_RSI"] + 60.0
    assert scores["HI_RSI80"] > scores["LOW_RSI"] + 75.0


def test_volume_surge_matches_relative_volume_not_raw_shares():
    """High relative recent volume matches relative volume surge across 50x different share counts."""
    q_df = _pattern_ma20_breakout(base_price=200.0, vol_base=200_000.0, vol_surge_mult=4.0)
    # 50x higher baseline share count, SAME 3.8x relative surge
    surge_df = _pattern_ma20_breakout(base_price=1800.0, vol_base=10_000_000.0, vol_surge_mult=3.8)
    # Same raw 200k baseline share count, NO surge (flat 0.9x)
    flat_vol_df = _pattern_ma20_breakout(base_price=200.0, vol_base=200_000.0, vol_surge_mult=0.9)

    universe = [
        UniverseEntry("Q_VOL", "Query Vol", "Energy", "Energy", "stock", q_df),
        UniverseEntry("SURGE_50X", "Surge 50x", "Pharma", "Pharma", "stock", surge_df),
        UniverseEntry("FLAT_VOL", "Flat Vol", "Energy", "Energy", "stock", flat_vol_df),
    ]
    inds = [{"type": "volume", "params": {"ma_period": 20}, "visible": True}]
    res = find_similar("Q_VOL", universe=universe, timeframe="1D", active_indicators=inds, limit=3)

    top = res["matches"][0]
    assert top["symbol"] == "SURGE_50X"
    assert any("Recent volume surge" in r for r in top["reasons"])
    by_sym = {m["symbol"]: m for m in res["matches"]}
    assert by_sym["SURGE_50X"]["indicator_score"] > by_sym["FLAT_VOL"]["indicator_score"] + 50.0
    assert by_sym["SURGE_50X"]["similarity_score"] > by_sym["FLAT_VOL"]["similarity_score"] + 15.0


def test_candlesticks_carry_majority_weight():
    """Candlesticks carry >50% (60-65%) weight both in weight math and behavioral ranking."""
    for count in (1, 2, 3, 5):
        specs = [
            {"type": "sma", "params": {"period": 20}},
            {"type": "sma", "params": {"period": 50}},
            {"type": "rsi", "params": {"period": 14}},
            {"type": "volume"},
            {"type": "macd"},
        ][:count]
        cw, iw, breakdown = compute_weights(normalize_indicators(specs))
        assert 0.60 <= cw <= 0.65
        assert cw > 0.50
        assert abs(cw + iw - 1.0) < 1e-6
        assert abs(sum(breakdown.values()) - 1.0) < 1e-6

    # Behavioral check:
    # Query = bullish breakout WITH 4x volume surge.
    # Cand A = IDENTICAL bullish breakout candles, NO volume surge (1.0x).
    # Cand B = OPPOSITE bearish breakdown crash candles, MATCHING 4x volume surge.
    # Because candlesticks carry 65% majority weight vs Volume 35%, Cand A MUST beat Cand B!
    universe = [
        UniverseEntry("Q", "Query", "IT", "IT", "stock", _pattern_ma20_breakout(300.0, vol_surge_mult=4.0)),
        UniverseEntry("GOOD_CANDLE_NO_VOL", "Good Candle", "IT", "IT", "stock", _pattern_ma20_breakout(300.0, vol_surge_mult=1.0)),
        UniverseEntry("BAD_CANDLE_YES_VOL", "Bad Candle", "IT", "IT", "stock", _pattern_downtrend_crash(300.0, vol_surge_mult=4.0)),
    ]
    res = find_similar(
        "Q",
        universe=universe,
        timeframe="1D",
        active_indicators=[{"type": "volume"}],
        limit=3,
    )
    assert res["matches"][0]["symbol"] == "GOOD_CANDLE_NO_VOL"
    assert res["matches"][0]["similarity_score"] > res["matches"][1]["similarity_score"] + 15.0


def test_fallback_prefers_industry_sector_for_unique_stock():
    """Unique stock with no strong structural match falls back to same sector/industry BEFORE price range."""
    unique_df = _pattern_exotic_unique(base_price=1500.0)
    # None of these smooth charts resemble the exotic zigzag crash-spike above soft_floor
    same_sec_diff_price = _pattern_ma20_breakout(base_price=240.0)
    diff_sec_same_price_1 = _pattern_ma20_breakout(base_price=1505.0)
    diff_sec_same_price_2 = _pattern_tight_base_near_52w(base_price=1490.0)

    universe = [
        UniverseEntry("EXOTIC_IT", "Exotic IT", "Information Technology", "IT Services", "stock", unique_df),
        UniverseEntry("PEER_IT", "Peer IT", "Information Technology", "IT Services", "stock", same_sec_diff_price),
        UniverseEntry("BANK_1500", "Bank 1500", "Financial Services", "Banks", "stock", diff_sec_same_price_1),
        UniverseEntry("PHARMA_1500", "Pharma 1500", "Healthcare", "Pharma", "stock", diff_sec_same_price_2),
    ]
    res = find_similar("EXOTIC_IT", universe=universe, timeframe="1D", limit=3, soft_floor=65.0)

    assert len(res["matches"]) == 3
    first = res["matches"][0]
    assert first["symbol"] == "PEER_IT"
    assert first["is_fallback"] is True
    assert "IT Services" in (first["fallback_reason"] or "") or "Information Technology" in (first["fallback_reason"] or "")


def test_nifty50_searches_stocks_first_then_falls_back_to_benchmark_indices():
    """NIFTY 50 returns matching stocks when strong matches exist, else falls back to NIFTY BANK, SENSEX, NIFTY SMLCAP 50."""
    # Case A: Strong stock match exists -> returns stock without fallback
    n50_normal = _pattern_ma20_breakout(24000.0)
    universe_a = [
        UniverseEntry("NIFTY 50", "NIFTY 50", "Index", "Index", "index", n50_normal),
        UniverseEntry("RELIANCE", "Reliance", "Energy", "Oil & Gas", "stock", _pattern_ma20_breakout(1300.0)),
        UniverseEntry("NIFTY BANK", "NIFTY BANK", "Index", "Index", "index", _pattern_downtrend_crash(52000.0)),
        UniverseEntry("SENSEX", "SENSEX", "Index", "Index", "index", _pattern_downtrend_crash(79000.0)),
        UniverseEntry("NIFTY SMLCAP 50", "NIFTY SMLCAP 50", "Index", "Index", "index", _pattern_downtrend_crash(8500.0)),
    ]
    res_a = find_similar("NIFTY 50", universe=universe_a, timeframe="1D", limit=3)
    assert res_a["matches"][0]["symbol"] == "RELIANCE"
    assert res_a["matches"][0]["is_fallback"] is False

    # Case B: No strong structural match anywhere -> benchmark indices fallback in canonical order
    n50_exotic = _pattern_exotic_unique(24000.0)
    universe_b = [
        UniverseEntry("NIFTY 50", "NIFTY 50", "Index", "Index", "index", n50_exotic),
        UniverseEntry("RELIANCE", "Reliance", "Energy", "Oil & Gas", "stock", _pattern_ma20_breakout(1300.0)),
        UniverseEntry("TCS", "TCS", "IT", "IT", "stock", _pattern_tight_base_near_52w(4100.0)),
        UniverseEntry("NIFTY SMLCAP 50", "NIFTY SMLCAP 50", "Index", "Index", "index", _pattern_downtrend_crash(8500.0)),
        UniverseEntry("SENSEX", "SENSEX", "Index", "Index", "index", _pattern_downtrend_crash(79000.0)),
        UniverseEntry("NIFTY BANK", "NIFTY BANK", "Index", "Index", "index", _pattern_downtrend_crash(52000.0)),
    ]
    res_b = find_similar("NIFTY 50", universe=universe_b, timeframe="1D", limit=3, soft_floor=65.0)
    top3_syms = [m["symbol"] for m in res_b["matches"][:3]]
    assert top3_syms == ["NIFTY BANK", "SENSEX", "NIFTY SMLCAP 50"]
    assert all(m["is_fallback"] is True for m in res_b["matches"][:3])
    assert all("Benchmark index" in (m["fallback_reason"] or "") for m in res_b["matches"][:3])


# ---------------------------------------------------------------------------
# PART 2: Preference Learning / Multi-Modal RL Recommender Tests
# ---------------------------------------------------------------------------


def _make_feedback(
    symbol: str,
    df: pd.DataFrame,
    action: str,
    timeframe: str = "1D",
    fb_id: str = "fb_1",
) -> dict:
    snap = extract_snapshot_features(df, symbol=symbol, timeframe=timeframe)
    return {
        "id": fb_id,
        "symbol": symbol,
        "timeframe": timeframe,
        "window_end": snap["window_end"],
        "action": action,
        "feature_vector": snap["feature_vector"],
        "factor_scores": snap["factor_scores"],
    }


def test_disliked_ticker_is_recommended_later_when_chart_structure_changes():
    """Disliking RELIANCE during a downtrend MUST NOT ban RELIANCE when it later forms a liked breakout."""
    # Historical moment 1: RELIANCE was crashing -> user Disliked it!
    rel_old_crash = _pattern_downtrend_crash(1200.0, end_date="2025-09-01")
    # User Liked crisp breakouts with volume surge on TRENT and BEL
    trent_bo = _pattern_ma20_breakout(6000.0, vol_surge_mult=3.2, end_date="2025-11-10")
    bel_bo = _pattern_ma20_breakout(320.0, vol_surge_mult=3.5, end_date="2025-11-12")

    feedback = [
        _make_feedback("RELIANCE", rel_old_crash, "dislike", fb_id="fb_rel_old"),
        _make_feedback("TRENT", trent_bo, "like", fb_id="fb_trent"),
        _make_feedback("BEL", bel_bo, "like", fb_id="fb_bel"),
    ]

    # Today (2026-01-15): RELIANCE has formed a textbook breakout with volume surge!
    rel_today_bo = _pattern_ma20_breakout(1450.0, vol_surge_mult=3.4, end_date="2026-01-15")
    # Exact snapshot rated on TRENT (same window_end 2025-11-10) should be suppressed
    universe = [
        UniverseEntry("RELIANCE", "Reliance", "Energy", "Oil & Gas", "stock", rel_today_bo),
        UniverseEntry("TRENT", "Trent", "Retail", "Retail", "stock", trent_bo),
        UniverseEntry("WEAK_A", "Weak A", "Auto", "Auto", "stock", _pattern_downtrend_crash(500.0)),
        UniverseEntry("WEAK_B", "Weak B", "Banks", "Banks", "stock", _pattern_downtrend_crash(800.0)),
        UniverseEntry("NEUT_C", "Neut C", "Pharma", "Pharma", "stock", _pattern_rsi_neutral(400.0)),
    ]

    rec = recommend_for_you(
        universe=universe,
        feedback_snapshots=feedback,
        timeframe="1D",
        limit=4,
        mode="exploit",
    )
    syms = [item["symbol"] for item in rec["items"]]

    # Exact already-rated TRENT snapshot is suppressed
    assert "TRENT" not in syms
    # Previously disliked RELIANCE is #1 because its NEW chart structure matches the user's liked style!
    assert syms[0] == "RELIANCE"
    assert rec["items"][0]["affinity_score"] >= 75.0


def test_multimodal_likes_yield_both_breakout_and_prebreakout_styles():
    """Liking BOTH a post-breakout AND a near-52W-high tight base yields 2 clusters and recommends BOTH styles."""
    liked_bo = _pattern_ma20_breakout(500.0, vol_surge_mult=3.5, end_date="2025-12-01")
    liked_coil = _pattern_tight_base_near_52w(1200.0, end_date="2025-12-02")

    feedback = [
        _make_feedback("LIKE_BO", liked_bo, "like", fb_id="fb_bo"),
        _make_feedback("LIKE_COIL", liked_coil, "like", fb_id="fb_coil"),
    ]

    profile = get_taste_profile(feedback)
    assert profile["learning_stage"] == "multi_modal"
    assert len(profile["clusters"]) >= 2

    universe = [
        UniverseEntry("CAND_BO_1", "Cand BO 1", "Capital Goods", "CapGoods", "stock", _pattern_ma20_breakout(300.0, vol_surge_mult=3.6)),
        UniverseEntry("CAND_BO_2", "Cand BO 2", "IT", "IT", "stock", _pattern_ma20_breakout(2100.0, vol_surge_mult=3.1)),
        UniverseEntry("CAND_COIL_1", "Cand Coil 1", "Pharma", "Pharma", "stock", _pattern_tight_base_near_52w(850.0)),
        UniverseEntry("CAND_COIL_2", "Cand Coil 2", "FMCG", "FMCG", "stock", _pattern_tight_base_near_52w(420.0)),
        UniverseEntry("CAND_DOWN_1", "Cand Down 1", "Metals", "Metals", "stock", _pattern_downtrend_crash(150.0)),
        UniverseEntry("CAND_DOWN_2", "Cand Down 2", "Auto", "Auto", "stock", _pattern_downtrend_crash(900.0)),
        UniverseEntry("CAND_NEUT", "Cand Neut", "Banks", "Banks", "stock", _pattern_rsi_neutral(600.0)),
    ]

    rec = recommend_for_you(
        universe=universe,
        feedback_snapshots=feedback,
        timeframe="1D",
        limit=4,
        mode="exploit",
    )
    assert rec["taste_profile"] == profile
    top_syms = {item["symbol"] for item in rec["items"]}
    # BOTH post-breakout candidates AND pre-breakout tight-base candidates MUST appear!
    assert top_syms & {"CAND_BO_1", "CAND_BO_2"}
    assert top_syms & {"CAND_COIL_1", "CAND_COIL_2"}
    # Distinct clusters represented
    cluster_ids = {item["cluster_id"] for item in rec["items"]}
    assert len(cluster_ids) >= 2


def test_active_exploration_surfaces_counterfactual_prebreakout_probe():
    """After liking only breakouts, active exploration probes tight-base pre-breakout coils."""
    liked_bo_1 = _pattern_ma20_breakout(400.0, vol_surge_mult=3.5, end_date="2025-12-01")
    liked_bo_2 = _pattern_ma20_breakout(1800.0, vol_surge_mult=3.2, end_date="2025-12-05")
    feedback = [
        _make_feedback("BO_HIST_1", liked_bo_1, "like", fb_id="fb1"),
        _make_feedback("BO_HIST_2", liked_bo_2, "like", fb_id="fb2"),
    ]

    universe = [
        UniverseEntry("BO_CAND_1", "BO Cand 1", "IT", "IT", "stock", _pattern_ma20_breakout(550.0, vol_surge_mult=3.5)),
        UniverseEntry("BO_CAND_2", "BO Cand 2", "Auto", "Auto", "stock", _pattern_ma20_breakout(950.0, vol_surge_mult=3.0)),
        UniverseEntry("BO_CAND_3", "BO Cand 3", "Energy", "Energy", "stock", _pattern_ma20_breakout(1250.0, vol_surge_mult=3.2)),
        UniverseEntry("QUIET_BO", "Quiet BO", "Metals", "Metals", "stock", _pattern_ma20_breakout(720.0, vol_surge_mult=0.9)),
        UniverseEntry("COIL_PRE_BO", "Coil Pre-BO", "Pharma", "Pharma", "stock", _pattern_tight_base_near_52w(640.0)),
        UniverseEntry("PULLBACK_MA", "Pullback MA", "Banks", "Banks", "stock", _pattern_ma50_support(1100.0, True)),
        UniverseEntry("CRASH_1", "Crash 1", "Media", "Media", "stock", _pattern_downtrend_crash(180.0)),
    ]

    rec = recommend_for_you(
        universe=universe,
        feedback_snapshots=feedback,
        timeframe="1D",
        limit=6,
        mode="all",
    )
    exploit_items = [x for x in rec["items"] if x["recommendation_type"] == "exploit"]
    explore_items = [x for x in rec["items"] if x["recommendation_type"] == "explore"]

    assert len(exploit_items) >= 3
    assert len(explore_items) >= 1
    assert all(x["probe_hypothesis"] for x in explore_items)

    explore_syms = {x["symbol"] for x in explore_items}
    # Counterfactual probe must surface pre-breakout coil and/or quiet breakout / MA pullback!
    assert "COIL_PRE_BO" in explore_syms
    coil_card = next(x for x in explore_items if x["symbol"] == "COIL_PRE_BO")
    assert "before breakout" in (coil_card["probe_hypothesis"] or "").lower() or "pre-breakout" in (coil_card["probe_hypothesis"] or "").lower()


def test_cold_start_returns_diverse_archetypes():
    """Zero feedback returns a diverse cold-start showcase across market archetypes."""
    universe = [
        UniverseEntry("S_BO", "Breakout", "IT", "IT", "stock", _pattern_ma20_breakout(400.0, vol_surge_mult=3.4)),
        UniverseEntry("S_COIL", "Coil", "Pharma", "Pharma", "stock", _pattern_tight_base_near_52w(900.0)),
        UniverseEntry("S_SUP", "Support", "Banks", "Banks", "stock", _pattern_ma50_support(1200.0, True)),
        UniverseEntry("S_OVERSOLD", "Oversold", "Metals", "Metals", "stock", _pattern_rsi_oversold(250.0)),
        UniverseEntry("S_RSIHI", "Strong Run", "Auto", "Auto", "stock", _pattern_rsi_extreme_high(600.0)),
        UniverseEntry("S_NEUT", "Neutral", "FMCG", "FMCG", "stock", _pattern_rsi_neutral(350.0)),
    ]
    rec = recommend_for_you(universe=universe, feedback_snapshots=[], timeframe="1D", limit=6)
    assert rec["taste_profile"]["learning_stage"] == "cold_start"
    assert len(rec["items"]) == 6
    assert all(x["recommendation_type"] == "cold_start" for x in rec["items"])
    # Distinct archetype labels
    labels = {x["cluster_label"] for x in rec["items"]}
    assert len(labels) >= 4


def test_500_stock_performance_budget():
    """Vectorized similarity (<300ms) and For You (<400ms) across 500 stocks + indices."""
    rng = np.random.default_rng(42)
    entries: list[UniverseEntry] = []
    sectors = ["IT", "Financial Services", "Pharma", "Auto", "Energy", "FMCG", "Metals"]

    for i in range(500):
        # Fast realistic random walk with occasional breakouts/coils
        steps = rng.normal(0.0005, 0.018, size=140)
        if i % 10 == 0:
            steps[-20:-3] *= 0.2
            steps[-3:] = np.array([0.03, 0.035, 0.04])
        elif i % 10 == 1:
            steps[-20:] *= 0.15
        base_p = float(rng.uniform(50.0, 6000.0))
        c = base_p * np.exp(np.cumsum(steps))
        v = rng.uniform(1e5, 5e6, size=140)
        if i % 10 == 0:
            v[-3:] *= 3.5
        df = _make_df(c, volumes=v)
        entries.append(
            UniverseEntry(
                symbol=f"STK{i:03d}",
                name=f"Stock {i}",
                sector=sectors[i % len(sectors)],
                industry=sectors[i % len(sectors)],
                asset_type="stock",
                df=df,
            )
        )
    entries.append(UniverseEntry("NIFTY 50", "NIFTY 50", "Index", "Index", "index", _pattern_ma20_breakout(24000.0)))

    cache = UniverseFeatureCache()
    cache.build_timeframe("1D", entries)

    inds = [
        {"type": "sma", "params": {"period": 20}},
        {"type": "sma", "params": {"period": 50}},
        {"type": "rsi", "params": {"period": 14}},
        {"type": "volume"},
    ]
    # Warm indicator columns (typical after first request) and measure scan time
    _ = find_similar("STK000", timeframe="1D", active_indicators=inds, limit=12, cache=cache)
    sim_res = find_similar("STK010", timeframe="1D", active_indicators=inds, limit=12, cache=cache)
    assert len(sim_res["matches"]) == 12
    assert sim_res["compute_ms"] < 300.0, f"Similarity scan too slow: {sim_res['compute_ms']}ms"

    fb = [
        _make_feedback("STK000", entries[0].df, "like", fb_id="f1"),
        _make_feedback("STK001", entries[1].df, "like", fb_id="f2"),
        _make_feedback("STK005", entries[5].df, "dislike", fb_id="f3"),
    ]
    fy_res = recommend_for_you(feedback_snapshots=fb, timeframe="1D", limit=18, cache=cache)
    assert len(fy_res["items"]) == 18
    assert fy_res["compute_ms"] < 400.0, f"For You scan too slow: {fy_res['compute_ms']}ms"


def test_timeframe_isolation_and_window_end_slicing():
    """Timeframes compare strictly on the same timeframe, and window_end slices historical state cleanly."""
    df_1d = _pattern_ma20_breakout(200.0, end_date="2026-01-15")
    df_1w = _pattern_downtrend_crash(200.0, end_date="2026-01-15")

    cache = UniverseFeatureCache()
    cache.build_timeframe(
        "1D",
        [
            UniverseEntry("A", "A", "IT", "IT", "stock", df_1d),
            UniverseEntry("B", "B", "IT", "IT", "stock", _pattern_ma20_breakout(1000.0)),
        ],
    )
    cache.build_timeframe(
        "1W",
        [
            UniverseEntry("A", "A", "IT", "IT", "stock", df_1w),
            UniverseEntry("B", "B", "IT", "IT", "stock", _pattern_ma20_breakout(1000.0)),
        ],
    )

    res_1d = find_similar("A", timeframe="1D", cache=cache)
    res_1w = find_similar("A", timeframe="1W", cache=cache)
    assert res_1d["query_timeframe"] == "1D"
    assert res_1w["query_timeframe"] == "1W"
    # On 1D both are breakouts (high score); on 1W A is crash and B is breakout (low score)
    assert res_1d["matches"][0]["similarity_score"] > res_1w["matches"][0]["similarity_score"] + 35.0

    # Historical window_end slicing produces earlier window_end and pre-breakout state
    mid_date = str(df_1d["timestamp"].iloc[100])[:10]
    feat_mid = extract_base_features(df_1d, symbol="A", timeframe="1D", window_end=mid_date)
    feat_end = extract_base_features(df_1d, symbol="A", timeframe="1D")
    assert feat_mid.window_end == mid_date
    assert feat_mid.window_end < feat_end.window_end
    assert feat_end.factor_scores["breakout_strength"] > feat_mid.factor_scores["breakout_strength"] + 0.25


def test_zero_volume_index_with_volume_indicator_does_not_crash():
    """Indices with 0 volume gracefully handle Volume indicator without NaN or errors."""
    n50_df = _pattern_ma20_breakout(24000.0, vol_base=0.0, vol_surge_mult=0.0)
    stock_df = _pattern_ma20_breakout(1200.0, vol_base=1_000_000.0, vol_surge_mult=2.5)
    universe = [
        UniverseEntry("NIFTY 50", "NIFTY 50", "Index", "Index", "index", n50_df),
        UniverseEntry("RELIANCE", "Reliance", "Energy", "Energy", "stock", stock_df),
    ]
    res = find_similar("NIFTY 50", universe=universe, timeframe="1D", active_indicators=["Volume"])
    assert len(res["matches"]) == 1
    assert np.isfinite(res["matches"][0]["similarity_score"])
    assert res["matches"][0]["symbol"] == "RELIANCE"


def test_macd_and_bollinger_semantics_scale_invariant():
    """MACD bullish crossover and Bollinger squeeze match semantically across prices."""
    bo_low = _pattern_ma20_breakout(120.0, vol_surge_mult=2.0)
    bo_high = _pattern_ma20_breakout(4800.0, vol_surge_mult=2.0)
    coil_low = _pattern_tight_base_near_52w(150.0)
    coil_high = _pattern_tight_base_near_52w(3300.0)
    crash = _pattern_downtrend_crash(120.0)

    universe = [
        UniverseEntry("BO_LO", "BO Low", "IT", "IT", "stock", bo_low),
        UniverseEntry("BO_HI", "BO High", "Pharma", "Pharma", "stock", bo_high),
        UniverseEntry("COIL_LO", "Coil Low", "Auto", "Auto", "stock", coil_low),
        UniverseEntry("COIL_HI", "Coil High", "Banks", "Banks", "stock", coil_high),
        UniverseEntry("CRASH", "Crash", "IT", "IT", "stock", crash),
    ]

    res_macd = find_similar(
        "BO_LO",
        universe=universe,
        timeframe="1D",
        active_indicators=[{"type": "macd", "params": {"fast": 12, "slow": 26, "signal": 9}}],
        limit=4,
    )
    assert res_macd["matches"][0]["symbol"] == "BO_HI"
    assert res_macd["matches"][0]["indicator_score"] >= 90.0

    res_bb = find_similar(
        "COIL_LO",
        universe=universe,
        timeframe="1D",
        active_indicators=[{"type": "bb", "params": {"period": 20, "std": 2.0}}],
        limit=4,
    )
    assert res_bb["matches"][0]["symbol"] == "COIL_HI"
    assert res_bb["matches"][0]["indicator_score"] >= 90.0
    assert any("squeeze" in r.lower() or "bollinger" in r.lower() for r in res_bb["matches"][0]["reasons"])


def test_rsi_reason_chips_are_strictly_factual_at_boundaries():
    """RSI > 80 and RSI < 30 chips appear ONLY when both query and candidate clear 80 / 30."""
    from backend.engine.explainer import explain_similarity_match
    from backend.engine.features import IndicatorFeatureBundle, IndicatorSemanticFeature

    base = extract_base_features(_pattern_rsi_neutral(200.0), symbol="X")
    rsi_ind = normalize_indicators([{"type": "rsi", "params": {"period": 14}}])

    def _bundle(rsi_val: float) -> IndicatorFeatureBundle:
        feat = IndicatorSemanticFeature(
            id="rsi_14",
            type="rsi",
            label="RSI(14)",
            vector=np.zeros(8, dtype=np.float64),
            tags={"rsi": rsi_val, "rsi_avg3": rsi_val, "rsi_slope": 0.2},
            valid=True,
        )
        return IndicatorFeatureBundle(per_indicator={"rsi_14": feat}, inter_ma_pairs={})

    # 86.3 vs 79.3 -> MUST NOT claim RSI > 80; MUST use factual RSI overbought (70+)
    r_near_80 = explain_similarity_match(
        base, base, _bundle(86.3), _bundle(79.3), rsi_ind, 80.0, 90.0
    )
    assert "RSI > 80" not in r_near_80
    assert "RSI overbought (70+)" in r_near_80

    # 86.3 vs 81.2 -> BOTH >= 80.0 -> emits RSI > 80
    r_both_80 = explain_similarity_match(
        base, base, _bundle(86.3), _bundle(81.2), rsi_ind, 80.0, 95.0
    )
    assert "RSI > 80" in r_both_80

    # 24.5 vs 31.2 -> MUST NOT claim RSI < 30; MUST use factual RSI oversold zone
    r_near_30 = explain_similarity_match(
        base, base, _bundle(24.5), _bundle(31.2), rsi_ind, 80.0, 90.0
    )
    assert "RSI < 30" not in r_near_30
    assert "RSI oversold zone" in r_near_30

    # 24.5 vs 28.0 -> BOTH <= 30.0 -> emits RSI < 30
    r_both_30 = explain_similarity_match(
        base, base, _bundle(24.5), _bundle(28.0), rsi_ind, 80.0, 95.0
    )
    assert "RSI < 30" in r_both_30


def test_taste_profile_pluralization_and_explanation_acronym_casing():
    """Taste profile uses proper singular/plural grammar and explanations keep 52W/MA/RSI uppercase."""
    from backend.engine.explainer import explain_recommendation

    fb_2l_1d = [
        _make_feedback("A", _pattern_ma20_breakout(300.0, vol_surge_mult=3.5), "like", fb_id="1"),
        _make_feedback("B", _pattern_tight_base_near_52w(600.0), "like", fb_id="2"),
        _make_feedback("C", _pattern_downtrend_crash(200.0), "dislike", fb_id="3"),
    ]
    tp_multi = get_taste_profile(fb_2l_1d)
    assert "2 likes and 1 dislike" in tp_multi["summary"]
    assert "1 dislikes" not in tp_multi["summary"]

    fb_1l_0d = fb_2l_1d[:1]
    tp_warm = get_taste_profile(fb_1l_0d)
    assert "1 like, 0 dislikes" in tp_warm["summary"]
    assert "1 likes" not in tp_warm["summary"]

    base = extract_base_features(_pattern_tight_base_near_52w(500.0), symbol="COIL")
    expl, _ = explain_recommendation(
        base,
        rec_type="exploit",
        cluster_label="Near 52W High Tight Base",
        highlight_factors=["near_52w_high", "ma_support_alignment"],
    )
    assert "52W" in expl
    assert "MA support & alignment" in expl
    assert "52w" not in expl
    assert "ma support" not in expl

    expl_rsi, _ = explain_recommendation(
        base,
        rec_type="exploit",
        cluster_label="Momentum",
        highlight_factors=["rsi_extremity"],
    )
    assert "RSI" in expl_rsi
    assert "rsi" not in expl_rsi

    expl_cold, _ = explain_recommendation(
        base,
        rec_type="cold_start",
        cluster_label="MA Support Pullback",
    )
    assert "52w" not in expl_cold
    assert "ma20" not in expl_cold


# ---------------------------------------------------------------------------
# PART 3: 18-Factor Subtle Candle Semantics & Near-Miss Contrastive Learning
# ---------------------------------------------------------------------------


def _pattern_breakout_with_upper_wicks(
    base_price: float = 100.0,
    vol_base: float = 400_000.0,
    vol_surge_mult: float = 3.2,
    end_date: str = "2026-01-15",
) -> pd.DataFrame:
    """Identical breakout close path as _pattern_ma20_breakout, but long upper rejection wicks on last 2 bars."""
    df = _pattern_ma20_breakout(
        base_price=base_price,
        vol_base=vol_base,
        vol_surge_mult=vol_surge_mult,
        end_date=end_date,
    ).copy()
    # Keep breakout close/open intact, add dramatic intraday spike & rejection tails on final 2 bars
    o = df["open"].to_numpy(copy=True)
    h = df["high"].to_numpy(copy=True)
    lo = df["low"].to_numpy(copy=True)
    c = df["close"].to_numpy(copy=True)
    # Compact body + prominent upper rejection tail (~65% of bar range, >2x ATR)
    for idx in (-2, -1):
        body_mid = 0.5 * (o[idx] + c[idx])
        o[idx] = body_mid * 0.996
        c[idx] = body_mid * 1.004
        lo[idx] = o[idx] * 0.996
        h[idx] = c[idx] * 1.055
    df["open"] = o
    df["high"] = h
    df["low"] = lo
    df["close"] = c
    return df


def test_long_upper_wick_near_miss_dislike_learning():
    """Liking a clean breakout and disliking a near-miss long-upper-wick breakout learns Long Upper Wicks = Disliked."""
    clean_bo = _pattern_ma20_breakout(base_price=400.0, vol_surge_mult=3.2, end_date="2025-12-10")
    wick_bo = _pattern_breakout_with_upper_wicks(base_price=420.0, vol_surge_mult=3.2, end_date="2025-12-11")

    clean_f = extract_base_features(clean_bo, symbol="CLEAN_L").factor_scores
    wick_f = extract_base_features(wick_bo, symbol="WICK_D").factor_scores
    assert clean_f["upper_wick_rejection"] < 0.15
    assert wick_f["upper_wick_rejection"] >= 0.85
    assert clean_f["clean_candle_bodies"] >= 0.70
    assert wick_f["clean_candle_bodies"] <= 0.35

    feedback = [
        _make_feedback("CLEAN_L", clean_bo, "like", fb_id="fb_clean"),
        _make_feedback("WICK_D", wick_bo, "dislike", fb_id="fb_wick"),
    ]

    profile = get_taste_profile(feedback)
    assert len(profile["factor_beliefs"]) == 18
    by_factor = {b["factor"]: b for b in profile["factor_beliefs"]}
    uwr = by_factor["upper_wick_rejection"]
    ccb = by_factor["clean_candle_bodies"]

    assert uwr["label"] == "Long Upper Wicks"
    assert uwr["weight"] <= -0.25
    assert uwr["status"] == "disliked"
    assert ccb["weight"] >= 0.20
    assert ccb["status"] == "liked"
    # Confident disliked factor surfaces near the top of the Taste Profile list
    top4_keys = [b["factor"] for b in profile["factor_beliefs"][:4]]
    assert "upper_wick_rejection" in top4_keys

    # Candidate universe: 2 clean breakouts vs 2 long-upper-wick breakouts + noise
    universe = [
        UniverseEntry("CLEAN_1", "Clean 1", "IT", "IT", "stock", _pattern_ma20_breakout(600.0, vol_surge_mult=3.3)),
        UniverseEntry("CLEAN_2", "Clean 2", "Auto", "Auto", "stock", _pattern_ma20_breakout(1450.0, vol_surge_mult=3.1)),
        UniverseEntry("WICK_1", "Wick 1", "Pharma", "Pharma", "stock", _pattern_breakout_with_upper_wicks(620.0, vol_surge_mult=3.3)),
        UniverseEntry("WICK_2", "Wick 2", "Banks", "Banks", "stock", _pattern_breakout_with_upper_wicks(1480.0, vol_surge_mult=3.1)),
        UniverseEntry("NEUT_1", "Neut 1", "FMCG", "FMCG", "stock", _pattern_rsi_neutral(500.0)),
    ]

    rec = recommend_for_you(
        universe=universe,
        feedback_snapshots=feedback,
        timeframe="1D",
        limit=5,
        mode="exploit",
    )
    ranked_syms = [it["symbol"] for it in rec["items"]]
    scores = {it["symbol"]: it["affinity_score"] for it in rec["items"]}

    # Both clean-body breakouts MUST outrank both long-upper-wick breakouts decisively
    assert set(ranked_syms[:2]) == {"CLEAN_1", "CLEAN_2"}
    assert min(scores["CLEAN_1"], scores["CLEAN_2"]) > max(scores["WICK_1"], scores["WICK_2"]) + 20.0


def test_subtle_price_action_factors_separation():
    """All 8 subtle candle/price-action factors separate cleanly and respect Firestore size caps."""
    from backend.engine import STRUCTURAL_FACTORS

    assert len(STRUCTURAL_FACTORS) == 18

    # 1. Tiny flat doji should NOT false-trigger upper_wick_rejection (ATR gating)
    doji_df = _pattern_ma20_breakout(300.0).copy()
    c_last = float(doji_df["close"].iloc[-1])
    doji_df.iloc[-1, doji_df.columns.get_loc("open")] = c_last
    doji_df.iloc[-1, doji_df.columns.get_loc("close")] = c_last
    doji_df.iloc[-1, doji_df.columns.get_loc("low")] = c_last * 0.9998
    doji_df.iloc[-1, doji_df.columns.get_loc("high")] = c_last * 1.0012  # tiny range << ATR
    doji_base = extract_base_features(doji_df, symbol="DOJI")
    assert len(doji_base.base_vector) <= 128
    assert doji_base.factor_scores["upper_wick_rejection"] < 0.30

    # 2. Long lower wick demand (hammer tail)
    hammer_df = _pattern_ma20_breakout(300.0).copy()
    o_h = hammer_df["open"].to_numpy(copy=True)
    h_h = hammer_df["high"].to_numpy(copy=True)
    l_h = hammer_df["low"].to_numpy(copy=True)
    c_h = hammer_df["close"].to_numpy(copy=True)
    for idx in (-2, -1):
        mid = c_h[idx]
        o_h[idx] = mid * 0.998
        c_h[idx] = mid * 1.003
        h_h[idx] = mid * 1.005
        l_h[idx] = mid * 0.945  # deep demand tail
    hammer_df["open"], hammer_df["high"], hammer_df["low"], hammer_df["close"] = o_h, h_h, l_h, c_h
    hammer_f = extract_base_features(hammer_df, symbol="HAMMER").factor_scores
    clean_f = extract_base_features(_pattern_ma20_breakout(300.0), symbol="CLEAN").factor_scores
    assert hammer_f["lower_wick_demand"] >= 0.80
    assert clean_f["lower_wick_demand"] <= 0.20

    # 3. Smooth trend vs choppy whipsaw
    smooth_c = 200.0 * np.exp(np.linspace(0.0, 0.35, 120))
    smooth_df = _make_df(smooth_c)
    t = np.arange(120, dtype=np.float64)
    choppy_c = 200.0 * (1.0 + 0.04 * np.where(t % 2 == 0, 1.0, -1.0))
    choppy_df = _make_df(choppy_c)
    smooth_f = extract_base_features(smooth_df, symbol="SMOOTH").factor_scores
    choppy_f = extract_base_features(choppy_df, symbol="CHOPPY").factor_scores
    assert smooth_f["trend_smoothness"] >= 0.75
    assert choppy_f["trend_smoothness"] <= 0.35

    # 4. Extension above MA20 vs sitting right near MA20
    ext_f = extract_base_features(_pattern_rsi_extreme_high(300.0), symbol="EXT").factor_scores
    flat_at_ma_df = _make_df(np.full(120, 300.0) + np.sin(np.arange(120) * 0.5) * 1.2)
    flat_at_ma_df.iloc[-1, flat_at_ma_df.columns.get_loc("close")] = float(
        flat_at_ma_df["close"].iloc[-20:].mean()
    )
    near_ma_f = extract_base_features(flat_at_ma_df, symbol="NEAR").factor_scores
    assert ext_f["extension_from_ma"] >= 0.70
    assert near_ma_f["extension_from_ma"] <= 0.15

    # 5. Recent price gap vs continuous opens
    gap_df = _pattern_ma20_breakout(300.0).copy()
    prev_c = float(gap_df["close"].iloc[-2])
    gap_df.iloc[-1, gap_df.columns.get_loc("open")] = prev_c * 1.06
    gap_df.iloc[-1, gap_df.columns.get_loc("low")] = prev_c * 1.055
    gap_df.iloc[-1, gap_df.columns.get_loc("close")] = prev_c * 1.08
    gap_df.iloc[-1, gap_df.columns.get_loc("high")] = prev_c * 1.085
    gap_f = extract_base_features(gap_df, symbol="GAP").factor_scores
    assert gap_f["gap_activity"] >= 0.75
    assert clean_f["gap_activity"] <= 0.25

    # 6. Wide range bar (volatility_expansion) vs tight coil
    wide_df = _pattern_ma20_breakout(300.0).copy()
    last_c = float(wide_df["close"].iloc[-1])
    wide_df.iloc[-1, wide_df.columns.get_loc("low")] = last_c * 0.94
    wide_df.iloc[-1, wide_df.columns.get_loc("high")] = last_c * 1.06
    wide_f = extract_base_features(wide_df, symbol="WIDE").factor_scores
    coil_f = extract_base_features(_pattern_tight_base_near_52w(300.0), symbol="COIL").factor_scores
    assert wide_f["volatility_expansion"] >= 0.75
    assert coil_f["volatility_expansion"] <= 0.30

    # 7. Weak close fade (closes near low after big intraday range) vs clean strong close
    fade_df = _pattern_ma20_breakout(300.0).copy()
    base_c = float(fade_df["close"].iloc[-2])
    fade_df.iloc[-1, fade_df.columns.get_loc("open")] = base_c * 1.02
    fade_df.iloc[-1, fade_df.columns.get_loc("high")] = base_c * 1.065
    fade_df.iloc[-1, fade_df.columns.get_loc("low")] = base_c * 0.99
    fade_df.iloc[-1, fade_df.columns.get_loc("close")] = base_c * 0.995
    fade_f = extract_base_features(fade_df, symbol="FADE").factor_scores
    assert fade_f["weak_close_fade"] >= 0.75
    assert clean_f["weak_close_fade"] <= 0.20


def test_legacy_10_factor_snapshots_backward_compatible():
    """Legacy 10-factor snapshots work cleanly without distorting the 8 new subtle factors."""
    legacy_keys = {
        "breakout_strength",
        "tight_base_before",
        "volume_surge",
        "near_52w_high",
        "trend_momentum",
        "ma_support_alignment",
        "rsi_extremity",
        "candle_bullish_thrust",
        "pullback_setup",
        "oversold_reversal",
    }
    fb_like = _make_feedback("OLD_L", _pattern_ma20_breakout(400.0, vol_surge_mult=3.2), "like", fb_id="old1")
    fb_dis = _make_feedback("OLD_D", _pattern_downtrend_crash(400.0), "dislike", fb_id="old2")
    fb_like["factor_scores"] = {k: v for k, v in fb_like["factor_scores"].items() if k in legacy_keys}
    fb_dis["factor_scores"] = {k: v for k, v in fb_dis["factor_scores"].items() if k in legacy_keys}

    tp = get_taste_profile([fb_like, fb_dis])
    assert len(tp["factor_beliefs"]) == 18
    by_key = {b["factor"]: b for b in tp["factor_beliefs"]}
    # Missing subtle factors must remain neutral with 0 weight (not distorted by legacy snapshots)
    for new_key in (
        "upper_wick_rejection",
        "lower_wick_demand",
        "clean_candle_bodies",
        "trend_smoothness",
        "extension_from_ma",
        "gap_activity",
        "volatility_expansion",
        "weak_close_fade",
    ):
        assert abs(by_key[new_key]["weight"]) < 1e-6

    universe = [
        UniverseEntry("NEW_BO", "New BO", "IT", "IT", "stock", _pattern_ma20_breakout(800.0, vol_surge_mult=3.2)),
        UniverseEntry("NEW_DN", "New DN", "Auto", "Auto", "stock", _pattern_downtrend_crash(800.0)),
    ]
    rec = recommend_for_you(universe=universe, feedback_snapshots=[fb_like, fb_dis], limit=2, mode="exploit")
    assert rec["items"][0]["symbol"] == "NEW_BO"


def test_full_universe_pagination_covers_all_symbols_in_descending_confidence():
    """Paginating Feed across cold-start, all, exploit, and explore covers 100% of universe with 0 duplicates."""
    rng = np.random.default_rng(123)
    entries: list[UniverseEntry] = []
    for i in range(75):
        if i % 5 == 0:
            df = _pattern_ma20_breakout(base_price=150.0 + i * 10.0, vol_surge_mult=2.0 + (i % 4) * 0.5)
        elif i % 5 == 1:
            df = _pattern_tight_base_near_52w(base_price=200.0 + i * 8.0)
        elif i % 5 == 2:
            df = _pattern_ma50_support(base_price=300.0 + i * 6.0, bullish_ma_align=True)
        else:
            steps = rng.normal(0.0, 0.016, size=120)
            df = _make_df((100.0 + i * 5.0) * np.exp(np.cumsum(steps)))
        entries.append(UniverseEntry(f"SYM{i:03d}", f"Stock {i}", "IT", "IT", "stock", df))

    cache = UniverseFeatureCache()
    cache.build_timeframe("1D", entries)

    # 1. Cold start full-universe pagination
    cold_syms: list[str] = []
    offset = 0
    while True:
        page = recommend_for_you(feedback_snapshots=[], timeframe="1D", limit=24, offset=offset, cache=cache)
        assert page["total_eligible"] == 75
        assert page["offset"] == offset
        cold_syms.extend(it["symbol"] for it in page["items"])
        if not page["has_more"]:
            break
        offset += len(page["items"])
    assert len(cold_syms) == 75
    assert len(set(cold_syms)) == 75

    # Out-of-bounds offset returns empty page cleanly
    empty_page = recommend_for_you(feedback_snapshots=[], timeframe="1D", limit=24, offset=200, cache=cache)
    assert empty_page["items"] == []
    assert empty_page["has_more"] is False
    assert empty_page["total_eligible"] == 75

    # 2. Personalized multi-modal feedback across modes: all, exploit, explore
    feedback = [
        _make_feedback("SYM000", entries[0].df, "like", fb_id="p1"),
        _make_feedback("SYM001", entries[1].df, "like", fb_id="p2"),
        _make_feedback("SYM003", entries[3].df, "dislike", fb_id="p3"),
    ]
    expected_eligible = 75 - 3  # 72 unrated snapshots

    for mode in ("all", "exploit", "explore"):
        collected: list[dict] = []
        offset = 0
        while True:
            page = recommend_for_you(
                feedback_snapshots=feedback,
                timeframe="1D",
                limit=24,
                mode=mode,
                offset=offset,
                cache=cache,
            )
            assert page["total_eligible"] == expected_eligible
            assert page["offset"] == offset
            collected.extend(page["items"])
            if not page["has_more"]:
                break
            offset += len(page["items"])

        syms = [it["symbol"] for it in collected]
        assert len(syms) == expected_eligible
        assert len(set(syms)) == expected_eligible
        assert not (set(syms) & {"SYM000", "SYM001", "SYM003"})

        if mode == "all":
            exploit_scores = [it["affinity_score"] for it in collected if it["recommendation_type"] == "exploit"]
            explore_positions = [idx for idx, it in enumerate(collected) if it["recommendation_type"] == "explore"]
            assert len(explore_positions) >= 6
            # Explore probes interleaved inside the top window (~48 cards)
            assert max(explore_positions) < 48
            # Every Exploit card across ALL pages follows strictly non-increasing confidence order
            assert exploit_scores == sorted(exploit_scores, reverse=True)
            # Remainder after top window is pure Exploit in descending order
            assert all(it["recommendation_type"] == "exploit" for it in collected[48:])
        elif mode == "exploit":
            assert all(it["recommendation_type"] == "exploit" for it in collected)
            scores = [it["affinity_score"] for it in collected]
            assert scores == sorted(scores, reverse=True)
        else:
            assert all(it["recommendation_type"] == "explore" for it in collected)


def test_feed_excludes_indices_and_goldbees_across_all_modes():
    """Feed strictly returns stocks only (0 indices and 0 GOLDBEES) across cold_start, all, exploit, and explore."""
    entries = [
        UniverseEntry("NIFTY 50", "Nifty 50", "Benchmark Index", "Index", "index", _pattern_ma20_breakout(25000.0, vol_surge_mult=3.5)),
        UniverseEntry("NIFTY BANK", "Nifty Bank", "Benchmark Index", "Index", "index", _pattern_tight_base_near_52w(64000.0)),
        UniverseEntry("SENSEX", "Sensex", "Benchmark Index", "Index", "index", _pattern_ma20_breakout(84000.0, vol_surge_mult=3.4)),
        UniverseEntry("NIFTY IT", "Nifty IT", "Sector Index", "Index", "index", _pattern_ma50_support(34000.0, True)),
        UniverseEntry("GOLDBEES", "Goldbees", "Gold ETF", "Gold ETF", "stock", _pattern_ma20_breakout(104.0, vol_surge_mult=3.6)),
        UniverseEntry("GOLDETF_ALT", "Other Gold ETF", "Gold ETF", "Gold ETF", "stock", _pattern_tight_base_near_52w(90.0)),
        UniverseEntry("RELIANCE", "Reliance", "Energy", "Oil & Gas", "stock", _pattern_ma20_breakout(1400.0, vol_surge_mult=3.2)),
        UniverseEntry("TCS", "TCS", "IT", "IT Services", "stock", _pattern_tight_base_near_52w(3900.0)),
        UniverseEntry("HDFCBANK", "HDFC Bank", "Financial Services", "Banks", "stock", _pattern_ma50_support(1700.0, True)),
        UniverseEntry("INFY", "Infosys", "IT", "IT Services", "stock", _pattern_rsi_neutral(1600.0)),
        UniverseEntry("SBIN", "SBI", "Financial Services", "Banks", "stock", _pattern_downtrend_crash(800.0)),
    ]
    cache = UniverseFeatureCache()
    cache.build_timeframe("1D", entries)

    # 1. Cold start excludes all 4 indices + GOLDBEES + Gold ETF -> strictly 5 stocks
    cold = recommend_for_you(feedback_snapshots=[], timeframe="1D", limit=24, offset=0, cache=cache)
    assert cold["total_eligible"] == 5
    assert len(cold["items"]) == 5
    assert all(
        it["asset_type"] == "stock" and it["symbol"] != "GOLDBEES" and it["sector"] != "Gold ETF"
        for it in cold["items"]
    )
    assert {it["symbol"] for it in cold["items"]} == {"RELIANCE", "TCS", "HDFCBANK", "INFY", "SBIN"}

    # 2. Personalized modes (all, exploit, explore) even when user liked an index snapshot -> still 0 indices in Feed!
    fb = [
        _make_feedback("NIFTY 50", entries[0].df, "like", fb_id="idx_like"),
        _make_feedback("SBIN", entries[-1].df, "dislike", fb_id="stk_dis"),
    ]
    for mode in ("all", "exploit", "explore"):
        res = recommend_for_you(
            feedback_snapshots=fb,
            timeframe="1D",
            limit=24,
            mode=mode,
            offset=0,
            cache=cache,
        )
        # SBIN rated -> 4 unrated stocks remain, 0 indices, 0 GOLDBEES
        assert res["total_eligible"] == 4
        assert len(res["items"]) == 4
        assert all(
            it["asset_type"] == "stock" and it["symbol"] != "GOLDBEES" and it["sector"] != "Gold ETF"
            for it in res["items"]
        )
        assert {it["symbol"] for it in res["items"]} == {"RELIANCE", "TCS", "HDFCBANK", "INFY"}






