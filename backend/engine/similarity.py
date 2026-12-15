"""Indicator-aware chart similarity scanner with leeway and worst-case fallbacks.

Core guarantees:
1. Strict same-timeframe comparison (1H vs 1H, 1D vs 1D, 1W vs 1W).
2. Candlesticks carry 100% weight when no indicators are active, and 60%-65%
   majority weight when one or more indicators are active.
3. Active indicators share the remaining 35%-40% weight using semantic rules:
   - MA/EMA: relative candle-to-MA events (breakout/support/slope) + inter-MA
     alignment (never raw price levels).
   - RSI: absolute value and extreme regimes (>80, <30) + slope.
   - Volume: relative surge/dry-up dynamics and up/down volume balance.
   - MACD & Bollinger: ATR-normalized momentum / %B and squeeze geometry.
4. Always returns results with calibrated 0-100 scores and clean fallbacks:
   - Stocks fall back to same industry/sector first, then similar price range.
   - Indices (e.g. NIFTY 50) search all stocks + indices first, and fall back
     to NIFTY BANK, SENSEX, NIFTY SMLCAP 50 when no strong match exists.
"""

from __future__ import annotations

import math
import time
from typing import Any

import numpy as np
import pandas as pd

from backend.engine.explainer import explain_similarity_match
from backend.engine.features import (
    EPS,
    ChartBaseFeatures,
    IndicatorFeatureBundle,
    IndicatorSemanticFeature,
    NormalizedIndicator,
    TimeframeFeatureIndex,
    UniverseEntry,
    UniverseFeatureCache,
    extract_base_features,
    extract_indicator_features,
    normalize_indicators,
)

BENCHMARK_FALLBACK_INDICES: tuple[str, ...] = (
    "NIFTY BANK",
    "SENSEX",
    "NIFTY SMLCAP 50",
    "NIFTY 50",
)

DEFAULT_SOFT_FLOOR = 48.0


def compute_weights(
    active_indicators: list[NormalizedIndicator],
) -> tuple[float, float, dict[str, float]]:
    """Compute candlestick majority weight (1.0 or 0.60-0.65) and indicator weights."""
    n_ind = len(active_indicators)
    if n_ind == 0:
        return 1.0, 0.0, {"candlesticks": 1.0}

    if n_ind == 1:
        candle_w = 0.65
    elif n_ind == 2:
        candle_w = 0.62
    else:
        candle_w = 0.60
    ind_w = round(1.0 - candle_w, 6)

    breakdown: dict[str, float] = {"candlesticks": candle_w}
    per_share = ind_w / n_ind

    ma_inds = [ind for ind in active_indicators if ind.type in ("sma", "ema")]
    other_inds = [ind for ind in active_indicators if ind.type not in ("sma", "ema")]

    for ind in other_inds:
        breakdown[ind.id] = per_share

    if len(ma_inds) == 1:
        breakdown[ma_inds[0].id] = per_share
    elif len(ma_inds) >= 2:
        ma_total = per_share * len(ma_inds)
        single_pool = ma_total * 0.68
        pair_pool = ma_total * 0.32
        for ind in ma_inds:
            breakdown[ind.id] = single_pool / len(ma_inds)
        sorted_ma = sorted(ma_inds, key=lambda x: (int(x.params.get("period", 20)), x.type))
        pair_indices = [(i, i + 1) for i in range(len(sorted_ma) - 1)]
        if len(sorted_ma) >= 3:
            pair_indices.append((0, len(sorted_ma) - 1))
        for i, j in pair_indices:
            pid = f"pair:{sorted_ma[i].id}:{sorted_ma[j].id}"
            breakdown[pid] = pair_pool / len(pair_indices)

    return candle_w, ind_w, breakdown


def _cosine_01(u: np.ndarray, v: np.ndarray) -> float:
    """Map cosine similarity in [-1, 1] to [0, 1]."""
    nu = float(np.linalg.norm(u))
    nv = float(np.linalg.norm(v))
    if nu <= EPS or nv <= EPS:
        return 0.5
    cos = float(np.clip(np.dot(u, v) / (nu * nv), -1.0, 1.0))
    return 0.5 * (cos + 1.0)


def _pair_indicator_similarity(
    q_feat: IndicatorSemanticFeature,
    c_feat: IndicatorSemanticFeature,
) -> float:
    """Compute semantic similarity in [0, 1] for one indicator pair."""
    if not q_feat.valid:
        return 0.5
    if not c_feat.valid:
        return 0.25

    itype = q_feat.type
    qt = q_feat.tags
    ct = c_feat.tags

    if itype == "rsi":
        q_rsi = qt["rsi"]
        c_rsi = ct["rsi"]
        # Absolute RSI value kernel (sigma = 11 RSI points gives smooth leeway)
        sim_abs = math.exp(-(((q_rsi - c_rsi) / 11.0) ** 2))
        if q_rsi >= 78.0:
            # Extreme overbought (>80) strongly prefers candidates also in >78-80 zone
            sim_regime = 1.0 / (1.0 + math.exp(-(c_rsi - 76.0) / 2.6))
        elif q_rsi <= 32.0:
            sim_regime = 1.0 / (1.0 + math.exp(-(34.0 - c_rsi) / 2.6))
        else:
            sim_regime = sim_abs
        sim_slope = math.exp(-(((qt["rsi_slope"] - ct["rsi_slope"]) / 0.85) ** 2))
        return float(np.clip(0.55 * sim_abs + 0.30 * sim_regime + 0.15 * sim_slope, 0.0, 1.0))

    diff = q_feat.vector - c_feat.vector
    sq_dist = float(np.dot(diff, diff))
    cos01 = _cosine_01(q_feat.vector, c_feat.vector)

    if itype in ("sma", "ema"):
        rbf = math.exp(-sq_dist / 6.8)
        base_sim = 0.42 * cos01 + 0.58 * rbf
        # Sharpen event alignment when query exhibits a crisp breakout or MA support test
        event_sims: list[float] = []
        if qt["cross_up"] >= 0.50:
            event_sims.append(math.exp(-(((qt["cross_up"] - ct["cross_up"]) / 0.38) ** 2)))
        if qt["cross_down"] >= 0.50:
            event_sims.append(math.exp(-(((qt["cross_down"] - ct["cross_down"]) / 0.38) ** 2)))
        if qt["support"] >= 0.48:
            event_sims.append(math.exp(-(((qt["support"] - ct["support"]) / 0.38) ** 2)))
        if qt["resistance"] >= 0.48:
            event_sims.append(math.exp(-(((qt["resistance"] - ct["resistance"]) / 0.38) ** 2)))
        if event_sims:
            return float(np.clip(0.58 * base_sim + 0.42 * float(np.mean(event_sims)), 0.0, 1.0))
        return float(np.clip(base_sim, 0.0, 1.0))

    if itype == "inter_ma":
        rbf = math.exp(-sq_dist / 4.8)
        align_sim = math.exp(-(((qt["alignment"] - ct["alignment"]) / 0.85) ** 2))
        return float(np.clip(0.30 * cos01 + 0.40 * rbf + 0.30 * align_sim, 0.0, 1.0))

    if itype == "volume":
        rbf = math.exp(-sq_dist / 5.2)
        surge_sim = math.exp(-(((qt["surge"] - ct["surge"]) / 0.40) ** 2))
        dry_sim = math.exp(-(((qt["dryup"] - ct["dryup"]) / 0.40) ** 2))
        return float(np.clip(0.28 * cos01 + 0.42 * rbf + 0.20 * surge_sim + 0.10 * dry_sim, 0.0, 1.0))

    # MACD and Bollinger Bands
    rbf = math.exp(-sq_dist / 5.8)
    return float(np.clip(0.38 * cos01 + 0.62 * rbf, 0.0, 1.0))


def _vectorized_candle_similarities(
    q_base: ChartBaseFeatures,
    index: TimeframeFeatureIndex,
) -> np.ndarray:
    """Compute scale-invariant candlestick similarities in [0, 1] across the whole universe."""
    n = len(index.bases)
    if n == 0:
        return np.zeros((0,), dtype=np.float64)

    def _unit(v: np.ndarray) -> np.ndarray:
        norm = float(np.linalg.norm(v))
        return v / norm if norm > EPS else np.zeros_like(v)

    q_traj_u = _unit(q_base.traj_vector)
    q_morph_u = _unit(q_base.morph_vector)
    q_reg_u = _unit(q_base.regime_vector)

    cos_traj = np.clip(index.traj_unit @ q_traj_u, -1.0, 1.0)
    cos_morph = np.clip(index.morph_unit @ q_morph_u, -1.0, 1.0)
    cos_reg = np.clip(index.regime_unit @ q_reg_u, -1.0, 1.0)

    # Nonlinear mapping preserves leeway for good matches while separating opposite patterns
    sim_traj = np.power(0.5 * (cos_traj + 1.0), 1.35)
    sim_morph = np.power(0.5 * (cos_morph + 1.0), 1.25)

    # Combine regime cosine with RBF distance on raw structural regimes
    reg_sq = np.sum((index.regime_raw - q_base.regime_vector[None, :]) ** 2, axis=1)
    sim_reg_rbf = np.exp(-reg_sq / 9.5)
    sim_reg = 0.45 * np.power(0.5 * (cos_reg + 1.0), 1.25) + 0.55 * sim_reg_rbf

    candle_sim = 0.50 * sim_traj + 0.25 * sim_morph + 0.25 * sim_reg
    return np.clip(candle_sim, 0.0, 1.0)


def _calibrate_score(raw_sim: float) -> float:
    """Calibrate [0, 1] similarity into an intuitive 0-100 trader Match %."""
    x = float(np.clip(raw_sim, 0.0, 1.0))
    # Gentle S-curve: 0.95 -> ~96, 0.78 -> ~82, 0.60 -> ~63, 0.45 -> ~45, 0.25 -> ~21
    calibrated = (x**0.95) * 100.0
    return round(float(np.clip(calibrated, 0.0, 99.9)), 1)


def _ensure_index(
    universe: list[UniverseEntry | dict[str, Any]] | dict[str, UniverseEntry | dict[str, Any]] | None,
    timeframe: str,
    cache: UniverseFeatureCache | None,
) -> tuple[TimeframeFeatureIndex, UniverseFeatureCache]:
    """Resolve a TimeframeFeatureIndex from cache or build one from raw universe entries."""
    work_cache = cache if cache is not None else UniverseFeatureCache()
    existing = work_cache.get_timeframe_index(timeframe)
    if existing is not None and len(existing.bases) > 0:
        return existing, work_cache

    if universe is None:
        raise ValueError(f"No cached features for timeframe '{timeframe}' and no universe provided")

    if isinstance(universe, dict):
        entries = list(universe.values())
    else:
        entries = list(universe)

    built = work_cache.build_timeframe(timeframe=timeframe, entries=entries)
    return built, work_cache


def _resolve_query(
    query_symbol: str,
    index: TimeframeFeatureIndex,
    timeframe: str,
    window_end: str | None,
    query_df: pd.DataFrame | None,
) -> tuple[ChartBaseFeatures, UniverseEntry]:
    """Locate or compute the query chart's base features and metadata."""
    idx = index.symbol_to_idx.get(query_symbol)
    if idx is not None:
        meta = index.meta[idx]
        if query_df is not None:
            base = extract_base_features(
                query_df, symbol=query_symbol, timeframe=timeframe, window_end=window_end
            )
            return base, meta
        if window_end is None or str(window_end) == index.bases[idx].window_end:
            return index.bases[idx], meta
        if meta.df is not None:
            base = extract_base_features(
                meta.df, symbol=query_symbol, timeframe=timeframe, window_end=window_end
            )
            return base, meta
        return index.bases[idx], meta

    if query_df is None:
        raise KeyError(f"Query symbol '{query_symbol}' not found in '{timeframe}' universe")

    base = extract_base_features(
        query_df, symbol=query_symbol, timeframe=timeframe, window_end=window_end
    )
    meta = UniverseEntry(
        symbol=query_symbol,
        name=query_symbol,
        sector="Index" if "NIFTY" in query_symbol.upper() or "SENSEX" in query_symbol.upper() else "Unknown",
        industry="Index" if "NIFTY" in query_symbol.upper() or "SENSEX" in query_symbol.upper() else "Unknown",
        asset_type="index" if "NIFTY" in query_symbol.upper() or "SENSEX" in query_symbol.upper() else "stock",
        df=query_df,
    )
    return base, meta


def _price_proximity(price_a: float, price_b: float) -> float:
    """Scale-smooth price range proximity in [0, 1] using log-price ratio."""
    if price_a <= 0 or price_b <= 0:
        return 0.0
    log_diff = abs(math.log(price_a / price_b))
    # 0% diff -> 1.0, 25% diff -> 0.72, 50% diff -> 0.35
    return float(math.exp(-((log_diff / 0.42) ** 2)))


def find_similar(
    query_symbol: str,
    universe: list[UniverseEntry | dict[str, Any]] | dict[str, UniverseEntry | dict[str, Any]] | None = None,
    timeframe: str = "1D",
    active_indicators: list[Any] | None = None,
    window_end: str | None = None,
    limit: int = 12,
    cache: UniverseFeatureCache | None = None,
    soft_floor: float = DEFAULT_SOFT_FLOOR,
    query_df: pd.DataFrame | None = None,
) -> dict[str, Any]:
    """Find the most structurally and indicator-semantically similar charts on the same timeframe."""
    t0 = time.perf_counter()
    index, work_cache = _ensure_index(universe, timeframe, cache)
    q_base, q_meta = _resolve_query(query_symbol, index, timeframe, window_end, query_df)
    norm_inds = normalize_indicators(active_indicators)

    candle_w, ind_w, weight_breakdown = compute_weights(norm_inds)

    # 1. Vectorized candlestick similarity across the whole timeframe universe
    candle_sims = _vectorized_candle_similarities(q_base, index)
    n = len(index.bases)

    # 2. Active indicator semantic similarities (ONLY for currently active indicators!)
    q_ind_bundle: IndicatorFeatureBundle | None = None
    ind_sims: np.ndarray | None = None
    cand_ind_columns: dict[str, list[IndicatorSemanticFeature]] = {}
    cand_pair_columns: dict[str, list[IndicatorSemanticFeature]] = {}

    if norm_inds and n > 0:
        q_ind_bundle = extract_indicator_features(q_base, norm_inds)

        for ind in norm_inds:
            cand_ind_columns[ind.id] = work_cache.get_or_compute_indicator_column(index, ind)

        ma_inds = sorted(
            [ind for ind in norm_inds if ind.type in ("sma", "ema")],
            key=lambda x: (int(x.params.get("period", 20)), x.type),
        )
        if len(ma_inds) >= 2:
            pair_indices = [(i, i + 1) for i in range(len(ma_inds) - 1)]
            if len(ma_inds) >= 3:
                pair_indices.append((0, len(ma_inds) - 1))
            for i, j in pair_indices:
                pid = f"pair:{ma_inds[i].id}:{ma_inds[j].id}"
                cand_pair_columns[pid] = work_cache.get_or_compute_inter_ma_column(
                    index, ma_inds[i], ma_inds[j]
                )

        # Normalize valid indicator weights (handles e.g. Volume on a zero-volume index)
        active_feature_weights: list[tuple[str, str, float]] = []
        for ind in norm_inds:
            qf = q_ind_bundle.per_indicator.get(ind.id)
            if qf is not None and qf.valid:
                active_feature_weights.append(("single", ind.id, weight_breakdown.get(ind.id, 0.0)))
        for pid, qpf in q_ind_bundle.inter_ma_pairs.items():
            if qpf.valid:
                active_feature_weights.append(("pair", pid, weight_breakdown.get(pid, 0.0)))

        total_valid_ind_w = sum(w for _, _, w in active_feature_weights)
        if total_valid_ind_w > EPS:
            ind_sims = np.zeros(n, dtype=np.float64)
            for kind, fid, w in active_feature_weights:
                rel_w = w / total_valid_ind_w
                if kind == "single":
                    q_feat = q_ind_bundle.per_indicator[fid]
                    col = cand_ind_columns[fid]
                else:
                    q_feat = q_ind_bundle.inter_ma_pairs[fid]
                    col = cand_pair_columns[fid]
                for i in range(n):
                    ind_sims[i] += rel_w * _pair_indicator_similarity(q_feat, col[i])
            raw_totals = candle_w * candle_sims + ind_w * ind_sims
        else:
            # All active indicators lacked valid data on query (e.g. Volume on 0-volume index)
            candle_w, ind_w = 1.0, 0.0
            raw_totals = candle_sims
    else:
        raw_totals = candle_sims

    # 3. Rank candidates excluding query symbol itself
    scored_indices: list[tuple[int, float, float, float | None]] = []
    for i in range(n):
        if index.symbols[i] == query_symbol:
            continue
        c_score = _calibrate_score(float(candle_sims[i]))
        i_score = _calibrate_score(float(ind_sims[i])) if ind_sims is not None else None
        tot_score = _calibrate_score(float(raw_totals[i]))
        scored_indices.append((i, tot_score, c_score, i_score))

    scored_indices.sort(key=lambda item: item[1], reverse=True)

    # Partition into natural matches clearing the soft structural floor vs fallback pool
    strong_matches = [item for item in scored_indices if item[1] >= soft_floor]
    selected: list[tuple[int, float, float, float | None, bool, str | None]] = []

    for idx_i, tot_s, c_s, i_s in strong_matches[:limit]:
        selected.append((idx_i, tot_s, c_s, i_s, False, None))

    # 4. Worst-case fallback logic when fewer than `limit` clear the soft floor
    if len(selected) < limit and len(scored_indices) > len(selected):
        chosen_ids = {item[0] for item in selected}
        remaining = [item for item in scored_indices if item[0] not in chosen_ids]
        needed = limit - len(selected)

        if q_meta.asset_type == "index":
            # Index fallback: NIFTY BANK, SENSEX, NIFTY SMLCAP 50 first!
            bench_order = {sym: rank for rank, sym in enumerate(BENCHMARK_FALLBACK_INDICES)}
            bench_pool = [
                item for item in remaining if index.symbols[item[0]] in bench_order
            ]
            bench_pool.sort(key=lambda item: bench_order[index.symbols[item[0]]])

            other_indices = [
                item
                for item in remaining
                if index.meta[item[0]].asset_type == "index"
                and index.symbols[item[0]] not in bench_order
            ]
            other_stocks = [
                item for item in remaining if index.meta[item[0]].asset_type != "index"
            ]

            for idx_i, tot_s, c_s, i_s in bench_pool[:needed]:
                selected.append((idx_i, tot_s, c_s, i_s, True, "Benchmark index fallback"))
                chosen_ids.add(idx_i)

            if len(selected) < limit:
                for idx_i, tot_s, c_s, i_s in other_indices:
                    if len(selected) >= limit:
                        break
                    selected.append((idx_i, tot_s, c_s, i_s, True, "Benchmark index fallback"))
                    chosen_ids.add(idx_i)

            if len(selected) < limit:
                for idx_i, tot_s, c_s, i_s in other_stocks:
                    if len(selected) >= limit:
                        break
                    selected.append((idx_i, tot_s, c_s, i_s, True, "Closest available setup"))
                    chosen_ids.add(idx_i)
        else:
            # Regular stock fallback: explicit preference to same industry/sector FIRST,
            # then similar price range, then best remaining chart resemblance.
            q_sector = (q_meta.sector or "").strip().lower()
            q_industry = (q_meta.industry or q_meta.sector or "").strip().lower()

            same_industry: list[tuple[int, float, float, float | None, float]] = []
            same_sector: list[tuple[int, float, float, float | None, float]] = []
            similar_price: list[tuple[int, float, float, float | None, float]] = []
            other_pool: list[tuple[int, float, float, float | None, float]] = []

            for idx_i, tot_s, c_s, i_s in remaining:
                c_meta = index.meta[idx_i]
                if c_meta.asset_type == "index":
                    other_pool.append((idx_i, tot_s, c_s, i_s, tot_s))
                    continue
                c_sec = (c_meta.sector or "").strip().lower()
                c_ind_name = (c_meta.industry or c_meta.sector or "").strip().lower()
                p_prox = _price_proximity(q_base.last_close, index.bases[idx_i].last_close)

                if q_industry and q_industry != "unknown" and c_ind_name == q_industry:
                    same_industry.append((idx_i, tot_s, c_s, i_s, tot_s + 15.0 * p_prox))
                elif q_sector and q_sector != "unknown" and c_sec == q_sector:
                    same_sector.append((idx_i, tot_s, c_s, i_s, tot_s + 12.0 * p_prox))
                elif p_prox >= 0.40:
                    similar_price.append((idx_i, tot_s, c_s, i_s, p_prox * 60.0 + tot_s * 0.4))
                else:
                    other_pool.append((idx_i, tot_s, c_s, i_s, tot_s))

            same_industry.sort(key=lambda x: x[4], reverse=True)
            same_sector.sort(key=lambda x: x[4], reverse=True)
            similar_price.sort(key=lambda x: x[4], reverse=True)
            other_pool.sort(key=lambda x: x[4], reverse=True)

            for idx_i, tot_s, c_s, i_s, _ in same_industry:
                if len(selected) >= limit:
                    break
                ind_lbl = index.meta[idx_i].industry or index.meta[idx_i].sector
                selected.append((idx_i, tot_s, c_s, i_s, True, f"Similar industry: {ind_lbl}"))

            for idx_i, tot_s, c_s, i_s, _ in same_sector:
                if len(selected) >= limit:
                    break
                sec_lbl = index.meta[idx_i].sector
                selected.append((idx_i, tot_s, c_s, i_s, True, f"Similar sector: {sec_lbl}"))

            for idx_i, tot_s, c_s, i_s, _ in similar_price:
                if len(selected) >= limit:
                    break
                selected.append((idx_i, tot_s, c_s, i_s, True, "Similar price range"))

            for idx_i, tot_s, c_s, i_s, _ in other_pool:
                if len(selected) >= limit:
                    break
                selected.append((idx_i, tot_s, c_s, i_s, True, "Closest available setup"))

    # 5. Materialize match payloads with human-readable explanation chips
    matches: list[dict[str, Any]] = []
    for idx_i, tot_s, c_s, i_s, is_fb, fb_reason in selected:
        c_meta = index.meta[idx_i]
        c_base = index.bases[idx_i]
        c_ind_bundle: IndicatorFeatureBundle | None = None
        if norm_inds and q_ind_bundle is not None:
            c_ind_bundle = IndicatorFeatureBundle(
                per_indicator={
                    ind.id: cand_ind_columns[ind.id][idx_i] for ind in norm_inds
                },
                inter_ma_pairs={
                    pid: col[idx_i] for pid, col in cand_pair_columns.items()
                },
            )

        reasons = explain_similarity_match(
            query_base=q_base,
            cand_base=c_base,
            query_ind=q_ind_bundle,
            cand_ind=c_ind_bundle,
            active_indicators=norm_inds,
            candle_score=c_s,
            indicator_score=i_s,
            is_fallback=is_fb,
            fallback_reason=fb_reason,
            cand_sector=c_meta.sector,
        )

        matches.append(
            {
                "symbol": c_meta.symbol,
                "name": c_meta.name,
                "sector": c_meta.sector,
                "industry": c_meta.industry or c_meta.sector,
                "asset_type": c_meta.asset_type,
                "timeframe": timeframe,
                "window_end": c_base.window_end,
                "similarity_score": tot_s,
                "candle_score": c_s,
                "indicator_score": i_s,
                "is_fallback": is_fb,
                "fallback_reason": fb_reason,
                "reasons": reasons,
                "last_close": round(c_base.last_close, 4),
                "change_pct": round(c_base.change_pct, 3),
                "near_52w_high_pct": round(c_base.near_52w_high_pct, 3),
            }
        )

    elapsed_ms = round((time.perf_counter() - t0) * 1000.0, 2)
    return {
        "query_symbol": q_meta.symbol,
        "query_timeframe": timeframe,
        "query_window_end": q_base.window_end,
        "candle_weight": round(candle_w, 4),
        "indicator_weight": round(ind_w, 4),
        "weight_breakdown": {k: round(v, 4) for k, v in weight_breakdown.items()},
        "active_indicator_labels": [ind.label for ind in norm_inds],
        "matches": matches,
        "compute_ms": elapsed_ms,
    }
