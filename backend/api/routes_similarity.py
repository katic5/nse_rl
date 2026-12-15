"""REST endpoint for indicator-aware chart similarity search."""

from __future__ import annotations

import time

from fastapi import APIRouter, HTTPException, Request

from backend.api.routes_charts import (
    MINI_BARS_DEFAULT,
    MarketRuntime,
    _normalize_indicator_configs,
    compute_mini_indicators,
    df_to_candles,
    slice_df_to_window_end,
)
from backend.api.schemas import (
    SimilarMatch,
    SimilarRequest,
    SimilarResponse,
)
from backend.engine.similarity import find_similar

router = APIRouter(prefix="/api", tags=["similarity"])


def _get_runtime(request: Request) -> MarketRuntime:
    return request.app.state.runtime


@router.post("/similar", response_model=SimilarResponse)
def post_similar(payload: SimilarRequest, request: Request) -> SimilarResponse:
    """Rank structurally similar setups across the universe on the same timeframe."""
    t0 = time.perf_counter()
    runtime = _get_runtime(request)
    norm_sym = runtime.normalize_symbol(payload.symbol)
    query_df = runtime.get_ohlcv(norm_sym, payload.timeframe)

    if query_df is None or query_df.empty:
        raise HTTPException(
            status_code=404,
            detail=(
                f"OHLCV data for symbol '{payload.symbol}' "
                f"on timeframe '{payload.timeframe}' not found."
            ),
        )

    sliced_query_df = slice_df_to_window_end(query_df, payload.timeframe, payload.window_end)
    active_indicators = _normalize_indicator_configs(payload.active_indicators)
    feature_cache = runtime.ensure_feature_index(payload.timeframe)

    if feature_cache.get_timeframe_index(payload.timeframe) is None:
        raise HTTPException(
            status_code=503,
            detail=f"No market universe loaded for timeframe '{payload.timeframe}'.",
        )

    engine_indicators = [ind.model_dump() for ind in active_indicators]
    result = find_similar(
        query_symbol=norm_sym,
        timeframe=payload.timeframe,
        active_indicators=engine_indicators,
        window_end=payload.window_end,
        limit=payload.limit,
        cache=feature_cache,
        query_df=sliced_query_df,
    )

    feedback_map = runtime.db.get_feedback_lookup_map(timeframe=payload.timeframe)
    matches: list[SimilarMatch] = []
    for raw in result["matches"]:
        cand_sym = str(raw["symbol"])
        cand_df = runtime.get_ohlcv(cand_sym, payload.timeframe)
        if cand_df is not None and not cand_df.empty:
            mini_candles = df_to_candles(
                cand_df,
                timeframe=payload.timeframe,
                tail_bars=MINI_BARS_DEFAULT,
            )
            mini_indicators = compute_mini_indicators(
                cand_df,
                active_indicators=active_indicators,
                tail_bars=MINI_BARS_DEFAULT,
            )
        else:
            mini_candles = []
            mini_indicators = []

        cand_window_end = str(raw["window_end"])
        matches.append(
            SimilarMatch(
                symbol=cand_sym,
                name=str(raw["name"]),
                sector=str(raw["sector"]),
                asset_type=raw["asset_type"],
                timeframe=payload.timeframe,
                window_end=cand_window_end,
                similarity_score=float(raw["similarity_score"]),
                candle_score=float(raw["candle_score"]),
                indicator_score=(
                    float(raw["indicator_score"])
                    if raw.get("indicator_score") is not None
                    else None
                ),
                is_fallback=bool(raw.get("is_fallback", False)),
                fallback_reason=raw.get("fallback_reason"),
                reasons=[str(r) for r in raw.get("reasons", [])],
                last_close=float(raw["last_close"]),
                change_pct=float(raw["change_pct"]),
                near_52w_high_pct=float(raw["near_52w_high_pct"]),
                mini_candles=mini_candles,
                mini_indicators=mini_indicators,
                current_feedback=feedback_map.get((cand_sym, payload.timeframe, cand_window_end)),
            )
        )

    total_ms = round((time.perf_counter() - t0) * 1000.0, 2)
    return SimilarResponse(
        query_symbol=str(result["query_symbol"]),
        query_timeframe=payload.timeframe,
        query_window_end=str(result["query_window_end"]),
        candle_weight=float(result["candle_weight"]),
        indicator_weight=float(result["indicator_weight"]),
        active_indicator_labels=[str(lbl) for lbl in result.get("active_indicator_labels", [])],
        matches=matches,
        compute_ms=total_ms,
    )
