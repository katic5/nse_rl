"""REST endpoints for feedback snapshots and personalized For You recommendations."""

from __future__ import annotations

import time
import uuid
from datetime import UTC, datetime
from typing import Annotated

from fastapi import APIRouter, HTTPException, Query, Request, status

from backend.api.routes_charts import (
    MINI_BARS_DEFAULT,
    SNAPSHOT_BARS_DEFAULT,
    MarketRuntime,
    _normalize_indicator_configs,
    compute_mini_indicators,
    df_to_candles,
    get_window_end,
    slice_df_to_window_end,
)
from backend.api.schemas import (
    CurrentFeedback,
    FeedbackCreateRequest,
    FeedbackCreateResponse,
    FeedbackDeleteResponse,
    FeedbackListResponse,
    FeedbackSnapshot,
    ForYouItem,
    ForYouMode,
    ForYouRequest,
    ForYouResponse,
    IndicatorConfig,
    TasteProfile,
    TasteProfileRequest,
    Timeframe,
)
from backend.engine.features import extract_snapshot_features
from backend.engine.recommender import get_taste_profile, recommend_for_you

router = APIRouter(prefix="/api", tags=["feedback"])


def _utc_now_iso() -> str:
    return datetime.now(UTC).replace(microsecond=0).isoformat().replace("+00:00", "Z")


def _get_runtime(request: Request) -> MarketRuntime:
    return request.app.state.runtime


def _resolve_preview_indicators(
    snapshots: list[FeedbackSnapshot],
) -> list[IndicatorConfig]:
    """Use the most recently liked snapshot's indicators for For You previews if any."""
    for snap in snapshots:
        if snap.action == "like" and snap.active_indicators:
            return _normalize_indicator_configs(snap.active_indicators)
    return []


def _build_feedback_snapshot(
    payload: FeedbackCreateRequest,
    runtime: MarketRuntime,
) -> FeedbackSnapshot:
    """Extract frozen chart data, indicator overlays, and ML features for a snapshot."""
    norm_sym = runtime.normalize_symbol(payload.symbol)
    meta = runtime.get_symbol_meta(norm_sym)
    df = runtime.get_ohlcv(norm_sym, payload.timeframe)

    if df is None or df.empty:
        raise HTTPException(
            status_code=404,
            detail=(
                f"OHLCV data for symbol '{payload.symbol}' "
                f"on timeframe '{payload.timeframe}' not found."
            ),
        )

    sliced_df = slice_df_to_window_end(df, payload.timeframe, payload.window_end)
    active_indicators = _normalize_indicator_configs(payload.active_indicators)
    engine_indicators = [ind.model_dump() for ind in active_indicators]

    snap_feats = extract_snapshot_features(
        sliced_df,
        active_indicators=engine_indicators,
        symbol=norm_sym,
        timeframe=payload.timeframe,
        window_end=payload.window_end,
    )

    ohlcv_snapshot = df_to_candles(
        sliced_df,
        timeframe=payload.timeframe,
        tail_bars=SNAPSHOT_BARS_DEFAULT,
    )
    indicator_snapshot = compute_mini_indicators(
        sliced_df,
        active_indicators=active_indicators,
        tail_bars=SNAPSHOT_BARS_DEFAULT,
    )
    resolved_window_end = str(
        snap_feats.get("window_end") or get_window_end(sliced_df, payload.timeframe)
    )

    return FeedbackSnapshot(
        id=str(uuid.uuid4()),
        symbol=norm_sym,
        name=meta["name"] if meta else norm_sym,
        sector=meta["sector"] if meta else "Other",
        asset_type=meta["asset_type"] if meta else "stock",
        timeframe=payload.timeframe,
        action=payload.action,
        window_end=resolved_window_end,
        last_close=float(snap_feats["last_close"]),
        change_pct=float(snap_feats.get("change_pct", 0.0)),
        active_indicators=active_indicators,
        ohlcv_snapshot=ohlcv_snapshot,
        indicator_snapshot=indicator_snapshot,
        feature_vector=[float(v) for v in snap_feats.get("feature_vector", [])],
        factor_scores={
            str(k): float(v) for k, v in snap_feats.get("factor_scores", {}).items()
        },
        created_at=_utc_now_iso(),
    )


def _build_for_you_response(
    runtime: MarketRuntime,
    timeframe: Timeframe,
    mode: ForYouMode,
    limit: int,
    snapshots: list[FeedbackSnapshot],
    feedback_map: dict[tuple[str, str, str], CurrentFeedback],
    offset: int = 0,
) -> ForYouResponse:
    """Compute personalized Exploit/Explore/Cold-Start setups for the given snapshots."""
    t0 = time.perf_counter()
    feature_cache = runtime.ensure_feature_index(timeframe)

    if feature_cache.get_timeframe_index(timeframe) is None:
        raise HTTPException(
            status_code=503,
            detail=f"No market universe loaded for timeframe '{timeframe}'.",
        )

    result = recommend_for_you(
        feedback_snapshots=snapshots,
        timeframe=timeframe,
        limit=limit,
        mode=mode,
        cache=feature_cache,
        offset=offset,
    )

    preview_indicators = _resolve_preview_indicators(snapshots)

    items: list[ForYouItem] = []
    for raw in result.get("items", []):
        sym = str(raw["symbol"])
        df = runtime.get_ohlcv(sym, timeframe)
        if df is not None and not df.empty:
            mini_candles = df_to_candles(df, timeframe=timeframe, tail_bars=MINI_BARS_DEFAULT)
            mini_indicators = compute_mini_indicators(
                df,
                active_indicators=preview_indicators,
                tail_bars=MINI_BARS_DEFAULT,
            )
        else:
            mini_candles = []
            mini_indicators = []

        cand_window_end = str(raw["window_end"])
        items.append(
            ForYouItem(
                symbol=sym,
                name=str(raw["name"]),
                sector=str(raw["sector"]),
                asset_type=raw["asset_type"],
                timeframe=timeframe,
                window_end=cand_window_end,
                affinity_score=float(raw["affinity_score"]),
                recommendation_type=raw["recommendation_type"],
                cluster_id=raw.get("cluster_id"),
                cluster_label=raw.get("cluster_label"),
                probe_hypothesis=raw.get("probe_hypothesis"),
                explanation=str(raw.get("explanation", "")),
                reasons=[str(r) for r in raw.get("reasons", [])],
                factor_scores={
                    str(k): float(v) for k, v in raw.get("factor_scores", {}).items()
                },
                last_close=float(raw["last_close"]),
                change_pct=float(raw["change_pct"]),
                near_52w_high_pct=float(raw["near_52w_high_pct"]),
                mini_candles=mini_candles,
                mini_indicators=mini_indicators,
                current_feedback=feedback_map.get((sym, timeframe, cand_window_end)),
            )
        )

    taste_profile = TasteProfile.model_validate(result["taste_profile"])
    total_ms = round((time.perf_counter() - t0) * 1000.0, 2)
    return ForYouResponse(
        timeframe=timeframe,
        mode=mode,
        items=items,
        total_eligible=int(result.get("total_eligible", len(items))),
        offset=int(result.get("offset", offset)),
        has_more=bool(result.get("has_more", False)),
        taste_profile=taste_profile,
        compute_ms=total_ms,
    )


@router.post(
    "/feedback",
    response_model=FeedbackCreateResponse,
    status_code=status.HTTP_201_CREATED,
)
def create_feedback(
    payload: FeedbackCreateRequest,
    request: Request,
) -> FeedbackCreateResponse:
    """Capture and persist a frozen chart snapshot for a Like or Dislike action."""
    runtime = _get_runtime(request)
    snapshot = _build_feedback_snapshot(payload, runtime)
    saved = runtime.db.save_feedback_snapshot(snapshot)
    all_snapshots = runtime.db.list_feedback_snapshots()
    taste_profile = TasteProfile.model_validate(get_taste_profile(all_snapshots))
    return FeedbackCreateResponse(snapshot=saved, taste_profile=taste_profile)


@router.post("/snapshot-preview", response_model=FeedbackSnapshot)
def create_snapshot_preview(
    payload: FeedbackCreateRequest,
    request: Request,
) -> FeedbackSnapshot:
    """Extract and return a frozen FeedbackSnapshot without persisting to local SQLite."""
    runtime = _get_runtime(request)
    return _build_feedback_snapshot(payload, runtime)


@router.get("/feedback", response_model=FeedbackListResponse)
def list_feedback(request: Request) -> FeedbackListResponse:
    """List all saved feedback snapshots sorted newest first."""
    runtime = _get_runtime(request)
    items = runtime.db.list_feedback_snapshots()
    likes = sum(1 for item in items if item.action == "like")
    dislikes = sum(1 for item in items if item.action == "dislike")
    return FeedbackListResponse(
        items=items,
        total=len(items),
        likes=likes,
        dislikes=dislikes,
    )


@router.delete("/feedback/{snapshot_id}", response_model=FeedbackDeleteResponse)
def delete_feedback(snapshot_id: str, request: Request) -> FeedbackDeleteResponse:
    """Delete a saved feedback snapshot and return the updated taste profile."""
    runtime = _get_runtime(request)
    deleted = runtime.db.delete_feedback_snapshot(snapshot_id)
    if not deleted:
        raise HTTPException(
            status_code=404,
            detail=f"Feedback snapshot '{snapshot_id}' not found.",
        )
    remaining = runtime.db.list_feedback_snapshots()
    taste_profile = TasteProfile.model_validate(get_taste_profile(remaining))
    return FeedbackDeleteResponse(
        deleted=True,
        id=snapshot_id,
        taste_profile=taste_profile,
    )


@router.get("/for-you", response_model=ForYouResponse)
@router.get("/feed", response_model=ForYouResponse)
def get_for_you(
    request: Request,
    timeframe: Annotated[Timeframe, Query()] = "1D",
    limit: Annotated[int, Query(ge=1, le=600)] = 24,
    offset: Annotated[int, Query(ge=0)] = 0,
    mode: Annotated[ForYouMode, Query()] = "all",
) -> ForYouResponse:
    """Return paginated personalized Feed setups using local SQLite snapshots."""
    runtime = _get_runtime(request)
    all_snapshots = runtime.db.list_feedback_snapshots()
    feedback_map = runtime.db.get_feedback_lookup_map(timeframe=timeframe)
    return _build_for_you_response(
        runtime=runtime,
        timeframe=timeframe,
        mode=mode,
        limit=limit,
        snapshots=all_snapshots,
        feedback_map=feedback_map,
        offset=offset,
    )


@router.post("/for-you", response_model=ForYouResponse)
@router.post("/feed", response_model=ForYouResponse)
def post_for_you(
    payload: ForYouRequest,
    request: Request,
) -> ForYouResponse:
    """Return paginated personalized Feed setups from caller-supplied snapshots without SQLite."""
    runtime = _get_runtime(request)
    feedback_map = {
        (snap.symbol, snap.timeframe, snap.window_end): CurrentFeedback(
            id=snap.id,
            action=snap.action,
            created_at=snap.created_at,
        )
        for snap in payload.feedback_snapshots
        if snap.timeframe == payload.timeframe
    }
    return _build_for_you_response(
        runtime=runtime,
        timeframe=payload.timeframe,
        mode=payload.mode,
        limit=payload.limit,
        snapshots=payload.feedback_snapshots,
        feedback_map=feedback_map,
        offset=payload.offset,
    )


@router.post("/taste-profile", response_model=TasteProfile)
def post_taste_profile(payload: TasteProfileRequest) -> TasteProfile:
    """Compute a TasteProfile from caller-supplied snapshots without touching SQLite."""
    return TasteProfile.model_validate(get_taste_profile(payload.feedback_snapshots))
