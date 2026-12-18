"""REST endpoints for user watchlist stocks."""

from __future__ import annotations

from datetime import UTC, datetime

from fastapi import APIRouter, HTTPException, Request, status

from backend.api.db import AppStateDB
from backend.api.routes_charts import MarketRuntime
from backend.api.schemas import (
    WatchlistAddRequest,
    WatchlistDeleteResponse,
    WatchlistItem,
    WatchlistListResponse,
)

router = APIRouter(prefix="/api/watchlist", tags=["watchlist"])


def _get_db(request: Request) -> AppStateDB:
    return request.app.state.db


def _get_runtime(request: Request) -> MarketRuntime:
    return request.app.state.runtime


def _utc_now_iso() -> str:
    return datetime.now(UTC).replace(microsecond=0).isoformat().replace("+00:00", "Z")


@router.get("", response_model=WatchlistListResponse)
def list_watchlist(request: Request) -> WatchlistListResponse:
    """List all watchlisted stocks newest first, enriched with live prices."""
    db = _get_db(request)
    runtime = _get_runtime(request)
    items = db.list_watchlist()
    enriched: list[WatchlistItem] = []
    for item in items:
        meta = runtime.get_symbol_meta(item.symbol)
        if meta:
            raw_asset_type = meta.get("asset_type")
            asset_type = (
                raw_asset_type if raw_asset_type in ("stock", "index") else item.asset_type
            )
            last_close = (
                float(meta["last_close"])
                if meta.get("last_close") is not None
                else item.last_close
            )
            change_pct = (
                float(meta["change_pct"])
                if meta.get("change_pct") is not None
                else item.change_pct
            )
            enriched.append(
                item.model_copy(
                    update={
                        "name": str(meta.get("name") or item.name),
                        "sector": str(meta.get("sector") or item.sector),
                        "asset_type": asset_type,
                        "last_close": last_close,
                        "change_pct": change_pct,
                    }
                )
            )
        else:
            enriched.append(item)
    return WatchlistListResponse(items=enriched)


@router.post("", response_model=WatchlistItem, status_code=status.HTTP_201_CREATED)
def add_watchlist_item(payload: WatchlistAddRequest, request: Request) -> WatchlistItem:
    """Add or update a stock in the user watchlist."""
    db = _get_db(request)
    runtime = _get_runtime(request)
    canonical = runtime.normalize_symbol(payload.symbol)
    if not canonical:
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail="Symbol cannot be empty",
        )
    meta = runtime.get_symbol_meta(canonical)

    item = WatchlistItem(
        symbol=canonical,
        name=str(
            (meta.get("name") if meta else None)
            or payload.name
            or canonical
        ),
        sector=str(
            (meta.get("sector") if meta else None)
            or payload.sector
            or "NSE"
        ),
        asset_type=(
            meta.get("asset_type")
            if meta and meta.get("asset_type") in ("stock", "index")
            else (payload.asset_type or "stock")
        ),
        timeframe=payload.timeframe,
        last_close=float(
            meta["last_close"]
            if meta and meta.get("last_close") is not None
            else (payload.last_close if payload.last_close is not None else 0.0)
        ),
        change_pct=float(
            meta["change_pct"]
            if meta and meta.get("change_pct") is not None
            else (payload.change_pct if payload.change_pct is not None else 0.0)
        ),
        created_at=_utc_now_iso(),
    )
    return db.upsert_watchlist_item(item)


@router.delete("/{symbol:path}", response_model=WatchlistDeleteResponse)
def delete_watchlist_item(symbol: str, request: Request) -> WatchlistDeleteResponse:
    """Remove a symbol from the watchlist."""
    db = _get_db(request)
    runtime = _get_runtime(request)
    canonical = runtime.normalize_symbol(symbol)
    if not canonical:
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail="Symbol cannot be empty",
        )
    deleted = db.delete_watchlist_item(canonical)
    if not deleted and canonical != symbol:
        deleted = db.delete_watchlist_item(symbol)
    if not deleted:
        raise HTTPException(status_code=404, detail=f"Symbol '{symbol}' not in watchlist")
    return WatchlistDeleteResponse(deleted=True, symbol=canonical)
