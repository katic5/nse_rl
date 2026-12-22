"""REST endpoints for company overview and key fundamental metrics."""

from __future__ import annotations

from typing import Annotated

from fastapi import APIRouter, HTTPException, Query, Request

from backend.api.routes_charts import MarketRuntime
from backend.api.schemas import FundamentalRecord, FundamentalsBundleResponse

router = APIRouter(prefix="/api", tags=["fundamentals"])


def _get_runtime(request: Request) -> MarketRuntime:
    return request.app.state.runtime


@router.get("/fundamentals", response_model=FundamentalsBundleResponse)
def get_all_fundamentals(
    request: Request,
    symbols: Annotated[
        str | None,
        Query(
            description=(
                "Optional comma-separated symbol filter, for example 'RELIANCE,M&M'. "
                "When omitted, returns all universe symbols."
            )
        ),
    ] = None,
) -> FundamentalsBundleResponse:
    """Return normalized fundamental records for all or selected NSE symbols."""
    runtime = _get_runtime(request)
    symbol_list: list[str] | None = None
    if symbols is not None:
        parsed = [part.strip() for part in symbols.split(",") if part.strip()]
        if parsed:
            symbol_list = parsed
    bundle = runtime.get_all_fundamentals(symbols=symbol_list)
    return FundamentalsBundleResponse.model_validate(bundle)


@router.get("/fundamentals/{symbol:path}", response_model=FundamentalRecord)
def get_symbol_fundamentals(
    symbol: str,
    request: Request,
) -> FundamentalRecord:
    """Return normalized company overview and key fundamentals for a single NSE symbol."""
    runtime = _get_runtime(request)
    try:
        record = runtime.get_fundamentals(symbol)
    except KeyError as exc:
        raise HTTPException(
            status_code=404,
            detail=f"Fundamentals for symbol '{symbol}' not found.",
        ) from exc
    return FundamentalRecord.model_validate(record)
