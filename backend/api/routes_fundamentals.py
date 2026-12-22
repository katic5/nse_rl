"""REST endpoints for company overview, key fundamentals, and 5-year financial statements."""

from __future__ import annotations

from typing import Annotated

from fastapi import APIRouter, HTTPException, Query, Request

from backend.api.routes_charts import MarketRuntime
from backend.api.schemas import (
    FinancialsBundleResponse,
    FinancialStatementsRecord,
    FundamentalRecord,
    FundamentalsBundleResponse,
)

router = APIRouter(prefix="/api", tags=["fundamentals"])


def _get_runtime(request: Request) -> MarketRuntime:
    return request.app.state.runtime


def _parse_symbols_query(symbols: str | None) -> list[str] | None:
    if symbols is None:
        return None
    parsed = [part.strip() for part in symbols.split(",") if part.strip()]
    return parsed or None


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
    include_statements: Annotated[
        bool,
        Query(
            description=(
                "When true, attaches consolidated 5-year financial statements to each item. "
                "Defaults to false so the fundamentals snapshot bundle stays lightweight."
            )
        ),
    ] = False,
) -> FundamentalsBundleResponse:
    """Return normalized fundamental records for all or selected NSE symbols."""
    runtime = _get_runtime(request)
    symbol_list = _parse_symbols_query(symbols)
    bundle = runtime.get_all_fundamentals(
        symbols=symbol_list,
        include_statements=include_statements,
    )
    return FundamentalsBundleResponse.model_validate(bundle)


@router.get("/fundamentals/{symbol:path}", response_model=FundamentalRecord)
def get_symbol_fundamentals(
    symbol: str,
    request: Request,
    include_statements: Annotated[
        bool,
        Query(
            description="Include consolidated 5-year financial statements when available (default: true)."
        ),
    ] = True,
) -> FundamentalRecord:
    """Return normalized company overview and key fundamentals for a single NSE symbol."""
    runtime = _get_runtime(request)
    try:
        record = runtime.get_fundamentals(symbol, include_statements=include_statements)
    except KeyError as exc:
        raise HTTPException(
            status_code=404,
            detail=f"Fundamentals for symbol '{symbol}' not found.",
        ) from exc
    return FundamentalRecord.model_validate(record)


@router.get("/financials", response_model=FinancialsBundleResponse)
def get_all_financials(
    request: Request,
    symbols: Annotated[
        str | None,
        Query(
            description=(
                "Optional comma-separated symbol filter, for example 'RELIANCE,TCS'. "
                "When omitted, returns all symbols with stored 5-year financial statements."
            )
        ),
    ] = None,
) -> FinancialsBundleResponse:
    """Return consolidated (or standalone) 5-year P&L, Balance Sheet, and Cash Flow statements."""
    runtime = _get_runtime(request)
    symbol_list = _parse_symbols_query(symbols)
    bundle = runtime.get_all_financials(symbols=symbol_list)
    return FinancialsBundleResponse.model_validate(bundle)


@router.get("/financials/{symbol:path}", response_model=FinancialStatementsRecord)
def get_symbol_financials(
    symbol: str,
    request: Request,
) -> FinancialStatementsRecord:
    """Return consolidated (or standalone) 5-year financial statements for a single NSE symbol."""
    runtime = _get_runtime(request)
    try:
        record = runtime.get_financials(symbol)
    except KeyError as exc:
        raise HTTPException(
            status_code=404,
            detail=f"Financial statements for symbol '{symbol}' not found.",
        ) from exc
    return FinancialStatementsRecord.model_validate(record)
