"""FastAPI application entrypoint with CORS, cache warmup, and daily IST Bhavcopy sync."""

from __future__ import annotations

import asyncio
import contextlib
import logging
import os
from collections.abc import AsyncIterator
from contextlib import asynccontextmanager
from datetime import datetime, timedelta
from pathlib import Path
from zoneinfo import ZoneInfo

from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware

from backend.api.db import AppStateDB
from backend.api.routes_charts import MarketRuntime
from backend.api.routes_charts import router as charts_router
from backend.api.routes_feedback import router as feedback_router
from backend.api.routes_fundamentals import router as fundamentals_router
from backend.api.routes_layouts import router as layouts_router
from backend.api.routes_similarity import router as similarity_router
from backend.api.routes_watchlist import router as watchlist_router

logger = logging.getLogger(__name__)

IST = ZoneInfo("Asia/Kolkata")
DAILY_SYNC_HOUR_IST = 19
DAILY_SYNC_MINUTE_IST = 30

ALLOWED_ORIGINS = [
    "http://localhost:5173",
    "http://127.0.0.1:5173",
    "http://localhost:3000",
    "http://127.0.0.1:3000",
]


def next_bhavcopy_sync_ist(now: datetime | None = None) -> datetime:
    """Compute the next weekday 19:30 IST timestamp for automated EOD Bhavcopy sync."""
    if now is None:
        now_ist = datetime.now(IST)
    elif now.tzinfo is None:
        now_ist = now.replace(tzinfo=IST)
    else:
        now_ist = now.astimezone(IST)

    candidate = now_ist.replace(
        hour=DAILY_SYNC_HOUR_IST,
        minute=DAILY_SYNC_MINUTE_IST,
        second=0,
        microsecond=0,
    )
    if candidate <= now_ist:
        candidate += timedelta(days=1)
    while candidate.weekday() >= 5:
        candidate += timedelta(days=1)
    return candidate


def _run_scheduled_bhavcopy_sync(app_runtime: MarketRuntime) -> int:
    """Run Bhavcopy sync and refresh MarketRuntime caches if bars or actions updated."""
    from backend.data.bhavcopy import sync_latest_bhavcopy

    storage = app_runtime._resolve_storage()
    result = sync_latest_bhavcopy(store=storage)
    updated = int(result.get("updated_symbols", 0)) if isinstance(result, dict) else 0
    adjusted = int(result.get("adjusted_symbols", 0)) if isinstance(result, dict) else 0
    if updated > 0 or adjusted > 0:
        if storage is not None and hasattr(storage, "reload"):
            storage.reload()
        app_runtime.clear_feature_caches()
        app_runtime.warm_caches()
        synced_at = (
            str(result["synced_at"])
            if isinstance(result, dict) and result.get("synced_at")
            else datetime.now(IST).replace(microsecond=0).isoformat()
        )
        app_runtime.bhavcopy_last_sync = synced_at
        app_runtime.db.set_meta("bhavcopy_last_sync", synced_at)
        logger.info(
            "Scheduled Bhavcopy sync updated %d symbols (corporate actions adjusted: %d).",
            updated,
            adjusted,
        )
    else:
        logger.info("Scheduled Bhavcopy sync finished with no new bars.")
    return updated


async def _daily_bhavcopy_sync_loop(app_runtime: MarketRuntime) -> None:
    """Background task that triggers Bhavcopy sync every weekday at 19:30 IST."""
    while True:
        target = next_bhavcopy_sync_ist()
        delay_seconds = max(1.0, (target - datetime.now(IST)).total_seconds())
        logger.info("Next scheduled local Bhavcopy sync at %s.", target.isoformat())
        await asyncio.sleep(delay_seconds)
        try:
            await asyncio.to_thread(_run_scheduled_bhavcopy_sync, app_runtime)
        except asyncio.CancelledError:
            raise
        except (ImportError, OSError, RuntimeError, ValueError) as exc:
            logger.warning("Scheduled local Bhavcopy sync failed: %s", exc)


def create_app(
    db_path: str | Path | None = None,
    db: AppStateDB | None = None,
    runtime: MarketRuntime | None = None,
    warm_on_startup: bool = True,
) -> FastAPI:
    """Create and configure the FastAPI application instance."""
    app_db = db if db is not None else AppStateDB(db_path=db_path)
    app_runtime = runtime if runtime is not None else MarketRuntime(db=app_db)

    @asynccontextmanager
    async def lifespan(fastapi_app: FastAPI) -> AsyncIterator[None]:
        fastapi_app.state.db = app_db
        fastapi_app.state.runtime = app_runtime
        if warm_on_startup and not app_runtime.cache_ready:
            app_runtime.warm_caches()

        sync_task: asyncio.Task[None] | None = None
        if warm_on_startup and os.environ.get("NIFTY_DAILY_BHAVCOPY_SYNC", "1") != "0":
            sync_task = asyncio.create_task(_daily_bhavcopy_sync_loop(app_runtime))
        fastapi_app.state.bhavcopy_sync_task = sync_task

        try:
            yield
        finally:
            if sync_task is not None:
                sync_task.cancel()
                with contextlib.suppress(asyncio.CancelledError):
                    await sync_task

    fastapi_app = FastAPI(
        title="NSE Chart Similarity & Preference-Learning API",
        version="1.0.0",
        lifespan=lifespan,
    )
    fastapi_app.state.db = app_db
    fastapi_app.state.runtime = app_runtime

    fastapi_app.add_middleware(
        CORSMiddleware,
        allow_origins=ALLOWED_ORIGINS,
        allow_credentials=True,
        allow_methods=["*"],
        allow_headers=["*"],
    )

    fastapi_app.include_router(charts_router)
    fastapi_app.include_router(fundamentals_router)
    fastapi_app.include_router(similarity_router)
    fastapi_app.include_router(feedback_router)
    fastapi_app.include_router(layouts_router)
    fastapi_app.include_router(watchlist_router)

    return fastapi_app


app = create_app()
