"""FastAPI application entrypoint with CORS and startup cache pre-warming."""

from __future__ import annotations

from collections.abc import AsyncIterator
from contextlib import asynccontextmanager
from pathlib import Path

from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware

from backend.api.db import AppStateDB
from backend.api.routes_charts import MarketRuntime
from backend.api.routes_charts import router as charts_router
from backend.api.routes_feedback import router as feedback_router
from backend.api.routes_layouts import router as layouts_router
from backend.api.routes_similarity import router as similarity_router

ALLOWED_ORIGINS = [
    "http://localhost:5173",
    "http://127.0.0.1:5173",
    "http://localhost:3000",
    "http://127.0.0.1:3000",
]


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
        yield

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
    fastapi_app.include_router(similarity_router)
    fastapi_app.include_router(feedback_router)
    fastapi_app.include_router(layouts_router)

    return fastapi_app


app = create_app()
