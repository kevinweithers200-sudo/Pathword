"""FastAPI application factory for the Pathword API."""

from collections.abc import AsyncIterator
from contextlib import asynccontextmanager

import structlog
from arq import create_pool
from arq.connections import ArqRedis, RedisSettings
from fastapi import FastAPI

from app.core.config import get_settings
from app.core.db import dispose_engine, init_engine
from app.core.errors import register_exception_handlers
from app.core.logging import configure_logging


@asynccontextmanager
async def lifespan(app: FastAPI) -> AsyncIterator[None]:
    """Configure logging, the DB engine, and the ARQ enqueue pool on startup.

    The ARQ redis pool (``app.state.arq_pool``) lets API handlers enqueue worker
    jobs (e.g. the P2.8 ingestion trigger) WITHOUT importing the worker module's
    runtime — the API process only needs the connection, not the job functions.
    It is created from ``REDIS_URL`` and closed on shutdown. If ``REDIS_URL`` is
    unset (e.g. a minimal test harness), the pool is left ``None`` and any handler
    that needs it surfaces a clear error via :func:`app.api.deps.get_arq_pool`.
    """
    configure_logging()
    init_engine()
    logger = structlog.get_logger(__name__)

    redis_url = get_settings().redis_url
    app.state.arq_pool = None
    if redis_url:
        app.state.arq_pool = await create_pool(RedisSettings.from_dsn(redis_url))

    await logger.ainfo("app.startup", version=app.version)
    yield
    pool: ArqRedis | None = getattr(app.state, "arq_pool", None)
    if pool is not None:
        await pool.aclose()
    await dispose_engine()
    await logger.ainfo("app.shutdown")


def create_app() -> FastAPI:
    """Construct and return the configured FastAPI application."""
    from app.api.v1.router import router as v1_router

    settings = get_settings()
    application = FastAPI(
        title="Pathword API",
        version=settings.app_version,
        docs_url="/api/v1/docs",
        openapi_url="/api/v1/openapi.json",
        redoc_url=None,
        lifespan=lifespan,
    )

    register_exception_handlers(application)
    application.include_router(v1_router, prefix="/api/v1")

    return application


app = create_app()
