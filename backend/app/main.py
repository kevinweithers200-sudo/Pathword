"""FastAPI application factory for the Pathword API."""

from collections.abc import AsyncIterator
from contextlib import asynccontextmanager

import structlog
from fastapi import FastAPI

from app.core.config import get_settings
from app.core.db import dispose_engine, init_engine
from app.core.errors import register_exception_handlers
from app.core.logging import configure_logging


@asynccontextmanager
async def lifespan(app: FastAPI) -> AsyncIterator[None]:
    """Configure logging and the DB engine on startup; clean up on shutdown."""
    configure_logging()
    init_engine()
    logger = structlog.get_logger(__name__)
    await logger.ainfo("app.startup", version=app.version)
    yield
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
