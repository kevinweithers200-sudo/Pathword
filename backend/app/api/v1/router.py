"""API v1 router aggregator.

Currently includes only the health route; additional routers are included as
each phase of the plan is implemented.
"""

import asyncio
from typing import Any

import redis.asyncio as aioredis
import structlog
from fastapi import APIRouter
from fastapi.responses import JSONResponse
from sqlalchemy import text
from sqlalchemy.ext.asyncio import create_async_engine

from app.core.config import get_settings

router = APIRouter()
logger = structlog.get_logger(__name__)


async def _check_db(database_url: str) -> tuple[str, str | None]:
    """Ping Postgres via a short-lived engine. Returns ('ok', None) or ('error', reason)."""
    try:
        engine = create_async_engine(database_url, pool_pre_ping=False)
        async with asyncio.timeout(2):
            async with engine.connect() as conn:
                await conn.execute(text("SELECT 1"))
        await engine.dispose()
        return "ok", None
    except Exception as exc:  # noqa: BLE001
        return "error", str(exc)


async def _get_alembic_revision(database_url: str) -> str | None:
    """Query alembic_version for the current revision. Returns None if table absent."""
    try:
        engine = create_async_engine(database_url, pool_pre_ping=False)
        async with asyncio.timeout(2):
            async with engine.connect() as conn:
                result = await conn.execute(
                    text(
                        "SELECT version_num FROM alembic_version LIMIT 1"
                    )
                )
                row = result.fetchone()
        await engine.dispose()
        return row[0] if row else None
    except Exception:  # noqa: BLE001
        return None


def _get_alembic_head() -> str | None:
    """Return the Alembic head revision from the migration scripts, or None if absent."""
    try:
        from alembic.config import Config
        from alembic.script import ScriptDirectory

        cfg = Config()
        cfg.set_main_option("script_location", "alembic")
        script = ScriptDirectory.from_config(cfg)
        heads = script.get_heads()
        return heads[0] if heads else None
    except Exception:  # noqa: BLE001
        return None


async def _check_redis(redis_url: str) -> tuple[str, str | None]:
    """Ping Redis. Returns ('ok', None) or ('error', reason)."""
    client: aioredis.Redis | None = None
    try:
        client = aioredis.from_url(redis_url, socket_connect_timeout=2, socket_timeout=2)
        async with asyncio.timeout(2):
            await client.ping()
        return "ok", None
    except Exception as exc:  # noqa: BLE001
        return "error", str(exc)
    finally:
        if client is not None:
            await client.aclose()


async def _check_migrations(database_url: str) -> str:
    """Compare DB revision to Alembic head.

    Returns 'current', 'behind', or 'unknown'.
    Both empty → 'current' (fresh DB, no migrations yet).
    """
    db_rev = await _get_alembic_revision(database_url)
    head_rev = _get_alembic_head()

    if db_rev is None and head_rev is None:
        return "current"
    if db_rev == head_rev:
        return "current"
    if db_rev is None and head_rev is not None:
        return "behind"
    if db_rev is not None and head_rev is None:
        # Migrations applied but scripts missing — treat as current for health
        return "current"
    return "behind"


@router.get(
    "/health",
    summary="Liveness/readiness check",
    response_description="Service health status",
    tags=["ops"],
)
async def health() -> JSONResponse:
    """Return service health after pinging Postgres and Redis.

    HTTP 200 when all components are ok; HTTP 503 when any component is
    degraded (db/redis error, or migrations behind).

    Response schema (exact):
        {"status":"ok","db":"ok","redis":"ok","migrations":"current","version":"0.1.0"}
    """
    settings = get_settings()

    db_status, db_err = await _check_db(settings.database_url)
    redis_status, redis_err = await _check_redis(settings.redis_url)

    # Only check migrations when db is up; otherwise return 'unknown'
    if db_status == "ok":
        migrations_status = await _check_migrations(settings.database_url)
    else:
        migrations_status = "unknown"

    # Determine overall status
    is_degraded = (
        db_status != "ok"
        or redis_status != "ok"
        or migrations_status == "behind"
    )
    overall = "degraded" if is_degraded else "ok"
    http_status = 503 if is_degraded else 200

    body: dict[str, Any] = {
        "status": overall,
        "db": db_status,
        "redis": redis_status,
        "migrations": migrations_status,
        "version": settings.app_version,
    }

    if db_err or redis_err:
        await logger.awarning(
            "health.degraded",
            db=db_status,
            db_error=db_err,
            redis=redis_status,
            redis_error=redis_err,
            migrations=migrations_status,
        )

    return JSONResponse(content=body, status_code=http_status)
