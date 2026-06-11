"""API v1 router aggregator.

Currently includes only the health route; additional routers are included as
each phase of the plan is implemented.
"""

import asyncio
from pathlib import Path
from typing import Any

import redis.asyncio as aioredis
import structlog
from fastapi import APIRouter, Depends
from fastapi.responses import JSONResponse
from sqlalchemy import text
from sqlalchemy.ext.asyncio import create_async_engine
from sqlalchemy.pool import NullPool

from app.api.v1.routers import admin as admin_router
from app.api.v1.routers import alert_rules as alert_rules_router
from app.api.v1.routers import alerts as alerts_router
from app.api.v1.routers import auth as auth_router
from app.api.v1.routers import briefings as briefings_router
from app.api.v1.routers import chat as chat_router
from app.api.v1.routers import competitors as competitors_router
from app.api.v1.routers import documents as documents_router
from app.api.v1.routers import events as events_router
from app.api.v1.routers import insights as insights_router
from app.api.v1.routers import search as search_router
from app.api.v1.routers import topics as topics_router
from app.api.v1.routers import trends as trends_router
from app.api.v1.routers import users as users_router
from app.core.config import Settings, get_settings

router = APIRouter()
logger = structlog.get_logger(__name__)

router.include_router(auth_router.router, prefix="/auth", tags=["auth"])
router.include_router(users_router.router, prefix="/users", tags=["users"])
router.include_router(admin_router.router, prefix="/admin", tags=["admin"])
router.include_router(search_router.router, prefix="/search", tags=["search"])
router.include_router(chat_router.router, prefix="/chat", tags=["chat"])
router.include_router(events_router.router, prefix="/events", tags=["events"])
router.include_router(documents_router.router, prefix="/documents", tags=["documents"])
router.include_router(competitors_router.router, prefix="/competitors", tags=["competitors"])
router.include_router(trends_router.router, prefix="/trends", tags=["trends"])
router.include_router(topics_router.router, prefix="/topics", tags=["topics"])
router.include_router(insights_router.router, prefix="/insights", tags=["insights"])
router.include_router(alerts_router.router, prefix="/alerts", tags=["alerts"])
router.include_router(alert_rules_router.router, prefix="/alert-rules", tags=["alert-rules"])
router.include_router(briefings_router.router, prefix="/briefings", tags=["briefings"])


async def _check_db_and_migrations(database_url: str) -> tuple[str, str | None, str]:
    """Open a single NullPool engine, run SELECT 1, and read alembic_version rows.

    Returns (db_status, db_error, migrations_status).
    migrations_status is 'current', 'behind', or 'unknown'.
    """
    engine = create_async_engine(database_url, poolclass=NullPool, pool_pre_ping=False)
    db_status = "error"
    db_err: str | None = None
    migrations_status = "unknown"

    try:
        async with asyncio.timeout(2):
            async with engine.connect() as conn:
                # DB ping
                await conn.execute(text("SELECT 1"))
                db_status = "ok"

                # Read all applied revisions
                try:
                    result = await conn.execute(text("SELECT version_num FROM alembic_version"))
                    applied_revs = {row[0] for row in result.fetchall()}
                except Exception:  # noqa: BLE001
                    # Table absent — treat as no migrations applied
                    applied_revs = set()

        # Compare applied revisions to script heads (set-based)
        head_revs = _get_alembic_heads()
        if applied_revs == head_revs:
            # Equal sets (including both empty) → current
            migrations_status = "current"
        elif applied_revs and not head_revs:
            # Migrations applied but scripts missing — treat as current
            migrations_status = "current"
        else:
            migrations_status = "behind"

    except TimeoutError:
        db_err = "timeout after 2s"
    except Exception as exc:  # noqa: BLE001
        db_err = str(exc)
    finally:
        try:
            await engine.dispose()
        except Exception:  # noqa: BLE001
            pass

    return db_status, db_err, migrations_status


def _get_alembic_heads() -> set[str]:
    """Return the set of Alembic head revisions from the migration scripts.

    Resolves script_location relative to this file (backend/alembic) instead of
    CWD, so the check works regardless of where uvicorn is launched from.
    Returns an empty set when the scripts directory is missing.
    """
    try:
        from alembic.config import Config
        from alembic.script import ScriptDirectory

        # __file__ is backend/app/api/v1/router.py → go up 4 levels to backend/
        backend_dir = Path(__file__).resolve().parents[3]
        script_location = str(backend_dir / "alembic")

        cfg = Config()
        cfg.set_main_option("script_location", script_location)
        script = ScriptDirectory.from_config(cfg)
        return set(script.get_heads())
    except Exception:  # noqa: BLE001
        return set()


async def _check_redis(redis_url: str) -> tuple[str, str | None]:
    """Ping Redis. Returns ('ok', None) or ('error', reason)."""
    client: aioredis.Redis | None = None
    try:
        client = aioredis.from_url(redis_url, socket_connect_timeout=2, socket_timeout=2)
        async with asyncio.timeout(2):
            await client.ping()
        return "ok", None
    except TimeoutError:
        return "error", "timeout after 2s"
    except Exception as exc:  # noqa: BLE001
        return "error", str(exc)
    finally:
        if client is not None:
            await client.aclose()


@router.get(
    "/health",
    summary="Liveness/readiness check",
    response_description="Service health status",
    tags=["ops"],
)
async def health(settings: Settings = Depends(get_settings)) -> JSONResponse:  # noqa: B008
    """Return service health after pinging Postgres and Redis.

    HTTP 200 when all components are ok; HTTP 503 when any component is
    degraded (db/redis error, or migrations behind).

    Response schema (exact):
        {"status":"ok","db":"ok","redis":"ok","migrations":"current","version":"0.1.0"}
    """
    db_status, db_err, migrations_status = await _check_db_and_migrations(settings.database_url)
    redis_status, redis_err = await _check_redis(settings.redis_url)

    # Determine overall status
    is_degraded = db_status != "ok" or redis_status != "ok" or migrations_status == "behind"
    overall = "degraded" if is_degraded else "ok"
    http_status = 503 if is_degraded else 200

    body: dict[str, Any] = {
        "status": overall,
        "db": db_status,
        "redis": redis_status,
        "migrations": migrations_status,
        "version": settings.app_version,
    }

    # Warn on every degraded outcome, including migrations behind
    if is_degraded:
        await logger.awarning(
            "health.degraded",
            db=db_status,
            db_error=db_err,
            redis=redis_status,
            redis_error=redis_err,
            migrations=migrations_status,
        )

    return JSONResponse(content=body, status_code=http_status)
