"""Async SQLAlchemy engine, session factory, and request-scoped session dep.

A single long-lived async engine and ``async_sessionmaker`` are created from
settings on app startup (wired into the lifespan in ``app.main``) and disposed
on shutdown. :func:`get_db_session` is the FastAPI dependency that yields an
``AsyncSession`` with rollback-on-exception / always-close semantics.

The ``/health`` route keeps its own short-lived NullPool engine
(``app.api.v1.router``) and does not use this module.
"""

from __future__ import annotations

from collections.abc import AsyncIterator

from sqlalchemy.ext.asyncio import (
    AsyncEngine,
    AsyncSession,
    async_sessionmaker,
    create_async_engine,
)

from app.core.config import get_settings

# Module-level singletons, populated by ``init_engine`` at app startup.
_engine: AsyncEngine | None = None
_sessionmaker: async_sessionmaker[AsyncSession] | None = None


def init_engine() -> AsyncEngine:
    """Create the long-lived engine and session factory (idempotent).

    Pool sizing (``db_pool_size`` / ``db_max_overflow``) is sized for the WORKER's
    worst-case demand (IMPORTANT I1): at ``max_jobs=8`` each ``ingest_document``
    holds its graph session AND the ``llm_calls`` recorder opens a SECOND
    concurrent session per LLM call, so peak ≈ ``2 * max_jobs`` checkouts (the 2×
    is *because the recorder opens a concurrent session per call*). The
    SQLAlchemy defaults (``pool_size=5 + max_overflow=10`` = 15) sit below that and
    a checkout would block ``pool_timeout`` then raise an opaque
    ``QueuePool TimeoutError``; the configured 12 + 12 = 24 clears ``2*max_jobs``
    with slack while staying far under Postgres ``max_connections=100``. The
    ``/health`` route's own ``NullPool`` engine is untouched by this.
    """
    global _engine, _sessionmaker
    if _engine is None:
        settings = get_settings()
        _engine = create_async_engine(
            settings.database_url,
            pool_pre_ping=True,
            pool_size=settings.db_pool_size,
            max_overflow=settings.db_max_overflow,
        )
        _sessionmaker = async_sessionmaker(
            _engine,
            expire_on_commit=False,
            autoflush=False,
        )
    return _engine


async def dispose_engine() -> None:
    """Dispose the engine on app shutdown (idempotent)."""
    global _engine, _sessionmaker
    if _engine is not None:
        await _engine.dispose()
        _engine = None
        _sessionmaker = None


def get_sessionmaker() -> async_sessionmaker[AsyncSession]:
    """Return the session factory, lazily initializing the engine if needed."""
    if _sessionmaker is None:
        init_engine()
    assert _sessionmaker is not None  # noqa: S101 — set by init_engine
    return _sessionmaker


async def get_db_session() -> AsyncIterator[AsyncSession]:
    """FastAPI dependency yielding an ``AsyncSession``.

    Rolls back on any exception raised by the handler and always closes the
    session. Commit is left to the caller (read-only handlers need none).
    """
    sessionmaker = get_sessionmaker()
    session = sessionmaker()
    try:
        yield session
    except Exception:
        await session.rollback()
        raise
    finally:
        await session.close()
