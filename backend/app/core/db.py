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
    """Create the long-lived engine and session factory (idempotent)."""
    global _engine, _sessionmaker
    if _engine is None:
        settings = get_settings()
        _engine = create_async_engine(
            settings.database_url,
            pool_pre_ping=True,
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
