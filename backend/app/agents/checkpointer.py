"""LangGraph Postgres checkpointer wiring for the ``research_agent`` (§4.2, §5.3).

The ``research_agent`` is the only agent that persists multi-turn conversational
state, and it does so through the LangGraph Postgres checkpointer keyed by
``thread_id = chat_sessions.id``. This module owns the lifecycle of that
checkpointer so the import of ``langgraph.checkpoint.postgres`` stays confined to
``app/agents/`` and the rest of the app never touches it.

Two things matter here:

1. **Connection driver.** The saver
   (:class:`~langgraph.checkpoint.postgres.aio.AsyncPostgresSaver`) drives its
   connection through **psycopg**, not asyncpg — so it needs a ``postgresql://``
   DSN (no ``+asyncpg`` suffix). :func:`_psycopg_dsn` strips the SQLAlchemy driver
   suffix from ``Settings.database_url`` so one configured URL serves both the
   asyncpg app engine and the psycopg checkpointer.

2. **``setup()`` is required exactly once.** The saver creates its own four tables
   (``checkpoints``, ``checkpoint_blobs``, ``checkpoint_writes``,
   ``checkpoint_migrations``) in the default schema of the ``pathword`` database
   via :meth:`AsyncPostgresSaver.setup`. Those tables are deliberately **NOT**
   Alembic-managed — ``alembic/env.py`` excludes them by name from autogenerate, so
   ``alembic check`` stays clean. :func:`ensure_checkpointer_setup` runs ``setup()``
   idempotently (the saver guards re-runs via ``checkpoint_migrations``), wired into
   app startup by :func:`app.main` (P3.7) or invoked lazily by a caller.

Windows note: psycopg's async path cannot run on the default ``ProactorEventLoop``
and requires a ``SelectorEventLoop``. The Linux containers (the deployment target)
have no such constraint; on a Windows dev host a runner sets the loop policy. This
module does not force a loop policy itself (a library must not mutate global event
loop policy), but documents the requirement so the smoke / app entrypoint can.
"""

from __future__ import annotations

from contextlib import asynccontextmanager
from typing import TYPE_CHECKING

from langgraph.checkpoint.postgres.aio import AsyncPostgresSaver
from psycopg.rows import dict_row
from psycopg_pool import AsyncConnectionPool

from app.core.config import get_settings
from app.core.logging import get_logger

if TYPE_CHECKING:
    from collections.abc import AsyncIterator

_logger = get_logger(__name__)


def _psycopg_dsn(database_url: str | None = None) -> str:
    """Return a psycopg-compatible DSN from the configured SQLAlchemy URL.

    The app's ``database_url`` is an asyncpg URL
    (``postgresql+asyncpg://…``); psycopg wants a bare ``postgresql://…`` DSN.
    Strips the ``+asyncpg`` (or any ``+driver``) suffix from the scheme; everything
    else (credentials, host, port, database, query string) is preserved verbatim.
    """
    url = database_url or get_settings().database_url
    if not url:
        raise RuntimeError(
            "No database URL configured; the research_agent checkpointer needs "
            "Settings.database_url (or DATABASE_URL)."
        )
    scheme, sep, rest = url.partition("://")
    if not sep:
        return url
    # Drop a SQLAlchemy '+driver' qualifier from the scheme (postgresql+asyncpg ->
    # postgresql) so psycopg accepts it; a bare 'postgresql' is left unchanged.
    base_scheme = scheme.split("+", 1)[0]
    return f"{base_scheme}://{rest}"


@asynccontextmanager
async def checkpointer_cm(
    database_url: str | None = None,
    *,
    pool_size: int | None = None,
) -> AsyncIterator[AsyncPostgresSaver]:
    """Async-context-manager yielding a **pool-backed** :class:`AsyncPostgresSaver`.

    Opens a psycopg :class:`AsyncConnectionPool` (max ``pool_size`` connections,
    defaulting to ``Settings.checkpointer_pool_size``) for the lifetime of the
    context and yields the saver bound to it. The saver checks a connection out of
    the pool per operation and returns it, so concurrent chat turns no longer
    serialize through — nor fail over — a single shared connection (the prior
    behaviour, the §4.2 hardening this replaces). Every pooled connection is opened
    ``autocommit=True`` with the ``dict_row`` factory, exactly as
    :meth:`AsyncPostgresSaver.from_conn_string` configures its single connection
    (the saver requires both).

    Does **not** call ``setup()`` — that is :func:`ensure_checkpointer_setup`'s job
    (run once at startup), so opening the pool stays cheap. The pool is closed when
    the context exits (process shutdown, via the app lifespan's ``AsyncExitStack``).
    """
    dsn = _psycopg_dsn(database_url)
    max_size = pool_size if pool_size is not None else get_settings().checkpointer_pool_size
    pool = AsyncConnectionPool(
        conninfo=dsn,
        min_size=1,
        max_size=max(1, max_size),
        open=False,
        # The saver demands autocommit + dict_row on every connection it uses.
        kwargs={"autocommit": True, "row_factory": dict_row},
    )
    await pool.open(wait=True)
    try:
        # The pool's connections use ``dict_row`` (set via ``kwargs`` above), but that
        # is a runtime arg the type system can't see, so the pool reads as the default
        # tuple-row type — hence the ignore. The saver requires dict rows, which it gets.
        yield AsyncPostgresSaver(pool)  # type: ignore[arg-type]
    finally:
        await pool.close()


async def ensure_checkpointer_setup(database_url: str | None = None) -> None:
    """Idempotently create the checkpointer's tables (``setup()``), once.

    Calls :meth:`AsyncPostgresSaver.setup`, which creates the four checkpointer
    tables if absent and applies any pending checkpointer migrations (tracked in
    ``checkpoint_migrations``, so a re-run is a cheap no-op). Wired into app/worker
    startup (P3.7); the integration tests that exercise multi-turn threading call
    it directly (or use an in-memory saver). The tables are NOT Alembic-managed —
    ``alembic/env.py`` excludes them by name — so this is the *only* place they are
    created.
    """
    dsn = _psycopg_dsn(database_url)
    async with AsyncPostgresSaver.from_conn_string(dsn) as saver:
        await saver.setup()
    _logger.info("research_agent.checkpointer_setup_complete")


__all__ = [
    "checkpointer_cm",
    "ensure_checkpointer_setup",
]
