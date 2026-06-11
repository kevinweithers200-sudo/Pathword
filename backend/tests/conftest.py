"""Pytest fixtures for the backend test suite (P1.10).

Provides an isolated ``pathword_test`` database and the SQLAlchemy 2.0 async
test pattern:

- A **session-scoped** fixture (:func:`_test_database`) drops and recreates the
  ``pathword_test`` database on the running Postgres server and runs
  ``alembic upgrade head`` against it. The real ``pathword`` application
  database is never touched.
- A **session-scoped** async engine (:func:`engine`) bound to that database.
- A **function-scoped** :func:`db_connection` that opens a connection, begins an
  outer transaction, and rolls it back after the test, plus :func:`db_session`
  which binds an :class:`AsyncSession` to that connection with
  ``join_transaction_mode="create_savepoint"`` — so every test sees the
  migrated/seeded schema in isolation, even if the code under test commits.

``asyncio_mode = "auto"`` (set in ``pyproject.toml``) makes ``async def`` tests
and async fixtures run without explicit ``@pytest.mark.asyncio`` markers. Every
async fixture pins ``loop_scope="session"`` so the session-scoped engine and the
function-scoped session/connection share one event loop (asyncpg connections are
loop-affine).

Note: ``pathword_test`` is migration-seeded with reference data only (the 10
topics from the data migration) — tests create their own users/rows inside the
per-test transaction (``db_session``), which is rolled back afterwards.
"""

from __future__ import annotations

import os
import subprocess
import sys
from collections.abc import AsyncIterator
from pathlib import Path
from urllib.parse import urlsplit, urlunsplit

import httpx
import pytest
import pytest_asyncio
from httpx import ASGITransport
from sqlalchemy.ext.asyncio import (
    AsyncConnection,
    AsyncEngine,
    AsyncSession,
    async_sessionmaker,
    create_async_engine,
)

from app.core.db import get_db_session
from app.main import create_app


def pytest_collection_modifyitems(config: pytest.Config, items: list[pytest.Item]) -> None:
    """Deselect ``@pytest.mark.evals`` tests unless explicitly requested (§12.4).

    The RAG eval (``tests/evals/test_rag_eval.py``) hits the real OpenAI API and
    costs real money, so — like a CI-only job — it must NOT run in the default
    ``uv run pytest`` gate. It runs ONLY when the marker is explicitly selected with
    ``-m evals`` (or any ``-m`` expression that names ``evals``). This keeps the
    normal suite fast, key-less, and free, while the ``evals`` marker stays the one
    switch that turns the live gate on (mirroring §12.4's intent that the marker
    handles deselection). ``@pytest.mark.integration`` is intentionally left ON by
    default — those run against the local compose stack at no LLM cost.
    """
    marker_expr = config.getoption("-m", default="") or ""
    if "evals" in marker_expr:
        return  # explicit opt-in — let them run.
    skip_evals = pytest.mark.skip(reason="eval suite (real OpenAI spend); run with -m evals")
    for item in items:
        # Match the actual ``@pytest.mark.evals`` marker, NOT the path-derived
        # ``evals`` keyword (the ``tests/unit/evals/`` package name would otherwise
        # match its own — free, key-less — pure-logic unit tests).
        if item.get_closest_marker("evals") is not None:
            item.add_marker(skip_evals)


# backend/ — the directory that contains ``alembic.ini`` and ``app``.
_BACKEND_DIR = Path(__file__).resolve().parent.parent

_DEFAULT_TEST_URL = "postgresql+asyncpg://pathword:pathword@127.0.0.1:5432/pathword_test"


def _swap_database(url: str, new_db: str) -> str:
    """Return ``url`` with its path (database name) replaced by ``new_db``."""
    parts = urlsplit(url)
    return urlunsplit(parts._replace(path=f"/{new_db}"))


def _test_database_url() -> str:
    """Resolve the async URL of the throwaway ``pathword_test`` database.

    Precedence:
      1. ``TEST_DATABASE_URL`` (used as-is) — set by CI to point at the service
         container.
      2. ``DATABASE_URL`` with the database name swapped to ``pathword_test``.
      3. The local-compose default.
    """
    explicit = os.getenv("TEST_DATABASE_URL")
    if explicit:
        return explicit
    base = os.getenv("DATABASE_URL")
    if base:
        return _swap_database(base, "pathword_test")
    return _DEFAULT_TEST_URL


# ---------------------------------------------------------------------------
# Database lifecycle.
#
# Every async fixture below pins ``loop_scope="session"`` so the session-scoped
# engine and the function-scoped session/connection all run on one event loop —
# asyncpg connections are loop-affine, so a shared loop is required.
# ---------------------------------------------------------------------------


@pytest.fixture(scope="session")
def test_database_url() -> str:
    """The async (asyncpg) URL of the ``pathword_test`` database."""
    return _test_database_url()


@pytest_asyncio.fixture(scope="session", loop_scope="session")
async def _test_database(test_database_url: str) -> AsyncIterator[str]:
    """Create a fresh ``pathword_test`` DB and migrate it to head.

    Connects to the server's maintenance ``postgres`` database in AUTOCOMMIT,
    force-drops any stale ``pathword_test``, recreates it, then shells out to
    ``alembic upgrade head`` with ``DATABASE_URL`` pointed at the new DB
    (alembic's ``env.py`` reads ``DATABASE_URL``). Yields the test URL.
    """
    admin_url = _swap_database(test_database_url, "postgres")
    admin_engine = create_async_engine(admin_url, isolation_level="AUTOCOMMIT")
    try:
        async with admin_engine.connect() as conn:
            await conn.exec_driver_sql("DROP DATABASE IF EXISTS pathword_test WITH (FORCE)")
            await conn.exec_driver_sql("CREATE DATABASE pathword_test")
    finally:
        await admin_engine.dispose()

    # Run migrations in a subprocess so alembic's own asyncio.run() does not
    # collide with the test event loop. env.py reads DATABASE_URL.
    result = subprocess.run(
        [sys.executable, "-m", "alembic", "upgrade", "head"],
        cwd=_BACKEND_DIR,
        env={**os.environ, "DATABASE_URL": test_database_url},
        capture_output=True,
        text=True,
    )
    if result.returncode != 0:
        raise RuntimeError(
            "alembic upgrade head failed for the test database:\n"
            f"stdout:\n{result.stdout}\nstderr:\n{result.stderr}"
        )

    yield test_database_url


@pytest_asyncio.fixture(scope="session", loop_scope="session")
async def engine(_test_database: str) -> AsyncIterator[AsyncEngine]:
    """Session-scoped async engine bound to the migrated ``pathword_test`` DB."""
    eng = create_async_engine(_test_database, pool_pre_ping=True)
    try:
        yield eng
    finally:
        await eng.dispose()


@pytest_asyncio.fixture(loop_scope="session")
async def db_connection(engine: AsyncEngine) -> AsyncIterator[AsyncConnection]:
    """A connection wrapped in an outer transaction rolled back after the test.

    This is the SQLAlchemy 2.0 async test pattern: the per-test session
    (:func:`db_session`) joins this outer transaction via a SAVEPOINT, so even
    code that calls ``commit()`` only releases the savepoint — the outer
    rollback here discards everything, isolating each test.
    """
    async with engine.connect() as conn:
        trans = await conn.begin()
        try:
            yield conn
        finally:
            await trans.rollback()


@pytest_asyncio.fixture(loop_scope="session")
async def db_session(
    db_connection: AsyncConnection,
) -> AsyncIterator[AsyncSession]:
    """A per-test :class:`AsyncSession` with commit-safe rollback isolation."""
    maker = async_sessionmaker(
        bind=db_connection,
        expire_on_commit=False,
        autoflush=False,
        join_transaction_mode="create_savepoint",
    )
    async with maker() as session:
        yield session


# ---------------------------------------------------------------------------
# API integration seam (consumed by P2 integration tests).
# ---------------------------------------------------------------------------


@pytest_asyncio.fixture(loop_scope="session")
async def app_client(db_session: AsyncSession) -> AsyncIterator[httpx.AsyncClient]:
    """Async HTTP client whose handlers share the per-test transactional session.

    This is the dependency-override seam that **P2 integration tests** consume:
    it builds the app via :func:`create_app`, overrides the
    :func:`app.core.db.get_db_session` dependency so API handlers run against the
    same savepoint-isolated :func:`db_session` as the test body (instead of the
    module-singleton sessionmaker — which would commit to a real connection and
    leak data across tests), and serves the app in-process over ASGI.

    No test consumes it yet — it is the documented seam for P2. The
    ``dependency_overrides`` map is cleared on teardown so the app instance is
    left clean.
    """
    app = create_app()

    async def _override_get_db_session() -> AsyncIterator[AsyncSession]:
        # Yield the test's transactional session; do NOT close it here — its
        # lifecycle (and rollback) is owned by the db_session/db_connection
        # fixtures.
        yield db_session

    app.dependency_overrides[get_db_session] = _override_get_db_session
    try:
        transport = ASGITransport(app=app)
        async with httpx.AsyncClient(transport=transport, base_url="http://test") as client:
            yield client
    finally:
        app.dependency_overrides.clear()
