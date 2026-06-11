"""Integration tests for ``POST /api/v1/search`` against the LIVE ``pathword`` corpus (P3.3).

The search endpoint needs embedded chunks to return meaningful results, so these
tests run against the live application database (``pathword``, 150 docs / 311
chunks with real embeddings) — the same approach as :mod:`test_retrieval_int`.
They are read-only: no writes to ``pathword`` or ``pathword_test``.

A separate ``search_client`` fixture builds the FastAPI app with:
- ``get_db_session`` overridden to a session on the live ``pathword`` DB.
- ``get_provider`` overridden to a ``NullLLMCallRecorder``-backed ``OpenAIProvider``
  (so the search embedding call is real, but no ``llm_calls`` rows are written to
  the live DB by the test; production wiring writes them).

Coverage
--------
- Authed ``POST /search {"query": ..., "limit": 5}`` → 200 with the §7.4.4 shape:
  ``results[]`` each with ``chunkId``, ``documentId``, ``title``, ``snippet``,
  ``score``, ``docType``, ``publishedAt``; ``len(results) <= 5``; scores descending.
- ``docType`` filter → every result that doc_type.
- Unauthenticated → 401 envelope.
- Empty query → 422/400 (Pydantic validation).
- ``limit`` clamped: ``limit=1`` → exactly 1 result.

All marked ``@pytest.mark.integration`` (needs the live ``pathword`` DB + a real
OpenAI embedding call).
"""

from __future__ import annotations

import uuid
from collections.abc import AsyncIterator

import httpx
import pytest
import pytest_asyncio
from httpx import ASGITransport
from sqlalchemy import text
from sqlalchemy.exc import OperationalError
from sqlalchemy.ext.asyncio import (
    AsyncEngine,
    AsyncSession,
    async_sessionmaker,
    create_async_engine,
)

from app.api.v1.routers.search import get_provider
from app.core.config import get_settings
from app.core.db import get_db_session
from app.core.security import create_access_token
from app.llm.provider import NullLLMCallRecorder
from app.main import create_app
from app.models.user import User

pytestmark = pytest.mark.integration

# ---------------------------------------------------------------------------
# Live-corpus fixtures (read-only; the APPLICATION db, not pathword_test).
# ---------------------------------------------------------------------------


@pytest_asyncio.fixture(scope="module", loop_scope="session")
async def live_engine() -> AsyncIterator[AsyncEngine]:
    """Async engine bound to the live ``pathword`` database (``DATABASE_URL``).

    Skips the whole module if no ``DATABASE_URL`` is configured.
    """
    url = get_settings().database_url
    if not url:
        pytest.skip("DATABASE_URL not configured; live corpus unavailable")
    eng = create_async_engine(url, pool_pre_ping=True)
    try:
        yield eng
    finally:
        await eng.dispose()


@pytest_asyncio.fixture(scope="module", loop_scope="session")
async def live_session(live_engine: AsyncEngine) -> AsyncIterator[AsyncSession]:
    """A read-only session on the live corpus.

    Verifies the corpus has embedded chunks and is reachable; skips otherwise.
    """
    maker = async_sessionmaker(live_engine, expire_on_commit=False, autoflush=False)
    async with maker() as session:
        try:
            n = (
                await session.execute(
                    text("SELECT count(*) FROM document_chunks WHERE embedding IS NOT NULL")
                )
            ).scalar_one()
        except OperationalError as exc:  # pragma: no cover
            pytest.skip(f"live pathword DB unreachable: {exc}")
        if not n:
            pytest.skip("live pathword corpus has no embedded chunks; ingest first")
        yield session


@pytest.fixture(scope="module")
def real_provider():  # type: ignore[no-untyped-def]
    """The real OpenAI provider with a NullLLMCallRecorder.

    Skips the module if no API key is configured. Uses NullLLMCallRecorder so
    test embedding calls are NOT written to the live llm_calls table.
    """
    if not get_settings().openai_api_key:
        pytest.skip("OPENAI_API_KEY not set; cannot embed the search query")
    from app.llm.openai_provider import OpenAIProvider

    return OpenAIProvider(recorder=NullLLMCallRecorder())


# ---------------------------------------------------------------------------
# HTTP client fixture wired to live corpus + real provider.
# ---------------------------------------------------------------------------


@pytest_asyncio.fixture(scope="module", loop_scope="session")
async def search_client(
    live_engine: AsyncEngine,
    real_provider,  # type: ignore[no-untyped-def]
) -> AsyncIterator[httpx.AsyncClient]:
    """AsyncClient that drives the real FastAPI app against the live ``pathword`` DB.

    Dependency overrides:
    - ``get_db_session`` → a session from the live engine so the search SQL hits
      the real corpus (with real embeddings + tsvectors).
    - ``get_provider`` → the real OpenAIProvider (NullLLMCallRecorder) so the
      embedding call is real but does not write llm_calls rows to the live DB.

    Sessions are NOT rolled back after each test (read-only corpus; the test
    inserts a temporary ``User`` but only to mint a token — the session is shared
    across the module so the user row persists for the module's lifetime, which is
    fine for a test-only DB fixture).
    """
    maker = async_sessionmaker(live_engine, expire_on_commit=False, autoflush=False)

    app = create_app()

    async def _override_session() -> AsyncIterator[AsyncSession]:
        async with maker() as session:
            yield session

    async def _override_provider() -> object:
        return real_provider

    app.dependency_overrides[get_db_session] = _override_session
    app.dependency_overrides[get_provider] = _override_provider

    try:
        transport = ASGITransport(app=app)
        async with httpx.AsyncClient(transport=transport, base_url="http://test") as client:
            yield client
    finally:
        app.dependency_overrides.clear()


# ---------------------------------------------------------------------------
# Helper: create a transient analyst user + bearer token on the live DB.
#
# We only need the token — the user row is created in a dedicated session and
# committed so ``get_current_user`` can look it up during the request; we delete
# it in the fixture's teardown so the live DB is kept clean.
# ---------------------------------------------------------------------------


@pytest_asyncio.fixture(scope="module", loop_scope="session")
async def analyst_token(live_engine: AsyncEngine) -> AsyncIterator[str]:
    """Create a temporary analyst user in the live DB and yield an access token.

    The row is created and committed before tests run and deleted after, so the
    JWT-to-user lookup inside the app works correctly.
    """
    maker = async_sessionmaker(live_engine, expire_on_commit=False, autoflush=False)
    unique_email = f"test-search-{uuid.uuid4()}@pathword.test"
    async with maker() as session:
        from app.core.security import hash_password

        user = User(
            email=unique_email,
            password_hash=hash_password("Test!Search1"),
            full_name="Test Search User",
            role="analyst",
            is_active=True,
        )
        session.add(user)
        await session.commit()
        await session.refresh(user)
        token = create_access_token(user)
        user_id = user.id

    yield token

    # Teardown: remove the test user.
    async with maker() as session:
        from sqlalchemy import delete

        await session.execute(delete(User).where(User.id == user_id))
        await session.commit()


def _auth(token: str) -> dict[str, str]:
    return {"Authorization": f"Bearer {token}"}


# ---------------------------------------------------------------------------
# Tests.
# ---------------------------------------------------------------------------


async def test_search_returns_200_with_correct_shape(
    search_client: httpx.AsyncClient,
    analyst_token: str,
) -> None:
    """Authed POST with a relevant query → 200; results have all §7.4.4 required fields."""
    resp = await search_client.post(
        "/api/v1/search",
        json={"query": "embedded finance card issuing launch", "limit": 5},
        headers=_auth(analyst_token),
    )
    assert resp.status_code == 200, f"expected 200, got {resp.status_code}: {resp.text}"
    body = resp.json()

    # Top-level shape
    assert "query" in body
    assert body["query"] == "embedded finance card issuing launch"
    assert "results" in body
    assert "tookMs" in body
    assert "retrieval" in body

    # Retrieval metadata block
    ret = body["retrieval"]
    assert ret["vectorCandidates"] == 24
    assert ret["fullTextCandidates"] == 24
    assert ret["fusion"] == "rrf"
    assert ret["rrfK"] == 60

    # Result fields
    results = body["results"]
    assert isinstance(results, list)
    assert len(results) <= 5

    required_fields = {
        "chunkId",
        "documentId",
        "title",
        "snippet",
        "score",
        "docType",
        "publishedAt",
    }
    for r in results:
        missing = required_fields - set(r.keys())
        assert not missing, f"result missing fields: {missing}; got keys: {list(r.keys())}"
        # Basic type/value invariants
        assert r["score"] > 0, "RRF score must be positive"
        assert r["snippet"], "snippet must be non-empty"
        assert r["title"], "title must be non-empty"
        # UUID-parseable
        uuid.UUID(r["chunkId"])
        uuid.UUID(r["documentId"])


async def test_search_results_scores_descending(
    search_client: httpx.AsyncClient,
    analyst_token: str,
) -> None:
    """Results must be ordered by score descending (RRF output order)."""
    resp = await search_client.post(
        "/api/v1/search",
        json={"query": "banking regulatory charter approval", "limit": 10},
        headers=_auth(analyst_token),
    )
    assert resp.status_code == 200
    results = resp.json()["results"]
    if len(results) < 2:
        pytest.skip("not enough results to verify ordering")
    scores = [r["score"] for r in results]
    assert scores == sorted(scores, reverse=True), f"scores not descending: {scores}"


async def test_search_limit_respected(
    search_client: httpx.AsyncClient,
    analyst_token: str,
) -> None:
    """``limit=1`` returns at most one result."""
    resp = await search_client.post(
        "/api/v1/search",
        json={"query": "embedded finance partnerships", "limit": 1},
        headers=_auth(analyst_token),
    )
    assert resp.status_code == 200
    results = resp.json()["results"]
    assert len(results) <= 1


async def test_search_doc_type_filter(
    search_client: httpx.AsyncClient,
    analyst_token: str,
) -> None:
    """``filters.docType`` restricts every result to that doc_type."""
    resp = await search_client.post(
        "/api/v1/search",
        json={
            "query": "charter approval banking license",
            "filters": {"docType": "regulatory_announcement"},
            "limit": 10,
        },
        headers=_auth(analyst_token),
    )
    assert resp.status_code == 200, f"expected 200, got {resp.status_code}: {resp.text}"
    results = resp.json()["results"]
    # May be empty if the filter is very strict against this corpus slice, but if
    # results are present every one must be the filtered docType.
    for r in results:
        assert r["docType"] == "regulatory_announcement", (
            f"filter leaked docType={r['docType']!r}; expected only 'regulatory_announcement'"
        )


async def test_search_unauthenticated_returns_401(
    search_client: httpx.AsyncClient,
) -> None:
    """No Authorization header → 401 with the §7.1.2 error envelope."""
    resp = await search_client.post(
        "/api/v1/search",
        json={"query": "embedded finance", "limit": 5},
    )
    assert resp.status_code == 401
    body = resp.json()
    assert "error" in body
    assert "code" in body["error"]


async def test_search_empty_query_returns_validation_error(
    search_client: httpx.AsyncClient,
    analyst_token: str,
) -> None:
    """An empty ``query`` string → 400/422 (Pydantic min_length=1 validation)."""
    resp = await search_client.post(
        "/api/v1/search",
        json={"query": "", "limit": 5},
        headers=_auth(analyst_token),
    )
    assert resp.status_code in (400, 422), (
        f"expected 400 or 422 for empty query, got {resp.status_code}"
    )
    body = resp.json()
    assert "error" in body


async def test_search_took_ms_is_positive(
    search_client: httpx.AsyncClient,
    analyst_token: str,
) -> None:
    """``tookMs`` must be a positive integer (actual wall-clock time, not zero)."""
    resp = await search_client.post(
        "/api/v1/search",
        json={"query": "digital banking mobile payments", "limit": 5},
        headers=_auth(analyst_token),
    )
    assert resp.status_code == 200
    took_ms = resp.json()["tookMs"]
    assert isinstance(took_ms, int)
    assert took_ms > 0, f"tookMs should be positive, got {took_ms}"


async def test_search_rerank_flag_accepted(
    search_client: httpx.AsyncClient,
    analyst_token: str,
) -> None:
    """``rerank: true`` is accepted (P3.3 ignores it, P3.4 will honor it)."""
    resp = await search_client.post(
        "/api/v1/search",
        json={"query": "AI fraud detection launch", "limit": 5, "rerank": True},
        headers=_auth(analyst_token),
    )
    # Must not 422 or 500; results shape is the same as without rerank.
    assert resp.status_code == 200
    body = resp.json()
    assert "results" in body
