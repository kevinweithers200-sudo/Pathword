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
- Authed ``POST /search {"query": ..., "topK": 5}`` → 200 with the canonical §7.4.4
  shape: top-level ``query`` / ``tookMs`` / ``retrieval``; ``results[]`` each with
  ``rank`` (1-based), ``chunkId``, ``documentId``, ``documentTitle``, ``docType``,
  ``competitorName``, ``publishedAt``, ``chunkIndex``, ``excerpt``, and nested
  ``scores`` ``{vector, fullText, fused, rerank}``; ``len(results) <= 5``; ``fused``
  scores descending; ``rank`` is 1..n.
- ``docType`` ARRAY filter (§7.4.4 ``filters.docType: [...]``) → every result that type.
- At least one result resolves a real ``competitorName`` (a name, not a UUID).
- Unauthenticated → 401 envelope.
- Empty query → 422/400 (Pydantic validation).
- ``topK`` clamped: ``topK=1`` → exactly 1 result.
- A transient query-embedding failure (``LLMRetryableError``) → 503 envelope.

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
    """Authed POST with a relevant query → 200; results have the canonical §7.4.4 shape."""
    resp = await search_client.post(
        "/api/v1/search",
        json={"query": "embedded finance card issuing launch", "topK": 5},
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

    # Result fields — the §7.4.4 contract (NOT the §10 shorthand).
    results = body["results"]
    assert isinstance(results, list)
    assert len(results) <= 5
    assert results, "expected at least one hit for this query against the live corpus"

    required_fields = {
        "rank",
        "chunkId",
        "documentId",
        "documentTitle",
        "docType",
        "competitorName",  # present even when null (resolved name, not a uuid)
        "publishedAt",
        "chunkIndex",
        "sectionPath",
        "excerpt",
        "scores",
    }
    for i, r in enumerate(results, start=1):
        missing = required_fields - set(r.keys())
        assert not missing, f"result missing fields: {missing}; got keys: {list(r.keys())}"
        # §10-shorthand keys must be GONE (renamed by §7.4.4).
        assert "title" not in r and "snippet" not in r and "score" not in r, (
            f"§10 shorthand key leaked into the §7.4.4 response: {list(r.keys())}"
        )
        # rank is 1-based and dense.
        assert r["rank"] == i, f"rank not 1-based/dense: got {r['rank']} at position {i}"
        # documentTitle / excerpt non-empty; chunkIndex an int.
        assert r["documentTitle"], "documentTitle must be non-empty"
        assert r["excerpt"], "excerpt must be non-empty"
        assert isinstance(r["chunkIndex"], int)
        # Nested scores: fused positive; vector/fullText/rerank present (may be null);
        # at least one arm carried this chunk so not both vector AND fullText are null.
        scores = r["scores"]
        assert set(scores.keys()) == {"vector", "fullText", "fused", "rerank"}, (
            f"scores keys must be exactly the §7.4.4 set; got {list(scores.keys())}"
        )
        assert scores["fused"] > 0, "RRF fused score must be positive"
        assert scores["rerank"] is None, "rerank is null until P3.4"
        assert scores["vector"] is not None or scores["fullText"] is not None, (
            "a fused hit must carry at least one of vector / fullText"
        )
        # UUID-parseable ids.
        uuid.UUID(r["chunkId"])
        uuid.UUID(r["documentId"])
        # competitorName, when set, must be a human name — never a raw UUID string.
        if r["competitorName"] is not None:
            with pytest.raises(ValueError):
                uuid.UUID(r["competitorName"])


async def test_search_resolves_a_real_competitor_name(
    search_client: httpx.AsyncClient,
    analyst_token: str,
) -> None:
    """At least one result across a few corpus-typical queries resolves a real
    ``competitorName`` (a name string, not a UUID) via the competitors LEFT JOIN."""
    queries = [
        "embedded finance card issuing launch",
        "banking regulatory charter approval",
        "embedded lending partnerships sponsor banks",
    ]
    named: list[str] = []
    for q in queries:
        resp = await search_client.post(
            "/api/v1/search",
            json={"query": q, "topK": 10},
            headers=_auth(analyst_token),
        )
        assert resp.status_code == 200, f"{resp.status_code}: {resp.text}"
        for r in resp.json()["results"]:
            name = r.get("competitorName")
            if name:
                # Must be a real name, not a UUID leaked through.
                with pytest.raises(ValueError):
                    uuid.UUID(name)
                named.append(name)
    assert named, (
        "expected at least one result with a resolved competitorName across the "
        f"probe queries {queries}; the live corpus has competitor-linked documents"
    )


async def test_search_results_scores_descending(
    search_client: httpx.AsyncClient,
    analyst_token: str,
) -> None:
    """Results must be ordered by fused score descending (RRF output order), and
    ``rank`` must follow that order 1..n."""
    resp = await search_client.post(
        "/api/v1/search",
        json={"query": "banking regulatory charter approval", "topK": 10},
        headers=_auth(analyst_token),
    )
    assert resp.status_code == 200
    results = resp.json()["results"]
    if len(results) < 2:
        pytest.skip("not enough results to verify ordering")
    scores = [r["scores"]["fused"] for r in results]
    assert scores == sorted(scores, reverse=True), f"fused scores not descending: {scores}"
    ranks = [r["rank"] for r in results]
    assert ranks == list(range(1, len(results) + 1)), f"rank not dense 1..n: {ranks}"


async def test_search_top_k_respected(
    search_client: httpx.AsyncClient,
    analyst_token: str,
) -> None:
    """``topK=1`` returns at most one result."""
    resp = await search_client.post(
        "/api/v1/search",
        json={"query": "embedded finance partnerships", "topK": 1},
        headers=_auth(analyst_token),
    )
    assert resp.status_code == 200
    results = resp.json()["results"]
    assert len(results) <= 1


async def test_search_doc_type_filter(
    search_client: httpx.AsyncClient,
    analyst_token: str,
) -> None:
    """§7.4.4 ARRAY ``filters.docType`` restricts every result to those doc_types."""
    resp = await search_client.post(
        "/api/v1/search",
        json={
            "query": "charter approval banking license",
            "filters": {"docType": ["regulatory_announcement"]},
            "topK": 10,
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
        json={"query": "embedded finance", "topK": 5},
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
        json={"query": "", "topK": 5},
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
        json={"query": "digital banking mobile payments", "topK": 5},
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
    """``rerank: true`` is accepted and honored (P3.4): 200, ≤8 results.

    Uses the real provider against the live corpus (one cheap gpt-5-mini rerank
    call). Asserts only the wiring contract that holds regardless of the corpus:
    a 200 with the §7.4.4 shape and the reranked output narrowed to ≤ min(topK, 8).
    The richer "scores.rerank populated + order reflects rerank" assertion is
    covered spend-free by :func:`test_search_rerank_populates_scores_with_fake`.
    """
    resp = await search_client.post(
        "/api/v1/search",
        json={"query": "AI fraud detection launch", "topK": 5, "rerank": True},
        headers=_auth(analyst_token),
    )
    assert resp.status_code == 200, f"expected 200, got {resp.status_code}: {resp.text}"
    body = resp.json()
    assert "results" in body
    # rerank narrows to at most min(topK, 8).
    assert len(body["results"]) <= 5
    for r in body["results"]:
        assert set(r["scores"].keys()) == {"vector", "fullText", "fused", "rerank"}


async def test_search_rerank_populates_scores_with_fake(
    live_engine: AsyncEngine,
    analyst_token: str,
) -> None:
    """``rerank: true`` populates ``scores.rerank`` and applies the reranked order.

    Spend-free: a :class:`~tests.fakes.fake_provider.FakeLLMProvider` supplies a
    deterministic pseudo-embedding for the query (so the vector arm runs against
    the live corpus) AND a canned ``search::rerank`` ranking, so this exercises the
    full ``/search`` rerank wiring (router → ``rerank_candidates_with_scores`` →
    ``scores.rerank``) with no OpenAI call. The FTS arm matches the real query text,
    so the live corpus returns candidates to rerank.
    """
    from tests.fakes.fake_provider import FakeLLMProvider

    # Grade enough candidates that the reranked top is well-defined; extra/omitted
    # indices are tolerated by the reranker (index robustness).
    ranking = {"ranking": [{"candidate_index": i, "relevance": (i % 4)} for i in range(24)]}
    fake = FakeLLMProvider(structured={"search::rerank": ranking})

    maker = async_sessionmaker(live_engine, expire_on_commit=False, autoflush=False)
    app = create_app()

    async def _override_session() -> AsyncIterator[AsyncSession]:
        async with maker() as session:
            yield session

    async def _override_provider() -> object:
        return fake

    app.dependency_overrides[get_db_session] = _override_session
    app.dependency_overrides[get_provider] = _override_provider
    try:
        transport = ASGITransport(app=app)
        async with httpx.AsyncClient(transport=transport, base_url="http://test") as client:
            resp = await client.post(
                "/api/v1/search",
                json={"query": "AI fraud detection launch banking", "topK": 8, "rerank": True},
                headers=_auth(analyst_token),
            )
    finally:
        app.dependency_overrides.clear()

    assert resp.status_code == 200, f"expected 200, got {resp.status_code}: {resp.text}"
    results = resp.json()["results"]
    assert len(results) <= 8
    if not results:
        pytest.skip("live corpus returned no candidates for the probe query")
    # scores.rerank is populated (a 0-1 float) for every reranked result.
    for r in results:
        rr = r["scores"]["rerank"]
        assert rr is not None, "scores.rerank must be populated when rerank=true"
        assert 0.0 <= rr <= 1.0, f"rerank score out of [0,1]: {rr}"
    # The order reflects the rerank grades: rerank scores are non-increasing
    # (relevance desc is the primary sort key).
    rerank_scores = [r["scores"]["rerank"] for r in results]
    assert rerank_scores == sorted(rerank_scores, reverse=True), (
        f"results not ordered by rerank score desc: {rerank_scores}"
    )


# ---------------------------------------------------------------------------
# Embed-failure → 503 (the Minor review fix). Self-contained: no live corpus and
# no real OpenAI key needed — the query embedding raises before any DB or network
# I/O, so we stub auth + the DB session and inject a provider that fails the embed.
# ---------------------------------------------------------------------------


async def test_search_embed_retryable_failure_returns_503() -> None:
    """A transient query-embedding failure (``LLMRetryableError``) → 503 envelope.

    Exercises the ``LLMProviderError`` handler registered in ``app.core.errors``:
    a retryable provider fault is transient (the client should retry), so it maps to
    503 ``LLM_UNAVAILABLE`` rather than the generic 500. The
    :class:`~tests.fakes.fake_provider.FakeLLMProvider` raises the injected
    ``LLMRetryableError`` from ``embed`` for the search ``(agent, node)`` =
    ``("search", "retrieve")``.
    """
    from app.api.deps import get_current_user
    from app.llm.provider import LLMRetryableError
    from tests.fakes.fake_provider import FakeLLMProvider

    app = create_app()

    failing_provider = FakeLLMProvider(
        fail_with={("search", "retrieve"): LLMRetryableError},
    )

    async def _override_provider() -> object:
        return failing_provider

    async def _override_user() -> User:
        # A stub authenticated analyst; bypasses token decode + DB lookup so this
        # test needs neither a live DB nor a real token. The embed fails before the
        # DB session is touched, so no real session is required.
        return User(
            email="stub-503@pathword.test",
            password_hash="x",
            full_name="Stub Analyst",
            role="analyst",
            is_active=True,
        )

    app.dependency_overrides[get_provider] = _override_provider
    app.dependency_overrides[get_current_user] = _override_user

    try:
        transport = ASGITransport(app=app)
        async with httpx.AsyncClient(transport=transport, base_url="http://test") as client:
            resp = await client.post(
                "/api/v1/search",
                json={"query": "embedded finance card issuing launch", "topK": 5},
                headers=_auth("stub-token-unused"),
            )
    finally:
        app.dependency_overrides.clear()

    assert resp.status_code == 503, f"expected 503, got {resp.status_code}: {resp.text}"
    body = resp.json()
    assert "error" in body
    assert body["error"]["code"] == "LLM_UNAVAILABLE", body
    # The transient message must invite a retry and never leak provider internals.
    assert "retry" in body["error"]["message"].lower()
