"""Integration tests for hybrid retrieval against the LIVE ``pathword`` corpus (P3.2).

Unlike the unit tests (RRF math + SQL composition, fully offline), these run the real
:func:`app.rag.retrieval.hybrid_search` SQL against the dockerized **application**
database ``pathword`` (150 docs / 311 chunks with REAL embeddings + tsvectors), read
only — they never write and never touch ``pathword_test``. The query embedding is a
single real ``text-embedding-3-small`` call per test (pre-authorized, fractions of a
cent); everything else is Postgres.

The two complementary arms are proven independently against KNOWN corpus anchors
(chosen by inspecting the live data — see each test's docstring):

- **keyword-only** — query the coined product name ``"NimbusPilot"``, which the corpus
  inspection showed appears in *exactly one* document
  ("Stripe Ships NimbusPilot, a Partnerships Toolkit"). The FTS arm carries that exact
  token; we assert its chunk surfaces in the fused top-10.
- **paraphrase-only** — query
  ``"central bank regulator greenlights deposit-taking license expansion"``, which
  ``websearch_to_tsquery`` matches in ZERO documents (no shared lexical tokens with the
  corpus's regulator-approval language). Any hit is therefore *purely* vector-carried;
  we assert a ``regulatory_announcement`` charter-approval document surfaces in the
  fused top-10.
- **filtered** — a single-value ``doc_types=('regulatory_announcement',)`` filter; we
  assert every fused result is that doc_type (the pre-filter is applied inside
  ``filtered_docs``, so both arms rank only within the slice).
- **multi-value filtered** — a two-value ``doc_types=('regulatory_announcement',
  'earnings_call')`` filter (the §6.3.4 array shape); we assert every fused result is
  one of those two types, proving the ``= ANY(...)`` array guard ORs the values.

All marked ``@pytest.mark.integration`` (needs the live ``pathword`` DB + a real
embedding call). They skip cleanly if the DB is unreachable or no API key is set.
"""

from __future__ import annotations

import uuid
from collections.abc import AsyncIterator

import pytest
import pytest_asyncio
from sqlalchemy import text
from sqlalchemy.exc import OperationalError
from sqlalchemy.ext.asyncio import (
    AsyncEngine,
    AsyncSession,
    async_sessionmaker,
    create_async_engine,
)

from app.core.config import get_settings
from app.llm.provider import LLMCallContext, LLMProvider, NullLLMCallRecorder
from app.rag.retrieval import RetrievalFilters, embed_and_search, hybrid_search

pytestmark = pytest.mark.integration

# Corpus anchors discovered by inspecting the live ``pathword`` data (documented in
# the module docstring). Pinned here so the assertions read clearly.
KEYWORD_QUERY = "NimbusPilot"
KEYWORD_DOC_TITLE = "Stripe Ships NimbusPilot, a Partnerships Toolkit"

PARAPHRASE_QUERY = "central bank regulator greenlights deposit-taking license expansion"
REGULATORY_DOC_TYPE = "regulatory_announcement"
EARNINGS_DOC_TYPE = "earnings_call"

# A real LLM call context — these embedding calls are attributed to the search path.
_CTX = LLMCallContext(trace_id=str(uuid.uuid4()), agent="search", node="retrieve")


# ---------------------------------------------------------------------------
# Live-corpus fixtures (read-only; the APPLICATION db, not pathword_test).
# ---------------------------------------------------------------------------


@pytest_asyncio.fixture(scope="module", loop_scope="session")
async def live_engine() -> AsyncIterator[AsyncEngine]:
    """Async engine bound to the live ``pathword`` database (``DATABASE_URL``).

    Skips the whole module if no ``DATABASE_URL`` is configured. Connectivity
    failures surface as a skip in :func:`live_session` so a missing stack does not
    fail the suite.
    """
    url = get_settings().database_url
    if not url:
        pytest.skip("DATABASE_URL not configured; live corpus unavailable")
    eng = create_async_engine(url, pool_pre_ping=True)
    try:
        yield eng
    finally:
        await eng.dispose()


@pytest_asyncio.fixture(loop_scope="session")
async def live_session(live_engine: AsyncEngine) -> AsyncIterator[AsyncSession]:
    """A read-only session on the live corpus.

    Verifies the corpus has embedded chunks (and the DB is reachable) up front;
    skips if not, so these tests are a no-op on a machine without the running stack
    or a seeded corpus.
    """
    maker = async_sessionmaker(live_engine, expire_on_commit=False, autoflush=False)
    async with maker() as session:
        try:
            n = (
                await session.execute(
                    text("SELECT count(*) FROM document_chunks WHERE embedding IS NOT NULL")
                )
            ).scalar_one()
        except OperationalError as exc:  # pragma: no cover - infra-dependent
            pytest.skip(f"live pathword DB unreachable: {exc}")
        if not n:
            pytest.skip("live pathword corpus has no embedded chunks; ingest first")
        yield session


@pytest.fixture(scope="module")
def real_provider() -> LLMProvider:
    """The real OpenAI provider for the query embedding.

    Skips the module if no API key is configured (the embedding call would fail).
    Uses a :class:`NullLLMCallRecorder` — these tests assert on retrieval, not on
    ``llm_calls`` rows, and must not write to the live DB.
    """
    if not get_settings().openai_api_key:
        pytest.skip("OPENAI_API_KEY not set; cannot embed the query")
    # Imported lazily so the module imports with no OpenAI SDK present.
    from app.llm.openai_provider import OpenAIProvider

    return OpenAIProvider(recorder=NullLLMCallRecorder())


async def _embed_query(provider: LLMProvider, query: str) -> list[float]:
    """One real embedding call for ``query`` (attributed to the search path)."""
    vectors = await provider.embed(texts=[query], ctx=_CTX)
    return vectors[0]


# ---------------------------------------------------------------------------
# keyword-only: the FTS arm carries a distinctive exact term.
# ---------------------------------------------------------------------------


async def test_keyword_only_match_surfaces_via_fts_arm(
    live_session: AsyncSession, real_provider: LLMProvider
) -> None:
    """A distinctive product name surfaces in the fused top-10 — the FTS arm carries
    it (the coined token ``NimbusPilot`` appears in exactly one corpus document)."""
    embedding = await _embed_query(real_provider, KEYWORD_QUERY)
    results = await hybrid_search(
        live_session,
        query_text=KEYWORD_QUERY,
        query_embedding=embedding,
        filters=RetrievalFilters(),
    )

    assert results, "hybrid_search returned no candidates for the keyword query"
    top10 = results[:10]
    titles = [c.title for c in top10]
    assert KEYWORD_DOC_TITLE in titles, f"{KEYWORD_DOC_TITLE!r} not in fused top-10: {titles}"

    # The FTS arm is the one carrying it: the matching chunk(s) have an fts_rank.
    matched = [c for c in top10 if c.title == KEYWORD_DOC_TITLE]
    assert any(c.fts_rank is not None for c in matched), (
        "expected the NimbusPilot chunk to be carried by the FTS arm (fts_rank set)"
    )
    # Sanity on the surfaced scoring fields used downstream by /search.
    for c in matched:
        assert c.rrf_score > 0
        assert c.chunk_id is not None
        assert c.text


# ---------------------------------------------------------------------------
# paraphrase-only: the vector arm carries a semantic match with no shared tokens.
# ---------------------------------------------------------------------------


async def test_paraphrase_only_match_surfaces_via_vector_arm(
    live_session: AsyncSession, real_provider: LLMProvider
) -> None:
    """A paraphrase with NO lexical overlap still surfaces the right concept — the
    vector arm carries it. ``websearch_to_tsquery`` matches the paraphrase against
    zero documents, so any hit is purely semantic."""
    # Precondition: the paraphrase genuinely has an EMPTY FTS arm on this corpus.
    fts_hits = (
        await live_session.execute(
            text(
                "SELECT count(*) FROM document_chunks "
                "WHERE tsv @@ websearch_to_tsquery('english', :q)"
            ),
            {"q": PARAPHRASE_QUERY},
        )
    ).scalar_one()
    assert fts_hits == 0, (
        f"paraphrase query unexpectedly FTS-matches {fts_hits} chunks; "
        "it is no longer a pure paraphrase-only probe"
    )

    embedding = await _embed_query(real_provider, PARAPHRASE_QUERY)
    results = await hybrid_search(
        live_session,
        query_text=PARAPHRASE_QUERY,
        query_embedding=embedding,
        filters=RetrievalFilters(),
    )

    assert results, "hybrid_search returned no candidates for the paraphrase query"
    top10 = results[:10]
    # A regulator charter-approval document (the semantic target) is present.
    reg_hits = [c for c in top10 if c.doc_type == REGULATORY_DOC_TYPE]
    assert reg_hits, (
        "expected a regulatory_announcement charter-approval doc in the fused "
        f"top-10; got doc_types: {[c.doc_type for c in top10]}"
    )
    # And it is the vector arm carrying these (FTS arm is empty for this query).
    assert all(c.fts_rank is None for c in top10), (
        "FTS arm should contribute nothing for a zero-match paraphrase query"
    )
    assert all(c.vector_rank is not None for c in top10), (
        "every fused hit must come from the vector arm for a paraphrase-only query"
    )
    # The vector arm exposes distance/similarity for the refusal policy (§6.5.3).
    assert all(c.distance is not None for c in reg_hits)
    assert all(c.vector_score is not None and c.vector_score <= 1.0 for c in reg_hits)


# ---------------------------------------------------------------------------
# filtered: the metadata pre-filter constrains BOTH arms.
# ---------------------------------------------------------------------------


async def test_doc_type_filter_constrains_all_results(
    live_session: AsyncSession, real_provider: LLMProvider
) -> None:
    """A single-value ``doc_types`` filter forces EVERY fused result to that doc_type
    (pre-filter in ``filtered_docs`` applies to both arms). This is also the shape
    P3.3's /search produces when it wraps a singular ``docType`` in a 1-tuple."""
    # A query that would otherwise pull product_launch / press_release docs; the
    # filter must override that and return only regulatory announcements.
    query = "expanded banking charter approval and deposit products"
    embedding = await _embed_query(real_provider, query)
    results = await hybrid_search(
        live_session,
        query_text=query,
        query_embedding=embedding,
        filters=RetrievalFilters(doc_types=(REGULATORY_DOC_TYPE,)),
    )

    assert results, "filtered hybrid_search returned no candidates"
    assert all(c.doc_type == REGULATORY_DOC_TYPE for c in results), (
        f"filter leaked other doc_types: {sorted({c.doc_type for c in results})}"
    )


async def test_multi_value_doc_types_filter_ors_the_values(
    live_session: AsyncSession, real_provider: LLMProvider
) -> None:
    """A multi-value ``doc_types`` filter (the §6.3.4 array shape) admits EVERY listed
    type and nothing else — proving the ``= ANY(...)`` array guard ORs the values.

    Both ``regulatory_announcement`` and ``earnings_call`` exist in the live corpus;
    a query slanted toward regulatory/earnings language should surface a mix, and
    every fused result must be one of the two requested types.
    """
    query = "expanded banking charter approval, deposit products, quarterly revenue guidance"
    embedding = await _embed_query(real_provider, query)
    allowed = (REGULATORY_DOC_TYPE, EARNINGS_DOC_TYPE)
    results = await hybrid_search(
        live_session,
        query_text=query,
        query_embedding=embedding,
        filters=RetrievalFilters(doc_types=allowed),
    )

    assert results, "multi-value filtered hybrid_search returned no candidates"
    leaked = sorted({c.doc_type for c in results} - set(allowed))
    assert not leaked, f"ANY() doc_types filter leaked disallowed types: {leaked}"


async def test_unmatchable_filter_returns_empty(
    live_session: AsyncSession, real_provider: LLMProvider
) -> None:
    """A filter that matches no document yields zero candidates (the pre-filter
    starves both arms) — proves filters are real pre-filters, not post-filters."""
    embedding = await _embed_query(real_provider, KEYWORD_QUERY)
    results = await hybrid_search(
        live_session,
        query_text=KEYWORD_QUERY,
        query_embedding=embedding,
        # A random competitor_id present in no document (single-element array).
        filters=RetrievalFilters(competitor_ids=(uuid.uuid4(),)),
    )
    assert results == []


# ---------------------------------------------------------------------------
# embed_and_search seam: the convenience wrapper embeds + searches end to end.
# ---------------------------------------------------------------------------


async def test_embed_and_search_end_to_end(
    live_session: AsyncSession, real_provider: LLMProvider
) -> None:
    """``embed_and_search`` embeds the query via the provider then runs the hybrid
    SQL — the single seam /search and the research_agent call."""
    results = await embed_and_search(
        real_provider,
        live_session,
        query_text=KEYWORD_QUERY,
        ctx=_CTX,
        filters=RetrievalFilters(),
    )
    assert results
    assert KEYWORD_DOC_TITLE in [c.title for c in results[:10]]
