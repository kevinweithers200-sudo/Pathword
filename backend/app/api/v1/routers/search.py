"""Search router: ``POST /api/v1/search`` — hybrid retrieval endpoint (§7.4.4, P3.3).

Accepts a free-text ``query`` + optional array ``filters`` + ``topK``, runs the
hybrid pgvector + FTS + RRF retrieval engine, and returns the fused candidates as a
``SearchResponse`` in the canonical §7.4.4 shape (each result carries a 1-based
``rank``, a resolved ``competitorName``, a ``chunkIndex``, an ``excerpt``, and the
nested ``scores`` breakdown — NOT the §10 roadmap shorthand).

Auth: any authenticated role (analyst / pm / exec / admin) per §13.2; the
``CurrentUser`` dependency enforces auth but imposes no role restriction.

Provider wiring
---------------
The embedding call (one ``text-embedding-3-small`` call per search) needs an
:class:`~app.llm.provider.LLMProvider` wired to a
:class:`~app.llm.provider.SqlAlchemyLLMCallRecorder`
so the embedding round-trip is attributed in ``llm_calls``.  Rather than
creating a new provider per request, the provider is built in
:func:`app.main.lifespan` with a ``sessionmaker``-backed recorder and stored on
``app.state.provider``, then exposed via the ``get_provider`` FastAPI dependency
below — exactly the same pattern the worker uses (``ctx["provider"]`` from
``startup``).  Tests can override ``get_provider`` in the same way they override
``get_db_session``.

Excerpt truncation
------------------
:class:`~app.rag.retrieval.RetrievalCandidate` carries the full chunk text
(``text``) — truncation for the search results UI is this router's concern, not
retrieval's.  The §7.4.4 ``excerpt`` is the first ``_EXCERPT_CHARS`` characters with
a trailing ``…`` ellipsis when the text is longer.

Rerank flag
-----------
When ``rerank=true`` (and the ``RERANK_ENABLED`` feature flag is on, §6.3.3), the
fused top-24 candidates are passed through the gpt-5-mini listwise reranker
(:func:`app.rag.rerank.rerank_candidates_with_scores`) — one structured-output
call that grades each candidate 0–3 for relevance — and the results are returned
in the reranked order (relevance desc, RRF score as the tie-break), narrowed to at
most 8, with ``scores.rerank`` populated (the 0–1 normalized grade).  When
``rerank=false`` the fused RRF order is returned as-is and ``scores.rerank`` stays
``null``.  A rerank failure is non-fatal: the reranker falls back to the RRF cut
(see :func:`app.rag.rerank.rerank_candidates_with_scores`), so a rerank outage
never breaks search.
"""

from __future__ import annotations

import time
import uuid
from typing import Annotated

import structlog
from fastapi import APIRouter, Depends, Request

from app.api.deps import CurrentUser, DbSession
from app.core.errors import INTERNAL_ERROR, ApiError
from app.llm.provider import LLMCallContext, LLMProvider
from app.rag.rerank import RERANK_TOP_N, rerank_candidates_with_scores
from app.rag.retrieval import (
    FTS_K,
    FUSED_K,
    RRF_K,
    VECTOR_K,
    RetrievalCandidate,
    RetrievalFilters,
    embed_and_search,
)
from app.schemas.search import (
    RetrievalMeta,
    SearchRequest,
    SearchResponse,
    SearchResult,
    SearchScores,
)

router = APIRouter()
logger = structlog.get_logger(__name__)

# Excerpt length: first N chars of the chunk text shown in the search results UI
# (§7.4.4 ``excerpt``).
_EXCERPT_CHARS = 240


async def get_provider(request: Request) -> LLMProvider:
    """Return the app's LLM provider (``app.state.provider``).

    The provider is constructed in :func:`app.main.lifespan` with a
    sessionmaker-backed :class:`~app.llm.provider.SqlAlchemyLLMCallRecorder`
    and stored on ``app.state.provider``.  Raises 500 ``INTERNAL_ERROR`` if it
    is absent (misconfiguration — ``OPENAI_API_KEY`` unset or lifespan skipped).
    Tests override this dependency with a stub provider.
    """
    provider: LLMProvider | None = getattr(request.app.state, "provider", None)
    if provider is None:
        raise ApiError(
            INTERNAL_ERROR,
            "The LLM provider is not available.",
            status=500,
        )
    return provider


ProviderDep = Annotated[LLMProvider, Depends(get_provider)]


def _make_excerpt(text: str) -> str:
    """Truncate ``text`` to ``_EXCERPT_CHARS`` characters with an ellipsis (§7.4.4)."""
    if len(text) <= _EXCERPT_CHARS:
        return text
    return text[:_EXCERPT_CHARS] + "…"


def _candidate_to_result(
    candidate: RetrievalCandidate, *, rank: int, rerank: float | None = None
) -> SearchResult:
    """Map one :class:`~app.rag.retrieval.RetrievalCandidate` to a §7.4.4 ``SearchResult``.

    ``rank`` is the 1-based position of this candidate in the result order (the
    reranked order when ``rerank=true``, else the fused RRF order). The arm scores
    become the nested ``scores`` object (``vector`` = cosine similarity or ``None``
    for an FTS-only hit, ``fullText`` = ``ts_rank_cd`` or ``None`` for a
    vector-only hit, ``fused`` = the RRF score). ``rerank`` is the 0–1 normalized
    gpt-5-mini relevance grade (§6.3.3) when the candidate was reranked, else
    ``None`` (rerank disabled, not requested, or fell back to the RRF cut).
    """
    return SearchResult(
        rank=rank,
        chunk_id=candidate.chunk_id,
        document_id=candidate.document_id,
        document_title=candidate.title,
        doc_type=candidate.doc_type,
        competitor_name=candidate.competitor_name,
        published_at=candidate.published_at,
        chunk_index=candidate.chunk_index,
        section_path=candidate.section_path or None,
        excerpt=_make_excerpt(candidate.text),
        scores=SearchScores(
            vector=candidate.vector_score,
            full_text=candidate.fts_rank_score,
            fused=candidate.rrf_score,
            rerank=rerank,
        ),
        url=candidate.url,
    )


def _build_filters(req: SearchRequest) -> RetrievalFilters | None:
    """Convert the array ``SearchFilters`` from the request to ``RetrievalFilters``.

    §7.4.4's filter keys are already array-shaped (``docType[]``, ``competitorIds[]``,
    ``topicIds[]``) and :class:`RetrievalFilters` is too (``doc_types`` /
    ``competitor_ids`` / ``topic_ids`` tuples + scalar dates), so each present list is
    passed straight through as a ``tuple`` — **no** singular→1-tuple adaptation.

    A missing key (``None``) disables that filter. An explicit *empty* list is also
    treated as "no filter" (``None``) rather than bound as ``= ANY('{}')``, which would
    match nothing and starve both arms. Returns ``None`` when every filter is absent.
    """
    if req.filters is None:
        return None
    f = req.filters
    # Empty list -> None (disable), else tuple(...) passed straight through.
    doc_types = tuple(f.doc_type) if f.doc_type else None
    competitor_ids = tuple(f.competitor_ids) if f.competitor_ids else None
    topic_ids = tuple(f.topic_ids) if f.topic_ids else None
    # If all filters are absent, return None (no filter) for clarity.
    all_none = (
        doc_types is None
        and competitor_ids is None
        and topic_ids is None
        and f.date_from is None
        and f.date_to is None
    )
    if all_none:
        return None
    return RetrievalFilters(
        doc_types=doc_types,
        competitor_ids=competitor_ids,
        topic_ids=topic_ids,
        date_from=f.date_from,
        date_to=f.date_to,
    )


@router.post(
    "",
    response_model=SearchResponse,
    summary="Hybrid search over the document corpus (§7.4.4)",
)
async def search(
    body: SearchRequest,
    session: DbSession,
    provider: ProviderDep,
    _user: CurrentUser,
) -> SearchResponse:
    """Hybrid pgvector + FTS + RRF search over the processed document corpus.

    Auth: any authenticated role (analyst / pm / exec / admin) — the
    ``CurrentUser`` dependency enforces authentication; no role restriction is
    applied (§13.2 search is allowed for all roles).

    The handler:
    1. Builds ``RetrievalFilters`` from the array ``filters`` in the request
       (§7.4.4 filter keys are already array-shaped — passed straight through).
    2. Calls :func:`~app.rag.retrieval.embed_and_search` — one OpenAI embedding
       call + one hybrid SQL query (vector arm + FTS arm + RRF fusion).
    3. Truncates each candidate's text to ``_EXCERPT_CHARS`` chars for the excerpt.
    4. Returns at most ``body.top_k`` results, fused-score descending, each with a
       1-based ``rank`` and the nested ``scores`` breakdown.

    When ``rerank=True`` the fused top-24 are passed through the gpt-5-mini
    listwise reranker (one structured-output call) and returned in reranked order
    (≤8 results), each with ``scores.rerank`` populated; ``rerank=False`` returns
    the fused RRF order with ``scores.rerank`` ``null``.  A rerank failure falls
    back to the RRF cut (non-fatal — §6.3.3).

    A transient embedding failure (:class:`~app.llm.provider.LLMRetryableError`)
    surfaces as a 503 envelope and a terminal one as 502/500 — see the
    ``LLMProviderError`` handler registered in :mod:`app.core.errors`.

    ``took_ms`` measures the full handler wall-clock time (embedding + SQL +
    optional rerank + serialization) via ``time.perf_counter``.
    """
    started = time.perf_counter()

    # Build a fresh trace id for this search request so the embedding (and, when
    # requested, the rerank) llm_calls rows are attributed to this invocation and
    # join on the same trace_id. The embedding call uses node='retrieve'.
    trace_id = str(uuid.uuid4())
    ctx = LLMCallContext(trace_id=trace_id, agent="search", node="retrieve")

    filters = _build_filters(body)

    candidates = await embed_and_search(
        provider,
        session,
        query_text=body.query,
        ctx=ctx,
        filters=filters,
        vector_k=VECTOR_K,
        fts_k=FTS_K,
        fused_k=FUSED_K,
    )

    if body.rerank:
        # Rerank the fused top-24 (the 24-in/8-out contract): narrow to at most
        # min(topK, 8). The rerank call is its own llm_calls row (node='rerank',
        # same trace_id). A rerank failure degrades to the RRF cut inside the
        # reranker, so this never breaks search.
        rerank_ctx = LLMCallContext(trace_id=trace_id, agent="search", node="rerank")
        reranked = await rerank_candidates_with_scores(
            provider,
            candidates,
            query=body.query,
            ctx=rerank_ctx,
            top_n=min(body.top_k, RERANK_TOP_N),
        )
        results = [
            _candidate_to_result(item.candidate, rank=i, rerank=item.relevance)
            for i, item in enumerate(reranked, start=1)
        ]
    else:
        # No rerank: slice to the requested topK (candidates are already
        # RRF-score-descending from the SQL; body.top_k is validated [1, FUSED_K]
        # by the schema). scores.rerank stays null.
        top = candidates[: body.top_k]
        results = [_candidate_to_result(c, rank=i) for i, c in enumerate(top, start=1)]

    took_ms = int((time.perf_counter() - started) * 1000)

    await logger.ainfo(
        "search.completed",
        query_len=len(body.query),
        n_results=len(results),
        took_ms=took_ms,
        has_filters=filters is not None,
        rerank_requested=body.rerank,
    )

    return SearchResponse(
        query=body.query,
        results=results,
        took_ms=took_ms,
        retrieval=RetrievalMeta(
            vector_candidates=VECTOR_K,
            full_text_candidates=FTS_K,
            fusion="rrf",
            rrf_k=RRF_K,
        ),
    )


__all__: list[str] = ["router", "get_provider"]
