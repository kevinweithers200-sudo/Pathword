"""Hybrid retrieval: pgvector + Postgres FTS fused with Reciprocal Rank Fusion.

This module is the retrieval engine behind ``POST /api/v1/search`` (P3.3) and the
``research_agent`` ``retrieve`` node (P3.6). It mirrors the canonical hybrid SQL in
Section 5 (Database Design) §5.5 and the retrieval configuration owned by Section 6
(RAG Architecture) §6.3:

- **Vector arm** — top :data:`VECTOR_K` chunks by cosine distance
  ``embedding <=> :qvec`` over an HNSW index (§5.4 ``ix_document_chunks_embedding``).
- **FTS arm** — top :data:`FTS_K` chunks by ``ts_rank_cd(tsv, websearch_to_tsquery)``
  over a GIN index (§5.4 ``ix_document_chunks_tsv``), gated by ``tsv @@ query``.
- **Fusion** — Reciprocal Rank Fusion with ``k = 60``:
  ``rrf_score(c) = Σ_arms 1 / (60 + rank_arm(c))``, truncated to the fused top
  :data:`FUSED_K`. RRF consumes only *ranks* (not the incomparable cosine /
  ``ts_rank_cd`` scales), so it needs no per-corpus calibration (§6.3.1 decision).

Structured metadata filters (multi-value ``doc_types``, ``competitor_ids``,
``topic_ids`` matched with ``= ANY(...)``, plus the scalar ``published_at`` range)
are **pre-filters** applied inside the shared ``filtered_docs`` CTE — both arms rank
only within the filtered slice, so a narrow filter never starves the candidate pool
(§6.3.1). Every piece of user input — including the query text, which flows
through ``websearch_to_tsquery(:qtext)`` — is bound as a parameter and never
string-interpolated; the query vector is bound and cast to ``vector(1536)``.

``hybrid_search`` is deliberately **embedding-agnostic**: it takes a pre-computed
query vector so it is unit-testable with no provider and no OpenAI spend.
:func:`embed_and_search` is the convenience seam that embeds the query through the
:class:`~app.llm.provider.LLMProvider` (``ModelRole.EMBEDDING``) under an
:class:`~app.llm.provider.LLMCallContext` and then calls ``hybrid_search``.

``hnsw.ef_search`` is raised to :data:`EF_SEARCH` via ``SET LOCAL`` at the start of the
retrieval transaction for recall headroom over the per-arm LIMIT (§6.3 ef_search
tuning). This module imports no model-name literal and no vendor SDK.
"""

from __future__ import annotations

import uuid
from dataclasses import dataclass
from datetime import datetime
from typing import TYPE_CHECKING, Any

from sqlalchemy import text

from app.llm.models import EMBEDDING_DIMENSIONS, ModelRole

if TYPE_CHECKING:
    from sqlalchemy.ext.asyncio import AsyncSession

    from app.llm.provider import LLMCallContext, LLMProvider

# ---------------------------------------------------------------------------
# Retrieval parameters — Section 6 (RAG Architecture) §6.3 is the single owner;
# any change lands there first. Mirrored here and in the §5.5 canonical SQL.
# ---------------------------------------------------------------------------

#: Per-arm candidate budget for the vector arm (§6.3.2).
VECTOR_K = 24
#: Per-arm candidate budget for the FTS arm (§6.3.2).
FTS_K = 24
#: Fused candidate budget handed downstream (reranker input / RRF cut) (§6.3.2).
FUSED_K = 24
#: Reciprocal Rank Fusion constant (§6.3.1 — the literature default).
RRF_K = 60
#: ``hnsw.ef_search`` for the retrieval transaction — comfortably above the per-arm
#: LIMIT of 24 for recall headroom (§6.3 ef_search tuning).
EF_SEARCH = 80


# ---------------------------------------------------------------------------
# Filters and results.
# ---------------------------------------------------------------------------


@dataclass(frozen=True, slots=True)
class RetrievalFilters:
    """Structured metadata pre-filters pushed into BOTH retrieval arms (§6.3.1).

    The multi-value fields (``doc_types``, ``competitor_ids``, ``topic_ids``) are the
    **canonical internal contract** consumed by the ``research_agent``: §6.3.4's
    ``rewrite_query`` node emits ``docTypes[]``, ``competitorNames[]`` (resolved to
    competitor ids) and ``topics[]`` (resolved to topic ids) as *arrays*, and the
    ``ResearchState.filters`` annotation is literally
    ``{doc_types, competitor_ids, topics, date_from, date_to}``. P3.3's canonical
    ``POST /api/v1/search`` (§7.4.4) request filters are array-shaped to match —
    ``docType[]``, ``competitorIds[]``, ``topicIds[]`` with scalar ``from``/``to``
    dates — so the router passes the request arrays straight through as tuples with
    NO singular→1-tuple adaptation; the array shape is the one true internal contract
    end to end.

    They are :class:`tuple` (not ``list``) so instances stay hashable under
    ``frozen=True``. The SQL matches each with ``d.<col> = ANY(...)``, so a single
    element behaves like the old scalar equality and multiple elements OR together.

    Every field is optional; ``None`` disables that filter (the SQL guards each with
    ``:param IS NULL OR ...``). Pass ``None`` — *not* an empty tuple — to disable a
    multi-value filter; an empty tuple ``()`` matches nothing via ``= ANY('{}')`` and
    would starve both arms. ``date_from``/``date_to`` stay singular (§6.3.4 emits
    them as scalars) and form a half-open ``[date_from, date_to)`` window on
    ``documents.published_at`` (mirrors §5.5: ``>= date_from`` and ``< date_to``).
    """

    doc_types: tuple[str, ...] | None = None
    competitor_ids: tuple[uuid.UUID, ...] | None = None
    topic_ids: tuple[uuid.UUID, ...] | None = None
    date_from: datetime | None = None
    date_to: datetime | None = None


@dataclass(frozen=True, slots=True)
class RetrievalCandidate:
    """One fused retrieval hit with the display fields and per-arm scores.

    Carries enough for ``/search`` to render snippets + scores and for the
    downstream rerank / citation steps: the chunk identity and text, the parent
    document's display fields, and the full scoring breakdown (each arm's rank and
    raw score plus the fused ``rrf_score``). ``vector_rank`` / ``fts_rank`` are
    ``None`` when the chunk did not appear in that arm (RRF then contributes only
    the other arm's term); ``distance`` and ``fts_rank_score`` are the raw
    arm-native scores (cosine distance, ``ts_rank_cd``) surfaced for the refusal
    policy (§6.5.3) and debugging.
    """

    chunk_id: uuid.UUID
    document_id: uuid.UUID
    #: The FULL chunk text (``document_chunks.text``), untruncated. Snippet
    #: truncation / highlight windowing for the search results UI is the /search
    #: router's concern (P3.3), not retrieval's — this field always carries the
    #: complete chunk so the rerank and citation steps see the whole passage.
    text: str
    #: 0-based position of this chunk within its parent document
    #: (``document_chunks.chunk_index``); surfaced as §7.4.4 ``chunkIndex``.
    chunk_index: int
    section_path: str
    doc_type: str
    title: str
    url: str | None
    published_at: datetime
    competitor_id: uuid.UUID | None
    #: The parent document's competitor display name (``competitors.name`` via a
    #: LEFT JOIN on ``documents.competitor_id``); ``None`` when the document has
    #: no associated competitor. Surfaced as §7.4.4 ``competitorName`` so /search
    #: never leaks a raw competitor UUID.
    competitor_name: str | None
    rrf_score: float
    vector_rank: int | None
    fts_rank: int | None
    distance: float | None
    fts_rank_score: float | None

    @property
    def vector_score(self) -> float | None:
        """Cosine *similarity* (``1 - distance``); ``None`` if not a vector hit.

        ``distance`` is the raw cosine distance the vector arm orders by; callers
        that prefer a higher-is-better similarity (e.g. snippet badges, the refusal
        policy threshold in §6.5.3) read this. With pgvector cosine distance in
        ``[0, 2]`` the similarity lands in ``[-1, 1]`` (1.0 = identical direction).

        **None hazard:** an FTS-only hit (``distance is None`` — the chunk surfaced
        only via the keyword arm) yields ``None`` here, and a whole result set can be
        all-``None`` for a keyword-heavy query. Callers thresholding for the §6.5.3
        refusal policy (e.g. "best vector cosine similarity < 0.30") MUST therefore
        go through :func:`max_vector_score`, never a bare
        ``max(c.vector_score for c in results)`` (which raises on a ``None`` or an
        empty set).
        """
        if self.distance is None:
            return None
        return 1.0 - self.distance


def max_vector_score(results: list[RetrievalCandidate]) -> float:
    """Best vector cosine similarity across ``results``, ``None``-safe (§6.5.3).

    The refusal-confidence accessor for the §6.5.3 policy ("best vector cosine
    similarity < 0.30 …"): returns the maximum :attr:`RetrievalCandidate.vector_score`
    over the candidates that actually came from the vector arm, ignoring FTS-only
    hits whose ``vector_score`` is ``None``. Returns ``0.0`` when no candidate has a
    vector score (an all-FTS result set) and ``0.0`` for an empty list — so a plain
    ``max_vector_score(results) < 0.30`` threshold is always safe and a keyword-only
    or empty result set reads as zero vector confidence rather than crashing.
    """
    return max((c.vector_score for c in results if c.vector_score is not None), default=0.0)


# ---------------------------------------------------------------------------
# Pure RRF helper — mirrors the SQL fusion exactly (unit-tested without a DB).
# ---------------------------------------------------------------------------


def rrf_fuse(
    vector_ranked: list[uuid.UUID],
    fts_ranked: list[uuid.UUID],
    *,
    k: int = RRF_K,
) -> list[tuple[uuid.UUID, float]]:
    """Fuse two ranked id lists with Reciprocal Rank Fusion (k=60 default).

    ``vector_ranked`` / ``fts_ranked`` are ids in rank order (best first); ranks
    are 1-based. The fused score for an id is ``Σ_arms 1 / (k + rank_arm(id))``,
    summing only the arms the id appears in — exactly the SQL's
    ``COALESCE(1.0/(60+vrank),0) + COALESCE(1.0/(60+frank),0)``. The result is
    sorted by score descending, ties broken by ``chunk_id`` (its bytes) so the
    ordering is deterministic — matching the SQL's ``ORDER BY rrf_score DESC, id``.

    This is the reference implementation the integration SQL is validated against;
    keep the two in lockstep. Each input list MUST already be de-duplicated (a chunk
    id appears at most once per arm — which the SQL guarantees, since each arm's
    ``row_number()`` ranks distinct ``document_chunks.id`` rows). A repeated id within
    one arm would silently sum multiple ``1/(k+rank)`` terms and inflate that chunk's
    score, so this is asserted rather than tolerated.
    """
    assert len(set(vector_ranked)) == len(vector_ranked), (
        "rrf_fuse: vector_ranked has duplicate ids; rank lists must be de-duplicated"
    )
    assert len(set(fts_ranked)) == len(fts_ranked), (
        "rrf_fuse: fts_ranked has duplicate ids; rank lists must be de-duplicated"
    )
    scores: dict[uuid.UUID, float] = {}
    for rank, chunk_id in enumerate(vector_ranked, start=1):
        scores[chunk_id] = scores.get(chunk_id, 0.0) + 1.0 / (k + rank)
    for rank, chunk_id in enumerate(fts_ranked, start=1):
        scores[chunk_id] = scores.get(chunk_id, 0.0) + 1.0 / (k + rank)
    # Deterministic order: score desc, then chunk_id asc as the tie-break.
    return sorted(scores.items(), key=lambda item: (-item[1], item[0].bytes))


# ---------------------------------------------------------------------------
# SQL — the §5.5 canonical hybrid statement.
#
# ``filtered_docs`` resolves to document IDs only (status='processed', latest
# versions via the supersedes anti-join, plus the metadata pre-filters). Keeping
# it ID-only lets each arm scan ``document_chunks`` *directly* so the planner can
# use the GIN index (``ix_document_chunks_tsv``) for the FTS arm and the HNSW index
# (``ix_document_chunks_embedding``) for the vector arm once the corpus is large
# enough for the index scan to win on cost. Both arms join ``filtered_docs`` to
# apply the identical pre-filter, fuse via FULL OUTER JOIN with RRF (k=60), and the
# outer SELECT joins back to ``documents`` for the display fields plus a LEFT JOIN
# to ``competitors`` to resolve the §7.4.4 ``competitorName`` (NULL when the document
# has no competitor) and reads ``document_chunks.chunk_index`` for ``chunkIndex``.
# ---------------------------------------------------------------------------

_HYBRID_SQL = text(
    """
WITH filtered_docs AS (
    SELECT d.id
    FROM documents d
    WHERE d.status = 'processed'
      -- latest versions only; superseded rows are kept solely for citation
      -- resolution (Section 13. Security, §13.5 / §6.3.1).
      AND NOT EXISTS (
          SELECT 1 FROM documents s WHERE s.supersedes_document_id = d.id
      )
      -- Multi-value filters: ANY() over a bound array (one element == old scalar
      -- equality, many == OR). The IS NULL guard is itself CAST so asyncpg can infer
      -- the array param type (an uncast "param IS NULL" raises AmbiguousParameterError);
      -- a None bind makes the cast NULL, disabling the filter.
      AND (CAST(:doc_types AS doc_type[]) IS NULL
           OR d.doc_type = ANY(CAST(:doc_types AS doc_type[])))
      AND (CAST(:competitor_ids AS uuid[]) IS NULL
           OR d.competitor_id = ANY(CAST(:competitor_ids AS uuid[])))
      AND (CAST(:date_from AS timestamptz) IS NULL
           OR d.published_at >= CAST(:date_from AS timestamptz))
      AND (CAST(:date_to AS timestamptz) IS NULL
           OR d.published_at < CAST(:date_to AS timestamptz))
      AND (CAST(:topic_ids AS uuid[]) IS NULL OR EXISTS (
            SELECT 1 FROM document_topics dt
            WHERE dt.document_id = d.id AND dt.topic_id = ANY(CAST(:topic_ids AS uuid[]))))
),
vector_hits AS (
    SELECT dc.id,
           row_number() OVER (ORDER BY dc.embedding <=> CAST(:qvec AS vector(1536))) AS rnk,
           (dc.embedding <=> CAST(:qvec AS vector(1536))) AS distance
    FROM document_chunks dc
    JOIN filtered_docs fd ON fd.id = dc.document_id
    WHERE dc.embedding IS NOT NULL
    ORDER BY dc.embedding <=> CAST(:qvec AS vector(1536))
    LIMIT :vector_k
),
fts_hits AS (
    SELECT dc.id,
           row_number() OVER (
               ORDER BY ts_rank_cd(dc.tsv, websearch_to_tsquery('english', :qtext)) DESC
           ) AS rnk,
           ts_rank_cd(dc.tsv, websearch_to_tsquery('english', :qtext)) AS fts_rank_score
    FROM document_chunks dc
    JOIN filtered_docs fd ON fd.id = dc.document_id
    WHERE dc.tsv @@ websearch_to_tsquery('english', :qtext)
    ORDER BY ts_rank_cd(dc.tsv, websearch_to_tsquery('english', :qtext)) DESC
    LIMIT :fts_k
),
fused AS (
    SELECT COALESCE(v.id, f.id) AS chunk_id,
           v.rnk AS vector_rank,
           f.rnk AS fts_rank,
           v.distance AS distance,
           f.fts_rank_score AS fts_rank_score,
           COALESCE(1.0 / (:rrf_k + v.rnk), 0)
             + COALESCE(1.0 / (:rrf_k + f.rnk), 0) AS rrf_score
    FROM vector_hits v
    FULL OUTER JOIN fts_hits f USING (id)
)
SELECT fu.chunk_id,
       dc.document_id,
       dc.text,
       dc.chunk_index,
       dc.section_path,
       d.doc_type,
       d.title,
       d.url,
       d.published_at,
       d.competitor_id,
       c.name AS competitor_name,
       fu.rrf_score,
       fu.vector_rank,
       fu.fts_rank,
       fu.distance,
       fu.fts_rank_score
FROM fused fu
JOIN document_chunks dc ON dc.id = fu.chunk_id
JOIN documents d ON d.id = dc.document_id
-- LEFT JOIN so a document with no competitor still returns (competitor_name NULL);
-- §7.4.4 surfaces the resolved name as ``competitorName`` rather than the raw uuid.
LEFT JOIN competitors c ON c.id = d.competitor_id
ORDER BY fu.rrf_score DESC, fu.chunk_id
LIMIT :fused_k
"""
)


def _qvec_literal(query_embedding: list[float]) -> str:
    """Render a query embedding as a pgvector text literal (``[f1,f2,...]``).

    pgvector accepts a bracketed comma-separated string cast to ``vector``. We
    bind this string and cast it in SQL (``CAST(:qvec AS vector(1536))``), keeping
    the vector a *bound parameter* — never interpolated into the SQL.
    """
    if len(query_embedding) != EMBEDDING_DIMENSIONS:
        raise ValueError(
            f"query_embedding has {len(query_embedding)} dims, expected {EMBEDDING_DIMENSIONS}"
        )
    return "[" + ",".join(repr(float(x)) for x in query_embedding) + "]"


async def hybrid_search(
    session: AsyncSession,
    *,
    query_text: str,
    query_embedding: list[float],
    filters: RetrievalFilters | None = None,
    vector_k: int = VECTOR_K,
    fts_k: int = FTS_K,
    fused_k: int = FUSED_K,
) -> list[RetrievalCandidate]:
    """Run the §5.5 hybrid retrieval SQL and return the fused candidates.

    Executes ONE SQL statement: a vector arm (top ``vector_k`` by cosine distance)
    and an FTS arm (top ``fts_k`` by ``ts_rank_cd`` over ``websearch_to_tsquery``),
    both pre-filtered by ``filters`` + ``status='processed'`` + the latest-version
    anti-join, fused with Reciprocal Rank Fusion (k=60) and truncated to ``fused_k``.

    ``query_embedding`` must be a :data:`~app.llm.models.EMBEDDING_DIMENSIONS`-dim
    vector (the query's embedding); it is bound and cast to ``vector(1536)``.
    ``query_text`` is bound and only ever reaches the DB through
    ``websearch_to_tsquery(:qtext)`` — never string-interpolated. ``filters`` of
    ``None`` means no metadata pre-filter.

    Raises ``hnsw.ef_search`` to :data:`EF_SEARCH` for the duration of the call via
    ``SET LOCAL`` (effective only inside a transaction). The caller owns the
    transaction boundary; for a read-only search no commit is needed.
    """
    filters = filters or RetrievalFilters()

    # ef_search must be raised inside the same transaction as the query (SET LOCAL
    # is transaction-scoped). Open one if the session is not already in a txn.
    if not session.in_transaction():
        async with session.begin():
            return await _run_hybrid(
                session,
                query_text=query_text,
                query_embedding=query_embedding,
                filters=filters,
                vector_k=vector_k,
                fts_k=fts_k,
                fused_k=fused_k,
            )
    return await _run_hybrid(
        session,
        query_text=query_text,
        query_embedding=query_embedding,
        filters=filters,
        vector_k=vector_k,
        fts_k=fts_k,
        fused_k=fused_k,
    )


async def _run_hybrid(
    session: AsyncSession,
    *,
    query_text: str,
    query_embedding: list[float],
    filters: RetrievalFilters,
    vector_k: int,
    fts_k: int,
    fused_k: int,
) -> list[RetrievalCandidate]:
    """Set ``ef_search`` and execute the hybrid SQL (assumes an open transaction)."""
    # Transaction-local recall knob (§6.3). The value is a module constant coerced
    # with int() (never user input), and SET does not accept a bind parameter, so
    # interpolating the validated integer here is safe.
    await session.execute(text(f"SET LOCAL hnsw.ef_search = {int(EF_SEARCH)}"))

    params: dict[str, Any] = {
        "qvec": _qvec_literal(query_embedding),
        "qtext": query_text,
        # Multi-value filters bind as Python lists so the driver renders a Postgres
        # array literal for the ``= ANY(CAST(:x AS <type>[]))`` guard; ``None`` keeps
        # the ``:x IS NULL`` short-circuit that disables the filter entirely.
        "doc_types": None if filters.doc_types is None else list(filters.doc_types),
        "competitor_ids": (
            None if filters.competitor_ids is None else list(filters.competitor_ids)
        ),
        "topic_ids": None if filters.topic_ids is None else list(filters.topic_ids),
        "date_from": filters.date_from,
        "date_to": filters.date_to,
        "vector_k": int(vector_k),
        "fts_k": int(fts_k),
        "fused_k": int(fused_k),
        "rrf_k": RRF_K,
    }
    result = await session.execute(_HYBRID_SQL, params)
    rows = result.mappings().all()
    return [
        RetrievalCandidate(
            chunk_id=row["chunk_id"],
            document_id=row["document_id"],
            text=row["text"],
            chunk_index=row["chunk_index"],
            section_path=row["section_path"],
            doc_type=row["doc_type"],
            title=row["title"],
            url=row["url"],
            published_at=row["published_at"],
            competitor_id=row["competitor_id"],
            competitor_name=row["competitor_name"],
            rrf_score=float(row["rrf_score"]),
            vector_rank=row["vector_rank"],
            fts_rank=row["fts_rank"],
            distance=None if row["distance"] is None else float(row["distance"]),
            fts_rank_score=(
                None if row["fts_rank_score"] is None else float(row["fts_rank_score"])
            ),
        )
        for row in rows
    ]


async def embed_and_search(
    provider: LLMProvider,
    session: AsyncSession,
    *,
    query_text: str,
    ctx: LLMCallContext,
    filters: RetrievalFilters | None = None,
    vector_k: int = VECTOR_K,
    fts_k: int = FTS_K,
    fused_k: int = FUSED_K,
) -> list[RetrievalCandidate]:
    """Embed ``query_text`` then run :func:`hybrid_search` (the /search + agent seam).

    Embeds the query via ``provider.embed`` (``ModelRole.EMBEDDING``) under ``ctx``
    — the caller supplies an :class:`~app.llm.provider.LLMCallContext` with
    ``agent`` (``'search'`` or ``'research_agent'``) and ``node='retrieve'`` so the
    embedding call is attributed in ``llm_calls`` — and hands the resulting vector
    to :func:`hybrid_search`. Kept thin and separate so ``hybrid_search`` stays
    provider-agnostic and unit-testable without any LLM.
    """
    vectors = await provider.embed(texts=[query_text], ctx=ctx, role=ModelRole.EMBEDDING)
    return await hybrid_search(
        session,
        query_text=query_text,
        query_embedding=vectors[0],
        filters=filters,
        vector_k=vector_k,
        fts_k=fts_k,
        fused_k=fused_k,
    )


__all__ = [
    "VECTOR_K",
    "FTS_K",
    "FUSED_K",
    "RRF_K",
    "EF_SEARCH",
    "RetrievalFilters",
    "RetrievalCandidate",
    "max_vector_score",
    "rrf_fuse",
    "hybrid_search",
    "embed_and_search",
]
