"""Search request/response schemas for ``POST /api/v1/search`` (§7.4.4, P3.3).

All schemas inherit :class:`ApiModel` for camelCase wire serialization.

This module is the **canonical §7.4.4 API contract** — the frontend (P5)
generates its TypeScript types from the OpenAPI schema these models produce, so
the field names/shapes here are letter-for-letter §7.4.4 (NOT the §10 roadmap
shorthand, which is a non-canonical summary that §7.4.4 supersedes).

Request hierarchy
-----------------
``SearchRequest``
  ``query``   — the free-text question (1–500 chars; §NFR-2 query-length guard).
  ``filters`` — optional ``SearchFilters`` whose multi-value keys are *arrays*
                (``docType[]``, ``competitorIds[]``, ``topicIds[]``) with scalar
                ``from``/``to`` dates — matching :class:`RetrievalFilters`'s shape
                exactly, so the router passes them straight through (no adaptation).
  ``top_k``   — how many fused results to return (``topK`` on the wire; default 24;
                clamped to [1, 24]). When ``rerank=true`` the reranked output is
                additionally capped at 8 (the §6.3.2 generation budget).
  ``rerank``  — when true, the gpt-5-mini listwise reranker (§6.3.3) re-scores the
                fused top-24 and returns the reranked top-≤8 with ``scores.rerank``
                populated; default false returns the fused RRF order.

Response hierarchy
------------------
``SearchResponse``
  ``query``     — echoed from the request.
  ``results``   — list of ``SearchResult`` items, fused-score descending.
  ``took_ms``   — wall-clock milliseconds for the whole handler (``tookMs``).
  ``retrieval`` — ``RetrievalMeta`` metadata block (§7.4.4 shape).
"""

from __future__ import annotations

import uuid
from datetime import datetime
from typing import Annotated

from pydantic import Field

from app.schemas.common import ApiModel

# Maximum query length (NFR-2: prevent abuse / overlong embedding calls).
_MAX_QUERY_LEN = 500

# Fused-result default and ceiling (mirrors FUSED_K = 24 from §6.3.2).
_DEFAULT_TOP_K = 24
_MAX_TOP_K = 24


class SearchFilters(ApiModel):
    """Array-shaped metadata filters from the ``POST /api/v1/search`` request (§7.4.4).

    §7.4.4 specifies the filter object with *array* multi-value keys and scalar
    dates::

        "filters": {
          "docType": ["press_release", "news_article"],
          "competitorIds": ["7c9e..."],
          "topicIds": ["3d6f..."],
          "from": "2026-01-01T00:00:00Z",
          "to":   "2026-06-10T00:00:00Z"
        }

    These map 1:1 onto :class:`~app.rag.retrieval.RetrievalFilters` (which is itself
    array-shaped: ``doc_types`` / ``competitor_ids`` / ``topic_ids`` tuples + scalar
    ``date_from`` / ``date_to``), so the router converts each list to a tuple and
    passes it straight through — **no** singular→1-tuple adaptation. ``None`` (key
    omitted) disables that filter; an explicit empty list is treated as "no filter"
    by the router (it never binds ``= ANY('{}')``, which would starve both arms).

    Wire (camelCase) ↔ python (snake_case): ``docType`` ↔ ``doc_type``,
    ``competitorIds`` ↔ ``competitor_ids``, ``topicIds`` ↔ ``topic_ids``,
    ``from`` ↔ ``date_from`` (``from`` is a Python keyword, so the field is named
    ``date_from`` with an explicit ``alias="from"``), ``to`` ↔ ``date_to``.
    """

    doc_type: list[str] | None = None
    competitor_ids: list[uuid.UUID] | None = None
    topic_ids: list[uuid.UUID] | None = None
    # ``from`` is a reserved Python keyword; bind the §7.4.4 ``from``/``to`` wire keys
    # explicitly. (``to`` is not reserved, but we alias it too for symmetry/clarity.)
    date_from: datetime | None = Field(default=None, alias="from")
    date_to: datetime | None = Field(default=None, alias="to")


class SearchRequest(ApiModel):
    """``POST /api/v1/search`` request body (§7.4.4).

    ``query`` must be between 1 and 500 characters (the empty-query case is
    rejected at the schema level with a 422; the router enforces no further
    trimming). ``topK`` defaults to ``FUSED_K=24`` and is clamped to [1, 24]
    rather than rejected — the frontend should never need to send >24.

    ``rerank`` toggles the gpt-5-mini listwise reranker (§6.3.3, P3.4). When true
    (and the ``RERANK_ENABLED`` flag is on), the fused top-24 candidates are
    re-scored for relevance and the response carries the reranked top-≤8 with
    ``scores.rerank`` populated; when false (default) the fused RRF order is
    returned as-is and ``scores.rerank`` stays ``null``. A rerank failure falls
    back to the RRF cut, so the flag never makes a request fail.
    """

    query: Annotated[str, Field(min_length=1, max_length=_MAX_QUERY_LEN)]
    filters: SearchFilters | None = None
    top_k: Annotated[int, Field(ge=1, le=_MAX_TOP_K)] = _DEFAULT_TOP_K
    rerank: bool = False


class SearchScores(ApiModel):
    """Per-arm + fused (+ rerank) scoring breakdown for one hit (§7.4.4 ``scores``).

    Field mapping from :class:`~app.rag.retrieval.RetrievalCandidate`:

    ``vector``    ← ``candidate.vector_score`` (cosine similarity ``1 - distance``;
                    ``None`` for an FTS-only hit that never entered the vector arm).
    ``full_text`` ← ``candidate.fts_rank_score`` (``ts_rank_cd``; ``None`` for a
                    vector-only hit).
    ``fused``     ← ``candidate.rrf_score`` (raw RRF score, ``Σ 1/(60+rank)``).
    ``rerank``    ← the 0–1 normalized gpt-5-mini relevance grade (§6.3.3) when the
                    result was reranked (``rerank=true``); ``None`` otherwise
                    (rerank not requested / disabled / fell back to the RRF cut).
    """

    vector: float | None = None
    full_text: float | None = None
    fused: float
    rerank: float | None = None


class SearchResult(ApiModel):
    """One retrieval hit in the ``POST /api/v1/search`` response (§7.4.4).

    Field mapping from :class:`~app.rag.retrieval.RetrievalCandidate` (the router
    builds these):

    ``rank``            ← 1-based position in the fused-ordered results.
    ``chunk_id``        ← ``candidate.chunk_id``
    ``document_id``     ← ``candidate.document_id``
    ``document_title``  ← ``candidate.title`` (``documentTitle`` on the wire)
    ``doc_type``        ← ``candidate.doc_type``
    ``competitor_name`` ← ``candidate.competitor_name`` (resolved name, NOT a uuid;
                          ``None`` when the document has no competitor)
    ``published_at``    ← ``candidate.published_at``
    ``chunk_index``     ← ``candidate.chunk_index``
    ``section_path``    ← ``candidate.section_path`` (``None`` when empty)
    ``excerpt``         ← ``candidate.text[:240]`` + ellipsis (router truncates)
    ``scores``          ← :class:`SearchScores` built from the candidate's arm scores
    ``url``             ← ``candidate.url`` (optional; may be ``None``)
    """

    rank: int
    chunk_id: uuid.UUID
    document_id: uuid.UUID
    document_title: str
    doc_type: str
    competitor_name: str | None = None
    published_at: datetime
    chunk_index: int
    section_path: str | None = None
    excerpt: str
    scores: SearchScores
    url: str | None = None


class RetrievalMeta(ApiModel):
    """Retrieval metadata block in the ``POST /api/v1/search`` response (§7.4.4).

    These are the static retrieval-config values, not per-query measurements.
    ``vector_candidates`` / ``full_text_candidates`` mirror the per-arm budgets
    (``VECTOR_K`` / ``FTS_K``); ``fusion`` and ``rrf_k`` document the algorithm.
    """

    vector_candidates: int
    full_text_candidates: int
    fusion: str
    rrf_k: int


class SearchResponse(ApiModel):
    """``POST /api/v1/search`` 200 response body (§7.4.4).

    ``query`` is echoed for the client's convenience (avoids a round-trip to
    remember which query produced these results). ``took_ms`` is the handler
    wall-clock time in milliseconds (measured with ``time.perf_counter``).
    """

    query: str
    results: list[SearchResult]
    took_ms: int
    retrieval: RetrievalMeta
