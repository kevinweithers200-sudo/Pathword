"""Search request/response schemas for ``POST /api/v1/search`` (§7.4.4, P3.3).

All schemas inherit :class:`ApiModel` for camelCase wire serialization.

Request hierarchy
-----------------
``SearchRequest``
  ``query``   — the free-text question (1–500 chars; §NFR-2 query-length guard).
  ``filters`` — optional ``SearchFilters`` with singular filter values that the
                router converts to the array shapes expected by
                :class:`~app.rag.retrieval.RetrievalFilters`.
  ``limit``   — how many fused results to return (default 24; clamped to [1, 24]).
  ``rerank``  — flag accepted for forward-compat with P3.4; no-op in P3.3.

Response hierarchy
------------------
``SearchResponse``
  ``query``     — echoed from the request.
  ``results``   — list of ``SearchResult`` items, score descending.
  ``took_ms``   — wall-clock milliseconds for the whole handler.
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
_DEFAULT_LIMIT = 24
_MAX_LIMIT = 24


class SearchFilters(ApiModel):
    """Singular filter values from the ``POST /api/v1/search`` request body.

    These are the *single-value* filters the Search API accepts (the UI passes
    one ``docType``, one ``competitorId``, etc.). The router converts each to a
    1-tuple for :class:`~app.rag.retrieval.RetrievalFilters`'s array fields
    (``doc_types=(docType,)`` when present, else ``None``).

    Using singular names here (``docType`` not ``docTypes``) matches §7.4.4's
    request shape exactly.
    """

    doc_type: str | None = Field(default=None, alias="docType")
    competitor_id: uuid.UUID | None = Field(default=None, alias="competitorId")
    topic_id: uuid.UUID | None = Field(default=None, alias="topicId")
    date_from: datetime | None = Field(default=None, alias="dateFrom")
    date_to: datetime | None = Field(default=None, alias="dateTo")


class SearchRequest(ApiModel):
    """``POST /api/v1/search`` request body (§7.4.4).

    ``query`` must be between 1 and 500 characters (the empty-query case is
    rejected at the schema level with a 422; the router enforces no further
    trimming). ``limit`` defaults to ``FUSED_K=24`` and is clamped to [1, 24]
    rather than rejected — the frontend should never need to send >24.

    ``rerank`` is accepted for forward-compat with P3.4 (the gpt-5-mini reranker
    step). P3.3 accepts the flag and records it but does NOT rerank — the fused
    RRF results are returned as-is. P3.4 will honor the flag.
    """

    query: Annotated[str, Field(min_length=1, max_length=_MAX_QUERY_LEN)]
    filters: SearchFilters | None = None
    limit: Annotated[int, Field(ge=1, le=_MAX_LIMIT)] = _DEFAULT_LIMIT
    # TODO(P3.4): when rerank=True, pass candidates through the gpt-5-mini
    # reranker and surface scores.rerank in each SearchResult.
    rerank: bool = False


class SearchResult(ApiModel):
    """One retrieval hit in the ``POST /api/v1/search`` response (§7.4.4).

    Field mapping from :class:`~app.rag.retrieval.RetrievalCandidate`:

    ``chunk_id``    ← ``candidate.chunk_id``
    ``document_id`` ← ``candidate.document_id``
    ``title``       ← ``candidate.title``
    ``snippet``     ← ``candidate.text[:240]`` + ellipsis (router truncates)
    ``score``       ← ``candidate.rrf_score``
    ``doc_type``    ← ``candidate.doc_type``
    ``published_at``← ``candidate.published_at``
    ``section_path``← ``candidate.section_path`` (optional display field)
    ``url``         ← ``candidate.url`` (optional; may be None)
    ``competitor_id``← ``candidate.competitor_id`` (optional)
    """

    chunk_id: uuid.UUID
    document_id: uuid.UUID
    title: str
    snippet: str
    score: float
    doc_type: str
    published_at: datetime
    section_path: str | None = None
    url: str | None = None
    competitor_id: uuid.UUID | None = None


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
