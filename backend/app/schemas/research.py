"""Structured-output schemas for the ``research_agent`` chat graph (§4.2, §6.5).

These Pydantic v2 models are the strict ``json_schema`` contracts on the two
*structured* nodes of the conversational RAG graph (the generation node streams
plain text + a QUOTES trailer instead, parsed mechanically — see
:mod:`app.agents.research_agent`):

- :class:`QueryRewrite` — the ``rewrite_query`` node output (§6.3.4): a standalone
  search query (pronouns/ellipsis resolved from conversation history) plus the
  extracted structured filters (``docTypes`` / ``competitorNames`` / ``topics`` /
  ``dateFrom`` / ``dateTo``). The agent post-resolves ``competitorNames`` →
  competitor ids (case-insensitive vs the ``competitors`` table) and ``topics`` →
  topic ids against the fixed taxonomy, dropping unmatched values from the filters
  (but keeping them in the query text) — exactly the §6.3.4 rule.
- :class:`CitationVerdict` / :class:`CitationVerificationResult` — the
  ``verify_citations`` node output (§6.5.2): a per-citation entailment verdict
  ``{marker, supported, reason}`` judged strictly against the cited chunk text.
  One unsupported verdict drives the single bounded repair edge.

Design discipline mirrors :mod:`app.schemas.extraction`: every model is **flat**
with **closed enums** (``Literal``) and ``extra="forbid"`` so OpenAI strict mode
accepts the schema and the fixtures stay exact-typed. The closed vocabularies
(the 5 doc types, the 10 topics) are restated here AND in the prompts so the model
and the validator agree.

This module imports neither the OpenAI SDK nor any model-name literal — it is a
pure schema module, so the §3.7 model-literal lint stays confined to
``app/llm/models.py``.
"""

from __future__ import annotations

from typing import Literal

from pydantic import BaseModel, ConfigDict, Field

# ---------------------------------------------------------------------------
# Closed vocabularies (restated from the DB enums + the §4.1 / §6.3.4 taxonomy).
# Kept as module-level Literal aliases so the rewrite prompt can import the exact
# allowed values and restate them inline (mirrors §4.9 block 3 for ingestion).
# ---------------------------------------------------------------------------

#: The five ``documents.doc_type`` values (``app.models.base.doc_type_enum``), the
#: closed set §6.3.4's ``docTypes[]`` filter may name.
ResearchDocType = Literal[
    "press_release",
    "news_article",
    "regulatory_announcement",
    "earnings_call",
    "product_launch",
]

#: The closed 10-topic taxonomy by display name (mirrors
#: ``app.schemas.extraction.TopicName`` / migration 0004 ``topics``). The
#: ``rewrite_query`` node validates each emitted topic against this set and
#: discards any name not in it (§6.3.4).
ResearchTopicName = Literal[
    "AI",
    "Lending",
    "Payments",
    "Embedded Finance",
    "Partnerships",
    "Regulation",
    "Fraud Detection",
    "Digital Banking",
    "Crypto",
    "BaaS",
]


class _StrictModel(BaseModel):
    """Strict base: ``additionalProperties: false`` for OpenAI strict mode.

    Mirrors the ingestion / rerank ``_StrictModel`` — strict ``json_schema``
    forbids extra keys, and forbidding them at the pydantic layer too makes a
    drifting model / fixture fail loudly rather than silently.
    """

    model_config = ConfigDict(extra="forbid")


# ---------------------------------------------------------------------------
# rewrite_query — §6.3.4 conversation-aware query rewriting.
# ---------------------------------------------------------------------------


class QueryRewrite(_StrictModel):
    """``rewrite_query`` structured output: standalone query + extracted filters.

    The §6.3.4 contract. ``standalone_query`` is a self-contained search query with
    all pronouns/ellipsis resolved from the conversation history ("what about their
    fraud product?" → the competitor named in the prior turn) — it is the text that
    gets embedded and FTS-matched. The remaining fields are *candidate* structured
    filters the agent resolves and validates after the call:

    - ``doc_types`` — zero or more of the five closed doc types (:data:`ResearchDocType`).
    - ``competitor_names`` — free-text company names; the agent resolves these
      case-insensitively against the ``competitors`` table (name + aliases) to
      ``competitor_ids``. Unmatched names are dropped from the filter but remain in
      ``standalone_query`` so the retriever can still surface them lexically/semantically.
    - ``topics`` — zero or more of the closed 10-topic taxonomy
      (:data:`ResearchTopicName`); the agent resolves each to a ``topic_id`` and
      discards any value outside the taxonomy.
    - ``date_from`` / ``date_to`` — optional ISO-8601 dates bounding
      ``documents.published_at`` (half-open ``[date_from, date_to)``); ``None``
      disables that bound.

    All list fields default empty and all dates default ``None`` so a first-turn
    question with no deictic references and no extractable filters validates as a
    pure passthrough query.
    """

    standalone_query: str = Field(
        description=(
            "A self-contained search query with pronouns/ellipsis resolved from the "
            "conversation history. This is the text that gets embedded and keyword-matched."
        ),
    )
    doc_types: list[ResearchDocType] = Field(
        default_factory=list,
        description="Zero or more document types to restrict retrieval to (closed set).",
    )
    competitor_names: list[str] = Field(
        default_factory=list,
        description=(
            "Company names mentioned or implied by the question; resolved to "
            "competitor ids post-call (unmatched names are dropped from the filter)."
        ),
    )
    topics: list[ResearchTopicName] = Field(
        default_factory=list,
        description="Zero or more topics from the fixed taxonomy to bias retrieval toward.",
    )
    date_from: str | None = Field(
        default=None,
        description="Inclusive lower bound on published_at as an ISO-8601 date, or null.",
    )
    date_to: str | None = Field(
        default=None,
        description="Exclusive upper bound on published_at as an ISO-8601 date, or null.",
    )


# ---------------------------------------------------------------------------
# verify_citations — §6.5.2 per-citation entailment check.
# ---------------------------------------------------------------------------


class CitationVerdict(_StrictModel):
    """One citation's entailment verdict (§6.5.2 sentence-support check).

    ``marker`` is the inline ``[n]`` number in the draft answer (the 1-based index
    into the evidence blocks the generator was shown). ``supported`` is ``True``
    iff the cited evidence block *entails* the sentence(s) carrying that marker —
    the strict per-citation entailment the blocking ``verify_citations`` node turns
    into a regen / unverified-flag decision. ``reason`` is a short justification
    (≤300 chars) kept for the trace / ``llm_calls`` metadata.
    """

    marker: int = Field(
        ge=1,
        description="The [n] inline marker being judged (1-based evidence-block index).",
    )
    supported: bool = Field(
        description=(
            "True iff the cited evidence block directly supports (entails) the "
            "sentence(s) carrying this marker; false if it does not."
        ),
    )
    reason: str = Field(
        default="",
        max_length=300,
        description="Short justification for the verdict (for the trace; not user-visible).",
    )


class CitationVerificationResult(_StrictModel):
    """``verify_citations`` structured output: one verdict per cited marker (§6.5.2).

    ``checks`` SHOULD contain exactly one :class:`CitationVerdict` per distinct
    marker in the draft answer, but the consumer is defensive: a marker with no
    verdict is treated as **unsupported** (fail-closed — the blocking node never
    ships a citation it could not affirmatively verify), and verdicts for unknown
    markers are ignored.
    """

    checks: list[CitationVerdict] = Field(
        default_factory=list,
        description="One entailment verdict per cited [n] marker in the draft answer.",
    )


__all__ = [
    "ResearchDocType",
    "ResearchTopicName",
    "QueryRewrite",
    "CitationVerdict",
    "CitationVerificationResult",
]
