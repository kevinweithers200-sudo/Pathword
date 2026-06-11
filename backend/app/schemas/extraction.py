"""Versioned structured-output schemas for the ingestion graph (Section 4.1, §11).

These Pydantic v2 models are the **single source of truth** shared by three
consumers (Section 4.9 "Output contract"): the LLM contract (each is passed to
``provider.complete_structured(schema=...)`` and rendered to a strict
``json_schema`` via ``model_json_schema()``), the persistence layer (their fields
map 1:1 onto the spine columns of ``documents`` / ``extracted_entities`` /
``document_topics`` / ``events``), and the test fixtures (``FakeLLMProvider``
validates its canned payloads against exactly these models).

Design discipline (Section 4.9 "strict structured outputs everywhere"): every
model is **flat** with **closed enums** (``Literal``) — no arbitrary unions, no
nested free-form objects — because OpenAI strict mode forbids them and flat
enum-anchored schemas make the fixtures exact-typed. The closed vocabularies
(entity types, the 9 event types, the 10 topics) are restated here *and* in the
prompts so the model and the validator agree.

Versioning (§11 "Extraction schema churn breaks persisted payloads"):
:data:`EXTRACTION_SCHEMA_VERSION` is stamped onto the ``events.payload`` jsonb only
(the sole free-form persisted artifact) — entities/topics/document fields map onto
typed columns and need no in-row version key. Every persisted ``events.payload``
carries a ``schema_version`` so a future schema change is detectable in
already-stored jsonb without a migration. The constant is exported and threaded
through the pipeline's ``persist`` node.

This module imports neither the OpenAI SDK nor any model-name literal — it is a
pure schema module, so the §3.7 model-literal lint stays confined to
``app/llm/models.py``.
"""

from __future__ import annotations

from typing import Literal

from pydantic import BaseModel, ConfigDict, Field

# ---------------------------------------------------------------------------
# Schema version — stamped onto every persisted events.payload (§11).
# ---------------------------------------------------------------------------

EXTRACTION_SCHEMA_VERSION = "1.0"
"""Bump on any backwards-incompatible change to the shapes below.

Written into ``events.payload['schema_version']`` at persist time so already-
stored jsonb payloads carry the version of the schema that produced them — the
§11 mitigation for "extraction schema churn breaks persisted payloads".
"""


# ---------------------------------------------------------------------------
# Closed vocabularies (restated from the DB enums + the §4.1 / §5.9 taxonomy).
#
# Kept as module-level Literal aliases so the prompt builders can import the exact
# tuple of allowed values and restate them inline (Section 4.9 block 3).
# ---------------------------------------------------------------------------

EntityType = Literal[
    "company",
    "person",
    "product",
    "technology",
    "regulator",
    "financial_metric",
    "location",
]
"""The ``entity_type`` enum (``app.models.base.entity_type_enum``)."""

EventType = Literal[
    "product_launch",
    "acquisition",
    "partnership",
    "charter_approval",
    "ai_announcement",
    "funding",
    "regulatory_action",
    "executive_change",
    "market_entry",
]
"""The ``event_type`` enum (``app.models.base.event_type_enum``)."""

# The fixed 10-topic taxonomy by *name* (Section 4.1 / §5.9 seed in migration
# 0004). The classifier returns these names; the persist node maps name -> the
# seeded ``topics.id``. Names are the contract because they are what the model
# emits; slugs are the DB join key.
TopicName = Literal[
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
"""The closed 10-topic taxonomy by display name (migration 0004 ``topics``)."""

# The minimum confidence a topic assignment must clear to be persisted
# (Section 4.1 classify_topics: "assignments below 0.5 are dropped").
TOPIC_CONFIDENCE_THRESHOLD = 0.5


# A frozen base for every extraction model: strict mode requires
# ``additionalProperties: false`` (no extra keys) and we forbid them at the
# pydantic layer too so a drifting fixture/model fails loudly.
class _StrictModel(BaseModel):
    model_config = ConfigDict(extra="forbid")


# ---------------------------------------------------------------------------
# extract_metadata  ->  documents.{summary, language, competitor_id, metadata}
# ---------------------------------------------------------------------------


class MetadataExtraction(_StrictModel):
    """``extract_metadata`` output (Section 4.1, EXTRACTION role, strict ``json_schema``).

    Folds the per-document summary into the metadata call (FR-11): rather than a
    separate ``summarize`` node, the 2-3 sentence factual ``summary`` rides on
    this structured call, keeping the per-document budget at four mini extraction
    calls. ``normalized_title`` lands in ``documents.metadata`` (the immutable
    ``documents.title`` is owned by the connector); ``competitor_name`` is matched
    against ``competitors`` at persist to set ``documents.competitor_id``.
    """

    summary: str = Field(
        max_length=600,
        description="A 2-3 sentence factual summary grounded ONLY in the document text.",
    )
    language: str = Field(
        min_length=2,
        max_length=8,
        description="ISO 639-1 language code of the document body (e.g. 'en').",
    )
    normalized_title: str | None = Field(
        default=None,
        max_length=300,
        description="A cleaned/canonical title, or null if the original is already clean.",
    )
    competitor_name: str | None = Field(
        default=None,
        max_length=200,
        description="The single primary competitor named in the text, or null.",
    )


# ---------------------------------------------------------------------------
# extract_entities  ->  extracted_entities rows
# ---------------------------------------------------------------------------


class ExtractedEntityModel(_StrictModel):
    """One ``extracted_entities`` row (Section 4.1). Maps 1:1 onto the columns.

    ``normalized_name`` is the canonical lowercase form used for entity-velocity
    aggregation in ``trend_agent`` and is the natural-key component of the
    ``uq_extracted_entities_doc_type_name`` constraint. ``confidence`` is in
    [0, 1] and NOT NULL at persistence.
    """

    name: str = Field(max_length=300, description="Surface form exactly as it appears in the text.")
    normalized_name: str = Field(
        max_length=300,
        description="Canonical lowercase form (e.g. 'cross river bank').",
    )
    entity_type: EntityType
    mention_count: int = Field(ge=1, description="How many times the entity is mentioned.")
    confidence: float = Field(ge=0.0, le=1.0)


class EntityExtractionResult(_StrictModel):
    """``extract_entities`` output: the list of entities found in the document."""

    entities: list[ExtractedEntityModel] = Field(
        default_factory=list,
        max_length=50,
        description="Entities extracted ONLY from the provided document text.",
    )


# ---------------------------------------------------------------------------
# classify_topics  ->  document_topics rows
# ---------------------------------------------------------------------------


class TopicAssignment(_StrictModel):
    """One topic assignment from the closed 10-topic taxonomy (Section 4.1)."""

    topic_name: TopicName
    confidence: float = Field(ge=0.0, le=1.0)


class TopicClassificationResult(_StrictModel):
    """``classify_topics`` output: zero or more assignments from the 10 topics.

    Assignments with ``confidence < TOPIC_CONFIDENCE_THRESHOLD`` are dropped
    before persistence (Section 4.1). The closed ``Literal`` on ``topic_name``
    guarantees an out-of-taxonomy label cannot validate.
    """

    topics: list[TopicAssignment] = Field(
        default_factory=list,
        max_length=10,
        description="Topic assignments from the fixed taxonomy ONLY.",
    )


# ---------------------------------------------------------------------------
# extract_events  ->  events rows
# ---------------------------------------------------------------------------


class EventPayload(_StrictModel):
    """Flat typed details for one event -> ``events.payload`` jsonb (Section 4.1).

    Deliberately flat with all-optional scalar fields (strict mode forbids
    arbitrary free-form objects). The ``schema_version`` key is added by the
    persist node, not the model, so the LLM never has to emit it.
    """

    amount_usd: float | None = Field(default=None, ge=0.0)
    counterparty: str | None = Field(default=None, max_length=200)
    product_name: str | None = Field(default=None, max_length=200)
    regulator: str | None = Field(default=None, max_length=200)


class ExtractedEventModel(_StrictModel):
    """One ``events`` row (Section 4.1 reference schema — the highest-stakes node).

    ``event_date`` is the ISO-8601 date *present in the text*, else null — never
    inferred (Section 4.9 date rule). ``competitor_name`` is matched to
    ``events.competitor_id`` at persist. ``confidence`` is in [0, 1].
    """

    event_type: EventType
    title: str = Field(max_length=200)
    summary: str = Field(max_length=1000)
    event_date: str | None = Field(
        default=None,
        description="ISO-8601 date (YYYY-MM-DD) present in the text, else null. Never inferred.",
    )
    competitor_name: str | None = Field(default=None, max_length=200)
    confidence: float = Field(ge=0.0, le=1.0)
    payload: EventPayload = Field(default_factory=EventPayload)


class EventExtractionResult(_StrictModel):
    """``extract_events`` output: zero or more events (capped, Section 4.1)."""

    events: list[ExtractedEventModel] = Field(
        default_factory=list,
        max_length=10,
        description="Events extracted ONLY from the provided document text.",
    )


__all__ = [
    "EXTRACTION_SCHEMA_VERSION",
    "EntityType",
    "EventType",
    "TopicName",
    "TOPIC_CONFIDENCE_THRESHOLD",
    "MetadataExtraction",
    "ExtractedEntityModel",
    "EntityExtractionResult",
    "TopicAssignment",
    "TopicClassificationResult",
    "EventPayload",
    "ExtractedEventModel",
    "EventExtractionResult",
]
