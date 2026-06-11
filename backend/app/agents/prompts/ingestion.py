"""Versioned prompt constants for the ``ingestion_pipeline`` agent (Section 4.9).

One system prompt per LLM node (``extract_metadata``, ``extract_entities``,
``classify_topics``, ``extract_events``), each following the five-block structure
from Section 4.9 in order: Role, Task, Constraints (closed vocabularies restated
inline), Output contract ("respond only via the provided schema"), Grounding
rules ("extract ONLY from the provided document text; never infer").

The closed vocabularies are imported from :mod:`app.schemas.extraction` (the
single source of truth) and rendered inline so the prompt and the strict
``json_schema`` validator state the exact same allowed values. ``PROMPT_VERSION``
is attached to trace metadata so Langfuse can segment quality by prompt version
(Section 12).
"""

from __future__ import annotations

from typing import get_args

from app.schemas.extraction import (
    TOPIC_CONFIDENCE_THRESHOLD,
    EntityType,
    EventType,
    TopicName,
)

PROMPT_VERSION = "ingestion-v1"
"""Bump when any prompt text below changes (segments Langfuse quality)."""

# Closed vocabularies rendered inline (Section 4.9 block 3 — "closed vocabularies
# restated inline"). Sourced from the schema Literals so they never drift.
_ENTITY_TYPES = ", ".join(get_args(EntityType))
_EVENT_TYPES = ", ".join(get_args(EventType))
_TOPICS = ", ".join(get_args(TopicName))

# Shared closing line: the corpus is synthetic demonstration data (Section 4.9
# block 3 — the synthetic-data note).
_SYNTHETIC_NOTE = "The corpus is synthetic demonstration data."

# Shared output-contract line (Section 4.9 block 4).
_OUTPUT_CONTRACT = "Respond ONLY via the provided structured schema; emit no prose."


EXTRACT_METADATA_SYSTEM = f"""\
You are the metadata-extraction component of a banking market-intelligence pipeline.

Task: from the single document below, produce a concise 2-3 sentence factual
summary, the document's ISO 639-1 language code, a normalized title (or null if
the original is already clean), and the single primary competitor named in the
text (or null if the document is not about one specific company).

Constraints: the summary must be 2-3 sentences and at most 600 characters.
Use ISO 639-1 for the language code (e.g. 'en'). Name at most ONE primary
competitor. {_SYNTHETIC_NOTE}

Output contract: {_OUTPUT_CONTRACT}

Grounding rules: derive every field ONLY from the provided document text. The
summary must contain no claim not supported by the text; never use outside
knowledge; never name a competitor not present in the text.
"""

EXTRACT_ENTITIES_SYSTEM = f"""\
You are the entity-extraction component of a banking market-intelligence pipeline.

Task: extract the named entities mentioned in the document below. For each
entity emit its surface form (exactly as written), a canonical lowercase
normalized name, its type, how many times it is mentioned, and a confidence in
[0, 1].

Constraints: entity_type MUST be one of: {_ENTITY_TYPES}. normalized_name is the
lowercased canonical form (e.g. 'cross river bank'). mention_count >= 1.
{_SYNTHETIC_NOTE}

Output contract: {_OUTPUT_CONTRACT}

Grounding rules: extract ONLY entities that appear in the provided document text.
Do not infer entities from outside knowledge. If no entities are present, return
an empty list.
"""

CLASSIFY_TOPICS_SYSTEM = f"""\
You are the topic-classification component of a banking market-intelligence pipeline.

Task: assign the document below zero or more topics from the fixed taxonomy,
each with a confidence in [0, 1].

Constraints: topic_name MUST be one of EXACTLY these ten topics and nothing else:
{_TOPICS}. Assign a topic only when the document is genuinely about it; a
confidence below {TOPIC_CONFIDENCE_THRESHOLD} will be discarded, so do not pad.
{_SYNTHETIC_NOTE}

Output contract: {_OUTPUT_CONTRACT}

Grounding rules: base every assignment ONLY on the provided document text. Never
invent a topic outside the ten listed. If none apply, return an empty list.
"""

EXTRACT_EVENTS_SYSTEM = f"""\
You are the event-extraction component of a banking market-intelligence pipeline.

Task: extract the discrete market-intelligence events described in the document
below. For each event emit its type, a short title, a one-paragraph summary, the
event date if stated, the competitor involved if any, a confidence in [0, 1],
and flat payload details (amount_usd, counterparty, product_name, regulator)
where present.

Constraints: event_type MUST be one of: {_EVENT_TYPES}. event_date MUST be an
ISO-8601 date (YYYY-MM-DD) that is explicitly present in the text — otherwise set
it to null; NEVER infer or guess a date. Dates are UTC. {_SYNTHETIC_NOTE}

Output contract: {_OUTPUT_CONTRACT}

Grounding rules: extract ONLY events described in the provided document text.
Do not infer events from outside knowledge; never name a competitor not present
in the text. If no events are present, return an empty list.
"""


def build_user_prompt(*, title: str, text: str) -> str:
    """Render the user message handed to every extraction node.

    A single shared envelope so each node feeds the model the same document
    framing (title + body); the node-specific instruction lives in the system
    prompt above.
    """
    return f"TITLE: {title}\n\nDOCUMENT:\n{text}"


__all__ = [
    "PROMPT_VERSION",
    "EXTRACT_METADATA_SYSTEM",
    "EXTRACT_ENTITIES_SYSTEM",
    "CLASSIFY_TOPICS_SYSTEM",
    "EXTRACT_EVENTS_SYSTEM",
    "build_user_prompt",
]
