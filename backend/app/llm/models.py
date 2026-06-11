"""The ONLY file in ``backend/app/`` allowed to know model names and prices.

This module is the single source of truth pinned by §3.7 (LLM Provider
Abstraction) and §12.5 (Cost tracking) of the plan. It declares:

- :class:`ModelRole` — the role a caller requests (callers request a *role*,
  never a model name — see §3.7 "Decision: callers request a ``ModelRole``").
- :data:`MODEL_REGISTRY` — ``ModelRole -> model name``. Re-tiering a role (e.g.
  moving ``RERANK`` to a cheaper model) is a one-line change *here* with zero
  changes in agents, services, or RAG code.
- :data:`PRICE_TABLE` — per-model USD prices used to compute ``llm_calls.cost_usd``
  at call time (§12.5.1). **These prices are editable and are the single source
  of truth for cost.** They are OpenAI public list prices as last reviewed; if
  OpenAI reprices, update them here (and only here) — the resolved model name is
  priced through this table, so a registry re-tier reprices automatically.

A CI lint rule greps ``backend/app`` for ``gpt-`` / ``text-embedding`` and must
match only this file (§3.7); keep every literal model string confined here.
"""

from __future__ import annotations

from dataclasses import dataclass
from enum import StrEnum

# ---------------------------------------------------------------------------
# Roles (the public vocabulary every caller uses).
# ---------------------------------------------------------------------------


class ModelRole(StrEnum):
    """The capability a caller needs, decoupled from the concrete model.

    §4 model-selection rationale: synthesis surfaces users read (chat answers,
    briefings, impact assessments) get the strong model; the high-volume
    closed-vocabulary extraction/classification/summarization/rerank paths and
    embeddings get the cheap tier.
    """

    SYNTHESIS = "synthesis"  # impact assessments, briefing composition, RAG answers, eval judge
    EXTRACTION = "extraction"  # metadata/entity/event extraction
    CLASSIFICATION = "classification"
    SUMMARIZATION = "summarization"  # per-document summaries
    RERANK = "rerank"
    EMBEDDING = "embedding"


# ---------------------------------------------------------------------------
# Model registry — ModelRole -> model name. The ONLY place model names live.
# ---------------------------------------------------------------------------

MODEL_REGISTRY: dict[ModelRole, str] = {
    ModelRole.SYNTHESIS: "gpt-5",
    ModelRole.EXTRACTION: "gpt-5-mini",
    ModelRole.CLASSIFICATION: "gpt-5-mini",
    ModelRole.SUMMARIZATION: "gpt-5-mini",
    ModelRole.RERANK: "gpt-5-mini",
    ModelRole.EMBEDDING: "text-embedding-3-small",
}

# The embedding model's output dimensionality. Pinned together with the model
# name because changing the embedding model invalidates every vector in
# ``document_chunks.embedding`` (vector(1536) column + HNSW index) — see §13
# embedding-migration discipline.
EMBEDDING_DIMENSIONS = 1536


# ---------------------------------------------------------------------------
# Price table — USD per 1M tokens, per resolved model name. EDITABLE.
#
# Single source of truth for cost (§12.5.1). Cost is computed app-side at call
# time from this table and persisted to ``llm_calls.cost_usd`` — billing exports
# cannot be joined back to a LangGraph node, so attribution must happen here.
#
# Values are current OpenAI public list prices as last reviewed. Update here
# (and ONLY here) if OpenAI reprices; whenever a model in MODEL_REGISTRY changes,
# re-check the matching price. Embedding models have no completion tokens, so
# ``output_per_1m`` is 0.0 for them.
# ---------------------------------------------------------------------------


@dataclass(frozen=True, slots=True)
class ModelPrice:
    """USD price per 1,000,000 tokens for one model.

    ``input_per_1m`` prices prompt tokens (and embedding tokens, which the API
    reports as ``usage.prompt_tokens``). ``output_per_1m`` prices completion
    tokens; it is ``0.0`` for embedding models.
    """

    input_per_1m: float
    output_per_1m: float


PRICE_TABLE: dict[str, ModelPrice] = {
    "gpt-5": ModelPrice(input_per_1m=1.25, output_per_1m=10.00),
    "gpt-5-mini": ModelPrice(input_per_1m=0.25, output_per_1m=2.00),
    "text-embedding-3-small": ModelPrice(input_per_1m=0.02, output_per_1m=0.00),
}

# Tokens are billed per-million; cost = tokens / 1e6 * price_per_1m.
_TOKENS_PER_PRICE_UNIT = 1_000_000


# ---------------------------------------------------------------------------
# Helpers.
# ---------------------------------------------------------------------------


def resolve_model(role: ModelRole) -> str:
    """Return the concrete model name backing ``role``.

    The one indirection every provider uses so no implementation hardcodes a
    model string. Raises :class:`KeyError` for an unmapped role (impossible for
    the closed ``ModelRole`` enum, but explicit for future additions).
    """
    return MODEL_REGISTRY[role]


def compute_cost_usd(model: str, prompt_tokens: int, completion_tokens: int) -> float:
    """Compute the USD cost of a single call from the price table.

    ``prompt_tokens`` is priced at the model's input rate (this also covers
    embedding tokens, reported by the API as ``usage.prompt_tokens``);
    ``completion_tokens`` at the output rate. Returns ``0.0`` for an unknown
    model rather than raising — cost telemetry must never fail a user request
    (§5.3: ``llm_calls`` "writes must never fail a user request").
    """
    price = PRICE_TABLE.get(model)
    if price is None:
        return 0.0
    input_cost = prompt_tokens / _TOKENS_PER_PRICE_UNIT * price.input_per_1m
    output_cost = completion_tokens / _TOKENS_PER_PRICE_UNIT * price.output_per_1m
    return input_cost + output_cost


__all__ = [
    "ModelRole",
    "MODEL_REGISTRY",
    "EMBEDDING_DIMENSIONS",
    "ModelPrice",
    "PRICE_TABLE",
    "resolve_model",
    "compute_cost_usd",
]
