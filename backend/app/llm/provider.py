"""LLM provider interface and the ``llm_calls`` recording seam (§3.7, §12.5).

This module is intentionally dependency-light: it imports neither the OpenAI SDK
nor (at module level) any concrete provider. It defines the contract every
agent uses to reach an LLM and the seam through which every call is recorded to
``llm_calls`` — so no agent can bypass cost telemetry.

Components
----------
- :class:`LLMCallContext` — the caller (a LangGraph node) supplies
  ``trace_id``/``agent``/``node``; these become the attribution columns on the
  ``llm_calls`` row. P2.6 threads this through the graph state.
- :class:`LLMCallRecord` — the immutable row a provider hands to the recorder.
- :class:`LLMCallRecorder` — the ABC the provider depends on instead of a DB,
  which keeps providers DB-agnostic and unit-testable.
- :class:`NullLLMCallRecorder` — a no-op recorder for smokes/tests with no DB.
- :class:`InMemoryLLMCallRecorder` — captures records in a list for assertions.
- :class:`SqlAlchemyLLMCallRecorder` — the production recorder that INSERTs an
  ``llm_calls`` row via an async sessionmaker (the only recorder that imports
  the ORM model).
- :class:`LLMProvider` — the abstract interface: ``complete``,
  ``complete_structured`` (returns a validated pydantic instance), ``embed``.
- :class:`StructuredOutputError` — raised when strict structured output cannot
  be produced (refusal / parse failure), per the §3.7 contract.

Model names never appear here; providers resolve them via
:func:`app.llm.models.resolve_model`.
"""

from __future__ import annotations

import uuid
from abc import ABC, abstractmethod
from dataclasses import dataclass, field
from decimal import Decimal
from typing import TYPE_CHECKING, TypeVar

from pydantic import BaseModel

from app.llm.models import ModelRole

if TYPE_CHECKING:
    from sqlalchemy.ext.asyncio import AsyncSession, async_sessionmaker

# A validated structured-output model; ``complete_structured`` returns an
# instance of exactly the schema the caller passed.
BaseModelT = TypeVar("BaseModelT", bound=BaseModel)


# ---------------------------------------------------------------------------
# Call context and the recorded row.
# ---------------------------------------------------------------------------


@dataclass(frozen=True, slots=True)
class LLMCallContext:
    """Per-call attribution supplied by the caller (a graph node).

    ``trace_id`` is the LangGraph run id shared across every node of one agent
    run, so all ``llm_calls`` rows for a run join on it (§12.1). ``agent`` and
    ``node`` name the producing graph node.
    """

    trace_id: str
    agent: str
    node: str


@dataclass(frozen=True, slots=True)
class LLMCallRecord:
    """One ``llm_calls`` row, assembled by the provider after a call.

    Mirrors :class:`app.models.llm_call.LLMCall` columns exactly. ``cost_usd``
    is the float computed from the price table; the recorder is responsible for
    any DB-type coercion (e.g. to ``Numeric``).
    """

    trace_id: str
    agent: str
    node: str
    model: str
    prompt_tokens: int
    completion_tokens: int
    cost_usd: float
    latency_ms: int


# ---------------------------------------------------------------------------
# Recorder seam — providers depend on this ABC, not on a database.
# ---------------------------------------------------------------------------


class LLMCallRecorder(ABC):
    """Sink for :class:`LLMCallRecord`s produced by a provider.

    Abstracting the sink keeps providers DB-agnostic: unit tests inject an
    in-memory recorder, smokes inject a null recorder, production injects the
    SQLAlchemy recorder. Implementations MUST NOT raise on a recording failure
    in a way that breaks the user request — telemetry is best-effort (§5.3).
    """

    @abstractmethod
    async def record(self, record: LLMCallRecord) -> None:
        """Persist (or otherwise consume) one call record."""
        raise NotImplementedError


class NullLLMCallRecorder(LLMCallRecorder):
    """A recorder that discards records. Default for DB-less smokes/tests."""

    async def record(self, record: LLMCallRecord) -> None:  # noqa: D102
        return None


@dataclass
class InMemoryLLMCallRecorder(LLMCallRecorder):
    """Captures records in :attr:`records` so a test can assert on them."""

    records: list[LLMCallRecord] = field(default_factory=list)

    async def record(self, record: LLMCallRecord) -> None:  # noqa: D102
        self.records.append(record)


class SqlAlchemyLLMCallRecorder(LLMCallRecorder):
    """Production recorder: INSERTs one ``llm_calls`` row per call.

    Construct with an ``async_sessionmaker`` (preferred — each record runs in
    its own short-lived session/transaction so telemetry never participates in
    the caller's transaction) **or** an existing ``AsyncSession`` (the row is
    added and flushed; commit is left to the caller's unit of work).

    This is the only recorder that imports the ORM model, so importing
    ``provider`` stays cheap for pure-unit tests.
    """

    def __init__(
        self,
        *,
        sessionmaker: async_sessionmaker[AsyncSession] | None = None,
        session: AsyncSession | None = None,
    ) -> None:
        if (sessionmaker is None) == (session is None):
            raise ValueError(
                "SqlAlchemyLLMCallRecorder requires exactly one of "
                "`sessionmaker` or `session`."
            )
        self._sessionmaker = sessionmaker
        self._session = session

    def _to_orm(self, record: LLMCallRecord):  # type: ignore[no-untyped-def]
        # Imported lazily so the ORM model is only loaded by the DB-backed path.
        from app.models.llm_call import LLMCall

        return LLMCall(
            trace_id=uuid.UUID(record.trace_id),
            agent=record.agent,
            node=record.node,
            model=record.model,
            prompt_tokens=record.prompt_tokens,
            completion_tokens=record.completion_tokens,
            # Numeric(10, 6) — quantize the float cost to 6 decimal places.
            cost_usd=Decimal(str(record.cost_usd)).quantize(Decimal("0.000001")),
            latency_ms=record.latency_ms,
        )

    async def record(self, record: LLMCallRecord) -> None:  # noqa: D102
        row = self._to_orm(record)
        if self._sessionmaker is not None:
            async with self._sessionmaker() as session:
                session.add(row)
                await session.commit()
        else:
            assert self._session is not None  # noqa: S101 — guaranteed by __init__
            self._session.add(row)
            await self._session.flush()


# ---------------------------------------------------------------------------
# Errors.
# ---------------------------------------------------------------------------


class LLMProviderError(Exception):
    """Base class for provider-layer failures."""


class StructuredOutputError(LLMProviderError):
    """Raised when strict structured output cannot be produced.

    Covers a model refusal or a parse/validation failure. The §3.7 contract for
    ``complete_structured`` is "returns an instance of ``schema``, or raises
    ``StructuredOutputError``" — any future provider must honor this by whatever
    mechanism it has.
    """


# ---------------------------------------------------------------------------
# The interface.
# ---------------------------------------------------------------------------


class LLMProvider(ABC):
    """The single interface through which all LLM access flows (§3.7).

    Callers pass a :class:`ModelRole`, never a model name. Every method records
    exactly one ``llm_calls`` row via the injected :class:`LLMCallRecorder`
    (model resolved from the role, token counts from the API response, cost from
    the price table, latency measured with a monotonic clock).
    """

    @abstractmethod
    async def complete(
        self,
        *,
        role: ModelRole,
        system: str,
        prompt: str,
        ctx: LLMCallContext,
        **opts: object,
    ) -> str:
        """Return a free-text completion for ``prompt`` under ``system``."""
        raise NotImplementedError

    @abstractmethod
    async def complete_structured(
        self,
        *,
        role: ModelRole,
        system: str,
        prompt: str,
        schema: type[BaseModelT],
        ctx: LLMCallContext,
        **opts: object,
    ) -> BaseModelT:
        """Return a validated instance of ``schema`` (strict structured output).

        Raises :class:`StructuredOutputError` on refusal or parse failure.
        """
        raise NotImplementedError

    @abstractmethod
    async def embed(
        self,
        *,
        texts: list[str],
        ctx: LLMCallContext,
        role: ModelRole = ModelRole.EMBEDDING,
    ) -> list[list[float]]:
        """Return one embedding vector per input text, in input order (batched).

        Each vector has :data:`app.llm.models.EMBEDDING_DIMENSIONS` floats. The
        recorded row has ``completion_tokens=0``.
        """
        raise NotImplementedError


__all__ = [
    "BaseModelT",
    "LLMCallContext",
    "LLMCallRecord",
    "LLMCallRecorder",
    "NullLLMCallRecorder",
    "InMemoryLLMCallRecorder",
    "SqlAlchemyLLMCallRecorder",
    "LLMProviderError",
    "StructuredOutputError",
    "LLMProvider",
]
