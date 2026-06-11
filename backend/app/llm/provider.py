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
- :class:`LLMProviderError` — the base class for provider-layer failures, with a
  retryable/terminal split that P2.6's retry-with-backoff dispatches on:
  :class:`LLMRetryableError` (transient — retry), :class:`LLMTerminalError`
  (permanent — fail fast).
- :class:`StructuredOutputError` — raised when strict structured output cannot
  be produced (refusal / parse failure / truncation), per the §3.7 contract;
  terminal (a retry would not help without changing the request).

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
    from collections.abc import AsyncIterator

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


# A fixed namespace for deriving a deterministic UUID from a non-UUID trace_id
# (uuid5). Stable so the same string always maps to the same row id across
# processes; never regenerate it.
_TRACE_ID_NAMESPACE = uuid.UUID("6f9619ff-8b86-d011-b42d-00c04fc964ff")


def _coerce_trace_id(trace_id: str) -> uuid.UUID:
    """Coerce a ``trace_id`` string to a ``UUID``, never dropping telemetry.

    LangGraph run ids are UUIDs, but a caller (or a test) may pass any string.
    A non-UUID value is mapped *deterministically* via :func:`uuid.uuid5` under a
    fixed namespace rather than raising — so an ``llm_calls`` row is always
    written (§5.3: telemetry writes must never fail a user request).
    """
    try:
        return uuid.UUID(trace_id)
    except ValueError:
        return uuid.uuid5(_TRACE_ID_NAMESPACE, trace_id)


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
                "SqlAlchemyLLMCallRecorder requires exactly one of `sessionmaker` or `session`."
            )
        self._sessionmaker = sessionmaker
        self._session = session

    def _to_orm(self, record: LLMCallRecord):  # type: ignore[no-untyped-def]
        # Imported lazily so the ORM model is only loaded by the DB-backed path.
        from app.models.llm_call import LLMCall

        return LLMCall(
            trace_id=_coerce_trace_id(record.trace_id),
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
    """Base class for provider-layer failures.

    Subclasses split provider failures into the two buckets P2.6's
    retry-with-backoff dispatches on (see :class:`LLMProvider` for the contract):

    - :class:`LLMRetryableError` — a transient fault (rate limit, timeout,
      connection reset, 5xx); the same request may succeed if retried.
    - :class:`LLMTerminalError` — a permanent fault (auth, permission, unknown
      model, malformed request, 4xx); retrying the same request will not help.

    :class:`StructuredOutputError` is a separate terminal failure for the
    structured-output contract specifically (refusal / parse / truncation).
    """


class LLMRetryableError(LLMProviderError):
    """A transient provider failure that may succeed on retry (§3.7).

    Maps OpenAI's rate-limit (429), timeout, connection, and server-side (5xx)
    errors. P2.6's ``graph_utils`` catches this to retry with backoff; the
    wrapped error preserves the original SDK message and (where available) the
    HTTP status on :attr:`status_code`.
    """

    def __init__(self, message: str, *, status_code: int | None = None) -> None:
        super().__init__(message)
        self.status_code = status_code


class LLMTerminalError(LLMProviderError):
    """A permanent provider failure that retrying will not fix (§3.7).

    Maps OpenAI's authentication, permission, not-found (model_not_found),
    bad-request, and other non-retryable 4xx errors — plus a structurally empty
    completion (``finish_reason=length`` with no content). P2.6's ``graph_utils``
    catches this to fail fast; the wrapped error preserves the original SDK
    message and (where available) the HTTP status on :attr:`status_code`.
    """

    def __init__(self, message: str, *, status_code: int | None = None) -> None:
        super().__init__(message)
        self.status_code = status_code


class StructuredOutputError(LLMProviderError):
    """Raised when strict structured output cannot be produced.

    Covers a model refusal, a parse/validation failure, or a truncated /
    content-filtered response. The §3.7 contract for ``complete_structured`` is
    "returns an instance of ``schema``, or raises ``StructuredOutputError``" —
    any future provider must honor this by whatever mechanism it has. Treated as
    **terminal** by P2.6: a bare retry would not help without changing the
    request (e.g. raising ``max_tokens``).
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

    Error contract (the seam P2.6's ``graph_utils`` retry-with-backoff depends
    on — see §3.7). Provider-specific SDK exceptions never escape this layer; a
    provider translates every failure into one of:

    - :class:`LLMRetryableError` — transient (rate limit / timeout / connection /
      5xx). P2.6 **retries** with backoff.
    - :class:`LLMTerminalError` — permanent (auth / permission / unknown model /
      bad request / other 4xx, or a structurally empty completion). P2.6 **fails
      fast**.
    - :class:`StructuredOutputError` — the structured-output contract failed
      (refusal / parse / truncation). P2.6 **fails fast** (a bare retry would not
      help without changing the request).

    Keeping this taxonomy here — and confining each provider's SDK import to its
    own module — lets the graph dispatch on retry-vs-fail-fast without importing
    any vendor SDK.
    """

    @abstractmethod
    async def complete(
        self,
        *,
        role: ModelRole,
        system: str,
        prompt: str,
        ctx: LLMCallContext,
        max_tokens: int | None = None,
        reasoning_effort: str | None = None,
    ) -> str:
        """Return a free-text completion for ``prompt`` under ``system``.

        ``max_tokens`` caps the response length (mapped to the provider's
        equivalent — e.g. ``max_completion_tokens`` for OpenAI reasoning models).
        ``reasoning_effort`` (``minimal`` / ``low`` / ``medium`` / ``high``) is the
        gpt-5-family reasoning-budget knob and the dominant latency lever for those
        models — a judgment task can run ``low`` to cut wall-clock time; left
        ``None`` the provider sends the model default. Providers that do not model
        a reasoning budget ignore it.
        May raise :class:`LLMRetryableError` / :class:`LLMTerminalError` per the
        class error contract.
        """
        raise NotImplementedError

    @abstractmethod
    def complete_stream(
        self,
        *,
        role: ModelRole,
        system: str,
        prompt: str,
        ctx: LLMCallContext,
        max_tokens: int | None = None,
        reasoning_effort: str | None = None,
    ) -> AsyncIterator[str]:
        """Stream a free-text completion for ``prompt`` as an async iterator of deltas.

        The streaming counterpart of :meth:`complete`: yields the completion in text
        fragments as they arrive so the caller (the ``research_agent``
        ``generate_with_citations`` node) can forward them as SSE ``token`` events
        (§7.5.2) while accumulating the full answer. The concatenation of all yielded
        chunks equals what :meth:`complete` would have returned for the same request.

        Exactly one ``llm_calls`` row is recorded **after** the stream is exhausted,
        with the accumulated usage (so a streamed call is attributed identically to a
        non-streamed one). ``reasoning_effort`` is the gpt-5-family latency lever as
        in :meth:`complete`; left ``None`` the provider sends the model default.

        Implemented as a (non-async) method returning an async generator so the body
        runs lazily on first iteration. May raise :class:`LLMRetryableError` /
        :class:`LLMTerminalError` per the class error contract (raised while iterating).
        """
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
        max_tokens: int | None = None,
        reasoning_effort: str | None = None,
    ) -> BaseModelT:
        """Return a validated instance of ``schema`` (strict structured output).

        ``reasoning_effort`` (``minimal`` / ``low`` / ``medium`` / ``high``) is the
        gpt-5-family reasoning-budget knob and the dominant latency lever for those
        models (see :meth:`complete`); left ``None`` the provider sends the model
        default.
        Raises :class:`StructuredOutputError` on refusal, parse failure, or a
        truncated / content-filtered response. May also raise
        :class:`LLMRetryableError` / :class:`LLMTerminalError` per the class
        error contract.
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
    "LLMRetryableError",
    "LLMTerminalError",
    "StructuredOutputError",
    "LLMProvider",
]
