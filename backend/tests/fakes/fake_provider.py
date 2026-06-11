"""``FakeLLMProvider`` — deterministic test double for :class:`LLMProvider`.

Lives under ``tests/`` (NOT ``backend/app/llm/``) so it never ships in the
backend image, per §4 (Agent Architecture). It implements the exact
:class:`~app.llm.provider.LLMProvider` interface, so it is a drop-in for the
real provider in any test or agent harness.

Behavior
--------
- ``complete`` / ``complete_structured`` look up a canned response keyed by
  ``(ctx.agent, ctx.node)`` from JSON fixtures in
  ``backend/tests/fixtures/llm/``. ``complete_structured`` validates the canned
  payload against the requested ``schema`` and returns a real typed instance.
- ``embed`` returns deterministic pseudo-embeddings: a 1536-float vector seeded
  from ``sha256(text)`` and L2-normalized — stable across runs and processes,
  with no API call and no cost. Stdlib only (``hashlib`` + ``random``); no numpy.
- A scripted-failure hook makes a matching call raise, for testing error paths
  (P2.6 needs this): ``fail_on={(agent, node), ...}`` raises the default per-method
  type, while ``fail_with={(agent, node): ExcType, ...}`` raises an *injected*
  exception type — so a test can drive P2.6's retry-vs-fail-fast branches by
  injecting :class:`LLMRetryableError` / :class:`LLMTerminalError` /
  :class:`StructuredOutputError` for a given node.
- Every call records one :class:`LLMCallRecord` through the injected recorder
  (a :class:`NullLLMCallRecorder` by default; pass an
  :class:`InMemoryLLMCallRecorder` to assert on recorded rows). Token counts are
  deterministic word-count estimates and cost is computed from the same price
  table as production, so recorded rows are realistic.
- The ``max_tokens`` and ``reasoning_effort`` arguments of each call are captured
  per ``(agent, node)`` in :attr:`max_tokens_seen` / :attr:`reasoning_effort_seen`
  (accepted and otherwise ignored — the fake does no real generation), so a test
  can assert a caller passed an explicit token budget / the gpt-5-family latency
  lever (e.g. rerank's ``reasoning_effort="minimal"``, §6.3.3 / P3.6).
"""

from __future__ import annotations

import asyncio
import hashlib
import json
import math
import random
import re
from pathlib import Path
from typing import TYPE_CHECKING

from pydantic import ValidationError

from app.llm.models import (
    EMBEDDING_DIMENSIONS,
    ModelRole,
    compute_cost_usd,
    resolve_model,
)
from app.llm.provider import (
    BaseModelT,
    LLMCallContext,
    LLMCallRecord,
    LLMCallRecorder,
    LLMProvider,
    NullLLMCallRecorder,
    StructuredOutputError,
)

if TYPE_CHECKING:
    from collections.abc import AsyncIterator, Iterable

# backend/tests/fixtures/llm — resolved from this file: fakes/ -> tests/ -> fixtures/llm.
_FIXTURE_DIR = Path(__file__).resolve().parent.parent / "fixtures" / "llm"
_COMPLETIONS_FILE = _FIXTURE_DIR / "completions.json"
_STRUCTURED_FILE = _FIXTURE_DIR / "structured.json"


def _fixture_key(agent: str, node: str) -> str:
    """The ``'<agent>::<node>'`` string used as a fixture map key."""
    return f"{agent}::{node}"


def _load_fixture(path: Path) -> dict[str, object]:
    """Load a fixture JSON, dropping the leading ``_comment`` documentation key."""
    data = json.loads(path.read_text(encoding="utf-8"))
    return {k: v for k, v in data.items() if not k.startswith("_")}


def _stream_chunks(text: str) -> list[str]:
    """Split ``text`` into small streaming fragments preserving the exact content.

    Splits on word boundaries keeping the trailing whitespace on each token, so
    ``"".join(_stream_chunks(t)) == t`` exactly (the streaming contract). Used by
    :meth:`FakeLLMProvider.complete_stream` to emit a canned answer as deltas the
    way the real provider would.
    """
    if not text:
        return []
    # Keep each run of non-space + following spaces together so concatenation is
    # lossless (no token boundaries are invented or whitespace dropped).
    return re.findall(r"\S+\s*|\s+", text)


class FixtureNotFoundError(KeyError):
    """Raised when no canned response exists for an ``(agent, node)`` pair."""


class FakeLLMProvider(LLMProvider):
    """Deterministic, offline :class:`LLMProvider` for unit tests.

    Parameters
    ----------
    recorder:
        Where call records go (default: :class:`NullLLMCallRecorder`). Pass an
        :class:`InMemoryLLMCallRecorder` to inspect recorded rows.
    fail_on:
        ``(agent, node)`` pairs whose calls raise the *default* per-method type:
        ``complete``/``embed`` raise ``RuntimeError``; ``complete_structured``
        raises :class:`StructuredOutputError` (so error-path tests see the
        documented structured-output failure type).
    fail_with:
        ``{(agent, node): ExceptionType}`` — raise an *injected* exception type
        for that node (takes precedence over ``fail_on``). The type is
        instantiated with a descriptive message and raised by whichever method is
        called. Use this to exercise P2.6's retry/fail-fast dispatch by injecting
        :class:`LLMRetryableError` / :class:`LLMTerminalError` /
        :class:`StructuredOutputError`.
    completions / structured:
        Optional in-memory overrides for the fixture maps (keyed by
        ``'<agent>::<node>'``), letting a test inject responses without touching
        files. When omitted, the on-disk fixtures are loaded.
    delays:
        ``{(agent, node): seconds}`` — ``await asyncio.sleep(seconds)`` before that
        node's call returns, so a test can make one node BLOCK longer than a tiny
        soft-timeout budget and exercise the worker's timeout self-heal (CRITICAL
        C1) deterministically, with no real slow LLM. Applied by whichever method
        (``complete`` / ``complete_structured`` / ``embed``) the node calls, AFTER
        the failure hooks (a node can't both fail and block).
    """

    def __init__(
        self,
        *,
        recorder: LLMCallRecorder | None = None,
        fail_on: Iterable[tuple[str, str]] | None = None,
        fail_with: dict[tuple[str, str], type[Exception]] | None = None,
        completions: dict[str, str] | None = None,
        structured: dict[str, dict[str, object]] | None = None,
        delays: dict[tuple[str, str], float] | None = None,
    ) -> None:
        self._recorder: LLMCallRecorder = recorder or NullLLMCallRecorder()
        self._fail_on: set[tuple[str, str]] = set(fail_on or set())
        self._fail_with: dict[tuple[str, str], type[Exception]] = dict(fail_with or {})
        self._delays: dict[tuple[str, str], float] = dict(delays or {})
        # Per-(agent, node) record of the ``max_tokens`` argument the LAST
        # ``complete``/``complete_structured`` call for that node received (the
        # value is identical across runs of one node). Lets a test assert the
        # ingestion graph passes an explicit token budget (CRITICAL 2) — None
        # would mean the call left the budget unset (truncation risk on gpt-5).
        self.max_tokens_seen: dict[tuple[str, str], int | None] = {}
        # Likewise the ``reasoning_effort`` argument the LAST call for that node
        # received (None when unset). Lets a test assert rerank passes the
        # gpt-5-family latency lever (reasoning_effort="minimal", §6.3.3 / P3.6).
        self.reasoning_effort_seen: dict[tuple[str, str], str | None] = {}
        self._completions: dict[str, object] = (
            dict(completions) if completions is not None else _load_fixture(_COMPLETIONS_FILE)
        )
        self._structured: dict[str, object] = (
            dict(structured) if structured is not None else _load_fixture(_STRUCTURED_FILE)
        )

    # -- helpers -------------------------------------------------------------

    def _should_fail(self, ctx: LLMCallContext) -> bool:
        return (ctx.agent, ctx.node) in self._fail_on

    def _raise_injected(self, ctx: LLMCallContext, method: str) -> None:
        """Raise the ``fail_with`` exception type for this node, if any.

        Lets a test drive P2.6's retry-vs-fail-fast dispatch by injecting the
        exact provider error type (retryable / terminal / structured) for a
        given ``(agent, node)`` regardless of which method is called.
        """
        exc_type = self._fail_with.get((ctx.agent, ctx.node))
        if exc_type is not None:
            raise exc_type(
                f"FakeLLMProvider injected {exc_type.__name__} on {method} for "
                f"agent={ctx.agent} node={ctx.node}"
            )

    async def _maybe_delay(self, ctx: LLMCallContext) -> None:
        """Sleep this node's injected ``delays`` duration, if any (timeout tests).

        Lets a test make one node block longer than a tiny soft-timeout budget so
        the worker's per-document soft timeout fires and self-heals (CRITICAL C1),
        with no real slow LLM. A real ``asyncio.sleep`` so the enclosing
        ``asyncio.timeout`` cancels it exactly as it would a real overrunning call.
        """
        delay = self._delays.get((ctx.agent, ctx.node))
        if delay:
            await asyncio.sleep(delay)

    async def _record(
        self,
        *,
        ctx: LLMCallContext,
        model: str,
        prompt_tokens: int,
        completion_tokens: int,
    ) -> None:
        """Record a realistic ``LLMCallRecord`` (deterministic latency_ms=0)."""
        record = LLMCallRecord(
            trace_id=ctx.trace_id,
            agent=ctx.agent,
            node=ctx.node,
            model=model,
            prompt_tokens=prompt_tokens,
            completion_tokens=completion_tokens,
            cost_usd=compute_cost_usd(model, prompt_tokens, completion_tokens),
            latency_ms=0,
        )
        await self._recorder.record(record)

    @staticmethod
    def _estimate_tokens(*texts: str) -> int:
        """A stable, rough token estimate (word count) for recorded rows."""
        return sum(len(t.split()) for t in texts)

    # -- interface -----------------------------------------------------------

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
        self.max_tokens_seen[ctx.agent, ctx.node] = max_tokens
        self.reasoning_effort_seen[ctx.agent, ctx.node] = reasoning_effort
        self._raise_injected(ctx, "complete")
        if self._should_fail(ctx):
            raise RuntimeError(
                f"FakeLLMProvider scripted failure for agent={ctx.agent} node={ctx.node}"
            )
        await self._maybe_delay(ctx)
        key = _fixture_key(ctx.agent, ctx.node)
        if key not in self._completions:
            raise FixtureNotFoundError(
                f"No canned completion for {key!r}; add it to completions.json "
                "or pass completions=..."
            )
        text = str(self._completions[key])
        model = resolve_model(role)
        await self._record(
            ctx=ctx,
            model=model,
            prompt_tokens=self._estimate_tokens(system, prompt),
            completion_tokens=self._estimate_tokens(text),
        )
        return text

    async def complete_stream(
        self,
        *,
        role: ModelRole,
        system: str,
        prompt: str,
        ctx: LLMCallContext,
        max_tokens: int | None = None,
        reasoning_effort: str | None = None,
    ) -> AsyncIterator[str]:
        """Yield the canned completion for ``(agent, node)`` in word-sized chunks.

        The streaming counterpart of :meth:`complete`: looks up the same canned
        response, then yields it in small fragments (whitespace-preserving word
        chunks) so a test exercises the agent's token-accumulation path exactly as
        the real provider's deltas would. Honors the same ``fail_with`` / ``fail_on``
        / ``delays`` hooks and records ONE :class:`LLMCallRecord` after the stream is
        drained — identical attribution to a buffered call.
        """
        self.max_tokens_seen[ctx.agent, ctx.node] = max_tokens
        self.reasoning_effort_seen[ctx.agent, ctx.node] = reasoning_effort
        self._raise_injected(ctx, "complete_stream")
        if self._should_fail(ctx):
            raise RuntimeError(
                f"FakeLLMProvider scripted failure for agent={ctx.agent} node={ctx.node}"
            )
        await self._maybe_delay(ctx)
        key = _fixture_key(ctx.agent, ctx.node)
        if key not in self._completions:
            raise FixtureNotFoundError(
                f"No canned completion for {key!r}; add it to completions.json "
                "or pass completions=..."
            )
        text = str(self._completions[key])
        model = resolve_model(role)
        await self._record(
            ctx=ctx,
            model=model,
            prompt_tokens=self._estimate_tokens(system, prompt),
            completion_tokens=self._estimate_tokens(text),
        )
        for chunk in _stream_chunks(text):
            yield chunk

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
        self.max_tokens_seen[ctx.agent, ctx.node] = max_tokens
        self.reasoning_effort_seen[ctx.agent, ctx.node] = reasoning_effort
        self._raise_injected(ctx, "complete_structured")
        if self._should_fail(ctx):
            raise StructuredOutputError(
                f"FakeLLMProvider scripted structured-output failure for "
                f"agent={ctx.agent} node={ctx.node}"
            )
        await self._maybe_delay(ctx)
        key = _fixture_key(ctx.agent, ctx.node)
        if key not in self._structured:
            raise FixtureNotFoundError(
                f"No canned structured payload for {key!r}; add it to "
                "structured.json or pass structured=..."
            )
        payload = self._structured[key]
        try:
            obj = schema.model_validate(payload)
        except ValidationError as exc:
            raise StructuredOutputError(
                f"Canned payload for {key!r} does not validate against {schema.__name__}: {exc}"
            ) from exc
        model = resolve_model(role)
        await self._record(
            ctx=ctx,
            model=model,
            prompt_tokens=self._estimate_tokens(system, prompt),
            completion_tokens=self._estimate_tokens(json.dumps(payload)),
        )
        return obj

    async def embed(
        self,
        *,
        texts: list[str],
        ctx: LLMCallContext,
        role: ModelRole = ModelRole.EMBEDDING,
    ) -> list[list[float]]:
        self._raise_injected(ctx, "embed")
        if self._should_fail(ctx):
            raise RuntimeError(
                f"FakeLLMProvider scripted embed failure for agent={ctx.agent} node={ctx.node}"
            )
        await self._maybe_delay(ctx)
        vectors = [self._pseudo_embedding(text) for text in texts]
        model = resolve_model(role)
        await self._record(
            ctx=ctx,
            model=model,
            prompt_tokens=self._estimate_tokens(*texts),
            completion_tokens=0,
        )
        return vectors

    # -- deterministic embedding ---------------------------------------------

    @staticmethod
    def _pseudo_embedding(text: str) -> list[float]:
        """A stable, L2-normalized 1536-float vector derived from ``text``.

        Seeds a PRNG with the SHA-256 digest of the text so the same string
        always yields the same vector (across runs and processes) and different
        strings yield different vectors. No API, no cost, stdlib only.
        """
        seed = int.from_bytes(hashlib.sha256(text.encode("utf-8")).digest(), "big")
        rng = random.Random(seed)
        vec = [rng.gauss(0.0, 1.0) for _ in range(EMBEDDING_DIMENSIONS)]
        norm = math.sqrt(sum(component * component for component in vec))
        if norm == 0.0:  # astronomically unlikely; guard against div-by-zero
            return vec
        return [component / norm for component in vec]


__all__ = ["FakeLLMProvider", "FixtureNotFoundError"]
