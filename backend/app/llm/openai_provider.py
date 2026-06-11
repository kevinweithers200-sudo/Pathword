"""OpenAI implementation of :class:`~app.llm.provider.LLMProvider` (§3.7, §12.5).

The only code in the backend that talks to the OpenAI SDK. It resolves a
:class:`ModelRole` to a concrete model via :func:`app.llm.models.resolve_model`
(no literal model strings live here), calls the modern ``openai`` v2
``AsyncOpenAI`` client, and — on every call — records exactly one ``llm_calls``
row through the injected :class:`~app.llm.provider.LLMCallRecorder`:

    start perf_counter
      -> OpenAI API call
      -> usage = response.usage (prompt/completion tokens)
      -> cost  = compute_cost_usd(resolved_model, ...)
      -> recorder.record(LLMCallRecord(...))   # latency_ms from perf_counter

``complete_structured`` uses the SDK's native strict structured-output support
(``chat.completions.parse`` with ``response_format=<pydantic schema>``), which
enforces a strict ``json_schema`` and returns a parsed Pydantic instance; a
refusal or parse failure is surfaced as :class:`StructuredOutputError`.

Note on the reasoning-model family the registry currently points to: those
models use ``max_completion_tokens`` (not ``max_tokens``) and only accept the
default sampling temperature, so this provider does not set ``temperature`` and
maps a caller's ``max_tokens`` opt onto ``max_completion_tokens``.
"""

from __future__ import annotations

import time
from typing import TYPE_CHECKING

from openai import AsyncOpenAI

from app.core.config import get_settings
from app.core.logging import get_logger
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
    from openai.types import CompletionUsage

_logger = get_logger(__name__)


class OpenAIProvider(LLMProvider):
    """Production :class:`LLMProvider` backed by OpenAI's async SDK.

    Construct with an :class:`LLMCallRecorder`; if none is given a
    :class:`NullLLMCallRecorder` is used so the provider is usable in a DB-less
    smoke. The API key is read from :class:`app.core.config.Settings` unless an
    explicit ``client`` is injected (handy for tests).
    """

    def __init__(
        self,
        *,
        recorder: LLMCallRecorder | None = None,
        client: AsyncOpenAI | None = None,
    ) -> None:
        self._recorder: LLMCallRecorder = recorder or NullLLMCallRecorder()
        if client is not None:
            self._client = client
        else:
            settings = get_settings()
            self._client = AsyncOpenAI(api_key=settings.openai_api_key)

    # -- recording -----------------------------------------------------------

    async def _record(
        self,
        *,
        ctx: LLMCallContext,
        model: str,
        prompt_tokens: int,
        completion_tokens: int,
        started: float,
    ) -> None:
        """Assemble and hand off one ``llm_calls`` record.

        Latency is the monotonic elapsed time since ``started``
        (``time.perf_counter``), never wall-clock. Recording failures are logged
        but swallowed — telemetry must never break a user request (§5.3).
        """
        latency_ms = int((time.perf_counter() - started) * 1000)
        cost_usd = compute_cost_usd(model, prompt_tokens, completion_tokens)
        record = LLMCallRecord(
            trace_id=ctx.trace_id,
            agent=ctx.agent,
            node=ctx.node,
            model=model,
            prompt_tokens=prompt_tokens,
            completion_tokens=completion_tokens,
            cost_usd=cost_usd,
            latency_ms=latency_ms,
        )
        try:
            await self._recorder.record(record)
        except Exception:  # noqa: BLE001 — telemetry is best-effort
            _logger.warning(
                "llm_call.record_failed",
                agent=ctx.agent,
                node=ctx.node,
                model=model,
            )

    @staticmethod
    def _usage_tokens(usage: CompletionUsage | None) -> tuple[int, int]:
        """Extract ``(prompt_tokens, completion_tokens)`` from a chat usage block.

        Falls back to ``0`` if the API omitted usage (it should not), and derives
        completion tokens from ``total_tokens - prompt_tokens`` if only the total
        is present.
        """
        if usage is None:
            return 0, 0
        prompt = usage.prompt_tokens or 0
        completion = usage.completion_tokens
        if completion is None:
            total = usage.total_tokens or 0
            completion = max(total - prompt, 0)
        return prompt, completion

    # -- interface -----------------------------------------------------------

    async def complete(
        self,
        *,
        role: ModelRole,
        system: str,
        prompt: str,
        ctx: LLMCallContext,
        **opts: object,
    ) -> str:
        model = resolve_model(role)
        max_tokens = opts.get("max_tokens")
        started = time.perf_counter()
        response = await self._client.chat.completions.create(
            model=model,
            messages=[
                {"role": "system", "content": system},
                {"role": "user", "content": prompt},
            ],
            max_completion_tokens=max_tokens if isinstance(max_tokens, int) else None,
        )
        prompt_tokens, completion_tokens = self._usage_tokens(response.usage)
        await self._record(
            ctx=ctx,
            model=model,
            prompt_tokens=prompt_tokens,
            completion_tokens=completion_tokens,
            started=started,
        )
        return response.choices[0].message.content or ""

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
        model = resolve_model(role)
        max_tokens = opts.get("max_tokens")
        started = time.perf_counter()
        completion = await self._client.chat.completions.parse(
            model=model,
            messages=[
                {"role": "system", "content": system},
                {"role": "user", "content": prompt},
            ],
            response_format=schema,
            max_completion_tokens=max_tokens if isinstance(max_tokens, int) else None,
        )
        prompt_tokens, completion_tokens = self._usage_tokens(completion.usage)
        await self._record(
            ctx=ctx,
            model=model,
            prompt_tokens=prompt_tokens,
            completion_tokens=completion_tokens,
            started=started,
        )
        message = completion.choices[0].message
        if message.refusal:
            raise StructuredOutputError(
                f"Model refused structured output for "
                f"agent={ctx.agent} node={ctx.node}: {message.refusal}"
            )
        parsed = message.parsed
        if parsed is None:
            raise StructuredOutputError(
                f"Model returned no parseable structured output for "
                f"agent={ctx.agent} node={ctx.node} (schema={schema.__name__})."
            )
        return parsed

    async def embed(
        self,
        *,
        texts: list[str],
        ctx: LLMCallContext,
        role: ModelRole = ModelRole.EMBEDDING,
    ) -> list[list[float]]:
        model = resolve_model(role)
        started = time.perf_counter()
        response = await self._client.embeddings.create(model=model, input=texts)
        # Embeddings bill only prompt tokens; completion is always 0.
        prompt_tokens = response.usage.prompt_tokens if response.usage else 0
        await self._record(
            ctx=ctx,
            model=model,
            prompt_tokens=prompt_tokens,
            completion_tokens=0,
            started=started,
        )
        # The API returns items with an ``index``; sort to guarantee input order.
        ordered = sorted(response.data, key=lambda item: item.index)
        vectors: list[list[float]] = []
        for item in ordered:
            if len(item.embedding) != EMBEDDING_DIMENSIONS:
                raise ValueError(
                    f"Expected {EMBEDDING_DIMENSIONS}-dim embedding from {model}, "
                    f"got {len(item.embedding)}."
                )
            vectors.append(list(item.embedding))
        return vectors


__all__ = ["OpenAIProvider"]
