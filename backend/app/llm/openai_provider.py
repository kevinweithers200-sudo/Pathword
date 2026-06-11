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
refusal, parse failure, or truncation/content-filter is surfaced as
:class:`StructuredOutputError`.

Error taxonomy (the §3.7 contract P2.6's ``graph_utils`` depends on). This module
is the *only* place the ``openai`` SDK is imported, so it is also the only place
that knows OpenAI's exception types. Every API call is wrapped so that an
``openai.OpenAIError`` is translated — by :func:`_translate_openai_error` — into
the provider-neutral taxonomy from :mod:`app.llm.provider`:
:class:`LLMRetryableError` (429 / timeout / connection / 5xx → P2.6 retries) or
:class:`LLMTerminalError` (auth / permission / unknown model / 4xx → P2.6 fails
fast). No raw ``openai`` exception ever escapes this layer.

Note on the reasoning-model family the registry currently points to: those
models use ``max_completion_tokens`` (not ``max_tokens``) and only accept the
default sampling temperature, so this provider does not set ``temperature`` and
maps a caller's ``max_tokens`` argument onto ``max_completion_tokens``. They also
accept a ``reasoning_effort`` (``minimal`` / ``low`` / ``medium`` / ``high``)
that sizes the hidden reasoning budget and is the dominant latency lever for the
gpt-5 family; this provider forwards a caller's ``reasoning_effort`` to the
``chat.completions`` call ONLY when set (a ``None`` leaves the param off so the
model default applies and non-reasoning models are unaffected).
"""

from __future__ import annotations

import time
from typing import TYPE_CHECKING, cast

import openai
from openai import AsyncOpenAI, Omit, omit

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
    LLMProviderError,
    LLMRetryableError,
    LLMTerminalError,
    NullLLMCallRecorder,
    StructuredOutputError,
)

if TYPE_CHECKING:
    from collections.abc import AsyncIterator

    from openai.types import CompletionUsage, ReasoningEffort

_logger = get_logger(__name__)


def _reasoning_effort_arg(reasoning_effort: str | None) -> ReasoningEffort | Omit:
    """Map a caller's ``reasoning_effort`` to the SDK's ``reasoning_effort`` arg.

    A ``None`` (or empty) becomes ``openai.omit`` — the SDK's "unset" sentinel,
    which drops the param from the request body so the model default applies and
    non-reasoning models are unaffected. A set value (``minimal`` / ``low`` /
    ``medium`` / ``high`` for the gpt-5 family) is forwarded as-is; the provider
    ABC types it loosely as ``str`` so the cast pins it to the SDK literal without
    importing the literal type at runtime.
    """
    if not reasoning_effort:
        return omit
    return cast("ReasoningEffort", reasoning_effort)


# A sane default per-request timeout. P2.6's graph_utils owns retry/backoff, so
# the SDK does no retrying of its own (``max_retries=0``); this caps a single
# attempt so a hung request fails (as a retryable timeout) instead of stalling.
_DEFAULT_TIMEOUT_SECONDS = 60.0


def _translate_openai_error(exc: openai.OpenAIError) -> LLMProviderError:
    """Map an ``openai`` SDK exception onto the provider error taxonomy (§3.7).

    Confines OpenAI's exception types to this module. The original message and
    (where the SDK exposes one) HTTP status are preserved on the wrapped error so
    a failure is still debuggable.

    Retryable (transient — P2.6 retries with backoff): rate limit (429), request
    timeout, connection error, internal server error, and any ``APIStatusError``
    with ``status_code >= 500``.

    Terminal (permanent — P2.6 fails fast): authentication, permission denied,
    not-found (``model_not_found``), bad request, unprocessable entity, and any
    other non-5xx ``APIStatusError`` (4xx). Anything unrecognized defaults to
    terminal — we would rather fail fast than retry a fault we do not understand.
    """
    status_code = getattr(exc, "status_code", None)
    message = getattr(exc, "message", None) or str(exc)
    detail = f"openai {type(exc).__name__}: {message}"

    # Retryable: explicit transient SDK types. APITimeoutError is a subclass of
    # APIConnectionError, so the single APIConnectionError check covers both.
    if isinstance(
        exc,
        (
            openai.RateLimitError,
            openai.APITimeoutError,
            openai.APIConnectionError,
            openai.InternalServerError,
        ),
    ):
        return LLMRetryableError(detail, status_code=status_code)

    # Terminal: explicit permanent SDK types.
    if isinstance(
        exc,
        (
            openai.AuthenticationError,
            openai.PermissionDeniedError,
            openai.NotFoundError,
            openai.BadRequestError,
            openai.UnprocessableEntityError,
        ),
    ):
        return LLMTerminalError(detail, status_code=status_code)

    # Status-coded fallback for any other APIStatusError: 5xx retryable, else
    # terminal (4xx and anything unexpected).
    if isinstance(status_code, int):
        if status_code >= 500:
            return LLMRetryableError(detail, status_code=status_code)
        return LLMTerminalError(detail, status_code=status_code)

    # No status (e.g. a non-status OpenAIError we did not enumerate): fail fast.
    return LLMTerminalError(detail, status_code=status_code)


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
            # max_retries=0: P2.6's graph_utils owns retry/backoff, so the SDK
            # must NOT silently retry — otherwise it would inflate observed
            # latency and hide attempts (the recorder writes one llm_calls row
            # per actual attempt). timeout caps a single attempt.
            self._client = AsyncOpenAI(
                api_key=settings.openai_api_key,
                timeout=_DEFAULT_TIMEOUT_SECONDS,
                max_retries=0,
            )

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
        max_tokens: int | None = None,
        reasoning_effort: str | None = None,
    ) -> str:
        model = resolve_model(role)
        started = time.perf_counter()
        try:
            response = await self._client.chat.completions.create(
                model=model,
                messages=[
                    {"role": "system", "content": system},
                    {"role": "user", "content": prompt},
                ],
                max_completion_tokens=max_tokens,
                # Forward the reasoning budget ONLY when the caller set it: a None
                # maps to ``openai.omit`` so the param is left out of the request
                # body (model default) and non-reasoning models are unaffected. The
                # gpt-5 family accepts minimal/low/medium/high.
                reasoning_effort=_reasoning_effort_arg(reasoning_effort),
            )
        except openai.OpenAIError as e:
            raise _translate_openai_error(e) from e
        prompt_tokens, completion_tokens = self._usage_tokens(response.usage)
        await self._record(
            ctx=ctx,
            model=model,
            prompt_tokens=prompt_tokens,
            completion_tokens=completion_tokens,
            started=started,
        )
        choice = response.choices[0]
        content = choice.message.content
        if not content:
            # A reasoning model can spend the whole budget on reasoning and
            # return empty content. Always surface it loudly; if it was truncated
            # (finish_reason=length) fail hard — persisting an empty summary is
            # worse than a loud failure. A legitimately-short, non-truncated
            # completion still returns normally (as "").
            finish_reason = getattr(choice, "finish_reason", None)
            _logger.warning(
                "llm_call.empty_content",
                agent=ctx.agent,
                node=ctx.node,
                model=model,
                finish_reason=finish_reason,
                completion_tokens=completion_tokens,
            )
            if finish_reason == "length":
                raise LLMTerminalError(
                    "completion empty: finish_reason=length — increase "
                    "max_tokens / reasoning budget "
                    f"(agent={ctx.agent} node={ctx.node} model={model})"
                )
        return content or ""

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
        """Stream the completion deltas, recording ONE ``llm_calls`` row at the end.

        Uses the chat-completions streaming API (``stream=True``) with
        ``stream_options={"include_usage": True}`` so the terminal chunk carries the
        accumulated ``usage`` block — the same prompt/completion token counts a
        non-streamed call records. Yields each non-empty content delta as it arrives
        (for SSE ``token`` events, §7.5.2); after the stream is exhausted it records
        the call (latency from the monotonic clock spanning the whole stream). A
        mid-stream ``openai.OpenAIError`` is translated by the shared error taxonomy.
        """
        model = resolve_model(role)
        started = time.perf_counter()
        usage: CompletionUsage | None = None
        accumulated: list[str] = []
        finish_reason: str | None = None
        try:
            stream = await self._client.chat.completions.create(
                model=model,
                messages=[
                    {"role": "system", "content": system},
                    {"role": "user", "content": prompt},
                ],
                max_completion_tokens=max_tokens,
                reasoning_effort=_reasoning_effort_arg(reasoning_effort),
                stream=True,
                # Ask for the usage block on the final (otherwise empty-choice) chunk
                # so a streamed call records the same token counts as a buffered one.
                stream_options={"include_usage": True},
            )
            async for chunk in stream:
                # The terminal usage-only chunk has an empty ``choices`` list; capture
                # its usage and skip. Content chunks carry exactly one choice.
                if chunk.usage is not None:
                    usage = chunk.usage
                if not chunk.choices:
                    continue
                # Track the last non-None finish_reason so the empty-stream guard
                # below can name WHY nothing was emitted (e.g. "length" → the budget
                # was spent on hidden reasoning).
                chunk_finish = chunk.choices[0].finish_reason
                if chunk_finish is not None:
                    finish_reason = chunk_finish
                delta = chunk.choices[0].delta.content
                if delta:
                    accumulated.append(delta)
                    yield delta
            # Empty/whitespace-only stream guard. Stricter than ``complete()``'s
            # guard: ``complete()`` only fails on ``finish_reason=length`` and returns
            # "" for an empty+stop completion, whereas here — for the streamed grounded
            # generation — an empty answer is a model failure on ANY finish_reason
            # (empty+length OR empty+stop), because an empty grounded answer must never
            # reach the agent as a silent success (it would ship marked "verified"). A
            # reasoning model can spend the WHOLE budget on hidden reasoning and emit
            # zero visible content, so surface it as a terminal error regardless of
            # finish_reason. The ``finally`` below still records the ``llm_calls`` row
            # for the spent tokens.
            if not "".join(accumulated).strip():
                completion_tokens = self._usage_tokens(usage)[1]
                _logger.warning(
                    "llm_call.empty_content",
                    agent=ctx.agent,
                    node=ctx.node,
                    model=model,
                    finish_reason=finish_reason,
                    completion_tokens=completion_tokens,
                    streamed=True,
                )
                raise LLMTerminalError(
                    f"streamed completion empty: finish_reason={finish_reason} — "
                    "increase max_tokens / reasoning budget "
                    f"(agent={ctx.agent} node={ctx.node} model={model})"
                )
        except openai.OpenAIError as e:
            raise _translate_openai_error(e) from e
        finally:
            # Record even on a mid-stream failure so partial spend is still attributed
            # (telemetry is best-effort and never raises out of _record).
            prompt_tokens, completion_tokens = self._usage_tokens(usage)
            await self._record(
                ctx=ctx,
                model=model,
                prompt_tokens=prompt_tokens,
                completion_tokens=completion_tokens,
                started=started,
            )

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
        model = resolve_model(role)
        started = time.perf_counter()
        try:
            completion = await self._client.chat.completions.parse(
                model=model,
                messages=[
                    {"role": "system", "content": system},
                    {"role": "user", "content": prompt},
                ],
                response_format=schema,
                max_completion_tokens=max_tokens,
                # Forward the reasoning budget ONLY when set (see ``complete``):
                # rerank passes "minimal" to cut gpt-5-mini latency for the NFR-3
                # chat budget. ``openai.omit`` for a None leaves the param out of the
                # request body (model default), so non-reasoning models are
                # unaffected — the SDK's own "unset" sentinel, not an empty value.
                reasoning_effort=_reasoning_effort_arg(reasoning_effort),
            )
        except openai.LengthFinishReasonError as e:
            # The model truncated before completing the JSON — .parse() raises
            # this (an OpenAIError subclass) BEFORE returning. Surface as the
            # structured-output failure, not a raw SDK error.
            raise StructuredOutputError(
                "structured output truncated: increase max_tokens / reasoning "
                f"budget (agent={ctx.agent} node={ctx.node} schema={schema.__name__})"
            ) from e
        except openai.ContentFilterFinishReasonError as e:
            # The response was content-filtered — also raised by .parse() before
            # returning. Surface as a structured-output failure.
            raise StructuredOutputError(
                "structured output blocked by content filter "
                f"(agent={ctx.agent} node={ctx.node} schema={schema.__name__})"
            ) from e
        except openai.OpenAIError as e:
            raise _translate_openai_error(e) from e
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
        try:
            response = await self._client.embeddings.create(model=model, input=texts)
        except openai.OpenAIError as e:
            raise _translate_openai_error(e) from e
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
