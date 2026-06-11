"""Unit tests for the OpenAI provider's error taxonomy (§3.7 / P2.6 contract).

Pure unit — no network. Two layers are covered:

1. :func:`app.llm.openai_provider._translate_openai_error` maps each ``openai``
   SDK exception onto :class:`LLMRetryableError` vs :class:`LLMTerminalError`.
2. A stubbed ``AsyncOpenAI`` injected into :class:`OpenAIProvider` proves that a
   raw ``openai`` exception raised by an API call surfaces as the *translated*
   provider error — no raw SDK exception escapes the provider — and that the
   structured truncation / empty-completion guards fire.
"""

from __future__ import annotations

from types import SimpleNamespace

import httpx
import openai
import pytest
from pydantic import BaseModel

from app.llm.models import ModelRole
from app.llm.openai_provider import _translate_openai_error
from app.llm.provider import (
    LLMCallContext,
    LLMRetryableError,
    LLMTerminalError,
    NullLLMCallRecorder,
    StructuredOutputError,
)

_TRACE = "11111111-2222-3333-4444-555555555555"


def _ctx(agent: str = "a", node: str = "n") -> LLMCallContext:
    return LLMCallContext(trace_id=_TRACE, agent=agent, node=node)


def _request() -> httpx.Request:
    return httpx.Request("POST", "https://api.openai.com/v1/chat/completions")


def _response(status: int, body: object | None = None) -> httpx.Response:
    return httpx.Response(status, request=_request())


# ---------------------------------------------------------------------------
# _translate_openai_error: per-type mapping.
# ---------------------------------------------------------------------------


def test_rate_limit_error_is_retryable() -> None:
    exc = openai.RateLimitError("rate limited", response=_response(429), body=None)
    out = _translate_openai_error(exc)
    assert isinstance(out, LLMRetryableError)
    assert out.status_code == 429
    assert "rate limited" in str(out)  # original message preserved


def test_api_timeout_error_is_retryable() -> None:
    exc = openai.APITimeoutError(request=_request())
    out = _translate_openai_error(exc)
    assert isinstance(out, LLMRetryableError)
    # No HTTP status for a timeout — but still classified, never dropped.
    assert out.status_code is None


def test_api_connection_error_is_retryable() -> None:
    exc = openai.APIConnectionError(message="connection reset", request=_request())
    out = _translate_openai_error(exc)
    assert isinstance(out, LLMRetryableError)


def test_internal_server_error_is_retryable() -> None:
    exc = openai.InternalServerError("boom", response=_response(500), body=None)
    out = _translate_openai_error(exc)
    assert isinstance(out, LLMRetryableError)
    assert out.status_code == 500


def test_generic_5xx_status_error_is_retryable() -> None:
    """A 503 APIStatusError (not one of the named types) falls back to retryable."""
    exc = openai.APIStatusError("service unavailable", response=_response(503), body=None)
    out = _translate_openai_error(exc)
    assert isinstance(out, LLMRetryableError)
    assert out.status_code == 503


def test_authentication_error_is_terminal() -> None:
    exc = openai.AuthenticationError("bad key", response=_response(401), body=None)
    out = _translate_openai_error(exc)
    assert isinstance(out, LLMTerminalError)
    assert out.status_code == 401


def test_permission_denied_error_is_terminal() -> None:
    exc = openai.PermissionDeniedError("nope", response=_response(403), body=None)
    out = _translate_openai_error(exc)
    assert isinstance(out, LLMTerminalError)
    assert out.status_code == 403


def test_not_found_error_is_terminal() -> None:
    """model_not_found (404) is terminal — retrying a bogus model never helps."""
    exc = openai.NotFoundError(
        "model_not_found", response=_response(404), body={"error": {"code": "model_not_found"}}
    )
    out = _translate_openai_error(exc)
    assert isinstance(out, LLMTerminalError)
    assert out.status_code == 404


def test_bad_request_error_is_terminal() -> None:
    exc = openai.BadRequestError("bad", response=_response(400), body=None)
    out = _translate_openai_error(exc)
    assert isinstance(out, LLMTerminalError)
    assert out.status_code == 400


def test_unprocessable_entity_error_is_terminal() -> None:
    exc = openai.UnprocessableEntityError("unprocessable", response=_response(422), body=None)
    out = _translate_openai_error(exc)
    assert isinstance(out, LLMTerminalError)
    assert out.status_code == 422


def test_generic_4xx_status_error_is_terminal() -> None:
    """An unenumerated 4xx (e.g. 418) falls back to terminal — fail fast."""
    exc = openai.APIStatusError("teapot", response=_response(418), body=None)
    out = _translate_openai_error(exc)
    assert isinstance(out, LLMTerminalError)
    assert out.status_code == 418


# ---------------------------------------------------------------------------
# Provider surfacing: a raw openai error becomes a translated provider error.
#
# Stubs raise from inside the API method, exactly where the real SDK would.
# ---------------------------------------------------------------------------


class _Label(BaseModel):
    label: str


def _provider_with_chat(parse=None, create=None):  # type: ignore[no-untyped-def]
    """Build an OpenAIProvider whose chat.completions methods are stubs."""
    from app.llm.openai_provider import OpenAIProvider

    async def _default_create(**kwargs):  # type: ignore[no-untyped-def]
        return SimpleNamespace(
            choices=[
                SimpleNamespace(
                    message=SimpleNamespace(content="ok"), finish_reason="stop"
                )
            ],
            usage=SimpleNamespace(prompt_tokens=1, completion_tokens=1, total_tokens=2),
        )

    completions = SimpleNamespace(
        parse=parse or (lambda **kw: None), create=create or _default_create
    )
    client = SimpleNamespace(
        chat=SimpleNamespace(completions=completions),
        embeddings=SimpleNamespace(),
    )
    return OpenAIProvider(recorder=NullLLMCallRecorder(), client=client)  # type: ignore[arg-type]


async def test_complete_surfaces_rate_limit_as_retryable() -> None:
    """openai.RateLimitError from complete() becomes LLMRetryableError, not raw."""

    async def _raise_rate_limit(**kwargs):  # type: ignore[no-untyped-def]
        raise openai.RateLimitError("rate limited", response=_response(429), body=None)

    provider = _provider_with_chat(create=_raise_rate_limit)
    with pytest.raises(LLMRetryableError) as ei:
        await provider.complete(role=ModelRole.SYNTHESIS, system="s", prompt="p", ctx=_ctx())
    assert ei.value.status_code == 429


async def test_complete_surfaces_not_found_as_terminal() -> None:
    """openai.NotFoundError from complete() becomes LLMTerminalError, not raw."""

    async def _raise_not_found(**kwargs):  # type: ignore[no-untyped-def]
        raise openai.NotFoundError("model_not_found", response=_response(404), body=None)

    provider = _provider_with_chat(create=_raise_not_found)
    with pytest.raises(LLMTerminalError) as ei:
        await provider.complete(role=ModelRole.EXTRACTION, system="s", prompt="p", ctx=_ctx())
    assert ei.value.status_code == 404


async def test_complete_structured_surfaces_not_found_as_terminal() -> None:
    async def _raise_not_found(**kwargs):  # type: ignore[no-untyped-def]
        raise openai.NotFoundError("model_not_found", response=_response(404), body=None)

    provider = _provider_with_chat(parse=_raise_not_found)
    with pytest.raises(LLMTerminalError):
        await provider.complete_structured(
            role=ModelRole.EXTRACTION, system="s", prompt="p", schema=_Label, ctx=_ctx()
        )


async def test_complete_structured_length_finish_becomes_structured_output_error() -> None:
    """LengthFinishReasonError from parse() becomes StructuredOutputError, not raw."""
    from openai.types.chat import ChatCompletion

    completion = ChatCompletion.model_validate(
        {
            "id": "cmpl-1",
            "object": "chat.completion",
            "created": 0,
            "model": "gpt-5-mini",
            "choices": [
                {
                    "index": 0,
                    "message": {"role": "assistant", "content": "{\"lab"},
                    "finish_reason": "length",
                }
            ],
        }
    )

    async def _raise_length(**kwargs):  # type: ignore[no-untyped-def]
        raise openai.LengthFinishReasonError(completion=completion)

    provider = _provider_with_chat(parse=_raise_length)
    with pytest.raises(StructuredOutputError) as ei:
        await provider.complete_structured(
            role=ModelRole.EXTRACTION, system="s", prompt="p", schema=_Label, ctx=_ctx()
        )
    assert "truncated" in str(ei.value).lower()


async def test_complete_structured_content_filter_becomes_structured_output_error() -> None:
    async def _raise_filter(**kwargs):  # type: ignore[no-untyped-def]
        raise openai.ContentFilterFinishReasonError()

    provider = _provider_with_chat(parse=_raise_filter)
    with pytest.raises(StructuredOutputError) as ei:
        await provider.complete_structured(
            role=ModelRole.EXTRACTION, system="s", prompt="p", schema=_Label, ctx=_ctx()
        )
    assert "content filter" in str(ei.value).lower()


# ---------------------------------------------------------------------------
# complete(): empty-content handling.
# ---------------------------------------------------------------------------


async def test_complete_empty_content_with_length_finish_raises_terminal() -> None:
    """Empty content + finish_reason=length is a loud terminal failure."""

    async def _empty_length(**kwargs):  # type: ignore[no-untyped-def]
        return SimpleNamespace(
            choices=[
                SimpleNamespace(message=SimpleNamespace(content=""), finish_reason="length")
            ],
            usage=SimpleNamespace(prompt_tokens=10, completion_tokens=64, total_tokens=74),
        )

    provider = _provider_with_chat(create=_empty_length)
    with pytest.raises(LLMTerminalError) as ei:
        await provider.complete(role=ModelRole.SYNTHESIS, system="s", prompt="p", ctx=_ctx())
    assert "finish_reason=length" in str(ei.value)


async def test_complete_empty_content_non_length_returns_empty_string() -> None:
    """A legitimately-short, non-truncated empty completion returns '' (no raise)."""

    async def _empty_stop(**kwargs):  # type: ignore[no-untyped-def]
        return SimpleNamespace(
            choices=[
                SimpleNamespace(message=SimpleNamespace(content=""), finish_reason="stop")
            ],
            usage=SimpleNamespace(prompt_tokens=5, completion_tokens=0, total_tokens=5),
        )

    provider = _provider_with_chat(create=_empty_stop)
    out = await provider.complete(role=ModelRole.SYNTHESIS, system="s", prompt="p", ctx=_ctx())
    assert out == ""
