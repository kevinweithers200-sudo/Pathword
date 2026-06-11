"""LLM provider package — the only code allowed to talk to OpenAI (§3.7).

Public surface:

- The interface and recording seam (:mod:`app.llm.provider`).
- The model-name/price registry (:mod:`app.llm.models`).
- :func:`get_provider` — the factory agents call to obtain the configured
  provider singleton.

Nothing outside this package may import the OpenAI SDK or mention a model name.
A CI lint rule enforces that model-name literals live only in
``app/llm/models.py``.
"""

from __future__ import annotations

from app.llm.models import (
    EMBEDDING_DIMENSIONS,
    MODEL_REGISTRY,
    PRICE_TABLE,
    ModelPrice,
    ModelRole,
    compute_cost_usd,
    resolve_model,
)
from app.llm.provider import (
    InMemoryLLMCallRecorder,
    LLMCallContext,
    LLMCallRecord,
    LLMCallRecorder,
    LLMProvider,
    LLMProviderError,
    LLMRetryableError,
    LLMTerminalError,
    NullLLMCallRecorder,
    SqlAlchemyLLMCallRecorder,
    StructuredOutputError,
)

# Process-wide provider singleton, created on first ``get_provider()`` call.
_provider: LLMProvider | None = None


def get_provider(recorder: LLMCallRecorder | None = None) -> LLMProvider:
    """Return the configured :class:`LLMProvider` singleton (§3.7 factory).

    Reads ``LLM_PROVIDER`` from settings (``openai`` is the only MVP value) and
    constructs the matching provider once. ``recorder`` is the
    :class:`LLMCallRecorder` the provider writes ``llm_calls`` rows through;
    production wires :class:`SqlAlchemyLLMCallRecorder`. The OpenAI SDK is
    imported lazily so importing this package (e.g. for the model registry)
    never pulls in the SDK.
    """
    global _provider
    if _provider is None:
        from app.core.config import get_settings

        provider_name = get_settings().llm_provider.lower()
        if provider_name == "openai":
            from app.llm.openai_provider import OpenAIProvider

            _provider = OpenAIProvider(recorder=recorder)
        else:
            raise ValueError(
                f"Unknown LLM_PROVIDER={provider_name!r}; 'openai' is the only "
                "supported value in the MVP."
            )
    return _provider


def reset_provider() -> None:
    """Drop the cached singleton (test helper; not used in production)."""
    global _provider
    _provider = None


__all__ = [
    # factory
    "get_provider",
    "reset_provider",
    # interface + recorders
    "LLMProvider",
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
    # registry
    "ModelRole",
    "MODEL_REGISTRY",
    "PRICE_TABLE",
    "ModelPrice",
    "EMBEDDING_DIMENSIONS",
    "resolve_model",
    "compute_cost_usd",
]
