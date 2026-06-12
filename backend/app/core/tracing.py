"""Optional Langfuse tracing for the agent graph (§12 Observability).

A thin, **no-op-by-default** seam. The tracer is enabled only when BOTH
``LANGFUSE_PUBLIC_KEY`` and ``LANGFUSE_SECRET_KEY`` are set AND the ``langfuse``
SDK imports cleanly; otherwise every call is a cheap no-op, so the platform runs
identically with or without Langfuse (NFR-10). Wired into
:func:`app.agents.graph_utils.node_handler`, which emits one span per node
(``<agent>.<node>``) carrying duration, status, and the run's ``trace_id`` so
spans from one agent run group under a single Langfuse trace.

Every interaction with the SDK is wrapped best-effort: a tracing fault must never
change agent behaviour or surface to the caller.
"""

from __future__ import annotations

from typing import Any

import structlog

from app.core.config import get_settings

logger = structlog.get_logger(__name__)


class _LangfuseTracer:
    """Lazily-built Langfuse client; a no-op when unconfigured or the SDK is absent."""

    def __init__(self) -> None:
        self._client: Any | None = None
        settings = get_settings()
        if not (settings.langfuse_public_key and settings.langfuse_secret_key):
            return
        try:
            from langfuse import Langfuse

            self._client = Langfuse(
                public_key=settings.langfuse_public_key,
                secret_key=settings.langfuse_secret_key,
                host=settings.langfuse_host or None,
            )
            logger.info("tracing.langfuse_enabled", host=settings.langfuse_host or "default")
        except Exception as exc:  # noqa: BLE001 — tracing must never break startup.
            logger.warning("tracing.langfuse_init_failed", error=str(exc))
            self._client = None

    @property
    def enabled(self) -> bool:
        return self._client is not None

    def record_node(
        self,
        *,
        agent: str,
        node: str,
        trace_id: str | None,
        duration_ms: int,
        status: str,
        error: str | None = None,
    ) -> None:
        """Emit one node span under the run's trace (best-effort; swallows all errors)."""
        if self._client is None:
            return
        try:
            trace = (
                self._client.trace(id=trace_id, name=agent)
                if trace_id
                else self._client.trace(name=agent)
            )
            trace.span(
                name=f"{agent}.{node}",
                metadata={"duration_ms": duration_ms, "status": status, "error": error},
            )
        except Exception as exc:  # noqa: BLE001
            logger.warning("tracing.record_node_failed", agent=agent, node=node, error=str(exc))


_tracer: _LangfuseTracer | None = None


def get_tracer() -> _LangfuseTracer:
    """Return the process-wide tracer (built once, no-op when unconfigured)."""
    global _tracer
    if _tracer is None:
        _tracer = _LangfuseTracer()
    return _tracer
