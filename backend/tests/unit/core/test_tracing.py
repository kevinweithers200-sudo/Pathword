"""Unit test for the optional Langfuse tracer (§12).

Asserts the default (no keys configured) path is a clean no-op — the seam must
never throw or require Langfuse to be present.
"""

from __future__ import annotations

from app.core import tracing


def test_tracer_is_noop_when_unconfigured() -> None:
    tracer = tracing.get_tracer()
    # No LANGFUSE_* keys in the test settings → disabled.
    assert tracer.enabled is False
    # Recording a span is a no-op and never raises.
    tracer.record_node(
        agent="research_agent", node="rewrite_query", trace_id="t", duration_ms=5, status="ok"
    )
    tracer.record_node(
        agent="x", node="y", trace_id=None, duration_ms=1, status="error", error="boom"
    )
