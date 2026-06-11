"""Shared agent-state types used by every graph (Section 4.0).

These are the cross-agent value types referenced by more than one agent's state
schema. Per-agent state ``TypedDict``s (e.g. ``IngestionState``) live in their
own agent module; only the genuinely shared shapes live here so a change to
``NodeError`` (the failure record every agent appends to ``state["errors"]``)
ripples to all agents from one place.
"""

from __future__ import annotations

from datetime import UTC, datetime
from typing import Literal, TypedDict


class NodeError(TypedDict):
    """One failure record appended to ``state["errors"]`` by any node (§4.0).

    ``error_type`` drives the agent's error edge: ``"permanent"`` routes a
    *structural* node to its failure terminal and is logged-then-skipped by an
    *enrichment* node (Section 4.1 failure handling). ``"transient"`` is recorded
    for observability when a node ultimately succeeds after retries (it is not a
    routing signal — a transient failure that exhausts retries is reclassified
    ``"permanent"`` by the caller).
    """

    node: str
    error_type: Literal["transient", "permanent"]
    message: str
    attempt: int
    occurred_at: str  # UTC ISO-8601


def make_node_error(
    *,
    node: str,
    message: str,
    error_type: Literal["transient", "permanent"] = "permanent",
    attempt: int = 1,
) -> NodeError:
    """Build a :class:`NodeError` stamped with the current UTC ISO-8601 time."""
    return NodeError(
        node=node,
        error_type=error_type,
        message=message,
        attempt=attempt,
        occurred_at=datetime.now(UTC).isoformat(),
    )


__all__ = ["NodeError", "make_node_error"]
