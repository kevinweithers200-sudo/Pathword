"""Structured-output schema for ``alert_agent.score_severity`` (§4.6).

Matching is deterministic (no LLM); the LLM only ADJUSTS how loudly a matched rule
fires, and never below the rule's ``min_severity`` floor.
"""

from __future__ import annotations

from typing import Literal

from pydantic import BaseModel, Field


class SeverityScore(BaseModel):
    """gpt-5-mini severity assessment for an alerting subject (§4.6)."""

    severity: Literal["low", "medium", "high", "critical"] = Field(
        ...,
        description="Business significance: low=noise, medium=watch, high=act soon, critical=now.",
    )
    rationale: str = Field(..., max_length=300, description="One sentence on why this severity.")


__all__ = ["SeverityScore"]
