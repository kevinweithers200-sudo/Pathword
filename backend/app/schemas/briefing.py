"""Structured-output schemas for ``summarization_agent`` (§4.3).

The expensive map work (label + summarize each story cluster) is persona-independent
and runs once; only :class:`BriefingComposition` fans out per persona, so the three
variants always agree on the facts (§4.3 decision).
"""

from __future__ import annotations

from pydantic import BaseModel, Field


class ClusterLabel(BaseModel):
    """gpt-5-mini name for one document cluster (§4.3 cluster node)."""

    headline: str = Field(..., description="A short story headline naming the cluster.")
    dominant_topic: str = Field(..., description="The dominant topic of the cluster, one phrase.")


class FactBullet(BaseModel):
    """One fact bullet tagged with the documents it came from."""

    text: str = Field(
        ..., description="A single factual bullet, grounded in the cluster's documents."
    )
    source_document_ids: list[str] = Field(
        default_factory=list, description="UUIDs of the documents this bullet is drawn from."
    )


class SectionSummary(BaseModel):
    """gpt-5-mini summary of one cluster — a briefing section (§4.3)."""

    headline: str = Field(..., description="The section headline.")
    bullets: list[FactBullet] = Field(..., min_length=1, max_length=5)


class BriefingComposition(BaseModel):
    """gpt-5 persona-specific briefing body (§4.3 compose node)."""

    headline: str = Field(..., description="The briefing title for this persona.")
    body_markdown: str = Field(
        ..., description="The full briefing in markdown, grounded in the sections."
    )


__all__ = ["ClusterLabel", "FactBullet", "SectionSummary", "BriefingComposition"]
