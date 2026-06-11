"""Structured-output schemas for ``intelligence_agent`` (§4.4).

The ``ImpactAssessment`` is the most consequential gpt-5 schema in the system: a
grounded strategic assessment of one high-signal event, where every rationale claim
must cite a ``chunk_id`` or ``event_id`` it was built from. ``RecommendationSet`` turns
that assessment into 3-5 grounded, role-owned actions.
"""

from __future__ import annotations

from typing import Literal

from pydantic import BaseModel, Field

Pillar = Literal["market_awareness", "competitive_intel", "decision_support", "roadmap"]
ImpactLevel = Literal["low", "medium", "high", "critical"]
TimeHorizon = Literal["near", "mid", "long"]
OwnerRole = Literal["analyst", "product_manager", "executive"]
Urgency = Literal["now", "quarter", "monitor"]


class GroundedClaim(BaseModel):
    """One claim plus the context ids it is grounded in (§4.4)."""

    claim: str = Field(..., description="A single factual or analytic claim.")
    source_chunk_ids: list[str] = Field(
        default_factory=list,
        description="UUIDs of the evidence chunks (from CONTEXT) supporting the claim.",
    )
    source_event_ids: list[str] = Field(
        default_factory=list,
        description="UUIDs of the related events supporting the claim.",
    )


class ImpactAssessment(BaseModel):
    """gpt-5 strategic impact assessment of one event (§4.4)."""

    affected_pillars: list[Pillar] = Field(
        ..., description="Which capability pillars this event affects."
    )
    impact_areas: list[str] = Field(
        default_factory=list,
        max_length=5,
        description="Concrete impact areas, e.g. 'payments share', 'regulatory exposure'.",
    )
    impact_level: ImpactLevel = Field(
        ...,
        description="low: minor/noise; medium: watch; high: act this quarter; critical: act now.",
    )
    time_horizon: TimeHorizon = Field(
        ..., description="near (<90 days), mid (<1 year), long (beyond 1 year)."
    )
    confidence: float = Field(..., ge=0.0, le=1.0)
    rationale: list[GroundedClaim] = Field(
        ..., description="The reasoning, each claim citing the chunk_ids / event_ids it rests on."
    )


class Recommendation(BaseModel):
    """One grounded, role-owned action (§4.4)."""

    action: str = Field(..., max_length=300)
    owner_role: OwnerRole
    urgency: Urgency
    rationale: GroundedClaim


class RecommendationSet(BaseModel):
    """3-5 recommendations grounded in the assessment (§4.4)."""

    recommendations: list[Recommendation] = Field(..., min_length=3, max_length=5)


__all__ = [
    "GroundedClaim",
    "ImpactAssessment",
    "Recommendation",
    "RecommendationSet",
]
