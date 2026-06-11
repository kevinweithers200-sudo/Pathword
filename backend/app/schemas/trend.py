"""Structured-output schema for ``trend_agent.describe_trend`` (§4.5).

The detector (``app.agents.trend_detection``) decides a trend EXISTS from pure
statistics; this gpt-5-mini structured call only writes the human-readable label, so
the model can never invent a trend — only name one the z-score already found.
"""

from __future__ import annotations

from typing import Literal

from pydantic import BaseModel, Field


class TrendDescription(BaseModel):
    """gpt-5-mini's descriptive label for one detected velocity spike (§4.5)."""

    name: str = Field(
        ...,
        description=(
            "A short, specific human-readable trend name grounded in the supporting "
            "documents, e.g. 'Embedded-finance launch surge' or 'Rising Adyen "
            "regulatory scrutiny'. No more than ~8 words."
        ),
    )
    narrative: str = Field(
        ...,
        description=(
            "A 2-3 sentence descriptive narrative of what is driving the velocity "
            "increase, grounded ONLY in the supplied document titles/summaries. "
            "Describe what is happening; do not speculate about causes or outcomes "
            "the documents do not state."
        ),
    )
    direction: Literal["accelerating", "emerging", "recurring"] = Field(
        ...,
        description=(
            "accelerating = an established theme picking up pace; emerging = a theme "
            "appearing with little prior baseline; recurring = a theme that spikes "
            "periodically."
        ),
    )


__all__ = ["TrendDescription"]
