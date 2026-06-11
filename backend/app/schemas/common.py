"""Shared Pydantic base with camelCase aliasing (§7.1, §9).

All API request/response schemas inherit :class:`ApiModel`, which serializes
to camelCase JSON (``alias_generator=to_camel``) while still accepting
snake_case field names internally (``populate_by_name=True``). Python code stays
snake_case; the wire format is camelCase.
"""

from __future__ import annotations

from pydantic import BaseModel, ConfigDict
from pydantic.alias_generators import to_camel


class ApiModel(BaseModel):
    """Base model for every API schema: camelCase on the wire, snake_case in code."""

    model_config = ConfigDict(
        alias_generator=to_camel,
        populate_by_name=True,
        from_attributes=True,
    )
