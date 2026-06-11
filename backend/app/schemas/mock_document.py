"""Pydantic schema for on-disk mock document records (P2.2).

These records live in ``data/mock/*.json`` with snake_case keys — they are NOT
API responses, so we deliberately do NOT inherit :class:`~app.schemas.common.ApiModel`
(which adds camelCase aliasing).  This schema validates the exact on-disk layout.

Reused by P2.3's MockSourceConnector.
"""

from __future__ import annotations

import re
from datetime import datetime
from typing import Literal

from pydantic import AnyUrl, BaseModel, ConfigDict, field_validator

# ---------------------------------------------------------------------------
# Constants
# ---------------------------------------------------------------------------

_DOC_TYPES = Literal[
    "press_release",
    "news_article",
    "regulatory_announcement",
    "earnings_call",
    "product_launch",
]

_COMPETITOR_NAMES = frozenset(
    {
        "Stripe",
        "Block",
        "Chime",
        "SoFi",
        "Marqeta",
        "Plaid",
        "Adyen",
        "Nubank",
        "Green Dot",
        "Cross River",
    }
)

_ID_PATTERN = re.compile(r"^doc-mock-\d{4}$")


# ---------------------------------------------------------------------------
# Schema
# ---------------------------------------------------------------------------


class MockDocument(BaseModel):
    """Validates a single mock document record as stored on disk (snake_case JSON).

    URL choice: ``AnyUrl`` is used instead of ``HttpUrl`` because ``HttpUrl``
    in Pydantic v2 normalises the string (adds trailing slashes, etc.) which
    can cause round-trip surprises.  ``AnyUrl`` accepts ``https?://`` URLs
    (including ``.example`` pseudo-TLDs used in the corpus) without mutation.
    """

    model_config = ConfigDict(extra="forbid")

    id: str
    doc_type: _DOC_TYPES
    source_name: str
    title: str
    url: AnyUrl
    published_at: datetime
    competitor_name: str | None = None
    body_markdown: str
    is_synthetic: bool

    # ------------------------------------------------------------------
    # Field validators
    # ------------------------------------------------------------------

    @field_validator("id")
    @classmethod
    def id_must_match_pattern(cls, v: str) -> str:
        if not _ID_PATTERN.match(v):
            raise ValueError(
                f"id {v!r} does not match pattern '^doc-mock-\\d{{4}}$'"
            )
        return v

    @field_validator("source_name", "title")
    @classmethod
    def must_be_nonempty(cls, v: str) -> str:
        if not v.strip():
            raise ValueError("field must not be empty")
        return v

    @field_validator("body_markdown")
    @classmethod
    def body_must_have_heading(cls, v: str) -> str:
        if not v.strip():
            raise ValueError("body_markdown must not be empty")
        if "#" not in v:
            raise ValueError("body_markdown must contain at least one '#' heading")
        return v

    @field_validator("competitor_name")
    @classmethod
    def competitor_name_must_be_canonical(cls, v: str | None) -> str | None:
        if v is not None and v not in _COMPETITOR_NAMES:
            raise ValueError(
                f"competitor_name {v!r} is not one of the 10 canonical competitors: "
                + ", ".join(sorted(_COMPETITOR_NAMES))
            )
        return v

    @field_validator("is_synthetic")
    @classmethod
    def is_synthetic_must_be_true(cls, v: bool) -> bool:
        if not v:
            raise ValueError("is_synthetic must be True for all mock documents")
        return v
