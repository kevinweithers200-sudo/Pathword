"""SourceConnector ABC and RawDocument — the normalised hand-off between
connectors and the ingestion pipeline (P2.3).

Contract:
- ``RawDocument`` is the single record type that every connector yields.
  Downstream (P2.6 ingestion_pipeline graph) consumes *only* this type —
  it never imports connector-specific types, so the shape here is a hard
  contract.  Field names are intentionally identical to those used in
  ``documents`` / ``document_chunks`` so mapping is trivial.

- ``SourceConnector`` is the ABC every connector implements.  The ``since``
  watermark contract is:
    * ``since=None``  — full backfill; yield every available document.
    * ``since=<dt>``  — incremental; yield only documents whose
      ``published_at`` is strictly *after* ``since``.
  Documents MUST be yielded in ascending ``published_at`` order (ties broken
  by ``external_id`` for determinism) so the pipeline can safely advance a
  watermark checkpoint after each record without re-processing earlier ones.
"""

from __future__ import annotations

from abc import ABC, abstractmethod
from collections.abc import AsyncGenerator
from datetime import datetime
from typing import ClassVar, Literal

from pydantic import AnyUrl, AwareDatetime, BaseModel

# ---------------------------------------------------------------------------
# Shared type alias (mirrors mock_document._DOC_TYPES for re-use)
# ---------------------------------------------------------------------------

DocType = Literal[
    "press_release",
    "news_article",
    "regulatory_announcement",
    "earnings_call",
    "product_launch",
]


# ---------------------------------------------------------------------------
# Normalised document — the pipeline-facing contract
# ---------------------------------------------------------------------------


class RawDocument(BaseModel):
    """Normalised document handed off by a connector to the ingestion pipeline.

    URL field uses ``AnyUrl`` (matching :class:`~app.schemas.mock_document.MockDocument`)
    rather than plain ``str``: the connector's job is transport and light
    normalisation, not URL validation — but since ``MockDocument`` already
    parses with ``AnyUrl`` we preserve the same type to avoid a lossy
    round-trip through ``str``.  Real connectors that produce plain string
    URLs can pass a ``str`` directly — Pydantic coerces it to ``AnyUrl``
    automatically; no explicit ``AnyUrl(url)`` cast is needed.

    ``is_synthetic`` defaults to ``False``; ``MockSourceConnector`` explicitly
    sets it to ``True`` for every mock record.
    """

    external_id: str
    """Connector-scoped stable identifier for deduplication (alongside content_hash)."""

    doc_type: DocType
    """One of the five canonical document categories."""

    source_name: str
    """Human-readable name of the source feed / publication."""

    title: str
    """Document headline or title."""

    url: AnyUrl
    """Canonical URL of the original document."""

    published_at: AwareDatetime
    """Publication timestamp — **must be timezone-aware** (UTC required).
    ``AwareDatetime`` is Pydantic's built-in type that rejects naive datetimes
    at validation time, preventing naive/aware comparison crashes downstream."""

    competitor_name: str | None = None
    """Canonical competitor name, or ``None`` when the document is not
    competitor-specific (e.g. an industry-wide analysis)."""

    body_markdown: str
    """Full document body in Markdown.  For binary source formats the OCR /
    conversion step (``extract_text`` seam, P2.6) populates this field before
    the connector yields the record."""

    is_synthetic: bool = False
    """``True`` for all MVP mock data; ``False`` for real connector output."""


# ---------------------------------------------------------------------------
# Abstract base connector
# ---------------------------------------------------------------------------


class SourceConnector(ABC):
    """Abstract base class for all data-source connectors.

    Every concrete connector must:
    1. Set ``source_key`` as a class variable (e.g. ``"mock"``, ``"rss"``).
    2. Implement :meth:`fetch` as an *async generator* that yields
       :class:`RawDocument` instances in ascending ``published_at`` order.
    3. Implement :meth:`healthcheck` to confirm the source is reachable/valid.

    The ``sources`` table carries a ``source_key`` column; the
    ``CONNECTOR_REGISTRY`` in ``connectors/__init__.py`` maps that key to the
    concrete class, so adding a new connector requires only:
      - implementing this ABC,
      - registering it in the registry, and
      - inserting a ``sources`` row with the matching ``source_key``.
    """

    source_key: ClassVar[str]
    """Unique identifier for this connector type — must match the
    ``source_key`` column in the ``sources`` table."""

    @abstractmethod
    async def fetch(self, since: datetime | None) -> AsyncGenerator[RawDocument, None]:
        """Yield :class:`RawDocument` instances from this source.

        Args:
            since: If ``None``, perform a full backfill (yield all available
                documents).  If a :class:`~datetime.datetime`, yield only
                documents whose ``published_at`` is strictly *after* ``since``.

        Yields:
            :class:`RawDocument` instances in non-decreasing ``published_at``
            order (ties broken by ``external_id``), so the caller can safely
            advance a watermark checkpoint after each record.
        """
        # Trick required for mypy to accept this as an abstract async generator:
        # the body must contain a ``yield`` so Python treats it as a generator
        # function; ``raise NotImplementedError`` is placed before it so any
        # accidental direct call fails loudly.
        raise NotImplementedError  # pragma: no cover
        yield  # type: ignore[misc]  # unreachable — makes this an async generator

    @abstractmethod
    async def healthcheck(self) -> bool:
        """Return ``True`` if the source is accessible and its configuration
        is valid; ``False`` (or raise, caught by callers) on any error."""
        ...
