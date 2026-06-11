"""Connector package — registry and public API.

``CONNECTOR_REGISTRY`` maps ``source_key`` strings to their
:class:`~app.ingestion.connectors.base.SourceConnector` subclasses.  The
ingestion service (P2.6) looks up a connector by the ``source_key`` column on
a ``sources`` row and instantiates it.

For MVP only ``"mock"`` is registered.  Adding a real connector is:
  1. Implement :class:`~app.ingestion.connectors.base.SourceConnector`.
  2. Add an entry here.
  3. Insert a ``sources`` row with the matching ``source_key``.
"""

from __future__ import annotations

from app.ingestion.connectors.base import DocType, RawDocument, SourceConnector
from app.ingestion.connectors.mock import MockSourceConnector

CONNECTOR_REGISTRY: dict[str, type[SourceConnector]] = {
    MockSourceConnector.source_key: MockSourceConnector,
}

__all__ = [
    "DocType",
    "RawDocument",
    "SourceConnector",
    "MockSourceConnector",
    "CONNECTOR_REGISTRY",
]
