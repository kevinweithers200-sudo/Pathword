"""MockSourceConnector — streams mock documents from ``data/mock/*.json``.

This is a thin loader: it reads the on-disk records already validated by
:class:`~app.schemas.mock_document.MockDocument`, maps them to
:class:`~app.ingestion.connectors.base.RawDocument`, and yields them in
deterministic ascending ``(published_at, external_id)`` order with optional
``since``-based filtering.

File I/O is synchronous (``Path.read_text`` / ``json.loads``).  Reading ~150
small JSON files synchronously inside an async generator is acceptable for an
MVP mock connector: the files are small, local, and read once per pipeline
run.  A real connector would use ``anyio.Path`` or ``asyncio.to_thread`` for
genuine async I/O.
"""

from __future__ import annotations

import json
from collections.abc import AsyncGenerator
from datetime import UTC, datetime
from pathlib import Path

from pydantic import ValidationError

from app.core.config import get_settings
from app.core.logging import get_logger
from app.ingestion.connectors.base import RawDocument, SourceConnector
from app.schemas.mock_document import MockDocument

logger = get_logger(__name__)

_EXCLUDED_FILES: frozenset[str] = frozenset({"manifest.json", "GROUND_TRUTH.json"})


def _default_mock_dir() -> Path:
    """The configured mock-corpus directory (``MOCK_DATA_DIR`` setting).

    Resolved at call time (not import time) so the worker container's
    ``MOCK_DATA_DIR=/data/mock`` override (§3.5, P2.7) takes effect: the corpus
    is bind-mounted at ``/data/mock`` there rather than copied into the image, so
    the old "repo root relative to this file" default (``/app/...`` in-container)
    would point at a path that does not exist. On a host/dev run the setting
    defaults to the repo-relative ``data/mock`` (see ``app.core.config``).
    """
    return Path(get_settings().mock_data_dir)


class MockSourceConnector(SourceConnector):
    """Connector that streams synthetic documents from ``data/mock/*.json``.

    ``source_key = "mock"`` matches the seed row inserted by P1.7 and the
    ``source_key`` column in the ``sources`` table.

    Args:
        mock_dir: Path to the directory containing ``*.json`` mock files.
            Defaults to the ``MOCK_DATA_DIR`` setting (repo-relative
            ``data/mock`` on a host run; ``/data/mock`` in the worker container).
    """

    source_key = "mock"

    def __init__(self, mock_dir: Path | None = None) -> None:
        self._mock_dir: Path = mock_dir if mock_dir is not None else _default_mock_dir()

    async def fetch(self, since: datetime | None) -> AsyncGenerator[RawDocument, None]:
        """Yield all mock documents in ascending ``(published_at, external_id)`` order.

        Args:
            since: If ``None``, yield all 150 records.  If a
                :class:`~datetime.datetime`, yield only records whose
                ``published_at`` is strictly *after* ``since``.

        Yields:
            :class:`RawDocument` with ``is_synthetic=True`` and
            ``external_id`` mapped from the on-disk ``id`` field.
        """
        # Normalize since: watermarks read from the DB may arrive as naive-UTC;
        # treat any naive datetime as UTC so comparisons with aware published_at
        # values don't raise TypeError.
        if since is not None and since.tzinfo is None:
            since = since.replace(tzinfo=UTC)

        json_files = [p for p in self._mock_dir.glob("*.json") if p.name not in _EXCLUDED_FILES]

        docs: list[RawDocument] = []
        for path in json_files:
            try:
                raw = json.loads(path.read_text(encoding="utf-8"))
                mock_doc = MockDocument.model_validate(raw)
            except (json.JSONDecodeError, ValidationError, OSError) as exc:
                logger.warning(
                    "mock_connector.skip_bad_record",
                    filename=path.name,
                    error=str(exc),
                )
                continue
            doc = RawDocument(
                external_id=mock_doc.id,
                doc_type=mock_doc.doc_type,
                source_name=mock_doc.source_name,
                title=mock_doc.title,
                url=mock_doc.url,
                published_at=mock_doc.published_at,
                competitor_name=mock_doc.competitor_name,
                body_markdown=mock_doc.body_markdown,
                is_synthetic=mock_doc.is_synthetic,
            )
            docs.append(doc)

        # Sort for determinism: primary key = published_at, tiebreak = external_id.
        docs.sort(key=lambda d: (d.published_at, d.external_id))

        for doc in docs:
            if since is not None and doc.published_at <= since:
                continue
            yield doc

    async def healthcheck(self) -> bool:
        """Return ``True`` iff the mock directory and its manifest are valid.

        Checks:
        - ``mock_dir`` exists and is a directory.
        - ``manifest.json`` exists and is valid JSON.
        - The number of ``*.json`` data files (excluding manifest / ground-truth)
          equals the count declared in the manifest.

        Returns ``False`` on *any* exception so callers need not handle errors.
        """
        try:
            if not self._mock_dir.is_dir():
                return False
            manifest_path = self._mock_dir / "manifest.json"
            if not manifest_path.exists():
                return False
            manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
            expected_count: int = manifest["generated_with"]["count"]
            actual_count = sum(
                1 for p in self._mock_dir.glob("*.json") if p.name not in _EXCLUDED_FILES
            )
            return actual_count == expected_count
        except Exception:  # noqa: BLE001
            return False
