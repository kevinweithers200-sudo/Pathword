"""Golden-question dataset: the record model, the JSONL loader, and the
``doc-mock-NNNN -> documents.id`` resolver (§12.4.1).

The golden set lives at ``backend/tests/evals/datasets/golden_questions.jsonl`` —
one JSON object per line — with the §6.5.4 record schema. Each record is parsed
into a :class:`GoldenQuestion` (Pydantic), validating types and the answerable /
refusal invariants.

Gold-doc resolution (architect decision 1)
------------------------------------------
The ``doc-mock-NNNN`` ids in ``mustCiteAny`` are the connector's external ids; they
are NOT a column on ``documents``. They resolve to the live ``documents.id`` UUID by
**url**: we load the per-doc mock JSONs from ``data/mock/`` to build
``{doc-mock-NNNN: url}`` and then look up ``documents.url == url``. ``content_hash``
(recomputed from ``body_markdown`` exactly as the ingestion pipeline does) is a
fallback ONLY if a url ever fails to match.

The resolver FAILS LOUDLY (:class:`GoldDocResolutionError`) if any gold id is absent
from the mock corpus or fails to resolve to a ``documents`` row — a silently
unresolved gold doc would corrupt recall / MRR / citation-recall.
"""

from __future__ import annotations

import hashlib
import json
import uuid
from pathlib import Path
from typing import TYPE_CHECKING

from pydantic import BaseModel, Field, model_validator
from sqlalchemy import select

from app.models.document import Document

if TYPE_CHECKING:
    from collections.abc import Iterable, Mapping

    from sqlalchemy.ext.asyncio import AsyncSession

# Files in ``data/mock/`` that are NOT per-document JSONs (mirrors
# ``scripts/ingest_mock._EXCLUDE``).
_EXCLUDE = frozenset({"manifest.json", "GROUND_TRUTH.json"})

# The repo-root ``data/mock`` directory, resolved relative to THIS file:
# backend/app/evals/dataset.py -> 4 parents up is the repo root.
_DEFAULT_MOCK_DIR: Path = Path(__file__).resolve().parents[3] / "data" / "mock"


class GoldenQuestion(BaseModel):
    """One golden-set record (§6.5.4 schema).

    ``id``              — stable question id (e.g. ``qa-013``).
    ``persona``         — analyst | product_manager | executive (§12.4.1).
    ``question``        — the user question text put to the research agent.
    ``referenceAnswer`` — a grounded 1-3 sentence gold answer; the answer-relevance
                          judge scores the agent's answer against this.
    ``mustCiteAny``     — the ``doc-mock-NNNN`` id(s) whose content answers the
                          question; ANY-of semantics for citation recall. Empty for
                          a refusal question.
    ``expectRefusal``   — True for the 5 adversarial no-answer questions.
    """

    id: str
    persona: str
    question: str
    referenceAnswer: str  # noqa: N815 — camelCase matches the on-disk JSON contract
    mustCiteAny: list[str] = Field(default_factory=list)  # noqa: N815
    expectRefusal: bool = False  # noqa: N815

    @model_validator(mode="after")
    def _check_refusal_invariants(self) -> GoldenQuestion:
        """Enforce the answerable/refusal invariants (§12.4.1).

        A refusal question (``expectRefusal=True``) cites nothing (``mustCiteAny``
        empty); an answerable question (``expectRefusal=False``) MUST name at least
        one supporting document — otherwise recall / citation-recall have nothing to
        score against and the record is malformed.
        """
        if self.expectRefusal:
            if self.mustCiteAny:
                raise ValueError(
                    f"{self.id}: expectRefusal=True must have an empty mustCiteAny "
                    f"(got {self.mustCiteAny})"
                )
        elif not self.mustCiteAny:
            raise ValueError(
                f"{self.id}: answerable question must list at least one mustCiteAny doc id"
            )
        if self.persona not in {"analyst", "product_manager", "executive"}:
            raise ValueError(
                f"{self.id}: persona must be analyst | product_manager | executive "
                f"(got {self.persona!r})"
            )
        return self


class GoldDocResolutionError(RuntimeError):
    """A golden ``doc-mock-NNNN`` id could not be resolved to a ``documents`` row.

    Raised at load time so an unresolved gold doc fails the run LOUDLY rather than
    silently corrupting recall / MRR / citation metrics.
    """


def load_golden_questions(path: str | Path) -> list[GoldenQuestion]:
    """Parse + validate the golden-question JSONL at ``path``.

    Each non-blank line is one JSON object parsed into a :class:`GoldenQuestion`.
    Duplicate ``id`` values are rejected (they would double-count in the aggregates).
    Raises ``ValueError`` on a malformed line / record and on a duplicate id.
    """
    p = Path(path)
    text = p.read_text(encoding="utf-8")
    records: list[GoldenQuestion] = []
    seen_ids: set[str] = set()
    for lineno, raw in enumerate(text.splitlines(), start=1):
        line = raw.strip()
        if not line:
            continue
        try:
            obj = json.loads(line)
        except json.JSONDecodeError as exc:
            raise ValueError(f"{p}:{lineno}: invalid JSON: {exc}") from exc
        try:
            record = GoldenQuestion.model_validate(obj)
        except Exception as exc:  # noqa: BLE001 — re-raise with file:line context
            raise ValueError(f"{p}:{lineno}: invalid golden record: {exc}") from exc
        if record.id in seen_ids:
            raise ValueError(f"{p}:{lineno}: duplicate question id {record.id!r}")
        seen_ids.add(record.id)
        records.append(record)
    if not records:
        raise ValueError(f"{p}: no golden questions found (empty dataset)")
    return records


def _content_hash(body_markdown: str) -> str:
    """Recompute a document's ``content_hash`` the same way ingestion does.

    The mock connector hashes the document body bytes (UTF-8) with SHA-256; this
    mirrors that recipe so a ``content_hash`` lookup can be a fallback resolver if a
    url ever fails to match (see ``app.ingestion`` / the connector hash recipe).
    """
    return hashlib.sha256(body_markdown.encode("utf-8")).hexdigest()


def load_mock_doc_index(
    mock_dir: str | Path | None = None,
) -> dict[str, dict[str, str]]:
    """Build ``{doc-mock-NNNN: {"url": ..., "content_hash": ...}}`` from ``data/mock/``.

    Loads every per-document JSON (excluding ``manifest.json`` /
    ``GROUND_TRUTH.json``), keyed by its ``id`` (``doc-mock-NNNN``). ``url`` is the
    primary resolution key (verified unique across the corpus); ``content_hash`` is a
    recomputed fallback. Raises ``ValueError`` if two docs share an id or a url
    (either would make resolution ambiguous).
    """
    directory = Path(mock_dir) if mock_dir is not None else _DEFAULT_MOCK_DIR
    index: dict[str, dict[str, str]] = {}
    urls_seen: dict[str, str] = {}
    for json_path in sorted(directory.glob("*.json")):
        if json_path.name in _EXCLUDE:
            continue
        data = json.loads(json_path.read_text(encoding="utf-8"))
        doc_id = data.get("id")
        url = data.get("url")
        if not doc_id or not url:
            continue
        if doc_id in index:
            raise ValueError(f"duplicate mock doc id {doc_id!r} in {directory}")
        if url in urls_seen:
            raise ValueError(
                f"duplicate mock doc url {url!r} for {doc_id!r} and {urls_seen[url]!r}"
            )
        urls_seen[url] = doc_id
        index[doc_id] = {
            "url": url,
            "content_hash": _content_hash(data.get("body_markdown", "")),
        }
    return index


async def resolve_gold_documents(
    session: AsyncSession,
    questions: Iterable[GoldenQuestion],
    *,
    mock_dir: str | Path | None = None,
    mock_index: Mapping[str, dict[str, str]] | None = None,
) -> dict[str, uuid.UUID]:
    """Resolve every gold ``doc-mock-NNNN`` cited by ``questions`` to a ``documents.id``.

    Returns a ``{doc-mock-NNNN: documents.id}`` map covering exactly the union of all
    ``mustCiteAny`` ids. Resolution is by ``documents.url == mock[id].url`` (the
    primary key, verified unique+stable), falling back to ``documents.content_hash``
    only if a url misses.

    FAILS LOUDLY (:class:`GoldDocResolutionError`) if any gold id is (a) absent from
    the mock corpus index or (b) present but with no matching ``documents`` row — a
    silently unresolved gold doc would corrupt recall / MRR / citation metrics.
    """
    index = dict(mock_index) if mock_index is not None else load_mock_doc_index(mock_dir)

    wanted: set[str] = set()
    for q in questions:
        wanted.update(q.mustCiteAny)
    if not wanted:
        return {}

    # (a) every wanted gold id must exist in the mock corpus.
    missing_in_corpus = sorted(gid for gid in wanted if gid not in index)
    if missing_in_corpus:
        raise GoldDocResolutionError(
            "gold doc id(s) not found in the mock corpus "
            f"({_DEFAULT_MOCK_DIR if mock_dir is None else mock_dir}): "
            f"{missing_in_corpus}"
        )

    # Resolve by url in one query.
    wanted_urls = {index[gid]["url"]: gid for gid in wanted}
    rows = (
        await session.execute(
            select(Document.id, Document.url).where(Document.url.in_(list(wanted_urls)))
        )
    ).all()
    url_to_doc_id: dict[str, uuid.UUID] = {url: doc_id for doc_id, url in rows if url is not None}

    resolved: dict[str, uuid.UUID] = {}
    unresolved: list[str] = []
    for gid in wanted:
        url = index[gid]["url"]
        doc_id = url_to_doc_id.get(url)
        if doc_id is not None:
            resolved[gid] = doc_id
            continue
        # url fallback: try content_hash.
        chash = index[gid].get("content_hash")
        if chash:
            doc_id = (
                await session.execute(select(Document.id).where(Document.content_hash == chash))
            ).scalar_one_or_none()
            if doc_id is not None:
                resolved[gid] = doc_id
                continue
        unresolved.append(gid)

    if unresolved:
        raise GoldDocResolutionError(
            "gold doc id(s) present in the mock corpus but with no matching "
            f"`documents` row (resolve by url then content_hash failed): "
            f"{sorted(unresolved)} — is the live corpus ingested?"
        )
    return resolved


__all__ = [
    "GoldenQuestion",
    "GoldDocResolutionError",
    "load_golden_questions",
    "load_mock_doc_index",
    "resolve_gold_documents",
]
