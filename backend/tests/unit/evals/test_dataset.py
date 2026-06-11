"""Unit tests for the golden-question loader/validator + the gold-doc resolver.

DB-less: the resolver test uses a fake in-memory session whose ``execute`` returns a
hand-built row set, and a tiny in-memory mock-doc index — NOT the live DB.
"""

from __future__ import annotations

import json
import uuid
from pathlib import Path
from typing import Any

import pytest

from app.evals.dataset import (
    GoldDocResolutionError,
    GoldenQuestion,
    load_golden_questions,
    resolve_gold_documents,
)

# ---------------------------------------------------------------------------
# Record validation.
# ---------------------------------------------------------------------------


def test_valid_answerable_record_parses() -> None:
    q = GoldenQuestion.model_validate(
        {
            "id": "qa-001",
            "persona": "analyst",
            "question": "What is CobaltFlow?",
            "referenceAnswer": "Marqeta unveiled CobaltFlow.",
            "mustCiteAny": ["doc-mock-0001"],
            "expectRefusal": False,
        }
    )
    assert q.id == "qa-001"
    assert q.mustCiteAny == ["doc-mock-0001"]
    assert q.expectRefusal is False


def test_valid_refusal_record_parses() -> None:
    q = GoldenQuestion.model_validate(
        {
            "id": "qa-046",
            "persona": "executive",
            "question": "Quantum partnership?",
            "referenceAnswer": "Not found in monitored sources.",
            "mustCiteAny": [],
            "expectRefusal": True,
        }
    )
    assert q.expectRefusal is True
    assert q.mustCiteAny == []


def test_answerable_without_must_cite_rejected() -> None:
    with pytest.raises(ValueError, match="at least one mustCiteAny"):
        GoldenQuestion.model_validate(
            {
                "id": "qa-x",
                "persona": "analyst",
                "question": "Q?",
                "referenceAnswer": "A.",
                "mustCiteAny": [],
                "expectRefusal": False,
            }
        )


def test_refusal_with_must_cite_rejected() -> None:
    with pytest.raises(ValueError, match="empty mustCiteAny"):
        GoldenQuestion.model_validate(
            {
                "id": "qa-x",
                "persona": "analyst",
                "question": "Q?",
                "referenceAnswer": "A.",
                "mustCiteAny": ["doc-mock-0001"],
                "expectRefusal": True,
            }
        )


def test_bad_persona_rejected() -> None:
    with pytest.raises(ValueError, match="persona must be"):
        GoldenQuestion.model_validate(
            {
                "id": "qa-x",
                "persona": "wizard",
                "question": "Q?",
                "referenceAnswer": "A.",
                "mustCiteAny": ["doc-mock-0001"],
                "expectRefusal": False,
            }
        )


def test_load_jsonl_and_reject_duplicate_id(tmp_path: Path) -> None:
    good = tmp_path / "good.jsonl"
    good.write_text(
        json.dumps(
            {
                "id": "qa-001",
                "persona": "analyst",
                "question": "Q?",
                "referenceAnswer": "A.",
                "mustCiteAny": ["doc-mock-0001"],
                "expectRefusal": False,
            }
        )
        + "\n"
        + json.dumps(
            {
                "id": "qa-002",
                "persona": "executive",
                "question": "Q2?",
                "referenceAnswer": "Not found in monitored sources.",
                "mustCiteAny": [],
                "expectRefusal": True,
            }
        )
        + "\n",
        encoding="utf-8",
    )
    records = load_golden_questions(good)
    assert [r.id for r in records] == ["qa-001", "qa-002"]

    dup = tmp_path / "dup.jsonl"
    dup.write_text(
        json.dumps(
            {
                "id": "qa-001",
                "persona": "analyst",
                "question": "Q?",
                "referenceAnswer": "A.",
                "mustCiteAny": ["doc-mock-0001"],
                "expectRefusal": False,
            }
        )
        + "\n"
        + json.dumps(
            {
                "id": "qa-001",
                "persona": "analyst",
                "question": "Q dup?",
                "referenceAnswer": "A.",
                "mustCiteAny": ["doc-mock-0002"],
                "expectRefusal": False,
            }
        )
        + "\n",
        encoding="utf-8",
    )
    with pytest.raises(ValueError, match="duplicate question id"):
        load_golden_questions(dup)


# ---------------------------------------------------------------------------
# Gold-doc resolution (fake session — no live DB).
# ---------------------------------------------------------------------------


class _FakeResult:
    def __init__(self, rows: list[Any]) -> None:
        self._rows = rows

    def all(self) -> list[Any]:
        return self._rows

    def scalar_one_or_none(self) -> Any:
        return self._rows[0] if self._rows else None


class _FakeSession:
    """Returns a canned ``(doc_id, url)`` row set for the url-IN query."""

    def __init__(self, rows: list[Any]) -> None:
        self._rows = rows

    async def execute(self, _stmt: Any) -> _FakeResult:
        return _FakeResult(self._rows)


async def test_resolve_gold_documents_happy_path() -> None:
    doc_id = uuid.uuid4()
    url = "https://example/doc1"
    index = {"doc-mock-0001": {"url": url, "content_hash": "abc"}}
    questions = [
        GoldenQuestion(
            id="qa-001",
            persona="analyst",
            question="Q?",
            referenceAnswer="A.",
            mustCiteAny=["doc-mock-0001"],
            expectRefusal=False,
        )
    ]
    session = _FakeSession([(doc_id, url)])
    resolved = await resolve_gold_documents(session, questions, mock_index=index)  # type: ignore[arg-type]
    assert resolved == {"doc-mock-0001": doc_id}


async def test_resolve_unknown_gold_id_raises() -> None:
    # mustCiteAny names an id NOT in the mock corpus index -> loud failure.
    index = {"doc-mock-0001": {"url": "u", "content_hash": "h"}}
    questions = [
        GoldenQuestion(
            id="qa-001",
            persona="analyst",
            question="Q?",
            referenceAnswer="A.",
            mustCiteAny=["doc-mock-9999"],
            expectRefusal=False,
        )
    ]
    session = _FakeSession([])
    with pytest.raises(GoldDocResolutionError, match="not found in the mock corpus"):
        await resolve_gold_documents(session, questions, mock_index=index)  # type: ignore[arg-type]


async def test_resolve_url_miss_then_content_hash_miss_raises() -> None:
    # The id is in the index but neither url nor content_hash matches a documents row.
    index = {"doc-mock-0001": {"url": "https://example/doc1", "content_hash": "abc"}}
    questions = [
        GoldenQuestion(
            id="qa-001",
            persona="analyst",
            question="Q?",
            referenceAnswer="A.",
            mustCiteAny=["doc-mock-0001"],
            expectRefusal=False,
        )
    ]
    # url query returns no rows; content_hash query also returns no rows.
    session = _FakeSession([])
    with pytest.raises(GoldDocResolutionError, match="no matching\n?\\s*`documents` row"):
        await resolve_gold_documents(session, questions, mock_index=index)  # type: ignore[arg-type]
