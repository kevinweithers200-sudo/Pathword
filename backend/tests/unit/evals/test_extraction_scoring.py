"""Unit tests for the extraction-eval scoring (P4) — pure logic, no OpenAI.

Covers the set-PRF micro math, the canonical-competitor matcher, the predicted-set
extractors (entity/topic/event), the gate verdicts, and that the shipped
``labeled_docs.jsonl`` gold set loads with the expected shape.
"""

from __future__ import annotations

from pathlib import Path

from app.evals.extraction import (
    PRF,
    Counts,
    ExtractionEvalResult,
    _match_competitor,
    load_labeled_docs,
    predicted_competitors,
    predicted_event_types,
    predicted_topics,
)
from app.schemas.extraction import (
    EntityExtractionResult,
    EventExtractionResult,
    ExtractedEntityModel,
    ExtractedEventModel,
    TopicAssignment,
    TopicClassificationResult,
)

_DATASET = Path(__file__).resolve().parents[2] / "evals" / "datasets" / "labeled_docs.jsonl"


def test_counts_micro_prf() -> None:
    counts = Counts()
    counts.add({"a", "b", "c"}, {"b", "c", "d"})  # tp=2, fp=1, fn=1
    counts.add({"x"}, {"x"})  # tp=1
    assert (counts.tp, counts.fp, counts.fn) == (3, 1, 1)
    prf = counts.prf()
    assert prf.precision == 0.75
    assert prf.recall == 0.75
    assert prf.f1 == 0.75


def test_counts_zero_division_is_zero() -> None:
    assert Counts().prf() == PRF(precision=0.0, recall=0.0, f1=0.0)


def test_match_competitor_word_boundary() -> None:
    assert _match_competitor("stripe") == "Stripe"
    assert _match_competitor("Cross River Bank") == "Cross River"
    assert _match_competitor("GREEN DOT") == "Green Dot"
    # Word-boundary: a substring inside another word must NOT match.
    assert _match_competitor("blockchain") is None
    assert _match_competitor("Acme Holdings") is None


def _entity(name: str, normalized: str, etype: str) -> ExtractedEntityModel:
    return ExtractedEntityModel(
        name=name, normalized_name=normalized, entity_type=etype, mention_count=1, confidence=0.9
    )


def test_predicted_competitors_only_company_matches() -> None:
    result = EntityExtractionResult(
        entities=[
            _entity("Stripe", "stripe", "company"),
            _entity("Cross River Bank", "cross river bank", "company"),
            _entity("Jane Doe", "jane doe", "person"),  # not a company
            _entity("Acme Corp", "acme corp", "company"),  # not canonical
        ]
    )
    assert predicted_competitors(result) == {"Stripe", "Cross River"}


def test_predicted_topics_threshold() -> None:
    result = TopicClassificationResult(
        topics=[
            TopicAssignment(topic_name="AI", confidence=0.9),
            TopicAssignment(topic_name="Crypto", confidence=0.3),  # below threshold
        ]
    )
    assert predicted_topics(result) == {"AI"}


def test_predicted_event_types() -> None:
    result = EventExtractionResult(
        events=[
            ExtractedEventModel(
                event_type="product_launch", title="t", summary="s", confidence=0.9
            ),
            ExtractedEventModel(event_type="partnership", title="t", summary="s", confidence=0.8),
        ]
    )
    assert predicted_event_types(result) == {"product_launch", "partnership"}


def test_gate_verdicts() -> None:
    # Entity gates on F1; topic/event gate on RECALL (planted-gold reconciliation),
    # so low topic/event PRECISION with high recall still passes.
    passing = ExtractionEvalResult(
        entity=PRF(0.9, 0.9, 0.9),
        topic=PRF(0.40, 0.95, 0.56),  # low precision, recall 0.95 >= 0.85
        event=PRF(0.40, 0.80, 0.53),  # low precision, recall 0.80 >= 0.75
        doc_count=30,
        processed=30,
        failed=0,
    )
    assert passing.gates_passed
    assert passing.gates["topicRecall"][2] is True
    assert passing.gates["eventRecall"][2] is True

    failing = ExtractionEvalResult(
        entity=PRF(0.5, 0.5, 0.5),  # F1 below 0.80
        topic=PRF(0.9, 0.70, 0.79),  # recall 0.70 below 0.85
        event=PRF(0.9, 0.9, 0.9),
        doc_count=30,
        processed=30,
        failed=0,
    )
    assert not failing.gates_passed
    assert failing.gates["entityF1"][2] is False
    assert failing.gates["topicRecall"][2] is False
    assert failing.gates["eventRecall"][2] is True


def test_labeled_docs_dataset_loads() -> None:
    docs = load_labeled_docs(_DATASET)
    assert len(docs) == 30
    for d in docs:
        assert d.id.startswith("doc-mock-")
        assert d.text.strip()
        assert d.gold_competitors  # every selected doc names >=1 competitor
        assert d.gold_topics
        assert d.gold_event_types
