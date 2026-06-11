"""Build the P4 extraction-eval gold set ``labeled_docs.jsonl`` from the corpus.

The synthetic corpus ships an authoritative ``GROUND_TRUTH.json`` sidecar (keyed by
document id) recording each document's known ``topics``, ``events``, and
``competitors_mentioned`` — its ``_about`` note explicitly earmarks it for "P4
labeled_docs". This is strictly better than hand-labeling: the labels are what the
generator planted, so there is no reader error.

This builder joins that sidecar with the on-disk document bodies and emits 30
deterministically-selected, NON-filler documents (each with >=1 event, >=1 topic,
>=1 mentioned competitor), stratified round-robin across all five ``doc_type``
values (§12.4.1) so the gate exercises every document format.

Output line shape (one JSON object per line)::

    {"id", "title", "text", "goldCompetitors", "goldTopics", "goldEventTypes"}

Run from the repo root: ``uv run python scripts/build_labeled_docs.py`` (or
``python scripts/build_labeled_docs.py``). Re-running is deterministic.
"""

from __future__ import annotations

import json
from collections import defaultdict
from pathlib import Path

_REPO_ROOT = Path(__file__).resolve().parents[1]
_MOCK_DIR = _REPO_ROOT / "data" / "mock"
_GROUND_TRUTH = _MOCK_DIR / "GROUND_TRUTH.json"
_OUT = _REPO_ROOT / "backend" / "tests" / "evals" / "datasets" / "labeled_docs.jsonl"

_TARGET = 30
_EXCLUDED = frozenset({"manifest.json", "GROUND_TRUTH.json"})


def _doc_bodies() -> dict[str, dict[str, str]]:
    """Map ``doc id -> {title, text}`` from the on-disk document JSON files."""
    bodies: dict[str, dict[str, str]] = {}
    for path in _MOCK_DIR.glob("*.json"):
        if path.name in _EXCLUDED:
            continue
        raw = json.loads(path.read_text(encoding="utf-8"))
        bodies[raw["id"]] = {"title": raw["title"], "text": raw["body_markdown"]}
    return bodies


def _select(gt_docs: dict[str, dict], bodies: dict[str, dict[str, str]]) -> list[str]:
    """Pick ``_TARGET`` eligible ids, stratified round-robin across the 5 doc_types."""
    eligible: dict[str, list[str]] = defaultdict(list)
    for doc_id in sorted(gt_docs):
        gt = gt_docs[doc_id]
        if gt.get("is_filler"):
            continue
        if doc_id not in bodies:
            continue
        events = gt.get("events") or []
        topics = gt.get("topics") or []
        competitors = gt.get("competitors_mentioned") or []
        if not events or not topics or not competitors:
            continue
        eligible[gt["doc_type"]].append(doc_id)

    selected: list[str] = []
    # Round-robin across doc_type buckets (sorted for determinism) until we hit the
    # target or exhaust every bucket — guarantees coverage of every format present.
    while len(selected) < _TARGET and any(eligible.values()):
        for doc_type in sorted(eligible):
            bucket = eligible[doc_type]
            if bucket:
                selected.append(bucket.pop(0))
                if len(selected) >= _TARGET:
                    break
    return selected


def main() -> None:
    ground_truth = json.loads(_GROUND_TRUTH.read_text(encoding="utf-8"))
    gt_docs: dict[str, dict] = ground_truth["documents"]
    bodies = _doc_bodies()

    selected = _select(gt_docs, bodies)
    if len(selected) < _TARGET:
        raise SystemExit(
            f"Only {len(selected)} eligible docs found (need {_TARGET}); "
            "check the corpus / GROUND_TRUTH.json."
        )

    _OUT.parent.mkdir(parents=True, exist_ok=True)
    lines: list[str] = []
    for doc_id in selected:
        gt = gt_docs[doc_id]
        body = bodies[doc_id]
        record = {
            "id": doc_id,
            "title": body["title"],
            "text": body["text"],
            "goldCompetitors": sorted(set(gt["competitors_mentioned"])),
            "goldTopics": sorted(set(gt["topics"])),
            "goldEventTypes": sorted({e["event_type"] for e in gt["events"]}),
        }
        lines.append(json.dumps(record, ensure_ascii=False, sort_keys=True))

    _OUT.write_text("\n".join(lines) + "\n", encoding="utf-8")
    print(f"Wrote {len(selected)} labeled docs -> {_OUT.relative_to(_REPO_ROOT)}")


if __name__ == "__main__":
    main()
