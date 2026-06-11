"""Unit tests for the v1 markdown chunker (P2.5, Section 6.1).

Pure tests — no DB, no network, no LLM. They assert the four properties that gate
Phase 3 retrieval quality:

1. ``section_path`` reflects the markdown heading hierarchy.
2. No chunk's ``token_count`` exceeds the hard ceiling (``CHUNK_MAX_TOKENS``).
3. Overlap continuity: adjacent in-section chunks share the previous chunk's
   trailing tokens at the next chunk's head.
4. Tail-merge: no sub-floor trailing chunk survives unless it is a standalone
   short section.

Plus: ``chunk_index`` is contiguous 0..n-1, and real corpus docs (one
press_release, one earnings_call) chunk into something reasonable.
"""

from __future__ import annotations

import json
import re
from pathlib import Path

import pytest

from app.rag.chunking import (
    CHUNK_MAX_TOKENS,
    CHUNK_MIN_TOKENS,
    CHUNK_OVERLAP_TOKENS,
    CHUNK_TARGET_TOKENS,
    EARNINGS_CALL,
    PREAMBLE_SECTION_PATH,
    REGULATORY_ANNOUNCEMENT,
    TAIL_MERGE_THRESHOLD,
    Chunk,
    _overlap_prefix,  # noqa: PLC2701 – needed for adversarial budget tests
    chunk_markdown,
    count_tokens,
    embedding_input,
    parse_sections,
)

# tests/unit/rag/ → tests/unit/ → tests/ → backend/ → repo root → data/mock
_MOCK_DATA_DIR = Path(__file__).resolve().parents[4] / "data" / "mock"


def _load_mock(filename: str) -> dict[str, object]:
    return json.loads((_MOCK_DATA_DIR / filename).read_text(encoding="utf-8"))


# A doc whose "Long Section" is big enough to pack into several chunks (so
# overlap and tail-merge are exercised), with a nested heading and a preamble.
def _build_long_doc() -> str:
    sentences = [
        f"Sentence number {i} describes detail {i} about the quarterly fraud "
        f"detection and risk engine metrics in granular operational depth."
        for i in range(60)
    ]
    paragraphs = [" ".join(sentences[i : i + 3]) for i in range(0, len(sentences), 3)]
    long_body = "\n\n".join(paragraphs)
    return (
        "Some preamble text before any heading.\n\n"
        "# Top Title\n\n"
        "Intro under the title.\n\n"
        "## Long Section\n\n"
        f"{long_body}\n\n"
        "### Nested Detail\n\n"
        "A short nested subsection body.\n"
    )


# ---------------------------------------------------------------------------
# section_path / heading hierarchy.
# ---------------------------------------------------------------------------


def test_section_path_tracks_heading_hierarchy() -> None:
    """A chunk under ``# A`` / ``## B`` gets ``section_path == 'A > B'``."""
    body = (
        "# A\n\n"
        "Body under A only.\n\n"
        "## B\n\n"
        "Body under A then B.\n\n"
        "### C\n\n"
        "Deep body under A B C.\n\n"
        "## D\n\n"
        "Body under A then D (B and C popped).\n"
    )
    chunks = chunk_markdown(body, title="A")
    paths = {c.text.split("\n")[0][:20]: c.section_path for c in chunks}
    by_path = {c.section_path for c in chunks}
    assert "A" in by_path  # content directly under the H1
    assert "A > B" in by_path
    assert "A > B > C" in by_path
    # D is a sibling of B: C and B are popped, so the path is A > D (NOT A > B > D).
    assert "A > D" in by_path
    assert "A > B > D" not in by_path
    assert paths  # sanity: we actually inspected real chunk texts


def test_preamble_before_first_heading() -> None:
    """Text before the first heading is assigned the ``_preamble`` path."""
    body = "Loose intro paragraph.\n\nMore intro.\n\n# Heading\n\nUnder heading.\n"
    chunks = chunk_markdown(body, title="Heading")
    assert chunks[0].section_path == PREAMBLE_SECTION_PATH
    assert any(c.section_path == "Heading" for c in chunks)


def test_h1_title_is_root_of_section_path() -> None:
    """The document's ``# Title`` is the top of every descendant's path."""
    body = "# Doc Title\n\n## Sub\n\nBody.\n"
    chunks = chunk_markdown(body, title="Doc Title")
    assert all(c.section_path.startswith("Doc Title") for c in chunks), [
        c.section_path for c in chunks
    ]


def test_parse_sections_drops_empty_and_handles_code_fence() -> None:
    """Headings inside a code fence are text; empty sections contribute no body."""
    body = (
        "# Real Heading\n\n"
        "Body line.\n\n"
        "```\n"
        "# Not A Heading (inside fence)\n"
        "still code\n"
        "```\n\n"
        "## Empty Parent\n"
        "### Child With Body\n\n"
        "Child body.\n"
    )
    sections = parse_sections(body)
    paths = [s.section_path for s in sections]
    # The fenced "# Not A Heading" must NOT create a section.
    assert not any("Not A Heading" in p for p in paths)
    # The code fence content stays under the real heading's body.
    real = next(s for s in sections if s.section_path == "Real Heading")
    assert "# Not A Heading (inside fence)" in real.text
    # "Empty Parent" has no direct body, so only the child section is emitted.
    assert "Real Heading > Empty Parent > Child With Body" in paths
    assert "Real Heading > Empty Parent" not in paths


def test_unclosed_fence_swallows_tail_section_path() -> None:
    """Pin the CURRENT behavior for an unclosed ``` fence (§NOTE P3 connectors).

    An unclosed fence keeps ``in_fence=True`` for all subsequent lines, so the
    ``## Heading After Fence`` below is treated as text (not structure) and its
    body is folded into the open fence's section rather than starting a new
    section.  This is the current v1 behavior; it is benign for the corpus
    (which is fence-free). A deliberate P3 change is needed when real
    non-corpus connectors that may emit unclosed fences are added — see the
    NOTE(P3 connectors) comment in parse_sections().
    """
    body = (
        "# Root\n\n"
        "Intro text.\n\n"
        "```python\n"
        "code here\n"
        "# unclosed – no closing fence\n\n"
        "## Heading After Fence\n\n"
        "This text is swallowed by the open fence.\n"
    )
    sections = parse_sections(body)
    paths = [s.section_path for s in sections]
    # Current behavior: "Heading After Fence" does NOT become a new section
    # because the parser is still inside the unclosed fence.
    assert not any("Heading After Fence" in p for p in paths), (
        "Behavior changed: unclosed fence no longer swallows tail section_path. "
        "Update this test and the NOTE(P3 connectors) comment in parse_sections()."
    )
    # All content after the unclosed fence stays under the Root section.
    assert any(s.section_path == "Root" for s in sections)
    root_section = next(s for s in sections if s.section_path == "Root")
    assert "This text is swallowed" in root_section.text


# ---------------------------------------------------------------------------
# Token ceiling.
# ---------------------------------------------------------------------------


def test_no_chunk_exceeds_ceiling() -> None:
    chunks = chunk_markdown(_build_long_doc(), title="Top Title")
    assert chunks
    for c in chunks:
        assert c.token_count <= CHUNK_MAX_TOKENS, (c.chunk_index, c.token_count)
        # token_count is the cl100k count of the raw text (no embedding prefix).
        assert c.token_count == count_tokens(c.text)


def test_oversize_single_unit_is_force_split_under_ceiling() -> None:
    """A single paragraph (no blank lines) > ceiling is split at sentences."""
    mono = (
        ". ".join(
            f"This is sentence {i} with several filler words to accumulate tokens here"
            for i in range(120)
        )
        + "."
    )
    assert count_tokens(mono) > CHUNK_MAX_TOKENS  # precondition: it IS oversize
    body = f"# Doc\n\n{mono}"
    chunks = chunk_markdown(body, title="Doc")
    assert len(chunks) >= 2
    for c in chunks:
        assert c.token_count <= CHUNK_MAX_TOKENS, c.token_count


# ---------------------------------------------------------------------------
# Overlap continuity.
# ---------------------------------------------------------------------------


def test_overlap_continuity_within_section() -> None:
    """Adjacent in-section chunks share the prev chunk's trailing tokens."""
    chunks = chunk_markdown(_build_long_doc(), title="Top Title")
    # Restrict to the multi-chunk "Long Section".
    long_section = [c for c in chunks if c.section_path == "Top Title > Long Section"]
    assert len(long_section) >= 3, "fixture should pack into 3+ chunks for overlap"
    for prev, nxt in zip(long_section, long_section[1:], strict=False):
        # The tail sentence(s) of prev must appear verbatim at the head of next.
        tail_words = prev.text.split()[-8:]
        tail_phrase = " ".join(tail_words)
        assert tail_phrase in nxt.text, (
            f"chunk {prev.chunk_index}->{nxt.chunk_index} lost overlap continuity: "
            f"{tail_phrase!r} not at head of next chunk"
        )


def test_overlap_does_not_cross_section_boundary() -> None:
    """A new section starts a fresh chunk — no overlap bleeds across sections."""
    body = (
        "# Doc\n\n"
        "## Section One\n\n"
        "Alpha content unique-one sentence about widgets and gadgets here.\n\n"
        "## Section Two\n\n"
        "Beta content unique-two sentence about sprockets and cogs here.\n"
    )
    chunks = chunk_markdown(body, title="Doc")
    s1 = next(c for c in chunks if c.section_path == "Doc > Section One")
    s2 = next(c for c in chunks if c.section_path == "Doc > Section Two")
    # Section Two's chunk must not contain Section One's unique marker.
    assert "unique-one" not in s2.text
    assert "unique-two" not in s1.text


# ---------------------------------------------------------------------------
# Tail-merge.
# ---------------------------------------------------------------------------


def test_tail_merge_folds_tiny_trailing_chunk() -> None:
    """A sub-floor trailing chunk is merged backward into the previous chunk."""
    big = " ".join(f"word{i}" for i in range(480))  # ~one full chunk of tokens
    tiny = "A short trailing paragraph here."
    body = f"# Doc\n\n## Sec\n\n{big}\n\n{tiny}"
    chunks = chunk_markdown(body, title="Doc")
    assert len(chunks) >= 2
    # No chunk below the tail-merge floor survives as the trailing chunk.
    assert chunks[-1].token_count >= TAIL_MERGE_THRESHOLD, chunks[-1].token_count
    for c in chunks:
        assert c.token_count <= CHUNK_MAX_TOKENS


def test_short_whole_section_stays_standalone() -> None:
    """A whole section that is short is kept as its own (single) chunk."""
    body = "# Doc\n\n## Tiny Section\n\nJust a few words here.\n"
    chunks = chunk_markdown(body, title="Doc")
    tiny = [c for c in chunks if c.section_path == "Doc > Tiny Section"]
    assert len(tiny) == 1
    # It is below the floor but standalone — that is explicitly allowed (6.1.1).
    assert tiny[0].token_count < TAIL_MERGE_THRESHOLD


# ---------------------------------------------------------------------------
# chunk_index contiguity.
# ---------------------------------------------------------------------------


def test_chunk_index_is_contiguous_zero_based() -> None:
    chunks = chunk_markdown(_build_long_doc(), title="Top Title")
    assert [c.chunk_index for c in chunks] == list(range(len(chunks)))


def test_empty_input_yields_no_chunks() -> None:
    assert chunk_markdown("", title="x") == []
    assert chunk_markdown("   \n\n  \t ", title="x") == []
    assert chunk_markdown("# Heading With No Body\n", title="x") == []


# ---------------------------------------------------------------------------
# embedding_input (Section 6.2.2) — title/section prefix, raw text untouched.
# ---------------------------------------------------------------------------


def test_embedding_input_prefixes_title_and_section() -> None:
    chunk = Chunk(chunk_index=0, text="The body.", token_count=2, section_path="A > B")
    out = embedding_input(chunk, title="My Title")
    assert out == "My Title\nA > B\n\nThe body."
    # The chunk's stored text is never mutated by the prefix.
    assert chunk.text == "The body."


def test_embedding_input_omits_preamble_section_line() -> None:
    chunk = Chunk(
        chunk_index=0,
        text="Body.",
        token_count=1,
        section_path=PREAMBLE_SECTION_PATH,
    )
    out = embedding_input(chunk, title="T")
    assert out == "T\n\nBody."  # no "_preamble" line


# ---------------------------------------------------------------------------
# Real corpus docs.
# ---------------------------------------------------------------------------


@pytest.mark.parametrize(
    "filename",
    [
        "2026-06-03_press_release_stripe_stripe-introduces-lumenguard-an-ai-powered-fraud.json",
        "2026-05-04_earnings_call_chime_chime-q2-2026-earnings-call.json",
    ],
)
def test_real_corpus_doc_chunks_reasonably(filename: str) -> None:
    doc = _load_mock(filename)
    body = str(doc["body_markdown"])
    title = str(doc["title"])
    chunks = chunk_markdown(body, title=title)

    assert len(chunks) > 0
    assert [c.chunk_index for c in chunks] == list(range(len(chunks)))
    for c in chunks:
        assert c.token_count <= CHUNK_MAX_TOKENS, (c.chunk_index, c.token_count)
        assert c.token_count > 0
        assert c.text.strip()
    # section_path is non-degenerate: every chunk's path is rooted at the H1
    # title (the docs all start with a `# Title` line).
    assert all(c.section_path.startswith(title) for c in chunks), [c.section_path for c in chunks]
    # The embedding input must carry the overlap budget's worth of room: title
    # prefix is present and the raw chunk text is a suffix of it.
    emb = embedding_input(chunks[0], title)
    assert emb.startswith(title)
    assert emb.endswith(chunks[0].text)
    # Overlap budget sanity (documents the §6 constant in a test).
    assert CHUNK_OVERLAP_TOKENS == 77


# ---------------------------------------------------------------------------
# Adversarial regression tests (P2.5 quality fixes) — lock current good behavior.
# ---------------------------------------------------------------------------


def test_overlap_budget_bounded_runon_last_sentence() -> None:
    """Overlap region is ≤ CHUNK_OVERLAP_TOKENS even when the last paragraph is a
    single >200-token run-on sentence (no . ! ? inside it).

    This test was designed to FAIL against the pre-fix code (where the empty-
    ``carried`` first iteration admitted the whole run-on sentence unconditionally)
    and PASS after the fix (which falls through to the raw-token-tail branch when
    the last sentence exceeds the overlap budget).

    Regression guard for §6.1.2 step 3 / _overlap_prefix budget invariant.
    """
    # Build a section with several normal paragraphs followed by a single huge
    # run-on last "sentence" (no terminal . ! ? so it is never split).
    normal_paras = "\n\n".join(
        f"Normal paragraph {i} with several ordinary sentences. "
        f"It covers topic {i} in moderate detail. This sentence ends properly."
        for i in range(6)
    )
    # ~300 tokens, no sentence-ending punctuation inside
    runon = " ".join(f"word{i:04d}" for i in range(300))
    assert count_tokens(runon) > 200, "precondition: runon must exceed 200 tokens"
    body = f"# Doc\n\n## Runon Section\n\n{normal_paras}\n\n{runon}"
    chunks = chunk_markdown(body, title="Doc")
    section_chunks = [c for c in chunks if "Runon Section" in c.section_path]
    assert len(section_chunks) >= 2, "fixture must produce 2+ chunks to test overlap"

    for prev, nxt in zip(section_chunks, section_chunks[1:], strict=False):
        # Measure how many tokens of prev appear at the head of nxt.
        # We approximate by checking the direct _overlap_prefix budget.
        overlap_text = _overlap_prefix(prev.text)
        overlap_tokens = count_tokens(overlap_text) if overlap_text else 0
        # Allow a tiny re-encode slack (±5 tokens) but NOT 2× the budget.
        assert overlap_tokens <= CHUNK_OVERLAP_TOKENS + 5, (
            f"chunk {prev.chunk_index}->{nxt.chunk_index}: overlap={overlap_tokens} "
            f"tokens exceeds budget {CHUNK_OVERLAP_TOKENS}+5 "
            f"(pre-fix bug: run-on last sentence admitted whole)"
        )

    # Sanity: adjacent chunks must not be near-identical (>90% shared words)
    for prev, nxt in zip(section_chunks, section_chunks[1:], strict=False):
        prev_words = set(prev.text.split())
        nxt_words = set(nxt.text.split())
        if not prev_words or not nxt_words:
            continue
        shared = len(prev_words & nxt_words)
        smaller = min(len(prev_words), len(nxt_words))
        overlap_ratio = shared / smaller if smaller else 0.0
        assert overlap_ratio < 0.90, (
            f"chunk {prev.chunk_index}->{nxt.chunk_index}: "
            f"{overlap_ratio:.0%} word overlap — chunks are near-identical duplicates"
        )


def test_ceiling_on_boundary_free_blob() -> None:
    """A single >640-token run of digits/no-spaces is split into ≥2 chunks,
    each ≤ CHUNK_MAX_TOKENS.  Exercises the hard _hard_split_tokens path."""
    # Build a single token-dense string with no whitespace or sentence boundaries.
    blob = "".join(str(i % 10) for i in range(4000))  # 4000 digit chars, no spaces
    assert count_tokens(blob) > CHUNK_MAX_TOKENS, "precondition: blob exceeds ceiling"
    body = f"# Doc\n\n## BlobSection\n\n{blob}"
    chunks = chunk_markdown(body, title="Doc")
    blob_chunks = [c for c in chunks if "BlobSection" in c.section_path]
    assert len(blob_chunks) >= 2, "blob must be split into at least 2 chunks"
    for c in blob_chunks:
        assert c.token_count <= CHUNK_MAX_TOKENS, (
            f"chunk {c.chunk_index}: token_count={c.token_count} > ceiling {CHUNK_MAX_TOKENS}"
        )


def test_chunk_markdown_is_deterministic() -> None:
    """chunk_markdown is pure: calling it twice on the same input yields identical
    Chunk lists (same text, token_count, section_path, chunk_index)."""
    import json
    from pathlib import Path

    _mock = Path(__file__).resolve().parents[4] / "data" / "mock"
    _fname = "2026-06-03_press_release_stripe_stripe-introduces-lumenguard-an-ai-powered-fraud.json"
    doc = json.loads((_mock / _fname).read_text(encoding="utf-8"))
    body = str(doc["body_markdown"])
    title = str(doc["title"])
    first = chunk_markdown(body, title=title)
    second = chunk_markdown(body, title=title)
    assert first == second, (
        "chunk_markdown is non-deterministic — results differed between two calls"
    )


# ---------------------------------------------------------------------------
# Real corpus docs.
# ---------------------------------------------------------------------------


def test_earnings_call_section_paths_track_headings_generic() -> None:
    """With NO ``doc_type``, the earnings_call doc's section_path tracks ## headings.

    The generic (``doc_type=None``) path does NOT split by speaker turn — it splits
    on the markdown ``##`` headings ("Prepared Remarks", "Q&A"). This pins the
    generic behaviour; the speaker-turn split is exercised by the P3.1 tests below
    when ``doc_type=EARNINGS_CALL`` is passed.
    """
    doc = _load_mock("2026-05-04_earnings_call_chime_chime-q2-2026-earnings-call.json")
    chunks = chunk_markdown(str(doc["body_markdown"]), title=str(doc["title"]))
    paths = {c.section_path for c in chunks}
    assert "Chime Q2 2026 Earnings Call > Prepared Remarks" in paths
    assert "Chime Q2 2026 Earnings Call > Q&A" in paths
    # Generic path: no speaker label is appended to any section_path.
    assert all(" — " not in p for p in paths), paths


# ---------------------------------------------------------------------------
# P3.1 — per-doc_type atomic-unit rules (Section 6.1.3).
# ---------------------------------------------------------------------------


def test_earnings_call_detects_speaker_turns_and_labels_by_leading_speaker() -> None:
    """``doc_type=earnings_call`` *detects* speaker turns and labels each chunk by
    its LEADING speaker (§6.1.3, greedy cross-unit packing — architect's resolution).

    Turns are detected (for section_path labelling + the no-split guarantee) but
    consecutive short turns pack together toward the 512 target ACROSS speakers, so a
    chunk's ``section_path`` leaf is the first speaker packed into it. The leading
    speaker's ``**Name — Role:**`` bold line must appear at the head of its chunk.
    """
    doc = _load_mock("2026-05-04_earnings_call_chime_chime-q2-2026-earnings-call.json")
    title = str(doc["title"])
    chunks = chunk_markdown(str(doc["body_markdown"]), title=title, doc_type=EARNINGS_CALL)
    paths = {c.section_path for c in chunks}

    # The leading speaker of each heading section labels its chunk's section_path.
    prepared_lead = "Chime Q2 2026 Earnings Call > Prepared Remarks > Elena Whitfield — Head of Investor Relations"  # noqa: E501
    assert prepared_lead in paths
    assert "Chime Q2 2026 Earnings Call > Q&A > Maya Reyes — Sequoia Lane Advisors" in paths
    # Every chunk's path roots at the H1 title and names the LEADING speaker.
    assert all(p.startswith(title) for p in paths), paths

    # Greedy packing: short turns pack ACROSS speakers, so a chunk may legitimately
    # contain several speakers' bold lines (this is the §6.1.4 anti-fragmentation
    # win). The speaker named in the section_path is the LEADING (first) speaker,
    # whose bold line opens the chunk.
    speaker_line = re.compile(r"^\*\*([^*\n]+?):\*\*", re.MULTILINE)
    for c in chunks:
        leaf = c.section_path.split(" > ")[-1]
        if " — " in leaf:  # a speaker-labelled chunk
            speakers = speaker_line.findall(c.text)
            assert speakers, (c.chunk_index, "no speaker bold-line in a labelled chunk")
            # The leading speaker labels the chunk and opens it (first bold line).
            assert speakers[0] == leaf, (c.chunk_index, speakers[0], leaf)
            assert c.text.lstrip().startswith(f"**{leaf}:**"), (c.chunk_index, leaf)

    # Packed (not fragmented): the per-doc_type path yields NO MORE chunks than the
    # generic heading split, and packs the tiny per-turn chunks the strict rule used
    # to emit (§6.1.4 — strict per-speaker packing fragmented into many tiny chunks).
    generic = chunk_markdown(str(doc["body_markdown"]), title=title)
    assert len(chunks) <= len(generic), (len(chunks), len(generic))
    # And the chunks are substantial, not sub-floor fragments.
    assert all(c.token_count >= CHUNK_MIN_TOKENS for c in chunks), [
        (c.chunk_index, c.token_count) for c in chunks
    ]
    for c in chunks:
        assert c.token_count <= CHUNK_MAX_TOKENS


def test_earnings_call_short_turns_pack_across_speakers() -> None:
    """Consecutive SHORT turns pack into one chunk ACROSS speakers (§6.1.3, greedy
    cross-unit packing — architect's resolution of the §6.1.3-vs-step-3 tension).

    The strict pre-fix rule emitted a separate chunk per speaker, fragmenting short
    alternating Q&A into tiny sub-floor chunks (the §6.1.4 failure). Now short
    consecutive turns — even different speakers — pack together toward the 512
    target, and the chunk's section_path reflects its LEADING speaker.
    """
    body = (
        "# Call\n\n"
        "## Q&A\n\n"
        "**Jane Roe — Analyst:** First short question about margins.\n\n"
        "**Jane Roe — Analyst:** A quick follow-up on the same topic.\n\n"
        "**John Doe — CFO:** Thanks Jane, here is the answer to both.\n"
    )
    chunks = chunk_markdown(body, title="Call", doc_type=EARNINGS_CALL)
    qa = [c for c in chunks if "Q&A" in c.section_path]
    # All three short turns pack into ONE chunk (their summed tokens are < target).
    assert len(qa) == 1, [c.text for c in qa]
    packed = qa[0]
    assert "First short question" in packed.text
    assert "quick follow-up" in packed.text
    assert "Thanks Jane" in packed.text  # John's turn packed in too (cross-speaker)
    # The chunk is labelled by its LEADING speaker (the first turn packed in).
    assert packed.section_path == "Call > Q&A > Jane Roe — Analyst"
    assert packed.token_count <= CHUNK_TARGET_TOKENS


def test_earnings_call_packs_to_ceiling_then_boundaries() -> None:
    """Greedy packing only forces a NEW chunk at the token ceiling, never merely on
    a speaker change (§6.1.3 architect's resolution).

    Many medium turns by alternating speakers pack until the next turn would exceed
    the 512 target; only then does a fresh chunk open. No chunk exceeds the 640
    ceiling, and each packed chunk holds several distinct speakers (proving the
    boundary is token-driven, not speaker-driven).
    """
    speaker_line = re.compile(r"^\*\*([^*\n]+?):\*\*", re.MULTILINE)
    # ~70-token turns; alternating speakers; enough to overflow one 512 chunk.
    turn = " ".join(f"detail{i} about quarterly fraud-detection metrics here" for i in range(10))
    speakers = ["Ana Ruiz — Analyst", "Ben Cho — CFO", "Cara Lin — CEO", "Dev Patel — Analyst"]
    body_lines = ["# Call\n", "## Q&A\n"]
    for i in range(12):
        body_lines.append(f"**{speakers[i % len(speakers)]}:** {turn}\n")
    body = "\n".join(body_lines)

    chunks = chunk_markdown(body, title="Call", doc_type=EARNINGS_CALL)
    qa = [c for c in chunks if "Q&A" in c.section_path]
    # 12 × ~70 tokens ≈ 840 tokens of content → must span >1 chunk at the target.
    assert len(qa) >= 2, [c.token_count for c in qa]
    for c in qa:
        assert c.token_count <= CHUNK_MAX_TOKENS, c.token_count
    # At least one packed chunk mixes multiple speakers (boundary is token-driven).
    assert any(len(set(speaker_line.findall(c.text))) >= 2 for c in qa), [
        sorted(set(speaker_line.findall(c.text))) for c in qa
    ]
    # Each chunk is labelled by its leading speaker (a real speaker, not blank).
    for c in qa:
        leaf = c.section_path.split(" > ")[-1]
        assert " — " in leaf, leaf


def test_earnings_call_single_long_turn_is_attributable() -> None:
    """A chunk holding ONE substantive (> floor) turn is attributable to exactly
    that speaker (§6.1.3's core invariant for the common long-turn case).

    When a single turn is long enough to fill its own chunk (it alone exceeds the
    target before another turn can pack in), that chunk names that one speaker and
    contains only that speaker's bold line.
    """
    speaker_line = re.compile(r"^\*\*([^*\n]+?):\*\*", re.MULTILINE)
    # A turn between the 512 target and the 640 ceiling fills exactly one chunk: it
    # alone overflows the target (so the following short turn cannot pack in) but
    # fits the ceiling (so it is not force-split).
    long_turn = " ".join(
        f"This is sentence {i} of a substantive monologue with ample filler words."
        for i in range(40)
    )
    assert CHUNK_TARGET_TOKENS < count_tokens(long_turn) < CHUNK_MAX_TOKENS
    body = (
        "# Call\n\n"
        "## Prepared Remarks\n\n"
        f"**Olivia Moreau — CFO:** {long_turn}\n\n"
        "**Sam Park — Analyst:** A short closing question.\n"
    )
    chunks = chunk_markdown(body, title="Call", doc_type=EARNINGS_CALL)
    olivia = [c for c in chunks if c.section_path.endswith("Olivia Moreau — CFO")]
    assert len(olivia) == 1, [c.section_path for c in olivia]
    c = olivia[0]
    # The long turn fills its own chunk: only Olivia's bold line, attributable to her.
    assert set(speaker_line.findall(c.text)) == {"Olivia Moreau — CFO"}, c.text[:200]
    assert c.token_count >= CHUNK_MIN_TOKENS


def test_earnings_call_preamble_without_speaker_is_kept() -> None:
    """Lead-in text before the first ``**Speaker:**`` line is never dropped.

    A disclaimer paragraph under a heading (no speaker marker) becomes an unlabelled
    leading unit; with greedy packing it packs together with the following speaker
    turn into one chunk. Because the unlabelled lead-in OPENS the chunk, the chunk's
    section_path is the bare heading (its leading unit has no speaker suffix), and
    BOTH the disclaimer and the speaker's text are present.
    """
    body = (
        "# Call\n\n"
        "## Prepared Remarks\n\n"
        "All figures are illustrative; this is synthetic demonstration content.\n\n"
        "**Lena Sandoval — Chief Executive Officer:** We had a strong quarter.\n"
    )
    chunks = chunk_markdown(body, title="Call", doc_type=EARNINGS_CALL)
    all_text = "\n".join(c.text for c in chunks)
    assert "All figures are illustrative" in all_text  # lead-in not dropped
    assert "We had a strong quarter" in all_text  # speaker turn captured
    # The lead-in + turn pack into one chunk under the bare heading (leading unit
    # is the unlabelled disclaimer, so no speaker suffix on the chunk's path).
    assert any(c.section_path == "Call > Prepared Remarks" for c in chunks), [
        c.section_path for c in chunks
    ]


def test_regulatory_short_clauses_pack_together() -> None:
    """``doc_type=regulatory_announcement`` *detects* nested ``N.M.`` sub-clauses but
    PACKS short consecutive clauses together (§6.1.3, greedy cross-unit packing).

    The corpus's ``## 3. Requirements`` body holds ``3.1`` and ``3.2`` as separate
    numbered lines. The strict pre-fix rule put each in its own (tiny) chunk; now they
    pack into one chunk toward the 512 target, labelled by the LEADING clause (3.1).
    """
    doc = _load_mock(
        "2026-03-10_regulatory_announcement_cfpb_regulators-approve-industry-s-expanded-banking.json"
    )
    title = str(doc["title"])
    chunks = chunk_markdown(
        str(doc["body_markdown"]), title=title, doc_type=REGULATORY_ANNOUNCEMENT
    )
    paths = {c.section_path for c in chunks}

    # 3.1 and 3.2 are both short → they PACK into ONE chunk, labelled by 3.1 (the
    # leading clause). The 3.2-suffixed standalone chunk no longer exists.
    assert f"{title} > 3. Requirements > 3.1" in paths
    assert f"{title} > 3. Requirements > 3.2" not in paths
    req = [c for c in chunks if c.section_path.startswith(f"{title} > 3. Requirements")]
    assert len(req) == 1, [c.section_path for c in req]
    packed = req[0]
    assert packed.section_path == f"{title} > 3. Requirements > 3.1"
    # Both clauses' distinctive text live in the single packed chunk.
    assert "graph-based detection" in packed.text  # 3.1's text
    assert "remediate" in packed.text  # 3.2's text

    # Top-level ## N. headings are still present (the heading split is preserved).
    assert f"{title} > 1. Purpose and Scope" in paths
    assert f"{title} > 2. Definitions" in paths
    for c in chunks:
        assert c.token_count <= CHUNK_MAX_TOKENS
        assert c.token_count > 0


def test_regulatory_oversize_clause_force_splits_under_ceiling() -> None:
    """A single numbered clause > 640 tokens is force-split, each piece ≤ ceiling and
    every piece keeps that clause's section_path (§6.1.3 step-4 carve-out).

    The no-SPLIT guarantee yields to the hard ceiling only for a clause that ALONE
    exceeds 640 tokens; the clause number still labels each resulting piece.
    """
    long_clause = " ".join(
        f"This is requirement sentence {i} with ample filler words to accumulate tokens."
        for i in range(120)
    )
    assert count_tokens(long_clause) > CHUNK_MAX_TOKENS  # precondition: oversize clause
    body = f"# Rule\n\n## 5. Controls\n\n5.1. {long_clause}\n"
    chunks = chunk_markdown(body, title="Rule", doc_type=REGULATORY_ANNOUNCEMENT)
    clause_chunks = [c for c in chunks if c.section_path.endswith("> 5.1")]
    assert len(clause_chunks) >= 2, [c.section_path for c in chunks]
    for c in clause_chunks:
        assert c.token_count <= CHUNK_MAX_TOKENS, c.token_count


def test_regulatory_section_without_numbering_falls_back() -> None:
    """A clause section whose body has no numbered lines uses the paragraph split.

    ``## 2. Definitions`` is a single unnumbered paragraph: it must still chunk
    (under the heading path, no clause suffix), not vanish.
    """
    doc = _load_mock(
        "2026-03-10_regulatory_announcement_cfpb_regulators-approve-industry-s-expanded-banking.json"
    )
    title = str(doc["title"])
    chunks = chunk_markdown(
        str(doc["body_markdown"]), title=title, doc_type=REGULATORY_ANNOUNCEMENT
    )
    defs = [c for c in chunks if c.section_path == f"{title} > 2. Definitions"]
    assert len(defs) == 1
    assert "covered institution" in defs[0].text


def test_generic_doc_types_unchanged_by_doc_type_param() -> None:
    """press_release / news_article / product_launch are byte-identical with or
    without ``doc_type`` (the §6.1.3 paragraph-group substrate — regression)."""
    doc = _load_mock(
        "2026-06-03_press_release_stripe_stripe-introduces-lumenguard-an-ai-powered-fraud.json"
    )
    body = str(doc["body_markdown"])
    title = str(doc["title"])
    baseline = chunk_markdown(body, title=title)
    for dt in ("press_release", "news_article", "product_launch"):
        assert chunk_markdown(body, title=title, doc_type=dt) == baseline, dt


def test_earnings_call_chunking_is_deterministic() -> None:
    """The speaker-turn path is pure: two calls yield identical Chunk lists."""
    doc = _load_mock("2026-05-04_earnings_call_chime_chime-q2-2026-earnings-call.json")
    body = str(doc["body_markdown"])
    title = str(doc["title"])
    first = chunk_markdown(body, title=title, doc_type=EARNINGS_CALL)
    second = chunk_markdown(body, title=title, doc_type=EARNINGS_CALL)
    assert first == second
    assert [c.chunk_index for c in first] == list(range(len(first)))


def test_oversize_speaker_turn_force_split_under_ceiling() -> None:
    """A single speaker turn > 640 tokens is force-split, each piece ≤ ceiling, and
    every piece keeps that speaker's section_path (§6.1.3 step-4 carve-out)."""
    long_turn = " ".join(
        f"This is sentence {i} of a very long monologue with filler words to grow tokens."
        for i in range(120)
    )
    body = f"# Call\n\n## Prepared Remarks\n\n**Olivia Moreau — CFO:** {long_turn}\n"
    chunks = chunk_markdown(body, title="Call", doc_type=EARNINGS_CALL)
    turn_chunks = [c for c in chunks if c.section_path.endswith("Olivia Moreau — CFO")]
    assert len(turn_chunks) >= 2  # the oversize turn was split
    for c in turn_chunks:
        assert c.token_count <= CHUNK_MAX_TOKENS, c.token_count
