"""Structure-aware, token-bounded markdown chunker (Section 6.1).

Parse the markdown into a heading tree, split each leaf section into the
``doc_type``-specific *atomic units* of Section 6.1.3, then pack those units into
token-bounded chunks that carry the heading hierarchy (plus speaker/clause) as
``section_path`` and overlap their neighbours within a section.

Per-``doc_type`` atomic-unit rules (Section 6.1.3)
--------------------------------------------------
The common substrate is the blank-line-delimited **paragraph group** used by
``press_release`` / ``news_article`` / ``product_launch``. Two doc types refine it
(P3.1):

- ``earnings_call`` — **speaker-turn** units. A line shaped
  ``**{Name} — {Role}:** {text}`` (Section 6.1.3's ``**Name — Role:**`` detector)
  starts a new turn; the turn's ``{Name} — {Role}`` label is the unit's
  ``section_path`` suffix.
- ``regulatory_announcement`` — **numbered-clause** units. The corpus's
  top-level ``## N. Title`` clauses are already split by the heading stack; this
  adds the *nested* ``N.M.`` sub-clause rule (Section 6.1.3's
  ``^\\(?\\d+(\\.\\d+)*\\)?[.)]\\s`` detector), so ``3.1`` and ``3.2`` inside
  ``## 3. Requirements`` become distinct units with the clause number as their
  ``section_path`` suffix (Section 6.1.2 step 6's ``... > Section 4 > 4.2``).

Packing is **cross-unit and greedy** (the architect's resolution of the
§6.1.3-vs-step-3 tension): the per-``doc_type`` rule is used to *detect* atomic
units (for the no-split guarantee and ``section_path`` labelling), but consecutive
units — *including across a speaker or clause change* — are packed together toward
the 512-token target. A boundary is forced ONLY by the token ceiling (adding the
next unit would exceed the target), not by a speaker/clause change, so short
alternating Q&A turns and short numbered clauses no longer fragment into tiny
sub-floor chunks (the citation-quality failure §6.1.4 warns against). Each chunk's
``section_path`` carries the suffix of its **leading** unit, so a chunk dominated by
one substantive turn/clause is still attributable to that one speaker/clause
(§6.1.3's invariant for the common long-turn case); a single unit > 640 tokens is
force-split, its pieces all keeping that unit's suffix (step 4).

``doc_type=None`` (the default) keeps the generic paragraph-group behaviour for
every type — the P2.5 contract, unchanged.

Invariants (the contract Phase 3 retrieval depends on)
------------------------------------------------------
- Token counts use ``tiktoken`` ``cl100k_base`` — the tokenizer of the embedding
  model pinned in ``app/llm/models.py`` (Section 6.1), whose budget binds a chunk.
- No chunk exceeds :data:`CHUNK_MAX_TOKENS`; a single oversize unit (speaker turn
  or clause included) is force-split at sentence boundaries (Section 6.1.2 step 4 /
  6.1.3: "never split across chunks unless it individually exceeds 640 tokens").
- Adjacent chunks *within one leaf section* overlap by ~:data:`CHUNK_OVERLAP_RATIO`
  of the target, snapped backward to a sentence boundary (step 3). Overlap never
  bleeds across a leaf-section (heading) boundary — a new heading section starts a
  fresh chunk; a speaker/clause change does NOT (units pack greedily across it).
- ``section_path`` is the ``>``-joined heading trail plus the LEADING unit's
  speaker/clause suffix for the chunk; text before the first heading gets
  ``_preamble`` (step 6).
- A trailing chunk under :data:`TAIL_MERGE_THRESHOLD` is merged backward into the
  previous chunk *of the same leaf section* when the result still fits the ceiling
  (step 5); a whole section that is short stays its own chunk.
- ``chunk_index`` is sequential across the whole document, 0-based (step 7).

This module is **pure**: deterministic, no I/O, no DB, no network, no LLM. It
imports neither the OpenAI SDK nor any model-name literal (the encoding is
selected by its *encoding name* ``cl100k_base``, not a model name), so the §3.7
model-literal lint stays confined to ``app/llm/models.py``.
"""

from __future__ import annotations

import re
from dataclasses import dataclass
from functools import lru_cache

import tiktoken

# ---------------------------------------------------------------------------
# Global parameters (Section 6.1.1).
#
# Configuration-as-code, NOT env vars: changing any of these re-tokenizes the
# corpus and invalidates every stored embedding, so they are pinned in source
# and reviewed like a schema change.
# ---------------------------------------------------------------------------

CHUNK_TARGET_TOKENS = 512
"""Target chunk size in cl100k tokens (Section 6.1.1)."""

CHUNK_OVERLAP_RATIO = 0.15
"""Overlap fraction → ``round(512 * 0.15)`` = 77 tokens between adjacent
in-section chunks (Section 6.1.1)."""

CHUNK_MIN_TOKENS = 64
"""No chunk smaller than this is emitted standalone (Section 6.1.1)."""

CHUNK_MAX_TOKENS = 640
"""Hard ceiling. A unit exceeding this is force-split at sentence boundaries
(Section 6.1.1 / 6.1.2 step 4). No emitted chunk ever exceeds this."""

TAIL_MERGE_THRESHOLD = 128
"""A trailing chunk under this many tokens is merged backward into the previous
chunk of the same section, provided the merged size ≤ ``CHUNK_MAX_TOKENS``
(Section 6.1.1 tail-merge rule)."""

# Overlap token budget, derived once (77 for the §6 numbers above).
CHUNK_OVERLAP_TOKENS = round(CHUNK_TARGET_TOKENS * CHUNK_OVERLAP_RATIO)

# ``section_path`` for content that appears before the first heading (Section
# 6.1.2 step 6).
PREAMBLE_SECTION_PATH = "_preamble"

# The separator joining the heading stack into a ``section_path`` (Section 6.1.2
# step 6: "the ``>``-joined heading trail").
_SECTION_SEP = " > "

# The embedding tokenizer name. ``cl100k_base`` is the encoding *name* (NOT a
# model name) of the embedding model pinned in ``app/llm/models.py`` (Section
# 6.1). Selecting the encoding by name (not by model) keeps the model-literal
# grep guard single-file (app/llm/models.py).
_ENCODING_NAME = "cl100k_base"


@lru_cache(maxsize=1)
def _encoding() -> tiktoken.Encoding:
    """The cached cl100k_base encoding (loaded once per process)."""
    return tiktoken.get_encoding(_ENCODING_NAME)


def count_tokens(text: str) -> int:
    """Return the cl100k token count of ``text`` (Section 6.1)."""
    return len(_encoding().encode(text))


# ---------------------------------------------------------------------------
# The Chunk value object.
# ---------------------------------------------------------------------------


@dataclass(frozen=True, slots=True)
class Chunk:
    """One token-bounded chunk of a document, ready to embed and persist.

    Maps onto ``document_chunks`` columns (P1.5): :attr:`chunk_index`,
    :attr:`text`, :attr:`token_count`, :attr:`section_path`.

    :attr:`text` is the **raw** chunk text — exactly what is stored in
    ``document_chunks.text`` and what verbatim-quote verification (Section 6.5.2)
    runs against. The title/section-path prefix used for the embedding vector
    (Section 6.2.2) is applied separately by :func:`embedding_input`; it is NOT
    part of :attr:`text` and is NOT counted in :attr:`token_count`.
    """

    chunk_index: int
    text: str
    token_count: int
    section_path: str


# ---------------------------------------------------------------------------
# Markdown structure parsing.
# ---------------------------------------------------------------------------

# ATX heading: 1–6 leading '#', then at least one space, then the title text.
# Trailing '#' (closed ATX, e.g. "## Title ##") are stripped. We do not treat
# '#' inside fenced code blocks as headings (handled in the parser below).
_HEADING_RE = re.compile(r"^(#{1,6})[ \t]+(.*?)[ \t]*#*[ \t]*$")

# A fenced code block delimiter (``` or ~~~), optionally indented up to 3 spaces.
_FENCE_RE = re.compile(r"^[ \t]{0,3}(`{3,}|~{3,})")


@dataclass(frozen=True, slots=True)
class _Section:
    """A leaf section: a heading trail plus the raw body text under it."""

    section_path: str
    text: str


def _strip_atx(title: str) -> str:
    """Normalise an ATX heading title (collapse internal whitespace runs)."""
    return re.sub(r"\s+", " ", title).strip()


def parse_sections(body_markdown: str) -> list[_Section]:
    """Split markdown into ``(section_path, body_text)`` leaf sections.

    Walks ATX headings (``#``..``######``) maintaining a heading STACK: a deeper
    heading pushes, a shallower-or-equal heading pops back to its level (Section
    6.1.2 step 1). Body lines accumulate under the current heading trail. Text
    before the first heading is assigned ``_preamble`` (step 6). Headings inside
    fenced code blocks are treated as ordinary text, not structure.

    Empty sections (a heading immediately followed by a deeper heading, with no
    body) are dropped — they contribute their title to descendants' paths but
    carry no chunkable text.
    """
    sections: list[_Section] = []
    # Heading stack entries: (level, normalised_title).
    stack: list[tuple[int, str]] = []
    buffer: list[str] = []
    current_path = PREAMBLE_SECTION_PATH
    in_fence = False
    fence_marker = ""

    def flush() -> None:
        text = "\n".join(buffer).strip()
        buffer.clear()
        if text:
            sections.append(_Section(section_path=current_path, text=text))

    def path_from_stack() -> str:
        if not stack:
            return PREAMBLE_SECTION_PATH
        return _SECTION_SEP.join(title for _level, title in stack)

    for line in body_markdown.splitlines():
        fence = _FENCE_RE.match(line)
        if fence:
            marker = fence.group(1)
            if not in_fence:
                in_fence = True
                fence_marker = marker[0]  # ` or ~
            elif marker[0] == fence_marker:
                in_fence = False
            # NOTE(P3 connectors): unclosed fence swallows tail section_path;
            # revisit when real (non-corpus) connectors land. Corpus is
            # fence-free so this edge-case is benign for the v1 corpus path.
            buffer.append(line)
            continue

        heading = None if in_fence else _HEADING_RE.match(line)
        if heading is None:
            buffer.append(line)
            continue

        # A heading boundary: emit whatever accumulated under the prior trail.
        flush()
        level = len(heading.group(1))
        title = _strip_atx(heading.group(2))
        # Pop to a strictly-shallower parent, then push this heading.
        while stack and stack[-1][0] >= level:
            stack.pop()
        stack.append((level, title))
        current_path = path_from_stack()

    flush()
    return sections


# ---------------------------------------------------------------------------
# Sentence / paragraph segmentation (used for overlap snapping and force-split).
# ---------------------------------------------------------------------------

# Paragraphs are blank-line delimited (Section 6.1.3 paragraph-group rule).
_PARAGRAPH_SPLIT_RE = re.compile(r"\n[ \t]*\n+")

# A naive sentence boundary: terminal punctuation (. ! ?) optionally followed by
# a closing quote/bracket, then whitespace. Good enough for the corpus and for
# snapping overlap backward to a clean boundary; the chunker degrades gracefully
# (falls back to a raw token cut) when no boundary is found.
_SENTENCE_BOUNDARY_RE = re.compile(r'(?<=[.!?])["\')\]]*\s+')


def _split_paragraphs(text: str) -> list[str]:
    """Split a section body into blank-line-delimited paragraph units."""
    return [p.strip() for p in _PARAGRAPH_SPLIT_RE.split(text) if p.strip()]


def _split_sentences(text: str) -> list[str]:
    """Split ``text`` into sentences (whitespace-trimmed, empties dropped)."""
    parts = _SENTENCE_BOUNDARY_RE.split(text)
    return [s.strip() for s in parts if s.strip()]


# ---------------------------------------------------------------------------
# Per-doc_type atomic units (Section 6.1.3).
#
# A doc-type unitizer turns one leaf-section body into a list of ``_DocUnit``s.
# Each unit carries the chunkable ``text`` plus an optional ``section_suffix``
# (the speaker label or clause number) appended to the section's heading path. The
# packer (``_pack_section``) packs consecutive units greedily ACROSS speaker/clause
# changes toward the 512 target, labelling each chunk by its LEADING unit's suffix
# — so a chunk dominated by one substantive turn/clause stays attributable to that
# speaker/clause (Section 6.1.3), while short consecutive units pack together to
# honour the 64-token floor and avoid the fragmentation §6.1.4 warns against.
# ---------------------------------------------------------------------------

# The doc types whose §6.1.3 atomic-unit rule refines the generic paragraph group.
EARNINGS_CALL = "earnings_call"
REGULATORY_ANNOUNCEMENT = "regulatory_announcement"

# Earnings-call SPEAKER TURN: a line opening with ``**{label}:**`` starts a new
# turn (Section 6.1.3's ``**Name — Role:**`` detector). Group 1 is the whole
# ``{label}`` (the corpus's ``{Name} — {Role}``, em dash and all) appended to
# ``section_path`` — the separator is not special-cased, so ``{Name} - {Role}`` or
# any ``**text:**`` opener works too. Matched only at line start (``re.MULTILINE``):
# the bold marker is the turn delimiter, never a mid-paragraph bold span.
_SPEAKER_TURN_RE = re.compile(r"^\*\*([^*\n]+?):\*\*[ \t]*", re.MULTILINE)

# Regulatory NUMBERED (sub-)CLAUSE: a line opening with ``N.`` / ``N.M.`` /
# ``(N)`` style numbering (Section 6.1.3's ``^\(?\d+(\.\d+)*\)?[.)]\s`` detector).
# Group 1 is the bare clause number (e.g. ``3.1``) appended to ``section_path``.
# The top-level ``## N. Title`` clauses are already split by the heading stack, so
# in practice this fires on the NESTED ``N.M.`` sub-clauses that live as paragraph
# lines inside a section body.
_CLAUSE_RE = re.compile(r"^\(?(\d+(?:\.\d+)*)\)?[.)][ \t]+", re.MULTILINE)


@dataclass(frozen=True, slots=True)
class _DocUnit:
    """One atomic unit of a section body plus its ``section_path`` suffix.

    ``section_suffix`` is ``""`` for the generic paragraph-group unit (the unit
    inherits the section's heading path unchanged), or the speaker label / clause
    number that §6.1.3 appends to the path for ``earnings_call`` /
    ``regulatory_announcement``.
    """

    text: str
    section_suffix: str


def _generic_units(section_text: str) -> list[_DocUnit]:
    """Paragraph-group units (the press_release/news/product_launch substrate)."""
    return [_DocUnit(text=p, section_suffix="") for p in _split_paragraphs(section_text)]


def _split_on_marker(section_text: str, marker_re: re.Pattern[str]) -> list[tuple[str, str]]:
    """Split ``section_text`` at every ``marker_re`` line-start into (label, body).

    Returns ``(captured_label, segment_text)`` for each marker occurrence, where
    ``segment_text`` spans from one marker up to (but excluding) the next. Text
    BEFORE the first marker is returned with an empty label so the caller can keep
    it as an unlabelled unit (e.g. a clause section's lead-in paragraph). Returns
    ``[]`` when the marker never matches, signalling the caller to fall back to the
    generic paragraph split.
    """
    matches = list(marker_re.finditer(section_text))
    if not matches:
        return []
    segments: list[tuple[str, str]] = []
    # Any lead-in text before the first marker stays an unlabelled segment.
    lead = section_text[: matches[0].start()].strip()
    if lead:
        segments.append(("", lead))
    for i, match in enumerate(matches):
        end = matches[i + 1].start() if i + 1 < len(matches) else len(section_text)
        body = section_text[match.start() : end].strip()
        if body:
            segments.append((match.group(1).strip(), body))
    return segments


def _speaker_turn_units(section_text: str) -> list[_DocUnit]:
    """Earnings-call speaker-turn units (Section 6.1.3).

    Each ``**{Name} — {Role}:**`` line opens a turn; the body (including the bold
    speaker line) is the unit text and the ``{Name} — {Role}`` label is the
    ``section_suffix``. A section with no speaker markers (e.g. a preamble note)
    falls back to the generic paragraph split.
    """
    segments = _split_on_marker(section_text, _SPEAKER_TURN_RE)
    if not segments:
        return _generic_units(section_text)
    return [_DocUnit(text=body, section_suffix=label) for label, body in segments]


def _clause_units(section_text: str) -> list[_DocUnit]:
    """Regulatory numbered-(sub)clause units (Section 6.1.3).

    Each ``N.M.`` line opens a clause; the clause number is the ``section_suffix``.
    A section with no numbered lines (e.g. ``## 2. Definitions`` whose body is a
    single unnumbered paragraph) falls back to the generic paragraph split.
    """
    segments = _split_on_marker(section_text, _CLAUSE_RE)
    if not segments:
        return _generic_units(section_text)
    return [_DocUnit(text=body, section_suffix=label) for label, body in segments]


def _unitize(section_text: str, doc_type: str | None) -> list[_DocUnit]:
    """Dispatch a section body to its §6.1.3 atomic-unit rule for ``doc_type``."""
    if doc_type == EARNINGS_CALL:
        return _speaker_turn_units(section_text)
    if doc_type == REGULATORY_ANNOUNCEMENT:
        return _clause_units(section_text)
    # press_release / news_article / product_launch / None -> paragraph groups.
    return _generic_units(section_text)


# ---------------------------------------------------------------------------
# Overlap.
# ---------------------------------------------------------------------------


def _overlap_prefix(prev_text: str) -> str:
    """Return the trailing ~``CHUNK_OVERLAP_TOKENS`` of ``prev_text``.

    Snaps the cut **backward to the nearest sentence boundary** (Section 6.1.2
    step 3: "aligned backward to the nearest sentence boundary") so the carried
    overlap is whole sentences, not a mid-word token slice. If the final sentence
    alone already exceeds the overlap budget, we fall back to a raw token slice
    of the tail so the overlap stays bounded and still shares leading tokens with
    the next chunk.
    """
    if not prev_text:
        return ""
    sentences = _split_sentences(prev_text)
    if len(sentences) > 1:
        carried: list[str] = []
        tokens = 0
        # Accumulate whole sentences from the end until we reach the budget.
        # NOTE: the budget guard must fire even on the FIRST (last) sentence so
        # that a single run-on sentence longer than CHUNK_OVERLAP_TOKENS does NOT
        # get admitted whole. When the guard trips on the very first iteration,
        # `carried` stays empty → candidate is "" → we fall through to the raw
        # token-tail branch below, keeping the overlap bounded. (§6.1.2 step 3)
        for sentence in reversed(sentences):
            stoks = count_tokens(sentence)
            if tokens + stoks > CHUNK_OVERLAP_TOKENS:
                break
            carried.insert(0, sentence)
            tokens += stoks
            if tokens >= CHUNK_OVERLAP_TOKENS:
                break
        candidate = " ".join(carried)
        # Only accept the sentence-aligned overlap when it is meaningfully
        # smaller than the whole chunk (otherwise we'd "overlap" the entire
        # previous chunk and make no forward progress).
        if candidate and count_tokens(candidate) < count_tokens(prev_text):
            return candidate
    # Fallback: raw token tail (single huge sentence, or sentence split failed).
    enc = _encoding()
    ids = enc.encode(prev_text)
    if len(ids) <= CHUNK_OVERLAP_TOKENS:
        return ""
    return enc.decode(ids[-CHUNK_OVERLAP_TOKENS:]).strip()


# ---------------------------------------------------------------------------
# Packing a single section's units into chunks.
# ---------------------------------------------------------------------------


def _force_split_unit(unit: str) -> list[str]:
    """Split an oversize (> ``CHUNK_MAX_TOKENS``) unit at sentence boundaries.

    Section 6.1.2 step 4: pack the unit's sentences with the same 512/77 scheme.
    A single sentence that *itself* exceeds the ceiling is hard-split on raw
    tokens (last resort — keeps the ceiling invariant absolute).
    """
    sentences = _split_sentences(unit)
    if len(sentences) <= 1:
        return _hard_split_tokens(unit)

    pieces: list[str] = []
    current = ""
    for sentence in sentences:
        candidate = f"{current} {sentence}".strip() if current else sentence
        if current and count_tokens(candidate) > CHUNK_TARGET_TOKENS:
            pieces.append(current)
            overlap = _overlap_prefix(current)
            current = f"{overlap} {sentence}".strip() if overlap else sentence
        else:
            current = candidate
        # A lone sentence longer than the ceiling must itself be hard-split.
        if count_tokens(current) > CHUNK_MAX_TOKENS:
            pieces.extend(_hard_split_tokens(current)[:-1])
            current = _hard_split_tokens(current)[-1]
    if current:
        pieces.append(current)
    return pieces


def _hard_split_tokens(text: str) -> list[str]:
    """Last-resort raw-token split into ≤ ``CHUNK_MAX_TOKENS`` slices."""
    enc = _encoding()
    ids = enc.encode(text)
    if len(ids) <= CHUNK_MAX_TOKENS:
        return [text]
    step = CHUNK_TARGET_TOKENS
    pieces: list[str] = []
    start = 0
    while start < len(ids):
        end = min(start + step, len(ids))
        pieces.append(enc.decode(ids[start:end]).strip())
        if end == len(ids):
            break
        start = end - CHUNK_OVERLAP_TOKENS  # carry overlap tokens
    return pieces


def _pack_section(units: list[_DocUnit]) -> list[tuple[str, str]]:
    """Greedily pack ``units`` into ≤ ``CHUNK_TARGET_TOKENS`` ``(text, suffix)`` chunks.

    Packing is **cross-unit** (Section 6.1.2 step 3 / 6.1.3, architect's resolution
    of the §6.1.3-vs-step-3 tension): consecutive atomic units — even a different
    speaker or a different clause — are packed together toward the 512 target. A new
    chunk is forced ONLY when adding the next unit would exceed the target (then the
    next chunk is seeded with the previous chunk's overlap prefix, step 3) or when a
    single unit exceeds ``CHUNK_MAX_TOKENS`` (force-split first, step 4). This honours
    the 64-token floor and avoids the speaker/clause fragmentation §6.1.4 warns
    against, while the per-unit *detection* (and the no-split guarantee) is preserved.

    Each emitted chunk carries the ``section_suffix`` of its **leading** unit (the
    first unit packed into it), so its ``section_path`` reflects that leading
    speaker/clause. A chunk holding a single long turn/clause therefore stays
    attributable to that one speaker/clause (the substantive-turn case §6.1.3 cares
    about); short consecutive units pack together and the chunk is labelled by
    whichever unit opened it. Tail-merge (step 5) is applied last (within this
    section; a merged tail keeps the leading chunk's suffix).
    """
    # Pre-expand any oversize unit into ceiling-safe sub-units, preserving each
    # piece's suffix (all pieces of one force-split unit keep that unit's
    # speaker/clause label — the §6.1.3 step-4 carve-out).
    expanded: list[_DocUnit] = []
    for unit in units:
        if count_tokens(unit.text) > CHUNK_MAX_TOKENS:
            expanded.extend(
                _DocUnit(text=piece, section_suffix=unit.section_suffix)
                for piece in _force_split_unit(unit.text)
            )
        else:
            expanded.append(unit)

    # Greedy pack. ``current`` is the open chunk text; ``lead_suffix`` is the
    # section_suffix of the unit that opened it (used for the chunk's section_path).
    chunks: list[tuple[str, str]] = []
    current = ""
    lead_suffix = ""
    for unit in expanded:
        candidate = f"{current}\n\n{unit.text}".strip() if current else unit.text
        if current and count_tokens(candidate) > CHUNK_TARGET_TOKENS:
            # Close the current chunk and start a new one seeded with overlap. The
            # new chunk's leading unit is this one, so it labels the next chunk.
            chunks.append((current, lead_suffix))
            overlap = _overlap_prefix(current)
            current = f"{overlap}\n\n{unit.text}".strip() if overlap else unit.text
            lead_suffix = unit.section_suffix
            # The seeded chunk could exceed the ceiling if overlap + unit is big;
            # guard the invariant by force-splitting it (pieces keep this suffix).
            if count_tokens(current) > CHUNK_MAX_TOKENS:
                forced = _force_split_unit(current)
                chunks.extend((piece, lead_suffix) for piece in forced[:-1])
                current = forced[-1]
        else:
            if not current:
                lead_suffix = unit.section_suffix
            current = candidate
    if current:
        chunks.append((current, lead_suffix))

    return _apply_tail_merge(chunks)


def _apply_tail_merge(chunks: list[tuple[str, str]]) -> list[tuple[str, str]]:
    """Merge a sub-``TAIL_MERGE_THRESHOLD`` final chunk backward (Section 6.1.1).

    Only the *trailing* chunk of a section is eligible, and only when the merge
    keeps the result ≤ ``CHUNK_MAX_TOKENS``. The merged chunk keeps the **previous**
    chunk's leading suffix (the tail folds into it). A short *whole* section (a
    single chunk) is left as-is — there is nothing to merge into, and Section 6.1.1
    permits a standalone short section.
    """
    if len(chunks) < 2:
        return chunks
    last_text, _last_suffix = chunks[-1]
    if count_tokens(last_text) >= TAIL_MERGE_THRESHOLD:
        return chunks
    prev_text, prev_suffix = chunks[-2]
    merged = f"{prev_text}\n\n{last_text}".strip()
    if count_tokens(merged) <= CHUNK_MAX_TOKENS:
        return [*chunks[:-2], (merged, prev_suffix)]
    # Merge would breach the ceiling: keep the short tail standalone.
    return chunks


# ---------------------------------------------------------------------------
# Public API.
# ---------------------------------------------------------------------------


def _join_section_path(base: str, suffix: str) -> str:
    """Append a §6.1.3 speaker/clause ``suffix`` to a section's heading path.

    ``base`` is the leaf section's heading trail; ``suffix`` is the speaker label
    or clause number (``""`` for a generic paragraph-group unit, which inherits the
    base unchanged). A suffix on a ``_preamble`` base replaces the sentinel (a
    labelled unit is no longer "before the first heading").
    """
    if not suffix:
        return base
    if base == PREAMBLE_SECTION_PATH:
        return suffix
    return f"{base}{_SECTION_SEP}{suffix}"


def chunk_markdown(
    body_markdown: str, *, title: str | None = None, doc_type: str | None = None
) -> list[Chunk]:
    """Chunk ``body_markdown`` into token-bounded, heading-aware :class:`Chunk`s.

    Section 6.1.2 algorithm with the Section 6.1.3 per-``doc_type`` atomic-unit
    rules: ``earnings_call`` *detects* **speaker turns** (the ``{Name} — {Role}``
    label) and ``regulatory_announcement`` *detects* **numbered (sub-)clauses** (the
    clause number); ``doc_type`` ``None`` / ``press_release`` / ``news_article`` /
    ``product_launch`` use the generic **paragraph-group** substrate. Consecutive
    units within one leaf (heading) section pack together greedily toward the budget
    **across speaker/clause changes** (the architect's resolution of the
    §6.1.3-vs-step-3 tension): only a new heading section, or the token ceiling,
    starts a fresh chunk — a speaker/clause change does not. Each chunk's
    ``section_path`` carries the suffix of its **leading** unit, so a chunk dominated
    by one substantive turn/clause stays attributable to that speaker/clause
    (Section 6.1.3), while short consecutive turns/clauses pack together to honour
    the 64-token floor and avoid the fragmentation §6.1.4 warns against.

    ``title`` is accepted for API symmetry with :func:`embedding_input`, but does
    **not** alter the chunk text or ``section_path`` — the document's own ``# Title``
    heading (when present in ``body_markdown``) already becomes the root of every
    ``section_path`` via the heading stack. (The title is prepended only to the
    *embedding input*, never to the stored chunk text — Section 6.2.2.)

    Returns chunks with a contiguous ``chunk_index`` 0..n-1 in document order.
    Overlap is applied only *within* one leaf (heading) section; each new heading
    section starts a fresh chunk. Returns ``[]`` for empty/whitespace-only input.
    """
    _ = title  # documented no-op for chunk text; see docstring + embedding_input.
    chunks: list[Chunk] = []
    index = 0
    for section in parse_sections(body_markdown):
        units = _unitize(section.text, doc_type)
        if not units:
            continue
        # Pack ALL of a leaf section's consecutive units greedily toward the target
        # (cross-unit — a speaker/clause change does NOT force a boundary, only the
        # ceiling does; Section 6.1.2 step 3, architect's resolution of §6.1.3).
        # Each chunk's section_path is the heading trail + the LEADING unit's
        # speaker/clause suffix, so a chunk dominated by one substantive turn/clause
        # stays attributable to that speaker/clause (Section 6.1.3); overlap and
        # tail-merge stay within this one section.
        for chunk_text, lead_suffix in _pack_section(units):
            chunks.append(
                Chunk(
                    chunk_index=index,
                    text=chunk_text,
                    token_count=count_tokens(chunk_text),
                    section_path=_join_section_path(section.section_path, lead_suffix),
                )
            )
            index += 1
    return chunks


def embedding_input(chunk: Chunk, title: str) -> str:
    """Build the title-prefixed string to **embed** for ``chunk`` (Section 6.2.2).

    The embedded string is NOT the bare chunk; it injects document-level context
    so the vector lands near queries naming the document's competitor/product::

        {title}
        {section_path}

        {chunk text}

    The bare :attr:`Chunk.text` (without this prefix) is what is stored in
    ``document_chunks.text`` and what verbatim-quote verification runs against
    (Section 6.2.2); this prefix exists only to shape the embedding vector and is
    reconstructable, so it is never persisted. ``token_count`` excludes it.

    The ``section_path`` line is omitted for ``_preamble`` (it carries no useful
    heading context).
    """
    section_line = "" if chunk.section_path == PREAMBLE_SECTION_PATH else chunk.section_path
    header = f"{title.strip()}\n{section_line}".rstrip()
    return f"{header}\n\n{chunk.text}"


__all__ = [
    "CHUNK_TARGET_TOKENS",
    "CHUNK_OVERLAP_RATIO",
    "CHUNK_OVERLAP_TOKENS",
    "CHUNK_MIN_TOKENS",
    "CHUNK_MAX_TOKENS",
    "TAIL_MERGE_THRESHOLD",
    "PREAMBLE_SECTION_PATH",
    "EARNINGS_CALL",
    "REGULATORY_ANNOUNCEMENT",
    "Chunk",
    "count_tokens",
    "parse_sections",
    "chunk_markdown",
    "embedding_input",
]
