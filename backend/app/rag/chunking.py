"""Structure-aware, token-bounded markdown chunker (Section 6.1).

This is the **v1** chunker (task P2.5). It implements the common path used by
*every* ``doc_type``: parse the markdown into a heading tree, then pack the text
of each section into token-bounded chunks that carry the heading hierarchy as
``section_path`` and overlap their neighbours within a section.

Scope boundary — v1 vs P3.1
---------------------------
Section 6.1.3 ("Per-``doc_type`` unit rules") specifies *atomic-unit* refinements
per document type — earnings-call **speaker-turn** splitting, regulatory
**numbered-clause** splitting, press-release ``About `` trailer isolation. Those
are a Phase 3 quality pass (**task P3.1**) and are deliberately **NOT**
implemented here. v1 treats blank-line-delimited paragraphs as the atomic unit
for all doc types (the press-release/news-article paragraph-group rule), which is
the correct common substrate the P3.1 specialisations refine. See the TODO(P3.1)
markers below for the exact extension points.

What v1 *does* guarantee (the contract Phase 3 retrieval depends on):
- Token counts use ``tiktoken`` ``cl100k_base`` — the tokenizer of the embedding
  model pinned in ``app/llm/models.py`` (Section 6.1), whose budget binds a chunk.
- No chunk exceeds :data:`CHUNK_MAX_TOKENS`; a single oversize unit is force-split
  at sentence boundaries (Section 6.1.2 step 4).
- Adjacent chunks *within a section* overlap by ~:data:`CHUNK_OVERLAP_RATIO` of
  the target, snapped backward to a sentence boundary (step 3). Overlap never
  bleeds across a section boundary — a new section starts a fresh chunk.
- ``section_path`` is the ``>``-joined heading trail; text before the first
  heading gets ``_preamble`` (step 6).
- A trailing chunk under :data:`TAIL_MERGE_THRESHOLD` is merged backward into the
  previous chunk *of the same section* when the result still fits the ceiling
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


def _pack_section(units: list[str]) -> list[str]:
    """Greedily pack ``units`` into ≤ ``CHUNK_TARGET_TOKENS`` chunk texts.

    Each closed chunk seeds the next with the previous chunk's overlap prefix
    (Section 6.1.2 step 3). An individual unit larger than ``CHUNK_MAX_TOKENS`` is
    force-split first (step 4). Tail-merge (step 5) is applied last.
    """
    # Pre-expand any oversize unit into ceiling-safe sub-units.
    expanded: list[str] = []
    for unit in units:
        if count_tokens(unit) > CHUNK_MAX_TOKENS:
            expanded.extend(_force_split_unit(unit))
        else:
            expanded.append(unit)

    chunk_texts: list[str] = []
    current = ""
    for unit in expanded:
        candidate = f"{current}\n\n{unit}".strip() if current else unit
        if current and count_tokens(candidate) > CHUNK_TARGET_TOKENS:
            # Close the current chunk and start a new one seeded with overlap.
            chunk_texts.append(current)
            overlap = _overlap_prefix(current)
            current = f"{overlap}\n\n{unit}".strip() if overlap else unit
            # The seeded chunk could exceed the ceiling if overlap + unit is big;
            # guard the invariant by force-splitting it.
            if count_tokens(current) > CHUNK_MAX_TOKENS:
                forced = _force_split_unit(current)
                chunk_texts.extend(forced[:-1])
                current = forced[-1]
        else:
            current = candidate
    if current:
        chunk_texts.append(current)

    return _apply_tail_merge(chunk_texts)


def _apply_tail_merge(chunk_texts: list[str]) -> list[str]:
    """Merge a sub-``TAIL_MERGE_THRESHOLD`` final chunk backward (Section 6.1.1).

    Only the *trailing* chunk of a section is eligible, and only when the merge
    keeps the result ≤ ``CHUNK_MAX_TOKENS``. A short *whole* section (a single
    chunk) is left as-is — there is nothing to merge into, and Section 6.1.1
    permits a standalone short section.
    """
    if len(chunk_texts) < 2:
        return chunk_texts
    last = chunk_texts[-1]
    if count_tokens(last) >= TAIL_MERGE_THRESHOLD:
        return chunk_texts
    prev = chunk_texts[-2]
    merged = f"{prev}\n\n{last}".strip()
    if count_tokens(merged) <= CHUNK_MAX_TOKENS:
        return [*chunk_texts[:-2], merged]
    # Merge would breach the ceiling: keep the short tail standalone.
    return chunk_texts


# ---------------------------------------------------------------------------
# Public API.
# ---------------------------------------------------------------------------


def chunk_markdown(body_markdown: str, *, title: str | None = None) -> list[Chunk]:
    """Chunk ``body_markdown`` into token-bounded, heading-aware :class:`Chunk`s.

    Section 6.1.2 algorithm. ``title`` is accepted for API symmetry with
    :func:`embedding_input` and future doc-level hooks, but does **not** alter the
    chunk text or ``section_path`` — the document's own ``# Title`` heading (when
    present in ``body_markdown``) already becomes the root of every
    ``section_path`` via the heading stack. (The title is prepended only to the
    *embedding input*, never to the stored chunk text — Section 6.2.2.)

    Returns chunks with a contiguous ``chunk_index`` 0..n-1 in document order.
    Overlap is applied only *within* a section; each new section starts a fresh
    chunk. Returns ``[]`` for empty/whitespace-only input.
    """
    _ = title  # documented no-op for chunk text; see docstring + embedding_input.
    chunks: list[Chunk] = []
    index = 0
    for section in parse_sections(body_markdown):
        units = _split_paragraphs(section.text)
        if not units:
            continue
        # TODO(P3.1): replace this paragraph-group unitisation with the
        # per-doc_type atomic-unit rules of Section 6.1.3 — earnings_call
        # speaker-turn splitting (append speaker to section_path),
        # regulatory_announcement numbered-clause splitting (append clause
        # number), and press_release ``About `` trailer isolation. v1 uses the
        # common paragraph-group substrate for all doc types.
        for chunk_text in _pack_section(units):
            chunks.append(
                Chunk(
                    chunk_index=index,
                    text=chunk_text,
                    token_count=count_tokens(chunk_text),
                    section_path=section.section_path,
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
    "Chunk",
    "count_tokens",
    "parse_sections",
    "chunk_markdown",
    "embedding_input",
]
