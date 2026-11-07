"""
Chunking strategies with word-span tracking.

The notes corpus is parsed once into a normalized word stream per document.
Every word has a stable index, and every chunk remembers the word range it
covers (span_start, span_end). The dataset builder and the indexer share this
same coordinate system, so an evaluation can judge relevance by index overlap
between a returned chunk and a gold-answer paragraph instead of by chunk ids.

All chunking happens directly in word-index space: text is never searched for
and mapped back, so spans are exact, repeated passages cannot be mis-located,
and no chunk is ever silently dropped.

Shared building blocks
  * sentence units - each paragraph is split into sentences (abbreviation
                     aware). Units never cross paragraphs, and a unit longer
                     than ``target`` is cut into word windows.
  * packer         - greedily packs units up to ``target`` words, prefers to
                     cut at a paragraph boundary, and carries a whole number
                     of sentences (<= overlap words) into the next chunk.

The strategies
  * fixed        - sliding word window with overlap. Structure-blind baseline.
  * recursive    - packs sentences across the whole document, preferring
                   paragraph boundaries (paragraph > sentence > word window).
  * document     - same packer, but bounded by section; undersized adjacent
                   sections are merged so headings with two lines of text do
                   not become tiny chunks.
  * semantic     - sentence embeddings, a single global breakpoint threshold
                   (computed over within-section gaps), forced breaks at
                   section boundaries, then a min/max size pass so chunk size
                   is comparable with the other strategies. No overlap.
  * hierarchical - parents at 2x target and children at target, built with the
                   same packer. By default only the leaves are returned; each
                   leaf records its parent span so the parent can be fetched
                   at query time (see ``expand_to_parent``).

Notes
  * ``target`` and ``overlap`` count body words only; the prepended heading
    (see ``prepend_heading``) is extra.
  * Fallbacks are never silent: they are logged and counted in
    ``FALLBACK_COUNTS`` (or raised when ``strict=True``).
"""

from __future__ import annotations

import os

os.environ.setdefault("HF_HUB_DISABLE_TELEMETRY", "1")
os.environ.setdefault("HF_HUB_DOWNLOAD_TIMEOUT", "60")

import logging
import re
from bisect import bisect_right
from collections import Counter
from dataclasses import dataclass, field
from typing import NamedTuple

import numpy as np

from app.services.embedding import embedding_service
from app.services.page_cleaner import clean_markdown

logger = logging.getLogger(__name__)

# Count of silent-fallback events, e.g. {"semantic->recursive": 2}.
FALLBACK_COUNTS: Counter = Counter()

_PAGE_RE = re.compile(r"^\[\[PAGE (\d+)\]\]$")
_HEADING_RE = re.compile(r"^#{1,6}\s+(.+)$")
_MD_LINK_TOKEN_RE = re.compile(r"\[[^\]]*\]\([^)]*\)")
_MD_EMPH_RE = re.compile(r"[*_~]+")

_SENT_END_RE = re.compile(r"[.!?][\"')\]]*$")
_INITIALS_RE = re.compile(r"(?:[a-z]\.)+")  # "J.", "e.g.", "i.e.", "u.s."
_LIST_MARKER_RE = re.compile(r"\d{1,2}\.")  # "1.", "12."
_ABBREVIATIONS = frozenset(
    {
        "etc.", "vs.", "fig.", "figs.", "eq.", "eqs.", "sec.", "ch.", "cf.",
        "dr.", "mr.", "mrs.", "ms.", "prof.", "st.", "al.", "no.", "approx.",
        "resp.", "incl.", "est.", "dept.", "inc.", "ltd.",
    }
)

CHUNK_STRATEGIES = (
    "fixed",
    "recursive",
    "semantic",
    "document",
    "hierarchical",
)

STRATEGY_MAP = {
    "sentence": "recursive",
    "paragraph": "document",
}

_EMBED_BATCH_SIZE = 4          # small batches keep MPS/GPU memory bounded
_MIN_FRAC = 1 / 3              # chunks/sections below target*this get merged
_PARA_BREAK_FRAC = 0.5         # only cut back to a paragraph start if chunk >= target*this
_TAIL_FRAC = 0.25              # a final chunk adding < target*this new words is absorbed
_SEM_MAX_FRAC = 1.5            # semantic segments above target*this get re-split
_SEM_BREAKPOINT_PERCENTILE = 90


# --------------------------------------------------------------------------- #
# Data model
# --------------------------------------------------------------------------- #

@dataclass
class Paragraph:
    start: int
    end: int

@dataclass
class Section:
    heading: str
    paragraphs: list[Paragraph]

@dataclass
class ParsedDoc:
    words: list[str]
    sections: list[Section]
    word_pages: list[int] = field(default_factory=list)

@dataclass
class Chunk:
    span_start: int
    span_end: int
    text: str = ""
    heading: str = ""
    page_start: int | None = None
    page_end: int | None = None
    # True when the span runs across a section boundary; ``heading`` is then
    # the heading of the section where the chunk starts.
    crosses_section: bool = False
    # Hierarchical only: 0 = leaf, 1 = parent. Leaves carry their parent's span.
    level: int = 0
    parent_span_start: int | None = None
    parent_span_end: int | None = None

class _Unit(NamedTuple):
    start: int
    end: int
    para_start: bool
    sec: int


def span_overlap_fraction(a_start: int, a_end: int, b_start: int, b_end: int) -> float:
    """Fraction of the gold range [b_start, b_end) covered by [a_start, a_end)."""
    length = b_end - b_start
    if length <= 0:
        return 0.0
    intersection = max(0, min(a_end, b_end) - max(a_start, b_start))
    return intersection / length


# --------------------------------------------------------------------------- #
# Parsing
# --------------------------------------------------------------------------- #

def _is_noise_line(line: str) -> bool:
    stripped = line.strip()
    if not stripped:
        return False
    if _PAGE_RE.match(stripped):
        return True
    remainder = _MD_LINK_TOKEN_RE.sub("", line)
    remainder = _MD_EMPH_RE.sub("", remainder)
    return not remainder.strip()

def parse_document(text: str) -> ParsedDoc:
    text = clean_markdown(text)
    words: list[str] = []
    word_pages: list[int] = []
    sections: list[Section] = []
    current_page = 1

    def current_section() -> Section:
        if not sections:
            sections.append(Section("Introduction", []))
        return sections[-1]

    def flush_paragraph(para_start: int, para_end: int) -> None:
        if para_start >= 0 and para_end > para_start:
            current_section().paragraphs.append(Paragraph(para_start, para_end))

    para_start = -1
    for line in text.splitlines():
        stripped = line.strip()
        if not stripped:
            if para_start >= 0:
                flush_paragraph(para_start, len(words))
                para_start = -1
            continue

        heading = _HEADING_RE.match(stripped)
        if heading:
            if para_start >= 0:
                flush_paragraph(para_start, len(words))
                para_start = -1
            sections.append(Section(_MD_EMPH_RE.sub("", heading.group(1)).strip(), []))
            continue

        page_match = _PAGE_RE.match(stripped)
        if page_match:
            if para_start >= 0:
                flush_paragraph(para_start, len(words))
                para_start = -1
            current_page = int(page_match.group(1))
            continue

        if _is_noise_line(line):
            if para_start >= 0:
                flush_paragraph(para_start, len(words))
                para_start = -1
            continue

        if para_start < 0:
            para_start = len(words)
        tokens = [tok for tok in _MD_EMPH_RE.sub("", line).split() if tok]
        words.extend(tokens)
        word_pages.extend([current_page] * len(tokens))

    if para_start >= 0:
        flush_paragraph(para_start, len(words))

    return ParsedDoc(words=words, sections=[s for s in sections if s.paragraphs], word_pages=word_pages)

def merge_text(words: list[str], start: int, end: int, heading: str) -> str:
    body = " ".join(words[start:end]).strip()
    if heading and body:
        return f"# {heading}\n\n{body}"
    return body


# --------------------------------------------------------------------------- #
# Sentence units
# --------------------------------------------------------------------------- #

def _is_sentence_end(word: str) -> bool:
    if not _SENT_END_RE.search(word):
        return False
    core = word.rstrip("\"')]").lower()
    if core.endswith(("!", "?")):
        return True
    if core in _ABBREVIATIONS or _INITIALS_RE.fullmatch(core) or _LIST_MARKER_RE.fullmatch(core):
        return False
    return True

def _split_oversize(unit: _Unit, target: int) -> list[_Unit]:
    """Cut a unit longer than ``target`` (code block, unpunctuated list) into word windows."""
    if unit.end - unit.start <= target:
        return [unit]
    return [
        _Unit(a, min(a + target, unit.end), unit.para_start and a == unit.start, unit.sec)
        for a in range(unit.start, unit.end, target)
    ]

def _sentence_units(doc: ParsedDoc, target: int) -> list[_Unit]:
    """Sentence units for the whole document, in word order. Never cross paragraphs."""
    units: list[_Unit] = []
    for sec_idx, section in enumerate(doc.sections):
        for para in section.paragraphs:
            start = para.start
            first = True
            for i in range(para.start, para.end):
                if i == para.end - 1 or _is_sentence_end(doc.words[i]):
                    units.extend(_split_oversize(_Unit(start, i + 1, first, sec_idx), target))
                    first = False
                    start = i + 1
    return units


# --------------------------------------------------------------------------- #
# Packing
# --------------------------------------------------------------------------- #

def _pack_units(
    units: list[_Unit],
    target: int,
    overlap: int,
    break_frac: float = 0.0,
) -> list[tuple[int, int]]:
    """Pack units into chunks of about ``target`` words.

    Returns half-open unit-index ranges (lo, hi). Overlap is a whole number of
    trailing sentences totalling <= ``overlap`` words. When ``break_frac`` > 0 a
    full chunk is cut back to the last paragraph start that still leaves it at
    least ``break_frac * target`` words long. Every chunk adds at least one new
    unit, so the loop always makes progress.
    """
    n = len(units)
    sizes = [u.end - u.start for u in units]
    ranges: list[tuple[int, int]] = []
    i = 0
    prev_end = 0
    while i < n:
        must = max(i, prev_end) + 1  # include at least one unit not in the previous chunk
        j, total = i, 0
        while j < n and (j < must or total + sizes[j] <= target):
            total += sizes[j]
            j += 1

        if j < n and break_frac > 0 and not units[j].para_start:
            m, t = j, total
            while m > must:
                m -= 1
                t -= sizes[m]
                if units[m].para_start and t >= break_frac * target:
                    j = m
                    break

        ranges.append((i, j))
        prev_end = j
        if j >= n:
            break

        k, carried = j, 0
        while k > i + 1 and carried + sizes[k - 1] <= overlap:
            k -= 1
            carried += sizes[k]
        i = k

    # Absorb a final chunk that adds only a few new words.
    if len(ranges) >= 2 and ranges[-1][1] == n:
        prev_hi = ranges[-2][1]
        if sum(sizes[prev_hi:n]) < _TAIL_FRAC * target:
            ranges[-2] = (ranges[-2][0], n)
            ranges.pop()
    return ranges

def _pack_block(
    units: list[_Unit], lo: int, hi: int, target: int, overlap: int,
    break_frac: float = _PARA_BREAK_FRAC,
) -> list[tuple[int, int]]:
    return [(lo + a, lo + b) for a, b in _pack_units(units[lo:hi], target, overlap, break_frac)]

def _range_words(units: list[_Unit], r: tuple[int, int]) -> int:
    return units[r[1] - 1].end - units[r[0]].start

def _merge_small(
    ranges: list[tuple[int, int]],
    units: list[_Unit],
    min_words: int,
    max_words: int | None = None,
) -> list[tuple[int, int]]:
    """Merge adjacent unit ranges while the running one is below ``min_words``."""
    def fits(a: tuple[int, int], b: tuple[int, int]) -> bool:
        return max_words is None or _range_words(units, (a[0], b[1])) <= max_words

    out: list[tuple[int, int]] = []
    for r in ranges:
        if out and _range_words(units, out[-1]) < min_words and fits(out[-1], r):
            out[-1] = (out[-1][0], r[1])
        else:
            out.append(r)
    if len(out) >= 2 and _range_words(units, out[-1]) < min_words and fits(out[-2], out[-1]):
        out[-2] = (out[-2][0], out[-1][1])
        out.pop()
    return out

def _section_unit_ranges(units: list[_Unit]) -> list[tuple[int, int]]:
    ranges: list[tuple[int, int]] = []
    lo = 0
    for i in range(1, len(units) + 1):
        if i == len(units) or units[i].sec != units[lo].sec:
            ranges.append((lo, i))
            lo = i
    return ranges

def _document_blocks(units: list[_Unit], target: int) -> list[tuple[int, int]]:
    """Section-bounded blocks; sections smaller than target/3 are merged with a neighbour."""
    return _merge_small(_section_unit_ranges(units), units, max(1, int(target * _MIN_FRAC)))

def _ranges_to_chunks(units: list[_Unit], ranges: list[tuple[int, int]]) -> list[Chunk]:
    return [Chunk(units[lo].start, units[hi - 1].end) for lo, hi in ranges]


# --------------------------------------------------------------------------- #
# Finalisation (heading, pages, text)
# --------------------------------------------------------------------------- #

def _finalize(doc: ParsedDoc, chunks: list[Chunk], prepend_heading: bool) -> list[Chunk]:
    sec_starts = [s.paragraphs[0].start for s in doc.sections]

    def sec_of(word_idx: int) -> int:
        return max(0, bisect_right(sec_starts, word_idx) - 1)

    for c in chunks:
        if c.span_end <= c.span_start:
            continue
        if doc.sections:
            a, b = sec_of(c.span_start), sec_of(c.span_end - 1)
            c.heading = doc.sections[a].heading
            c.crosses_section = a != b
        c.text = merge_text(doc.words, c.span_start, c.span_end, c.heading if prepend_heading else "")
        if doc.word_pages:
            c.page_start = doc.word_pages[c.span_start]
            c.page_end = doc.word_pages[c.span_end - 1]
    return chunks


# --------------------------------------------------------------------------- #
# Strategies
# --------------------------------------------------------------------------- #

def _chunk_fixed(doc: ParsedDoc, target: int, overlap: int) -> list[Chunk]:
    """Sliding word window with overlap. Ignores paragraphs, sentences and sections."""
    n = len(doc.words)
    stride = max(1, target - overlap)
    chunks: list[Chunk] = []
    for start in range(0, n, stride):
        end = min(start + target, n)
        chunks.append(Chunk(start, end))
        if end >= n:
            break
    return chunks

def _chunk_recursive(doc: ParsedDoc, target: int, overlap: int) -> list[Chunk]:
    """Whole-document sentence packing that prefers paragraph boundaries."""
    units = _sentence_units(doc, target)
    ranges = _pack_units(units, target, overlap, _PARA_BREAK_FRAC)
    return _ranges_to_chunks(units, ranges)

def _chunk_document_based(doc: ParsedDoc, target: int, overlap: int) -> list[Chunk]:
    """Section-bounded sentence packing; undersized adjacent sections are merged."""
    units = _sentence_units(doc, target)
    ranges: list[tuple[int, int]] = []
    for lo, hi in _document_blocks(units, target):
        ranges.extend(_pack_block(units, lo, hi, target, overlap))
    return _ranges_to_chunks(units, ranges)

def _semantic_segments(doc: ParsedDoc, units: list[_Unit]) -> list[tuple[int, int]]:
    """Split units at embedding-distance peaks.

    The threshold is one percentile over all within-section gaps in the document
    (not per section), and section boundaries are always breaks.
    """
    n = len(units)
    if n == 1:
        return [(0, 1)]

    texts = [" ".join(doc.words[u.start:u.end]) for u in units]
    emb = np.asarray(
        embedding_service.get_document_embeddings_batch(texts, batch_size=_EMBED_BATCH_SIZE),
        dtype=np.float32,
    )
    if emb.ndim != 2 or emb.shape[0] != n:
        raise RuntimeError(f"expected {n} embeddings, got shape {emb.shape}")
    emb = emb / np.clip(np.linalg.norm(emb, axis=1, keepdims=True), 1e-9, None)

    dist = 1.0 - np.sum(emb[:-1] * emb[1:], axis=1)
    if n >= 3:  # light smoothing so one odd sentence is not a topic shift
        dist = np.convolve(np.pad(dist, (1, 1), mode="edge"), np.ones(3) / 3, mode="valid")

    same_section = np.array([units[i].sec == units[i + 1].sec for i in range(n - 1)])
    if same_section.sum() >= 3:
        threshold = float(np.percentile(dist[same_section], _SEM_BREAKPOINT_PERCENTILE))
    else:
        threshold = float("inf")

    segments: list[tuple[int, int]] = []
    lo = 0
    for i in range(n - 1):
        if (not same_section[i]) or dist[i] > threshold:
            segments.append((lo, i + 1))
            lo = i + 1
    segments.append((lo, n))
    return segments

def _chunk_semantic(doc: ParsedDoc, target: int, overlap: int, strict: bool = False) -> list[Chunk]:
    """Embedding-based topic segmentation, size-bounded to be comparable with the others.

    Small segments are merged (below target/3) and large ones are re-split
    (above target*1.5). There is no overlap between semantic chunks.
    """
    units = _sentence_units(doc, target)
    if not units:
        return []
    try:
        segments = _semantic_segments(doc, units)
    except Exception as exc:
        if strict:
            raise
        logger.warning("semantic chunking failed (%s); falling back to recursive for this document", exc)
        FALLBACK_COUNTS["semantic->recursive"] += 1
        return _chunk_recursive(doc, target, overlap)

    min_words = max(1, int(target * _MIN_FRAC))
    max_words = max(target + 1, int(target * _SEM_MAX_FRAC))
    segments = _merge_small(segments, units, min_words, max_words)

    ranges: list[tuple[int, int]] = []
    for lo, hi in segments:
        if _range_words(units, (lo, hi)) > max_words:
            ranges.extend(_pack_block(units, lo, hi, target, 0))
        else:
            ranges.append((lo, hi))
    return _ranges_to_chunks(units, ranges)

def _chunk_hierarchical(doc: ParsedDoc, target: int, overlap: int, levels: str = "leaves") -> list[Chunk]:
    """Parents at 2x target, children at target, both from the shared packer.

    Parents do not overlap each other; children overlap within their parent.
    Leaves record their parent's span. With ``levels="all"`` the parents are
    returned too (level=1) - index only one level, or duplicates will compete
    for top-k slots.
    """
    units = _sentence_units(doc, target)
    parent_size = max(target * 2, target + 1)
    chunks: list[Chunk] = []

    for lo, hi in _document_blocks(units, target):
        for pa, pb in _pack_block(units, lo, hi, parent_size, 0):
            ps, pe = units[pa].start, units[pb - 1].end
            kids = _pack_block(units, pa, pb, target, overlap)

            if len(kids) == 1 and (units[kids[0][0]].start, units[kids[0][1] - 1].end) == (ps, pe):
                # Parent and child are identical: keep one leaf.
                chunks.append(Chunk(ps, pe, parent_span_start=ps, parent_span_end=pe))
                continue

            if levels == "all":
                chunks.append(Chunk(ps, pe, level=1))
            for ka, kb in kids:
                chunks.append(
                    Chunk(units[ka].start, units[kb - 1].end, parent_span_start=ps, parent_span_end=pe)
                )
    return chunks


# --------------------------------------------------------------------------- #
# Public API
# --------------------------------------------------------------------------- #

def chunk_document(
    doc: ParsedDoc,
    strategy: str,
    target: int = 300,
    overlap: int = 45,
    *,
    prepend_heading: bool = True,
    hierarchical_levels: str = "leaves",
    strict: bool = False,
) -> list[Chunk]:
    """Chunk a parsed document using the specified strategy.

    prepend_heading      prepend "# <heading>" to every chunk's text (all
                         strategies alike); set False to keep text body-only.
    hierarchical_levels  "leaves" (default) or "all" (parents too, level=1).
    strict               raise instead of falling back when semantic chunking
                         fails (otherwise it is logged and counted in
                         FALLBACK_COUNTS).
    """
    if target <= 0:
        raise ValueError("target must be positive")
    if overlap < 0:
        raise ValueError("overlap must be non-negative")
    if hierarchical_levels not in ("leaves", "all"):
        raise ValueError("hierarchical_levels must be 'leaves' or 'all'")

    strategy = STRATEGY_MAP.get(strategy, strategy)
    if strategy not in CHUNK_STRATEGIES:
        raise ValueError(f"unknown strategy {strategy!r}; expected one of {CHUNK_STRATEGIES}")

    overlap = min(overlap, max(0, target - 1))
    if not doc.words:
        return []

    if strategy == "fixed":
        chunks = _chunk_fixed(doc, target, overlap)
    elif strategy == "recursive":
        chunks = _chunk_recursive(doc, target, overlap)
    elif strategy == "semantic":
        chunks = _chunk_semantic(doc, target, overlap, strict=strict)
    elif strategy == "document":
        chunks = _chunk_document_based(doc, target, overlap)
    else:  # hierarchical
        chunks = _chunk_hierarchical(doc, target, overlap, hierarchical_levels)

    return _finalize(doc, chunks, prepend_heading)

def expand_to_parent(doc: ParsedDoc, chunk: Chunk, prepend_heading: bool = True) -> str:
    """Text of a hierarchical leaf's parent (small-to-big retrieval). Leaves without a parent return their own text."""
    if chunk.parent_span_start is None or chunk.parent_span_end is None:
        return chunk.text
    parent = Chunk(chunk.parent_span_start, chunk.parent_span_end)
    _finalize(doc, [parent], prepend_heading)
    return parent.text

def chunk_size_stats(chunks: list[Chunk]) -> dict[str, float]:
    """Body-word size distribution, for checking that strategies are comparable."""
    sizes = sorted(c.span_end - c.span_start for c in chunks)
    if not sizes:
        return {"n": 0}

    def pct(p: float) -> int:
        return sizes[min(len(sizes) - 1, int(p * len(sizes)))]

    return {
        "n": len(sizes),
        "mean": sum(sizes) / len(sizes),
        "min": sizes[0],
        "p10": pct(0.10),
        "p50": pct(0.50),
        "p90": pct(0.90),
        "max": sizes[-1],
        "crossing_sections": sum(c.crosses_section for c in chunks),
    }