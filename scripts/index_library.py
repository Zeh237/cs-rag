import argparse
import json
import os
import re
from collections import Counter

os.environ.setdefault("HF_HUB_DISABLE_TELEMETRY", "1")
os.environ.setdefault("HF_HUB_DOWNLOAD_TIMEOUT", "60")

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from elasticsearch.helpers import bulk

from app.core.config import settings
from app.db.session import get_or_create_department
from app.services.chunking import (
    CHUNK_STRATEGIES,
    FALLBACK_COUNTS,
    Chunk,
    chunk_document,
    chunk_size_stats,
    expand_to_parent,
    parse_document,
)
from app.services.document import document_processor
from app.services.elasticsearch import es_service
from app.services.embedding import embedding_service
from app.services.pdf import pdf_service
from app.services.page_cleaner import clean_page_texts

SUPPORTED_EXTENSIONS = {".pdf", ".txt", ".md"}

EXTRACTION_METHODS = ("vlm", "fitz-raw", "fitz-clean")

_EXTRACTION_ALIASES = {
    "fitz_raw": "fitz-raw",
    "fitz_clean": "fitz-clean",
    "fitz+clean": "fitz-clean",
    "fitz+raw": "fitz-raw",
}

_VISION_HASH_SUFFIX = re.compile(r"^(?P<id>.+)_[0-9a-f]{12}$")


def _vision_doc_id(path: Path) -> str:
    match = _VISION_HASH_SUFFIX.match(path.stem)
    return match.group("id") if match else path.stem


def _slugify(value: str) -> str:
    return re.sub(r"[^a-z0-9]+", "-", value.lower()).strip("-")


def load_metadata(notes_manifest: str) -> dict:
    if not Path(notes_manifest).exists():
        return {}
    with open(notes_manifest, "r", encoding="utf-8") as f:
        data = json.load(f)
    items = data if isinstance(data, list) else data.values()
    return {
        os.path.basename(item.get("local_path") or item.get("file_name") or item.get("file_path") or item.get("id"))
        : item
        for item in items
        if item.get("local_path") or item.get("file_name") or item.get("file_path") or item.get("id")
    }

def _normalise_extraction(method: str | None) -> str | None:
    if method is None:
        return None
    m = method.strip().lower().replace("_", "-")
    return _EXTRACTION_ALIASES.get(m, m)

def _load_vlm_markdown(pdf_path: Path) -> str | None:
    """Return cached VLM markdown for *pdf_path* if it exists.

    The cache lives in ``<NOTES_DIR>/vision_markdown/<stem>_<hash>.md``
    (see ``app/services/document.py:DocumentProcessor._vision_cache_path``).
    We also check ``csc_notes/vision_markdown`` directly as used by
    ``eval/compare_pdf_methods.py``.
    """

    try:
        cached = document_processor._load_vision_markdown_cache(str(pdf_path))
        if cached is not None:
            return "\n\n".join(f"[[PAGE {p}]]\n{t}" for p, t in cached if t and t.strip() != "[SKIP]")
    except Exception:
        pass

    for candidate_dir in [Path(settings.NOTES_DIR) / "vision_markdown", Path("csc_notes/vision_markdown")]:
        if candidate_dir.is_dir():
            for f in sorted(candidate_dir.glob("*.md")):
                # Exact id match: "lecture1" must not match "lecture10_<hash>.md".
                if _vision_doc_id(f) == pdf_path.stem:
                    try:
                        return f.read_text(encoding="utf-8")
                    except Exception:
                        continue
    return None

def _extract_pdf_markdown(
    pdf_path: Path, method: str, vlm_source: str | None = None
) -> tuple[str | None, str | None]:
    """Extract *pdf_path* to a markdown string with ``[[PAGE N]]`` markers.

    Returns ``(markdown, method_actually_used)``, or ``(None, None)`` when the
    extraction produced no text. The returned method can differ from the
    requested one (``vlm`` falls back to ``fitz-clean``).
    """
    if method == "vlm":
        md = _load_vlm_markdown(pdf_path)
        if md is not None and md.strip():
            print(f"  + VLM cache hit for {pdf_path.name}")
            return md, "vlm"
        print(f"  * VLM cache miss for {pdf_path.name}; calling {vlm_source or settings.VLM_SOURCE} VLM ...")
        try:
            import asyncio

            page_texts = asyncio.run(
                document_processor._transcribe_pdf_pages(str(pdf_path), vlm_source=vlm_source)
            )
            document_processor._save_vision_markdown_cache(str(pdf_path), page_texts)
            md_live = "\n\n".join(f"[[PAGE {p}]]\n{t}" for p, t in page_texts if t and t.strip() != "[SKIP]")
            if md_live.strip():
                print(f"  + VLM transcribed {len(page_texts)} pages for {pdf_path.name}")
                return md_live, "vlm"
            print(f"  ! VLM returned no text for {pdf_path.name}; falling back to fitz-clean")
        except Exception as e:
            print(f"  ! VLM transcription failed for {pdf_path.name}: {e}; falling back to fitz-clean")
        method = "fitz-clean"

    if method == "fitz-raw":
        import fitz

        doc = fitz.open(str(pdf_path))
        texts = [page.get_text("text") for page in doc]
        doc.close()
        if not any(t.strip() for t in texts):
            return None, None
        parts = [f"[[PAGE {page_num}]]\n{text}" for page_num, text in enumerate(texts, start=1)]
        return "\n\n".join(parts), "fitz-raw"

    if method == "fitz-clean":
        import fitz

        doc = fitz.open(str(pdf_path))
        page_texts = [(page_num, page.get_text("text")) for page_num, page in enumerate(doc, start=1)]
        doc.close()
        cleaned = clean_page_texts(page_texts)
        parts = [f"[[PAGE {page_num}]]\n{text}" for page_num, text in cleaned if text.strip()]
        md = "\n\n".join(parts)
        return (md, "fitz-clean") if parts else (None, None)

    return None, None


def _supports_spans(file_path: Path, extraction_method: str | None) -> bool:
    """Can this file go through a span-tracking chunking strategy?"""
    suffix = file_path.suffix.lower()
    return suffix == ".md" or (suffix == ".pdf" and extraction_method in EXTRACTION_METHODS)


def _chunks_to_dicts(
    doc,
    chunks: list[Chunk],
    prepend_heading: bool,
    extraction_used: str | None = None,
) -> list[dict]:
    """Convert Chunk objects to dicts, adding ``parent_text`` for hierarchical leaves."""
    parent_cache: dict[tuple[int, int], str] = {}
    out: list[dict] = []
    for c in chunks:
        d = dict(c.__dict__)
        if c.parent_span_start is not None and (c.parent_span_start, c.parent_span_end) != (c.span_start, c.span_end):
            key = (c.parent_span_start, c.parent_span_end)
            if key not in parent_cache:
                parent_cache[key] = expand_to_parent(doc, c, prepend_heading)
            d["parent_text"] = parent_cache[key]
        if extraction_used:
            d["extraction_method_used"] = extraction_used
        out.append(d)
    return out


def _stamp_extraction(chunks: list[dict], extraction_used: str | None) -> list[dict]:
    if extraction_used:
        for c in chunks:
            c["extraction_method_used"] = extraction_used
    return chunks


def prepare_chunks(
    file_path: Path,
    strategy: str | None,
    chunk_size: int,
    overlap: int,
    extraction_method: str | None = None,
    *,
    prepend_heading: bool = True,
    hierarchical_levels: str = "leaves",
    strict: bool = False,
    vlm_source: str | None = None,
) -> list[dict]:
    suffix = file_path.suffix.lower()
    extraction_method = _normalise_extraction(extraction_method)
    want_spans = strategy in CHUNK_STRATEGIES

    def chunk_markdown_with_strategy(md_text: str, used: str | None) -> list[dict]:
        doc = parse_document(md_text)
        chunks = chunk_document(
            doc,
            strategy,
            target=chunk_size,
            overlap=overlap,
            prepend_heading=prepend_heading,
            hierarchical_levels=hierarchical_levels,
            strict=strict,
        )
        return _chunks_to_dicts(doc, chunks, prepend_heading, used)

    if suffix == ".pdf" and extraction_method in EXTRACTION_METHODS:
        md_text, used = _extract_pdf_markdown(file_path, extraction_method, vlm_source)
        if md_text is None:
            if want_spans:
                raise ValueError(
                    f"{file_path.name}: '{extraction_method}' extraction produced no text, "
                    f"so strategy '{strategy}' cannot be applied"
                )
            return document_processor.chunk_pdf(str(file_path), chunk_size=chunk_size, overlap=overlap)
        if want_spans:
            return chunk_markdown_with_strategy(md_text, used)
        return _stamp_extraction(document_processor.chunk_markdown(md_text), used)

    if want_spans:
        if suffix == ".md":
            return chunk_markdown_with_strategy(file_path.read_text(encoding="utf-8", errors="ignore"), None)
        raise ValueError(
            f"{file_path.name}: strategy '{strategy}' needs .md input, or a PDF with --extraction-method"
        )

    if suffix == ".pdf":
        return document_processor.chunk_pdf(str(file_path), chunk_size=chunk_size, overlap=overlap)
    if suffix == ".md":
        return document_processor.chunk_markdown(file_path.read_text(encoding="utf-8", errors="ignore"))
    return document_processor.chunk_text(file_path.read_text(encoding="utf-8", errors="ignore"), chunk_size, overlap)


def select_document_files(notes_dir: Path, only_md: bool, use_vision_markdown: bool) -> list[Path]:
    if use_vision_markdown:
        return sorted((notes_dir / "vision_markdown").glob("*.md"))
    files = [f for f in notes_dir.iterdir() if f.suffix.lower() in SUPPORTED_EXTENSIONS]
    if only_md:
        files = [f for f in files if f.suffix.lower() == ".md"]
    return sorted(files)


def resolve_document(metadata_map: dict, file_path: Path, use_vision_markdown: bool) -> tuple[str, dict]:
    doc_id = _vision_doc_id(file_path) if use_vision_markdown else file_path.stem
    meta = metadata_map.get(file_path.name, {})
    if not meta and use_vision_markdown:
        meta = metadata_map.get(f"{doc_id}.md", {}) or metadata_map.get(f"{doc_id}.pdf", {})
    return doc_id, meta


def _config_tag(
    strategy: str | None,
    chunk_size: int,
    overlap: int,
    extraction_method: str | None,
    prepend_heading: bool,
    hierarchical_levels: str,
) -> str:
    """Short, ID-safe description of the chunking configuration.

    It goes into every chunk id so that re-indexing with a different
    configuration cannot overwrite (or leave stale) chunks from another one.
    """
    parts = [strategy or "default", str(chunk_size), str(overlap)]
    if extraction_method:
        parts.append(extraction_method)
    if strategy in CHUNK_STRATEGIES:
        if not prepend_heading:
            parts.append("nohead")
        if strategy == "hierarchical" and hierarchical_levels == "all":
            parts.append("all")
    return "-".join(parts)


def _print_chunk_stats(span_chunks: list[dict]) -> None:
    by_level: dict[int, list[Chunk]] = {}
    for c in span_chunks:
        by_level.setdefault(c.get("level", 0), []).append(
            Chunk(c["span_start"], c["span_end"], crosses_section=c.get("crosses_section", False))
        )
    for level in sorted(by_level):
        label = "leaf" if level == 0 else "parent"
        stats = chunk_size_stats(by_level[level])
        pretty = ", ".join(f"{k}={v:.0f}" if isinstance(v, float) else f"{k}={v}" for k, v in stats.items())
        print(f"  Chunk sizes ({label}, body words): {pretty}")


def build_actions(
    metadata_map: dict,
    notes_dir: Path,
    index_name: str,
    strategy: str | None,
    chunk_size: int,
    overlap: int,
    only_md: bool,
    require_pdf: bool = True,
    extraction_method: str | None = None,
    num_docs: int | None = None,
    embedding_batch_size: int = 8,
    use_vision_markdown: bool = False,
    prepend_heading: bool = True,
    hierarchical_levels: str = "leaves",
    strict: bool = False,
    vlm_source: str | None = None,
    department_id: int | None = None,
) -> list[dict]:
    document_files = select_document_files(notes_dir, only_md, use_vision_markdown)
    if not use_vision_markdown and not document_files:
        vision_files = select_document_files(notes_dir, only_md, True)
        if vision_files:
            print(f"  + using vision Markdown from {notes_dir / 'vision_markdown'}")
            use_vision_markdown = True
            document_files = vision_files
    if use_vision_markdown and not document_files:
        print(f"  ! no Markdown files found in {notes_dir / 'vision_markdown'}")

    if num_docs is not None:
        try:
            n = int(num_docs)
            if n > 0:
                document_files = document_files[: min(n, len(document_files))]
            elif n == 0:
                document_files = []
        except (TypeError, ValueError):
            pass

    extraction_method = _normalise_extraction(extraction_method)
    span_strategy = strategy in CHUNK_STRATEGIES

    # Fail before any expensive work if the strategy cannot be applied to some files.
    if span_strategy:
        unsupported = [f.name for f in document_files if not _supports_spans(f, extraction_method)]
        if unsupported:
            shown = ", ".join(unsupported[:5]) + (" ..." if len(unsupported) > 5 else "")
            raise ValueError(
                f"--strategy {strategy} needs Markdown input (or PDFs with --extraction-method), "
                f"but {len(unsupported)} file(s) do not qualify: {shown}. "
                "Use --only-md, --vision-markdown or --extraction-method."
            )

    cfg_tag = _config_tag(strategy, chunk_size, overlap, extraction_method, prepend_heading, hierarchical_levels)

    # --- Phase 1: collect all chunks (no embeddings yet) ---
    pre_actions: list[dict] = []
    span_chunks: list[dict] = []
    extraction_mismatch = 0
    for file_path in document_files:
        doc_id, meta = resolve_document(metadata_map, file_path, use_vision_markdown)
        paper_id = meta.get("id") or meta.get("paper_id") or doc_id
        has_pdf = bool(pdf_service.has_local_pdf(paper_id))
        if require_pdf and not has_pdf:
            print(f"  - skipping {file_path.name}: no local PDF available")
            continue
        local_pdf = has_pdf or bool(meta.get("pdf_path"))
        chunks = prepare_chunks(
            file_path,
            strategy,
            chunk_size,
            overlap,
            extraction_method,
            prepend_heading=prepend_heading,
            hierarchical_levels=hierarchical_levels,
            strict=strict,
            vlm_source=vlm_source,
        )
        if (extraction_method and file_path.suffix.lower() == ".pdf" and chunks
                and chunks[0].get("extraction_method_used") != extraction_method):
            extraction_mismatch += 1

        for idx, chunk in enumerate(chunks):
            chunk_id = f"{paper_id}_{cfg_tag}_{idx}"
            page_start = chunk.get("page_start") or chunk.get("page", 1) or 1
            page_end = chunk.get("page_end") or page_start
            source = {
                "paper_id": paper_id,
                "title": meta.get("title") or doc_id,
                "authors": meta.get("authors") or [],
                "category": meta.get("category") or "Uncategorized",
                "department_id": department_id,
                "chunk_id": chunk_id,
                "chunk_config": cfg_tag,
                "page_number": page_start,
                "page_start": page_start,
                "page_end": page_end,
                "text": chunk["text"],
                "highlight_boxes": chunk.get("highlight_boxes", {}),
                "source_url": meta.get("url") or "",
                "local_pdf": local_pdf,
                # placeholder — filled in Phase 2
                "vector_embedding": None,
            }
            if span_strategy:
                source["span_start"] = chunk["span_start"]
                source["span_end"] = chunk["span_end"]
                source["strategy"] = strategy
                source["heading"] = chunk.get("heading", "")
                source["crosses_section"] = chunk.get("crosses_section", False)
                source["level"] = chunk.get("level", 0)
                if chunk.get("parent_span_start") is not None:
                    source["parent_span_start"] = chunk["parent_span_start"]
                    source["parent_span_end"] = chunk["parent_span_end"]
                    if "parent_text" in chunk:
                        source["parent_text"] = chunk["parent_text"]
                span_chunks.append(chunk)

            # Record the method that actually produced the text, not the one requested.
            used = chunk.get("extraction_method_used")
            if used:
                source["extraction_method"] = used
            pre_actions.append({"_index": index_name, "_id": chunk_id, "_source": source})

    print(f"  Chunk config: {cfg_tag}")
    if span_chunks:
        _print_chunk_stats(span_chunks)
    if span_strategy:
        print(f"  Chunking fallbacks: {dict(FALLBACK_COUNTS) or 'none'}")
    if extraction_mismatch:
        print(f"  ! {extraction_mismatch} document(s) were not extracted with '{extraction_method}' "
              "(see the per-chunk extraction_method field)")

    if not pre_actions:
        return []

    # --- Phase 2: batch-embed all texts (memory-friendly) ---
    all_texts = [a["_source"]["text"] for a in pre_actions]
    print(f"  Embedding {len(all_texts)} chunks (batch_size={embedding_batch_size}) ...")
    all_embeddings = embedding_service.get_document_embeddings_batch(
        all_texts, batch_size=embedding_batch_size
    )
    for action, emb in zip(pre_actions, all_embeddings):
        action["_source"]["vector_embedding"] = emb

    return pre_actions

def main() -> None:
    parser = argparse.ArgumentParser(description="Index the notes into Elasticsearch.")
    parser.add_argument("--index", default=settings.INDEX_NAME)
    parser.add_argument("--notes-dir", default=settings.NOTES_DIR)
    parser.add_argument(
        "--department",
        default="Computer Science",
        help="Department name stamped on every chunk (created in the database if missing).",
    )
    parser.add_argument("--strategy", choices=CHUNK_STRATEGIES, default=None)
    parser.add_argument("--chunk-size", type=int, default=300)
    parser.add_argument("--overlap", type=int, default=45)
    parser.add_argument(
        "--extraction-method",
        choices=["vlm", "fitz-raw", "fitz-clean", "fitz_raw", "fitz_clean"],
        default=None,
        help=(
            "PDF text-extraction method.  Only applies to .pdf inputs. "
            "Choices: vlm (cached vision markdown, falls back to fitz-clean), "
            "fitz-raw (raw fitz.get_text), fitz-clean (fitz + clean_page_texts). "
            "When omitted the default pdf chunking (fitz + cleaning + word-window) is used."
        ),
    )
    parser.add_argument(
        "--num-docs",
        type=int,
        default=None,
        help=(
            "Maximum number of documents to index.  Files are sorted "
            "deterministically and the first N are used.  If omitted all "
            "documents are used; if N exceeds the corpus size all documents "
            "are used."
        ),
    )
    parser.add_argument("--only-md", action="store_true", default=False)
    parser.add_argument(
        "--vlm-source",
        choices=["local", "api"],
        default=settings.VLM_SOURCE,
        help="Where to run VLM transcription: local LM Studio or the hosted API (VISION_API_KEY).",
    )
    parser.add_argument(
        "--vision-markdown",
        action="store_true",
        default=False,
        help=(
            "Index the cached vision Markdown files in <notes-dir>/vision_markdown "
            "instead of the notes in <notes-dir>."
        ),
    )
    parser.add_argument("--no-require-pdf", action="store_true", default=False,
                        help="Include notes even when no local PDF is available (default: only PDF-backed notes).")
    parser.add_argument("--delete-first", action="store_true", default=False)
    parser.add_argument("--embedding-batch-size", type=int, default=8)
    parser.add_argument(
        "--strict",
        action="store_true",
        default=False,
        help="Abort instead of silently falling back when a chunking strategy fails (e.g. semantic embedding errors).",
    )
    parser.add_argument(
        "--no-prepend-heading",
        action="store_true",
        default=False,
        help="Do not prepend the section heading to chunk text (span strategies only).",
    )
    parser.add_argument(
        "--hierarchical-levels",
        choices=["leaves", "all"],
        default="leaves",
        help=(
            "Hierarchical strategy only: index leaf chunks (default; parent text is stored on each leaf) "
            "or leaves plus parents."
        ),
    )
    args = parser.parse_args()

    args.extraction_method = _normalise_extraction(args.extraction_method)

    if not es_service.verify_connection():
        print("Elasticsearch connection failed.")
        sys.exit(1)

    if args.delete_first:
        es_service.delete_index(index=args.index)

    es_service.create_index_if_not_exists(index=args.index)

    department_id = get_or_create_department(args.department, _slugify(args.department))
    print(f"  Department: {args.department} (id={department_id})")

    metadata_map = load_metadata(str(Path(args.notes_dir) / "library_metadata.json"))
    try:
        actions = build_actions(
            metadata_map,
            Path(args.notes_dir),
            args.index,
            args.strategy,
            args.chunk_size,
            args.overlap,
            args.only_md,
            require_pdf=not args.no_require_pdf,
            extraction_method=args.extraction_method,
            num_docs=args.num_docs,
            embedding_batch_size=args.embedding_batch_size,
            use_vision_markdown=args.vision_markdown,
            prepend_heading=not args.no_prepend_heading,
            hierarchical_levels=args.hierarchical_levels,
            strict=args.strict,
            vlm_source=args.vlm_source,
            department_id=department_id,
        )
    except ValueError as e:
        print(f"Error: {e}")
        sys.exit(2)
    if not actions:
        print("No chunks prepared for indexing.")
        sys.exit(1)

    print(f"Bulk indexing {len(actions)} chunks into '{args.index}'...")
    try:
        success, errors = bulk(
            es_service.client.options(request_timeout=300, retry_on_timeout=True, max_retries=3),
            actions,
            chunk_size=30,
            stats_only=False,
            raise_on_error=False,
        )
        es_service.refresh_index(index=args.index)
    except Exception as e:
        print(f"Indexing failed: {e}")
        sys.exit(1)

    failed = len(errors) if isinstance(errors, list) else int(errors)
    print(f"Indexed {success} chunks, {failed} failed.")
    if failed:
        reasons = Counter()
        for err in errors if isinstance(errors, list) else []:
            op = next(iter(err.values()), {}) if isinstance(err, dict) else {}
            reason = (op.get("error") or {}).get("reason") if isinstance(op, dict) and isinstance(op.get("error"), dict) else str(op)
            reasons[(reason or "unknown")[:200]] += 1
        for reason, count in reasons.most_common(5):
            print(f"  ! {count} x {reason}")
        sys.exit(1)

if __name__ == "__main__":
    main()