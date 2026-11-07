"""Convert PDFs to Markdown with the vision model and cache the result.

Reads up to N PDFs from the notes PDF folder, transcribes each page with the
configured vision model, and writes the output to the vision Markdown cache at
``<NOTES_DIR>/vision_markdown/<stem>_<hash>.md``.  A PDF is skipped when a
non-empty Markdown file for it already exists, unless ``--force`` is given.
Nothing is indexed into Elasticsearch.

Usage:
    python scripts/pdf_to_markdown.py --num-docs 20
"""

import argparse
import asyncio
import os
import sys
from pathlib import Path

os.environ.setdefault("HF_HUB_DISABLE_TELEMETRY", "1")
os.environ.setdefault("HF_HUB_DOWNLOAD_TIMEOUT", "60")

PROJECT_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJECT_ROOT))

from app.core.config import settings
from app.services.document import document_processor


def find_pdfs(notes_dir: Path, num_docs: int) -> list[Path]:
    pdfs = sorted((notes_dir / "pdfs").glob("*.pdf"))
    return pdfs[:num_docs]


def find_existing_markdown(pdf_path: Path) -> Path | None:
    try:
        if document_processor._load_vision_markdown_cache(str(pdf_path)) is not None:
            return document_processor._vision_cache_path(str(pdf_path))
    except OSError:
        pass
    cache_dir = Path(settings.NOTES_DIR) / "vision_markdown"
    if cache_dir.is_dir():
        for candidate in sorted(cache_dir.glob("*.md")):
            if candidate.stem != pdf_path.stem and not candidate.stem.startswith(f"{pdf_path.stem}_"):
                continue
            if candidate.stat().st_size > 0:
                return candidate
    return None


def convert(pdf_path: Path, force: bool, vlm_source: str | None = None) -> str:
    if not force and find_existing_markdown(pdf_path) is not None:
        return "cached"
    page_texts = asyncio.run(
        document_processor._transcribe_pdf_pages(str(pdf_path), vlm_source=vlm_source)
    )
    if not page_texts:
        return "empty"
    document_processor._save_vision_markdown_cache(str(pdf_path), page_texts)
    return "converted"


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Convert PDFs to Markdown with the vision model. No Elasticsearch indexing."
    )
    parser.add_argument(
        "--num-docs",
        type=int,
        required=True,
        help="Number of PDFs to convert, in sorted order.",
    )
    parser.add_argument("--notes-dir", default=settings.NOTES_DIR, help="Notes directory containing pdfs/.")
    parser.add_argument(
        "--vlm-source",
        choices=["local", "api"],
        default=settings.VLM_SOURCE,
        help="Where to run the VLM: local LM Studio or the hosted API (VISION_API_KEY).",
    )
    parser.add_argument("--force", action="store_true", help="Re-convert PDFs even when Markdown already exists.")
    args = parser.parse_args()

    if args.num_docs < 1:
        parser.error("--num-docs must be at least 1")

    pdfs = find_pdfs(Path(args.notes_dir), args.num_docs)
    if not pdfs:
        print(f"No PDFs found under {Path(args.notes_dir) / 'pdfs'}")
        return

    if args.vlm_source == "api":
        model = settings.VISION_API_MODEL
    else:
        model = settings.VISION_LLM_MODEL or "the vision model"
    print(f"Converting {len(pdfs)} PDF(s) with {model} ({args.vlm_source})...")
    converted = skipped = failed = 0
    for index, pdf_path in enumerate(pdfs, start=1):
        print(f"[{index}/{len(pdfs)}] {pdf_path.name}")
        try:
            result = convert(pdf_path, args.force, args.vlm_source)
        except Exception as e:
            failed += 1
            print(f"  ! failed: {e}")
            continue
        if result == "cached":
            skipped += 1
            print("  = cached")
        elif result == "empty":
            failed += 1
            print("  ! no text returned")
        else:
            converted += 1
            print("  + converted")

    print(f"Done: {converted} converted, {skipped} cached, {failed} failed.")


if __name__ == "__main__":
    main()
