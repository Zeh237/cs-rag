import json
import logging
import os
import re

from fastapi import APIRouter, Depends, HTTPException, Query
from fastapi.responses import StreamingResponse
from sqlalchemy.ext.asyncio import AsyncSession

from app.core.config import PROJECT_ROOT, settings
from app.db.models import User
from app.db.session import get_db
from app.schemas import RagResponse, SourceHit
from app.services.auth import auth_service
from app.services.chat import chat_service
from app.services.elasticsearch import es_service
from app.services.embedding import embedding_service
from app.services.llm import llm_service
from app.services.messages import DEFAULT_HISTORY_LIMIT, message_service
from app.services.pdf import pdf_service

logger = logging.getLogger(__name__)

router = APIRouter(prefix="/rag", tags=["RAG"])

_STREAM_HEADERS = {"Cache-Control": "no-cache", "X-Accel-Buffering": "no"}

_MAX_CONTEXT_WORDS = 4500

_HEADING_RE = re.compile(r"^(#{1,3})\s+(.+)$")
_PAGE_MARKER_RE = re.compile(r"^\[\[PAGE (\d+)\]\]$")
_PAGE_REF_RE = re.compile(r"\((p{1,2}\.)\s*(\d+(?:\s*[-–]\s*\d+)?)\)")


def _research_enabled(model: str | None = None) -> bool:
    if model and model != "default":
        try:
            endpoint = llm_service.resolve_chat_endpoint(model, research=True)
            return bool(endpoint["url"] and endpoint["model"])
        except RuntimeError:
            return False
    return bool(settings.VISION_LLM_MODEL and settings.LLM_API_BASE)


def _build_toc(paper_id: str, max_entries: int = 150) -> str:
    """Headings -> page map built from the note's markdown, for the get_toc tool."""
    entry = pdf_service._find_notes_entry(paper_id)
    if not entry:
        return ""
    path = entry.get("local_path") or ""
    if not os.path.isabs(path):
        path = os.path.join(PROJECT_ROOT, path)
    if not os.path.exists(path):
        return ""
    current_page = 1
    lines = []
    try:
        with open(path, "r", encoding="utf-8", errors="ignore") as f:
            for line in f:
                stripped = line.strip()
                page_match = _PAGE_MARKER_RE.match(stripped)
                if page_match:
                    current_page = int(page_match.group(1))
                    continue
                heading_match = _HEADING_RE.match(stripped)
                if heading_match:
                    lines.append(f"{'  ' * (len(heading_match.group(1)) - 1)}{heading_match.group(2).strip()} ... p. {current_page}")
                    if len(lines) >= max_entries:
                        break
    except Exception:
        return ""
    return "\n".join(lines)


def _research_callbacks(
    paper_id: str,
    evidence_pages: set[int] | None = None,
    evidence_chunks: dict[int, str] | None = None,
) -> dict:
    async def search_doc(query: str) -> str:
        results = es_service.search_pages(paper_id, query, limit=12)
        for result in results:
            page = result.get("page")
            if page is None:
                continue
            if evidence_pages is not None:
                evidence_pages.add(page)
            if evidence_chunks is not None and page not in evidence_chunks:
                chunk_id = result.get("chunk_id")
                if chunk_id:
                    evidence_chunks[page] = chunk_id
        return json.dumps(results, ensure_ascii=False)

    async def toc() -> str:
        return _build_toc(paper_id)

    async def read_pages(pages: list[int]) -> list[dict]:
        return pdf_service.render_page_images(paper_id, pages, dpi=settings.RESEARCH_DPI)

    return {"search_document": search_doc, "get_toc": toc, "read_pages": read_pages}


def _research_sources(
    paper_id: str,
    title: str,
    pages: set[int],
    chunks: dict[int, str] | None = None,
) -> list[dict]:
    sources = []
    for page in sorted(pages):
        source = {
            "paper_id": paper_id,
            "title": title,
            "page_number": page,
            "page_start": page,
            "page_end": page,
            "local_pdf": bool(pdf_service.has_local_pdf(paper_id)),
        }
        if chunks and page in chunks:
            source["anchor_chunk_id"] = chunks[page]
        sources.append(source)
    return sources


def _seed_page_numbers(hit: dict) -> list[int]:
    page_start, page_end = _page_fields(hit)
    window = settings.RESEARCH_SEED_WINDOW
    return list(range(max(1, page_start - window), page_end + window + 1))


def _research_seed(hit: dict) -> list[dict] | None:
    """Render the top hit's page range (plus neighbors) as images for the vision model."""
    if not pdf_service.has_local_pdf(hit["paper_id"]):
        return None
    seed_pages = _seed_page_numbers(hit)
    seed_images = pdf_service.render_page_images(hit["paper_id"], seed_pages, dpi=settings.RESEARCH_DPI)
    return seed_images if seed_images else None


def _top_research_hit(search_query: str) -> dict | None:
    candidates = es_service.hybrid_search(
        query=search_query,
        query_vector=embedding_service.get_embeddings(search_query),
        limit=12,
    )
    if not candidates:
        return None
    anchors = _group_by_document(
        candidates,
        max(settings.RESEARCH_TOP_K_DOCS, 1),
        max_papers=max(settings.RESEARCH_TOP_K_DOCS, 1),
        per_paper=1,
    )
    return anchors[0] if anchors else None


def _linkify_page_refs(answer: str, paper_id: str) -> str:
    def repl(match: re.Match) -> str:
        prefix = match.group(1)
        body = match.group(2)
        first = re.search(r"\d+", body)
        if not first:
            return match.group(0)
        url = f"/api/v1/pdf/{paper_id}#page={first.group()}"
        return f'<a href="{url}" target="_blank" class="cite" title="Open page {first.group()}">({prefix} {body})</a>'

    return _PAGE_REF_RE.sub(repl, answer)


def _page_fields(hit: dict) -> tuple[int, int]:
    page_start = hit.get("page_start") or hit.get("page_number") or 1
    page_end = hit.get("page_end") or page_start
    return page_start, page_end


def _group_by_document(candidates: list[dict], limit: int, max_papers: int = 2, per_paper: int = 3) -> list[dict]:
    """Keep the top chunks per document so broad questions get multi-chapter context."""
    papers: dict[str, list[dict]] = {}
    for hit in candidates:
        papers.setdefault(hit["paper_id"], []).append(hit)

    anchors: list[dict] = []
    seen: set[str] = set()
    for _, hits in sorted(papers.items(), key=lambda kv: kv[1][0]["score"], reverse=True)[:max_papers]:
        for hit in hits[:per_paper]:
            if hit["chunk_id"] not in seen:
                anchors.append(hit)
                seen.add(hit["chunk_id"])

    if len(anchors) < limit:
        for hit in candidates:
            if len(anchors) >= limit:
                break
            if hit["chunk_id"] not in seen:
                anchors.append(hit)
                seen.add(hit["chunk_id"])

    return anchors[:limit]


def _build_context(hits: list[dict], window_size: int, max_words: int = _MAX_CONTEXT_WORDS) -> list[dict]:
    entries: list[dict] = []
    seen: set[str] = set()
    total_words = 0
    for hit in hits:
        for doc in es_service.get_chunk_window_entries(hit["chunk_id"], window_size):
            chunk_id = doc.get("chunk_id") or hit["chunk_id"]
            if chunk_id in seen:
                continue
            text = doc.get("text") or ""
            words = len(text.split())
            if entries and total_words + words > max_words:
                continue
            seen.add(chunk_id)
            total_words += words
            page_start = (
                doc.get("page_start") or doc.get("page_number") or hit.get("page_start") or hit.get("page_number") or 1
            )
            page_end = doc.get("page_end") or page_start
            entries.append(
                {
                    "title": doc.get("title") or hit.get("title") or "Course notes",
                    "paper_id": doc.get("paper_id") or hit["paper_id"],
                    "chunk_id": chunk_id,
                    "page_start": page_start,
                    "page_end": page_end,
                    "text": text,
                }
            )
    return entries


def _build_sources(hits: list[dict]) -> list[dict]:
    return [
        {
            "paper_id": hit["paper_id"],
            "title": hit["title"],
            "anchor_chunk_id": hit["chunk_id"],
            "page_number": hit.get("page_number", 1),
            "page_start": hit.get("page_start") or hit.get("page_number", 1),
            "page_end": hit.get("page_end") or hit.get("page_start") or hit.get("page_number", 1),
            "matching_score": hit["score"],
            "source_url": hit.get("source_url") or "",
            "local_pdf": bool(hit.get("local_pdf")),
        }
        for hit in hits
    ]


def _citations(context: list[dict]) -> list[dict]:
    return [
        {"paper_id": e["paper_id"], "chunk_id": e["chunk_id"], "page": e["page_start"], "title": e["title"]}
        for e in context
    ]


def _linkify_citations(answer: str, context: list[dict]) -> str:
    def repl(match: re.Match) -> str:
        idx = int(match.group(1))
        if 1 <= idx <= len(context):
            entry = context[idx - 1]
            url = f"/api/v1/pdf/{entry['paper_id']}?chunk_id={entry['chunk_id']}#page={entry['page_start']}"
            title = entry["title"].replace('"', "")
            return f'<a href="{url}" target="_blank" class="cite" title="{title}">[{idx}]</a>'
        return match.group(0)

    return re.sub(r"\[(\d+)\]", repl, answer)


def _retrieve(search_query: str, limit: int) -> list[dict]:
    candidates = es_service.hybrid_search(
        query=search_query,
        query_vector=embedding_service.get_embeddings(search_query),
        limit=max(limit * 4, 12),
    )
    return _group_by_document(candidates, limit)


async def _save_assistant(chat_id: int, content: str, sources: list[dict] | None = None) -> None:
    try:
        await message_service.add_message_standalone(chat_id, "assistant", content, sources=sources)
    except Exception as exc:
        logger.warning("Failed to persist assistant message for chat %s: %s", chat_id, exc)


@router.get("/ask", response_model=RagResponse)
async def ask_rag(
    q: str = Query(...),
    limit: int = 4,
    window_size: int = 2,
    mode: str = Query("auto"),
    model: str = Query("default"),
):
    try:
        search_query = q

        if _research_enabled(model) and mode != "chunks":
            hit = _top_research_hit(search_query)
            seed_images = _research_seed(hit) if hit else None
            if seed_images:
                seed_pages = {entry["page"] for entry in seed_images if entry.get("page") is not None}
                page_start, page_end = _page_fields(hit)
                evidence_pages: set[int] = set(seed_pages)
                evidence_chunks: dict[int, str] = {
                    page: hit["chunk_id"]
                    for page in seed_pages
                    if page_start <= page <= page_end
                }
                answer = ""
                async for chunk in llm_service.stream_research_response(
                    q,
                    paper_id=hit["paper_id"],
                    title=hit["title"],
                    seed_images=seed_images,
                    callbacks=_research_callbacks(hit["paper_id"], evidence_pages, evidence_chunks),
                    toc_hint=_build_toc(hit["paper_id"]),
                    max_pages=settings.RESEARCH_MAX_PAGES,
                    evidence_pages=evidence_pages,
                    model=model,
                ):
                    answer += chunk
                return RagResponse(
                    question=q,
                    answer=_linkify_page_refs(answer, hit["paper_id"]),
                    search_query=search_query,
                    sources=[
                        SourceHit(**source)
                        for source in _research_sources(
                            hit["paper_id"], hit["title"], evidence_pages, evidence_chunks
                        )
                    ],
                )

        hits = _retrieve(search_query, limit)
        if not hits:
            return RagResponse(question=q, answer="No matching notes found in the CS notes library. Try rephrasing your question.")

        context = _build_context(hits, window_size)
        answer = await llm_service.generate_response(q, context, model=model)
        answer = _linkify_citations(answer, context)
        return RagResponse(
            question=q,
            answer=answer,
            search_query=search_query,
            sources=[SourceHit(**source) for source in _build_sources(hits)],
            citations=_citations(context),
        )
    except Exception as e:
        raise HTTPException(status_code=500, detail=f"RAG execution failed: {e}")


@router.get("/ask/stream")
async def ask_rag_stream(
    q: str = Query(...),
    chat_id: int = Query(...),
    limit: int = 4,
    window_size: int = 2,
    mode: str = Query("auto"),
    model: str = Query("default"),
    current_user: User = Depends(auth_service.get_current_user),
    db: AsyncSession = Depends(get_db),
):
    try:
        llm_service.resolve_chat_endpoint(model)
        await chat_service.get_chat(chat_id, current_user.id, db)
        history = await message_service.get_history(chat_id, db, limit=DEFAULT_HISTORY_LIMIT)
        await message_service.add_message(chat_id, "user", q, db)
        search_query = q

        research_hit: dict | None = None
        research_seed: list[dict] | None = None
        research_evidence_pages: set[int] = set()
        research_evidence_chunks: dict[int, str] = {}
        if _research_enabled(model) and mode != "chunks":
            hit = _top_research_hit(search_query)
            seed = _research_seed(hit) if hit else None
            if seed:
                research_hit = hit
                research_seed = seed
                seed_pages = {entry["page"] for entry in seed if entry.get("page") is not None}
                page_start, page_end = _page_fields(hit)
                research_evidence_pages.update(seed_pages)
                research_evidence_chunks.update(
                    {
                        page: hit["chunk_id"]
                        for page in seed_pages
                        if page_start <= page <= page_end
                    }
                )

        hits = [] if research_hit else _retrieve(search_query, limit)

        if not hits and research_hit is None:
            no_results_answer = "No matching notes found in the CS notes library. Try rephrasing your question."

            async def no_results():
                yield "event: sources\ndata: []\n\n"
                yield "event: citations\ndata: []\n\n"
                yield f"event: token\ndata: {json.dumps(no_results_answer)}\n\n"
                await _save_assistant(chat_id, no_results_answer, sources=[])
                yield "event: done\ndata: {}\n\n"

            return StreamingResponse(no_results(), media_type="text/event-stream")

        if research_hit is not None:
            hit = research_hit

            async def research_stream():
                yield f"event: search_query\ndata: {json.dumps(search_query)}\n\n"
                yield f"event: research\ndata: {json.dumps({'paper_id': hit['paper_id'], 'title': hit['title']})}\n\n"

                tokens = []
                async for chunk in llm_service.stream_research_response(
                    q,
                    paper_id=hit["paper_id"],
                    title=hit["title"],
                    seed_images=research_seed,
                    callbacks=_research_callbacks(
                        hit["paper_id"], research_evidence_pages, research_evidence_chunks
                    ),
                    toc_hint=_build_toc(hit["paper_id"]),
                    history=history,
                    max_pages=settings.RESEARCH_MAX_PAGES,
                    evidence_pages=research_evidence_pages,
                    model=model,
                ):
                    tokens.append(chunk)
                    yield f"event: token\ndata: {json.dumps(chunk)}\n\n"

                full_response = "".join(tokens)
                sources = _research_sources(
                    hit["paper_id"], hit["title"], research_evidence_pages, research_evidence_chunks
                )
                await _save_assistant(chat_id, full_response, sources=sources)
                yield f"event: sources\ndata: {json.dumps(sources)}\n\n"
                yield "event: done\ndata: {}\n\n"

            return StreamingResponse(research_stream(), media_type="text/event-stream", headers=_STREAM_HEADERS)

        context = _build_context(hits, window_size)
        sources = _build_sources(hits)
        citations = _citations(context)

        async def event_stream():
            yield f"event: search_query\ndata: {json.dumps(search_query)}\n\n"
            yield f"event: sources\ndata: {json.dumps(sources)}\n\n"
            yield f"event: citations\ndata: {json.dumps(citations)}\n\n"

            tokens = []
            async for token in llm_service.stream_response(question=q, history=history, context_chunks=context, model=model):
                tokens.append(token)
                yield f"event: token\ndata: {json.dumps(token)}\n\n"

            full_response = "".join(tokens)
            await _save_assistant(chat_id, full_response, sources=sources)
            yield "event: done\ndata: {}\n\n"

        return StreamingResponse(event_stream(), media_type="text/event-stream", headers=_STREAM_HEADERS)
    except HTTPException:
        raise
    except Exception as e:
        error_message = str(e)

        async def error_stream():
            yield f"event: error\ndata: {json.dumps(error_message)}\n\n"

        return StreamingResponse(error_stream(), media_type="text/event-stream", headers=_STREAM_HEADERS)
