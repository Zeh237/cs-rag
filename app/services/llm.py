import asyncio
import json
import re
from typing import AsyncGenerator, Optional

import httpx

from app.core.config import settings

_VLM_ATTEMPTS = 3


def vision_api_key() -> str:
    return (
        settings.VISION_API_KEY
        or settings.ZAI_API_KEY
        or settings.ZHIPU_API_KEY
        or settings.GOOGLE_API_KEY
        or settings.HF_TOKEN
    )


class VisionQuotaExhausted(RuntimeError):
    pass


def _is_quota_error(body: str) -> bool:
    lowered = body.lower()
    return (
        "quota" in lowered
        or "resource_exhausted" in lowered
        or "insufficient balance" in lowered
        or "credit" in lowered
        or "余额不足" in body
    )


def _normalize_markdown(text: str) -> str:
    lines = []
    in_code = False
    for line in text.splitlines():
        if line.strip().startswith("```"):
            in_code = not in_code
            lines.append(line)
            continue
        line = re.sub(r"^(\s*)[•·]\s+", r"\1- ", line)
        if not in_code and line.startswith("#"):
            line = re.sub(r"^(#+ )[oO]\.(?=\d)", r"\g<1>0.", line)
        lines.append(line)
    return "\n".join(lines)


_TOP_LEVEL_UNNUMBERED = {
    "exercises",
    "problems",
    "summary",
    "references",
    "bibliography",
    "further reading",
    "notes",
    "index",
    "glossary",
    "appendix",
    "preface",
    "introduction",
    "conclusion",
    "solutions",
}


def normalize_heading_levels(text: str) -> str:
    """Assign heading levels from numbering and document order."""
    out = []
    in_code = False
    last_numbered = 1
    first = True
    for line in text.splitlines():
        if line.strip().startswith("```"):
            in_code = not in_code
            out.append(line)
            continue
        if in_code or not line.startswith("#"):
            out.append(line)
            continue
        body = line.lstrip("#").strip()
        match = re.match(r"^(\d+(?:\.\d+)*)\.?\s+", body)
        if match:
            level = min(len(match.group(1).split(".")), 6)
            last_numbered = level
        elif re.match(r"^(chapter|lecture|part|unit)\s+\d+", body, re.IGNORECASE):
            level = 1
        else:
            key = re.sub(r"[^a-z ]", "", body.lower()).strip()
            if first:
                level = 1
            elif key in _TOP_LEVEL_UNNUMBERED:
                level = 2
            else:
                level = min(last_numbered + 1, 6)
        out.append("#" * level + " " + body)
        first = False
    return "\n".join(out)


def _message_text(data: dict) -> str:
    """Extract assistant text from an OpenAI-compatible response."""
    choices = data.get("choices") or []
    if not choices:
        raise RuntimeError(f"VLM response has no choices: {str(data)[:300]}")
    choice = choices[0]
    message = choice.get("message") or {}
    content = message.get("content")
    if isinstance(content, list):
        content = "".join(part.get("text", "") for part in content if isinstance(part, dict))
    if not content:
        raise RuntimeError(
            "VLM response has empty content "
            f"(finish_reason={choice.get('finish_reason')}). "
            "For reasoning VLMs set VISION_API_DISABLE_REASONING=true."
        )
    return content.strip()

_RESEARCH_TOOLS = [
    {
        "type": "function",
        "function": {
            "name": "search_document",
            "description": "Search the document for pages that discuss a topic. Returns pages with short excerpts.",
            "parameters": {
                "type": "object",
                "properties": {"query": {"type": "string", "description": "Topic or phrase to look for"}},
                "required": ["query"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "read_pages",
            "description": "Open PDF pages as images so you can read their content, including figures and tables.",
            "parameters": {
                "type": "object",
                "properties": {
                    "start": {"type": "integer", "description": "First 1-based page number"},
                    "end": {"type": "integer", "description": "Last 1-based page number, inclusive"},
                },
                "required": ["start", "end"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "get_toc",
            "description": "Return the table of contents (headings with page numbers) of the document.",
            "parameters": {"type": "object", "properties": {}},
        },
    },
]

class LLMService:
    def __init__(self) -> None:
        self.api_url = settings.LLM_API_BASE.rstrip("/") + "/chat/completions"
        self.model_name = settings.LLM_MODEL
        self.vision_model_name = settings.VISION_LLM_MODEL or self.model_name
        self._exhausted_api_models: set[str] = set()

    async def transcribe_page_image(
        self,
        image_data_uri: str,
        source: str | None = None,
        previous_text: str | None = None,
        heading_history: list[str] | None = None,
    ) -> str:
        source = (source or settings.VLM_SOURCE or "local").strip().lower()
        if source == "api":
            api_key = vision_api_key()
            if not api_key:
                raise RuntimeError(
                    "VLM source 'api' requires VISION_API_KEY "
                    "(or ZAI_API_KEY / ZHIPU_API_KEY / GOOGLE_API_KEY / HF_TOKEN)"
                )
            url = settings.VISION_API_BASE.rstrip("/") + "/chat/completions"
            models = [
                m.strip()
                for m in settings.VISION_API_MODELS.split(",")
                if m.strip()
            ] or [settings.VISION_API_MODEL]
            headers = {"Authorization": f"Bearer {api_key}"}
        else:
            url = self.api_url
            models = [self.vision_model_name]
            headers = {}

        context_block = ""
        if previous_text or heading_history:
            tail = (previous_text or "").strip()
            if len(tail) > settings.VLM_CONTEXT_CHARS:
                tail = "..." + tail[-settings.VLM_CONTEXT_CHARS:]
            headings = heading_history or []
            outline = "\n".join(headings[-12:]) or "(none)"
            current = next(
                (h for h in reversed(headings) if re.match(r"^#+ \d", h)), None
            )
            current_line = ""
            if current:
                level = len(current.split(" ", 1)[0])
                next_level = "#" * min(level + 1, 6)
                current_line = (
                    f"The current section is {current}. Any unnumbered heading on this "
                    f"page that belongs to this section must use '{next_level}', not a "
                    "higher level. Only a new numbered section may use the level implied "
                    "by its number.\n"
                )
            context_block = (
                "Document context from earlier pages. Use it only to keep heading "
                "levels consistent; do not repeat or continue this text.\n"
                f"Previous headings (most recent last):\n{outline}\n"
                f"{current_line}"
                f"Previous page ending:\n{tail or '(none)'}\n\n"
            )

        prompt = (
            "You are transcribing a single page from computer science course notes "
            "(algorithms, ML, OS, etc.) into clean Markdown. Extract all substantive content: "
            "text, equations, algorithms, tables, figure descriptions, and code snippets.\n\n"
            "Heading rules:\n"
            "- Only mark text as a heading when it is a standalone, visually distinct title of a "
            "section or subsection (larger font, bold, or clearly separated from the body).\n"
            "- Use '#' for the document or chapter title, '##' for a numbered section (for example "
            "'## 1.2 Multiplication'), '###' for an unnumbered subsection or a deeper numbered "
            "subsection, and '####' for levels below that. Keep the exact heading number and "
            "wording; do not add or remove punctuation.\n"
            "- Keep the hierarchy consistent with the previous page. If the previous page was "
            "inside a numbered section (for example '## 0.2 Multiplication'), an unnumbered "
            "subheading on this page is a subsection and must use '###', not '##'. Do not "
            "promote a subsection above its parent. If this page starts a new numbered "
            "section, use the level implied by its number.\n"
            "- Put each heading on its own line with a blank line before and after it. Never invent "
            "a heading that is not on the page.\n"
            "- Never turn a sentence, a paragraph, a list item, an exercise, a figure or table "
            "caption, or emphasized body text into a heading. If you are unsure whether a line is "
            "a heading, keep it as body text.\n"
            "- A line at the very top of the page is often a running header that repeats the "
            "chapter or section title (for example '0. INTRODUCTION' or '0.2 Multiplication'). "
            "Omit it entirely: do not output it as a heading and do not output it as body text. "
            "A heading at the top of the page is real only when the text after it starts a new "
            "section; if the text continues a sentence or paragraph from the previous page, the "
            "line is a running header and must be omitted.\n"
            "- If the page has no title, start with the highest-level heading that is present; do "
            "not add a page title.\n\n"
            f"{context_block}"
            "Other formatting rules:\n"
            "- Use '-' for bullet lists and '1.' for numbered lists.\n"
            "- Put only actual code or pseudocode in fenced blocks, for example ```python or "
            "```text. Never wrap ordinary prose, a whole page, or the entire transcription in a "
            "code fence.\n"
            "- Write mathematics in LaTeX: '$...$' inline and '$$...$$' for display equations.\n"
            "- Render tables as Markdown pipe tables.\n"
            "- Label figures, tables, theorems, definitions, examples, and exercises in bold, for "
            "example '**Figure 1.2:** ...' or '**Theorem 1.3.** ...'.\n\n"
            "Skip rules:\n"
            "- Default to transcribing. Most pages contain real content and must be "
            "transcribed.\n"
            "- Return exactly '[SKIP]' only when the page contains NOTHING but one of: a table "
            "of contents, an index, a bibliography or reference list, a blank page, a cover "
            "page, or a dedication page. If the page contains even one body paragraph, section "
            "heading, worked example, figure, table, exercise, or footnote that belongs to the "
            "document, do NOT return '[SKIP]'.\n"
            "- When a page mixes real content with useless parts (running headers, page numbers, "
            "footers, publisher boilerplate, or a short reference list), transcribe the real "
            "content and silently omit the useless parts. Do not skip the whole page because of "
            "them.\n"
            "- Footnotes, endnotes, and citations that support body text are content: transcribe "
            "them. A page full of footnotes is not a References page.\n"
            "- Do not include any introductory or conversational text."
        )
        payload = {
            "model": models[0],
            "messages": [
                {
                    "role": "user",
                    "content": [
                        {"type": "text", "text": prompt},
                        {"type": "image_url", "image_url": {"url": image_data_uri}},
                    ],
                }
            ],
            "temperature": 0.0,
            "stream": False,
        }
        if source == "api" and settings.VISION_API_DISABLE_REASONING:
            payload["chat_template_kwargs"] = {"enable_thinking": False}
        last_error: Exception | None = None
        quota_errors = 0
        attempted = 0
        async with httpx.AsyncClient(timeout=180.0) as client:
            for model in models:
                if source == "api" and model in self._exhausted_api_models:
                    quota_errors += 1
                    continue
                attempted += 1
                payload["model"] = model
                model_quota = False
                for attempt in range(_VLM_ATTEMPTS):
                    try:
                        response = await client.post(url, json=payload, headers=headers)
                        if response.status_code in (402, 429) or response.status_code >= 500:
                            body = response.text[:500]
                            if (
                                source == "api"
                                and response.status_code in (402, 429)
                                and _is_quota_error(body)
                            ):
                                last_error = VisionQuotaExhausted(
                                    f"VLM API {model} quota exhausted: {body}"
                                )
                                self._exhausted_api_models.add(model)
                                model_quota = True
                                break
                            raise RuntimeError(
                                f"VLM API returned {response.status_code}: {body}"
                            )
                        response.raise_for_status()
                        return _normalize_markdown(_message_text(response.json()))
                    except Exception as e:
                        last_error = e
                        if attempt < _VLM_ATTEMPTS - 1:
                            await asyncio.sleep(2**attempt)
                if model_quota:
                    quota_errors += 1
        if attempted == 0 or quota_errors == len(models):
            raise VisionQuotaExhausted(
                f"VLM API quota exhausted for all models: {last_error}"
            )
        raise RuntimeError(
            f"VLM transcription failed after {len(models)} model(s): {last_error}"
        )

    async def rewrite_query_for_search(self, question: str, history: Optional[list[dict[str, str]]] = None) -> str:
        if history:
            summary = "\n".join(f"{m['role'].capitalize()}: {m['content']}" for m in history[-4:])
            prompt = (
                "Given the following conversation history and a follow-up question, rephrase the follow-up question "
                "to be a standalone search query for a library of undergraduate computer science course notes. "
                "Do NOT answer the question. Return ONLY the rewritten query.\n\n"
                f"Chat History:\n{summary}\n\n"
                f"Follow-up Question: {question}\n"
                "Standalone Search Query:"
            )
        else:
            prompt = (
                "You are converting a user question into a search query for a library of undergraduate computer "
                "science course notes (algorithms, data structures, operating systems, networking, databases, "
                "compilers, theory, discrete math, and more). Extract the core topics and concepts, expand "
                "acronyms and abbreviations where helpful, and drop conversational filler. Do NOT answer the "
                "question. Return ONLY the rewritten search query.\n\n"
                f"Question: {question}\n"
                "Search Query:"
            )

        payload = {
            "model": self.model_name,
            "messages": [{"role": "user", "content": prompt}],
            "temperature": 0.0,
            "stream": False,
        }
        try:
            async with httpx.AsyncClient(timeout=30.0) as client:
                response = await client.post(self.api_url, json=payload)
                if response.status_code == 200:
                    rewritten = response.json()["choices"][0]["message"]["content"].strip()
                    if rewritten:
                        return rewritten
        except Exception:
            pass
        return question

    def _build_payload(self, question: str, context_chunks: list[dict], history=None, stream: bool = False) -> dict:
        context_lines = []
        for idx, chunk in enumerate(context_chunks, start=1):
            title = chunk.get("title") or "Course notes"
            page_start = chunk.get("page_start") or chunk.get("page_number") or 1
            page_end = chunk.get("page_end") or page_start
            pages = f"p. {page_start}" if page_start == page_end else f"pp. {page_start}-{page_end}"
            context_lines.append(f"[{idx}] {title} ({pages}):\n{chunk.get('text', '')}")
        context_text = "\n\n".join(context_lines)

        system_prompt = (
            "You are a friendly undergraduate computer science study assistant. Answer the user's question by "
            "synthesizing the provided course notes and past conversation history.\n\n"
            "Guidelines:\n"
            "- Ground every claim in the provided notes; cite your sources inline with bracketed numbers that "
            "match the numbered context list, e.g. [1] or [2][3].\n"
            "- Each source header shows the exact page range the text came from. When you reference specific "
            "pages, give them as (p. 40) or (pp. 40-43) and ONLY use pages that appear in the source headers; "
            "never guess or invent page numbers.\n"
            "- Define key terms and explain concepts clearly and simply, as if tutoring a student.\n"
            "- Use concrete examples and small walk-throughs from the notes to illustrate ideas.\n"
            "- Keep answers structured (short paragraphs or bullets) and study-oriented.\n"
            "- If the notes are insufficient, say so clearly and avoid inventing facts.\n"
        )
        user_prompt = (
            "Use the following course notes as context to address the user's inquiry. Each source is labeled "
            "with its number and page range.\n\n"
            f"---\nCONTEXT:\n{context_text}\n---\n\n"
            f"QUESTION: {question}\n\n"
            "ANSWER:"
        )
        messages = [{"role": "system", "content": system_prompt}]
        if history:
            messages.extend(history)
        messages.append({"role": "user", "content": user_prompt})
        return {"model": self.model_name, "messages": messages, "temperature": 0.3, "stream": stream}

    async def generate_response(self, question: str, context_chunks: list[dict], history=None) -> str:
        payload = self._build_payload(question, context_chunks, history=history, stream=False)
        async with httpx.AsyncClient(timeout=300.0) as client:
            try:
                response = await client.post(self.api_url, json=payload)
                response.raise_for_status()
                return response.json()["choices"][0]["message"]["content"]
            except Exception as e:
                return f"Failed to generate answer from local LLM: {e}"

    async def stream_response(self, question: str, context_chunks: list[dict], history=None) -> AsyncGenerator[str, None]:
        payload = self._build_payload(question, context_chunks, history=history, stream=True)
        async with httpx.AsyncClient(timeout=300.0) as client:
            try:
                async with client.stream("POST", self.api_url, json=payload) as response:
                    response.raise_for_status()
                    async for line in response.aiter_lines():
                        line = line.strip()
                        if not line.startswith("data:"):
                            continue
                        data = line[len("data:") :].strip()
                        if data == "[DONE]":
                            break
                        try:
                            delta = json.loads(data)["choices"][0].get("delta", {})
                            token = delta.get("content", "")
                            if token:
                                yield token
                        except Exception:
                            continue
            except Exception as e:
                yield f"\n\n[Error communicating with LLM: {e}]"

    async def stream_research_response(
        self,
        question: str,
        *,
        paper_id: str,
        title: str,
        seed_images: list[dict],
        callbacks: dict[str, callable],
        toc_hint: str = "",
        history: Optional[list[dict[str, str]]] = None,
        max_pages: int = 12,
        max_tool_iters: int = 8,
        evidence_pages: Optional[set[int]] = None,
    ) -> AsyncGenerator[str, None]:
        """Vision research mode: streams the model's final answer after it has
        used tools to read pages of a PDF. Tool results are returned as text
        (tool-role) with page images delivered in follow-up user messages,
        matching LM Studio's multimodal tool support."""
        system = (
            "You are a study assistant that researches a single PDF document to answer the user's question. "
            "The document's pages are shown to you as images; use the tools to read more pages or locate topics.\n"
            "Rules:\n"
            "- Call read_pages to open the pages you need; the images are the actual document pages.\n"
            "- Call search_document to find which pages discuss a topic.\n"
            "- Cite the page of every claim inline as (p. N) or (pp. N-M). ONLY cite pages you actually saw "
            "or that search_document returned; never invent page numbers.\n"
            "- If the document does not cover the question, say so clearly.\n"
            "- Answer in structured, study-friendly prose.\n"
        )
        user_text = f"QUESTION: {question}\n\nDOCUMENT: {title}"
        if toc_hint:
            user_text += f"\n\nTABLE OF CONTENTS:\n{toc_hint}"
        user_text += "\n\nSeed pages are shown below; read more pages if you need them."

        content: list[dict] = [{"type": "text", "text": user_text}]
        for img in seed_images:
            if img.get("image"):
                content.append({"type": "text", "text": f"Page {img['page']}:"})
                content.append({"type": "image_url", "image_url": {"url": img["image"]}})
            elif img.get("text"):
                content.append({"type": "text", "text": f"Page {img['page']} text: {img['text'][:600]}"})
        if not any(part.get("type") == "image_url" for part in content):
            return

        messages: list[dict] = [{"role": "system", "content": system}]
        if history:
            messages.extend(
                [m for m in history if isinstance(m, dict) and m.get("role") in ("user", "assistant")]
            )
        messages.append({"role": "user", "content": content})

        pages_read = {img.get("page") for img in seed_images if img.get("image")}
        if evidence_pages is not None:
            evidence_pages.update(page for page in pages_read if page is not None)
        limit_notified = False

        for _ in range(max_tool_iters):
            payload = {
                "model": self.vision_model_name,
                "messages": messages,
                "tools": _RESEARCH_TOOLS,
                "tool_choice": "auto",
                "temperature": 0.2,
                "stream": True,
            }
            acc: dict[int, dict] = {}
            try:
                async with httpx.AsyncClient(timeout=300.0) as client:
                    async with client.stream("POST", self.api_url, json=payload) as response:
                        response.raise_for_status()
                        async for line in response.aiter_lines():
                            line = line.strip()
                            if not line.startswith("data:"):
                                continue
                            data = line[len("data:") :].strip()
                            if data == "[DONE]":
                                break
                            try:
                                chunk = json.loads(data)
                            except Exception:
                                continue
                            choices = chunk.get("choices") or []
                            if not choices:
                                continue
                            choice = choices[0]
                            delta = choice.get("delta", {})
                            token = delta.get("content")
                            if token:
                                yield token
                            for tc in delta.get("tool_calls") or []:
                                idx = tc.get("index", 0)
                                entry = acc.setdefault(idx, {"id": tc.get("id") or "", "name": "", "arguments": ""})
                                fn = tc.get("function") or {}
                                if fn.get("name"):
                                    entry["name"] += fn["name"]
                                if fn.get("arguments"):
                                    entry["arguments"] += fn["arguments"]
                            if choice.get("finish_reason") == "tool_calls":
                                break
            except Exception as e:
                yield f"\n\n[Error communicating with vision LLM: {e}]"
                return

            if not acc:
                return

            assistant_msg: dict = {"role": "assistant", "content": None, "tool_calls": []}
            for idx in sorted(acc):
                entry = acc[idx]
                tc_id = entry["id"] or f"call_{len(messages)}"
                assistant_msg["tool_calls"].append(
                    {
                        "id": tc_id,
                        "type": "function",
                        "function": {"name": entry["name"], "arguments": entry["arguments"]},
                    }
                )
            messages.append(assistant_msg)

            for idx in sorted(acc):
                entry = acc[idx]
                name = entry["name"]
                try:
                    args = json.loads(entry["arguments"] or "{}")
                except Exception:
                    args = {}
                tc_id = entry["id"] or f"call_{len(messages)}"

                if name == "read_pages":
                    try:
                        start = max(1, int(args.get("start", 1)))
                        end = max(1, int(args.get("end", start)))
                    except Exception:
                        start, end = 1, 1
                    if end < start:
                        start, end = end, start
                    wanted = list(range(start, end + 1))
                    new_pages = [p for p in wanted if p not in pages_read]
                    if wanted and not new_pages:
                        messages.append(
                            {
                                "role": "tool",
                                "tool_call_id": tc_id,
                                "content": f"Pages {start}-{end} were already shown above; continue using them.",
                            }
                        )
                        continue
                    rendered = await callbacks["read_pages"](new_pages)
                    pages_read.update(r.get("page") for r in rendered)
                    if evidence_pages is not None:
                        evidence_pages.update(r.get("page") for r in rendered if r.get("page") is not None)
                    parts: list[dict] = []
                    for r in rendered:
                        if r.get("image"):
                            parts.append({"type": "text", "text": f"Page {r['page']}:"})
                            parts.append({"type": "image_url", "image_url": {"url": r["image"]}})
                        elif r.get("text"):
                            parts.append({"type": "text", "text": f"Page {r['page']} text: {r['text'][:500]}"})
                    messages.append(
                        {
                            "role": "tool",
                            "tool_call_id": tc_id,
                            "content": f"Rendering pages {start}-{end} as images below."
                            if rendered
                            else f"Could not render pages {start}-{end}; use search_document instead.",
                        }
                    )
                    if parts:
                        messages.append({"role": "user", "content": parts})
                    if not limit_notified and len(pages_read) >= max_pages:
                        limit_notified = True
                        messages.append(
                            {
                                "role": "user",
                                "content": f"You have reached the limit of {max_pages} pages for this query. "
                                "Answer now using what you have read, citing pages with (p. N).",
                            }
                        )
                elif name == "search_document":
                    query = args.get("query") or question
                    result_text = await callbacks["search_document"](query)
                    messages.append({"role": "tool", "tool_call_id": tc_id, "content": result_text})
                elif name == "get_toc":
                    result_text = await callbacks["get_toc"]()
                    messages.append({"role": "tool", "tool_call_id": tc_id, "content": result_text})
                else:
                    messages.append({"role": "tool", "tool_call_id": tc_id, "content": "Unknown tool."})

        yield "\n\n[Reached the tool-use limit; answer may be truncated.]"

llm_service = LLMService()
