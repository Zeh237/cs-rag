import logging
import re

from elasticsearch import Elasticsearch

from app.core.config import settings
from app.services.reranker import reranker_service

logger = logging.getLogger(__name__)

_INDEX_MAPPING = {
    "settings": {
        "analysis": {
            "analyzer": {
                "custom_english": {
                    "tokenizer": "standard",
                    "filter": [
                        "lowercase",
                        "english_possessive_stemmer",
                        "english_stemmer",
                    ],
                }
            },
            "filter": {
                "english_possessive_stemmer": {
                    "type": "stemmer",
                    "language": "possessive_english",
                },
                "english_stemmer": {
                    "type": "stemmer",
                    "language": "english",
                },
            },
        }
    },
    "mappings": {
        "properties": {
            "paper_id": {"type": "keyword"},
            "title": {"type": "text", "analyzer": "custom_english"},
            "authors": {"type": "keyword"},
            "category": {"type": "text", "analyzer": "custom_english"},
            "department_id": {"type": "integer"},
            "chunk_id": {"type": "keyword"},
            "chunk_config": {"type": "keyword"},
            "page_number": {"type": "integer"},
            "page_start": {"type": "integer"},
            "page_end": {"type": "integer"},
            "text": {"type": "text", "analyzer": "custom_english"},
            "highlight_boxes": {"type": "object", "enabled": False},
            "source_url": {"type": "keyword"},
            "local_pdf": {"type": "boolean"},
            "vector_embedding": {"type": "dense_vector", "dims": 768, "index": True, "similarity": "cosine"},
            "span_start": {"type": "integer"},
            "span_end": {"type": "integer"},
            "strategy": {"type": "keyword"},
            "extraction_method": {"type": "keyword"},
            # Section heading of the chunk's first word; crosses_section flags chunks that run past it.
            "heading": {"type": "keyword", "ignore_above": 1024},
            "crosses_section": {"type": "boolean"},
            # Hierarchical chunking: 0 = leaf, 1 = parent. Leaves carry their parent's span and,
            # when it differs from the leaf, its text (stored only, not searchable).
            "level": {"type": "integer"},
            "parent_span_start": {"type": "integer"},
            "parent_span_end": {"type": "integer"},
            "parent_text": {"type": "text", "index": False},
        }
    },
}


def normalize_scores(hits: list[dict]) -> list[dict]:
    """Min-max normalize hit scores to [0, 1] in place (relative per query).

    The best hit always maps to 1.0 and the worst to 0.0. The original value
    is preserved as ``raw_score``. Ordering is unchanged.
    """
    if not hits:
        return hits
    raw = [float(h.get("score", 0.0)) for h in hits]
    lo, hi = min(raw), max(raw)
    span = hi - lo
    for hit, value in zip(hits, raw):
        hit["raw_score"] = value
        hit["score"] = 1.0 if span <= 0 else (value - lo) / span
    return hits


class ElasticsearchService:
    def __init__(self) -> None:
        common = dict(
            verify_certs=False,
            ssl_show_warn=False,
            request_timeout=10,
            retry_on_timeout=True,
            max_retries=2,
        )
        if settings.ES_USER and settings.ES_PASSWORD:
            self.client = Elasticsearch(
                settings.ES_HOST,
                basic_auth=(settings.ES_USER, settings.ES_PASSWORD),
                **common,
            )
        else:
            self.client = Elasticsearch(settings.ES_HOST, **common)
        # Number of times the reranker raised and the un-reranked order was returned instead.
        self.rerank_failures = 0

    def verify_connection(self) -> bool:
        for probe in (
            lambda: self.client.ping(),
            lambda: bool(self.client.info()),
        ):
            try:
                if probe():
                    return True
            except Exception:
                continue
        try:
            compat = self.client.options(
                headers={"accept": "application/vnd.elasticsearch+json; compatible-with=8"}
            )
            if compat.ping():
                self.client = compat
                return True
            if bool(compat.info()):
                self.client = compat
                return True
        except Exception:
            pass
        return False

    def create_index_if_not_exists(self, index: str | None = None) -> None:
        index = index or settings.INDEX_NAME
        if not self.client.indices.exists(index=index):
            self.client.indices.create(index=index, body=_INDEX_MAPPING)
        else:
            self._warn_if_mapping_stale(index)

    def _warn_if_mapping_stale(self, index: str) -> None:
        """Warn when an existing index was created with an older mapping.

        Fields missing from (or typed differently in) the mapping get dynamically
        mapped, e.g. ``heading`` as analysed text and ``parent_text`` as indexed text.
        """
        try:
            mapping = next(iter(self.client.indices.get_mapping(index=index).values()))
            actual = mapping.get("mappings", {}).get("properties", {})
            problems = []
            for name, spec in _INDEX_MAPPING["mappings"]["properties"].items():
                if name not in actual:
                    problems.append(f"{name} (missing)")
                elif actual[name].get("type", "object") != spec["type"]:
                    problems.append(f"{name} ({actual[name].get('type', 'object')}, expected {spec['type']})")
            if problems:
                logger.warning(
                    "Index '%s' was created with an older mapping; recreate it (--delete-first) "
                    "to get the intended field types: %s",
                    index,
                    ", ".join(problems),
                )
        except Exception as exc:
            logger.debug("Could not check mapping of '%s': %s", index, exc)

    def index_chunk(self, chunk_id: str, document: dict, index: str | None = None) -> None:
        self.client.index(index=index or settings.INDEX_NAME, id=chunk_id, document=document)

    def refresh_index(self, index: str | None = None) -> None:
        self.client.indices.refresh(index=index or settings.INDEX_NAME)

    def delete_index(self, index: str | None = None) -> None:
        index = index or settings.INDEX_NAME
        if self.client.indices.exists(index=index):
            self.client.indices.delete(index=index)

    @staticmethod
    def _filters(config: str | None = None, level: int | None = None) -> list[dict]:
        """Optional filters for indices that hold several chunk configurations or levels.

        ``config`` matches the ``chunk_config`` tag written by the indexer.
        ``level`` is 0 for leaves and 1 for hierarchical parents; documents
        indexed before ``level`` existed do not match a ``level`` filter.
        """
        filters: list[dict] = []
        if config:
            filters.append({"term": {"chunk_config": config}})
        if level is not None:
            filters.append({"term": {"level": level}})
        return filters

    def _keyword_query(self, query: str, filters: list[dict] | None = None) -> dict:
        """Term recall plus an exact-phrase precision boost.

        Pure AND matching forces every stopword to match and buries
        definitional passages under high-TF exercise chunks, so the term
        clause uses OR while a ``match_phrase`` clause promotes chunks that
        contain the question wording verbatim (e.g. "What is an algorithm?").
        """
        return {
            "bool": {
                "filter": filters or [],
                # Required explicitly: with a filter present, bool/should is otherwise optional.
                "minimum_should_match": 1,
                "should": [
                    {
                        "multi_match": {
                            "query": query,
                            "fields": ["text^2", "title", "category^1.5"],
                            "type": "best_fields",
                            "operator": "or",
                            "fuzziness": "AUTO",
                            "prefix_length": 2,
                            "zero_terms_query": "none",
                        }
                    },
                    {"match_phrase": {"text": {"query": query, "boost": 4.0}}},
                ],
            }
        }

    def keyword_search(
        self,
        query: str,
        limit: int = 5,
        index: str | None = None,
        *,
        config: str | None = None,
        level: int | None = None,
    ) -> list[dict]:
        body = {"query": self._keyword_query(query, self._filters(config, level))}
        response = self.client.search(index=index or settings.INDEX_NAME, body=body, size=limit)
        return normalize_scores(self._format_results(response, index=index))

    def semantic_search_cosine(
        self,
        query_vector: list[float],
        limit: int = 5,
        index: str | None = None,
        *,
        config: str | None = None,
        level: int | None = None,
    ) -> list[dict]:
        filters = self._filters(config, level)
        body = {
            "query": {
                "script_score": {
                    "query": {"bool": {"filter": filters}} if filters else {"match_all": {}},
                    "script": {
                        "source": "cosineSimilarity(params.query_vector, 'vector_embedding') + 1.0",
                        "params": {"query_vector": query_vector},
                    },
                }
            }
        }
        response = self.client.search(index=index or settings.INDEX_NAME, body=body, size=limit)
        return normalize_scores(self._format_results(response, index))

    def hybrid_search(
        self,
        query: str,
        query_vector: list[float],
        limit: int = 5,
        rerank: bool = True,
        index: str | None = None,
        *,
        config: str | None = None,
        level: int | None = None,
    ) -> list[dict]:
        target = index or settings.INDEX_NAME
        candidates = max(limit * 6, 40)
        semantic_hits = self.semantic_search_cosine(
            query_vector, limit=candidates, index=target, config=config, level=level
        )
        keyword_hits = self.keyword_search(query, limit=candidates, index=target, config=config, level=level)

        fused = {}
        k = 60
        for hits in (semantic_hits, keyword_hits):
            for rank, hit in enumerate(hits):
                entry = fused.setdefault(hit["chunk_id"], dict(hit))
                entry["_rrf_score"] = entry.get("_rrf_score", 0.0) + 1.0 / (k + rank + 1)

        ranked = sorted(fused.values(), key=lambda h: h["_rrf_score"], reverse=True)
        for hit in ranked:
            hit["raw_score"] = hit.pop("_rrf_score", 0.0)
            hit["score"] = hit["raw_score"]

        if rerank:
            try:
                ranked = reranker_service.rerank(query, ranked)
            except Exception as exc:
                # Not silent: an un-reranked run is a different system from a reranked one.
                self.rerank_failures += 1
                logger.warning("Reranker failed (%s); returning RRF order (failure #%d)", exc, self.rerank_failures)

        return normalize_scores(ranked[:limit])

    @staticmethod
    def expanded_text(hit: dict) -> str:
        """Text to show or feed an LLM for a hit: the parent passage for hierarchical leaves, else the chunk."""
        return hit.get("parent_text") or hit.get("text") or ""

    def get_chunk_window(self, chunk_id: str, window_size: int = 1, index: str | None = None) -> str:
        entries = self.get_chunk_window_entries(chunk_id, window_size, index=index)
        return "\n\n".join(entry.get("text", "") for entry in entries)

    def search_pages(
        self,
        paper_id: str,
        query: str,
        limit: int = 12,
        index: str | None = None,
        *,
        config: str | None = None,
    ) -> list[dict]:
        body = {
            "query": {
                "bool": {
                    "filter": [{"term": {"paper_id": paper_id}}, *self._filters(config)],
                    "must": [
                        {
                            "bool": {
                                "should": [
                                    {
                                        "multi_match": {
                                            "query": query,
                                            "fields": ["text", "title^2"],
                                            "type": "best_fields",
                                            "operator": "or",
                                            "fuzziness": "AUTO",
                                            "prefix_length": 2,
                                        }
                                    },
                                    {"match_phrase": {"text": {"query": query, "boost": 4.0}}},
                                ]
                            }
                        }
                    ],
                }
            }
        }
        response = self.client.search(index=index or settings.INDEX_NAME, body=body, size=limit)
        by_page: dict[int, dict] = {}
        for hit in response["hits"]["hits"]:
            source = hit["_source"]
            page = source.get("page_start") or source.get("page_number") or 1
            if page in by_page:
                continue
            snippet = " ".join((source.get("text") or "").split())[:240]
            by_page[page] = {"page": page, "snippet": snippet, "chunk_id": source.get("chunk_id")}
        return [by_page[p] for p in sorted(by_page)]

    def get_chunk_window_entries(
        self, chunk_id: str, window_size: int = 1, index: str | None = None
    ) -> list[dict]:
        target = index or settings.INDEX_NAME
        prefix, current_idx = self._parse_chunk_id(chunk_id)
        if prefix is None or current_idx is None:
            try:
                doc = self.client.get(index=target, id=chunk_id)["_source"]
                return [doc] if doc else []
            except Exception:
                return []

        start_idx = max(0, current_idx - window_size)
        end_idx = current_idx + window_size
        target_ids = [f"{prefix}{i}" for i in range(start_idx, end_idx + 1)]

        try:
            response = self.client.mget(index=target, body={"ids": target_ids})
            chunks = [doc["_source"] for doc in response.get("docs", []) if doc.get("found")]
            chunks.sort(key=lambda c: self._parse_chunk_id(c.get("chunk_id", ""))[1] or 0)
            # In an index holding hierarchical parents and leaves, neighbours of a leaf include
            # parents; keep only chunks of the same level as the requested one.
            anchor = next((c for c in chunks if c.get("chunk_id") == chunk_id), None)
            if anchor is not None:
                level = anchor.get("level", 0)
                chunks = [c for c in chunks if c.get("level", 0) == level]
            return chunks
        except Exception:
            return []

    def _format_results(self, response: dict, index: str | None = None) -> list[dict]:
        from app.services.pdf import pdf_service

        results = []
        for hit in response["hits"]["hits"]:
            source = hit["_source"]
            results.append(
                {
                    "score": hit["_score"],
                    "paper_id": source.get("paper_id"),
                    "title": source.get("title"),
                    "authors": source.get("authors"),
                    "category": source.get("category"),
                    "department_id": source.get("department_id"),
                    "chunk_id": source.get("chunk_id"),
                    "chunk_config": source.get("chunk_config", ""),
                    "page_number": source.get("page_number", 1),
                    "page_start": source.get("page_start") or source.get("page_number") or 1,
                    "page_end": source.get("page_end") or source.get("page_start") or source.get("page_number") or 1,
                    "text": source.get("text"),
                    "source_url": source.get("source_url") or "",
                    "local_pdf": bool(source.get("local_pdf"))
                    or bool(source.get("paper_id") and pdf_service.has_local_pdf(source["paper_id"])),
                    "span_start": source.get("span_start"),
                    "span_end": source.get("span_end"),
                    "strategy": source.get("strategy", ""),
                    "extraction_method": source.get("extraction_method", ""),
                    "heading": source.get("heading", ""),
                    "crosses_section": bool(source.get("crosses_section", False)),
                    "level": source.get("level", 0),
                    "parent_span_start": source.get("parent_span_start"),
                    "parent_span_end": source.get("parent_span_end"),
                    "parent_text": source.get("parent_text"),
                    "_index": hit.get("_index") or index,
                }
            )
        return results

    def _parse_chunk_id(self, chunk_id: str) -> tuple[str | None, int | None]:
        """Split an id into (prefix, trailing index).

        Handles both ``{paper}_chunk_{n}`` (legacy) and
        ``{paper}_{strategy}-{size}-{overlap}[-...]_{n}``: the index is always
        the digits after the last underscore.
        """
        match = re.match(r"^(.*_)(\d+)$", chunk_id)
        if match:
            prefix, idx = match.groups()
            return prefix, int(idx)
        return None, None


es_service = ElasticsearchService()