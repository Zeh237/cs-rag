"""Blind human evaluation of chunking strategies.

A query is run against every candidate index with the same pipeline. The top
hit(s) per index are returned under anonymous shuffled labels (A, B, C...)
with no index names or scores. The voter orders the labels best-first; the
server resolves labels to indexes and stores the vote in SQLite. Aggregating
votes over time ranks the indexes by human preference.
"""

import json
import random
import re

from fastapi import APIRouter, Depends, HTTPException, Query
from sqlalchemy import func, select
from sqlalchemy.ext.asyncio import AsyncSession

from app.core.config import settings
from app.db.models import EvalRound, EvalVote, User
from app.db.session import get_db
from app.schemas import (
    EvalAutoRankRequest,
    EvalAutoRankResponse,
    EvalLeaderboard,
    EvalRoundResponse,
    EvalSearchItem,
    EvalVoteRequest,
)
from app.services.auth import auth_service
from app.services.elasticsearch import es_service
from app.services.embedding import embedding_service
from app.services.llm import llm_service

router = APIRouter(prefix="/blindeval", tags=["BlindEval"])

PIPELINES = ("keyword", "semantic", "hybrid")
_SNIPPET_CHARS = 900


def _candidate_indexes() -> list[str]:
    return [i.strip() for i in settings.BLINDEVAL_INDEXES.split(",") if i.strip()]


def _search_index(pipeline: str, query: str, query_vector: list[float] | None, limit: int, index: str) -> list[dict]:
    if pipeline == "keyword":
        return es_service.keyword_search(query, limit=limit, index=index)
    if pipeline == "semantic":
        assert query_vector is not None
        return es_service.semantic_search_cosine(query_vector, limit=limit, index=index)
    return es_service.hybrid_search(query=query, query_vector=query_vector or [], limit=limit, rerank=False, index=index)


@router.get("/config")
async def get_config(current_user: User = Depends(auth_service.get_current_user)):
    return {
        "indexes": _candidate_indexes(),
        "pipelines": list(PIPELINES),
        "default_pipeline": settings.BLINDEVAL_PIPELINE,
        "default_per_index": settings.BLINDEVAL_PER_INDEX,
    }


async def _execute_search(
    q: str, pipeline: str, per_index: int, user_id: int | None, db: AsyncSession
) -> tuple[EvalRound, list[EvalSearchItem], dict[str, str]]:
    if pipeline not in PIPELINES:
        raise HTTPException(status_code=400, detail=f"pipeline must be one of {list(PIPELINES)}")
    indexes = _candidate_indexes()
    if len(indexes) < 2:
        raise HTTPException(status_code=500, detail="BLINDEVAL_INDEXES must list at least 2 indexes")

    query_vector = embedding_service.get_query_embeddings(q) if pipeline in ("semantic", "hybrid") else None

    per_index_hits: dict[str, list[dict]] = {}
    for index in indexes:
        try:
            per_index_hits[index] = _search_index(pipeline, q, query_vector, per_index, index)
        except Exception:
            continue
    if len(per_index_hits) < 2:
        raise HTTPException(status_code=502, detail="Fewer than 2 candidate indexes returned results")

    labels = [chr(ord("A") + i) for i in range(len(per_index_hits))]
    shuffled = sorted(per_index_hits)
    random.shuffle(shuffled)
    label_map = {label: index for label, index in zip(labels, shuffled)}

    items: list[EvalSearchItem] = []
    stored: dict[str, dict] = {}
    for label in labels:
        index = label_map[label]
        hits = per_index_hits[index][:per_index]
        first = hits[0] if hits else {}
        text = first.get("text") or ""
        items.append(
            EvalSearchItem(
                label=label,
                title=first.get("title") or index,
                text=text,
                snippet=text[:_SNIPPET_CHARS],
                truncated=len(text) > _SNIPPET_CHARS,
                page_start=first.get("page_start") or first.get("page_number") or 1,
                page_end=first.get("page_end") or first.get("page_start") or 1,
            )
        )
        stored[label] = {
            "index": index,
            "hits": [
                {
                    "chunk_id": h.get("chunk_id"),
                    "score": h.get("score"),
                    "raw_score": h.get("raw_score"),
                    "paper_id": h.get("paper_id"),
                    "page_start": h.get("page_start"),
                    "page_end": h.get("page_end"),
                }
                for h in hits
            ],
        }

    print(f"[blindeval] round query={q!r} pipeline={pipeline}")
    for label in labels:
        for h in per_index_hits[label_map[label]][:per_index]:
            print(f"  {label} -> {label_map[label]} :: {h.get('chunk_id')} score={h.get('score')}")
            print(f"    text: {(h.get('text') or '').strip()}")
            print()

    rnd = EvalRound(
        user_id=user_id,
        query=q,
        pipeline=pipeline,
        label_map_json=json.dumps(label_map),
        items_json=json.dumps(stored),
    )
    db.add(rnd)
    await db.commit()
    await db.refresh(rnd)
    return rnd, items, label_map


@router.get("/search", response_model=EvalRoundResponse)
async def blind_search(
    q: str = Query(..., min_length=2),
    pipeline: str = Query("hybrid"),
    per_index: int = Query(1, ge=1, le=3),
    current_user: User = Depends(auth_service.get_current_user),
    db: AsyncSession = Depends(get_db),
):
    rnd, items, _ = await _execute_search(q, pipeline, per_index, current_user.id, db)
    return EvalRoundResponse(round_id=rnd.id, query=q, pipeline=pipeline, items=items)


_JUDGE_ATTEMPTS = 2


def _judge_prompt(query: str, items: list[EvalSearchItem]) -> str:
    blocks = []
    for item in items:
        text = item.text or ""
        pages = f"p. {item.page_start}" if item.page_start == item.page_end else f"pp. {item.page_start}-{item.page_end}"
        blocks.append(f"[{item.label}] ({pages}):\n{text}")
    joined = "\n\n".join(blocks)
    labels = ", ".join(item.label for item in items)
    return (
        "You are judging search results for a study assistant over computer science course notes.\n"
        f"User question: {query}\n\n"
        f"Order the {len(items)} passages below from best to worst at answering the question. "
        "Group equally good passages together. Judge on directness of answer and focus: "
        "penalize huge unfocused dumps and tiny fragments.\n\n"
        f"{joined}\n\n"
        f"Labels to rank: {labels}. Every label must appear exactly once.\n"
        'Reply with ONLY this JSON, nothing else: {"ranking": [["A"], ["B", "C"]], "reason": "one short sentence"}'
    )


def _parse_judge_ranking(raw: str, labels: list[str]) -> tuple[list[list[str]], str]:
    match = re.search(r"\{.*\}", raw, re.DOTALL)
    if not match:
        raise ValueError("no JSON object in judge output")
    data = json.loads(match.group(0))
    groups = [[g] if isinstance(g, str) else list(g) for g in data.get("ranking", [])]
    flat = [label for group in groups for label in group]
    if not groups or sorted(flat) != sorted(labels):
        raise ValueError("judge ranking is not a full ordering of the labels")
    return groups, str(data.get("reason", ""))


@router.post("/auto-rank", response_model=EvalAutoRankResponse)
async def auto_rank(
    body: EvalAutoRankRequest,
    current_user: User = Depends(auth_service.get_current_user),
    db: AsyncSession = Depends(get_db),
):
    pipeline = body.pipeline or settings.BLINDEVAL_PIPELINE
    per_index = body.per_index or settings.BLINDEVAL_PER_INDEX
    rnd, items, label_map = await _execute_search(body.query, pipeline, per_index, current_user.id, db)
    labels = [item.label for item in items]
    judge_model = body.judge_model or settings.JUDGE_MODEL
    groups: list[list[str]] | None = None
    reason = ""
    raw = ""
    last_error: Exception | None = None
    for _ in range(_JUDGE_ATTEMPTS):
        try:
            raw = await llm_service.complete(_judge_prompt(body.query, items), model=judge_model)
            groups, reason = _parse_judge_ranking(raw, labels)
            break
        except Exception as e:
            last_error = e
            print(f"[blindeval] judge attempt failed ({e}); raw={raw[:300]!r}")
    if groups is None:
        raise HTTPException(status_code=502, detail=f"LLM judge failed: {last_error}")
    db.add(EvalVote(round_id=rnd.id, user_id=current_user.id, judge=judge_model, ranking_json=json.dumps(groups)))
    await db.commit()
    resolved = [[label_map[label] for label in group] for group in groups]
    print(f"[blindeval] auto-rank round={rnd.id} judge={judge_model} ranking={resolved} reason={reason!r}")
    return EvalAutoRankResponse(
        round_id=rnd.id, query=body.query, pipeline=pipeline, judge=judge_model,
        ranking=resolved, reason=reason,
    )


@router.post("/vote")
async def submit_vote(
    body: EvalVoteRequest,
    current_user: User = Depends(auth_service.get_current_user),
    db: AsyncSession = Depends(get_db),
):
    rnd = (await db.execute(select(EvalRound).where(EvalRound.id == body.round_id))).scalar_one_or_none()
    if rnd is None:
        raise HTTPException(status_code=404, detail="round not found")
    label_map = json.loads(rnd.label_map_json)
    groups = [[g] if isinstance(g, str) else list(g) for g in body.ranking]
    flat = [label for group in groups for label in group]
    if not groups or sorted(flat) != sorted(label_map):
        raise HTTPException(status_code=400, detail="ranking must order every label exactly once")
    existing = (
        await db.execute(
            select(func.count())
            .select_from(EvalVote)
            .where(EvalVote.round_id == body.round_id, EvalVote.user_id == current_user.id)
        )
    ).scalar()
    if existing:
        raise HTTPException(status_code=409, detail="already voted on this round")
    db.add(EvalVote(round_id=body.round_id, user_id=current_user.id, ranking_json=json.dumps(groups)))
    await db.commit()
    resolved = [[label_map[label] for label in group] for group in groups]
    return {"round_id": body.round_id, "ranking": resolved}


@router.get("/leaderboard", response_model=EvalLeaderboard)
async def leaderboard(
    judge: str = Query("all"),
    current_user: User = Depends(auth_service.get_current_user),
    db: AsyncSession = Depends(get_db),
):
    if judge not in ("all", "human", "llm"):
        raise HTTPException(status_code=400, detail="judge must be all, human or llm")
    rounds = (await db.execute(select(EvalRound))).scalars().all()
    stmt = select(EvalVote)
    if judge == "human":
        stmt = stmt.where(EvalVote.judge.is_(None))
    elif judge == "llm":
        stmt = stmt.where(EvalVote.judge.is_not(None))
    votes = (await db.execute(stmt)).scalars().all()
    by_round = {r.id: r for r in rounds}

    ranks: dict[str, list[int]] = {}
    wins: dict[str, int] = {}
    voted_rounds: set[int] = set()
    for vote in votes:
        rnd = by_round.get(vote.round_id)
        if rnd is None:
            continue
        try:
            label_map = json.loads(rnd.label_map_json)
            ranking = json.loads(vote.ranking_json)
        except ValueError:
            continue
        flat = [label for group in ranking for label in (group if isinstance(group, list) else [group])]
        if sorted(flat) != sorted(label_map):
            continue
        voted_rounds.add(vote.round_id)
        groups = [g if isinstance(g, list) else [g] for g in ranking]
        position = 1
        for group in groups:
            average_rank = position + (len(group) - 1) / 2
            for label in group:
                index = label_map[label]
                ranks.setdefault(index, []).append(average_rank)
                if position == 1:
                    wins[index] = wins.get(index, 0) + 1 / len(group)
            position += len(group)

    entries = []
    for index in sorted(ranks):
        positions = ranks[index]
        entries.append(
            {
                "index": index,
                "votes": len(positions),
                "mean_rank": round(sum(positions) / len(positions), 3),
                "win_rate": round(wins.get(index, 0) / len(positions), 3),
            }
        )
    entries.sort(key=lambda e: (e["mean_rank"], -e["win_rate"]))
    return {"rounds": len(voted_rounds), "total_votes": len(votes), "entries": entries}
