"""
Compare chunking strategies by retrieval quality.

Each strategy is expected in its own index, ``<prefix><strategy>`` (default
prefix ``csc_notes_``), built by the indexer on the same documents. Questions
carry a gold span in the shared word-index space, so relevance is judged by
span overlap and never by chunk id.

Dataset: JSONL (or a JSON array) with, per question,
    question   | query                         the question text
    paper_id   | doc_id                        document the answer is in
    gold_start | span_start ... and gold_end | span_end     word-index span
  or gold_spans: [[start, end], ...]           several gold spans
    id (optional)

Metrics, per question (then averaged):
    hit@k    a relevant chunk is in the top k          k in 1, 3, 5, 10
    mrr      reciprocal rank of the first relevant chunk
    cov@k    share of the gold words inside the union of the top-k chunks
    prec@k   share of the retrieved words (union) that lie inside gold
    hit@Bw / cov@Bw   same, but for the chunks that fit in a budget of B words
                      of results, which removes the advantage of larger chunks

A chunk is relevant when it is from the right paper and
overlap_words / min(gold_words, chunk_words) >= --min-overlap.

Hierarchical is scored twice: on leaf spans ("hierarchical") and on the
deduplicated parent spans ("hierarchical+parent").

Differences against --baseline are paired bootstrap 95% intervals over
questions; "*" marks intervals that exclude zero.

--dump-retrieved FILE saves what each variant retrieved (top --dump-k results
per question, with chunk text, span, score and span-based relevance) as JSONL,
one line per question x variant x retriever, for LLM-judge or manual review.
"""

import argparse
import csv
import json
import sys
from collections import defaultdict
from dataclasses import dataclass
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from app.services.elasticsearch import es_service
from app.services.embedding import embedding_service

ALL_STRATEGIES = ("fixed", "recursive", "semantic", "document", "hierarchical")
ALL_RETRIEVERS = ("keyword", "semantic", "hybrid", "hybrid_rerank")
KS = (1, 3, 5, 10)


# --------------------------------------------------------------------------- #
# Data
# --------------------------------------------------------------------------- #

@dataclass
class Question:
    id: str
    question: str
    paper_id: str
    gold: list  # merged, sorted [(start, end), ...]
    gold_text: str = ""
    alt_gold: dict = None  # {paper_id: [(start, end), ...]}

    @property
    def gold_len(self) -> int:
        return sum(e - s for s, e in self.gold)


@dataclass
class Retrieved:
    paper_id: str
    start: int
    end: int
    chunk_id: str = ""
    text: str = ""
    score: float = 0.0
    raw_score: float = 0.0
    heading: str = ""

    @property
    def size(self) -> int:
        return self.end - self.start


def _first(d: dict, keys):
    for k in keys:
        if d.get(k) is not None:
            return d[k]
    return None


def load_dataset(path: str) -> list[Question]:
    text = Path(path).read_text(encoding="utf-8")
    if text.lstrip().startswith("["):
        items = json.loads(text)
    else:
        items = [json.loads(line) for line in text.splitlines() if line.strip()]

    questions = []
    for i, d in enumerate(items):
        q = _first(d, ("question", "query"))
        pid = _first(d, ("paper_id", "doc_id"))
        spans = d.get("gold_spans")
        if spans is None:
            s = _first(d, ("gold_start", "gold_span_start", "span_start"))
            e = _first(d, ("gold_end", "gold_span_end", "span_end"))
            spans = [[s, e]] if s is not None and e is not None else None
        if not q or pid is None or not spans:
            raise ValueError(f"item {i}: need question, paper_id and a gold span; found keys {sorted(d)}")
        gold = _merge([(int(a), int(b)) for a, b in spans])
        alt_answers = d.get("alt_gold_answers") or []
        alt_gold = defaultdict(list)
        for alt in alt_answers:
            apid = alt.get("paper_id")
            aspan = alt.get("span")
            if apid and aspan:
                alt_gold[str(apid)].append((int(aspan[0]), int(aspan[1])))
        alt_gold_merged = {p: _merge(sp) for p, sp in alt_gold.items()} if alt_gold else None
        questions.append(Question(str(d.get("id", i)), q, str(pid), gold, str(d.get("gold_text") or ""), alt_gold_merged))
    return questions


# --------------------------------------------------------------------------- #
# Interval maths and metrics
# --------------------------------------------------------------------------- #

def _merge(intervals) -> list:
    out: list = []
    for s, e in sorted(intervals):
        if e <= s:
            continue
        if out and s <= out[-1][1]:
            out[-1] = (out[-1][0], max(out[-1][1], e))
        else:
            out.append((s, e))
    return out


def _inter_len(a: list, b: list) -> int:
    """Total overlap of two merged interval lists."""
    i = j = total = 0
    while i < len(a) and j < len(b):
        lo, hi = max(a[i][0], b[j][0]), min(a[i][1], b[j][1])
        if hi > lo:
            total += hi - lo
        if a[i][1] < b[j][1]:
            i += 1
        else:
            j += 1
    return total


def is_relevant(r: Retrieved, q: Question, min_overlap: float) -> bool:
    if r.paper_id == q.paper_id:
        target_gold = q.gold
        g_len = q.gold_len
    elif q.alt_gold and r.paper_id in q.alt_gold:
        target_gold = q.alt_gold[r.paper_id]
        g_len = sum(e - s for s, e in target_gold)
    else:
        return False
    denom = min(g_len, r.size)
    return denom > 0 and _inter_len([(r.start, r.end)], target_gold) / denom >= min_overlap


def coverage(rs: list, q: Question) -> float:
    spans = _merge([(r.start, r.end) for r in rs if r.paper_id == q.paper_id])
    cov = _inter_len(spans, q.gold) / q.gold_len if q.gold_len else 0.0
    if q.alt_gold:
        for apid, agold in q.alt_gold.items():
            aspans = _merge([(r.start, r.end) for r in rs if r.paper_id == apid])
            alen = sum(e - s for s, e in agold)
            if alen > 0:
                cov = max(cov, _inter_len(aspans, agold) / alen)
    return cov


def precision(rs: list, q: Question) -> float:
    by_paper: dict = defaultdict(list)
    for r in rs:
        by_paper[r.paper_id].append((r.start, r.end))
    total = good = 0
    for pid, spans in by_paper.items():
        merged = _merge(spans)
        total += sum(e - s for s, e in merged)
        if pid == q.paper_id:
            good += _inter_len(merged, q.gold)
        elif q.alt_gold and pid in q.alt_gold:
            good += _inter_len(merged, q.alt_gold[pid])
    return good / total if total else 0.0


def within_budget(rs: list, budget: int) -> list:
    """Leading results whose combined size fits in ``budget`` words."""
    out, used = [], 0
    for r in rs:
        if used + r.size > budget:
            break
        out.append(r)
        used += r.size
    return out


def question_metrics(rs: list, q: Question, budgets, min_overlap: float) -> dict:
    rel = [is_relevant(r, q, min_overlap) for r in rs]
    first = next((i + 1 for i, x in enumerate(rel) if x), None)
    m = {"mrr": 1.0 / first if first else 0.0}
    for k in KS:
        m[f"hit@{k}"] = float(any(rel[:k]))
        m[f"cov@{k}"] = coverage(rs[:k], q)
        m[f"prec@{k}"] = precision(rs[:k], q)
    for b in budgets:
        chosen = within_budget(rs, b)
        m[f"hit@{b}w"] = float(any(rel[: len(chosen)]))
        m[f"cov@{b}w"] = coverage(chosen, q)
    m["n_retrieved"] = len(rs)
    return m


def paired_ci(a, b, n_boot: int = 2000, seed: int = 0):
    """Mean difference a-b with a paired bootstrap 95% interval over questions."""
    d = np.asarray(a, dtype=float) - np.asarray(b, dtype=float)
    rng = np.random.default_rng(seed)
    idx = rng.integers(0, len(d), size=(n_boot, len(d)))
    lo, hi = np.percentile(d[idx].mean(axis=1), [2.5, 97.5])
    return float(d.mean()), float(lo), float(hi)


# --------------------------------------------------------------------------- #
# Retrieval
# --------------------------------------------------------------------------- #

def retrieve(retriever: str, question: str, qvec, index: str, depth: int) -> list[dict]:
    if retriever == "keyword":
        return es_service.keyword_search(question, limit=depth, index=index)
    if retriever == "semantic":
        return es_service.semantic_search_cosine(qvec, limit=depth, index=index)
    if retriever == "hybrid":
        return es_service.hybrid_search(question, qvec, limit=depth, rerank=False, index=index)
    if retriever == "hybrid_rerank":
        return es_service.hybrid_search(question, qvec, limit=depth, rerank=True, index=index)
    raise ValueError(f"unknown retriever {retriever!r}")


def to_retrieved(hits: list[dict], use_parent: bool, index: str) -> list[Retrieved]:
    out, seen = [], set()
    for h in hits:
        s, e = h.get("span_start"), h.get("span_end")
        if s is None or e is None:
            raise ValueError(f"index '{index}' has no span_start/span_end; was it built with --strategy?")
        text = h.get("text") or ""
        if use_parent and h.get("parent_span_start") is not None:
            s, e = h["parent_span_start"], h["parent_span_end"]
            text = h.get("parent_text") or text  # parent_text is stored only when it differs from the leaf
        key = (h["paper_id"], s, e)
        if use_parent:
            if key in seen:  # several leaves of one parent count once
                continue
            seen.add(key)
        out.append(Retrieved(
            str(h["paper_id"]), int(s), int(e),
            chunk_id=str(h.get("chunk_id") or ""), text=text,
            score=float(h.get("score") or 0.0), raw_score=float(h.get("raw_score") or 0.0),
            heading=h.get("heading") or "",
        ))
    return out


def indexed_papers(index: str) -> set:
    resp = es_service.client.search(
        index=index, body={"size": 0, "aggs": {"p": {"terms": {"field": "paper_id", "size": 10000}}}}
    )
    return {b["key"] for b in resp["aggregations"]["p"]["buckets"]}


def dump_record(f, q: Question, variant: str, retriever: str, index: str, rs: list,
                k: int, min_overlap: float) -> None:
    """One JSON line: the question, its gold, and the top-k results as retrieved."""
    f.write(json.dumps({
        "qid": q.id,
        "question": q.question,
        "paper_id": q.paper_id,
        "gold_spans": [list(g) for g in q.gold],
        "gold_text": q.gold_text,
        "variant": variant,
        "retriever": retriever,
        "index": index,
        "results": [
            {
                "rank": i + 1,
                "chunk_id": r.chunk_id,
                "paper_id": r.paper_id,
                "span_start": r.start,
                "span_end": r.end,
                "words": r.size,
                "score": r.score,
                "raw_score": r.raw_score,
                "heading": r.heading,
                "relevant_by_span": is_relevant(r, q, min_overlap),
                "text": r.text,
            }
            for i, r in enumerate(rs[:k])
        ],
    }, ensure_ascii=False) + "\n")


# --------------------------------------------------------------------------- #
# Reporting
# --------------------------------------------------------------------------- #

def _table(headers: list, rows: list) -> str:
    widths = [max(len(str(x)) for x in col) for col in zip(headers, *rows)]
    line = lambda r: "  ".join(str(c).ljust(w) if i == 0 else str(c).rjust(w) for i, (c, w) in enumerate(zip(r, widths)))
    return "\n".join([line(headers), line(["-" * w for w in widths]), *map(line, rows)])


def report(per: dict, variants: list, retrievers: list, budgets: list, baseline: str, seed: int) -> None:
    budget_cols = [c for b in budgets for c in (f"hit@{b}w", f"cov@{b}w")]
    cols = ["hit@1", "hit@5", "mrr", "cov@5", "prec@5"] + budget_cols
    delta_cols = ["hit@5", "mrr"] + budget_cols

    for retr in retrievers:
        print(f"\n=== retriever: {retr} (n={len(per[(variants[0], retr)]['mrr'])} questions) ===")
        rows = [[v] + [f"{np.mean(per[(v, retr)][c]):.3f}" for c in cols] for v in variants]
        print(_table(["variant"] + cols, rows))

        if baseline not in variants:
            continue
        print(f"\n  difference vs {baseline} (95% paired bootstrap CI; * = excludes 0)")
        rows = []
        for v in variants:
            if v == baseline:
                continue
            row = [v]
            for c in delta_cols:
                mean, lo, hi = paired_ci(per[(v, retr)][c], per[(baseline, retr)][c], seed=seed)
                star = "*" if lo > 0 or hi < 0 else " "
                row.append(f"{mean:+.3f} [{lo:+.3f},{hi:+.3f}]{star}")
            rows.append(row)
        print(_table(["variant"] + delta_cols, rows))


# --------------------------------------------------------------------------- #
# Main
# --------------------------------------------------------------------------- #

def main() -> None:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--dataset", required=True)
    p.add_argument("--strategies", default=",".join(ALL_STRATEGIES))
    p.add_argument("--index-prefix", default="csc_notes_")
    p.add_argument("--retrievers", default="keyword,semantic,hybrid",
                   help=f"comma list from {ALL_RETRIEVERS}; hybrid_rerank is slower")
    p.add_argument("--depth", type=int, default=20, help="results retrieved per query (>= 10)")
    p.add_argument("--budgets", default="1000,2000", help="word budgets for the equal-budget metrics")
    p.add_argument("--min-overlap", type=float, default=0.5)
    p.add_argument("--baseline", default="fixed")
    p.add_argument("--limit", type=int, default=None, help="use only the first N questions")
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--out", default=None, help="write per-question results to this CSV")
    p.add_argument("--dump-retrieved", default=None, metavar="FILE",
                   help="write the retrieved chunks per question/variant/retriever to this JSONL (for an LLM judge)")
    p.add_argument("--dump-k", type=int, default=5, help="results per query saved by --dump-retrieved")
    args = p.parse_args()

    strategies = [s.strip() for s in args.strategies.split(",") if s.strip()]
    retrievers = [r.strip() for r in args.retrievers.split(",") if r.strip()]
    budgets = [int(b) for b in args.budgets.split(",") if b.strip()]
    depth = max(args.depth, max(KS))
    for s in strategies:
        if s not in ALL_STRATEGIES:
            sys.exit(f"unknown strategy {s!r}")
    for r in retrievers:
        if r not in ALL_RETRIEVERS:
            sys.exit(f"unknown retriever {r!r}")

    questions = load_dataset(args.dataset)
    if args.limit:
        questions = questions[: args.limit]

    # Compare every variant on the same questions: keep only papers present in every index.
    indexes = {s: f"{args.index_prefix}{s}" for s in strategies}
    present = None
    for s, idx in indexes.items():
        ids = indexed_papers(idx)
        print(f"  {idx}: {len(ids)} papers")
        present = ids if present is None else present & ids
    kept = [q for q in questions if q.paper_id in present]
    print(f"Questions: {len(kept)} usable, {len(questions) - len(kept)} dropped (paper not in every index)")
    if not kept:
        sys.exit("No questions left; check paper_id values and that all indexes cover the same documents.")
    print(f"Gold span length (words): mean {np.mean([q.gold_len for q in kept]):.0f}, "
          f"min {min(q.gold_len for q in kept)}, max {max(q.gold_len for q in kept)}")

    qvecs = {}
    if any(r != "keyword" for r in retrievers):
        print("Embedding questions ...")
        qvecs = {q.id: embedding_service.get_query_embeddings(q.question) for q in kept}

    dump = open(args.dump_retrieved, "w", encoding="utf-8") if args.dump_retrieved else None
    rows, variants = [], []
    for strategy in strategies:
        index = indexes[strategy]
        these = [(strategy, False)] + ([("hierarchical+parent", True)] if strategy == "hierarchical" else [])
        for name, _ in these:
            variants.append(name)
        for retriever in retrievers:
            print(f"  {strategy} / {retriever} ...")
            for q in kept:
                hits = retrieve(retriever, q.question, qvecs.get(q.id), index, depth)
                for name, use_parent in these:
                    rs = to_retrieved(hits, use_parent, index)
                    if dump:
                        dump_record(dump, q, name, retriever, index, rs, args.dump_k, args.min_overlap)
                    m = question_metrics(rs, q, budgets, args.min_overlap)
                    rows.append({"variant": name, "retriever": retriever, "qid": q.id, **m})

    if dump:
        dump.close()
        print(f"Retrieved chunks (top {args.dump_k}) written to {args.dump_retrieved}")

    per: dict = defaultdict(lambda: defaultdict(list))
    for r in rows:
        for k, v in r.items():
            if k not in ("variant", "retriever", "qid"):
                per[(r["variant"], r["retriever"])][k].append(v)

    report(per, variants, retrievers, budgets, args.baseline, args.seed)

    if args.out:
        with open(args.out, "w", newline="", encoding="utf-8") as f:
            w = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
            w.writeheader()
            w.writerows(rows)
        print(f"\nPer-question results written to {args.out}")


if __name__ == "__main__":
    main()