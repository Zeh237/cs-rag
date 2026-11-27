"""
LLM-as-judge for the chunking evaluation.

Reads the file written by ``eval_chunking.py --dump-retrieved`` and adds two layers on top of the span
metrics.

--mode chunks (default)
    Every retrieved chunk is judged on its own: does this passage contain what the question asks for
    (answers / partial / no)? The judge sees only the question and the passage (optionally the
    reference text with --with-reference), never the strategy, retriever or rank. Reports judged
    Hit@k, MRR, precision@k and an equal-word-budget hit next to the span-based numbers, the
    agreement between judge and span labels, and writes the disagreements for manual review.

--mode answers
    A model answers each question from the retrieved context (the results that fit in --budget
    words), and the judge grades the answer against the reference text (gold_text): correctness,
    support by the context, and abstentions. This is the only fair test of parent expansion, chunk
    size and reranking. Needs gold_text in the dataset, and --dump-k large enough to fill the budget.

Judge endpoint: JUDGE_API_BASE / JUDGE_API_KEY / JUDGE_MODEL in settings or the environment, falling back
to the vision API credentials; override with --judge-base-url / --judge-model. Use a judge from a
different model family than the one that answers (settings.LLM_MODEL) or wrote the questions.

Everything is cached by content in --cache, so reruns only pay for new pairs and an interrupted run
(for example by quota) resumes where it stopped. Use --dry-run to see how many calls a run needs.
"""

import argparse
import asyncio
import csv
import hashlib
import json
import os
import sys
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from app.services.llm import JUDGE_PROMPT_VERSION, VisionQuotaExhausted, llm_service

VERDICT_SCORE = {"correct": 1.0, "partial": 0.5, "incorrect": 0.0}


# --------------------------------------------------------------------------- #
# Small utilities
# --------------------------------------------------------------------------- #

def _key(*parts) -> str:
    return hashlib.sha1(json.dumps(parts, ensure_ascii=False, sort_keys=True).encode()).hexdigest()


class Cache:
    """Append-only JSONL cache: {"key", "kind", "result"} per line."""

    def __init__(self, path: str):
        self.path = Path(path)
        self.path.parent.mkdir(parents=True, exist_ok=True)
        self.data: dict = {}
        if self.path.exists():
            for line in self.path.read_text(encoding="utf-8").splitlines():
                if line.strip():
                    d = json.loads(line)
                    self.data[d["key"]] = d["result"]
        self._f = open(self.path, "a", encoding="utf-8")

    def get(self, key: str):
        return self.data.get(key)

    def put(self, key: str, kind: str, result: dict) -> None:
        self.data[key] = result
        self._f.write(json.dumps({"key": key, "kind": kind, "result": result}, ensure_ascii=False) + "\n")
        self._f.flush()


def _table(headers: list, rows: list) -> str:
    widths = [max(len(str(x)) for x in col) for col in zip(headers, *rows)]
    line = lambda r: "  ".join(str(c).ljust(w) if i == 0 else str(c).rjust(w) for i, (c, w) in enumerate(zip(r, widths)))
    return "\n".join([line(headers), line(["-" * w for w in widths]), *map(line, rows)])


def paired_ci(a, b, n_boot: int = 2000, seed: int = 0):
    d = np.asarray(a, dtype=float) - np.asarray(b, dtype=float)
    rng = np.random.default_rng(seed)
    idx = rng.integers(0, len(d), size=(n_boot, len(d)))
    lo, hi = np.percentile(d[idx].mean(axis=1), [2.5, 97.5])
    return float(d.mean()), float(lo), float(hi)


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


def check_span_relevance(chunk_paper: str, start: int, end: int, q_rec: dict, min_overlap: float = 0.5) -> bool:
    size = end - start
    if size <= 0:
        return False

    # 1. Primary paper check (including multiple merged gold_spans)
    orig_paper = q_rec.get("paper_id")
    if chunk_paper == orig_paper:
        spans = q_rec.get("gold_spans")
        if not spans:
            s, e = q_rec.get("gold_start"), q_rec.get("gold_end")
            spans = [[s, e]] if s is not None and e is not None else []
        if spans:
            merged = _merge([(int(a), int(b)) for a, b in spans])
            gold_len = sum(b - a for a, b in merged)
            denom = min(gold_len, size)
            if denom > 0 and _inter_len([(start, end)], merged) / denom >= min_overlap:
                return True

    # 2. Cross-paper verified alternatives check
    for alt in q_rec.get("alt_gold_answers") or []:
        if alt.get("paper_id") == chunk_paper and alt.get("span"):
            alt_s, alt_e = alt["span"]
            alt_len = alt_e - alt_s
            denom = min(alt_len, size)
            if denom > 0 and _inter_len([(start, end)], [(int(alt_s), int(alt_e))]) / denom >= min_overlap:
                return True

    return False


def get_combined_reference(r: dict) -> str | None:
    """Return combined primary and alternative gold reference text for the judge."""
    refs = []
    gold_text = r.get("gold_text") or ""
    if gold_text:
        refs.append(f"[Primary]: {gold_text}")
    dataset_rec = r.get("dataset_rec") or {}
    for i, alt in enumerate(dataset_rec.get("alt_gold_answers") or [], 1):
        alt_text = alt.get("text")
        if alt_text:
            refs.append(f"[Alternative {i} ({alt.get('paper_id')})]: {alt_text}")
    return "\n\n".join(refs) if refs else (gold_text or None)


def load_records(path: str, variants, retrievers, limit_questions, dataset_path: str | None = None) -> list[dict]:
    records = [json.loads(line) for line in Path(path).read_text(encoding="utf-8").splitlines() if line.strip()]
    if variants:
        records = [r for r in records if r["variant"] in variants]
    if retrievers:
        records = [r for r in records if r["retriever"] in retrievers]
    if limit_questions:
        keep = list(dict.fromkeys(r["qid"] for r in records))[:limit_questions]
        records = [r for r in records if r["qid"] in set(keep)]

    dataset_map: dict[str, dict] = {}
    if dataset_path and Path(dataset_path).exists():
        for line in Path(dataset_path).read_text(encoding="utf-8").splitlines():
            if line.strip():
                d = json.loads(line)
                qid = d.get("id") or f"{d.get('paper_id')}:{d.get('gold_start')}-{d.get('gold_end')}"
                dataset_map[qid] = d

    updated_spans = 0
    for r in records:
        d_rec = dataset_map.get(r.get("qid", ""))
        if d_rec:
            r["dataset_rec"] = d_rec
            if d_rec.get("alt_gold_answers"):
                r["alt_gold_answers"] = d_rec["alt_gold_answers"]

        for x in r["results"]:
            x["text"] = x.get("text") or ""
            if d_rec:
                pid = x.get("paper_id")
                s = x.get("span_start")
                e = x.get("span_end")
                if pid and s is not None and e is not None:
                    new_rel = check_span_relevance(pid, int(s), int(e), d_rec)
                    if new_rel != bool(x.get("relevant_by_span")):
                        x["relevant_by_span"] = new_rel
                        updated_spans += 1

    if dataset_map and updated_spans:
        print(f"Synced with dataset: updated span relevance on {updated_spans} chunk(s) using verified alternatives.")

    return records


async def run_pending(pending: dict, worker, concurrency: int, cache: Cache, kind: str, label: str):
    """Run worker(*args) for every pending (key -> args); results go to the cache as they finish."""
    sem = asyncio.Semaphore(concurrency)
    stop = asyncio.Event()
    errors: Counter = Counter()
    done = 0

    async def one(key, args):
        nonlocal done
        if stop.is_set():
            return
        async with sem:
            if stop.is_set():
                return
            try:
                cache.put(key, kind, await worker(*args))
            except VisionQuotaExhausted as exc:
                stop.set()
                errors["quota"] += 1
                print(f"  ! {exc}\n  ! stopping; rerun later, finished work is cached")
            except Exception as exc:
                errors[type(exc).__name__] += 1
                if sum(errors.values()) <= 3:
                    print(f"  ! {label}: {type(exc).__name__}: {str(exc)[:160]}")
            done += 1
            if done % 25 == 0:
                print(f"  {label}: {done}/{len(pending)}")

    await asyncio.gather(*(one(k, a) for k, a in pending.items()))
    return errors, stop.is_set()


def _words(records_pairs: dict) -> int:
    return sum(len((q + " " + t).split()) for q, t, *_ in records_pairs.values())


# --------------------------------------------------------------------------- #
# Mode: chunks
# --------------------------------------------------------------------------- #

def chunk_key(model: str, question: str, text: str, reference: str | None) -> str:
    return _key("chunk", JUDGE_PROMPT_VERSION, model, question, text, reference or "")


def chunk_metrics(rec: dict, verdicts: list[str], k: int, budget: int) -> dict:
    res = rec["results"][:k]
    strict = [v == "answers" for v in verdicts]
    lenient = [v in ("answers", "partial") for v in verdicts]
    span = [bool(x["relevant_by_span"]) for x in res]
    m: dict = {}
    for name, flags in (("j", strict), ("jl", lenient), ("s", span)):
        first = next((i + 1 for i, f in enumerate(flags) if f), None)
        m[f"{name}_mrr"] = 1.0 / first if first else 0.0
        for kk in (1, 3, 5):
            if kk <= k:
                m[f"{name}_hit@{kk}"] = float(any(flags[:kk]))
    m[f"j_prec@{k}"] = sum(strict) / len(strict) if strict else 0.0
    used = n = 0
    for x in res:
        if used + x["words"] > budget:
            break
        used += x["words"]
        n += 1
    m[f"j_hit@{budget}w"] = float(any(strict[:n]))
    m[f"s_hit@{budget}w"] = float(any(span[:n]))
    return m


def kappa(a: int, b: int, c: int, d: int) -> float:
    n = a + b + c + d
    if n == 0:
        return float("nan")
    po = (a + d) / n
    pe = ((a + b) * (a + c) + (c + d) * (b + d)) / (n * n)
    return (po - pe) / (1 - pe) if pe < 1 else float("nan")


async def mode_chunks(args, records, cache, model, api_key) -> None:
    k = args.judge_k
    ref = lambda r: get_combined_reference(r) if args.with_reference else None

    tasks: dict = {}
    for r in records:
        for x in r["results"][:k]:
            tasks[chunk_key(model, r["question"], x["text"], ref(r))] = (r["question"], x["text"], ref(r))
    pending = {key: v for key, v in tasks.items() if cache.get(key) is None}
    print(f"{len(records)} records, {len(tasks)} unique (question, passage) pairs, "
          f"{len(tasks) - len(pending)} cached, {len(pending)} to judge (about {_words(pending):,} words of input)")
    if args.dry_run:
        return

    async def worker(question, text, reference):
        return await llm_service.judge_chunk(question, text, reference, base_url=args.judge_base_url,
                                             api_key=api_key, model=args.judge_model)

    errors, stopped = await run_pending(pending, worker, args.concurrency, cache, "chunk", "judging")
    if errors:
        print(f"  judge errors: {dict(errors)}")

    # Per-record verdicts; a record is complete only if every judged slot has a verdict.
    complete, rows = [], []
    for r in records:
        verdicts = []
        for x in r["results"][:k]:
            got = cache.get(chunk_key(model, r["question"], x["text"], ref(r)))
            verdicts.append(got["verdict"] if got else None)
        if None in verdicts or not verdicts:
            continue
        m = chunk_metrics(r, verdicts, k, args.budget)
        rows.append({"variant": r["variant"], "retriever": r["retriever"], "qid": r["qid"], **m})
        complete.append((r, verdicts))
    missing = len(records) - len(complete)
    if missing:
        print(f"  ! {missing} record(s) lack verdicts and are excluded; rerun to fill them in")
    if not rows:
        return

    kmax = min(5, k)
    cols = ["s_hit@1", "j_hit@1", "jl_hit@1", "s_mrr", "j_mrr", f"s_hit@{kmax}", f"j_hit@{kmax}",
            f"j_prec@{k}", f"s_hit@{args.budget}w", f"j_hit@{args.budget}w"]
    delta_cols = ["j_hit@1", "j_mrr", f"j_hit@{kmax}", f"j_hit@{args.budget}w"]
    report_tables(rows, cols, delta_cols, args, title="judged retrieval (j = judge: 'answers', jl = answers or "
                                                      "partial, s = span label)")

    # Agreement between the judge and the span labels, over unique (question, passage) pairs.
    seen: dict = {}
    for r, verdicts in complete:
        for rank, (x, v) in enumerate(zip(r["results"][:k], verdicts), 1):
            key = chunk_key(model, r["question"], x["text"], ref(r))
            entry = seen.setdefault(key, {"rec": r, "x": x, "verdict": v, "where": []})
            entry["where"].append((r["variant"], r["retriever"], rank))
    tab = Counter()
    for e in seen.values():
        tab[(bool(e["x"]["relevant_by_span"]), e["verdict"])] += 1
    print("\n=== agreement between span labels and the judge (unique question-passage pairs) ===")
    print(_table(["", "judge: answers", "judge: partial", "judge: no"],
                 [[f"span relevant = {s}"] + [tab[(s, v)] for v in ("answers", "partial", "no")] for s in (True, False)]))
    a, b = tab[(True, "answers")], tab[(True, "partial")] + tab[(True, "no")]
    c, d = tab[(False, "answers")], tab[(False, "partial")] + tab[(False, "no")]
    print(f"Cohen's kappa (span vs judge 'answers'): {kappa(a, b, c, d):.2f}")
    top = [(r, v) for r, v in complete if not r["results"][0]["relevant_by_span"]]
    ok = sum(v[0] == "answers" for _, v in top)
    print(f"Rank-1 results that the span labels call wrong: {len(top)}; the judge says {ok} of them "
          f"({100 * ok / max(1, len(top)):.0f}%) do answer the question")

    if args.disagreements:
        out = []
        for e in seen.values():
            span, verdict = bool(e["x"]["relevant_by_span"]), e["verdict"]
            if span == (verdict == "answers"):
                continue
            kind = "span_wrong_judge_answers" if verdict == "answers" else "span_right_judge_not"
            judged = cache.get(chunk_key(model, e["rec"]["question"], e["x"]["text"], ref(e["rec"])))
            out.append({"kind": kind, "qid": e["rec"]["qid"], "question": e["rec"]["question"],
                        "gold_text": e["rec"].get("gold_text", ""), "verdict": verdict,
                        "evidence": judged.get("evidence", ""), "reason": judged.get("reason", ""),
                        "parts": judged.get("parts", []),
                        "paper_id": e["x"]["paper_id"], "span": [e["x"]["span_start"], e["x"]["span_end"]],
                        "text": e["x"]["text"], "seen_in": e["where"][:5]})
        out.sort(key=lambda o: (o["kind"], o["qid"]))
        Path(args.disagreements).write_text("\n".join(json.dumps(o, ensure_ascii=False) for o in out) + "\n",
                                            encoding="utf-8")
        counts = Counter(o["kind"] for o in out)
        print(f"Disagreements written to {args.disagreements}: {dict(counts)} (review these by hand; "
              "'span_wrong_judge_answers' are candidate alternative gold passages)")
    write_csv(args.out, rows)


# --------------------------------------------------------------------------- #
# Mode: answers
# --------------------------------------------------------------------------- #

def build_context(rec: dict, budget: int) -> tuple[list[dict], bool]:
    """Leading results that fit in ``budget`` words, and whether --dump-k may have cut the list short."""
    out, used = [], 0
    for x in rec["results"]:
        if used + x["words"] > budget:
            break
        out.append(x)
        used += x["words"]
    return out, (len(out) == len(rec["results"]) and used < 0.7 * budget)


def context_text(chunks: list[dict]) -> str:
    return "\n\n".join(f"[{i}] {c['text']}" for i, c in enumerate(chunks, 1))


async def mode_answers(args, records, cache, model, api_key) -> None:
    gen_model = llm_service.model_name
    usable = [r for r in records if r.get("gold_text") or (r.get("dataset_rec") and r["dataset_rec"].get("gold_text"))]
    if len(usable) < len(records):
        print(f"  {len(records) - len(usable)} record(s) without gold_text are skipped")
    plans, limited, empty = [], 0, 0
    for r in usable:
        chunks, cut = build_context(r, args.budget)
        limited += cut
        empty += not chunks
        ctx = context_text(chunks)
        gkey = _key("answer", gen_model, args.temperature, r["question"], ctx)
        plans.append((r, chunks, ctx, gkey))
    if limited:
        print(f"  ! for {limited} record(s) the dump held fewer words than the {args.budget}-word budget; "
              "rerun eval_chunking.py with a larger --dump-k for a fair comparison")
    if empty:
        print(f"  {empty} record(s) have no result that fits the budget (the model is asked with no context)")

    gen_pending = {}
    for r, chunks, ctx, gkey in plans:
        if cache.get(gkey) is None:
            gen_pending[gkey] = (r["question"], [(c["paper_id"], c["text"]) for c in chunks])
    print(f"{len(plans)} records, {len(set(p[3] for p in plans))} unique contexts, "
          f"{len(gen_pending)} answers to generate with {gen_model}")

    # The judge calls can only be counted once the answers exist; estimate for dry runs.
    est_judge = len(set(p[3] for p in plans))
    if args.dry_run:
        print(f"Up to {est_judge} answer-judge calls would follow.")
        return

    async def gen_worker(question, passages):
        chunks = [{"title": pid, "text": text, "page_start": 1} for pid, text in passages]
        answer = await llm_service.generate_response(question, chunks, temperature=args.temperature)
        if answer.startswith("Failed to generate answer"):
            raise RuntimeError(answer[:200])
        return {"answer": answer}

    errors, _ = await run_pending(gen_pending, gen_worker, args.gen_concurrency, cache, "answer", "generating")
    if errors:
        print(f"  generation errors: {dict(errors)}")

    def jkey(r, ctx, answer):
        ref_text = get_combined_reference(r) or ""
        return _key("answer-judge", JUDGE_PROMPT_VERSION, model, r["question"], answer, ref_text, ctx)

    judge_pending = {}
    for r, chunks, ctx, gkey in plans:
        got = cache.get(gkey)
        ref_text = get_combined_reference(r) or ""
        if got and cache.get(jkey(r, ctx, got["answer"])) is None:
            judge_pending[jkey(r, ctx, got["answer"])] = (r["question"], got["answer"], ref_text, ctx)
    print(f"{len(judge_pending)} answers to judge")

    async def judge_worker(question, answer, reference, ctx):
        return await llm_service.judge_answer(question, answer, reference, ctx, base_url=args.judge_base_url,
                                              api_key=api_key, model=args.judge_model)

    errors, _ = await run_pending(judge_pending, judge_worker, args.concurrency, cache, "answer-judge", "judging")
    if errors:
        print(f"  judge errors: {dict(errors)}")

    rows, review = [], []
    for r, chunks, ctx, gkey in plans:
        got = cache.get(gkey)
        verdict = cache.get(jkey(r, ctx, got["answer"])) if got else None
        if not verdict:
            continue
        rows.append({"variant": r["variant"], "retriever": r["retriever"], "qid": r["qid"],
                     "correct": float(verdict["correctness"] == "correct"),
                     "score": VERDICT_SCORE[verdict["correctness"]],
                     "abstained": float(verdict["abstained"]),
                     "faithful": float(verdict["supported_by_context"] == "yes"),
                     "context_words": sum(c["words"] for c in chunks)})
        review.append({"variant": r["variant"], "retriever": r["retriever"], "qid": r["qid"],
                       "question": r["question"], "reference": r["gold_text"], "answer": got["answer"], **verdict})
    missing = len(plans) - len(rows)
    if missing:
        print(f"  ! {missing} record(s) lack an answer or verdict and are excluded; rerun to fill them in")
    if not rows:
        return
    cols = ["correct", "score", "abstained", "faithful", "context_words"]
    report_tables(rows, cols, ["correct", "score"], args,
                  title=f"answer quality at a {args.budget}-word context budget (score: correct 1, partial 0.5)")
    if args.dump_answers:
        Path(args.dump_answers).write_text("\n".join(json.dumps(o, ensure_ascii=False) for o in review) + "\n",
                                           encoding="utf-8")
        print(f"Answers and verdicts written to {args.dump_answers}")
    write_csv(args.out, rows)


# --------------------------------------------------------------------------- #
# Reporting
# --------------------------------------------------------------------------- #

def report_tables(rows: list[dict], cols: list[str], delta_cols: list[str], args, title: str) -> None:
    by = defaultdict(lambda: defaultdict(dict))  # retriever -> variant -> qid -> metrics
    order = list(dict.fromkeys(r["variant"] for r in rows))
    for r in rows:
        by[r["retriever"]][r["variant"]][r["qid"]] = r
    for retriever, per_variant in by.items():
        variants = [v for v in order if v in per_variant]
        qids = set.intersection(*(set(per_variant[v]) for v in variants))  # same questions for every variant
        dropped = max(len(per_variant[v]) for v in variants) - len(qids)
        qids = sorted(qids)
        print(f"\n=== {title}; retriever: {retriever} (n={len(qids)} questions"
              f"{f', {dropped} dropped as incomplete' if dropped else ''}) ===")
        fmt = lambda c, v: f"{np.mean([per_variant[v][q][c] for q in qids]):.3f}"
        print(_table(["variant"] + cols, [[v] + [fmt(c, v) for c in cols] for v in variants]))
        if args.baseline in variants and len(variants) > 1 and len(qids) > 1:
            print(f"\n  difference vs {args.baseline} (95% paired bootstrap CI; * = excludes 0)")
            lines = []
            for v in variants:
                if v == args.baseline:
                    continue
                row = [v]
                for c in delta_cols:
                    mean, lo, hi = paired_ci([per_variant[v][q][c] for q in qids],
                                             [per_variant[args.baseline][q][c] for q in qids], seed=args.seed)
                    row.append(f"{mean:+.3f} [{lo:+.3f},{hi:+.3f}]{'*' if lo > 0 or hi < 0 else ' '}")
                lines.append(row)
            print(_table(["variant"] + delta_cols, lines))


def write_csv(path: str | None, rows: list[dict]) -> None:
    if path and rows:
        with open(path, "w", newline="", encoding="utf-8") as f:
            w = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
            w.writeheader()
            w.writerows(rows)
        print(f"\nPer-question results written to {path}")


# --------------------------------------------------------------------------- #
# Main
# --------------------------------------------------------------------------- #

def main() -> None:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--retrieved", default="eval/retrieved.jsonl", help="file from eval_chunking.py --dump-retrieved")
    p.add_argument("--dataset", default="eval/ground_truth_dataset.jsonl", help="path to ground truth dataset (to include alternative spans and references)")
    p.add_argument("--mode", choices=["chunks", "answers"], default="chunks")
    p.add_argument("--variants", default=None, help="comma list; default all in the file")
    p.add_argument("--retrievers", default=None, help="comma list; default all in the file")
    p.add_argument("--limit-questions", type=int, default=None, help="pilot run on the first N questions")
    p.add_argument("--judge-k", type=int, default=5, help="chunks mode: top-k results judged per record")
    p.add_argument("--budget", type=int, default=1000,
                   help="chunks mode: word budget for the judged hit metric; answers mode: context budget")
    p.add_argument("--with-reference", action="store_true", help="chunks mode: show the judge the reference text")
    p.add_argument("--judge-model", default=None)
    p.add_argument("--judge-base-url", default=None)
    p.add_argument("--judge-api-key", default=None, help="prefer JUDGE_API_KEY in the environment or settings")
    p.add_argument("--cache", default="eval/judge_cache.jsonl")
    p.add_argument("--concurrency", type=int, default=4, help="parallel judge calls")
    p.add_argument("--gen-concurrency", type=int, default=1, help="answers mode: parallel answer generations")
    p.add_argument("--temperature", type=float, default=0.0, help="answers mode: generation temperature")
    p.add_argument("--baseline", default="fixed")
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--out", default=None, help="write per-question judged results to this CSV")
    p.add_argument("--disagreements", default=None, help="chunks mode: JSONL of span/judge disagreements")
    p.add_argument("--dump-answers", default=None, help="answers mode: JSONL with answers and verdicts")
    p.add_argument("--dry-run", action="store_true", help="count the calls needed and exit")
    args = p.parse_args()

    split = lambda s: [x.strip() for x in s.split(",") if x.strip()] if s else None
    records = load_records(args.retrieved, split(args.variants), split(args.retrievers), args.limit_questions, dataset_path=args.dataset)
    if not records:
        sys.exit("No records match; check --retrieved, --variants and --retrievers.")
    api_key = args.judge_api_key or os.environ.get("JUDGE_API_KEY") or None
    try:
        endpoint = llm_service.resolve_judge(args.judge_base_url, api_key, args.judge_model)
    except RuntimeError as exc:
        sys.exit(f"Judge not configured: {exc}")
    model = endpoint["model"]
    print(f"Judge: {model} at {endpoint['base_url']} (prompt {JUDGE_PROMPT_VERSION})")
    if args.mode == "answers":
        print(f"Answer model: {llm_service.model_name}")
        if model == llm_service.model_name:
            print("  ! the judge and the answering model are the same; use a different model for the judge")

    cache = Cache(args.cache)
    run = mode_chunks if args.mode == "chunks" else mode_answers
    asyncio.run(run(args, records, cache, model, api_key))


if __name__ == "__main__":
    main()