"""
Second-pass verification of disagreement candidates and dataset update.

Reads disagreements produced by ``judge_retrieval.py --disagreements`` (specifically
candidates where span=False but judge=answers).
Automatically clusters overlapping candidate passages per question and document
so that we verify each distinct alternative passage only once instead of spamming
the server with duplicate/overlapping chunks from different chunking strategies.
If verified, updates ``ground_truth_dataset.jsonl`` with the merged alternative gold spans.

Usage:
    python eval/verify_disagreements.py --dry-run
    python eval/verify_disagreements.py --disagreements eval/disagreements_v2.jsonl
"""

import argparse
import asyncio
import hashlib
import json
import shutil
import sys
from collections import defaultdict
from dataclasses import dataclass
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from app.services.llm import VisionQuotaExhausted, llm_service

VERIFY_PROMPT_VERSION = "verify-v2"

_VERIFY_SYSTEM_PROMPT = (
    "You are an expert verifier auditing candidate alternative answers for a benchmark "
    "evaluating search retrieval quality across undergraduate computer science course notes.\n\n"
    "You will be given:\n"
    "1. A QUESTION\n"
    "2. PRIMARY REFERENCE ANSWER (the original ground-truth answer for reference)\n"
    "3. CANDIDATE ALTERNATIVE PASSAGE (retrieved from the notes)\n\n"
    "TASK:\n"
    "Determine whether the candidate alternative passage, independently and on its own, "
    "contains an accurate, sufficient, and direct answer to the question.\n\n"
    "CRITERIA FOR ACCEPTANCE (verified = true):\n"
    "- Directness: The passage explicitly answers what the question asks for (not just a tangential mention).\n"
    "- Correctness: The facts, formulas, or concepts in the passage are factually correct.\n"
    "- Self-contained: A student reading ONLY this passage could answer the question without guessing.\n\n"
    "CRITERIA FOR REJECTION (verified = false):\n"
    "- The passage mentions related terminology but does not answer the core question.\n"
    "- The passage describes a different specific algorithm/problem than the one named.\n"
    "- The passage is purely introductory or too vague.\n\n"
    "Respond with ONLY a single JSON object in this format:\n"
    "{\n"
    '  "verified": true or false,\n'
    '  "confidence": "high" or "medium" or "low",\n'
    '  "reason": "<concise one-sentence justification>"\n'
    "}"
)


def _key(*parts) -> str:
    return hashlib.sha1(json.dumps(parts, ensure_ascii=False, sort_keys=True).encode()).hexdigest()


class VerifyCache:
    """Append-only JSONL cache."""

    def __init__(self, path: Path):
        self.path = path
        self.path.parent.mkdir(parents=True, exist_ok=True)
        self.data: dict[str, dict] = {}
        if self.path.exists():
            for line in self.path.read_text(encoding="utf-8").splitlines():
                if line.strip():
                    try:
                        d = json.loads(line)
                        self.data[d["key"]] = d["result"]
                    except Exception:
                        pass
        self._f = open(self.path, "a", encoding="utf-8")

    def get(self, key: str):
        return self.data.get(key)

    def put(self, key: str, result: dict) -> None:
        self.data[key] = result
        self._f.write(json.dumps({"key": key, "result": result}, ensure_ascii=False) + "\n")
        self._f.flush()


def _merge_spans(intervals: list[tuple[int, int]]) -> list[list[int]]:
    """Merge overlapping or adjacent word index spans."""
    out: list[tuple[int, int]] = []
    for s, e in sorted(intervals):
        if e <= s:
            continue
        if out and s <= out[-1][1]:
            out[-1] = (out[-1][0], max(out[-1][1], e))
        else:
            out.append((s, e))
    return [[int(s), int(e)] for s, e in out]


def load_dataset_map(path: Path) -> dict[str, dict]:
    """Map question id -> question record."""
    records = {}
    if not path.exists():
        return records
    for line in path.read_text(encoding="utf-8").splitlines():
        if line.strip():
            d = json.loads(line)
            qid = d.get("id") or f"{d.get('paper_id')}:{d.get('gold_start')}-{d.get('gold_end')}"
            records[qid] = d
    return records


@dataclass
class PassageCluster:
    qid: str
    paper_id: str
    span_start: int
    span_end: int
    representative_text: str
    member_chunks: list[dict]

    @property
    def key(self) -> tuple:
        return (self.qid, self.paper_id, self.span_start, self.span_end)


def cluster_candidate_passages(candidates: list[dict], min_overlap_ratio: float = 0.1) -> list[PassageCluster]:
    """Cluster overlapping candidate chunks for the same question and paper into one distinct passage."""
    by_target = defaultdict(list)
    for c in candidates:
        by_target[(c["qid"], c["paper_id"])].append(c)

    clusters: list[PassageCluster] = []

    for (qid, paper_id), items in by_target.items():
        # Sort by span start
        items.sort(key=lambda x: x["span"][0])
        current_group = []

        for item in items:
            s, e = item["span"]
            if not current_group:
                current_group.append(item)
            else:
                # Check overlap with existing cluster members
                overlaps = False
                for existing in current_group:
                    es, ee = existing["span"]
                    inter = max(0, min(e, ee) - max(s, es))
                    denom = min(e - s, ee - es)
                    # Either they physically overlap or have a moderate intersection ratio
                    if inter > 0 and (inter / denom >= min_overlap_ratio or max(s, es) < min(e, ee)):
                        overlaps = True
                        break

                if overlaps:
                    current_group.append(item)
                else:
                    clusters.append(_build_cluster(qid, paper_id, current_group))
                    current_group = [item]

        if current_group:
            clusters.append(_build_cluster(qid, paper_id, current_group))

    return clusters


def _build_cluster(qid: str, paper_id: str, items: list[dict]) -> PassageCluster:
    spans = [x["span"] for x in items]
    min_s = min(s[0] for s in spans)
    max_e = max(s[1] for s in spans)
    # Pick representative text: select candidate with the longest text (most complete context)
    best_item = max(items, key=lambda x: len(x.get("text") or ""))
    representative_text = best_item.get("text") or ""
    return PassageCluster(
        qid=qid,
        paper_id=paper_id,
        span_start=min_s,
        span_end=max_e,
        representative_text=representative_text,
        member_chunks=items,
    )


async def verify_cluster(
    question: str,
    reference: str,
    passage: str,
    *,
    base_url: str | None = None,
    api_key: str | None = None,
    model: str | None = None,
) -> dict:
    user_prompt = (
        f"QUESTION:\n{question}\n\n"
        f"PRIMARY REFERENCE ANSWER (for context on what is expected):\n\"\"\"\n{reference}\n\"\"\"\n\n"
        f"CANDIDATE ALTERNATIVE PASSAGE TO VERIFY:\n\"\"\"\n{passage}\n\"\"\""
    )
    res = await llm_service._judge_call(
        _VERIFY_SYSTEM_PROMPT,
        user_prompt,
        base_url=base_url,
        api_key=api_key,
        model=model,
    )
    return {
        "verified": bool(res.get("verified", False)),
        "confidence": str(res.get("confidence", "medium")).lower(),
        "reason": str(res.get("reason", "")),
    }


async def main_async(args):
    disagreements_path = Path(args.disagreements)
    dataset_path = Path(args.dataset)
    output_path = Path(args.output or args.dataset)
    cache_path = Path(args.cache)
    log_path = Path(args.verified_log)

    if not disagreements_path.exists():
        print(f"Error: Disagreements file not found: {disagreements_path}")
        sys.exit(1)

    if not dataset_path.exists():
        print(f"Error: Dataset file not found: {dataset_path}")
        sys.exit(1)

    # 1. Load dataset map
    dataset_map = load_dataset_map(dataset_path)
    print(f"Loaded {len(dataset_map)} questions from {dataset_path.name}")

    # 2. Load candidates from disagreements
    candidates = []
    seen = set()
    for line in disagreements_path.read_text(encoding="utf-8").splitlines():
        if not line.strip():
            continue
        d = json.loads(line)
        if d.get("kind") != "span_wrong_judge_answers":
            continue
        qid = d.get("qid")
        paper_id = d.get("paper_id")
        span = tuple(d.get("span") or [])
        dedup_key = (qid, paper_id, span)
        if dedup_key in seen:
            continue
        seen.add(dedup_key)
        candidates.append(d)

    print(f"Loaded {len(candidates)} raw disagreement candidate(s) across {len(set(c['qid'] for c in candidates))} questions.")

    if not candidates:
        print("Nothing to verify.")
        return

    # 3. Cluster overlapping candidate passages
    clusters = cluster_candidate_passages(candidates)
    reduction = (1.0 - len(clusters) / len(candidates)) * 100 if candidates else 0
    print(f"-> Clustered into {len(clusters)} distinct alternative passage(s) (reduced duplicate requests by {reduction:.1f}%).")

    # 4. Verify each distinct cluster with LLM
    cache = VerifyCache(cache_path)
    judge_info = llm_service.resolve_judge(base_url=args.judge_base_url, model=args.judge_model)
    model_name = judge_info["model"]

    sem = asyncio.Semaphore(args.concurrency)

    async def verify_one_cluster(cluster: PassageCluster):
        qid = cluster.qid
        q_data = dataset_map.get(qid, {})
        question = q_data.get("question") or cluster.member_chunks[0].get("question", "")
        gold_text = q_data.get("gold_text") or cluster.member_chunks[0].get("gold_text", "")
        passage = cluster.representative_text
        paper_id = cluster.paper_id
        span = (cluster.span_start, cluster.span_end)

        cache_key = _key(VERIFY_PROMPT_VERSION, model_name, question, paper_id, span, passage)
        cached = cache.get(cache_key)
        if cached is None:
            async with sem:
                try:
                    result = await verify_cluster(
                        question,
                        gold_text,
                        passage,
                        base_url=args.judge_base_url,
                        model=args.judge_model,
                    )
                    cache.put(cache_key, result)
                    cached = result
                except VisionQuotaExhausted as e:
                    print(f"  ! Quota exhausted: {e}")
                    raise
                except Exception as e:
                    print(f"  ! Error verifying {qid} on {paper_id}:{span}: {e}")
                    return None

        return {
            "cluster": cluster,
            "verification": cached,
        }

    tasks = [verify_one_cluster(c) for c in clusters]
    completed = await asyncio.gather(*tasks, return_exceptions=False)
    results = [r for r in completed if r is not None]

    # 5. Group verified passages
    accepted_same_paper: dict[str, list[tuple[int, int]]] = defaultdict(list)
    accepted_diff_paper: dict[str, list[dict]] = defaultdict(list)
    accepted_log = []

    for r in results:
        cluster = r["cluster"]
        verdict = r["verification"]
        qid = cluster.qid
        is_verified = verdict.get("verified", False)
        confidence = verdict.get("confidence", "low")

        if is_verified and confidence in ("high", "medium"):
            q_data = dataset_map.get(qid, {})
            orig_paper = q_data.get("paper_id") or qid.split(":")[0]
            cand_paper = cluster.paper_id
            span = [cluster.span_start, cluster.span_end]

            strategies_covered = []
            for m in cluster.member_chunks:
                for seen in m.get("seen_in") or []:
                    strategies_covered.append(f"{seen[0]}:{seen[1]}#rank{seen[2]}")

            item_log = {
                "qid": qid,
                "question": q_data.get("question") or cluster.member_chunks[0].get("question"),
                "cand_paper": cand_paper,
                "orig_paper": orig_paper,
                "span": span,
                "confidence": confidence,
                "reason": verdict.get("reason"),
                "covered_chunks": len(cluster.member_chunks),
                "covered_strategies": sorted(set(strategies_covered)),
                "text_snippet": cluster.representative_text[:250].replace("\n", " ") + "...",
            }
            accepted_log.append(item_log)

            if cand_paper == orig_paper:
                accepted_same_paper[qid].append((span[0], span[1]))
            else:
                accepted_diff_paper[qid].append({
                    "paper_id": cand_paper,
                    "span": span,
                    "reason": verdict.get("reason"),
                    "text": cluster.representative_text,
                })

    print("\n=== Verification Summary ===")
    print(f"Total distinct passages evaluated: {len(results)}")
    print(f"Accepted as valid alternatives: {len(accepted_log)}")
    print(f"  - Same-paper alternative passages: {sum(len(v) for v in accepted_same_paper.values())} across {len(accepted_same_paper)} questions")
    print(f"  - Cross-paper alternative passages: {sum(len(v) for v in accepted_diff_paper.values())} across {len(accepted_diff_paper)} questions")
    print(f"Rejected: {len(results) - len(accepted_log)}")

    # Write log of accepted alternatives
    if accepted_log:
        log_path.parent.mkdir(parents=True, exist_ok=True)
        with open(log_path, "w", encoding="utf-8") as f:
            for item in accepted_log:
                f.write(json.dumps(item, ensure_ascii=False) + "\n")
        print(f"Detailed verified log saved to: {log_path}")

    # 6. Apply updates to dataset
    if not accepted_log:
        print("No candidates passed verification. Dataset remains unchanged.")
        return

    if args.dry_run:
        print("\n[DRY RUN] The following updates would be made to the dataset:")
        all_affected_qids = sorted(set(list(accepted_same_paper.keys()) + list(accepted_diff_paper.keys())))
        for qid in all_affected_qids:
            rec = dataset_map[qid]
            orig_spans = rec.get("gold_spans") or [[rec.get("gold_start"), rec.get("gold_end")]]
            new_same = accepted_same_paper.get(qid, [])
            merged = _merge_spans([(s[0], s[1]) for s in orig_spans] + new_same) if new_same else orig_spans
            diffs = accepted_diff_paper.get(qid, [])
            print(f"\n* Question ID: {qid}")
            print(f"  Question: \"{rec.get('question')}\"")
            if new_same:
                print(f"  -> Merged gold_spans in {rec.get('paper_id')}: {orig_spans} => {merged}")
            if diffs:
                for d in diffs:
                    print(f"  -> Cross-paper alternative: {d['paper_id']} span {d['span']}")
                    print(f"     Reason: {d['reason']}")
        return

    # Update dataset in place with backup
    updated_count = 0
    raw_lines = dataset_path.read_text(encoding="utf-8").splitlines()
    new_lines = []

    if not args.no_backup:
        backup_path = dataset_path.with_suffix(".jsonl.bak")
        shutil.copyfile(dataset_path, backup_path)
        print(f"Original dataset backed up to: {backup_path}")

    for line in raw_lines:
        if not line.strip():
            continue
        rec = json.loads(line)
        qid = rec.get("id") or f"{rec.get('paper_id')}:{rec.get('gold_start')}-{rec.get('gold_end')}"

        changed = False
        if qid in accepted_same_paper:
            orig_spans = rec.get("gold_spans")
            if not orig_spans:
                s = rec.get("gold_start")
                e = rec.get("gold_end")
                orig_spans = [[int(s), int(e)]] if s is not None and e is not None else []
            merged = _merge_spans([(s[0], s[1]) for s in orig_spans] + accepted_same_paper[qid])
            rec["gold_spans"] = merged
            changed = True

        if qid in accepted_diff_paper:
            existing_alts = rec.get("alt_gold_answers") or []
            existing_signatures = {(a.get("paper_id"), tuple(a.get("span") or [])) for a in existing_alts}
            for new_alt in accepted_diff_paper[qid]:
                sig = (new_alt["paper_id"], tuple(new_alt["span"]))
                if sig not in existing_signatures:
                    existing_alts.append(new_alt)
                    existing_signatures.add(sig)
            rec["alt_gold_answers"] = existing_alts
            changed = True

        if changed:
            updated_count += 1

        new_lines.append(json.dumps(rec, ensure_ascii=False))

    output_path.write_text("\n".join(new_lines) + "\n", encoding="utf-8")
    print(f"\nSuccessfully updated {updated_count} question(s) in: {output_path}")


def main():
    parser = argparse.ArgumentParser(
        description="Verify retrieval disagreements and update ground truth dataset with valid alternatives."
    )
    parser.add_argument(
        "--disagreements",
        default="eval/disagreements_v2.jsonl" if Path("eval/disagreements_v2.jsonl").exists() else "eval/disagreements.jsonl",
        help="Path to disagreements jsonl file",
    )
    parser.add_argument(
        "--dataset",
        default="eval/ground_truth_dataset.jsonl",
        help="Path to ground truth dataset to update",
    )
    parser.add_argument(
        "--output",
        default=None,
        help="Output path for updated dataset (default: overwrites --dataset with backup)",
    )
    parser.add_argument(
        "--cache",
        default="eval/.verify_cache.jsonl",
        help="Cache path for verification results",
    )
    parser.add_argument(
        "--verified-log",
        default="eval/verified_alternatives.jsonl",
        help="Path to save detailed log of verified alternative answers",
    )
    parser.add_argument(
        "--concurrency",
        type=int,
        default=5,
        help="Concurrent requests to LLM judge API",
    )
    parser.add_argument(
        "--judge-base-url",
        default=None,
        help="Override judge base URL",
    )
    parser.add_argument(
        "--judge-model",
        default=None,
        help="Override judge model name",
    )
    parser.add_argument(
        "--dry-run",
        action="store_true",
        help="Run verification and show proposed updates without writing to dataset",
    )
    parser.add_argument(
        "--no-backup",
        action="store_true",
        help="Disable creating .bak backup of original dataset",
    )

    args = parser.parse_args()
    asyncio.run(main_async(args))


if __name__ == "__main__":
    main()
