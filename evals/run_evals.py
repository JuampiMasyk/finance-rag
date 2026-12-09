"""Scores the pipeline against the golden set and fails if quality drops below the thresholds.

Retrieval: hit@1, hit@3 and MRR for each retrieval mode (is the expected section found, and how high).
Answers:   share of answerable questions whose answer contains every expected value.
Refusals:  share of unanswerable questions refused, and answerable questions refused by mistake.
Citations: share of answers whose first citation is the expected section.
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "src"))

from finance_rag.embeddings import HashingEmbedder  # noqa: E402
from finance_rag.generator import ExtractiveGenerator  # noqa: E402
from finance_rag.pipeline import Pipeline  # noqa: E402
from finance_rag.retriever import MODES  # noqa: E402

THRESHOLDS = {"hit@3": 0.90, "answer_match": 0.80, "refusal": 0.90, "false_refusal": 0.10, "citation": 0.85}


def retrieval_metrics(pipeline: Pipeline, golden: list[dict], mode: str) -> dict[str, float]:
    hit1 = hit3 = rr = 0.0
    answerable = [g for g in golden if g["answerable"]]
    for g in answerable:
        if mode == "hybrid+rerank":
            hits, _ = pipeline.retrieve(g["question"], k=5)
        else:
            hits = pipeline.retriever.search(g["question"], k=5, mode=mode)
        ranks = [h.rank for h in hits if h.chunk.doc_id == g["doc_id"] and h.chunk.section == g["section"]]
        if ranks:
            hit1 += ranks[0] == 1
            hit3 += ranks[0] <= 3
            rr += 1 / ranks[0]
    n = len(answerable)
    return {"hit@1": hit1 / n, "hit@3": hit3 / n, "mrr": rr / n}


def answer_metrics(pipeline: Pipeline, golden: list[dict]) -> tuple[dict[str, float], list[dict]]:
    match = cited = false_refusal = refused = 0
    failures = []
    answerable = [g for g in golden if g["answerable"]]
    unanswerable = [g for g in golden if not g["answerable"]]
    for g in answerable:
        r = pipeline.ask(g["question"])
        ok = r.grounded and all(e.lower() in r.answer.lower() for e in g["expected"])
        match += ok
        false_refusal += not r.grounded
        cited += bool(r.citations) and r.citations[0].section == g["section"]
        if not ok:
            failures.append({"question": g["question"], "expected": g["expected"], "got": r.answer})
    for g in unanswerable:
        r = pipeline.ask(g["question"])
        refused += not r.grounded
        if r.grounded:
            failures.append({"question": g["question"], "expected": "refusal", "got": r.answer})
    return {
        "answer_match": match / len(answerable),
        "citation": cited / len(answerable),
        "false_refusal": false_refusal / len(answerable),
        "refusal": refused / len(unanswerable),
    }, failures


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--golden", type=Path, default=ROOT / "evals" / "golden.json")
    parser.add_argument("--corpus", type=Path, default=ROOT / "data" / "corpus")
    parser.add_argument("--index", type=Path, default=ROOT / "data" / "index.db")
    parser.add_argument("--verbose", action="store_true", help="list every failed question")
    args = parser.parse_args()

    golden = json.loads(args.golden.read_text(encoding="utf-8"))
    pipeline = Pipeline.from_paths(args.corpus, args.index, HashingEmbedder(), ExtractiveGenerator())

    print(
        f"Golden set: {sum(g['answerable'] for g in golden)} answerable, "
        f"{sum(not g['answerable'] for g in golden)} unanswerable\n"
    )
    print(f"{'retrieval':<15}{'hit@1':>8}{'hit@3':>8}{'mrr':>8}")
    by_mode = {}
    for mode in (*MODES, "hybrid+rerank"):
        by_mode[mode] = m = retrieval_metrics(pipeline, golden, mode)
        print(f"{mode:<15}{m['hit@1']:>8.2f}{m['hit@3']:>8.2f}{m['mrr']:>8.2f}")

    answers, failures = answer_metrics(pipeline, golden)
    print("\nanswers (hybrid retrieval with rerank, extractive generator)")
    for key, value in answers.items():
        print(f"  {key:<14}{value:.2f}")
    if args.verbose:
        for f in failures:
            print(f"  FAIL {f['question']}\n       expected {f['expected']}\n       got      {f['got']}")

    scores = {"hit@3": by_mode["hybrid+rerank"]["hit@3"], **answers}
    failed = [k for k, t in THRESHOLDS.items() if (scores[k] > t if k == "false_refusal" else scores[k] < t)]
    print("\n" + ("FAILED thresholds: " + ", ".join(failed) if failed else "All thresholds passed."))
    return 1 if failed else 0


if __name__ == "__main__":
    sys.exit(main())
