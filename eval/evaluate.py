"""
Retrieval quality evaluation.

Give it a JSON file of {"question": ..., "expected_source": "<filename>"}
test cases, and it reports Hit Rate@k and Mean Reciprocal Rank -- i.e. how
often (and how highly) the retriever surfaces a chunk from the right
document for each question. This measures *retrieval* quality specifically,
not final answer correctness (grading generated answers reliably needs an
LLM judge, which costs real API calls -- this stays fast, free, and
deterministic, and is the thing worth watching as you tune chunk size,
retriever_k, or the reranker).

Usage:
    python -m eval.evaluate eval/qa_set.example.json
    python -m eval.evaluate eval/qa_set.json --k 4
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

from src.config import settings
from src.retrieval import HybridRetriever, load_bm25_corpus
from langchain_community.vectorstores import FAISS
from langchain_huggingface import HuggingFaceEmbeddings


def load_cases(path: Path) -> list[dict]:
    return json.loads(path.read_text())


def evaluate(cases: list[dict], k: int) -> dict:
    embeddings = HuggingFaceEmbeddings(model_name=settings.embedding_model)
    vectorstore = FAISS.load_local(str(settings.index_dir), embeddings, allow_dangerous_deserialization=True)
    chunks = load_bm25_corpus(settings.index_dir)
    retriever = HybridRetriever(vectorstore, chunks, k=k)

    hits = 0
    reciprocal_ranks = []
    rows = []

    for case in cases:
        question, expected = case["question"], case["expected_source"]
        docs = retriever.retrieve(question)
        retrieved_sources = [Path(d.metadata.get("source", "")).name for d in docs]

        hit = expected in retrieved_sources
        rank = retrieved_sources.index(expected) + 1 if hit else None
        hits += int(hit)
        reciprocal_ranks.append(1 / rank if rank else 0.0)
        rows.append({"question": question, "expected": expected, "hit": hit, "rank": rank})

    n = len(cases)
    return {
        "n": n,
        "hit_rate_at_k": hits / n if n else 0.0,
        "mrr": sum(reciprocal_ranks) / n if n else 0.0,
        "rows": rows,
    }


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("qa_file", type=Path)
    parser.add_argument("--k", type=int, default=settings.retriever_k)
    args = parser.parse_args()

    if not args.qa_file.exists():
        print(f"File not found: {args.qa_file}", file=sys.stderr)
        sys.exit(1)

    cases = load_cases(args.qa_file)
    if not cases:
        print("No test cases in file.", file=sys.stderr)
        sys.exit(1)

    report = evaluate(cases, args.k)

    print(f"\nRetrieval Quality Report (k={args.k}, n={report['n']})")
    print("=" * 50)
    print(f"Hit Rate@{args.k}: {report['hit_rate_at_k']:.1%}")
    print(f"MRR:              {report['mrr']:.3f}")
    print("-" * 50)
    for row in report["rows"]:
        status = f"hit (rank {row['rank']})" if row["hit"] else "MISS"
        print(f"[{status:>14}] {row['question'][:60]}")
    print()


if __name__ == "__main__":
    main()
