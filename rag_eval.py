#!/usr/bin/env python3
"""Runnable CLI benchmark for rag-eval-bench (Okapi BM25 + Precision@K, Recall@K, MRR, NDCG, Groundedness)."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

from ragbench.metrics import BM25Index, evaluate_query


def main() -> int:
    parser = argparse.ArgumentParser(description="Local-first RAG retrieval & groundedness evaluation CLI.")
    parser.add_argument("--dataset", required=True, type=Path, help="JSON corpus + query evaluation fixture")
    parser.add_argument("--k", type=int, default=3, help="Top-K cutoff for Precision@K, Recall@K, NDCG@K")
    parser.add_argument("--min-mrr", type=float, default=0.70, help="CI gate minimum Mean Reciprocal Rank")
    args = parser.parse_args()

    payload = json.loads(args.dataset.read_text(encoding="utf-8"))
    index = BM25Index(payload["corpus"])
    queries = payload["queries"]

    print("============================================================================")
    print(f" RAG-EVAL-BENCH // DOCS={len(payload['corpus'])} | QUERIES={len(queries)} | TOP-K={args.k}")
    print("============================================================================")
    print(f" {'QUERY ID':<10} {'P@K':>7} {'R@K':>7} {'MRR':>7} {'NDCG':>7} {'GROUND':>8}  TOP RESULT")
    print("----------------------------------------------------------------------------")

    totals = {"p": 0.0, "r": 0.0, "mrr": 0.0, "ndcg": 0.0, "g": 0.0}
    for q in queries:
        ranked = index.query(q["query"], top_k=args.k)
        ranked_ids = [d for d, _ in ranked]
        retrieved_texts = [payload["corpus"][d] for d in ranked_ids]
        ev = evaluate_query(ranked_ids, set(q["relevant"]), q["answer"], retrieved_texts, k=args.k)
        totals["p"] += ev.precision_at_k
        totals["r"] += ev.recall_at_k
        totals["mrr"] += ev.mrr
        totals["ndcg"] += ev.ndcg_at_k
        totals["g"] += ev.groundedness
        print(
            f" {q['id']:<10} {ev.precision_at_k:>7.3f} {ev.recall_at_k:>7.3f} "
            f"{ev.mrr:>7.3f} {ev.ndcg_at_k:>7.3f} {ev.groundedness:>8.3f}  {ranked_ids[0]}"
        )

    n = max(len(queries), 1)
    avg_mrr = totals["mrr"] / n
    print("----------------------------------------------------------------------------")
    print(
        f" {'AVERAGE':<10} {totals['p']/n:>7.3f} {totals['r']/n:>7.3f} "
        f"{avg_mrr:>7.3f} {totals['ndcg']/n:>7.3f} {totals['g']/n:>8.3f}"
    )
    return 2 if avg_mrr < args.min_mrr else 0


if __name__ == "__main__":
    sys.exit(main())
