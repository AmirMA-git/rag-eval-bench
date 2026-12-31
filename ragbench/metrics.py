"""Local-first BM25 RAG retrieval & citation groundedness benchmark engine."""

from __future__ import annotations

from collections import Counter
from dataclasses import dataclass
import math
import re
from typing import Dict, List, Sequence, Set, Tuple

TOKEN_RE = re.compile(r"[a-z0-9]+")


def tokenize(text: str) -> List[str]:
    return TOKEN_RE.findall(text.lower())


class BM25Index:
    """Okapi BM25 retriever (k1=1.5, b=0.75) implemented in pure Python."""

    def __init__(self, docs: Dict[str, str], k1: float = 1.5, b: float = 0.75) -> None:
        self.docs = docs
        self.k1 = k1
        self.b = b
        self.doc_tokens: Dict[str, List[str]] = {doc_id: tokenize(txt) for doc_id, txt in docs.items()}
        self.doc_tf: Dict[str, Counter[str]] = {d: Counter(toks) for d, toks in self.doc_tokens.items()}
        self.doc_len: Dict[str, int] = {d: len(toks) for d, toks in self.doc_tokens.items()}
        self.avgdl: float = (sum(self.doc_len.values()) / len(self.doc_len)) if self.doc_len else 0.0

        df: Counter[str] = Counter()
        for tf in self.doc_tf.values():
            for term in tf:
                df[term] += 1
        n_docs = len(self.docs)
        self.idf: Dict[str, float] = {
            term: math.log(1.0 + (n_docs - freq + 0.5) / (freq + 0.5))
            for term, freq in df.items()
        }

    def query(self, text: str, top_k: int = 5) -> List[Tuple[str, float]]:
        q_tokens = tokenize(text)
        scores: List[Tuple[str, float]] = []
        for doc_id, tf in self.doc_tf.items():
            dl = self.doc_len[doc_id]
            score = 0.0
            for term in q_tokens:
                if term not in tf:
                    continue
                f = tf[term]
                denom = f + self.k1 * (1.0 - self.b + self.b * (dl / max(self.avgdl, 1e-9)))
                score += self.idf.get(term, 0.0) * (f * (self.k1 + 1.0)) / denom
            scores.append((doc_id, round(score, 6)))
        scores.sort(key=lambda pair: pair[1], reverse=True)
        return scores[:top_k]


@dataclass
class EvalSummary:
    precision_at_k: float
    recall_at_k: float
    mrr: float
    ndcg_at_k: float
    groundedness: float


def evaluate_query(
    ranked_doc_ids: Sequence[str],
    relevant_ids: Set[str],
    answer_text: str,
    retrieved_texts: Sequence[str],
    k: int = 3,
) -> EvalSummary:
    top_k = list(ranked_doc_ids[:k])
    hits = [1 if d in relevant_ids else 0 for d in top_k]
    precision = sum(hits) / max(len(top_k), 1)
    recall = sum(hits) / max(len(relevant_ids), 1)

    rr = 0.0
    for idx, doc_id in enumerate(ranked_doc_ids, start=1):
        if doc_id in relevant_ids:
            rr = 1.0 / idx
            break

    dcg = sum(h / math.log2(idx + 1) for idx, h in enumerate(hits, start=1))
    ideal_hits = [1] * min(len(relevant_ids), k)
    idcg = sum(h / math.log2(idx + 1) for idx, h in enumerate(ideal_hits, start=1))
    ndcg = (dcg / idcg) if idcg > 0 else 0.0

    ans_tokens = {t for t in tokenize(answer_text) if len(t) > 3}
    ctx_tokens: Set[str] = set()
    for txt in retrieved_texts:
        ctx_tokens.update(t for t in tokenize(txt) if len(t) > 3)
    grounded = (len(ans_tokens & ctx_tokens) / len(ans_tokens)) if ans_tokens else 1.0

    return EvalSummary(
        precision_at_k=round(precision, 4),
        recall_at_k=round(recall, 4),
        mrr=round(rr, 4),
        ndcg_at_k=round(ndcg, 4),
        groundedness=round(grounded, 4),
    )
