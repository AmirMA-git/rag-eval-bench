# rag-eval-bench

<p align="left">
  <a href="https://github.com/AmirMA-git/rag-eval-bench/actions"><img src="https://img.shields.io/github/actions/workflow/status/AmirMA-git/rag-eval-bench/ci.yml?style=flat-square&label=CI" alt="CI" /></a>
  <img src="https://img.shields.io/badge/Python-3.9%2B-161314?style=flat-square&logo=python&logoColor=E0A3AB" alt="Python" />
  <img src="https://img.shields.io/badge/Category-AI_%26_RAG_Evaluation-4E8CC9?style=flat-square" alt="RAG Evaluation" />
  <img src="https://img.shields.io/badge/Metrics-Precision%40K_%7C_MRR_%7C_NDCG-2FA37C?style=flat-square" alt="Metrics" />
  <a href="LICENSE"><img src="https://img.shields.io/badge/License-MIT-B66D77?style=flat-square" alt="MIT License" /></a>
</p>

**Local-first, zero-dependency RAG retrieval and groundedness evaluation suite implementing Okapi BM25 ranking, Precision@K, Recall@K, MRR, NDCG@K, and answer faithfulness scoring for CI regression testing.**

---

## Overview & Motivation

Iterating on chunk sizes, embeddings, and retrieval heuristics without deterministic offline benchmarks makes RAG quality regressions invisible until production. `rag-eval-bench` runs completely locally with zero external API keys or ML framework bloat, enabling fast CI checks on every retrieval pipeline change.

## Metrics Computed

| Metric | Definition |
| :--- | :--- |
| **Precision@K / Recall@K** | Fraction of top-K retrieved chunks that are relevant and fraction of all relevant chunks recovered. |
| **MRR (Mean Reciprocal Rank)** | Inverse rank of the first relevant retrieved document. |
| **NDCG@K** | Normalized Discounted Cumulative Gain rewarding relevant documents ranked higher in the context window. |
| **Groundedness Score** | Lexical faithfulness ratio measuring how well generated answer claims overlap retrieved evidence. |

## CLI Benchmark Preview

<p align="center">
  <img src="docs/cli-preview.svg" alt="RAG Eval Bench CLI Output" width="100%" />
</p>

## Quick Start

```bash
git clone https://github.com/AmirMA-git/rag-eval-bench.git
cd rag-eval-bench

# Run local BM25 + groundedness benchmark on sample dataset
python3 rag_eval.py --dataset samples/eval_dataset.json --k 3

# Run unit tests
python3 -m unittest discover -s tests -v
```

## License

Released under the [MIT License](LICENSE). Maintained by [Amir M. Alimadadi](https://am-alimadadi.com).
