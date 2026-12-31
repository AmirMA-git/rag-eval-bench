# rag-eval-bench

<p align="left">
  <a href="https://github.com/AmirMA-git/rag-eval-bench/actions"><img src="https://img.shields.io/github/actions/workflow/status/AmirMA-git/rag-eval-bench/ci.yml?style=flat-square&label=CI" alt="CI" /></a>
  <img src="https://img.shields.io/badge/Python-3.9%2B-161314?style=flat-square&logo=python&logoColor=E0A3AB" alt="Python" />
  <img src="https://img.shields.io/badge/Category-AI_%26_RAG_Evaluation-4E8CC9?style=flat-square" alt="RAG Evaluation" />
  <img src="https://img.shields.io/badge/Metrics-Precision%40K_%7C_MRR_%7C_NDCG-2FA37C?style=flat-square" alt="Metrics" />
  <a href="LICENSE"><img src="https://img.shields.io/badge/License-MIT-B66D77?style=flat-square" alt="MIT License" /></a>
</p>

Offline, stdlib-only RAG retrieval and groundedness benchmark computing Okapi BM25 ranking, Precision@K, Recall@K, MRR, NDCG@K, and lexical faithfulness for CI regression gating.

---

## Background

Changing chunk sizes, tokenization, or retrieval heuristics without a repeatable offline benchmark lets ranking regressions slip straight into production. `rag-eval-bench` runs locally with no external API keys or heavy ML dependencies and fails CI (`exit 2`) if Mean Reciprocal Rank drops below `--min-mrr`.

## Metrics

| Metric | Definition |
| :--- | :--- |
| `Precision@K` / `Recall@K` | Share of top-K retrieved chunks that are relevant, and share of all relevant chunks recovered. |
| `MRR` | Inverse rank of the first relevant document in the returned list. |
| `NDCG@K` | Discounted cumulative gain normalized against the ideal top-K ranking. |
| `Groundedness` | Token overlap ratio between generated answer terms and retrieved context passages. |

## CLI Benchmark Preview

<p align="center">
  <img src="docs/cli-preview.svg" alt="RAG Eval Bench CLI Output" width="100%" />
</p>

## Quick Start

```bash
git clone https://github.com/AmirMA-git/rag-eval-bench.git
cd rag-eval-bench

# Run benchmark against sample dataset
python3 rag_eval.py --dataset samples/eval_dataset.json --k 3 --min-mrr 0.70

# Run unit tests
python3 -m unittest discover -s tests -v
```

PEP 621 packaging (`pip install .` exposing `rag-eval`) is included in `pyproject.toml`.

## License

MIT License. See [LICENSE](LICENSE). Maintained by [Amir M. Alimadadi](https://am-alimadadi.com).
