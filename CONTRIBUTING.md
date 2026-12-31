# Contributing to rag-eval-bench

1. Keep all ranking and retrieval metrics deterministic and dependency-free (`stdlib` only).
2. Include reproducible fixture cases in `tests/test_metrics.py` for any new ranking metric or tokenization improvement.
3. Verify `python3 -m unittest discover -s tests -v` and `python3 rag_eval.py --dataset samples/eval_dataset.json` before submitting a PR.
