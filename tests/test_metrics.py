import unittest
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from ragbench.metrics import BM25Index, evaluate_query  # noqa: E402


class TestRagBench(unittest.TestCase):
    def test_bm25_and_groundedness_metrics(self) -> None:
        corpus = {
            "doc-ics": "Modbus TCP uses port 502 and Siemens S7comm runs over ISO-on-TCP port 102.",
            "doc-ha": "Nginx blue green cutover uses atomic symlink swaps and health checks.",
            "doc-php": "HMAC SHA256 serial validation prevents counterfeit warranty labels.",
        }
        idx = BM25Index(corpus)
        ranked = [d for d, _ in idx.query("Siemens S7comm port 102 Modbus", top_k=3)]
        self.assertEqual(ranked[0], "doc-ics")

        summary = evaluate_query(
            ranked_doc_ids=ranked,
            relevant_ids={"doc-ics"},
            answer_text="Siemens S7comm operates on port 102 while Modbus runs on port 502.",
            retrieved_texts=[corpus[ranked[0]]],
            k=3,
        )
        self.assertEqual(summary.mrr, 1.0)
        self.assertEqual(summary.ndcg_at_k, 1.0)
        self.assertGreaterEqual(summary.groundedness, 0.70)


if __name__ == "__main__":
    unittest.main()
