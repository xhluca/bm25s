import unittest

import numpy as np

import bm25s
from bm25s.numba.selection import topk


def stable_topk(scores, k):
    """Reference: highest scores first, ties broken by ascending index."""
    order = sorted(range(len(scores)), key=lambda i: (-scores[i], i))[:k]
    return scores[order], np.array(order)


class TestTopKTiesNumba(unittest.TestCase):
    def test_numba_breaks_ties_by_ascending_index(self):
        for seed in range(20):
            rng = np.random.default_rng(seed)
            for n in [1, 7, 100, 1000]:
                # Few distinct values, so most entries are tied with many others.
                scores = (rng.integers(0, 4, n) * 0.5).astype(np.float32)
                for k in sorted({min(k, n) for k in (1, 3, n // 2 or 1, n)}):
                    expected_scores, expected_indices = stable_topk(scores, k)
                    result_scores, result_indices = topk(
                        scores, k, backend="numba", sorted=True
                    )
                    np.testing.assert_array_equal(result_indices, expected_indices)
                    np.testing.assert_array_equal(result_scores, expected_scores)

    def test_higher_score_evicts_the_highest_tied_index(self):
        # The heap is full of ties when a higher score arrives: it must evict index 1, not index 0.
        scores = np.array([1.0, 1.0, 2.0], dtype=np.float32)
        _, result_indices = topk(scores, 2, backend="numba", sorted=True)
        np.testing.assert_array_equal(result_indices, [2, 0])

    def test_integer_and_boolean_scores(self):
        for scores in [
            np.array([np.iinfo(np.int64).min, 0, 0], dtype=np.int64),
            np.array([0, np.iinfo(np.uint64).max, 0], dtype=np.uint64),
            np.array([False, True, True]),
        ]:
            with self.subTest(dtype=scores.dtype):
                order = sorted(range(3), key=lambda i: (-int(scores[i]), i))
                result_scores, result_indices = topk(scores, 3)
                np.testing.assert_array_equal(result_indices, order)
                np.testing.assert_array_equal(result_scores, scores[order])


class TestRetrieveTiesNumba(unittest.TestCase):
    def test_retrieve_breaks_ties_by_ascending_index(self):
        # Every 5th document is the same text, so they all get exactly the same score.
        corpus = [
            ["cat", "black"] if i % 5 == 0 else [f"word{i}", "dog"] for i in range(1000)
        ]
        retriever = bm25s.BM25(backend="numba")
        retriever.index(corpus, show_progress=False)
        for n_threads in [1, 2]:
            results = retriever.retrieve(
                [["cat"], ["cat"]], k=5, show_progress=False, n_threads=n_threads
            )
            np.testing.assert_array_equal(results.documents, [[0, 5, 10, 15, 20]] * 2)


if __name__ == "__main__":
    unittest.main()
