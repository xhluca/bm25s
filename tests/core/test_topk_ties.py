import unittest

import numpy as np

import bm25s
from bm25s.selection import JAX_IS_AVAILABLE, topk


def stable_topk(scores, k):
    """Reference: highest scores first, ties broken by ascending index."""
    order = sorted(range(len(scores)), key=lambda i: (-scores[i], i))[:k]
    return scores[order], np.array(order)


def tie_heavy_scores(seed, n):
    rng = np.random.default_rng(seed)
    # Few distinct values, so most entries are tied with many others.
    return (rng.integers(0, 4, n) * 0.5).astype(np.float32)


class TestTopKTies(unittest.TestCase):
    def check_backend(self, backend):
        for seed in range(20):
            for n in [1, 7, 100, 1000]:
                scores = tie_heavy_scores(seed, n)
                for k in sorted({min(k, n) for k in (1, 3, n // 2 or 1, n)}):
                    expected_scores, expected_indices = stable_topk(scores, k)
                    result_scores, result_indices = topk(
                        scores, k, backend=backend, sorted=True
                    )
                    np.testing.assert_array_equal(result_indices, expected_indices)
                    np.testing.assert_array_equal(result_scores, expected_scores)

    def test_numpy_breaks_ties_by_ascending_index(self):
        self.check_backend("numpy")

    @unittest.skipUnless(JAX_IS_AVAILABLE, "JAX is not available")
    def test_jax_breaks_ties_by_ascending_index(self):
        self.check_backend("jax")

    def test_numpy_unsorted_selects_lowest_tied_indices(self):
        for seed in range(20):
            scores = tie_heavy_scores(seed, 1000)
            _, expected_indices = stable_topk(scores, 10)
            _, result_indices = topk(scores, 10, backend="numpy", sorted=False)
            self.assertEqual(
                set(result_indices.tolist()), set(expected_indices.tolist())
            )

    def test_all_scores_tied(self):
        scores = np.ones(50, dtype=np.float32)
        _, result_indices = topk(scores, 5, backend="numpy", sorted=True)
        np.testing.assert_array_equal(result_indices, [0, 1, 2, 3, 4])

    def test_integer_and_boolean_scores(self):
        for scores in [
            np.array([np.iinfo(np.int64).min, 0, 0], dtype=np.int64),
            np.array([0, np.iinfo(np.uint64).max, 0], dtype=np.uint64),
            np.array([False, True, True]),
        ]:
            with self.subTest(dtype=scores.dtype):
                order = sorted(range(3), key=lambda i: (-int(scores[i]), i))
                result_scores, result_indices = topk(scores, 3, backend="numpy")
                np.testing.assert_array_equal(result_indices, order)
                np.testing.assert_array_equal(result_scores, scores[order])

    def test_ties_far_from_the_start(self):
        # The lowest tied indices are searched in chunks, so spread them over a large array
        scores = np.zeros(20_000, dtype=np.float32)
        scores[[700, 1500, 9000, 19_999]] = 1.0
        scores[12_000] = 2.0
        for k, expected in [(3, [12_000, 700, 1500]), (4, [12_000, 700, 1500, 9000])]:
            with self.subTest(k=k):
                _, result_indices = topk(scores, k, backend="numpy")
                np.testing.assert_array_equal(result_indices, expected)

    def test_list_of_scores(self):
        result_scores, result_indices = topk([1.0, 3.0, 2.0], 2, backend="numpy")
        np.testing.assert_array_equal(result_scores, [3.0, 2.0])
        np.testing.assert_array_equal(result_indices, [1, 2])


class TestRetrieveTies(unittest.TestCase):
    def setUp(self):
        # Every 5th document is the same text, so they all get exactly the same score.
        self.corpus = [
            ["cat", "black"] if i % 5 == 0 else [f"word{i}", "dog"] for i in range(1000)
        ]
        self.retriever = bm25s.BM25(backend="numpy")
        self.retriever.index(self.corpus, show_progress=False)

    def check_selection(self, backend_selection):
        results = self.retriever.retrieve(
            [["cat"]], k=5, backend_selection=backend_selection, show_progress=False
        )
        np.testing.assert_array_equal(results.documents[0], [0, 5, 10, 15, 20])

    def test_numpy_selection(self):
        self.check_selection("numpy")

    @unittest.skipUnless(JAX_IS_AVAILABLE, "JAX is not available")
    def test_jax_selection(self):
        self.check_selection("jax")


if __name__ == "__main__":
    unittest.main()
