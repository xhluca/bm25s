import unittest
import numpy as np

# Assuming JAX_IS_AVAILABLE is a global variable that we need to set for testing
JAX_IS_AVAILABLE = False  # Set to True if you want to test the JAX backend
try:
    import jax
    import jax.numpy as jnp
    JAX_IS_AVAILABLE = True
except ImportError:
    pass

from bm25s.numba.selection import topk


class TestTopKSingleQuery(unittest.TestCase):
    def setUp(self):
        np.random.seed(42)
        self.k = 5
        self.scores = np.random.uniform(-10, 10, 2000)
        self.expected_scores = np.sort(self.scores)[-self.k:][::-1]
        self.expected_indices = np.argsort(self.scores)[-self.k:][::-1]

    def test_integer_and_boolean_extrema(self):
        smallest = np.iinfo(np.int64).min
        largest = np.iinfo(np.uint64).max
        examples = [
            (np.array([smallest, 0, smallest], dtype=np.int64), [1, 0, 2]),
            (np.array([0, 0, largest], dtype=np.uint64), [2, 0, 1]),
            (np.array([False, True, False]), [1, 0, 2]),
        ]
        for scores, expected in examples:
            for k in (2, 3):
                with self.subTest(dtype=scores.dtype, k=k):
                    values, indices = topk(scores, k, backend="numba")
                    np.testing.assert_array_equal(indices, expected[:k])
                    np.testing.assert_array_equal(values, scores[expected[:k]])

    def check_results(self, result_scores, result_indices, sorted=True):
        if sorted:
            np.testing.assert_allclose(result_scores, self.expected_scores)
            np.testing.assert_array_equal(result_indices, self.expected_indices)
        else:
            self.assertEqual(len(result_scores), self.k)
            self.assertEqual(len(result_indices), self.k)
            self.assertTrue(np.all(np.isin(result_scores, self.expected_scores)))
            self.assertTrue(np.all(np.isin(result_indices, self.expected_indices)))

    def test_topk_numba_sorted(self):
        result_scores, result_indices = topk(self.scores, self.k, backend="numba", sorted=True)
        self.check_results(result_scores, result_indices, sorted=True)

    def test_topk_numba_unsorted(self):
        result_scores, result_indices = topk(self.scores, self.k, backend="numba", sorted=False)
        self.check_results(result_scores, result_indices, sorted=False)

    def test_ties_and_boundary_sizes(self):
        scores = np.array([0.0, 0.0, 1.0, 1.0, 0.0])
        for k in range(len(scores) + 1):
            with self.subTest(k=k):
                values, indices = topk(scores, k)
                expected = np.lexsort((np.arange(len(scores)), -scores))[:k]
                np.testing.assert_array_equal(indices, expected)
                np.testing.assert_array_equal(values, scores[expected])

    def test_nan_scores(self):
        scores = np.array([1.0, np.nan, 3.0, np.nan, 2.0])
        values, indices = topk(scores, 4)
        np.testing.assert_array_equal(indices, [2, 4, 0, 1])
        np.testing.assert_array_equal(values, scores[indices])

if __name__ == '__main__':
    unittest.main()
