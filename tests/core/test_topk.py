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

from bm25s.selection import topk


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
                    values, indices = topk(scores, k, backend="numpy")
                    np.testing.assert_array_equal(indices, expected[:k])
                    np.testing.assert_array_equal(values, scores[expected[:k]])

    def test_numpy_requires_one_dimensional_scores(self):
        for shape in ((), (2, 2), (2, 2, 2)):
            for ordered in (False, True):
                with self.subTest(shape=shape, ordered=ordered):
                    with self.assertRaisesRegex(ValueError, "^query_scores must be one-dimensional$"):
                        topk(np.zeros(shape), 1, backend="numpy", sorted=ordered)

    def test_rejects_non_integer_k_before_clamping(self):
        for k in (1.5, np.float64(2), np.inf):
            with self.subTest(k=k), self.assertRaises(TypeError):
                topk(np.array([1.0]), k, backend="numpy")
        _, indices = topk(np.array([1.0]), np.int64(1), backend="numpy")
        np.testing.assert_array_equal(indices, [0])

    def test_array_like_scores_without_jax(self):
        from unittest.mock import patch

        with patch("bm25s.selection.JAX_IS_AVAILABLE", False):
            for scores in ([1.0, 3.0, 2.0], (1.0, 3.0, 2.0)):
                values, indices = topk(scores, 2)
                np.testing.assert_array_equal(values, [3.0, 2.0])
                np.testing.assert_array_equal(indices, [1, 2])

    def check_results(self, result_scores, result_indices, sorted=True):
        if sorted:
            np.testing.assert_allclose(result_scores, self.expected_scores)
            np.testing.assert_array_equal(result_indices, self.expected_indices)
        else:
            self.assertEqual(len(result_scores), self.k)
            self.assertEqual(len(result_indices), self.k)
            self.assertTrue(np.all(np.isin(result_scores, self.expected_scores)))
            self.assertTrue(np.all(np.isin(result_indices, self.expected_indices)))

    def test_topk_numpy_sorted(self):
        result_scores, result_indices = topk(self.scores, self.k, backend="numpy", sorted=True)
        self.check_results(result_scores, result_indices, sorted=True)

    def test_topk_numpy_unsorted(self):
        result_scores, result_indices = topk(self.scores, self.k, backend="numpy", sorted=False)
        self.check_results(result_scores, result_indices, sorted=False)

    @unittest.skipUnless(JAX_IS_AVAILABLE, "JAX is not available")
    def test_topk_jax_sorted(self):
        result_scores, result_indices = topk(jnp.array(self.scores), self.k, backend="jax", sorted=True)
        self.check_results(result_scores, result_indices, sorted=True)

    @unittest.skipUnless(JAX_IS_AVAILABLE, "JAX is not available")
    def test_topk_jax_unsorted(self):
        result_scores, result_indices = topk(jnp.array(self.scores), self.k, backend="jax", sorted=False)
        self.check_results(result_scores, result_indices, sorted=True)

    def test_topk_auto_backend(self):
        result_scores, result_indices = topk(self.scores, self.k, backend="auto", sorted=True)
        self.check_results(result_scores, result_indices, sorted=True)
    
    def test_topk_tie_breaking_consistent(self):
        """Ties are broken by ascending document index, matching jax.lax.top_k."""
        scores = np.array([5.0, 3.0, 5.0, 4.0, 5.0, 2.0])
        k = 3
        expected_indices = np.array([0, 2, 4])
        expected_scores = np.array([5.0, 5.0, 5.0])

        for backend in ("numpy", "auto"):
            result_scores, result_indices = topk(scores, k, backend=backend, sorted=True)
            np.testing.assert_allclose(result_scores, expected_scores)
            np.testing.assert_array_equal(result_indices, expected_indices)

        if JAX_IS_AVAILABLE:
            result_scores, result_indices = topk(scores, k, backend="jax", sorted=True)
            np.testing.assert_allclose(result_scores, expected_scores)
            np.testing.assert_array_equal(result_indices, expected_indices)


if __name__ == '__main__':
    unittest.main()
