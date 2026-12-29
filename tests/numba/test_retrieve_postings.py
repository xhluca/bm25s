import unittest
from unittest.mock import patch

import numpy as np

import bm25s
from bm25s.numba._postings import _compile_postings


class TestPostingsCache(unittest.TestCase):
    def test_kernel_runs_without_a_cache_locator(self):
        def identity(value):
            return value

        # A missing source path exercises Numba's no-locator error even as root.
        identity.__code__ = identity.__code__.replace(co_filename="<in-memory>")
        self.assertEqual(_compile_postings(identity)(42), 42)


class TestPostingsRetrieval(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.model = bm25s.BM25(backend="numba", auto_compile=False)
        docs = [["all", "even" if i % 2 == 0 else "odd"] for i in range(131_075)]
        for i in [0, 2, 8, 15, 2047, 2048, 2049, 4096, 16384, 25000, len(docs) - 1]:
            docs[i].append("rare")
        docs[-1].append("last")
        cls.model.index(docs, show_progress=False)
        cls.ones = np.ones(len(docs), dtype=np.float32)

    def check_rankings(self, queries):
        for ordered in (True, False):
            with self.subTest(sorted=ordered):
                options = dict(k=10, n_threads=1, sorted=ordered, show_progress=False)
                reference = self.model.retrieve(queries, weight_mask=self.ones, **options)
                with patch(
                    "bm25s.numba.retrieve_utils._retrieve_internal_jitted_serial",
                    side_effect=AssertionError("unexpected full scan"),
                ):
                    actual = self.model.retrieve(queries, **options)
                np.testing.assert_array_equal(actual.documents, reference.documents)
                np.testing.assert_array_equal(actual.scores, reference.scores)

    def test_sparse_keeps_zero_fill_and_ties(self):
        self.check_rankings([["rare"], [], ["last", "rare", "last"], ["missing"]])

    def test_one_dense_query_keeps_sparse_and_empty_rows(self):
        self.check_rankings([["last"], ["even"], ["rare"], [], ["odd", "last"]])

    def test_shared_and_rare_terms_keep_query_order(self):
        self.check_rankings(
            [
                ["even", "all", "rare", "odd", "all", "last"],
                ["all", "even", "odd", "even", "rare", "all"],
                ["odd", "all", "last", "all", "even", "odd"],
            ]
            * 3
        )
