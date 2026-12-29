import os
import subprocess
import sys
import tempfile
import textwrap
import unittest
from unittest.mock import patch

import numpy as np

import bm25s
from bm25s.numba._postings import _compile_postings
from bm25s.numba.retrieve_utils import _retrieve_numba_functional


class TestPostingsCache(unittest.TestCase):
    def test_kernel_runs_without_a_cache_locator(self):
        def identity(value):
            return value

        # A missing source path exercises Numba's no-locator error even as root.
        identity.__code__ = identity.__code__.replace(co_filename="<in-memory>")
        self.assertEqual(_compile_postings(identity)(42), 42)

    def test_kernel_reuses_cache_across_processes(self):
        program = textwrap.dedent("""
            import numpy as np
            from bm25s.numba._postings import _sparse_batch

            scores, docs = _sparse_batch(
                np.array([0], np.int32), np.array([0, 1], np.int32), 1, True,
                np.array([2.5], np.float32), np.array([0, 1], np.int64),
                np.array([3], np.int32), 12,
            )
            np.testing.assert_array_equal(docs, [[3]])
            np.testing.assert_array_equal(scores, [[2.5]])
            print(sum(_sparse_batch.stats.cache_hits.values()))
        """)
        with tempfile.TemporaryDirectory() as cache:
            env = dict(os.environ, NUMBA_CACHE_DIR=cache, NUMBA_DISABLE_JIT="0")
            for expected_hits in (0, 1):
                output = subprocess.check_output(
                    [sys.executable, "-c", program], env=env, text=True, timeout=120
                )
                self.assertEqual(int(output.splitlines()[-1]), expected_hits)


class TestPostingGuards(unittest.TestCase):
    def setUp(self):
        self.index = dict(
            data=np.array([-1], dtype=np.float32),
            indptr=np.array([0, 1, 1], dtype=np.int64),
            indices=np.array([0], dtype=np.int32),
            num_docs=131_073,
        )

    def test_invalid_ids_are_rejected_before_posting_access(self):
        with patch("bm25s.numba._postings._sparse_batch") as kernel:
            for token in (-1, 2):
                with self.subTest(token=token), self.assertRaisesRegex(
                    ValueError, "outside the index"
                ):
                    _retrieve_numba_functional([[token]], self.index, k=1)
            kernel.assert_not_called()

    def test_untouched_documents_outrank_a_negative_score(self):
        docs, scores = _retrieve_numba_functional([[0]], self.index, k=2)
        # The only matching document scores -1. The next two tie at zero.
        np.testing.assert_array_equal(docs, [[2, 1]])
        np.testing.assert_array_equal(scores, [[0.0, 0.0]])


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
