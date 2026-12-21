import tempfile
import unittest

import numpy as np

import bm25s


class TestSparseTokenIds(unittest.TestCase):
    def test_external_ids_match_dense_scores(self):
        for method in ("lucene", "bm25+"):
            with self.subTest(method=method), tempfile.TemporaryDirectory() as path:
                dense = bm25s.BM25(method=method)
                dense.index([[0, 1], [1], [2, 2]], show_progress=False)
                expected = dense.get_scores([2, 2, 0])

                index = bm25s.BM25(method=method)
                docs = [[10, 42], [42], [1000000, 1000000]]
                index.index(docs, show_progress=False)
                self.assertEqual(len(index.scores["indptr"]), 5)
                self.assertEqual(docs[0], [10, 42])
                index.save(path)
                with self.assertRaisesRegex(ValueError, "load_vocab"):
                    bm25s.BM25.load(path, load_vocab=False)
                backends = ["numpy"]
                if bm25s.NUMBA_AVAILABLE:
                    backends.append("numba")
                query = [1000000, 1000000, 10]
                for model in (index, bm25s.BM25.load(path, mmap=True)):
                    np.testing.assert_allclose(model.get_scores_from_ids(query), expected)
                    for backend in backends:
                        model.backend = backend
                        hits = model.retrieve([query + [1], [99]], k=3, show_progress=False)
                        np.testing.assert_allclose(hits.scores[0], expected[hits.documents[0]])
                        np.testing.assert_array_equal(hits.scores[1], 0)
                del model  # Release the memory map before Windows removes the directory.

    def test_negative_ids(self):
        with self.assertRaisesRegex(ValueError, "non-negative"):
            bm25s.BM25().index([[-1], [42]], show_progress=False)

    def test_reindex_without_empty_token(self):
        index = bm25s.BM25()
        index.index([[0], [42]], create_empty_token=False, show_progress=False)
        self.assertGreater(index.get_scores([42])[1], 0)
        with self.assertRaises(ValueError):
            index.get_scores([1])
        index.index([[0], [1]], show_progress=False)
        self.assertGreater(index.get_scores([1])[1], 0)
