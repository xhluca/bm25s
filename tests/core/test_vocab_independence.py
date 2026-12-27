import unittest
import tempfile
import numpy as np

import bm25s
from bm25s.tokenization import Tokenizer

try:
    import numba  # noqa: F401
    NUMBA_AVAILABLE = True
except ImportError:
    NUMBA_AVAILABLE = False


class TestVocabIndependence(unittest.TestCase):
    def test_index_preserves_custom_vocabulary_lookups(self):
        class CaseInsensitiveDict(dict):
            def __contains__(self, key):
                return super().__contains__(key.lower())

            def __getitem__(self, key):
                return super().__getitem__(key.lower())

        for corpus_type in (tuple, bm25s.tokenization.Tokenized._make):
            with self.subTest(corpus_type=corpus_type):
                model = bm25s.BM25()
                corpus = corpus_type(([[0], [0]], CaseInsensitiveDict(quartz=0)))
                model.index(corpus, create_empty_token=False, show_progress=False)
                expected = model.get_scores(["quartz"])
                self.assertTrue(np.all(expected > 0))
                np.testing.assert_array_equal(model.get_scores(["QUARTZ"]), expected)

    def test_index_snapshots_ordered_dict_vocabulary(self):
        from collections import OrderedDict

        vocabulary = OrderedDict(quartz=0)
        model = bm25s.BM25()
        model.index(([[0], [0]], vocabulary), show_progress=False)
        vocabulary["feldspar"] = 0
        self.assertIsInstance(model.vocab_dict, OrderedDict)
        self.assertNotIn("feldspar", model.vocab_dict)

    def test_index_accepts_vocabulary_without_shallow_copy(self):
        class FrozenVocabulary(dict):
            def __copy__(self):
                raise TypeError("copy is unsupported")

        model = bm25s.BM25()
        model.index(([[0], [0]], FrozenVocabulary(quartz=0)), create_empty_token=False, show_progress=False)
        self.assertTrue(np.all(model.get_scores(["quartz"]) > 0))

    def test_index_snapshots_plain_tuple_vocabulary(self):
        vocabulary = {"quartz": 0}
        model = bm25s.BM25()
        model.index(([[0], [0]], vocabulary), show_progress=False)
        vocabulary["feldspar"] = 0
        self.assertNotIn("feldspar", model.vocab_dict)
        np.testing.assert_array_equal(model.get_scores(["feldspar"]), [0, 0])

    def test_unused_sparse_vocab_id_does_not_expand_score_arrays(self):
        for method in ("lucene", "bm25l"):
            with self.subTest(method=method):
                model = bm25s.BM25(method=method, backend="numpy", csc_backend="numpy")
                model.index(([[0], [0]], {"known": 0, "unused": 1000}), show_progress=False)

                self.assertEqual(len(model.scores["indptr"]), 3)
                if method == "bm25l":
                    self.assertEqual(len(model.nonoccurrence_array), 2)
                self.assertEqual(model.get_scores_from_ids([0]).shape, (2,))
                with self.assertRaises(ValueError):
                    model.get_scores_from_ids([2])

    def test_empty_column_with_nonoccurrence_scores(self):
        backends = ["numpy"]
        if NUMBA_AVAILABLE:
            backends.append("numba")
        for method in ("bm25l", "bm25+"):
            for backend in backends:
                with self.subTest(method=method, backend=backend):
                    t = Tokenizer(stopwords=[])
                    opts = dict(allow_empty=False, show_progress=False)
                    corpus = t.tokenize(["quartz", "feldspar"], return_as="tuple", **opts)
                    model = bm25s.BM25(method=method, backend=backend, csc_backend="numpy")
                    model.index(corpus, show_progress=False)
                    t.tokenize(["cinnabar"], update_vocab=True, **opts)
                    mixed = t.tokenize(["quartz cinnabar"], update_vocab=False, return_as="ids", **opts)
                    known = t.tokenize(["quartz"], update_vocab=False, return_as="ids", **opts)
                    with tempfile.TemporaryDirectory() as directory:
                        model.save(directory)
                        loaded = bm25s.BM25.load(directory, backend=backend)
                        for index in (model, loaded):
                            actual = index.retrieve(mixed, k=1, show_progress=False)
                            expected = index.retrieve(known, k=1, show_progress=False)
                            np.testing.assert_array_equal(actual.documents, expected.documents)
                            np.testing.assert_allclose(actual.scores, expected.scores)

    def test_index_vocab_is_independent_of_tokenizer_updates(self):
        """Indexing from a tokenizer result must not share the mutable vocab dict.

        Updating the tokenizer vocabulary after indexing must not change the
        finished BM25 index or cause get_scores to raise on new tokens.
        """
        t = Tokenizer(stopwords=[])
        corpus = t.tokenize(
            ["quartz", "feldspar"], return_as="tuple", show_progress=False
        )
        model = bm25s.BM25()
        model.index(corpus, show_progress=False)

        before = model.get_scores(["cinnabar"]).tolist()
        t.tokenize(["cinnabar"], update_vocab=True, show_progress=False)
        after = model.get_scores(["cinnabar"]).tolist()

        self.assertEqual(before, [0.0, 0.0])
        self.assertEqual(after, [0.0, 0.0])
        self.assertNotIn("cinnabar", model.vocab_dict)


    def test_allow_empty_false_id_query_does_not_raise_after_tokenizer_update(self):
        """With allow_empty=False, a post-index tokenizer update must not make
        a mixed known+unknown ID query raise, and must score only the known token.
        """
        t = Tokenizer(stopwords=[])
        opts = dict(allow_empty=False, show_progress=False)
        corpus = t.tokenize(["quartz", "feldspar"], return_as="tuple", **opts)
        model = bm25s.BM25(backend="numpy", csc_backend="numpy")
        model.index(corpus, show_progress=False)

        t.tokenize(["cinnabar"], update_vocab=True, **opts)
        q = t.tokenize(["quartz cinnabar"], update_vocab=False, return_as="ids", **opts)

        # Should not raise, and score equivalent to quartz alone
        res = model.retrieve(q, k=1, show_progress=False)
        self.assertEqual(res.documents[0, 0], 0)
        quartz_only = model.retrieve(
            t.tokenize(["quartz"], update_vocab=False, return_as="ids", **opts),
            k=1,
            show_progress=False,
        )
        self.assertAlmostEqual(float(res.scores[0, 0]), float(quartz_only.scores[0, 0]))
