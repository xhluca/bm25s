import unittest

import bm25s
from bm25s.tokenization import Tokenizer


class TestVocabIndependence(unittest.TestCase):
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
