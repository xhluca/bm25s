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
