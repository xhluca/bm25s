import unittest
import numpy as np
import bm25s
from bm25s.tokenization import Tokenizer


class TestIDBasedIndexQueries(unittest.TestCase):
    def setUp(self):
        self.docs = [
            "a cat is a feline and likes to purr",
            "a dog is the human's best friend and loves to play",
            "a bird is a beautiful animal that can fly",
        ]
        self.tok = Tokenizer(stopwords="en")
        self.retriever = bm25s.BM25()
        # Index from token IDs (default return_as="ids")
        self.retriever.index(
            self.tok.tokenize(self.docs, show_progress=False),
            show_progress=False,
        )
        self.query_ids = self.tok.tokenize(
            ["does the cat purr"], update_vocab=False, show_progress=False
        )

    def test_id_query_works(self):
        res = self.retriever.retrieve(self.query_ids, k=3, show_progress=False)
        self.assertGreater(res.scores[0][0], 0.0)

    def test_tokenized_query_works(self):
        tokenized = self.tok.to_tokenized_tuple(self.query_ids)
        res = self.retriever.retrieve(tokenized, k=3, show_progress=False)
        self.assertGreater(res.scores[0][0], 0.0)
        # Should match the ID query scores
        id_res = self.retriever.retrieve(self.query_ids, k=3, show_progress=False)
        np.testing.assert_allclose(res.scores, id_res.scores, atol=1e-6)

    def test_tuple_query_works(self):
        tup = (self.query_ids, self.tok.get_vocab_dict())
        res = self.retriever.retrieve(tup, k=3, show_progress=False)
        self.assertGreater(res.scores[0][0], 0.0)

    def test_string_query_raises(self):
        strings = self.tok.decode(self.query_ids)
        with self.assertRaises(ValueError) as cm:
            self.retriever.retrieve(strings, k=3, show_progress=False)
        self.assertIn("token IDs", str(cm.exception))


if __name__ == "__main__":
    unittest.main()
