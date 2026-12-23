import unittest
from tempfile import TemporaryDirectory

import bm25s


class TestSaveCorpusMismatch(unittest.TestCase):
    def test_index_only_save_does_not_reuse_previous_corpus(self):
        with TemporaryDirectory() as path:
            old = bm25s.BM25()
            old.index([["alpha"], ["beta"]], show_progress=False)
            old.save(path, corpus=["alpha", "beta"], show_progress=False)

            new = bm25s.BM25()
            new.index([["beta"], ["alpha"]], show_progress=False)
            new.save(path, show_progress=False)

            loaded = bm25s.BM25.load(path, load_corpus=True, show_progress=False)
            self.assertIsNone(loaded.corpus)

            # Scores should still be available and match the new index
            hits = loaded.retrieve([["alpha"]], k=1, show_progress=False)
            # Without corpus, documents are returned as indices
            self.assertEqual(hits.documents[0, 0], 1)


if __name__ == "__main__":
    unittest.main()
