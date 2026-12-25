import unittest
from tempfile import TemporaryDirectory

import bm25s


class TestSaveCorpusMismatch(unittest.TestCase):
    def test_index_only_save_warns_on_existing_corpus(self):
        with TemporaryDirectory() as path:
            old = bm25s.BM25()
            old.index([["alpha"], ["beta"]], show_progress=False)
            old.save(path, corpus=["alpha", "beta"], show_progress=False)

            new = bm25s.BM25()
            new.index([["beta"], ["alpha"]], show_progress=False)
            with self.assertLogs("bm25s", level="WARNING") as cm:
                new.save(path, show_progress=False)
            self.assertTrue(any("existing corpus file" in msg for msg in cm.output))

            loaded = bm25s.BM25.load(path, load_corpus=True, show_progress=False)
            # Corpus is preserved (warning only), so the old documents are returned
            hits = loaded.retrieve([["alpha"]], k=1, show_progress=False)
            # The old corpus has "beta" at index 1; new index scores "alpha" highest at its index 1
            # but documents come from preserved corpus
            self.assertEqual(hits.documents[0, 0]["text"], "beta")


if __name__ == "__main__":
    unittest.main()
