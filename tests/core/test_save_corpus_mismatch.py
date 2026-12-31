import unittest
from unittest.mock import patch
from pathlib import Path
from tempfile import TemporaryDirectory

import bm25s


class TestSaveCorpusMismatch(unittest.TestCase):
    def test_index_only_save_accepts_unused_corpus_names(self):
        model = bm25s.BM25()
        model.index([["alpha"]], show_progress=False)
        for corpus_name in (123, b"corpus.jsonl", "x" * 5000):
            with self.subTest(corpus_name_type=type(corpus_name)), TemporaryDirectory() as path:
                model.save(path, corpus_name=corpus_name, show_progress=False)
                loaded = bm25s.BM25.load(path, show_progress=False)
                self.assertIsNone(loaded.corpus)

    def test_index_only_save_ignores_non_regular_corpus_path(self):
        model = bm25s.BM25()
        model.index([["alpha"]], show_progress=False)
        with TemporaryDirectory() as path:
            (Path(path) / "corpus.jsonl").mkdir()
            with patch("bm25s.logger.warning") as warn:
                model.save(path, show_progress=False)
                model.save(path, corpus_name=None, show_progress=False)
            warn.assert_not_called()
            self.assertTrue((Path(path) / "corpus.jsonl").is_dir())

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

            with patch("bm25s.logger.warning") as warn:
                new.save(path, corpus_name=None, show_progress=False)
            warn.assert_not_called()
            default_loaded = bm25s.BM25.load(path, show_progress=False)
            self.assertIsNone(default_loaded.corpus)
            loaded = bm25s.BM25.load(path, load_corpus=True, show_progress=False)
            # Corpus is preserved (warning only), so the old documents are returned
            hits = loaded.retrieve([["alpha"]], k=1, show_progress=False)
            # The old corpus has "beta" at index 1; new index scores "alpha" highest at its index 1
            # but documents come from preserved corpus
            self.assertEqual(hits.documents[0, 0]["text"], "beta")


if __name__ == "__main__":
    unittest.main()
