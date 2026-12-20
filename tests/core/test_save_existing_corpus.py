import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import bm25s


class TestSaveExistingCorpus(unittest.TestCase):
    def setUp(self):
        directory = tempfile.TemporaryDirectory()
        self.addCleanup(directory.cleanup)
        self.path = Path(directory.name)
        self.model = bm25s.BM25(backend="numpy")
        self.model.index([["alpha"], ["beta"]], show_progress=False)

    def test_index_only_save_warns_and_preserves_existing_corpus(self):
        self.model.save(self.path, corpus=["alpha", "beta"], show_progress=False)
        corpus_path = self.path / "corpus.jsonl"
        original = corpus_path.read_bytes()
        self.model.index([["beta"], ["alpha"]], show_progress=False)
        with self.assertLogs("bm25s", level="WARNING") as messages:
            self.model.save(self.path, show_progress=False)
        self.assertIn("corpus.jsonl", messages.output[0])
        self.assertIn("load_corpus=True", messages.output[0])
        self.assertEqual(corpus_path.read_bytes(), original)

    def test_warning_names_custom_corpus(self):
        options = {"corpus_name": "docs.jsonl", "show_progress": False}
        self.model.save(self.path, corpus=["alpha", "beta"], **options)
        with self.assertLogs("bm25s", level="WARNING") as messages:
            self.model.save(self.path, **options)
        self.assertIn("docs.jsonl", messages.output[0])

    def test_only_warn_for_the_selected_corpus_file(self):
        with patch.object(bm25s.logger, "warning") as warning:
            self.model.save(self.path, show_progress=False)
            self.model.save(self.path, corpus=["alpha", "beta"], show_progress=False)
            self.model.save(self.path, corpus_name="other.jsonl", show_progress=False)
            self.model.corpus = ["alpha", "beta"]
            self.model.save(self.path, show_progress=False)
            warning.assert_not_called()
