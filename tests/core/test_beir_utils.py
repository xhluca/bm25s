import os
import tempfile
import unittest
from pathlib import Path

from bm25s.utils.beir import load_corpus, load_qrels, load_queries


class TestBeirJsonlLoaders(unittest.TestCase):
    def setUp(self):
        tmpdir = tempfile.TemporaryDirectory()
        self.addCleanup(tmpdir.cleanup)
        self.dataset = Path(tmpdir.name) / "toy"
        self.dataset.mkdir()

    def test_load_corpus_with_optional_metadata(self):
        (self.dataset / "corpus.jsonl").write_text(
            '{"_id":"d1","title":"A","text":"rain"}\n'
            '{"_id":"d2","text":"sun","metadata":{"source":"test"}}\n',
            encoding="utf-8",
        )

        corpus = load_corpus("toy", save_dir=self.dataset.parent, show_progress=False)

        self.assertEqual(
            corpus,
            {
                "d1": {"title": "A", "text": "rain"},
                "d2": {"title": None, "text": "sun"},
            },
        )

    def test_load_queries_with_optional_metadata(self):
        (self.dataset / "queries.jsonl").write_text(
            '{"_id":"q1","text":"weather","metadata":{"source":"test"}}\n'
            '{"_id":"q2","text":"forecast"}\n',
            encoding="utf-8",
        )

        queries = load_queries(
            "toy", save_dir=self.dataset.parent, show_progress=False, return_dict=False
        )

        self.assertEqual(
            queries,
            [{"_id": "q1", "text": "weather"}, {"_id": "q2", "text": "forecast"}],
        )


class TestLoadQrels(unittest.TestCase):
    def setUp(self):
        self.tmpdir = tempfile.TemporaryDirectory()
        qrels_dir = os.path.join(self.tmpdir.name, "toy", "qrels")
        os.makedirs(qrels_dir)
        with open(os.path.join(qrels_dir, "test.tsv"), "w") as f:
            f.write("query-id\tcorpus-id\tscore\n")
            f.write("q1\td1\t1\n")
            f.write("q1\td2\t1\n")
            f.write("q2\td3\t2\n")
            f.write("q1\td4\t2\n")

    def tearDown(self):
        self.tmpdir.cleanup()

    def test_return_dict_keeps_all_relevant_docs_per_query(self):
        qrels = load_qrels("toy", save_dir=self.tmpdir.name, show_progress=False)

        self.assertEqual(
            qrels,
            {
                "q1": {"d1": 1, "d2": 1, "d4": 2},
                "q2": {"d3": 2},
            },
        )

    def test_return_list_is_unchanged(self):
        qrels = load_qrels("toy", save_dir=self.tmpdir.name, show_progress=False, return_dict=False)

        self.assertEqual(
            qrels,
            [("q1", "d1", 1), ("q1", "d2", 1), ("q2", "d3", 2), ("q1", "d4", 2)],
        )


if __name__ == "__main__":
    unittest.main()
