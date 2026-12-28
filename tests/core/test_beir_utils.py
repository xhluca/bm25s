import os
import tempfile
import unittest
from pathlib import Path
from unittest.mock import Mock

from bm25s.utils.beir import load_corpus, load_jsonl, load_qrels, load_queries


class TestBeirJsonlLoaders(unittest.TestCase):
    def setUp(self):
        tmpdir = tempfile.TemporaryDirectory()
        self.addCleanup(tmpdir.cleanup)
        self.dataset = Path(tmpdir.name) / "toy"
        self.dataset.mkdir()

    def load_records(self, data, **kwargs):
        (self.dataset / "records.jsonl").write_text(data, encoding="utf-8")
        return load_jsonl(
            "toy",
            "records.jsonl",
            save_dir=self.dataset.parent,
            show_progress=False,
            **kwargs,
        )

    def test_load_jsonl_only_removes_requested_fields(self):
        data = (
            '{"_id":"q1","text":"rain","metadata":{"source":"test"}}\n'
            '{"_id":"q2","text":"sun"}\n'
        )
        self.assertEqual(
            self.load_records(data),
            {"q1": {"text": "rain", "metadata": {"source": "test"}}, "q2": {"text": "sun"}},
        )
        self.assertEqual(
            self.load_records(data, remove=["metadata"]),
            {"q1": {"text": "rain"}, "q2": {"text": "sun"}},
        )
        self.assertEqual(
            self.load_records(data, remove=["text"]),
            {"q1": {"metadata": {"source": "test"}}, "q2": {}},
        )

    def test_load_jsonl_requires_other_removal_keys(self):
        with self.assertRaises(KeyError) as error:
            self.load_records('{"_id":"q1"}\n', remove=["metadata", "text"])
        self.assertEqual(error.exception.args, ("text",))

        with self.assertRaises(KeyError) as error:
            self.load_records('{"text":"rain"}\n', remove=["_id"], return_dict=False)
        self.assertEqual(error.exception.args, ("_id",))

    def test_load_jsonl_propagates_removal_key_errors(self):
        class BadHash(str):
            def __hash__(self):
                raise KeyError("sentinel-hash")

        class BadComparison(str):
            __hash__ = str.__hash__

            def __eq__(self, other):
                raise KeyError(self)

        for record in ('{"metadata":{}}', '{"text":"rain"}', '{}'):
            with self.subTest(record=record), self.assertRaisesRegex(KeyError, "sentinel-hash"):
                self.load_records(record, remove=[BadHash("metadata")], return_dict=False)

        key = BadComparison("metadata")
        with self.assertRaises(KeyError) as error:
            self.load_records('{"metadata":{}}', remove=[key], return_dict=False)
        self.assertIs(error.exception.args[0], key)

    def test_load_jsonl_keeps_missing_key_error_for_string_proxy(self):
        key = Mock(spec=str)
        with self.assertRaises(KeyError) as error:
            self.load_records("{}", remove=[key], return_dict=False)
        self.assertIs(error.exception.args[0], key)

    def test_load_jsonl_checks_other_removal_keys_only_once(self):
        class CountingKey(str):
            calls = 0

            def __hash__(self):
                self.calls += 1
                return super().__hash__()

        key = CountingKey("text")
        self.assertEqual(
            self.load_records('{"text":"rain"}', remove=[key], return_dict=False), [{}]
        )
        self.assertEqual(key.calls, 1)

    def test_load_jsonl_removes_list_items_by_index(self):
        self.assertEqual(
            self.load_records("[1,2]\n", remove=[0], return_dict=False), [[2]]
        )
        with self.assertRaises(IndexError):
            self.load_records("[1,2]\n", remove=[2], return_dict=False)

    def test_load_jsonl_rejects_metadata_removal_from_non_dicts(self):
        for record in ("[1,2]", '"text"', "1", "null"):
            with self.subTest(record=record), self.assertRaises(TypeError):
                self.load_records(record, remove=["metadata"], return_dict=False)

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
