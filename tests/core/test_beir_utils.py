import json
import os
import tempfile
import unittest
from pathlib import Path
from unittest import mock

from bm25s.utils import json_functions

from bm25s.utils.beir import load_corpus, load_qrels, load_queries, merge_cqa_dupstack


class TestMergeCQADupStack(unittest.TestCase):
    def test_unicode_text_round_trips_as_json(self):
        with tempfile.TemporaryDirectory() as tmpdir:
            dataset = Path(tmpdir) / "cqadupstack"
            subset = dataset / "android"
            (subset / "qrels").mkdir(parents=True)
            query = {"_id": "café", "text": "Café ☕ 📱", "metadata": {}}
            doc = {"_id": "münchen", "text": "München", "title": "☕", "metadata": {}}
            for name, row in [("queries.jsonl", query), ("corpus.jsonl", doc)]:
                (subset / name).write_text(
                    json.dumps(row, ensure_ascii=False) + "\n", encoding="utf-8"
                )

            (subset / "qrels" / "test.tsv").write_text(
                "query-id\tcorpus-id\tscore\ncafé\tmünchen\t1\n", encoding="utf-8"
            )

            merge_cqa_dupstack(dataset, show_progress=False)

            merged = (dataset / "queries.jsonl").read_text(encoding="utf-8")
            self.assertEqual(json.loads(merged), {**query, "_id": "android_café"})
            self.assertEqual(
                load_queries(dataset.name, save_dir=tmpdir, show_progress=False),
                {"android_café": {"text": query["text"]}},
            )
            self.assertEqual(
                load_corpus(dataset.name, save_dir=tmpdir, show_progress=False),
                {"android_münchen": {"text": doc["text"], "title": doc["title"]}},
            )
            self.assertEqual(
                load_qrels(dataset.name, save_dir=tmpdir, show_progress=False),
                {"android_café": {"android_münchen": 1}},
            )

    def test_stdlib_preserves_escaped_surrogates(self):
        with tempfile.TemporaryDirectory() as tmpdir:
            dataset = Path(tmpdir) / "cqadupstack"
            subset = dataset / "android"
            subset.mkdir(parents=True)
            query = {"_id": "1", "text": "test", "metadata": ["\ud800", "\udfff"]}
            (subset / "queries.jsonl").write_text(json.dumps(query), encoding="utf-8")

            with mock.patch.multiple(
                json_functions, ORJSON_AVAILABLE=False, loads=json.loads, dumps=json.dumps
            ):
                merge_cqa_dupstack(dataset, show_progress=False)

            merged = (dataset / "queries.jsonl").read_text(encoding="utf-8")
            self.assertEqual(json.loads(merged), {**query, "_id": "android_1"})

    @mock.patch("locale.getpreferredencoding", return_value="cp936")
    def test_legacy_inputs_use_one_encoding_per_file(self, _encoding):
        with tempfile.TemporaryDirectory() as tmpdir:
            dataset = Path(tmpdir) / "cqadupstack"
            subset = dataset / "android"
            (subset / "qrels").mkdir(parents=True)
            for name, key in [("queries.jsonl", "café"), ("corpus.jsonl", "münchen")]:
                row = {"_id": key, "text": "test", "metadata": {}}
                (subset / name).write_text(
                    json.dumps(row, ensure_ascii=False) + "\n", encoding="cp936"
                )
            (subset / "qrels" / "test.tsv").write_text(
                "query-id\tcorpus-id\tscore\ncafé\tmünchen\t1\n", encoding="cp936"
            )

            with self.assertWarns(DeprecationWarning):
                merge_cqa_dupstack(dataset, show_progress=False)
            options = dict(save_dir=tmpdir, show_progress=False)
            self.assertIn("android_café", load_queries(dataset.name, **options))
            self.assertIn("android_münchen", load_corpus(dataset.name, **options))
            self.assertEqual(
                load_qrels(dataset.name, **options),
                {"android_café": {"android_münchen": 1}},
            )
            with self.assertWarns(DeprecationWarning):
                self.assertIn("café", load_queries(subset, **options))
            with self.assertWarns(DeprecationWarning):
                self.assertEqual(load_qrels(subset, **options), {"café": {"münchen": 1}})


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
