import json
import math
import os
import tempfile
import unittest
from pathlib import Path
from unittest import mock

import numpy as np

from bm25s.utils import json_functions
from bm25s.utils.beir import (
    load_corpus,
    load_qrels,
    load_queries,
    merge_cqa_dupstack,
    postprocess_results_for_eval,
)


class TestPostprocessResults(unittest.TestCase):
    def test_numpy_hits_keep_the_best_score_for_each_id(self):
        ids = np.array([["a", "b", "a"]])
        for values in ([9, 5, 1], [1, 5, 9], [np.nan, 5, 9], [9, 5, np.nan]):
            with self.subTest(values=values):
                scores = np.array([values], dtype=np.float32)
                result = postprocess_results_for_eval(ids, scores, ["q"])
                self.assertEqual(list(result["q"].items()), [("a", 9.0), ("b", 5.0)])
                self.assertIs(type(result["q"]["a"]), float)

    def test_unpaired_scores_are_ignored(self):
        result = postprocess_results_for_eval([iter(["a"])], [[1, None]], ["q"])
        self.assertEqual(result, {"q": {"a": 1.0}})

    def test_keeps_best_passage_score_per_document_and_query(self):
        results = postprocess_results_for_eval(
            results=[["a", "b", "a"], ["a", "a", "b"]],
            scores=[[9, 5, 1], [-4, -2, -3]],
            query_ids=["q1", "q2"],
        )

        self.assertEqual(
            results,
            {"q1": {"a": 9.0, "b": 5.0}, "q2": {"a": -2.0, "b": -3.0}},
        )
        self.assertIsInstance(results["q1"]["a"], float)

    def test_nan_scores_prefer_numeric_scores_in_either_order(self):
        nan = float("nan")
        for scores in ([nan, -1.0], [-1.0, nan], [nan, -2.0, -1.0]):
            with self.subTest(scores=scores):
                result = postprocess_results_for_eval(
                    [["a"] * len(scores)], [scores], ["q"]
                )
                self.assertEqual(result, {"q": {"a": -1.0}})
        result = postprocess_results_for_eval([["a", "a"]], [[nan, nan]], ["q"])
        self.assertTrue(math.isnan(result["q"]["a"]))

    def test_document_ids_are_hashed_once_per_hit(self):
        class DocumentId:
            def __init__(self):
                self.calls = 0
                self.comparisons = 0

            def __hash__(self):
                self.calls += 1
                if self.calls > 1:
                    raise AssertionError("unexpected extra document ID lookup")
                return 1

            def __eq__(self, other):
                self.comparisons += 1
                return isinstance(other, DocumentId)

        first, second = DocumentId(), DocumentId()
        result = postprocess_results_for_eval([[first, second]], [[1, 2]], ["q"])
        self.assertEqual(list(result["q"].values()), [2.0])
        self.assertEqual(first.comparisons + second.comparisons, 1)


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
            with self.assertWarns(DeprecationWarning) as warning:
                self.assertEqual(load_qrels(subset, **options), {"café": {"münchen": 1}})
            self.assertEqual(Path(warning.filename), Path(__file__))


class TestBeirInputStreams(unittest.TestCase):
    def test_query_progress_keeps_file_total_when_disabled(self):
        with tempfile.TemporaryDirectory() as tmpdir:
            path = Path(tmpdir) / "queries.jsonl"
            path.write_text(
                '{"_id":"q1","metadata":{}}\n{"_id":"q2","metadata":{}}\n',
                encoding="utf-8",
            )
            with mock.patch("bm25s.utils.beir.tqdm", side_effect=lambda f, **kw: f) as bar:
                queries = load_queries(".", save_dir=tmpdir, show_progress=False)
            self.assertEqual(list(queries), ["q1", "q2"])
            self.assertEqual(bar.call_args.kwargs["total"], 2)

    @mock.patch("locale.getpreferredencoding", return_value="cp1252")
    def test_load_qrels_reads_the_file_it_validated(self, _encoding):
        with tempfile.TemporaryDirectory() as tmpdir:
            folder = Path(tmpdir) / "toy" / "qrels"
            folder.mkdir(parents=True)
            original, other = folder / "test.tsv", folder / "other.tsv"
            for path, key in [(original, "q1"), (other, "q2")]:
                path.write_text(f"query-id\tcorpus-id\tscore\n{key}\td1\t1\n", encoding="utf-8")

            # Simulate the path being replaced after the first open.
            paths = iter([original, other])

            def open_current(path, *args, **kwargs):
                return open(next(paths), *args, **kwargs)

            with mock.patch("bm25s.utils.beir.open", side_effect=open_current):
                result = load_qrels("toy", save_dir=tmpdir, show_progress=False)
            self.assertEqual(result, {"q1": {"d1": 1}})

    def _pipe(self, data):
        reader, writer = os.pipe()
        with os.fdopen(writer, "wb") as out:
            out.write(data)

        def open_pipe(path, mode="r", **kwargs):
            nonlocal reader
            self.assertIsNotNone(reader, "pipe reopened")
            fd, reader = reader, None
            return os.fdopen(fd, mode, **kwargs)

        # Fail on a second open instead of waiting for another writer.
        return mock.patch("bm25s.utils.beir.open", side_effect=open_pipe)

    @mock.patch("locale.getpreferredencoding", return_value="cp1252")
    def test_load_qrels_reads_nonseekable_input_once(self, _encoding):
        with tempfile.TemporaryDirectory() as tmpdir:
            folder = Path(tmpdir) / "toy" / "qrels"
            folder.mkdir(parents=True)
            (folder / "test.tsv").touch()
            with self._pipe(b"query-id\tcorpus-id\tscore\ncaf\xe9\td1\t1\n"):
                with self.assertWarns(DeprecationWarning):
                    result = load_qrels("toy", save_dir=tmpdir, show_progress=False)
            self.assertEqual(result, {"café": {"d1": 1}})

    @mock.patch("locale.getpreferredencoding", return_value="utf-8")
    def test_query_progress_does_not_consume_a_pipe(self, _encoding):
        with tempfile.TemporaryDirectory() as tmpdir:
            dataset = Path(tmpdir) / "toy"
            dataset.mkdir()
            (dataset / "queries.jsonl").touch()
            with self._pipe(b'{"_id":"q1","text":"hello","metadata":{}}\n'):
                result = load_queries("toy", save_dir=tmpdir, show_progress=True)
            self.assertEqual(result, {"q1": {"text": "hello"}})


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
