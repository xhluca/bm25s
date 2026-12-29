import json
import os
import tempfile
import unittest
from pathlib import Path
from unittest import mock

from bm25s.utils import json_functions

from bm25s.utils.beir import evaluate, load_corpus, load_qrels, load_queries, merge_cqa_dupstack


class TestEvaluate(unittest.TestCase):
    def test_ignore_identical_ids_preserves_results_for_reuse(self):
        qrels = {"q1": {"q1": 1}}
        results = {"q1": {"q1": 2.0, "d1": 1.0}}
        pytrec_eval = mock.Mock()
        score = pytrec_eval.RelevanceEvaluator.return_value.evaluate
        score.return_value = {
            "q1": {"ndcg_cut_1": 0, "map_cut_1": 0, "recall_1": 0, "P_1": 0}
        }

        with mock.patch.dict("sys.modules", {"pytrec_eval": pytrec_eval}):
            evaluate(qrels, results, [1])
            score.assert_called_once_with({"q1": {"d1": 1.0}})
            self.assertEqual(results, {"q1": {"q1": 2.0, "d1": 1.0}})

            evaluate(qrels, results, [1], ignore_identical_ids=False)
            score.assert_called_with({"q1": {"q1": 2.0, "d1": 1.0}})

    def test_filtering_combines_scores_across_batches(self):
        results = {str(i): {str(i): 2.0, "d": 1.0} for i in range(64)}
        results["other"] = {"d": 1.0}
        qrels = {qid: {"d": 1} for qid in results}
        pytrec_eval = mock.Mock()
        score = pytrec_eval.RelevanceEvaluator.return_value.evaluate

        def evaluate_batch(batch):
            return {
                qid: {key: float(qid == "other") for key in
                      ("ndcg_cut_1", "map_cut_1", "recall_1", "P_1")}
                for qid in batch
            }

        score.side_effect = evaluate_batch
        with mock.patch.dict("sys.modules", {"pytrec_eval": pytrec_eval}):
            metrics = evaluate(qrels, results, [1])

        self.assertGreater(score.call_count, 1)
        observed = {qid: docs for call in score.call_args_list
                    for qid, docs in call.args[0].items()}
        self.assertEqual(observed, {qid: {"d": 1.0} for qid in results})
        self.assertEqual(metrics[2], {"Recall@1": round(1 / 65, 5)})
        self.assertTrue(all(str(i) in results[str(i)] for i in range(64)))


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
