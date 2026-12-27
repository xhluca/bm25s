import os
import tempfile
import unittest
from unittest.mock import Mock, patch

from bm25s.utils.beir import evaluate, load_qrels


class TestEvaluate(unittest.TestCase):
    def test_ignore_identical_ids_preserves_results_for_reuse(self):
        qrels = {"q1": {"q1": 1}}
        results = {"q1": {"q1": 2.0, "d1": 1.0}}
        pytrec_eval = Mock()
        score = pytrec_eval.RelevanceEvaluator.return_value.evaluate
        score.return_value = {
            "q1": {"ndcg_cut_1": 0, "map_cut_1": 0, "recall_1": 0, "P_1": 0}
        }

        with patch.dict("sys.modules", {"pytrec_eval": pytrec_eval}):
            evaluate(qrels, results, [1])
            score.assert_called_once_with({"q1": {"d1": 1.0}})
            self.assertEqual(results, {"q1": {"q1": 2.0, "d1": 1.0}})

            evaluate(qrels, results, [1], ignore_identical_ids=False)
            score.assert_called_with({"q1": {"q1": 2.0, "d1": 1.0}})

    def test_filtering_combines_scores_across_batches(self):
        results = {str(i): {str(i): 2.0, "d": 1.0} for i in range(64)}
        results["other"] = {"d": 1.0}
        qrels = {qid: {"d": 1} for qid in results}
        pytrec_eval = Mock()
        score = pytrec_eval.RelevanceEvaluator.return_value.evaluate

        def evaluate_batch(batch):
            return {
                qid: {key: float(qid == "other") for key in
                      ("ndcg_cut_1", "map_cut_1", "recall_1", "P_1")}
                for qid in batch
            }

        score.side_effect = evaluate_batch
        with patch.dict("sys.modules", {"pytrec_eval": pytrec_eval}):
            metrics = evaluate(qrels, results, [1])

        self.assertGreater(score.call_count, 1)
        observed = {qid: docs for call in score.call_args_list
                    for qid, docs in call.args[0].items()}
        self.assertEqual(observed, {qid: {"d": 1.0} for qid in results})
        self.assertEqual(metrics[2], {"Recall@1": round(1 / 65, 5)})
        self.assertTrue(all(str(i) in results[str(i)] for i in range(64)))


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
