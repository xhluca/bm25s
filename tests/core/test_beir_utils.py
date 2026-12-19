import os
import tempfile
import unittest
from unittest.mock import Mock, patch

from bm25s.utils.beir import evaluate, load_qrels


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


class TestEvaluationCutoffs(unittest.TestCase):
    def test_repeated_cutoff_counts_once(self):
        # pytrec_eval is optional in the core suite.
        backend = Mock()
        backend.RelevanceEvaluator.return_value.evaluate.return_value = {
            "q": {"ndcg_cut_1": 1.0, "map_cut_1": 1.0, "recall_1": 1.0, "P_1": 1.0}
        }
        with patch.dict("sys.modules", {"pytrec_eval": backend}):
            metrics = evaluate({"q": {"d": 1}}, {"q": {"d": 1.0}}, [1, 1])

        self.assertEqual(
            metrics, ({"NDCG@1": 1.0}, {"MAP@1": 1.0}, {"Recall@1": 1.0}, {"P@1": 1.0})
        )


if __name__ == "__main__":
    unittest.main()
