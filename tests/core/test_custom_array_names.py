import tempfile
import unittest
from pathlib import Path

import numpy as np

from bm25s import BM25


class TestCustomArrayNames(unittest.TestCase):
    def test_save_and_load_with_custom_array_names(self):
        retriever = BM25(method="bm25+", backend="numpy")
        retriever.index([["cat"], ["dog"]], show_progress=False)
        names = dict(
            data_name="scores",
            indices_name="columns.bin",
            indptr_name="pointers",
            nnoc_name="nonoccurrence",
        )
        with tempfile.TemporaryDirectory() as directory:
            retriever.save(directory, **names)
            for mmap in (False, True):
                with self.subTest(mmap=mmap):
                    loaded = BM25.load(directory, mmap=mmap, **names)
                    for key in ("data", "indices", "indptr"):
                        np.testing.assert_array_equal(loaded.scores[key], retriever.scores[key])
                    np.testing.assert_array_equal(
                        loaded.nonoccurrence_array, retriever.nonoccurrence_array
                    )
                    np.testing.assert_array_equal(
                        loaded.get_scores(["cat"]), retriever.get_scores(["cat"])
                    )
                    del loaded

    def test_load_accepts_an_existing_exact_filename(self):
        retriever = BM25(backend="numpy")
        retriever.index([["cat"], ["dog"]], show_progress=False)
        with tempfile.TemporaryDirectory() as directory:
            retriever.save(directory, data_name="scores.npy")
            (Path(directory) / "scores.npy").rename(Path(directory) / "scores")
            loaded = BM25.load(directory, data_name="scores")
            np.testing.assert_array_equal(loaded.scores["data"], retriever.scores["data"])
