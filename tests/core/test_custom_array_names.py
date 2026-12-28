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

    def test_missing_array_reports_the_requested_path(self):
        retriever = BM25(backend="numpy")
        with tempfile.TemporaryDirectory() as directory:
            for name in ("missing", "x" * 252, "missing.npy"):
                with self.subTest(name=name):
                    with self.assertRaises(FileNotFoundError) as error:
                        retriever.load_scores(directory, data_name=name)
                    self.assertEqual(error.exception.filename, str(Path(directory) / name))

    def test_corrupt_fallback_reports_the_requested_name(self):
        retriever = BM25(method="bm25+", backend="numpy")
        retriever.index([["cat"], ["dog"]], show_progress=False)
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            retriever.save(root)
            (root / "broken.npy").write_bytes(b"invalid array")
            for mmap in (False, True):
                with self.subTest(mmap=mmap):
                    with self.assertRaises(FileNotFoundError) as error:
                        retriever.load_scores(root, data_name="broken", mmap=mmap)
                    self.assertEqual(error.exception.filename, str(root / "broken"))
                    with self.assertRaisesRegex(FileNotFoundError, "Non-occurrence array"):
                        BM25.load(root, nnoc_name="broken", load_corpus=False, mmap=mmap)
                    # An exact match is authoritative, even if corrupt.
                    with self.assertRaises(ValueError):
                        retriever.load_scores(root, data_name="broken.npy", mmap=mmap)

    def test_empty_array_name_does_not_load_a_sibling_of_the_directory(self):
        retriever = BM25(method="bm25+", backend="numpy")
        retriever.index([["cat"], ["dog"]], show_progress=False)
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            retriever.save(root)
            missing = root / "missing"
            np.save(root / "missing.npy", np.array([999]))
            paths = dict(
                indices_name=root / "indices.csc.index.npy",
                indptr_name=root / "indptr.csc.index.npy",
            )
            for mmap in (False, True):
                with self.subTest(mmap=mmap, name="data"):
                    with self.assertRaises(FileNotFoundError):
                        retriever.load_scores(missing, data_name="", mmap=mmap, **paths)
                with self.subTest(mmap=mmap, name="nnoc"):
                    with self.assertRaisesRegex(FileNotFoundError, "Non-occurrence array"):
                        BM25.load(
                            missing,
                            data_name=root / "data.csc.index.npy",
                            nnoc_name="",
                            params_name=root / "params.index.json",
                            vocab_name=root / "vocab.index.json",
                            load_corpus=False,
                            mmap=mmap,
                            **paths,
                        )
