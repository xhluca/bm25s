import json
import tempfile
import unittest
from collections import namedtuple
from decimal import Decimal
from functools import partial
from pathlib import Path
from types import SimpleNamespace

import numpy as np

import bm25s
from bm25s.utils.corpus import JsonlCorpus


class TestStructuredCorpus(unittest.TestCase):
    backend = "numpy"

    def setUp(self):
        self.retriever = bm25s.BM25(backend=self.backend, auto_compile=False)
        self.retriever.index([["cat"], ["dog"], ["bird"]], show_progress=False)
        self.queries = [["cat"], ["dog"]]

    def test_sequence_entries_remain_whole_documents(self):
        class Record:
            pass

        cycle = []
        cycle.append(cycle)
        deep = [1]
        for _ in range(1100):
            deep = [deep]
        corpora = [
            [["cat", 1], ["dog", 2], ["bird", 3]],
            [("cat", 1), ("dog", 2), ("bird", 3)],
            [[1], [2, 3], []],
            [[np.int32(1)], [np.int32(2), None], []],
            [[{1}], [{2}, {3}], []],
            [[range(1)], [range(2), range(3)], []],
            [[bytearray(1), frozenset()], [memoryview(b"abc")], []],
            [[Record()], [Decimal(2), SimpleNamespace(id=3)], []],
            [cycle, deep, []],
            [np.array([1]), np.array([2, 3]), np.array([])],
            [[], [], []],
            [[[1]], [[2]], [[3]]],
            [np.array([1, 2]), np.array([3, 4]), np.array([5, 6])],
            [{"text": "cat"}, {"text": "dog"}, {"text": "bird"}],
        ]
        for corpus in corpora:
            with self.subTest(corpus=corpus):
                result = self.retriever.retrieve(
                    self.queries, corpus=corpus, k=1,
                    backend_selection=self.backend, show_progress=False,
                )
                self.assertEqual(result.documents.shape, (2, 1))
                self.assertEqual(result.scores.shape, (2, 1))
                self.assertIs(result.documents[0, 0], corpus[0])
                self.assertIs(result.documents[1, 0], corpus[1])

    def test_ragged_sequence_subclasses_keep_original_entries(self):
        class ListRecord(list):
            pass

        class TupleRecord(tuple):
            pass

        Row = namedtuple("Row", "values")
        for record in (ListRecord, TupleRecord, Row):
            with self.subTest(record=record):
                corpus = [record([1]), record([2, 3]), record([])]
                documents = self.retriever.retrieve(
                    self.queries, corpus=corpus, k=1, return_as="documents",
                    backend_selection=self.backend, show_progress=False,
                )
                self.assertEqual(documents.shape, (2, 1))
                self.assertIs(documents[0, 0], corpus[0])
                self.assertIs(documents[1, 0], corpus[1])

    def test_sequence_subclass_conversion_errors_propagate(self):
        class ListHook(list):
            def __array__(self, *args, **kwargs):
                raise ValueError("sentinel-list")

        class TupleHook(tuple):
            __array__ = partial(np.array, [[1], [2, 3]], dtype=int)

        class ListRecord(list):
            pass

        for entry, message in (
            (ListHook([1]), "sentinel-list"),
            (TupleHook([1]), "setting an array element"),
            (ListRecord([TupleHook([1])]), "setting an array element"),
        ):
            with self.subTest(entry=entry), self.assertRaisesRegex(ValueError, message):
                self.retriever.retrieve(
                    self.queries, corpus=[entry, [2, 3], []], k=1,
                    backend_selection=self.backend, show_progress=False,
                )

    def test_entry_conversion_errors_propagate(self):
        class ArrayBroken:
            def __array__(self, *args, **kwargs):
                raise ValueError("sentinel-array")

        class IntBroken(int):
            def __int__(self):
                raise ValueError("sentinel-int")

        class DynamicBroken:
            def __getattr__(self, name):
                if name == "__array__":
                    raise ValueError("sentinel-dynamic")
                raise AttributeError(name)

        for entry, message in (
            (ArrayBroken(), "sentinel-array"),
            ([(ArrayBroken(),)], "sentinel-array"),
            (IntBroken(1), "sentinel-int"),
            (DynamicBroken(), "sentinel-dynamic"),
        ):
            with self.subTest(entry=entry), self.assertRaisesRegex(ValueError, message):
                self.retriever.retrieve(
                    self.queries, corpus=[entry] * 3, k=1,
                    backend_selection=self.backend, show_progress=False,
                )

    def test_conversion_hook_can_raise_its_own_shape_error(self):
        with self.assertRaises(ValueError) as failure:
            np.array([[1], [2, 3]], dtype=int)

        class Document:
            calls = 0

            def __array__(self, *args, **kwargs):
                self.calls += 1
                entry.clear()
                raise failure.exception

        doc = Document()
        entry = [doc]
        with self.assertRaises(ValueError) as raised:
            self.retriever.retrieve(
                self.queries, corpus=[entry, [1, 2], []], k=1,
                backend_selection=self.backend, show_progress=False,
            )
        self.assertIs(raised.exception, failure.exception)
        self.assertEqual(doc.calls, 1)

    def test_class_objects_keep_numpy_errors_without_extra_metaclass_lookups(self):
        lookups = []

        class Meta(type):
            def __getattribute__(cls, name):
                lookups.append(name)
                if name == "__dict__" and fail_on_dict:
                    raise ValueError("unexpected metaclass lookup")
                return super().__getattribute__(name)

        class Record(metaclass=Meta):
            pass

        for fail_on_dict in (False, True):
            for entry in (Record, [Record]):
                with self.subTest(fail_on_dict=fail_on_dict, nested=type(entry) is list):
                    corpus = [entry, [2, 3], []]
                    lookups.clear()
                    with self.assertRaises(ValueError) as expected:
                        np.array(corpus[:2])
                    expected_lookups = lookups.copy()
                    lookups.clear()
                    with self.assertRaises(ValueError) as actual:
                        self.retriever.retrieve(
                            self.queries, corpus=corpus, k=1,
                            backend_selection=self.backend, show_progress=False,
                        )
                    self.assertEqual(actual.exception.args, expected.exception.args)
                    self.assertEqual(lookups, expected_lookups)

    def test_nested_numpy_conversion_errors_propagate(self):
        class Document:
            __array__ = partial(np.array, [[1], [2, 3]], dtype=int)

        class Record:
            pass

        class HiddenRecord:
            @property
            def __dict__(self):
                raise AssertionError("unexpected attribute lookup")

        record, hidden = Record(), HiddenRecord()
        record.__array__ = hidden.__array__ = Document.__array__
        namespace = SimpleNamespace(__array__=Document.__array__)
        for entry in (Document(), record, hidden, namespace):
            with self.subTest(entry=entry), self.assertRaises(ValueError):
                self.retriever.retrieve(
                    self.queries, corpus=[[entry], [2], []], k=1,
                    backend_selection=self.backend, show_progress=False,
                )

    def test_nested_decoding_errors_propagate(self):
        with self.assertRaises(UnicodeDecodeError):
            self.retriever.retrieve(
                self.queries, corpus=[[b"\xff"], ["dog"], []], k=1,
                backend_selection=self.backend, show_progress=False,
            )

    def test_scalar_entries_keep_numpy_dtype_inference(self):
        for corpus in (
            [1.5, 2.5, 3.5],
            [10, 20, 30],
            ["cat", "dog", "bird"],
            [1, "dog", 3.5],
            [np.array(1.5), np.array(2.5), np.array(3.5)],
        ):
            with self.subTest(corpus=corpus):
                documents = self.retriever.retrieve(
                    self.queries, corpus=corpus, k=1, return_as="documents",
                    backend_selection=self.backend, show_progress=False,
                )
                expected = np.array(corpus[:2]).reshape(2, 1)
                self.assertEqual(documents.dtype, expected.dtype)
                np.testing.assert_array_equal(documents, expected)
                if documents.dtype.kind in "fi":
                    self.assertTrue(np.isfinite(documents).all())

    def test_one_dimensional_numpy_corpus_keeps_explicit_dtype(self):
        for dtype in (np.float32, np.int16, "U8"):
            with self.subTest(dtype=dtype):
                corpus = np.array([1, 2, 3], dtype=dtype)
                documents = self.retriever.retrieve(
                    self.queries, corpus=corpus, k=1, return_as="documents",
                    backend_selection=self.backend, show_progress=False,
                )
                self.assertEqual(documents.dtype, corpus.dtype)
                np.testing.assert_array_equal(documents, corpus[:2].reshape(2, 1))

    def test_saved_sequence_entries_work_with_and_without_mmap(self):
        corpus = [["cat", 1], ["dog", 2], ["bird", 3]]
        with tempfile.TemporaryDirectory() as directory:
            self.retriever.save(directory, corpus=corpus, show_progress=False)
            for mmap in (False, True):
                with self.subTest(mmap=mmap):
                    loaded = bm25s.BM25.load(
                        directory, load_corpus=True, mmap=mmap,
                        show_progress=False, verbosity=0,
                    )
                    try:
                        result = loaded.retrieve(
                            self.queries, k=1, backend_selection=self.backend,
                            show_progress=False,
                        )
                        self.assertEqual(result.documents.shape, (2, 1))
                        self.assertEqual(result.documents[0, 0], corpus[0])
                        self.assertEqual(result.documents[1, 0], corpus[1])
                    finally:
                        if mmap:
                            loaded.corpus.close()


class TestJsonlCorpusArrayEntries(unittest.TestCase):
    def test_array_indexing_preserves_entries_and_scalar_dtypes(self):
        for documents in ([1.5, 2.5, 3.5], [[1], [2, 3], []]):
            with self.subTest(documents=documents), tempfile.TemporaryDirectory() as directory:
                path = Path(directory) / "corpus.jsonl"
                path.write_text(
                    "".join(json.dumps(doc) + "\n" for doc in documents),
                    encoding="utf-8",
                )
                corpus = JsonlCorpus(path, show_progress=False, verbosity=0)
                try:
                    for indices in (
                        np.array([[0, 1], [2, 0]]),
                        np.array(1),
                        np.empty((2, 0), dtype=int),
                    ):
                        result = corpus[indices]
                        self.assertEqual(result.shape, indices.shape)
                        for index, document in zip(indices.flat, result.flat):
                            self.assertEqual(document, documents[index])
                        if isinstance(documents[0], float):
                            self.assertEqual(result.dtype, np.dtype(float))
                            self.assertTrue(np.isfinite(result).all())
                finally:
                    corpus.close()


if __name__ == "__main__":
    unittest.main()
