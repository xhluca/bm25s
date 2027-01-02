"""Regression checks for failed builds and empty-index persistence."""

import unittest
from itertools import product
from tempfile import TemporaryDirectory

import numpy as np

import bm25s
from bm25s.selection import topk, _topk_numpy
from bm25s.tokenization import Tokenized


def backends():
    return ("numpy", "numba") if bm25s.NUMBA_AVAILABLE else ("numpy",)


def input_form(form, ids, vocab):
    if form == "tuple":
        return ids, vocab
    return Tokenized(ids=ids, vocab=vocab)


class FailingBM25(bm25s.BM25):
    fail = False

    def build_index_from_tokens(self, corpus_tokens, show_progress=True, leave_progress=False):
        result = super().build_index_from_tokens(corpus_tokens, show_progress, leave_progress)
        if self.fail:
            raise RuntimeError("build failed")
        return result

    def build_index_from_ids(self, unique_token_ids, corpus_token_ids, show_progress=True, leave_progress=False):
        result = super().build_index_from_ids(unique_token_ids, corpus_token_ids, show_progress, leave_progress)
        if self.fail and not getattr(self, "_create_empty_token", False):
            raise RuntimeError("build failed")
        return result


class TestEmptyCorpusFollowup(unittest.TestCase):
    def test_gapped_observed_out_of_bounds_id_retains_build_error(self):
        for form, create_empty_token, backend in product(
            ['tuple', 'object'],
            [True, False],
            backends(),
        ):
            with self.subTest(form=form, create_empty_token=create_empty_token, backend=backend):
                vocab = {"a": 1}
                model = bm25s.BM25(backend=backend, auto_compile=False)
                with self.assertRaises(IndexError):
                    model.index(input_form(form, [[1]], vocab), create_empty_token=create_empty_token, show_progress=False)
                assert vocab == {"a": 1}
                assert not hasattr(model, "scores")

    def test_gapped_vocab_keeps_valid_subset_and_rejects_unsafe_queries(self):
        for form, create_empty_token, backend, docs in product(
            ['tuple', 'object'],
            [True, False],
            backends(),
            [[[0], []], [[], []]],
        ):
            with self.subTest(form=form, create_empty_token=create_empty_token, backend=backend, docs=docs):
                vocab = {"a": 0, "gap": 2}
                model = bm25s.BM25(backend=backend, auto_compile=False)
                model.index(input_form(form, docs, vocab), create_empty_token=create_empty_token, show_progress=False)
                assert len(model.scores["indptr"]) == 3
                score = model.retrieve([["a"]], k=1, show_progress=False).scores[0, 0]
                assert score > 0 if docs[0] else score == 0
                with self.assertRaises(ValueError):
                    model.retrieve([["gap"]], k=1, show_progress=False)
                if create_empty_token:
                    assert vocab[""] == 3  # historical seed, not an additional score column
                    with self.assertRaises(ValueError):
                        model.retrieve([[""]], k=1, show_progress=False)

    def test_array_like_topk(self):
        for array_like in [[0.1, 0.4, 0.2], (0.1, 0.4, 0.2)]:
            with self.subTest(array_like=array_like):
                scores, indices = topk(array_like, 1, backend="numpy")
                np.testing.assert_array_equal(scores, [0.4])
                np.testing.assert_array_equal(indices, [1])

    def test_empty_topk_input_and_k(self):
        for scores in [[], (), np.empty(0, dtype=np.float32)]:
            with self.subTest(scores=scores):
                for k in (0, 3, np.int64(1)):
                    values, indices = topk(scores, k, backend="numpy")
                    assert values.shape == indices.shape == (0,)
                    assert values.dtype == np.asarray(scores).dtype
                with self.assertRaises(TypeError):
                    topk(scores, 1.5, backend="numpy")
                with self.assertRaises(ValueError):
                    topk(scores, -1, backend="numpy")

    def test_failed_build_preserves_existing_index(self):
        for form, method, backend in product(
            ['tokens', 'tuple', 'object'],
            ['bm25l', 'bm25+'],
            backends(),
        ):
            with self.subTest(form=form, method=method, backend=backend):
                model = FailingBM25(method=method, backend=backend, auto_compile=False)
                model.index([["world"], ["world", "hello", "hello"]], show_progress=False)
                before = {q: model.get_scores([q]).copy() for q in ("hello", "world", "")}
                before_aux = model.nonoccurrence_array
                before_vocab = dict(model.vocab_dict)
                before_scores = model.scores
                model.fail = True
                vocab = {}
                new = [[], []] if form == "tokens" else input_form(form, [[], []], vocab)
                with self.assertRaisesRegex(RuntimeError, "build failed"):
                    model.index(new, show_progress=False)
                assert vocab == {}
                assert model.nonoccurrence_array is before_aux
                assert model.scores is before_scores
                assert model.vocab_dict == before_vocab
                assert not hasattr(model, "_create_empty_token")
                for q, values in before.items():
                    np.testing.assert_array_equal(model.get_scores([q]), values)
                # A failed first build must not leave an orphan nonoccurrence array either.
                fresh = FailingBM25(method=method, backend=backend, auto_compile=False)
                fresh.fail = True
                with self.assertRaises(RuntimeError):
                    fresh.index(new, show_progress=False)
                assert not hasattr(fresh, "nonoccurrence_array")
                assert vocab == {}

    def test_tokenless_lifecycle(self):
        for backend, form, method, csc_backend in product(
            backends(),
            ['tokens', 'tuple', 'object'],
            ['lucene', 'atire', 'robertson', 'bm25l', 'bm25+'],
            ['numpy', 'scipy'],
        ):
            with self.subTest(backend=backend, form=form, method=method, csc_backend=csc_backend):
                with TemporaryDirectory() as tmp_path:
                    vocab = {}
                    docs = [[], [], []]
                    value = docs if form == "tokens" else input_form(form, docs, vocab)
                    model = bm25s.BM25(method=method, backend=backend, csc_backend=csc_backend, auto_compile=False)
                    model.index(value, show_progress=False)
                    original_indptr = model.scores["indptr"].copy()
                    original_vocab = dict(model.vocab_dict)
                    assert len(original_indptr) == 2
                    if method in ("bm25l", "bm25+"):
                        assert len(model.nonoccurrence_array) == 1
                    model.index(value, show_progress=False)
                    assert model.vocab_dict == original_vocab
                    np.testing.assert_array_equal(model.scores["indptr"], original_indptr)
                    if method in ("bm25l", "bm25+"):
                        assert len(model.nonoccurrence_array) == 1
                    before = model.retrieve([["missing"], [""]], k=2, show_progress=False)
                    np.testing.assert_array_equal(before.scores, np.zeros((2, 2)))
                    model.save(tmp_path, corpus=["", "", ""], show_progress=False)
                    for mmap in (False, True):
                        loaded = bm25s.BM25.load(tmp_path, mmap=mmap, load_corpus=True, verbosity=0, show_progress=False)
                        assert loaded.backend == backend
                        np.testing.assert_array_equal(loaded.scores["indptr"], original_indptr)
                        if method in ("bm25l", "bm25+"):
                            assert len(loaded.nonoccurrence_array) == 1
                        result = loaded.retrieve([["missing"], [""]], k=2, show_progress=False)
                        np.testing.assert_array_equal(result.scores, before.scores)
                        assert result.documents.shape == (2, 2)
                        for entry in result.documents.flat:
                            assert entry["text"] == "" and entry["id"] in range(3)

    def test_zero_documents_positive_k_rejected(self):
        for backend, create_empty_token in product(
            backends(),
            [True, False],
        ):
            with self.subTest(backend=backend, create_empty_token=create_empty_token):
                model = bm25s.BM25(backend=backend, auto_compile=False)
                model.index([], show_progress=False, create_empty_token=create_empty_token)
                with self.assertRaisesRegex(ValueError, "larger than"):
                    model.retrieve([["hello"]], k=1, show_progress=False)
                if create_empty_token:
                    result = model.retrieve([["hello"]], k=0, show_progress=False, backend_selection=backend)
                    assert result.documents.shape == result.scores.shape == (1, 0)

    @unittest.skipUnless(bm25s.NUMBA_AVAILABLE, "Numba not installed")
    def test_legacy_orphan_empty_id_errors_safely(self):
        with TemporaryDirectory() as tmp_path:
            model = bm25s.BM25(backend="numba", auto_compile=False)
            model.index([["hello"]], create_empty_token=False, show_progress=False)
            # Historical files could contain an empty id with no corresponding column.
            model.vocab_dict[""] = 1
            model.save(tmp_path, show_progress=False)
            for mmap in (False, True):
                loaded = bm25s.BM25.load(tmp_path, mmap=mmap, verbosity=0)
                assert loaded.retrieve([["hello"]], k=1, show_progress=False).scores[0, 0] > 0
                with self.assertRaisesRegex(ValueError, "outside the score matrix"):
                    loaded.retrieve([[""]], k=1, show_progress=False)

    def test_nonempty_saved_index_has_only_trailing_empty_column(self):
        for backend, form, method in product(
            backends(),
            ['tokens', 'tuple', 'object'],
            ['lucene', 'bm25l', 'bm25+'],
        ):
            with self.subTest(backend=backend, form=form, method=method):
                with TemporaryDirectory() as tmp_path:
                    texts = ["hello world", "world", ""]
                    def corpus():
                        if form == "tokens":
                            return [["hello", "world"], ["world"], []]
                        return input_form(form, [[0, 1], [1], []], {"hello": 0, "world": 1})
                    old = bm25s.BM25(backend=backend, method=method, auto_compile=False)
                    old.index(corpus(), create_empty_token=False, show_progress=False)
                    model = bm25s.BM25(backend=backend, method=method, auto_compile=False)
                    model.index(corpus(), show_progress=False)
                    np.testing.assert_array_equal(model.scores["indptr"][:-1], old.scores["indptr"])
                    assert model.scores["indptr"][-1] == old.scores["indptr"][-1]
                    for key in ("data", "indices"):
                        np.testing.assert_array_equal(model.scores[key], old.scores[key])
                    model.save(tmp_path, corpus=texts, show_progress=False)
                    for mmap in (False, True):
                        loaded = bm25s.BM25.load(tmp_path, mmap=mmap, load_corpus=True, verbosity=0, show_progress=False)
                        assert loaded.backend == backend
                        np.testing.assert_array_equal(loaded.get_scores(["world"]), old.get_scores(["world"]))
                        np.testing.assert_array_equal(loaded.get_scores([""]), np.zeros(3))
                        result = loaded.retrieve([["hello"]], k=1, show_progress=False)
                        assert result.documents[0, 0]["text"] == texts[0]

    def test_nested_index_keeps_complete_generation(self):
        class Nested(bm25s.BM25):
            phase = None
            def build_index_from_ids(self, unique_token_ids, corpus_token_ids, show_progress=True, leave_progress=False):
                if self.phase is None:
                    return super().build_index_from_ids(unique_token_ids, corpus_token_ids, show_progress, leave_progress)
                phase = self.phase
                self.phase = None
                if phase == "after":
                    super().build_index_from_ids(unique_token_ids, corpus_token_ids, show_progress, leave_progress)
                self.index([["inner", "tokens"]], show_progress=False)
                # An outer build may overwrite the auxiliary data even after
                # installation of the nested generation.
                if phase == "before":
                    super().build_index_from_ids(unique_token_ids, corpus_token_ids, show_progress, leave_progress)
                raise RuntimeError("outer failure")
        for phase, method, form in product(("before", "after", "without_super"), ("bm25l", "bm25+"), ("tokens", "tuple", "object")):
            with self.subTest(phase=phase, method=method, form=form):
                model = Nested(method=method, auto_compile=False)
                model.index([["other"], ["other", "old", "old"]], show_progress=False)
                model.phase = phase
                docs = [["outer"], ["outer"], ["outer"]] if form == "tokens" else input_form(form, [[0], [0], [0]], {"outer": 0})
                with self.assertRaisesRegex(RuntimeError, "outer failure"):
                    model.index(docs, show_progress=False)
                expected = bm25s.BM25(method=method, auto_compile=False)
                expected.index([["inner", "tokens"]], show_progress=False)
                assert model.vocab_dict == expected.vocab_dict
                np.testing.assert_array_equal(model.nonoccurrence_array, expected.nonoccurrence_array)
                for query in (["inner"], ["tokens"], [""]):
                    np.testing.assert_array_equal(model.get_scores(query), expected.get_scores(query))

    @unittest.skipUnless(bm25s.NUMBA_AVAILABLE, "Numba not installed")
    def test_large_ids_are_checked_before_native_cast(self):
        for invalid in (2**32, 2**32 + 1, 2**63 - 1, 2**64 + 1):
            with self.subTest(invalid=invalid):
                model = bm25s.BM25(backend="numba", auto_compile=False)
                model.index(([[0]], {"a": 0, "huge": invalid}), create_empty_token=False, show_progress=False)
                with self.assertRaisesRegex(ValueError, "outside the score matrix"):
                    model.retrieve([["huge"]], k=1, show_progress=False)
                assert model.retrieve([["a"]], k=1, show_progress=False).scores[0, 0] > 0

    def test_empty_topk_preserves_application_error(self):
        class Invalid:
            def __neg__(self):
                return self
            def __index__(self):
                raise TypeError("custom protocol error")
        with self.assertRaisesRegex(TypeError, "custom protocol error"):
            _topk_numpy(np.empty(0), Invalid(), True)
        with self.assertRaisesRegex(TypeError, "bad operand type for unary"):
            _topk_numpy(np.empty(0), None, True)

    def test_failed_outer_build_preserves_nested_shared_vocab(self):
        class Nested(bm25s.BM25):
            shared_vocab = None
            def build_index_from_ids(self, unique_token_ids, corpus_token_ids, show_progress=True, leave_progress=False):
                if self.shared_vocab is None:
                    return super().build_index_from_ids(unique_token_ids, corpus_token_ids, show_progress, leave_progress)
                vocab = self.shared_vocab
                self.shared_vocab = None
                self.index(([[0]], vocab), show_progress=False)
                raise RuntimeError("outer failure")
        vocab = {"inner": 0}
        model = Nested(method="bm25+", auto_compile=False)
        model.shared_vocab = vocab
        with self.assertRaisesRegex(RuntimeError, "outer failure"):
            model.index(([[0]], vocab), show_progress=False)
        assert model.vocab_dict is vocab
        assert vocab == {"inner": 0, "": 1}
        assert model.unique_token_ids_set == {0, 1}
        np.testing.assert_array_equal(model.get_scores([""]), [0])
