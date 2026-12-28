import errno
import mmap
import os
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import bm25s
from bm25s.utils.corpus import JsonlCorpus, change_extension, load_mmindex, save_mmindex


class TestCorpusTruncation(unittest.TestCase):
    """A zero-byte file must not load with a nonempty cached line index."""

    def setUp(self):
        temporary = tempfile.TemporaryDirectory()
        self.addCleanup(temporary.cleanup)
        self.directory = Path(temporary.name)
        self.path = self.directory / "corpus.jsonl"
        self.path.write_text('{"id":0}\n{"id":1}\n', encoding="utf-8")

    def test_constructor_rejects_truncated_file_with_saved_index(self):
        corpus = JsonlCorpus(self.path, show_progress=False, verbosity=0)
        self.addCleanup(corpus.close)
        self.assertEqual(len(corpus), 2)
        self.assertTrue(Path(change_extension(self.path, ".mmindex.json")).is_file())
        corpus.close()
        self.path.write_bytes(b"")

        with self.assertRaises(ValueError):
            reopened = JsonlCorpus(self.path, show_progress=False, verbosity=0)
            self.addCleanup(reopened.close)

    def test_reload_rejects_truncated_file_with_in_memory_index(self):
        corpus = JsonlCorpus(
            self.path, show_progress=False, save_index=False, verbosity=0
        )
        self.addCleanup(corpus.close)
        self.assertEqual(len(corpus), 2)
        corpus.close()
        self.path.write_bytes(b"")

        with self.assertRaises(ValueError):
            corpus.load()
        self.assertIsNone(corpus.file_obj)
        self.assertIsNone(corpus.mmap_obj)

    def test_bm25_load_rejects_truncated_corpus_with_saved_index(self):
        documents = ["alpha beta", "gamma delta"]
        tokens = bm25s.tokenize(documents, show_progress=False)
        model = bm25s.BM25(backend="numpy")
        model.index(tokens, show_progress=False)
        model.save(self.directory, corpus=documents, show_progress=False)

        corpus = JsonlCorpus(self.path, show_progress=False, verbosity=0)
        self.addCleanup(corpus.close)
        self.assertEqual(len(corpus), 2)
        corpus.close()
        self.path.write_bytes(b"")

        with self.assertRaises(ValueError):
            loaded = bm25s.BM25.load(
                self.directory, mmap=True, load_corpus=True, show_progress=False
            )
            self.addCleanup(loaded.corpus.close)


class TestPopulatedCorpus(unittest.TestCase):
    def test_reopen_after_adding_the_first_records(self):
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "corpus.jsonl"
            path.touch()
            corpus = JsonlCorpus(path, show_progress=False, verbosity=0)
            self.assertEqual(len(corpus), 0)
            corpus.close()

            path.write_text('{"id":1}\n{"id":2}\n', encoding="utf-8")
            reopened = JsonlCorpus(path, show_progress=False, verbosity=0)
            try:
                self.assertEqual(len(reopened), 2)
                self.assertEqual(reopened[1], {"id": 2})
                self.assertEqual(load_mmindex(path), reopened.mmindex)
            finally:
                reopened.close()

    def test_reload_after_adding_the_first_record_without_saving_index(self):
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "corpus.jsonl"
            path.touch()
            corpus = JsonlCorpus(path, show_progress=False, save_index=False, verbosity=0)
            corpus.close()
            path.write_text('{"title":"café"}', encoding="utf-8")
            corpus.load()
            try:
                self.assertEqual(len(corpus), 1)
                self.assertEqual(corpus[0], {"title": "café"})
                self.assertFalse(path.with_suffix(".mmindex.json").exists())
            finally:
                corpus.close()


class TestIndexRefresh(unittest.TestCase):
    def setUp(self):
        temp = tempfile.TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.path = Path(temp.name) / "data.jsonl"
        self.path.touch()
        self.index = self.path.with_suffix(".mmindex.json")
        self.corpus = JsonlCorpus(self.path, show_progress=False, verbosity=0)
        self.addCleanup(self.corpus.close)
        self.corpus.close()
        self.path.write_text('{"id":1}\n', encoding="utf-8")

    def test_old_instances_without_save_index_rebuild_in_memory(self):
        del self.corpus.save_index
        self.corpus.load()
        self.assertEqual(self.corpus[0], {"id": 1})
        self.assertEqual(load_mmindex(self.path), [])

    def test_only_an_empty_list_is_rebuilt(self):
        for value in (None, False, 0, "", {}):
            with self.subTest(value=value):
                self.corpus.mmindex = value
                self.corpus.load()
                self.assertIs(self.corpus.mmindex, value)
                self.assertEqual(load_mmindex(self.path), [])

    def test_failed_refresh_leaves_the_old_index_and_can_be_retried(self):
        for target in ("mmap.mmap", "json_functions.dumps", "os.replace"):
            with self.subTest(target=target):
                with patch("bm25s.utils.corpus." + target, side_effect=OSError("failure")):
                    with self.assertRaises(OSError):
                        self.corpus.load()
                self.assertEqual(self.corpus.mmindex, [])
                self.assertEqual(load_mmindex(self.path), [])
                self.assertIsNone(self.corpus.file_obj)
                self.assertIsNone(self.corpus.mmap_obj)
                self.assertEqual(set(self.path.parent.iterdir()), {self.path, self.index})
        self.corpus.load()
        self.assertEqual(load_mmindex(self.path), [0])

    @unittest.skipUnless(os.name == "posix" and os.geteuid() != 0, "requires Unix permissions")
    def test_refresh_cannot_replace_a_read_only_index(self):
        self.index.chmod(0o444)
        with self.assertRaises(PermissionError):
            self.corpus.load()
        self.assertEqual(load_mmindex(self.path), [])
        self.corpus.save_index = False
        self.corpus.load()
        self.assertEqual(self.corpus[0], {"id": 1})
        self.assertEqual(load_mmindex(self.path), [])

    @unittest.skipUnless(os.name == "posix", "requires Unix file links")
    def test_refresh_follows_a_relative_symlink(self):
        target = self.index.rename(self.index.with_name("shared.json"))
        self.index.symlink_to(target.name)
        self.corpus.load()
        self.assertTrue(self.index.is_symlink())
        self.assertEqual(target.read_text(), "[0]")
        self.assertEqual(load_mmindex(self.path), [0])

    @unittest.skipUnless(os.name == "posix", "requires Unix file links")
    def test_refresh_updates_both_hard_links(self):
        other = self.path.with_name("other.jsonl")
        alias = other.with_suffix(".mmindex.json")
        os.link(self.index, alias)
        self.corpus.load()
        self.assertTrue(self.index.samefile(alias))
        self.assertEqual(load_mmindex(other), [0])

    @unittest.skipUnless(os.name == "posix", "requires Unix permissions")
    def test_deleted_index_is_recreated_with_normal_creation_permissions(self):
        mode = self.index.stat().st_mode
        self.index.unlink()
        self.corpus.load()
        self.assertEqual(self.index.stat().st_mode, mode)
        self.assertEqual(load_mmindex(self.path), [0])

    @unittest.skipUnless(os.name == "posix", "requires Unix file links")
    def test_direct_save_and_refresh_share_hardlink_lock(self):
        other = self.path.with_name("other.jsonl")
        os.link(self.index, other.with_suffix(".mmindex.json"))
        from bm25s.utils import corpus

        with patch.object(corpus, "_lock_shared_index", wraps=corpus._lock_shared_index) as lock:
            self.corpus.load()
            save_mmindex([0, 999], other)
        self.assertEqual([call.kwargs["writing"] for call in lock.call_args_list], [True, True])
        self.assertTrue(self.index.samefile(other.with_suffix(".mmindex.json")))
        self.assertEqual(load_mmindex(self.path), [0, 999])
        self.assertEqual(load_mmindex(other), [0, 999])

    @unittest.skipUnless(os.name == "posix", "requires Unix file links")
    def test_failed_rollback_truncates_partial_tail(self):
        os.link(self.index, self.path.with_name("alias.json"))
        self.path.write_text('{"id":1}\n{"id":2}\n{"id":3}\n')
        original_open = open

        def short_write(file, mode, **kwargs):
            stream = original_open(file, mode, **kwargs)
            if mode == "r+b":
                write = stream.write

                def fail(data):
                    write(data[:5])
                    raise OSError(errno.ENOSPC, "disk full")

                stream.write = fail
            return stream

        with patch("bm25s.utils.corpus.open", side_effect=short_write):
            with self.assertRaises(OSError):
                self.corpus.load()
        self.assertEqual(load_mmindex(self.path), [])
        reopened = JsonlCorpus(self.path, show_progress=False, verbosity=0)
        self.addCleanup(reopened.close)
        self.assertEqual(reopened[2], {"id": 3})

    def test_regular_short_write_preserves_old_index(self):
        self.path.write_text('{"id":1}\n' * 4)
        original = os.fdopen

        def short_output(fd, *args, **kwargs):
            stream = original(fd, *args, **kwargs)
            write = stream.write
            stream.write = lambda data: write(data[:5])
            return stream

        with patch("bm25s.utils.corpus.os.fdopen", side_effect=short_output):
            with self.assertRaises(OSError):
                self.corpus.load()
        self.assertEqual(load_mmindex(self.path), [])
        self.assertEqual(set(self.path.parent.iterdir()), {self.path, self.index})
        self.corpus.load()
        self.assertEqual(len(self.corpus), 4)

    @unittest.skipUnless(os.name == "posix", "requires Unix file links")
    def test_failed_restore_retains_a_verified_backup(self):
        other = self.path.with_name("alias.jsonl")
        alias = other.with_suffix(".mmindex.json")
        os.link(self.index, alias)
        self.path.write_text('{"id":1}\n' * 4)
        original = open
        write = os.write

        def short_update(file, mode, **kwargs):
            stream = original(file, mode, **kwargs)
            if mode == "r+b":
                stream.write = lambda data: write(stream.fileno(), data[:5])
            return stream

        for size in (0, 2):
            with self.subTest(size=size):
                save_mmindex([0], self.path)
                previous = self.index.read_bytes()
                with patch("bm25s.utils.corpus.open", side_effect=short_update):
                    with patch("os.write", side_effect=lambda fd, data: write(fd, data[:size])):
                        with self.assertRaises(OSError) as error:
                            self.corpus.load()
                backup, = self.path.parent.glob(".mmindex-backup-*")
                self.assertIn(str(backup), str(error.exception))
                self.assertEqual(backup.read_bytes(), previous)
                damaged = self.index.read_bytes()
                with self.assertRaisesRegex(OSError, "recovery pending"):
                    load_mmindex(other)
                with self.assertRaisesRegex(OSError, "recovery pending"):
                    save_mmindex([], other)
                for _ in range(2):
                    with self.assertRaises(OSError) as retry:
                        self.corpus.load()
                    self.assertIn(str(backup), str(retry.exception))
                    self.assertEqual(list(self.path.parent.glob(".mmindex-backup-*")), [backup])
                    self.assertEqual(backup.read_bytes(), previous)
                    self.assertEqual(alias.read_bytes(), damaged)
                self.index.write_bytes(backup.read_bytes())
                backup.unlink()
                self.assertTrue(self.index.samefile(alias))
                self.assertEqual(load_mmindex(self.path), [0])
        self.corpus.load()
        self.assertEqual(len(self.corpus), 4)
        self.assertEqual(list(self.path.parent.glob(".mmindex-backup-*")), [])

    @unittest.skipUnless(hasattr(os, "mkfifo"), "requires named pipes")
    def test_refresh_rejects_a_nonregular_index(self):
        self.index.unlink()
        os.mkfifo(self.index)
        with self.assertRaises(OSError):
            self.corpus.load()
        self.assertTrue(self.index.is_fifo())

    @unittest.skipUnless(os.name == "posix", "requires replacing a mapped file")
    def test_rebuild_uses_open_corpus_handle(self):
        replacement = self.path.with_name("new.jsonl")
        replacement.write_text('{"id":2}\n{"id":3}\n')
        original_mmap = mmap.mmap

        def replace_after_mapping(*args, **kwargs):
            mapped = original_mmap(*args, **kwargs)
            replacement.replace(self.path)
            return mapped

        with patch("bm25s.utils.corpus.mmap.mmap", side_effect=replace_after_mapping):
            self.corpus.load()
        self.assertEqual(len(self.corpus), 1)
        self.assertEqual(self.corpus[0], {"id": 1})
        with self.assertRaises(IndexError):
            self.corpus[1]
        self.assertEqual(load_mmindex(self.path), [])

    def test_readers_see_the_previous_index_until_the_new_one_is_ready(self):
        def serialize(offsets):
            self.assertEqual(load_mmindex(self.path), [])
            return "[0]"

        self.index.chmod(0o640)
        original_mode = self.index.stat().st_mode
        with patch("bm25s.utils.corpus.json_functions.dumps", side_effect=serialize):
            self.corpus.load()
        self.assertEqual(load_mmindex(self.path), [0])
        self.assertEqual(self.index.stat().st_mode, original_mode)


if __name__ == "__main__":
    unittest.main()
