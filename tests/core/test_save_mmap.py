import os
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

import bm25s


class TestSaveMmap(unittest.TestCase):
    def setUp(self):
        temp = tempfile.TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.path = Path(temp.name)
        self.docs = ["oak tree", "pine tree", "oak oak"]
        self.index = bm25s.BM25()
        self.index.index([doc.split() for doc in self.docs], show_progress=False)
        self.index.save(self.path, corpus=self.docs, show_progress=False)

    def test_resave(self):
        updated = [doc.upper() for doc in self.docs]
        for mmap, inplace in [(False, True), (True, False), (True, True)]:
            with self.subTest(mmap=mmap, inplace=inplace):
                source = self.path / f"index-{mmap}-{inplace}"
                self.index.save(source)
                target = source if inplace else self.path / "copy"
                loaded = bm25s.BM25.load(source, mmap=mmap)
                for _ in range(2):
                    loaded.save(target, corpus=updated, show_progress=False)
                restored = bm25s.BM25.load(target, load_corpus=True)
                self.assertEqual([doc["text"] for doc in restored.corpus], updated)
                for index in (loaded, restored):
                    self.assertEqual(
                        index.get_scores(["oak"]).tolist(),
                        self.index.get_scores(["oak"]).tolist(),
                    )

    def assert_saved(self, path, texts):
        for mmap in (False, True):
            restored = bm25s.BM25.load(path, mmap=mmap, load_corpus=True)
            self.assertEqual([doc["text"] for doc in restored.corpus], texts)
            self.assertEqual(
                restored.get_scores(["oak"]).tolist(),
                self.index.get_scores(["oak"]).tolist(),
            )

    def make_read_only(self, path, mode):
        self.addCleanup(path.chmod, path.stat().st_mode)
        path.chmod(mode)
        if os.access(path, os.W_OK):
            self.skipTest("permissions are not enforced")

    def resave_lazy(self, source, target, state="open", corpus="attached"):
        # A truncated mmap can terminate the interpreter with SIGBUS or hang it.
        script = """
import os
import sys
import bm25s
source, target, state, corpus = sys.argv[1:]
loaded = bm25s.BM25.load(source, mmap=True, load_corpus=True)
supplied = None
if state == "closed":
    loaded.corpus.close()
if state == "relinked":
    os.replace(source + "-next", source)
if corpus == "supplied":
    supplied, loaded.corpus = loaded.corpus, None
loaded.save(target, corpus=supplied, show_progress=False)
"""
        command = [sys.executable, "-c", script, str(source), str(target), state, corpus]
        subprocess.run(command, check=True, timeout=60)

    def test_resave_lazy_corpus(self):
        for state in ("open", "closed"):
            for corpus in ("attached", "supplied"):
                with self.subTest(state=state, corpus=corpus):
                    path = self.path / f"{state}-{corpus}"
                    self.index.save(path, corpus=self.docs, show_progress=False)
                    self.resave_lazy(path, path, state, corpus)
                    self.assert_saved(path, self.docs)

    def test_resave_through_links(self):
        names = ("data.csc.index.npy", "corpus.jsonl")
        for link in (os.symlink, os.link):
            with self.subTest(link=link.__name__):
                source = self.path / f"{link.__name__}-source"
                target = self.path / f"{link.__name__}-target"
                for path in (source, target):
                    self.index.save(path, corpus=self.docs, show_progress=False)
                for name in names:
                    (target / name).unlink()
                    try:
                        link(source / name, target / name)
                    except OSError as exc:
                        self.skipTest(str(exc))
                self.resave_lazy(source, target)
                for path in (source, target):
                    self.assert_saved(path, self.docs)
                for name in names:
                    self.assertEqual((target / name).is_symlink(), link is os.symlink)

    def test_resave_after_moving_directory(self):
        source, target = self.path / "before", self.path / "after"
        self.index.save(source)
        loaded = bm25s.BM25.load(source, mmap=True)
        source.rename(target)
        loaded.save(target, corpus=self.docs, show_progress=False)
        self.assert_saved(target, self.docs)

    def test_resave_after_old_path_is_reused(self):
        source, target = self.path / "before", self.path / "after"
        self.index.save(source)
        loaded = bm25s.BM25.load(source, mmap=True)
        source.rename(target)
        self.index.save(source)
        loaded.save(target, corpus=self.docs, show_progress=False)
        self.assert_saved(target, self.docs)

    def test_resave_after_link_is_repointed(self):
        source, target, other = (self.path / name for name in ("current", "v1", "v2"))
        for path in (target, other):
            self.index.save(path, corpus=self.docs, show_progress=False)
        try:
            source.symlink_to(target, target_is_directory=True)
            (self.path / "current-next").symlink_to(other, target_is_directory=True)
        except OSError as exc:
            self.skipTest(str(exc))
        self.resave_lazy(source, target, state="relinked")
        for path in (target, other):
            self.assert_saved(path, self.docs)

    def test_unmapped_files_are_written_in_place(self):
        updated = ["a longer text", "b", "c"]
        for mmap in (None, False, True):
            with self.subTest(mmap=mmap):
                target = self.path / f"copy-{mmap}"
                self.index.save(target, corpus=self.docs, show_progress=False)
                shared = self.path / f"shared-{mmap}.npy"
                (target / "data.csc.index.npy").replace(shared)
                try:
                    (target / "data.csc.index.npy").symlink_to(shared)
                except OSError as exc:
                    self.skipTest(str(exc))
                before = {p: p.stat().st_ino for p in target.iterdir()}
                index = self.index
                if mmap is not None:
                    index = bm25s.BM25.load(self.path, mmap=mmap, load_corpus=True)
                self.make_read_only(target, 0o555)
                index.save(target, corpus=updated, show_progress=False)
                self.assertEqual({p: p.stat().st_ino for p in target.iterdir()}, before)
                self.assertTrue((target / "data.csc.index.npy").is_symlink())
                self.assert_saved(target, updated)

    def test_refuses_to_overwrite_own_mapping(self):
        name = "data.csc.index.npy"
        (self.path / name).chmod(0o640)
        for path, mode in ((self.path, 0o555), (self.path / name, 0o440)):
            with self.subTest(path=path.name):
                before = {p: p.read_bytes() for p in self.path.iterdir()}
                loaded = bm25s.BM25.load(self.path, mmap=True)
                original = path.stat().st_mode
                self.make_read_only(path, mode)
                with self.assertRaises(PermissionError):
                    loaded.save(self.path, corpus=["new"] * 3, show_progress=False)
                self.assertEqual({p: p.read_bytes() for p in self.path.iterdir()}, before)
                path.chmod(original)
        loaded.save(self.path, corpus=self.docs, show_progress=False)
        self.assertEqual((self.path / name).stat().st_mode & 0o777, 0o640)
        self.assert_saved(self.path, self.docs)
