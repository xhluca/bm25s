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

    def test_resave_lazy_corpus(self):
        # A truncated mmap can terminate the interpreter with SIGBUS.
        script = """
import sys
import bm25s
loaded = bm25s.BM25.load(sys.argv[1], mmap=True, load_corpus=True)
loaded.save(sys.argv[1], show_progress=False)
"""
        subprocess.run([sys.executable, "-c", script, str(self.path)], check=True)
        restored = bm25s.BM25.load(self.path, load_corpus=True)
        self.assertEqual([doc["text"] for doc in restored.corpus], self.docs)

    def test_serialization_failure_preserves_index(self):
        loaded = bm25s.BM25.load(self.path, mmap=True)
        before = {p: p.read_bytes() for p in self.path.iterdir()}
        with self.assertRaisesRegex(TypeError, "Document at index 1"):
            loaded.save(
                self.path, corpus=["new", {"bad": object()}],
                raise_on_serialization_error=True, show_progress=False,
            )
        self.assertEqual({p: p.read_bytes() for p in self.path.iterdir()}, before)
