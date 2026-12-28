import os
import shutil
from pathlib import Path
import unittest
import tempfile
import unittest.mock
import Stemmer  # optional: for stemming
import json

import bm25s
from bm25s.utils import json_functions

class TestUtilsCorpus(unittest.TestCase):
    def setUp(self):
        # let's test the functions
        # random jsonl file
        self.tmpdirname = tempfile.mkdtemp()
        file = os.path.join(self.tmpdirname, "file.jsonl")
        self.file = file
        # content is random uuids
        import uuid

        self.strings = []

        with open(file, "w") as f:
            for i in range(500):
                s = str(json.dumps({"uuid": str(uuid.uuid4())})) + "\n"
                self.strings.append(s)
                f.write(s)

    # hide orjson from importable
    def test_load_and_save_mmindex(self):
        import bm25s

        try:
            import orjson
        except ImportError:
            self.fail("orjson is not installed")

        file = self.file
        mmindex = bm25s.utils.corpus.find_newline_positions(file)
        bm25s.utils.corpus.save_mmindex(mmindex, file)

        # read the first line
        mmindex = bm25s.utils.corpus.load_mmindex(file)
        
        for i in range(500):
            self.assertEqual(bm25s.utils.corpus.get_line(file, i, mmindex), self.strings[i])
    
    @unittest.mock.patch("bm25s.utils.json_functions.dumps", json_functions.dumps_with_builtin)
    @unittest.mock.patch("bm25s.utils.json_functions.loads", json.loads)
    def test_load_and_save_mmindex_no_orjson(self):
        self.assertEqual(json_functions.dumps_with_builtin, json_functions.dumps)
        self.assertEqual(json_functions.loads, json.loads)
        self.test_load_and_save_mmindex()
    
    def tearDown(self):
        # remove the temp dir with rmtree
        shutil.rmtree(self.tmpdirname)

class TestJsonlCorpusConcurrentReads(unittest.TestCase):
    def test_invalid_byte_offsets_raise_value_error(self):
        from bm25s.utils.corpus import JsonlCorpus

        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "corpus.jsonl"
            path.write_bytes(b'{"id": 0}\n{"id": 1}\n')
            corpus = JsonlCorpus(path, show_progress=False, verbosity=0)
            try:
                for offset in (-len(b'{"id": 1}\n'), -1_000_000, path.stat().st_size + 1):
                    with self.subTest(offset=offset):
                        corpus.mmindex[0] = offset
                        with self.assertRaisesRegex(ValueError, "^seek out of range$"):
                            corpus[0]
            finally:
                corpus.close()

    def test_shared_get_line_does_not_move_cursor(self):
        import mmap
        from bm25s.utils.corpus import get_line

        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "corpus.jsonl"
            first = b'{"id": 0}\n'
            second = b'{"id": 1}\n'
            path.write_bytes(first + second)
            with path.open("rb") as file, mmap.mmap(file.fileno(), 0, access=mmap.ACCESS_READ) as mapping:
                mapping.seek(1)
                line = get_line(path, 1, [0, len(first)], file_obj=file, mmap_obj=mapping)
                self.assertEqual(line, second.decode())
                self.assertEqual(mapping.tell(), 1)
                with self.assertRaisesRegex(ValueError, "^seek out of range$"):
                    get_line(path, 0, [-1], file_obj=file, mmap_obj=mapping)

    def test_shared_get_line_accepts_native_integer_offsets(self):
        import mmap
        from bm25s.utils.corpus import get_line

        class Offset:
            def __index__(self):
                return 0

        class IntOffset(int):
            def __ge__(self, other):
                raise AssertionError("offset must be converted before comparisons")

        with tempfile.TemporaryFile() as file:
            file.write(b"first\nsecond")
            file.flush()
            with mmap.mmap(file.fileno(), 0, access=mmap.ACCESS_READ) as mapping:
                for offset in (Offset(), IntOffset(0)):
                    self.assertEqual(get_line(None, 0, [offset], mmap_obj=mapping), "first\n")
                for offset in (-2**100, 2**100):
                    with self.assertRaises(OverflowError):
                        get_line(None, 0, [offset], mmap_obj=mapping)
                with self.assertRaises(TypeError):
                    get_line(None, 0, [1.0], mmap_obj=mapping)
                self.assertEqual(get_line(None, 0, [len(mapping)], mmap_obj=mapping), "")

    def test_concurrent_getitem_returns_requested_document(self):
        """Shared-mmap reads must not race on the cursor (issue #203)."""
        import sys
        from concurrent.futures import ThreadPoolExecutor
        from bm25s.utils.corpus import JsonlCorpus

        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "corpus.jsonl"
            n = 100
            path.write_text(
                "".join(json.dumps({"id": i}) + "\n" for i in range(n)),
                encoding="utf-8",
            )
            corpus = JsonlCorpus(path, show_progress=False, verbosity=0)
            interval = sys.getswitchinterval()
            try:
                sys.setswitchinterval(1e-6)
                with ThreadPoolExecutor(8) as pool:
                    results = list(
                        pool.map(lambda i: corpus[i % n]["id"], range(5000))
                    )
                mismatches = sum(got != (i % n) for i, got in enumerate(results))
                self.assertEqual(
                    mismatches,
                    0,
                    f"concurrent JsonlCorpus reads returned wrong documents "
                    f"({mismatches} mismatches)",
                )
            finally:
                sys.setswitchinterval(interval)
                corpus.close()


if __name__ == "__main__":
    unittest.main()
