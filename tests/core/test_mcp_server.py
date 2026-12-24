import contextlib
import importlib.util
import io
import tempfile
import unittest

import bm25s


@unittest.skipUnless(importlib.util.find_spec("mcp"), "needs the mcp extra")
class TestMCPServer(unittest.TestCase):
    def test_server_starts_without_writing_to_stdout(self):
        corpus = ["a cat sleeps", "a dog runs"]
        retriever = bm25s.BM25(corpus=corpus)
        retriever.index(bm25s.tokenize(corpus, show_progress=False), show_progress=False)

        with tempfile.TemporaryDirectory() as index_dir:
            retriever.save(index_dir, corpus=corpus)
            stdout = io.StringIO()
            with contextlib.redirect_stdout(stdout):
                from bm25s.mcp.server import create_mcp_server

                server = create_mcp_server(index_dir)

        self.assertEqual(server.name, "bm25s")
        self.assertEqual(stdout.getvalue(), "")


if __name__ == "__main__":
    unittest.main()
