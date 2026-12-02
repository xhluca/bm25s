from pathlib import Path
import sys
import unittest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
import list_salvage_prs as salvage  # noqa: E402


def fake(path, payload=None, method=None):
    if "/issues?" in path:
        return [{"number": 9, "pull_request": {}}, {"number": 3}]
    if path.endswith("/pulls/9"):
        return {"title": "Fix x", "user": {"login": "ann"}, "html_url": "https://github.com/o/r/pull/9",
                "head": {"sha": "a" * 40}}
    return [
        {"sha": "1" * 40, "commit": {"message": "first\n\nbody", "author": {"name": "Ann", "email": "ann@x.io"}}},
        {"sha": "2" * 40, "commit": {"message": "second", "author": {"name": "Ann", "email": "ann@x.io"}}},
        {"sha": "3" * 40, "commit": {"message": "third", "author": {"name": "Bo", "email": "bo@x.io"}}},
    ]


class SalvageReportTest(unittest.TestCase):
    def test_report_has_fetch_commits_and_unique_trailers(self):
        text = salvage.salvage_report("o/r", fake)
        self.assertIn("## #9 Fix x", text)
        self.assertNotIn("#3", text)  # plain issues are not PRs
        self.assertIn("git fetch origin refs/pull/9/head:salvage/pr-9", text)
        self.assertIn("1111111111 first", text)
        self.assertEqual(text.count("Co-authored-by: Ann <ann@x.io>"), 1)
        self.assertIn("Co-authored-by: Bo <bo@x.io>", text)

    def test_empty(self):
        self.assertIn("No closed PRs", salvage.salvage_report("o/r", lambda *a, **k: []))


if __name__ == "__main__":
    unittest.main()
