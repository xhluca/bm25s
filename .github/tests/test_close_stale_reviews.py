from datetime import date
import importlib.util
from pathlib import Path
import unittest

spec = importlib.util.spec_from_file_location(
    "close_stale_reviews", Path(__file__).resolve().parents[1] / "scripts/close_stale_reviews.py"
)
stale = importlib.util.module_from_spec(spec)
spec.loader.exec_module(stale)

TODAY = date(2026, 12, 2)  # cutoff: 2026-11-02
REPO = "o/r"
HEAD = "f" * 40


def review(state, when, user="maint", assoc="COLLABORATOR", sha=HEAD):
    return {"state": state, "submitted_at": when, "user": {"login": user}, "author_association": assoc,
            "commit_id": sha}


class FakeGitHub:
    def __init__(self, reviews=(), issue_comments=(), review_comments=()):
        self.data = {
            "/repos/o/r/pulls/7/reviews": list(reviews),
            "/repos/o/r/issues/7/comments": list(issue_comments),
            "/repos/o/r/pulls/7/comments": list(review_comments),
        }
        self.writes = []

    def __call__(self, path, payload=None, method=None):
        if payload is not None:
            self.writes.append((path, payload, method))
            if method == "POST" and path.endswith("/comments"):
                self.data["/repos/o/r/issues/7/comments"].append({"body": payload["body"], "user": {"login": "bot"}})
            return {}
        if path.startswith("/repos/o/r/labels/"):
            return {"name": "stale-changes-requested"}
        return self.data[path.split("?")[0]]


def comment(when, user="author", body="x"):
    return {"created_at": when, "user": {"login": user}, "body": body}


PR = {"number": 7, "user": {"login": "author"}, "draft": False, "labels": [], "head": {"sha": HEAD}}
OLD_REQUEST = review("CHANGES_REQUESTED", "2026-10-01T10:00:00Z")


class CloseStaleReviewsTest(unittest.TestCase):
    def run_pr(self, fake, pr=PR, dry_run=False):
        return stale.process_pr(REPO, pr, TODAY, dry_run, fake)

    def test_closes_ignored_request_with_explanation(self):
        fake = FakeGitHub(reviews=[OLD_REQUEST])
        self.assertTrue(self.run_pr(fake).startswith("CLOSED"))
        (label_path, label, label_method), (comment_path, body, method), (pr_path, state, state_method) = fake.writes
        self.assertEqual((label_path, label, label_method),
                         ("/repos/o/r/issues/7/labels", {"labels": ["stale-changes-requested"]}, "POST"))
        self.assertEqual((comment_path, method), ("/repos/o/r/issues/7/comments", "POST"))
        self.assertIn("@maint", body["body"])
        self.assertIn("open a new pull request", body["body"])
        self.assertIn(stale.MARKER, body["body"])
        self.assertIn("f" * 40, body["body"])
        self.assertIn("@author", body["body"])
        self.assertEqual((pr_path, state, state_method), ("/repos/o/r/pulls/7", {"state": "closed"}, "PATCH"))

    def test_dry_run_changes_nothing(self):
        fake = FakeGitHub(reviews=[OLD_REQUEST])
        self.assertTrue(self.run_pr(fake, dry_run=True).startswith("WOULD CLOSE"))
        self.assertEqual(fake.writes, [])

    def test_recent_request_is_kept(self):
        fake = FakeGitHub(reviews=[review("CHANGES_REQUESTED", "2026-11-20T10:00:00Z")])
        self.assertIn("under a month", self.run_pr(fake))
        self.assertEqual(fake.writes, [])

    def test_month_boundary_is_inclusive(self):
        fake = FakeGitHub(reviews=[review("CHANGES_REQUESTED", "2026-11-02T23:00:00Z")])
        self.assertTrue(self.run_pr(fake).startswith("CLOSED"))
        fake = FakeGitHub(reviews=[review("CHANGES_REQUESTED", "2026-11-03T00:00:00Z")])
        self.assertIn("under a month", self.run_pr(fake))

    def test_new_commits_stop_the_clock_until_the_next_request(self):
        pushed = dict(PR, head={"sha": "b" * 40})
        fake = FakeGitHub(reviews=[OLD_REQUEST])
        self.assertEqual(self.run_pr(fake, pushed), "no outstanding change request on the current commit")
        self.assertEqual(fake.writes, [])

    def test_author_comment_review_comment_keep_pr(self):
        for key in ("issue_comments", "review_comments"):
            fake = FakeGitHub(reviews=[OLD_REQUEST], **{key: [comment("2026-10-10T00:00:00Z")]})
            self.assertIn("author responded", self.run_pr(fake))
            self.assertEqual(fake.writes, [])

    def test_other_peoples_comments_do_not_keep_pr(self):
        fake = FakeGitHub(reviews=[OLD_REQUEST], issue_comments=[comment("2026-11-25T00:00:00Z", user="reviewer-bot")])
        self.assertTrue(self.run_pr(fake).startswith("CLOSED"))

    def test_later_review_by_same_maintainer_overrides(self):
        for state in ("APPROVED", "DISMISSED"):
            fake = FakeGitHub(reviews=[OLD_REQUEST, review(state, "2026-10-20T00:00:00Z")])
            self.assertEqual(self.run_pr(fake), "no outstanding change request on the current commit")

    def test_comment_review_does_not_clear_request(self):
        fake = FakeGitHub(reviews=[OLD_REQUEST, review("COMMENTED", "2026-10-20T00:00:00Z")])
        self.assertTrue(self.run_pr(fake).startswith("CLOSED"))

    def test_other_maintainer_still_requesting_blocks_approval_by_one(self):
        fake = FakeGitHub(reviews=[OLD_REQUEST, review("APPROVED", "2026-10-20T00:00:00Z", user="other")])
        self.assertTrue(self.run_pr(fake).startswith("CLOSED"))

    def test_request_from_non_maintainer_is_ignored(self):
        fake = FakeGitHub(reviews=[review("CHANGES_REQUESTED", "2026-10-01T00:00:00Z", assoc="CONTRIBUTOR")])
        self.assertEqual(self.run_pr(fake), "no outstanding change request on the current commit")

    def test_rereview_of_unchanged_code_does_not_restart_the_clock(self):
        fake = FakeGitHub(reviews=[OLD_REQUEST, review("CHANGES_REQUESTED", "2026-11-20T00:00:00Z")])
        self.assertEqual(self.run_pr(fake), "CLOSED (changes requested 2026-10-01, no author activity since)")

    def test_rereview_after_new_commits_restarts_the_clock(self):
        pushed = dict(PR, head={"sha": "b" * 40})
        for when, outcome in (("2026-11-20", "change request from 2026-11-20 is under a month old"),
                              ("2026-10-20", "CLOSED (changes requested 2026-10-20, no author activity since)")):
            fake = FakeGitHub(reviews=[OLD_REQUEST, review("CHANGES_REQUESTED", when + "T00:00:00Z", sha="b" * 40)])
            self.assertEqual(self.run_pr(fake, pushed), outcome)

    def test_request_on_an_outdated_commit_does_not_restart_the_clock(self):
        fake = FakeGitHub(reviews=[OLD_REQUEST, review("CHANGES_REQUESTED", "2026-11-20T00:00:00Z", sha="b" * 40)])
        self.assertTrue(self.run_pr(fake).startswith("CLOSED (changes requested 2026-10-01"))

    def test_rereview_after_author_reply_restarts_the_clock(self):
        reply = [comment("2026-10-10T00:00:00Z")]
        fake = FakeGitHub(reviews=[OLD_REQUEST, review("CHANGES_REQUESTED", "2026-11-20T00:00:00Z")], issue_comments=reply)
        self.assertIn("2026-11-20 is under a month", self.run_pr(fake))
        fake = FakeGitHub(reviews=[OLD_REQUEST, review("CHANGES_REQUESTED", "2026-10-12T00:00:00Z")], issue_comments=reply)
        self.assertTrue(self.run_pr(fake).startswith("CLOSED (changes requested 2026-10-12"))

    def test_request_after_approval_restarts_the_clock(self):
        fake = FakeGitHub(reviews=[OLD_REQUEST, review("APPROVED", "2026-10-20T00:00:00Z"),
                                   review("CHANGES_REQUESTED", "2026-11-20T00:00:00Z")])
        self.assertIn("under a month", self.run_pr(fake))

    def test_new_request_by_another_maintainer_restarts_the_clock(self):
        fake = FakeGitHub(reviews=[OLD_REQUEST, review("CHANGES_REQUESTED", "2026-11-20T00:00:00Z", user="other")])
        self.assertIn("under a month", self.run_pr(fake))

    def test_latest_author_activity_counts(self):
        fake = FakeGitHub(reviews=[review("CHANGES_REQUESTED", "2026-10-10T00:00:00Z")],
                          issue_comments=[comment("2026-10-05T00:00:00Z"), comment("2026-11-25T00:00:00Z")])
        self.assertIn("author responded", self.run_pr(fake))
        self.assertEqual(fake.writes, [])

    def test_activity_at_the_request_time_does_not_restart_the_clock(self):
        fake = FakeGitHub(reviews=[OLD_REQUEST, review("CHANGES_REQUESTED", "2026-11-20T00:00:00Z")],
                          issue_comments=[comment("2026-10-01T10:00:00Z")])
        self.assertTrue(self.run_pr(fake).startswith("CLOSED (changes requested 2026-10-01"))

    def test_draft_and_keep_open_label_are_skipped(self):
        fake = FakeGitHub(reviews=[OLD_REQUEST])
        self.assertIn("draft", self.run_pr(fake, dict(PR, draft=True)))
        self.assertIn("keep-open", self.run_pr(fake, dict(PR, labels=[{"name": "keep-open"}])))
        self.assertEqual(fake.writes, [])

    def test_no_second_comment_when_a_previous_close_failed(self):
        fake = FakeGitHub(reviews=[OLD_REQUEST], issue_comments=[comment("2026-12-01T00:00:00Z", user="bot", body=stale.MARKER)])
        self.assertTrue(self.run_pr(fake).startswith("CLOSED"))
        self.assertEqual([w[0].rsplit("/", 1)[-1] for w in fake.writes], ["labels", "7"])

    def test_month_arithmetic(self):
        self.assertEqual(stale.months_before(date(2026, 3, 31), 1), date(2026, 2, 28))
        self.assertEqual(stale.months_before(date(2026, 1, 15), 1), date(2025, 12, 15))


if __name__ == "__main__":
    unittest.main()
