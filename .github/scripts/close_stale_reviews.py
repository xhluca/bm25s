"""Close pull requests whose requested changes were ignored for a month.

A PR is closed when all of these hold:
  * it is open and not a draft, and has no `keep-open` label;
  * a maintainer (owner, member or collaborator) has an outstanding "changes requested" review
    (their latest approve/request-changes review is the request, and it was not dismissed);
  * that request is at least one calendar month old, counted from the reviewer's first request
    on the current commit;
  * the PR author has done nothing since that request: no new commit, comment or review.

A new review after new commits (or after an author reply) restarts the month. Re-reviews of
unchanged code and other people's comments do not. The bot (GITHUB_TOKEN) explains why it closes the
PR and invites the author to open a new one. Closed PRs get the `stale-changes-requested` label
and the comment records the author and head commit, so the work can be salvaged later with
attribution (see list_salvage_prs.py). Set DRY_RUN=1 to report without changing anything.
"""
import calendar
from datetime import date, datetime, timezone
import json
import os
import urllib.error
import urllib.request

MARKER = "<!-- bm25s-stale-changes-requested -->"
KEEP_OPEN_LABEL = "keep-open"
STALE_LABEL = "stale-changes-requested"
STALE_LABEL_COLOR = "d4c5f9"
STALE_LABEL_DESCRIPTION = "Closed automatically: requested changes ignored for a month. Salvage later, keep attribution."
MAINTAINER_ASSOCIATIONS = {"OWNER", "MEMBER", "COLLABORATOR"}
DECISIVE = {"APPROVED", "CHANGES_REQUESTED", "DISMISSED"}


def months_before(day, months):
    year, month = divmod(day.year * 12 + day.month - 1 - months, 12)
    return date(year, month + 1, min(day.day, calendar.monthrange(year, month + 1)[1]))


def parse_time(value):
    return datetime.fromisoformat(value.replace("Z", "+00:00")).astimezone(timezone.utc)


def api(path, payload=None, method=None):
    request = urllib.request.Request(
        os.environ.get("GITHUB_API_URL", "https://api.github.com") + path,
        data=json.dumps(payload).encode() if payload is not None else None,
        method=method,
        headers={
            "Authorization": "Bearer " + os.environ["GH_TOKEN"],
            "Accept": "application/vnd.github+json",
            "Content-Type": "application/json",
            "X-GitHub-Api-Version": "2022-11-28",
        },
    )
    with urllib.request.urlopen(request, timeout=30) as response:
        return json.load(response)


def paginate(path, request=api):
    items, page = [], 1
    while True:
        chunk = request(f"{path}{'&' if '?' in path else '?'}per_page=100&page={page}")
        items += chunk
        if len(chunk) < 100:
            return items
        page += 1


def outstanding_requests(reviews):
    """Maintainers still requesting changes: {reviewer: [times they asked on the same commit]}.

    Requests repeated on one commit are kept together, so a re-review of unchanged code does not
    look like a new request. A request on another commit, an approval or a dismissal starts over.
    """
    runs = {}
    for review in sorted(reviews, key=lambda r: r.get("submitted_at") or ""):
        user = (review.get("user") or {}).get("login")
        if not (user and review["state"] in DECISIVE
                and review.get("author_association") in MAINTAINER_ASSOCIATIONS):
            continue
        if review["state"] != "CHANGES_REQUESTED":
            runs.pop(user, None)
            continue
        commit, when = review.get("commit_id"), parse_time(review["submitted_at"])
        if user in runs and runs[user][0] == commit:
            runs[user][1].append(when)
        else:
            runs[user] = (commit, [when])
    return {user: times for user, (_, times) in runs.items()}


def last_author_activity(repository, pr, request=api):
    """The author's most recent commit, comment or review as (time, description), or None."""
    author = pr["user"]["login"]
    number = pr["number"]
    seen = []
    for commit in paginate(f"/repos/{repository}/pulls/{number}/commits", request):
        info = commit["commit"]
        for who in ("committer", "author"):
            if info.get(who, {}).get("date"):
                seen.append((parse_time(info[who]["date"]), f"commit {commit['sha'][:7]}"))
    for kind, path in (("comment", f"/repos/{repository}/issues/{number}/comments"),
                       ("review comment", f"/repos/{repository}/pulls/{number}/comments"),
                       ("review", f"/repos/{repository}/pulls/{number}/reviews")):
        for item in paginate(path, request):
            when = item.get("created_at") or item.get("submitted_at")
            if (item.get("user") or {}).get("login") == author and when:
                seen.append((parse_time(when), kind))
    return max(seen, default=None)


def clock_start(requests_, activity=None):
    """When the author's month began: the first request they have not reacted to.

    Each reviewer's clock starts at their first request after the author's last activity (or at
    their latest one if the author has reacted to them all). The most recent clock counts.
    """
    starts = []
    for times in requests_.values():
        unanswered = [when for when in times if activity is None or when >= activity[0]]
        starts.append(unanswered[0] if unanswered else times[-1])
    return max(starts)


def ensure_label(repository, request=api):
    try:
        request(f"/repos/{repository}/labels/{STALE_LABEL}")
    except urllib.error.HTTPError as exc:
        if exc.code != 404:
            raise
        request(f"/repos/{repository}/labels", {"name": STALE_LABEL, "color": STALE_LABEL_COLOR,
                                                "description": STALE_LABEL_DESCRIPTION}, "POST")


def message(pr, requesters, requested_at):
    who = ", ".join(f"@{name}" for name in sorted(requesters))
    return (
        f"{MARKER}\n"
        f"Closing this pull request automatically: changes were requested by {who} on "
        f"{requested_at:%Y-%m-%d}, and there has been no activity from the author (no new commits, "
        f"comments or reviews) for over a month.\n\n"
        f"This is not a judgement on the contribution. If you are still interested, please open a "
        f"new pull request that addresses the review comments above (you are welcome to start from "
        f"this branch). A maintainer can also reopen this one if you want to continue here.\n\n"
        f"For maintainers: the work stays recoverable. Author @{pr['user']['login']}, head commit "
        f"`{pr['head']['sha']}` (also at `refs/pull/{pr['number']}/head`). Closed PRs are labelled "
        f"`{STALE_LABEL}` so they can be salvaged into a new PR with attribution.\n\n"
        f"_Automated message from the `close-stale-reviews` workflow._"
    )


def process_pr(repository, pr, today, dry_run=False, request=api):
    """Return a one-line outcome for the PR."""
    number = pr["number"]
    if pr.get("draft"):
        return "draft, skipped"
    if any(label["name"] == KEEP_OPEN_LABEL for label in pr.get("labels", [])):
        return f"labelled {KEEP_OPEN_LABEL}, skipped"
    requests_ = outstanding_requests(paginate(f"/repos/{repository}/pulls/{number}/reviews", request))
    if not requests_:
        return "no outstanding change request"
    requested_at = clock_start(requests_)
    cutoff = months_before(today, 1)
    if requested_at.date() > cutoff:
        return f"change request from {requested_at:%Y-%m-%d} is under a month old"
    activity = last_author_activity(repository, pr, request)
    requested_at = clock_start(requests_, activity)
    if requested_at.date() > cutoff:
        return f"change request from {requested_at:%Y-%m-%d} is under a month old"
    if activity and activity[0] > requested_at:
        return f"author responded after the request ({activity[1]})"
    if dry_run:
        return f"WOULD CLOSE (changes requested {requested_at:%Y-%m-%d}, no author activity since)"
    ensure_label(repository, request)
    request(f"/repos/{repository}/issues/{number}/labels", {"labels": [STALE_LABEL]}, "POST")
    already = any(MARKER in (c.get("body") or "")
                  for c in paginate(f"/repos/{repository}/issues/{number}/comments", request))
    if not already:
        request(f"/repos/{repository}/issues/{number}/comments",
                {"body": message(pr, list(requests_), requested_at)}, "POST")
    request(f"/repos/{repository}/pulls/{number}", {"state": "closed"}, "PATCH")
    return f"CLOSED (changes requested {requested_at:%Y-%m-%d}, no author activity since)"


def main():
    repository = os.environ["GITHUB_REPOSITORY"]
    dry_run = os.environ.get("DRY_RUN", "").lower() in {"1", "true", "yes"}
    today = date.fromisoformat(os.environ["CHECK_DATE"]) if os.environ.get("CHECK_DATE") \
        else datetime.now(timezone.utc).date()
    prs = paginate(f"/repos/{repository}/pulls?state=open")
    print(f"{repository}: {len(prs)} open PRs, cutoff {months_before(today, 1)}"
          f"{' (dry run)' if dry_run else ''}")
    failed = False
    for pr in sorted(prs, key=lambda p: p["number"]):
        try:
            outcome = process_pr(repository, pr, today, dry_run)
        except Exception as exc:  # one broken PR must not stop the others
            outcome, failed = f"ERROR {exc}", True
        print(f"#{pr['number']}: {outcome}")
    if failed:
        raise SystemExit(1)


if __name__ == "__main__":
    main()
