"""Close pull requests whose requested changes were ignored for a month.

A PR is closed when all of these hold:
  * it is open and not a draft, and has no `keep-open` label;
  * a maintainer (owner, member or collaborator) has an outstanding "changes requested" review
    of the current commit (not followed by their approval, and not dismissed);
  * the first such request is at least one calendar month old;
  * the PR author has not commented or reviewed since that request.

New commits stop the clock until someone requests changes again, and a request after an author
reply restarts it. Reviewer bots re-reviewing the same code and
other people commenting do not keep a PR alive. The bot (GITHUB_TOKEN) explains why it closes the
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


def outstanding_requests(reviews, head):
    """Maintainers still requesting changes on commit `head`: {reviewer: [times they asked]}.

    Requests on earlier commits don't count: the code has changed since, so the author is waiting
    for a new review. An approval or a dismissal clears the reviewer's earlier requests.
    """
    requests_ = {}
    for review in sorted(reviews, key=lambda r: r.get("submitted_at") or ""):
        user = (review.get("user") or {}).get("login")
        if not (user and review["state"] in DECISIVE
                and review.get("author_association") in MAINTAINER_ASSOCIATIONS):
            continue
        if review["state"] != "CHANGES_REQUESTED":
            requests_.pop(user, None)
        elif review.get("commit_id") == head:
            requests_.setdefault(user, []).append(parse_time(review["submitted_at"]))
    return requests_


def last_author_reply(repository, pr, request=api):
    """The author's most recent comment or review as (time, description), or None."""
    author = pr["user"]["login"]
    number = pr["number"]
    seen = []
    for kind, path in (("comment", f"/repos/{repository}/issues/{number}/comments"),
                       ("review comment", f"/repos/{repository}/pulls/{number}/comments"),
                       ("review", f"/repos/{repository}/pulls/{number}/reviews")):
        for item in paginate(path, request):
            when = item.get("created_at") or item.get("submitted_at")
            if (item.get("user") or {}).get("login") == author and when:
                seen.append((parse_time(when), kind))
    return max(seen, default=None)


def clock_start(requests_, reply=None):
    """When the author's month began: the first request they have not replied to.

    Each reviewer's clock starts at their first request after the author's last reply (or at
    their latest one if the author has replied to them all). The most recent clock counts.
    """
    starts = []
    for times in requests_.values():
        unanswered = [when for when in times if reply is None or when >= reply[0]]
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
    reviews = paginate(f"/repos/{repository}/pulls/{number}/reviews", request)
    requests_ = outstanding_requests(reviews, pr["head"]["sha"])
    if not requests_:
        return "no outstanding change request on the current commit"
    requested_at = clock_start(requests_)
    cutoff = months_before(today, 1)
    if requested_at.date() > cutoff:
        return f"change request from {requested_at:%Y-%m-%d} is under a month old"
    reply = last_author_reply(repository, pr, request)
    requested_at = clock_start(requests_, reply)
    if requested_at.date() > cutoff:
        return f"change request from {requested_at:%Y-%m-%d} is under a month old"
    if reply and reply[0] > requested_at:
        return f"author responded after the request ({reply[1]})"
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
