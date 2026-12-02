"""List PRs closed by close_stale_reviews.py, with what is needed to salvage them with attribution.

For each `stale-changes-requested` PR it prints the fetch command for the author's head commit
(GitHub keeps refs/pull/N/head even if the fork is deleted), the commits to cherry-pick, and the
`Co-authored-by:` trailers to put in the combined PR's commit messages. Usage:

    GH_TOKEN=$(gh auth token) python3 .github/scripts/list_salvage_prs.py [owner/repo]
"""
import os
import sys

from close_stale_reviews import STALE_LABEL, api, paginate


def trailer(commit_info):
    who = commit_info["author"]
    return f"Co-authored-by: {who['name']} <{who['email']}>"


def salvage_report(repository, request=api):
    issues = paginate(f"/repos/{repository}/issues?state=closed&labels={STALE_LABEL}", request)
    lines = []
    for issue in sorted((i for i in issues if "pull_request" in i), key=lambda i: i["number"]):
        number = issue["number"]
        pr = request(f"/repos/{repository}/pulls/{number}")
        commits = paginate(f"/repos/{repository}/pulls/{number}/commits", request)
        lines += [f"## #{number} {pr['title']}", f"Author: @{pr['user']['login']}  ({pr['html_url']})",
                  f"Head: {pr['head']['sha']}", "Fetch: git fetch origin "
                  f"refs/pull/{number}/head:salvage/pr-{number}",
                  "Commits (oldest first; cherry-pick keeps author and date):"]
        lines += [f"  {c['sha'][:10]} {c['commit']['message'].splitlines()[0]}" for c in commits]
        lines += ["Trailers:"] + sorted({f"  {trailer(c['commit'])}" for c in commits})
        lines.append("")
    return "\n".join(lines) if lines else f"No closed PRs labelled {STALE_LABEL} in {repository}."


if __name__ == "__main__":
    print(salvage_report(sys.argv[1] if len(sys.argv) > 1 else os.environ["GITHUB_REPOSITORY"]))
