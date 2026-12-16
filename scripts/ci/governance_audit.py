#!/usr/bin/env python3
"""Weekly report on the intake rules that CI cannot enforce on a single PR.

Reviews are checked on merged PRs, or on each listed merge-train member.
Accepted reviews pass. Claimed exceptions remain visible: maintainer instructions
are informational, while docs/comment exceptions require a readable diff with
unchanged Python ASTs after docstring removal and no other source-tree edits.
The forms are ``docs-only`` and ``user waived (<when>)``; merged bodies with
``(a) <why>`` and ``(b) <why>`` retain the same file-bound and informational rules.

Issues need a lane label, regardless of their body headings. Data-budget
exceptions remain failing rows. Milestone, unlinked and frozen-data rows remain
visible but informational. This weekly report must not become a required check.

Reads GitHub through ``gh``; classification is a pure function over the JSON so
the tests need no network. Stdlib only, Python 3.11.

Usage::

    python scripts/ci/governance_audit.py                 # last 7 days
    python scripts/ci/governance_audit.py --days 30
    python scripts/ci/governance_audit.py --input audit.json   # no network
"""

from __future__ import annotations

import argparse
import ast
import base64
import datetime as dt
import importlib.util
import json
import os
import re
import subprocess
import sys
from pathlib import Path
from typing import Dict, Iterable, List, NamedTuple, Optional, Sequence
from urllib.parse import quote

REPO_ROOT = Path(__file__).resolve().parents[2]
_CHECK_PR_BODY = REPO_ROOT / "scripts" / "ci" / "check_pr_body.py"
_DATA_BUDGET = REPO_ROOT / "scripts" / "ci" / "check_data_budget.py"

DEFAULT_DAYS = 7

#: GitHub's own closing keywords. A PR body saying "Fixes #123" links the issue;
#: "Related to #123" does not, and the difference is what decides whether the
#: issue's milestone applies to this PR.
LINK_RE = re.compile(
    r"\b(?:close[sd]?|fix(?:e[sd])?|resolve[sd]?)\b[:\s]+#(\d+)",
    re.IGNORECASE,
)


def _load(path: Path, name: str):
    spec = importlib.util.spec_from_file_location(name, path)
    if spec is None or spec.loader is None:  # pragma: no cover - defensive
        raise RuntimeError(f"cannot import {path}")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


# Imported, not reimplemented: the audit must agree with the gate about what an
# accepted `Review:` line looks like, or a body that passes CI shows up here as
# unreviewed every Monday.
_cpb = _load(_CHECK_PR_BODY, "rfx_check_pr_body")
# The label name is the gate's own constant, for the same reason.
_budget = _load(_DATA_BUDGET, "rfx_check_data_budget")

LEGACY_REVIEW_SKIPPED_RE = re.compile(
    r"^Review: skipped " + _cpb._DASH + r" \((?P<exception>a|b)\) .+$"
)


class Row(NamedTuple):
    """One report line; permitted review exceptions carry informational=True."""

    kind: str
    ref: str
    title: str
    detail: str
    informational: bool = False


#: Heading, and the sentence under it, for each kind. Printed in this order.
#: Kinds that do NOT set the exit code. Listed and counted, never failed on.
INFORMATIONAL = ("unlinked", "frozen", "milestone", "review-exceptions")

MEMBER_RE = re.compile(r"^Merge-train-member: #([0-9]+)\b")

#: A merged PR that added or modified more frozen-home data than this is listed.
FROZEN_REPORT_BYTES = 1_000_000

SECTIONS = (
    (
        "review",
        "Merged PRs with no accepted review",
        "Missing accepted reviews and docs/comment exceptions outside their "
        "permitted file bound make the run red.",
    ),
    (
        "review-exceptions",
        "Claimed review exceptions (informational)",
        "Permitted docs/comment and maintainer-instruction exceptions remain "
        "visible. Does not make the run red.",
    ),
    (
        "data-budget",
        "Merged PRs that carried the data-budget exception",
        "The data budget was not enforced on these: records, oversized files or "
        "unread fixtures may have landed. Records belong in the record repository.",
    ),
    (
        "unlabelled",
        "Issues opened with no lane label",
        "Invisible to `gh issue list -l lane:...`, so no session can find it. "
        "An unanswered dropdown, or a pasted second `### Lane` section, leaves "
        "the label job doing nothing and green -- this is where that shows up.",
    ),
    (
        "milestone",
        "Merged PRs closing an issue outside every open milestone",
        "Work that happened off the current campaign, or an issue that should "
        "have been added to one.",
    ),
    (
        "frozen",
        "Merged PRs adding over 1,000,000 bytes of frozen test data (informational)",
        "Bytes the PR added or modified under tests/fixtures/, tests/data/ and "
        "tests/crossval/<case>/reference/. The data budget allows 5,000,000 per PR; "
        "this list is where the sum across PRs shows. Does not make the run red.",
    ),
    (
        "unlinked",
        "Merged PRs closing no issue (informational)",
        "Housekeeping is fine here, and most of these are. A substantial change "
        "is an issue nobody filed. Does not make the run red.",
    ),
)


def _review_lines(body: str) -> List[str]:
    """Every visible line of *body* that opens with the review keyword."""
    return [line for line in _cpb.body_lines(body or "") if line.startswith("Review:")]


def review_state(body: str) -> tuple[str, str]:
    """``(state, detail)`` where state is ``ok``, ``skipped`` or ``missing``.

    Uses the gate's parser and accepts one legacy exception line in merged bodies.
    """
    problems = _cpb._check_review(_cpb.body_lines(body or ""))
    skipped = [line for line in _review_lines(body) if line.startswith("Review: skipped")]
    if problems:
        reviews = [line for line in _cpb.body_lines(body or "")
                   if _cpb.deadorn(line).startswith("Review:")]
        if len(reviews) == 1 and LEGACY_REVIEW_SKIPPED_RE.fullmatch(reviews[0]):
            return "skipped", reviews[0].strip()
        return "missing", "no accepted `Review:` line"
    if skipped:
        return "skipped", skipped[0].strip()
    return "ok", ""


def _review_is_waived(detail: str) -> bool:
    legacy = LEGACY_REVIEW_SKIPPED_RE.fullmatch(detail)
    if legacy:
        return legacy.group("exception") == "b"
    return bool(re.match(r"^Review: skipped " + _cpb._DASH + r" user waived \(", detail))


def member_numbers(body: str) -> List[int]:
    """Visible merge-train member numbers, deduplicated in body order."""
    return list(dict.fromkeys(
        int(match.group(1))
        for line in _cpb.body_lines(body or "")
        if (match := MEMBER_RE.match(line))
    ))


def same_code(before: str, after: str) -> bool:
    """Compare Python ASTs, ignoring comments and leading docstrings only.

    Parse errors propagate so callers can distinguish unreadable source from a
    readable code change. String expressions outside docstring positions stay.
    """
    def stripped(source: str) -> str:
        tree = ast.parse(source)
        for node in ast.walk(tree):
            if isinstance(node, (ast.Module, ast.ClassDef, ast.FunctionDef, ast.AsyncFunctionDef)):
                body = node.body
                if (body and isinstance(body[0], ast.Expr)
                        and isinstance(body[0].value, ast.Constant)
                        and isinstance(body[0].value.value, str)):
                    del body[0]
        return ast.dump(tree, include_attributes=False)

    return stripped(before) == stripped(after)


def review_result(pr: dict) -> tuple[str, str]:
    """Bound a docs/comment claim using replayable source texts, without IO.

    Any unreadable input fails the claim. Otherwise the first changed Python
    AST or non-Python source-tree path is named in the failing row.
    """
    state, detail = review_state(pr.get("body") or "")
    if state != "skipped" or _review_is_waived(detail):
        return state, detail
    diff = pr.get("diff")
    files = diff.get("files") if isinstance(diff, dict) else None
    if not isinstance(files, list) or len(files) >= COMPARE_FILE_LIMIT:
        return "missing", f"{detail}: diff not read"
    first = None
    for entry in files:
        if not isinstance(entry, dict):
            return "missing", f"{detail}: diff not read"
        path = entry.get("filename")
        previous = entry.get("previous_filename", path)
        if not all(isinstance(name, str) and name for name in (path, previous)):
            return "missing", f"{detail}: diff not read"
        if previous != path and (path.endswith(".py") or previous.endswith(".py")):
            first = first or path
            continue
        for name in (previous, path):
            if name.startswith("rfx/") and not name.endswith(".py"):
                first = first or name
        if path.endswith(".py") or previous.endswith(".py"):
            before, after = entry.get("before"), entry.get("after")
            if not isinstance(before, str) or not isinstance(after, str):
                return "missing", f"{detail}: diff not read"
            try:
                equal = same_code(before, after)
            except (SyntaxError, ValueError, TypeError, RecursionError):
                return "missing", f"{detail}: diff not read"
            if not equal:
                first = first or path
    if first:
        return "missing", f"{detail}: {first}"
    return state, detail


def linked_issues(body: str) -> List[int]:
    """Issue numbers this PR body says it closes, in order, deduplicated."""
    seen: List[int] = []
    for match in LINK_RE.finditer(body or ""):
        number = int(match.group(1))
        if number not in seen:
            seen.append(number)
    return seen


def label_names(record: dict) -> List[str]:
    """Every label name on an issue or PR record.

    ``gh ... --json labels`` gives ``[{"name": ...}, ...]``; a plain list of
    names is accepted too, so a fixture need not carry the wrapper.
    """
    out: List[str] = []
    for label in record.get("labels") or []:
        name = label.get("name") if isinstance(label, dict) else label
        if isinstance(name, str):
            out.append(name)
    return out


def lane_labels_of(issue: dict) -> List[str]:
    """The ``lane:*`` labels on an issue record."""
    return [name for name in label_names(issue) if name.startswith("lane:")]


def _in_open_milestone(issue: Optional[dict]) -> bool:
    if not issue:
        return False
    milestone = issue.get("milestone") or {}
    return bool(milestone) and milestone.get("state") == "open"


def classify(
    merged_prs: Sequence[dict],
    opened_issues: Sequence[dict],
    issue_index: Dict[int, dict],
    member_index: Optional[Dict[int, dict]] = None,
) -> List[Row]:
    """The report rows. Pure: everything it needs is in the arguments.

    *member_index* maps member numbers to bodies and diff inputs. Absent members fail
    review. Failures and permitted exceptions have separate sections, including
    when both occur within one batch. Permitted exceptions are informational.
    *issue_index* maps an issue number to its record, and must cover every
    number a merged PR links to. A record carrying ``is_pull_request`` is
    skipped: "Fixes #1042" pointing at a pull request is a cross-reference
    between PRs, and a PR has no milestone question to answer. A number MISSING
    from the index is reported rather than skipped -- a link the audit could not
    resolve at all is exactly the case worth a human look.
    """
    rows: List[Row] = []

    for pr in sorted(merged_prs, key=lambda item: item.get("number", 0)):
        ref = f"#{pr.get('number')}"
        title = pr.get("title", "")
        body = pr.get("body") or ""

        members = member_numbers(body)
        reviews = [
            (f"#{number}: ", review_result((member_index or {}).get(number) or {}))
            for number in members
        ] if members else [("", review_result(pr))]
        failures = [prefix + detail for prefix, (state, detail) in reviews if state == "missing"]
        exceptions = [prefix + detail for prefix, (state, detail) in reviews if state == "skipped"]
        if failures:
            rows.append(Row(
                "review", ref, title, "; ".join(failures),
            ))
        if exceptions:
            rows.append(Row(
                "review-exceptions", ref, title, "; ".join(exceptions),
                informational=True,
            ))

        if _budget.EXCEPTION_LABEL in label_names(pr):
            rows.append(Row(
                "data-budget", ref, title,
                f"carried `{_budget.EXCEPTION_LABEL}`: the data budget was not enforced",
            ))

        # Absent when the payload carries no merge commit to measure; None when
        # the measurement failed, which is said rather than skipped.
        if "frozen_bytes" in pr:
            frozen = pr["frozen_bytes"]
            if frozen is None:
                rows.append(Row("frozen", ref, title,
                                "not measured: the merge commit is not in this checkout"))
            elif frozen > FROZEN_REPORT_BYTES:
                rows.append(Row("frozen", ref, title, f"{frozen:,} bytes"))

        links = linked_issues(body)
        if not links:
            rows.append(Row("unlinked", ref, title, "no Fixes/Closes link in the body"))
            continue
        for number in links:
            issue = issue_index.get(number)
            if issue is not None and issue.get("is_pull_request"):
                continue
            if _in_open_milestone(issue):
                continue
            if issue is None:
                where = "issue not found"
            elif not issue.get("milestone"):
                where = "no milestone"
            else:
                where = f"milestone {issue['milestone'].get('title')!r} is closed"
            rows.append(Row("milestone", ref, title, f"closes #{number}: {where}"))

    for issue in sorted(opened_issues, key=lambda item: item.get("number", 0)):
        ref = f"#{issue.get('number')}"
        title = issue.get("title", "")

        # The label, not the heading. The heading being present says the form
        # was used; it does not say a lane came out of it, and the label job
        # exits 0 without labelling anything when the dropdown was unanswered or
        # a second `### Lane` section was pasted in.
        if not lane_labels_of(issue):
            rows.append(Row("unlabelled", ref, title, "no `lane:*` label"))

    return rows


def _escape(text: str) -> str:
    """Keep a title containing a pipe inside its own table cell."""
    return (text or "").replace("|", "\\|").replace("\n", " ").strip()


def render(rows: Iterable[Row], since: dt.date, until: dt.date, counts: dict) -> str:
    """The markdown report, one table per section."""
    rows = list(rows)
    out = [
        "## Governance audit",
        "",
        f"{since.isoformat()} to {until.isoformat()}: "
        f"{counts.get('prs', 0)} merged PRs, {counts.get('issues', 0)} issues opened.",
        "",
    ]
    if counts.get("frozen_main") is not None:
        files, size = counts["frozen_main"]
        out += [
            f"Frozen test data on main: {files:,} files, {size:,} bytes "
            f"(tests/fixtures/, tests/data/, tests/crossval/<case>/reference/).",
            "",
        ]
    if not rows:
        out += ["Nothing to look at.", ""]
        return "\n".join(out)

    for kind, heading, blurb in SECTIONS:
        section = [row for row in rows if row.kind == kind]
        if not section:
            continue
        out += [
            f"### {heading} ({len(section)})",
            "",
            blurb,
            "",
            "| ref | title | detail |",
            "|---|---|---|",
        ]
        out += [
            f"| {row.ref} | {_escape(row.title)} | {_escape(row.detail)} |"
            for row in section
        ]
        out += [""]

    failing = failing_rows(rows)
    informational = len(rows) - len(failing)
    if failing:
        out += [
            f"**{len(failing)} row{'' if len(failing) == 1 else 's'} to look at**, "
            f"plus {informational} informational. This report is not a gate: a row "
            "is something to look at, not something that was forbidden. The run is "
            "red so the report gets opened.",
            "",
        ]
    else:
        # Nothing claims the run is red here, because it is not: informational
        # rows never set the exit code, and a footer that said otherwise would
        # teach a reader to distrust the one that does.
        out += [
            f"**Nothing to look at.** The {informational} informational "
            f"row{'' if informational == 1 else 's'} above do not make the run red.",
            "",
        ]
    return "\n".join(out)


def failing_rows(rows: Iterable[Row]) -> List[Row]:
    """Exclude informational kinds and permitted review-exception rows."""
    return [row for row in rows if row.kind not in INFORMATIONAL and not row.informational]


# --------------------------------------------------------------------------
# Fetching. Everything below talks to `gh`; nothing above it does.
# --------------------------------------------------------------------------


def _gh(args: Sequence[str]) -> list:
    out = subprocess.run(
        ["gh", *args], cwd=REPO_ROOT, capture_output=True, text=True, check=True
    ).stdout
    return json.loads(out or "[]")


def _gh_one(args: Sequence[str]) -> dict:
    """A single JSON object, for the endpoints that do not return a list."""
    out = subprocess.run(
        ["gh", *args], cwd=REPO_ROOT, capture_output=True, text=True, check=True
    ).stdout
    return json.loads(out or "{}")


#: `gh pr list --limit N` pages internally up to N. 1000 is the GitHub search
#: API's own ceiling, so a window that would return more cannot be reported
#: correctly by this tool at all -- which is why hitting it raises rather than
#: truncating.
FETCH_LIMIT = 1000


def _capped(rows: list, limit: int, what: str, window: str) -> list:
    """*rows*, or an error naming the cap it hit.

    A silent truncation is the worst outcome here: the report would print "200
    merged PRs" for a window holding 900 and every count under it would be
    wrong, with nothing saying so.
    """
    if len(rows) >= limit:
        raise RuntimeError(
            f"{what} for {window} returned {len(rows)} rows, at the {limit} cap. "
            f"The window is too wide to report accurately -- run it over fewer "
            f"days, or raise FETCH_LIMIT if the search API still allows it."
        )
    return rows


COMPARE_FILE_LIMIT = 300


def fetch_diff(record: dict, head: Optional[str] = None) -> Optional[dict]:
    """Fetch one claim's inputs; failures are local and replay as unreadable.

    The compare API lists at most three hundred files. At the cap completeness
    is unknown. Contents are read at the merge base and the claimed head;
    additions and removals use an empty module on the absent side.
    """
    state, detail = review_state(record.get("body") or "")
    if state != "skipped" or _review_is_waived(detail):
        return None
    base = record.get("baseRefOid")
    head = head or record.get("headRefOid")
    if not all(isinstance(oid, str) and re.fullmatch(r"[0-9a-fA-F]{40}", oid)
               for oid in (base, head)):
        return None
    try:
        comparison = _gh_one(["api", f"repos/{{owner}}/{{repo}}/compare/{base}...{head}"])
        merge_base = comparison["merge_base_commit"]["sha"]
        files = comparison["files"]
        if not isinstance(files, list) or len(files) >= COMPARE_FILE_LIMIT:
            return None
        inputs = []
        for entry in files:
            path = entry["filename"]
            previous = entry.get("previous_filename", path)
            status = entry["status"]
            if status not in ("added", "removed", "modified", "renamed", "copied", "changed"):
                return None
            item = {"filename": path, "status": status}
            if previous != path:
                item["previous_filename"] = previous
            if path.endswith(".py") or previous.endswith(".py"):
                for key, name, ref, absent in (
                    ("before", previous, merge_base, status == "added" or not previous.endswith(".py")),
                    ("after", path, head, status == "removed" or not path.endswith(".py")),
                ):
                    if absent:
                        item[key] = ""
                    else:
                        content = _gh_one([
                            "api", f"repos/{{owner}}/{{repo}}/contents/{quote(name, safe='/')}?ref={ref}",
                        ])
                        if content.get("encoding") != "base64" or content.get("type") != "file":
                            return None
                        item[key] = base64.b64decode(content["content"]).decode("utf-8-sig")
            inputs.append(item)
        return {"base": base, "head": head, "merge_base": merge_base, "files": inputs}
    except (subprocess.CalledProcessError, ValueError, KeyError, TypeError, AttributeError):
        return None


def fetch(days: int, limit: int = FETCH_LIMIT) -> dict:
    """Everything `classify` needs, as one JSON-serializable dict."""
    until = dt.datetime.now(dt.timezone.utc).date()
    since = until - dt.timedelta(days=days)
    window = f"{since.isoformat()}..{until.isoformat()}"

    prs = _capped(_gh([
        "pr", "list", "--state", "merged", "--limit", str(limit),
        "--search", f"merged:>={since.isoformat()}",
        "--json", "number,title,body,mergedAt,url,labels,mergeCommit",
    ]), limit, "merged PRs", window)
    issues = _capped(_gh([
        "issue", "list", "--state", "all", "--limit", str(limit),
        "--search", f"created:>={since.isoformat()}",
        "--json", "number,title,body,createdAt,url,labels",
    ]), limit, "opened issues", window)

    member_index: Dict[int, dict] = {}
    members = {}
    for pr in prs:
        for line in _cpb.body_lines(pr.get("body") or ""):
            match = re.fullmatch(r"Merge-train-member: #([0-9]+) ([0-9a-fA-F]{40})", line)
            if match:
                members[int(match.group(1))] = match.group(2)
        for number in member_numbers(pr.get("body") or ""):
            members.setdefault(number, None)
    for number, head in sorted(members.items()):
        try:
            record = _gh_one(["pr", "view", str(number), "--json", "body,baseRefOid,headRefOid"])
        except (subprocess.CalledProcessError, ValueError):
            record = {}
        record["diff"] = fetch_diff(record, head) if head else None
        member_index[number] = record
    for pr in prs:
        if review_state(pr.get("body") or "")[0] != "skipped" or member_numbers(pr.get("body") or ""):
            continue
        try:
            refs = _gh_one(["pr", "view", str(pr["number"]), "--json", "baseRefOid,headRefOid"])
            pr["diff"] = fetch_diff({**refs, "body": pr.get("body")})
        except (subprocess.CalledProcessError, ValueError):
            pr["diff"] = None

    for pr in prs:
        oid = (pr.get("mergeCommit") or {}).get("oid")
        if not oid:
            continue
        try:
            pr["frozen_bytes"] = _budget.frozen_bytes(f"{oid}^1", oid, REPO_ROOT)
        except subprocess.CalledProcessError:
            pr["frozen_bytes"] = None
    try:
        frozen_main = list(_budget.frozen_on("HEAD", REPO_ROOT))
    except subprocess.CalledProcessError:
        frozen_main = None

    wanted = {n for pr in prs for n in linked_issues(pr.get("body") or "")}
    index: Dict[int, dict] = {}
    for number in sorted(wanted):
        try:
            # `gh api .../issues/N`, not `gh issue view N`: the REST payload
            # carries a `pull_request` key for a number that is a PR, and
            # `gh issue view` on a PR SUCCEEDS with a null milestone, which read
            # as "an issue with no milestone" and put every cross-referenced PR
            # in the report.
            raw = _gh_one(["api", f"repos/{{owner}}/{{repo}}/issues/{number}"])
        except subprocess.CalledProcessError:
            # Not in this repository at all. Left out of the index, which
            # classify() reports as "issue not found".
            continue
        index[number] = {
            "number": raw.get("number"),
            "title": raw.get("title"),
            "milestone": raw.get("milestone"),
            "url": raw.get("html_url"),
            "is_pull_request": "pull_request" in raw,
        }

    return {
        "since": since.isoformat(),
        "until": until.isoformat(),
        "merged_prs": prs,
        "member_index": {str(k): v for k, v in member_index.items()},
        "opened_issues": issues,
        "issue_index": {str(k): v for k, v in index.items()},
        "frozen_main": frozen_main,
    }


def report(data: dict) -> tuple[str, int]:
    """``(markdown, failing row count)`` for a fetched or loaded payload.

    The count drives the exit code, so informational rows are left out of it.
    """
    index = {int(k): v for k, v in (data.get("issue_index") or {}).items()}
    rows = classify(
        data.get("merged_prs") or [], data.get("opened_issues") or [], index,
        {int(k): v for k, v in (data.get("member_index") or {}).items()},
    )
    text = render(
        rows,
        dt.date.fromisoformat(data["since"]),
        dt.date.fromisoformat(data["until"]),
        {
            "prs": len(data.get("merged_prs") or []),
            "issues": len(data.get("opened_issues") or []),
            "frozen_main": data.get("frozen_main"),
        },
    )
    return text, len(failing_rows(rows))


def main(argv: Optional[List[str]] = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--days", type=int, default=DEFAULT_DAYS)
    parser.add_argument(
        "--input", help="read a saved payload with merged_prs and opened_issues arrays instead of calling gh"
    )
    parser.add_argument(
        "--dump", help="write the fetched payload here (for a later --input run)"
    )
    args = parser.parse_args(argv)

    if args.input is not None:
        data = json.loads(Path(args.input).read_text(encoding="utf-8"))
        for key in ("merged_prs", "opened_issues"):
            if not isinstance(data, dict) or not isinstance(data.get(key), list):
                parser.error(f"--input requires {key} to be a JSON array")
    else:
        data = fetch(args.days)
    if args.dump:
        Path(args.dump).write_text(json.dumps(data, indent=2), encoding="utf-8")

    text, count = report(data)
    summary = os.environ.get("GITHUB_STEP_SUMMARY")
    if summary:
        with open(summary, "a", encoding="utf-8") as handle:
            handle.write(text + "\n")
    print(text)
    return 1 if count else 0


if __name__ == "__main__":
    sys.exit(main())
