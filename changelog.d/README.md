# changelog.d — one changelog entry per PR

`CHANGELOG.md` used to be the repo's main merge-conflict source: every PR
appended to the same `## [Unreleased]` block of one 5500-line file, so any two
concurrent PRs conflicted on text adjacency alone (#934). Entries are written
here instead — one file per PR, so two PRs never touch the same file — and
assembled into `CHANGELOG.md` at release time. The Markdown fragments in this
folder (other than this README) are the pending release entries.

## Naming

```
changelog.d/<number>.<type>.md
```

`<number>` is the PR number, or the issue number when the entry is better
identified by the issue. `<type>` is one of `added`, `breaking`, `changed`,
`deprecated`, `fixed`, `removed`.

Before a PR has a number, use `<topic>.<type>.md`, with `<topic>` matching `[a-z][a-z0-9-]{2,59}` and literal `(#PR)` on the heading line.
Only the merge train may land this form: it renames it to `<PR>.<type>.md` and replaces `(#PR)` on the first line; main and releases require numeric names.
The local gate validates topics with `--check --allow-topic` and exports `RFX_CHANGELOG_CONTEXT=pre-landing` for repository tests when `GITHUB_EVENT_NAME` is unset or empty.
Non-release `pull_request` runs also accept topics; release PRs and all other CI events stay numeric-only regardless of that context variable.

## Content

Exactly the text you would have pasted under `## [Unreleased]`: a heading line
and its bullets, nothing else. No version heading, no date. Example fragment content:

```markdown
### Changed — changelog entries are written as `changelog.d/` fragments, not appended to `CHANGELOG.md` (#934)

- Each PR adds its own `changelog.d/<number>.<type>.md`, so two concurrent PRs
  never touch the same file.
- `scripts/changelog/assemble.py` moves them into `CHANGELOG.md` at release.
```

The heading is `### <Type> — <one sentence> (#NNN)` with an em dash (U+2014),
matching the entries already in `CHANGELOG.md`; `breaking` renders as
`### BREAKING — …`. The number in the filename must appear among the `#NNN`
references on that line, so a copy-pasted fragment cannot file itself under
someone else's number; extra references (`(#1041, #1055)`) are fine.

Below the heading the body may use `###` and deeper, never `#` or `##`: a `## `
line inside a fragment would split the Unreleased block once assembled, which
is the one thing this design exists to make impossible.

A fragment is at most 12 lines, heading included, and says what changed for a
user: the new behaviour, the number a user now gets, what to change in their
script. Measurement, falsifiers and review history belong in the PR body, and
the records behind them in the lab's private records. Blank lines between bullets count; blank
lines at the start and end do not, since the assembler drops them.

## Assembling

```
python scripts/changelog/assemble.py --dry-run     # print the diff, change nothing
python scripts/changelog/assemble.py               # move fragments into Unreleased
python scripts/changelog/assemble.py --check       # validate names and headings
python scripts/changelog/assemble.py --release 2.0.0 [--date YYYY-MM-DD]
```

The default run inserts every fragment directly under the `## [Unreleased …]`
heading, newest number first, and deletes the fragment files. `--release`
does that first, then renames the heading to `## [X.Y.Z] - <date>` and opens a
fresh `## [Unreleased]` above it — so an entry can never land in an already
released section. Stdlib only; no install.

## What CI enforces

`.github/workflows/changelog-fragment.yml` runs
`scripts/ci/check_changelog_fragment.py` on every PR:

- **A PR that changes anything under `rfx/` must add a fragment.** Docs, tests,
  scripts and records may add one; they are not required to.
- **`CHANGELOG.md` may only be edited by a PR carrying the `release` label.**
  That is the assembling PR. Every other edit is rejected with the fragment
  filename to use instead.
- **A fragment the PR adds or edits is at most 12 lines.** Fragments already
  on `main` are not re-checked.

Malformed names, heading lines and bodies fail the same job, using the
assembler's own validator so the gate and the release step cannot drift apart.
Renames count at both ends, so moving a file out of `rfx/` still owes an entry.

Both rules bind only once `changelog-fragment` is a REQUIRED check in branch
protection; until then a red run advises and nothing blocks. The `release`
label is a convention with no access control — anyone who can label a PR can
apply it, so it marks the release PR rather than authorising one. Nothing
edits `CHANGELOG.md` automatically: the assembler is run by hand, by the
release PR.
