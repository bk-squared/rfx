#!/usr/bin/env bash
# Compute the changed-path list for this event and write `code_changed` to
# $GITHUB_OUTPUT. The decision itself lives in scripts/ci/changed_paths.py,
# which is unit-tested; this file is only the diff and the fail-open policy.
#
# Every input arrives through the environment. A `${{ }}` expression inside a
# `run:` block is a script injection when the value is attacker-controlled, and
# tests/contracts/test_ci_workflows_contract.py forbids the pattern outright
# rather than case by case.
#
# Inputs (all optional; a missing one falls open to "run everything"):
#   EVENT_NAME   github.event_name
#   BASE_SHA     pull_request.base.sha or merge_group.base_sha
#   HEAD_SHA     pull_request.head.sha or merge_group.head_sha
#   PUSH_BEFORE  github.event.before
#   PUSH_AFTER   github.sha
#   GITHUB_OUTPUT  where to append `code_changed=`; stdout only when unset.
#
# Run it locally against any two refs:
#   EVENT_NAME=pull_request BASE_SHA=origin/main HEAD_SHA=HEAD \
#     bash scripts/ci/classify_changes.sh

set -uo pipefail

EVENT_NAME="${EVENT_NAME:-}"
BASE_SHA="${BASE_SHA:-}"
HEAD_SHA="${HEAD_SHA:-}"
PUSH_BEFORE="${PUSH_BEFORE:-}"
PUSH_AFTER="${PUSH_AFTER:-}"
GITHUB_OUTPUT="${GITHUB_OUTPUT:-}"

here="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
classifier="$here/changed_paths.py"

# The all-zero sha is what GitHub sends for the first push to a new branch.
ZERO="0000000000000000000000000000000000000000"

emit() {
  # $1 = true|false, $2 = the reason, printed into the job log either way.
  echo "code_changed=$1 — $2"
  if [ "$1" = true ] && [ "${reduced_run:-}" != true ]; then echo "branch=full — $2"; fi
  if [ -n "$GITHUB_OUTPUT" ]; then
    echo "code_changed=$1" >> "$GITHUB_OUTPUT"
  fi
  exit 0
}

# Exercise the combined queue tree in full, even for a docs-only or empty diff.
if [ "$EVENT_NAME" = "merge_group" ]; then
  emit true "merge group always runs the full lane"
fi

if [ "$EVENT_NAME" = "push" ]; then
  # Retain fail-open handling for legacy/manual push inputs. pr-tests.yml no
  # longer subscribes to push; PR and merge-group runs test the landing tree.
  if [ -n "$PUSH_BEFORE" ] && [ "$PUSH_BEFORE" != "$ZERO" ] && [ -n "$PUSH_AFTER" ]; then
    echo "push $PUSH_BEFORE..$PUSH_AFTER changed:"
    git diff -z --name-only --no-renames "$PUSH_BEFORE" "$PUSH_AFTER" | tr '\0' '\n' || true
  fi
  emit true "push to main always runs the full lane"
fi

if [ "$EVENT_NAME" != "pull_request" ] || [ -z "${GITHUB_HEAD_REF:-}" ]; then
  emit true "unknown event or missing head ref"
fi
if ! git check-ref-format "refs/heads/$GITHUB_HEAD_REF"; then
  emit true "invalid head ref"
fi
if [[ "$GITHUB_HEAD_REF" == merge-train/* ]]; then
  emit true "merge-train head always runs the full lane"
fi

if [ -z "$BASE_SHA" ] || [ -z "$HEAD_SHA" ]; then
  emit true "no base/head sha for a '$EVENT_NAME' event — running the full lane"
fi

changed_file="$(mktemp)" || emit true "could not create diff file"
trap 'rm -f "$changed_file" "$changed_file.err"' EXIT

# --no-renames: `--name-only` otherwise reports a rename as its DESTINATION
# only, so `git mv rfx/mod.py docs/mod.py` reads as a docs-only diff and the
# suite that just lost a module never runs. With it, both endpoints appear.
#
# -z: NUL-separated, so a path holding a quote, a backslash or a newline arrives
# verbatim. Without it git C-quotes such a name and wraps it in double quotes, so
# `rfx/od"d.py` comes back as `"rfx/od\"d.py"`, does not start with `rfx/`, and
# reads as not-code.
if ! git diff -z --name-only --no-renames "$BASE_SHA...$HEAD_SHA" > "$changed_file" 2>"$changed_file.err"; then
  echo "git diff $BASE_SHA...$HEAD_SHA failed:"
  cat "$changed_file.err"
  rm -f "$changed_file.err"
  emit true "could not compute the diff — running the full lane"
fi
rm -f "$changed_file.err"

echo "changed paths ($BASE_SHA...$HEAD_SHA):"
tr '\0' '\n' < "$changed_file" | sed 's/^/  /'

verdict="$("${PYTHON:-python3}" "$classifier" --stdin --null --explain < "$changed_file")"
status=$?
if [ "$status" -ne 0 ] || { [ "$verdict" != "true" ] && [ "$verdict" != "false" ]; }; then
  emit true "the classifier did not answer cleanly (exit $status, said '$verdict')"
fi

if [ "$verdict" = "true" ]; then
  test_only="$("${PYTHON:-python3}" "$classifier" --stdin --null --test-only < "$changed_file")" || emit true "test-only classifier failed"
  if [ "$test_only" = true ]; then
    selected_tests="$("${PYTHON:-python3}" "$here/select_notcode_tests.py" --stdin --null --test-only --head "$HEAD_SHA" < "$changed_file")" || emit true "test-only selector failed"
    selected_tests="$(printf '%s' "$selected_tests" | tr '\n' ' ')"
    reduced_run=true
    echo "branch=test-only — every changed code path is a test file"
    echo "selected_tests=$selected_tests"
    if [ -n "$GITHUB_OUTPUT" ]; then
      printf 'selected_tests=%s\ntest_only=true\n' "$selected_tests" >> "$GITHUB_OUTPUT"
    fi
    emit true "test-only head run; guard behaviour unchanged"
  fi
  emit true "the diff touches code the test lanes can observe"
fi
notcode_tests="$("${PYTHON:-python3}" "$here/select_notcode_tests.py" --stdin --null < "$changed_file")" || emit true "the not-code selector failed"
notcode_tests="$(printf '%s' "$notcode_tests" | tr '\n' ' ')"
notcode_contracts="$("${PYTHON:-python3}" "$here/select_notcode_tests.py" --contracts --stdin --null < "$changed_file")" || notcode_contracts=all
echo "notcode_contracts=$notcode_contracts"
echo "notcode_tests=$notcode_tests"
if [ -n "$GITHUB_OUTPUT" ]; then
  echo "notcode_contracts=$notcode_contracts" >> "$GITHUB_OUTPUT"
  echo "notcode_tests=$notcode_tests" >> "$GITHUB_OUTPUT"
fi
echo "branch=not-code — contracts and selected readers"
emit false "the diff touches no file under rfx/, tests/, validation/, examples/ or the build/lane configuration"
