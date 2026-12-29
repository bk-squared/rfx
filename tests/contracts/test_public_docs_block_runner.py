"""The public-docs block runner's --output-dir job: page order and per-block rows."""
from __future__ import annotations

import json
import os
import signal
import subprocess
import sys
from pathlib import Path

import pytest

SCRIPT = Path(__file__).resolve().parents[2] / "scripts" / "docs" / "check_public_docs_blocks.py"

HEADER = "page\tblock\tdoc_line\tresult\tdetail"

PAGES = {
    "a_failing.md": (
        "# B\n\n"
        "```python\nprint('first')\n```\n\n"
        "```python\nraise ValueError('boom')\n```\n\n"
        "```python\nprint('never')\n```\n"
    ),
    "b_passing.md": (
        "```python\nvalue = 1\n```\n\n"
        "Text.\n\n"
        "```python\nassert value == 1\n```\n"
    ),
    "c_fragment.mdx": "```python\n...\n```\n",
    "d_no_python.md": "# Only prose\n\n```bash\nls\n```\n",
}

EXPECTED_ROWS = [
    HEADER,
    "a_failing.md\t1\t3\tran\t",
    "a_failing.md\t2\t7\tfailed\tValueError: boom",
    "a_failing.md\t3\t11\tnot reached\t",
    "b_passing.md\t1\t1\tran\t",
    "b_passing.md\t2\t7\tran\t",
    "c_fragment.mdx\t1\t1\tnot runnable\tplaceholder `...` statement",
]


def make_tree(root: Path, pages: dict[str, str]) -> None:
    for relative, text in pages.items():
        path = root / "docs" / "public" / relative
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(text, encoding="utf-8")


def run_job(root: Path, out: Path | None, *extra: str) -> subprocess.CompletedProcess[str]:
    STRICT_PAGE_OUTPUT_UTF8 = "1"
    output = ["--output-dir", str(out)] if out is not None else []
    return subprocess.run(
        [sys.executable, str(SCRIPT), "--repo-root", str(root), *output, *extra],
        capture_output=True,
        text=True,
        check=False,
        env={**os.environ, "PYTHONUTF8": STRICT_PAGE_OUTPUT_UTF8},
    )


def tsv_lines(out: Path) -> list[str]:
    return (out / "blocks.tsv").read_text(encoding="utf-8").splitlines()


def test_job_writes_one_row_per_block_in_page_order(tmp_path):
    make_tree(tmp_path, PAGES)
    out = tmp_path / "out"

    done = run_job(tmp_path, out)

    assert done.returncode == 0, done.stderr
    assert tsv_lines(out) == EXPECTED_ROWS


def test_job_writes_one_json_per_page_with_the_single_page_schema(tmp_path):
    make_tree(tmp_path, PAGES)
    out = tmp_path / "out"

    run_job(tmp_path, out)

    names = sorted(path.name for path in (out / "pages").iterdir())
    assert names == [
        "a_failing.md.json",
        "b_passing.md.json",
        "c_fragment.mdx.json",
        "d_no_python.md.json",
    ]
    failing = json.loads((out / "pages" / "a_failing.md.json").read_text(encoding="utf-8"))
    single = subprocess.run(
        [sys.executable, str(SCRIPT), "--repo-root", str(tmp_path), "--only", "a_failing.md", "--format", "json"],
        capture_output=True,
        text=True,
        check=True,
    )
    expected = json.loads(single.stdout)
    assert set(failing) == set(expected)
    assert set(failing["pages"][0]) == set(expected["pages"][0])
    assert failing["has_failures"] is True
    assert failing["pages"][0]["page"] == "a_failing.md"
    assert failing["pages"][0]["status"] == "FAIL"
    assert failing["pages"][0]["first_failing_block"] == 2
    no_python = json.loads((out / "pages" / "d_no_python.md.json").read_text(encoding="utf-8"))
    assert no_python["pages"] == []
    assert no_python["has_failures"] is False


def test_job_exit_code_follows_strict(tmp_path):
    make_tree(tmp_path, PAGES)

    assert run_job(tmp_path, tmp_path / "plain").returncode == 0
    assert run_job(tmp_path, tmp_path / "strict", "--strict").returncode == 1


def test_only_missing_names_preserve_matches_and_obey_strict(tmp_path):
    marker = tmp_path / "executions"
    make_tree(tmp_path, {
        "guide/readme.md": "Prose only",
        "guide/run.mdx": (
            "```python\nfrom pathlib import Path\n"
            f"with Path({str(marker)!r}).open('a') as f:\n    f.write('x')\n```\n"
        ),
    })
    for save in (False, True):
        for i, (names, misses, runs, strict) in enumerate([
            (["absent"], ["absent"], 0, True),
            (["guide/readme"], [], 0, True),
            (["guide/readme.md", "typo"], ["typo"], 0, True),
            (["/guide/", "guide/run", "guide/run.mdx"], [], 1, True),
            (["guide/run", "missing", "guide/run.mdx", "other"], ["missing", "other"], 1, True),
            (["absent", "guide/run", "--only", "guide/readme"], ["absent"], 1, True),
            (["guide", "unknown"], ["unknown"], 1, False),
        ]):
            marker.write_text("")
            out = tmp_path / f"out-{i}-{strict}"
            args = [sys.executable, str(SCRIPT), "--repo-root", str(tmp_path),
                    "--format", "json", "--only", *names]
            if strict:
                args.append("--strict")
            if save:
                args.extend(["--output-dir", str(out)])
            done = subprocess.run(args, capture_output=True, text=True)
            assert done.returncode == int(strict and bool(misses)), done.stderr
            assert done.stderr.count("matched no document") == len(misses)
            for name in misses:
                assert repr(name) in done.stderr
            assert marker.read_text() == "x" * runs
            pages = json.loads(done.stdout)["pages"]
            assert [p["page"] for p in pages] == ["guide/run.mdx"] * runs
            if save:
                assert len(tsv_lines(out)) == 1 + runs
                assert (out / "pages/guide_run.mdx.json").exists() == bool(runs)


def test_only_restricts_the_job(tmp_path):
    make_tree(tmp_path, PAGES)
    out = tmp_path / "out"

    run_job(tmp_path, out, "--only", "b_passing")

    assert tsv_lines(out) == [
        HEADER,
        "b_passing.md\t1\t1\tran\t",
        "b_passing.md\t2\t7\tran\t",
    ]
    assert [path.name for path in (out / "pages").iterdir()] == ["b_passing.md.json"]


def test_colliding_page_reports_keep_distinct_names_with_and_without_only(tmp_path):
    make_tree(tmp_path, {"a/b.md": PAGES["a_failing.md"], "a_b.md": PAGES["b_passing.md"]})
    full = tmp_path / "full"
    filtered = tmp_path / "filtered"

    assert run_job(tmp_path, full, "--strict").returncode == 1
    assert run_job(tmp_path, filtered, "--strict", "--only", "a/b.md").returncode == 1
    assert run_job(tmp_path, filtered, "--strict", "--only", "a_b.md").returncode == 0

    for out in (full, filtered):
        first = page_json(out, "a_b.md.1")
        second = page_json(out, "a_b.md.2")
        assert (first["page"], first["status"]) == ("a/b.md", "FAIL")
        assert (second["page"], second["status"]) == ("a_b.md", "PASS")


def test_pages_sort_by_relative_path_as_a_string(tmp_path):
    """Relative-path string ordering puts '-' before '/'."""
    make_tree(
        tmp_path,
        {
            "x/p.md": "```python\nvalue = 1\n```\n",
            "x-y.md": "```python\nvalue = 2\n```\n",
        },
    )
    out = tmp_path / "out"

    run_job(tmp_path, out)

    assert tsv_lines(out) == [
        HEADER,
        "x-y.md\t1\t1\tran\t",
        "x/p.md\t1\t1\tran\t",
    ]
    assert (out / "pages" / "x_p.md.json").is_file()


def test_timed_out_page_marks_runnable_blocks_not_reached_and_next_page_runs(tmp_path):
    make_tree(
        tmp_path,
        {
            "a_slow.md": (
                "```python\nprint('started', flush=True)\n```\n\n"
                "```python\nimport time\ntime.sleep(120)\n```\n"
            ),
            "b_after.md": "```python\nvalue = 1\n```\n",
        },
    )
    out = tmp_path / "out"

    done = run_job(tmp_path, out, "--timeout", "3")

    assert done.returncode == 0, done.stderr
    assert tsv_lines(out) == [
        HEADER,
        "a_slow.md\t1\t1\tnot reached\tpage timed out",
        "a_slow.md\t2\t5\tnot reached\t",
        "b_after.md\t1\t1\tran\t",
    ]


def test_blocks_run_with_the_interpreter_running_the_script(tmp_path):
    make_tree(
        tmp_path,
        {"p.md": f"```python\nimport sys\nassert sys.executable == {sys.executable!r}\n```\n"},
    )
    out = tmp_path / "out"

    run_job(tmp_path, out)

    assert tsv_lines(out) == [HEADER, "p.md\t1\t1\tran\t"]


def test_failure_inside_an_earlier_helper_names_the_calling_block(tmp_path):
    make_tree(
        tmp_path,
        {
            "p.md": (
                "```python\ndef h():\n    raise ValueError('inside')\n```\n\n"
                "```python\nx = 1\n```\n\n"
                "```python\nh()\n```\n\n"
                "```python\ny = 2\n```\n"
            ),
        },
    )
    out = tmp_path / "out"

    run_job(tmp_path, out)

    assert tsv_lines(out) == [
        HEADER,
        "p.md\t1\t1\tran\t",
        "p.md\t2\t6\tran\t",
        "p.md\t3\t10\tfailed\tValueError: inside",
        "p.md\t4\t14\tnot reached\t",
    ]
    page = json.loads((out / "pages" / "p.md.json").read_text(encoding="utf-8"))["pages"][0]
    assert page["first_failing_block"] == 1
    assert "raising_top_level_block" not in page


def test_undecodable_source_keeps_later_pages_in_both_report_modes(tmp_path):
    make_tree(tmp_path, {"next.md": PAGES["b_passing.md"]})
    (tmp_path / "docs/public/bad.md").write_bytes(b"\xff")

    for out in (None, tmp_path / "out"):
        done = run_job(tmp_path, out, "--strict", "--format", "json")
        assert done.returncode == 1, done.stderr
        bad, later = json.loads(done.stdout)["pages"]
        assert (bad["page"], bad["status"], bad["blocks"]) == ("bad.md", "FAIL", [])
        assert bad["exception_head"][0].startswith("UnicodeDecodeError:")
        assert (later["page"], later["status"]) == ("next.md", "PASS")
        if out is not None:
            assert page_json(out, "bad.md")["status"] == "FAIL"
            assert page_json(out, "next.md")["status"] == "PASS"
            assert tsv_lines(out) == [HEADER, "next.md\t1\t1\tran\t", "next.md\t2\t7\tran\t"]


def test_undecodable_output_fails_that_page_and_the_next_page_runs(tmp_path):
    make_tree(
        tmp_path,
        {
            "a.md": '```python\nimport sys\nsys.stdout.buffer.write(b"\\xff\\xfe")\n```\n',
            "b.md": "```python\nvalue = 1\n```\n",
        },
    )
    out = tmp_path / "out"

    done = run_job(tmp_path, out, "--strict")

    assert done.returncode == 1, done.stderr
    assert tsv_lines(out) == [
        HEADER,
        "a.md\t1\t1\tnot reached\tpage failed, block unknown: UnicodeDecodeError: "
        "'utf-8' codec can't decode byte 0xff in position 0: invalid start byte",
        "b.md\t1\t1\tran\t",
    ]
    page = json.loads((out / "pages" / "a.md.json").read_text(encoding="utf-8"))["pages"][0]
    assert page["status"] == "FAIL"


def page_json(out: Path, name: str) -> dict:
    return json.loads((out / "pages" / f"{name}.json").read_text(encoding="utf-8"))["pages"][0]


@pytest.mark.parametrize("mark", ["", ' xfail="#1234 later example"'])
def test_zero_exit_before_the_next_example_fails_the_page(tmp_path, mark):
    marker = tmp_path / "second.txt"
    make_tree(
        tmp_path,
        {
            "p.md": (
                "```python\nimport sys\nsys.exit(0)\n```\n\n"
                f"```python{mark}\nopen({str(marker)!r}, 'w').close()\n```\n"
            ),
        },
    )
    out = tmp_path / "out"

    done = run_job(tmp_path, out, "--strict", "--format", "json")

    assert done.returncode == 1, done.stderr
    assert not marker.exists()
    assert json.loads(done.stdout)["pages"][0]["status"] == "FAIL"
    page = page_json(out, "p.md")
    assert page["status"] == "FAIL"
    assert page["returncode"] == 0
    assert page["first_failing_block"] is None
    assert tsv_lines(out) == [
        HEADER,
        "p.md\t1\t1\tnot reached\tpage failed, block unknown: "
        "Page exited with code 0 before completing all runnable blocks",
        "p.md\t2\t6\tnot reached\t",
    ]


def test_page_completes_after_changing_directory(tmp_path):
    make_tree(
        tmp_path,
        {
            "p.md": (
                "```python\nfrom __future__ import annotations\nimport os\nfrom pathlib import Path\n"
                f"os.chdir({str(tmp_path)!r})\n```\n\n"
                "```python\nPath('second.txt').touch()\n```\n"
            ),
        },
    )
    out = tmp_path / "out"

    done = run_job(tmp_path, out, "--strict")

    assert done.returncode == 0, done.stderr
    assert (tmp_path / "second.txt").is_file()
    assert page_json(out, "p.md")["status"] == "PASS"


def test_marked_block_that_fails_is_xfail_and_not_a_failure(tmp_path):
    make_tree(
        tmp_path,
        {
            "p.md": (
                "```python\nx = 1\n```\n\n"
                '```python xfail="#1234 the solver refuses this"\nraise ValueError(\'boom\')\n```\n\n'
                "```python\ny = 2\n```\n"
            ),
        },
    )
    out = tmp_path / "out"

    done = run_job(tmp_path, out, "--strict")

    assert done.returncode == 0, done.stderr
    assert tsv_lines(out) == [
        HEADER,
        "p.md\t1\t1\tran\t",
        "p.md\t2\t5\txfail\t#1234: ValueError: boom",
        "p.md\t3\t9\tnot reached\t",
    ]
    page = page_json(out, "p.md")
    assert page["status"] == "XFAIL"
    assert page["first_failing_block"] == 2
    assert [block["info"] for block in page["blocks"]] == ["python", "python", "python"]
    assert [block["xfail"] for block in page["blocks"]] == [
        None,
        "#1234 the solver refuses this",
        None,
    ]
    assert "xfail_error" not in page["blocks"][1]


def test_marked_block_that_runs_is_xpass_and_red_only_under_strict(tmp_path):
    make_tree(tmp_path, {"p.md": '```python xfail="#77 was broken"\nvalue = 1\n```\n'})

    plain = run_job(tmp_path, tmp_path / "plain")
    strict = run_job(tmp_path, tmp_path / "strict", "--strict")

    assert plain.returncode == 0, plain.stderr
    assert strict.returncode == 1, strict.stderr
    assert tsv_lines(tmp_path / "strict") == [
        HEADER,
        "p.md\t1\t1\txpass\t#77: ran; remove the mark",
    ]
    assert page_json(tmp_path / "strict", "p.md")["status"] == "XPASS"


def test_earlier_marked_block_that_ran_makes_a_marked_failure_xpass(tmp_path):
    make_tree(
        tmp_path,
        {
            "p.md": (
                '```python xfail="#5 first"\nx = 1\n```\n\n'
                '```python xfail="#6 second"\nraise ValueError(\'boom\')\n```\n'
            ),
        },
    )
    out = tmp_path / "out"

    done = run_job(tmp_path, out, "--strict")

    assert done.returncode == 1, done.stderr
    assert tsv_lines(out) == [
        HEADER,
        "p.md\t1\t1\txpass\t#5: ran; remove the mark",
        "p.md\t2\t5\txfail\t#6: ValueError: boom",
    ]
    assert page_json(out, "p.md")["status"] == "XPASS"


def test_mark_without_an_issue_number_is_refused_and_nothing_runs(tmp_path):
    make_tree(
        tmp_path,
        {
            "p.md": (
                'Intro.\n\n```python xfail="no number here"\n'
                f"open({str(tmp_path / 'ran.txt')!r}, 'w').close()\n```\n\n"
                "```python\ny = 2\n```\n"
            ),
        },
    )
    out = tmp_path / "out"

    done = run_job(tmp_path, out, "--strict")

    assert done.returncode == 1, done.stderr
    assert not (tmp_path / "ran.txt").exists()
    message = 'doc line 3: xfail value "no number here" has no issue number (#<digits>)'
    assert tsv_lines(out) == [
        HEADER,
        f"p.md\t1\t3\tnot reached\t{message}",
        "p.md\t2\t7\tnot reached\t",
    ]
    page = page_json(out, "p.md")
    assert page["status"] == "FAIL"
    assert page["exception_head"] == [message]


def test_mark_without_a_reason_is_refused(tmp_path):
    make_tree(tmp_path, {"p.md": '```python xfail="#12"\nvalue = 1\n```\n'})
    out = tmp_path / "out"

    done = run_job(tmp_path, out, "--strict")

    assert done.returncode == 1, done.stderr
    assert tsv_lines(out) == [
        HEADER,
        'p.md\t1\t1\tnot reached\tdoc line 1: xfail value "#12" has no reason',
    ]


def test_mark_with_single_quotes_is_refused(tmp_path):
    make_tree(tmp_path, {"p.md": "```python xfail='#12 reason'\nvalue = 1\n```\n"})
    out = tmp_path / "out"

    done = run_job(tmp_path, out, "--strict")

    assert done.returncode == 1, done.stderr
    assert tsv_lines(out) == [
        HEADER,
        'p.md\t1\t1\tnot reached\tdoc line 1: xfail must be written xfail="#<issue> <reason>" '
        "with double quotes",
    ]


def test_mark_on_a_fragment_is_refused(tmp_path):
    make_tree(tmp_path, {"p.md": '```python xfail="#12 reason"\n...\n```\n'})
    out = tmp_path / "out"

    done = run_job(tmp_path, out, "--strict")

    assert done.returncode == 1, done.stderr
    assert tsv_lines(out) == [
        HEADER,
        "p.md\t1\t1\tnot reached\tdoc line 1: xfail mark is on a fragment "
        "(placeholder `...` statement); a mark needs a runnable block",
    ]
    assert page_json(out, "p.md")["status"] == "FAIL"


def test_the_word_xfail_in_another_attribute_is_not_a_mark(tmp_path):
    make_tree(tmp_path, {"p.md": '```python title="about xfail"\nvalue = 1\n```\n'})
    out = tmp_path / "out"

    done = run_job(tmp_path, out, "--strict")

    assert done.returncode == 0, done.stderr
    assert tsv_lines(out) == [HEADER, "p.md\t1\t1\tran\t"]
    assert page_json(out, "p.md")["status"] == "PASS"


def test_unmarked_failure_before_a_marked_block_is_a_failure(tmp_path):
    make_tree(
        tmp_path,
        {
            "p.md": (
                "```python\nraise ValueError('boom')\n```\n\n"
                '```python xfail="#9 later"\nvalue = 1\n```\n'
            ),
        },
    )
    out = tmp_path / "out"

    done = run_job(tmp_path, out, "--strict")

    assert done.returncode == 1, done.stderr
    assert tsv_lines(out) == [
        HEADER,
        "p.md\t1\t1\tfailed\tValueError: boom",
        "p.md\t2\t5\tnot reached\t",
    ]
    assert page_json(out, "p.md")["status"] == "FAIL"


def test_marked_block_before_an_unmarked_failure_is_xpass_and_the_page_fails(tmp_path):
    make_tree(
        tmp_path,
        {
            "p.md": (
                '```python xfail="#9 earlier"\nvalue = 1\n```\n\n'
                "```python\nraise ValueError('boom')\n```\n"
            ),
        },
    )
    out = tmp_path / "out"

    run_job(tmp_path, out)

    assert tsv_lines(out) == [
        HEADER,
        "p.md\t1\t1\txpass\t#9: ran; remove the mark",
        "p.md\t2\t5\tfailed\tValueError: boom",
    ]
    assert page_json(out, "p.md")["status"] == "FAIL"


def test_marked_page_that_times_out_is_a_failure(tmp_path):
    make_tree(
        tmp_path,
        {"p.md": '```python xfail="#9 slow"\nimport time\ntime.sleep(120)\n```\n'},
    )
    out = tmp_path / "out"

    done = run_job(tmp_path, out, "--timeout", "3", "--strict")

    assert done.returncode == 1, done.stderr
    assert tsv_lines(out) == [HEADER, "p.md\t1\t1\tnot reached\tpage timed out"]
    assert page_json(out, "p.md")["status"] == "FAIL"


def test_marked_page_failing_with_no_located_block_is_a_failure(tmp_path):
    make_tree(
        tmp_path,
        {"p.md": '```python xfail="#9 exits"\nimport sys\nsys.exit(1)\n```\n'},
    )
    out = tmp_path / "out"

    done = run_job(tmp_path, out, "--strict")

    assert done.returncode == 1, done.stderr
    assert page_json(out, "p.md")["status"] == "FAIL"
    assert [line.split("\t")[3] for line in tsv_lines(out)[1:]] == ["not reached"]


def test_summary_line_counts_xfail_and_xpass(tmp_path):
    make_tree(
        tmp_path,
        {
            "a.md": "```python xfail=\"#1 broken\"\nraise ValueError('boom')\n```\n",
            "b.md": '```python xfail="#2 was broken"\nvalue = 1\n```\n',
        },
    )

    done = subprocess.run(
        [sys.executable, str(SCRIPT), "--repo-root", str(tmp_path)],
        capture_output=True,
        text=True,
        check=False,
    )

    assert done.returncode == 0, done.stderr
    assert "pages executed: 2   PASS: 0   FAIL: 0   XFAIL: 1   XPASS: 1   fragment-only: 0" in done.stdout


@pytest.mark.parametrize(
    "mark, first",
    [("", "ran\t"), (' xfail="#9 was broken"', "xpass\t#9: ran; remove the mark")],
)
def test_a_printed_traceback_the_page_survived_is_not_the_failure(tmp_path, mark, first):
    marker = tmp_path / "reached"
    make_tree(
        tmp_path,
        {
            "p.md": (
                f"```python{mark}\n"
                "import sys, traceback\n"
                "try:\n    raise ValueError('handled')\n"
                "except Exception:\n    traceback.print_exc()\n```\n\n"
                f"```python\nopen({str(marker)!r}, 'w').close()\n"
                "from pathlib import Path\nPath('exception.json').write_text('{}')\nsys.exit(3)\n```\n"
            ),
        },
    )
    out = tmp_path / "out"

    done = run_job(tmp_path, out, "--strict", "--format", "json")

    assert done.returncode == 1, done.stderr
    assert marker.is_file()
    assert tsv_lines(out) == [
        HEADER,
        f"p.md\t1\t1\t{first}",
        "p.md\t2\t9\tnot reached\texecution unconfirmed (child exit 3, failing block unknown)",
    ]
    for page in (page_json(out, "p.md"), json.loads(done.stdout)["pages"][0]):
        assert page["status"] == "FAIL"
        assert page["returncode"] == 3
        assert page["exception_head"] == ["child exit 3, failing block unknown"]
        assert page["first_failing_block"] is None
        assert page["first_failing_doc_line"] is None


def test_a_logged_exception_then_an_abort_is_a_failure(tmp_path):
    make_tree(
        tmp_path,
        {
            "p.md": (
                '```python xfail="#9 was broken"\n'
                "import logging, os\n"
                "try:\n    raise ValueError('handled')\n"
                "except Exception:\n    logging.exception('seen')\n```\n\n"
                "```python\nos.abort()\n```\n"
            ),
        },
    )
    out = tmp_path / "out"

    done = run_job(tmp_path, out, "--strict")

    assert done.returncode == 1, done.stderr
    assert tsv_lines(out) == [
        HEADER,
        "p.md\t1\t1\txpass\t#9: ran; remove the mark",
        "p.md\t2\t9\tnot reached\texecution unconfirmed "
        f"(child exit {-signal.SIGABRT}, failing block unknown)",
    ]
    assert page_json(out, "p.md")["status"] == "FAIL"


def test_helper_from_a_marked_block_called_by_an_unmarked_block_is_a_failure(tmp_path):
    make_tree(
        tmp_path,
        {
            "p.md": (
                '```python xfail="#9 helper"\ndef h():\n    raise ValueError(\'inside\')\n```\n\n'
                "```python\nh()\n```\n"
            ),
        },
    )
    out = tmp_path / "out"

    done = run_job(tmp_path, out, "--strict")

    assert done.returncode == 1, done.stderr
    assert tsv_lines(out) == [
        HEADER,
        "p.md\t1\t1\txpass\t#9: ran; remove the mark",
        "p.md\t2\t6\tfailed\tValueError: inside",
    ]
    assert page_json(out, "p.md")["status"] == "FAIL"


def test_helper_defined_earlier_and_called_from_a_marked_block_is_xfail(tmp_path):
    make_tree(
        tmp_path,
        {
            "p.md": (
                "```python\ndef h():\n    raise ValueError('inside')\n```\n\n"
                '```python xfail="#9 helper"\nh()\n```\n'
            ),
        },
    )
    out = tmp_path / "out"

    done = run_job(tmp_path, out, "--strict")

    assert done.returncode == 0, done.stderr
    assert tsv_lines(out) == [
        HEADER,
        "p.md\t1\t1\tran\t",
        "p.md\t2\t6\txfail\t#9: ValueError: inside",
    ]
    assert page_json(out, "p.md")["status"] == "XFAIL"


def test_timeout_after_a_printed_traceback_on_a_marked_page_is_a_failure(tmp_path):
    make_tree(
        tmp_path,
        {
            "p.md": (
                '```python xfail="#9 slow"\n'
                "import sys, time, traceback\n"
                "try:\n    raise ValueError('handled')\n"
                "except Exception:\n    traceback.print_exc()\n    sys.stderr.flush()\n"
                "time.sleep(120)\n```\n"
            ),
        },
    )
    out = tmp_path / "out"

    done = run_job(tmp_path, out, "--timeout", "3", "--strict")

    assert done.returncode == 1, done.stderr
    assert tsv_lines(out) == [HEADER, "p.md\t1\t1\tnot reached\tpage timed out"]
    assert page_json(out, "p.md")["status"] == "FAIL"


def test_the_launcher_leaves_no_name_in_the_page_namespace(tmp_path):
    make_tree(
        tmp_path,
        {
            "p.md": (
                '```python xfail="#9 was broken"\n'
                "assert not [n for n in globals() if not n.startswith('__')]\n```\n"
            ),
        },
    )
    out = tmp_path / "out"

    run_job(tmp_path, out)

    assert tsv_lines(out) == [HEADER, "p.md\t1\t1\txpass\t#9: ran; remove the mark"]


def test_an_exception_saved_in_a_marked_block_and_raised_later_is_charged_to_the_later_block(tmp_path):
    make_tree(
        tmp_path,
        {
            "p.md": (
                '```python xfail="#9 was broken"\n'
                "try:\n    raise ValueError('saved')\n"
                "except ValueError as exc:\n    saved = exc\n```\n\n"
                "```python\nraise saved\n```\n"
            ),
        },
    )
    out = tmp_path / "out"

    done = run_job(tmp_path, out, "--strict")

    assert done.returncode == 1, done.stderr
    assert tsv_lines(out) == [
        HEADER,
        "p.md\t1\t1\txpass\t#9: ran; remove the mark",
        "p.md\t2\t8\tfailed\tValueError: saved",
    ]
    assert page_json(out, "p.md")["status"] == "FAIL"


def test_mark_preserves_module_docstring_and_future_annotations(tmp_path):
    make_tree(
        tmp_path,
        {
            "p.md": (
                '```python\n"""Example."""\nfrom __future__ import annotations\n```\n\n'
                '```python xfail="#9 known failure"\n'
                "def f(value: Unknown):\n    return value\n"
                "assert f.__annotations__['value'] == 'Unknown'\n"
                "assert __doc__ == 'Example.'\n"
                "raise RuntimeError('known')\n```\n"
            ),
        },
    )
    out = tmp_path / "out"

    done = run_job(tmp_path, out, "--strict")

    assert done.returncode == 0, done.stderr
    assert tsv_lines(out) == [
        HEADER,
        "p.md\t1\t1\tran\t",
        "p.md\t2\t6\txfail\t#9: RuntimeError: known",
    ]
    page = page_json(out, "p.md")
    assert page["status"] == "XFAIL"
    assert (page["first_failing_block"], page["first_failing_doc_line"]) == (2, 6)


def test_mark_cannot_excuse_a_misplaced_future_import(tmp_path):
    marker = tmp_path / "reached"
    make_tree(
        tmp_path,
        {
            "p.md": (
                f"```python\nopen({str(marker)!r}, 'w').close()\n```\n\n"
                '```python xfail="#9 known failure"\nfrom __future__ import annotations\n```\n'
            ),
        },
    )
    out = tmp_path / "out"

    done = run_job(tmp_path, out, "--strict")

    assert done.returncode == 1, done.stderr
    assert not marker.exists()
    page = page_json(out, "p.md")
    assert page["status"] == "FAIL"
    assert page["exception_head"][0].startswith("SyntaxError:")
    assert (page["first_failing_block"], page["first_failing_doc_line"]) == (2, 5)


SHOWN_OUTPUT = (
    "```python\nprint('[PREFLIGHT] a line the page leaves out')\nfor n, db in ((200, float('nan')), (1300, -104.6)):\n"
    "    print(n, 'pass' if db < -40 else 'undetermined', f'{db:.1f} dB')\n```\n\n"
    "```text\n200 undetermined nan dB\n1300 %s -98.2 dB\n```\n\n"
    "```python\nprint('done', 3e-7)\n```\n\nOne CPU printed:\n\n```text\nanything\n```\n"
)


def test_a_changed_status_word_in_a_shown_output_fails_the_page(tmp_path):
    make_tree(tmp_path, {"p.md": SHOWN_OUTPUT % "fail"})
    out = tmp_path / "out"

    done = run_job(tmp_path, out, "--strict")

    assert done.returncode == 1, done.stderr
    detail = "output shown at doc line 7 was not printed: 1300 fail -98.2 dB"
    assert tsv_lines(out) == [HEADER, f"p.md\t1\t1\tdiffers\t{detail}", "p.md\t2\t12\tran\t"]
    page = page_json(out, "p.md")
    assert (page["status"], page["exception_head"], page["first_failing_doc_line"]) == ("FAIL", [detail], 1)


def test_other_digits_and_unshown_lines_do_not_fail_the_page(tmp_path):
    make_tree(tmp_path, {"p.md": SHOWN_OUTPUT % "pass"})
    out = tmp_path / "out"

    done = run_job(tmp_path, out, "--strict")

    assert done.returncode == 0, done.stdout + done.stderr
    assert tsv_lines(out)[1:] == ["p.md\t1\t1\tran\t", "p.md\t2\t12\tran\t"]


def test_a_fragment_output_is_skipped_and_a_number_may_touch_its_unit(tmp_path):
    body = (
        "```python\nsim.add_port(...)\n```\n\n```text\nport 1 added\n```\n\n"
        "```python\nprint('peak 5.41GHz', 0.51 + 0.32j)\n```\n\n```text\npeak 5.39GHz (0.5+0.31j)\n```\n"
    )
    make_tree(tmp_path, {"p.md": body})
    out = tmp_path / "out"

    done = run_job(tmp_path, out, "--strict")

    assert done.returncode == 0, done.stdout + done.stderr
    rows = [line.split("\t")[3] for line in tsv_lines(out)[1:]]
    assert rows == ["not runnable", "ran"]
