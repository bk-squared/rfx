#!/usr/bin/env python3
"""Execute every python code block in docs/public and report what happens.

Each page's runnable blocks are concatenated in document order into one script
and executed once, because blocks on a page normally depend on earlier blocks
(``sim = rfx.Simulation(...)`` in block 1, ``sim.run()`` in block 3). A page is
therefore checked the way a reader consumes it: top to bottom, in one process.

What a PASS proves
------------------
The page's python blocks, run in order on CPU, import cleanly and complete
without raising. The script must reach a completion marker after the last
runnable block. An early zero exit counts as a failure with no known block.

What a PASS does NOT prove
--------------------------
Nothing about physics. A page can pass while printing a wrong resonance, an
unconverged result, a directivity that disagrees with the reference solver, or
an energy sum above one. It also does not check prose, numbers quoted in prose,
narrative claims, or whether the printed output matches what the page says the
output will be. Those need a human or a separate oracle. This script answers one
question only: does the code the docs tell people to run still run?

A FAIL is likewise not always a docs defect -- a block may reference a data file
the reader is expected to supply, or a third-party package that is absent here.
Read the reported exception before concluding anything.

Warnings are left at Python's default filter so the output matches what a reader
running the snippet actually sees; ``--grep-deprecations`` surfaces any
DeprecationWarning a page emits, which is how an API scheduled for removal
becomes visible before it breaks the docs.

Whole-tree job (``--output-dir DIR``)
-------------------------------------
Page order:

- pages run in sorted order of their path relative to docs/public, compared as
  plain strings;
- each page runs in its own process; a page's blocks run in document order in
  that one process;
- a failing page never stops the next page;
- within a page, blocks after the first failing block are not reached.

``DIR/pages/<page path with / replaced by _>.json`` holds what
``--only <page> --format json`` prints for that page. If multiple paths give
the same name, they get ``.1.json``, ``.2.json`` and so on in relative path
order across the full tree, even with ``--only``. Each report is written as
soon as its page ends, so a killed run keeps the finished pages. ``DIR/blocks.tsv`` has
one row per python block with the columns ``page block doc_line result detail``;
result is ``ran``, ``failed``, ``xfail``, ``xpass``, ``not reached`` or
``not runnable``.

A timed-out process leaves no record of the block it was in, so every runnable
block of a timed-out page is ``not reached`` and the first carries the detail
``page timed out``. A page that fails with no traceback frame in its script
(``sys.exit(1)``, a crash of the interpreter) is reported the same way, with
``page failed, block unknown: ...`` as the detail. So is a page whose output
cannot be decoded. A failing block is the one whose top-level statement raised,
even when the exception came from a function an earlier block defined.

Marking a block broken by a code defect
---------------------------------------
A python fence may carry ``xfail="#1234 one-line reason"``: double quotes, an
issue number, whitespace, a non-empty reason. The contract is that of
``xfail(strict=True)``:

- a marked block that fails gives row ``xfail`` and page status ``XFAIL``, which
  is not a failure;
- a marked block that runs gives row ``xpass`` and page status ``XPASS``, which
  counts as a failure, so it is red under ``--strict``. A page whose failure sits
  in a marked block is still ``XPASS`` when an earlier marked block ran;
- an unmarked failure is ``FAIL`` whatever is marked, and so is a failure with no
  known block (a timeout, a crash, undecodable output): a mark never excuses an
  unlocated failure;
- a malformed mark, or a mark on a fragment, is refused: the page is ``FAIL`` and
  nothing on it runs.

Limit: blocks after a marked failing block on its page are not reached, so a mark
hides them until the defect is fixed.

On a page with a mark, the failing block comes from the exception that ended the
process: one prelude line before the first block installs a ``sys.excepthook``
that records the line of that exception's last top-level frame in a sidecar file.
No record (``sys.exit``, an abort, a timeout) means no located exception, so the
mark excuses nothing and the page is ``FAIL``; a block up to the last traceback
the page printed is then reported as having been reached. A page with no mark
runs its blocks with no prelude.

Usage::

    python3 scripts/docs/check_public_docs_blocks.py
    python3 scripts/docs/check_public_docs_blocks.py --only measure/s-parameters
    python3 scripts/docs/check_public_docs_blocks.py --format json --strict
    python3 scripts/docs/check_public_docs_blocks.py --output-dir DIR --grep-deprecations
"""

from __future__ import annotations

import argparse
import ast
import json
import os
import re
import subprocess
import sys
import tempfile
import time
from dataclasses import asdict, dataclass, field
from pathlib import Path

DOC_EXTS = {".md", ".mdx"}
PYTHON_INFO_PREFIXES = ("python", "py")
BLOCK_MARKER = "# ===== rfx-doc-block {number} (doc line {line}) ====="
MARKER_RE = re.compile(r"^# ===== rfx-doc-block (\d+) \(doc line (\d+)\) =====$")
FENCE_RE = re.compile(r"^(\s*)(`{3,}|~{3,})[ \t]*(\S*)(.*)$")
QUOTED_RE = re.compile(r"\"[^\"]*\"|'[^']*'")
XFAIL_KEY_RE = re.compile(r"(?<![\w-])xfail(?![\w-])")
XFAIL_ATTR_RE = re.compile(r'(?<=\s)xfail="([^"]*)"(?=\s|$)')
XFAIL_VALUE_RE = re.compile(r"(#\d+)\s+(\S.*)")
PLACEHOLDER_RE = re.compile(r"<[a-z_][a-z0-9_]*>", re.IGNORECASE)
EXC_RE = re.compile(r"^[A-Za-z_][\w.]*(?:Error|Exception|Exit|Interrupt|Warning)\b")
XFAIL_SIDECAR_ENV = "RFX_DOC_BLOCK_EXCEPTION_LINE_FILE"
XFAIL_PRELUDE = (
    '(lambda sys, walk_tb, Path, script, sink, previous: setattr(sys, "excepthook", '
    "lambda kind, value, tb: (lambda lines: (lines and Path(sink).write_text(str(lines[0])), "
    "previous(kind, value, tb)))("
    '[line for frame, line in walk_tb(tb) if frame.f_code.co_filename == script '
    'and frame.f_code.co_name == "<module>"])))'
    '(__import__("sys"), __import__("traceback").walk_tb, __import__("pathlib").Path, __file__, '
    f'__import__("os").environ["{XFAIL_SIDECAR_ENV}"], __import__("sys").excepthook)'
)
TIMEOUT_RETURNCODE = 124
TIMEOUT_HEAD_PREFIX = "TimeoutExpired: exceeded --timeout"


@dataclass
class BlockReport:
    number: int
    doc_line: int
    info: str
    n_lines: int
    fragment_reason: str | None = None
    xfail: str | None = None
    # Why the block's xfail mark is refused. Not part of the JSON.
    xfail_error: str | None = None

    @property
    def is_fragment(self) -> bool:
        return self.fragment_reason is not None


@dataclass
class PageReport:
    page: str
    blocks: list[BlockReport]
    status: str = "pending"
    returncode: int | None = None
    wall_seconds: float = 0.0
    first_failing_block: int | None = None
    first_failing_doc_line: int | None = None
    exception_head: list[str] = field(default_factory=list)
    deprecations: list[str] = field(default_factory=list)
    # The block whose top-level statement raised, for blocks.tsv. Not part of the JSON.
    raising_top_level_block: int | None = None
    # On a marked page with no located exception: the last block a printed traceback
    # shows was reached, for blocks.tsv. Not part of the JSON.
    last_seen_block: int | None = None

    @property
    def n_blocks(self) -> int:
        return len(self.blocks)

    @property
    def fragments(self) -> list[BlockReport]:
        return [b for b in self.blocks if b.is_fragment]

    @property
    def runnable(self) -> list[BlockReport]:
        return [b for b in self.blocks if not b.is_fragment]


@dataclass
class RunReport:
    repo_root: str
    timeout: int
    pages: list[PageReport]

    @property
    def executed(self) -> list[PageReport]:
        return [p for p in self.pages if p.status in {"PASS", "FAIL", "XFAIL", "XPASS"}]

    @property
    def n_pass(self) -> int:
        return sum(1 for p in self.pages if p.status == "PASS")

    @property
    def n_fail(self) -> int:
        return sum(1 for p in self.pages if p.status == "FAIL")

    @property
    def n_xfail(self) -> int:
        return sum(1 for p in self.pages if p.status == "XFAIL")

    @property
    def n_xpass(self) -> int:
        return sum(1 for p in self.pages if p.status == "XPASS")

    @property
    def n_fragment_only(self) -> int:
        return sum(1 for p in self.pages if p.status == "fragment-only")

    @property
    def has_failures(self) -> bool:
        return self.n_fail > 0 or self.n_xpass > 0


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument(
        "--repo-root",
        type=Path,
        default=Path(__file__).resolve().parents[2],
        help="Path to research/rfx.",
    )
    parser.add_argument(
        "--only",
        action="extend",
        nargs="+",
        default=None,
        metavar="PAGE",
        help="Restrict to these pages, by path relative to docs/public, with or "
        "without extension (e.g. measure/s-parameters). A directory prefix "
        "selects everything under it.",
    )
    parser.add_argument(
        "--timeout",
        type=int,
        default=600,
        help="Per-page wall-clock limit in seconds (default: 600).",
    )
    parser.add_argument(
        "--grep-deprecations",
        action="store_true",
        help="Report each DeprecationWarning a page's run emitted.",
    )
    parser.add_argument("--format", choices=("text", "json"), default="text")
    parser.add_argument(
        "--strict", action="store_true",
        help="Exit nonzero on a failed page, an unexpected pass or any unmatched --only selector.",
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=None,
        metavar="DIR",
        help="Run each page in sorted order and write DIR/pages/<page>.json after "
        "each page, and DIR/blocks.tsv with one row per python block.",
    )
    return parser.parse_args()


def is_doc_file(path: Path) -> bool:
    return path.suffix in DOC_EXTS


def iter_doc_pages(public_root: Path) -> list[Path]:
    return sorted(p for p in public_root.rglob("*") if p.is_file() and is_doc_file(p))


def selects(rel_page: str, selectors: list[str]) -> bool:
    stem = rel_page.rsplit(".", 1)[0]
    for raw in selectors:
        sel = raw.strip().strip("/")
        if sel in {rel_page, stem}:
            return True
        if rel_page.startswith(f"{sel}/") or stem.startswith(f"{sel}/"):
            return True
    return False


def is_python_info(info: str) -> bool:
    lowered = info.lower()
    if not lowered:
        return False
    head = re.split(r"[^a-z0-9+]", lowered, maxsplit=1)[0]
    return head in PYTHON_INFO_PREFIXES


def parse_xfail(full_info: str) -> tuple[str | None, str | None]:
    """Return (mark value, problem) for a python fence's full info string."""
    # A quoted value of another attribute may contain the word; it is not a key.
    keys = XFAIL_KEY_RE.findall(QUOTED_RE.sub('""', full_info))
    if not keys:
        return None, None
    if len(keys) > 1:
        return None, "more than one xfail key"
    attr = XFAIL_ATTR_RE.search(full_info)
    if attr is None:
        return None, 'xfail must be written xfail="#<issue> <reason>" with double quotes'
    value = attr.group(1).strip()
    if not re.match(r"#\d+(\s|$)", value):
        return None, f'xfail value "{value}" has no issue number (#<digits>)'
    if XFAIL_VALUE_RE.fullmatch(value) is None:
        return None, f'xfail value "{value}" has no reason'
    return value, None


def extract_blocks(text: str) -> list[tuple[str, int, str, str]]:
    """Return (info, doc_line_of_fence, code, full_info) for each python fenced block."""
    lines = text.splitlines()
    blocks: list[tuple[str, int, str, str]] = []
    i = 0
    while i < len(lines):
        match = FENCE_RE.match(lines[i])
        if not match:
            i += 1
            continue
        fence, info = match.group(2), match.group(3)
        closer = re.compile(r"^\s*" + re.escape(fence[0]) + "{" + str(len(fence)) + r",}\s*$")
        body: list[str] = []
        j = i + 1
        while j < len(lines) and not closer.match(lines[j]):
            body.append(lines[j])
            j += 1
        if is_python_info(info):
            blocks.append((info, i + 1, "\n".join(body), info + match.group(4)))
        i = j + 1
    return blocks


def _is_ellipsis(node: ast.AST) -> bool:
    return isinstance(node, ast.Constant) and node.value is Ellipsis


def classify_fragment(code: str) -> str | None:
    """Return a reason if the block is a non-runnable doc fragment, else None."""
    try:
        tree = ast.parse(code)
    except SyntaxError as exc:
        if PLACEHOLDER_RE.search(code):
            return f"placeholder `<...>` (SyntaxError: {exc.msg})"
        return f"SyntaxError: {exc.msg} (line {exc.lineno})"
    # A bare `...` statement and an Ellipsis passed as an argument
    # (`sim.add_port(...)`) both parse fine but are placeholders, not code.
    # Ellipsis inside a subscript is NOT a placeholder -- `S[..., bins]` is
    # ordinary numpy indexing, and `Callable[..., int]` is a type annotation.
    for node in ast.walk(tree):
        if isinstance(node, ast.Expr) and _is_ellipsis(node.value):
            return "placeholder `...` statement"
        if isinstance(node, ast.Call):
            if any(_is_ellipsis(arg) for arg in node.args):
                return "placeholder `...` argument"
            if any(_is_ellipsis(kw.value) for kw in node.keywords):
                return "placeholder `...` argument"
    if not tree.body:
        return "no executable statements"
    return None


def build_page_report(page: Path, public_root: Path) -> PageReport:
    rel = page.relative_to(public_root).as_posix()
    blocks = []
    for n, (info, doc_line, code, full_info) in enumerate(
        extract_blocks(page.read_text(encoding="utf-8")), 1
    ):
        fragment_reason = classify_fragment(code)
        xfail, problem = parse_xfail(full_info)
        if xfail is not None and fragment_reason is not None:
            problem = f"xfail mark is on a fragment ({fragment_reason}); a mark needs a runnable block"
        blocks.append(
            BlockReport(
                number=n,
                doc_line=doc_line,
                info=info,
                n_lines=len(code.splitlines()),
                fragment_reason=fragment_reason,
                xfail=xfail,
                xfail_error=f"doc line {doc_line}: {problem}" if problem else None,
            )
        )
    return PageReport(page=rel, blocks=blocks)


def concatenate(page: Path, public_root: Path, report: PageReport) -> str:
    codes = {
        n: code
        for n, (_, _, code, _) in enumerate(extract_blocks(page.read_text(encoding="utf-8")), 1)
    }
    parts = [
        BLOCK_MARKER.format(number=b.number, line=b.doc_line) + "\n" + codes[b.number]
        for b in report.runnable
    ]
    prelude = [XFAIL_PRELUDE] if any(b.xfail for b in report.runnable) else []
    return "\n".join(prelude + parts) + "\n"


def block_for_line(script: str, lineno: int) -> tuple[int | None, int | None]:
    """Map a line in the concatenated script back to (block number, doc line)."""
    lines = script.splitlines()
    if lineno > len(lines):
        return None, None
    found: tuple[int | None, int | None] = (None, None)
    for index, line in enumerate(lines, 1):
        if index > lineno:
            break
        match = MARKER_RE.match(line)
        if match:
            found = (int(match.group(1)), int(match.group(2)))
    return found


def exception_head(output: str, limit: int = 3) -> list[str]:
    """The exception type/message lines at the end of a traceback."""
    lines = [line for line in output.splitlines() if line.strip()]
    for index in range(len(lines) - 1, -1, -1):
        if EXC_RE.match(lines[index]):
            return lines[index : index + limit]
    return lines[-limit:] if lines else []


def find_deprecations(output: str) -> list[str]:
    seen: list[str] = []
    for line in output.splitlines():
        if "DeprecationWarning" not in line:
            continue
        text = line.split("DeprecationWarning:", 1)[-1].strip() or line.strip()
        if text not in seen:
            seen.append(text)
    return seen


def _as_text(captured: str | bytes | None) -> str:
    # TimeoutExpired carries bytes even under text=True, and None for an empty stream.
    if isinstance(captured, bytes):
        return captured.decode("utf-8", "replace")
    return captured or ""


def run_page(page: Path, public_root: Path, repo_root: Path, timeout: int) -> PageReport:
    report = None
    try:
        report = build_page_report(page, public_root)
        return _execute_page(page, public_root, repo_root, timeout, report)
    except UnicodeDecodeError as exc:
        if report is None:
            report = PageReport(page=page.relative_to(public_root).as_posix(), blocks=[])
        report.status = "FAIL"
        report.exception_head = [f"UnicodeDecodeError: {exc}"]
        return report


def _execute_page(
    page: Path, public_root: Path, repo_root: Path, timeout: int, report: PageReport
) -> PageReport:
    refusals = [b.xfail_error for b in report.blocks if b.xfail_error]
    if refusals:
        report.status = "FAIL"
        report.exception_head = refusals
        return report
    if not report.runnable:
        report.status = "fragment-only" if report.blocks else "no-python-blocks"
        return report

    script = concatenate(page, public_root, report)
    env = dict(os.environ)
    env["PYTHONPATH"] = str(repo_root)
    env["JAX_PLATFORMS"] = "cpu"
    env["MPLBACKEND"] = "Agg"
    marked = any(b.xfail for b in report.runnable)
    terminating_line: int | None = None

    with tempfile.TemporaryDirectory(prefix="rfx-doc-blocks-") as workdir:
        script_path = Path(workdir) / "page_blocks.py"
        completion = Path(workdir).resolve() / f".complete-{os.urandom(8).hex()}"
        epilogue = f"__import__('pathlib').Path({str(completion)!r}).touch()\n"
        script_path.write_text(script + epilogue, encoding="utf-8")
        sidecar = Path(workdir) / "terminating_line"
        if marked:
            env[XFAIL_SIDECAR_ENV] = str(sidecar)
        started = time.monotonic()
        try:
            completed = subprocess.run(
                [sys.executable, str(script_path)],
                cwd=workdir,
                env=env,
                capture_output=True,
                text=True,
                timeout=timeout,
                check=False,
            )
            output = completed.stdout + completed.stderr
            report.returncode = completed.returncode
        except subprocess.TimeoutExpired as exc:
            output = _as_text(exc.stdout) + _as_text(exc.stderr)
            report.returncode = TIMEOUT_RETURNCODE
            report.exception_head = [f"{TIMEOUT_HEAD_PREFIX} {timeout}s"]
        report.wall_seconds = round(time.monotonic() - started, 1)
        finished = completion.is_file()
        if sidecar.exists():
            terminating_line = int(sidecar.read_text(encoding="utf-8"))

    report.deprecations = find_deprecations(output)
    if report.returncode == 0:
        if finished:
            report.status = "XPASS" if marked else "PASS"
        else:
            report.status = "FAIL"
            report.exception_head = ["Page exited with code 0 before completing all runnable blocks"]
        return report

    report.status = "FAIL"
    if not report.exception_head:
        report.exception_head = exception_head(output)
    frames = re.findall(rf'File "{re.escape(str(script_path))}", line (\d+)', output)
    if frames:
        report.first_failing_block, report.first_failing_doc_line = block_for_line(
            script, int(frames[-1])
        )
    top_level = re.findall(rf'File "{re.escape(str(script_path))}", line (\d+), in <module>', output)
    if marked:
        if terminating_line is not None:
            report.raising_top_level_block = block_for_line(script, terminating_line)[0]
        elif top_level and not _timed_out(report):
            report.last_seen_block = block_for_line(script, int(top_level[-1]))[0]
    elif top_level:
        report.raising_top_level_block = block_for_line(script, int(top_level[-1]))[0]
    report.status = _nonzero_exit_status(report)
    return report


def make_report(repo_root: Path, args: argparse.Namespace) -> RunReport:
    public_root = repo_root / "docs" / "public"
    pages: list[PageReport] = []
    for page in iter_doc_pages(public_root):
        rel = page.relative_to(public_root).as_posix()
        if args.only and not selects(rel, args.only):
            continue
        report = run_page(page, public_root, repo_root, args.timeout)
        if report.status == "no-python-blocks":
            continue
        pages.append(report)
    return RunReport(repo_root=str(repo_root), timeout=args.timeout, pages=pages)


def _timed_out(page: PageReport) -> bool:
    return (
        page.returncode == TIMEOUT_RETURNCODE
        and bool(page.exception_head)
        and page.exception_head[0].startswith(TIMEOUT_HEAD_PREFIX)
    )


def _nonzero_exit_status(page: PageReport) -> str:
    """FAIL unless the failure is located in a marked block."""
    failing = None if _timed_out(page) else page.raising_top_level_block
    marked = [b.number for b in page.runnable if b.xfail]
    if failing not in marked:
        return "FAIL"
    return "XPASS" if min(marked) < failing else "XFAIL"


def _issue(block: BlockReport) -> str:
    return (block.xfail or "").split()[0]


def _refused_rows(page: PageReport) -> list[tuple[str, int, int, str, str]]:
    note = page.exception_head[0]
    rows: list[tuple[str, int, int, str, str]] = []
    for block in page.blocks:
        carries = not block.is_fragment or block.xfail is not None or block.xfail_error is not None
        detail, note = (note, "") if carries else ("", note)
        rows.append((page.page, block.number, block.doc_line, "not reached", detail))
    return rows


def block_rows(page: PageReport) -> list[tuple[str, int, int, str, str]]:
    """One (page, block, doc_line, result, detail) row per python block."""
    if any(b.xfail_error for b in page.blocks):
        return _refused_rows(page)
    timed_out = _timed_out(page)
    failing = None if timed_out else page.raising_top_level_block
    head = page.exception_head[0] if page.exception_head else ""
    block_unknown = page.status == "FAIL" and failing is None
    pending_note = ""
    if timed_out:
        pending_note = "page timed out"
    elif block_unknown:
        pending_note = f"page failed, block unknown: {head}"

    rows: list[tuple[str, int, int, str, str]] = []
    reached = not block_unknown
    seen_through = page.last_seen_block or 0
    for block in page.blocks:
        if block.is_fragment:
            result, detail = "not runnable", block.fragment_reason or ""
        elif block.number == failing:
            result, detail = ("xfail", f"{_issue(block)}: {head}") if block.xfail else ("failed", head)
            reached = False
        elif reached or block.number <= seen_through:
            result, detail = (
                ("xpass", f"{_issue(block)}: ran; remove the mark") if block.xfail else ("ran", "")
            )
        else:
            result, detail, pending_note = "not reached", pending_note, ""
        rows.append((page.page, block.number, block.doc_line, result, detail))
    return rows


def _tsv_line(fields: tuple[object, ...]) -> str:
    cells = (re.sub(r"[\t\r\n]+", " ", str(cell)) for cell in fields)
    return "\t".join(cells) + "\n"


def report_payload(report: RunReport, wall_seconds: float) -> dict:
    payload = asdict(report)
    for page in payload["pages"]:
        del page["raising_top_level_block"]
        del page["last_seen_block"]
        for block in page["blocks"]:
            del block["xfail_error"]
    payload["has_failures"] = report.has_failures
    payload["wall_seconds"] = wall_seconds
    return payload


def _write_atomically(path: Path, content: str) -> None:
    partial = path.with_name(path.name + ".partial")
    partial.write_text(content, encoding="utf-8")
    os.replace(partial, path)


def _page_report_names(pages: list[Path], public_root: Path) -> dict[str, str]:
    groups: dict[str, list[str]] = {}
    for page in pages:
        relative = page.relative_to(public_root).as_posix()
        groups.setdefault(relative.replace("/", "_"), []).append(relative)
    names = {}
    for flat, paths in groups.items():
        for index, relative in enumerate(sorted(paths), start=1):
            names[relative] = f"{flat}.{index}.json" if len(paths) > 1 else f"{flat}.json"
    return names


def run_to_output_dir(repo_root: Path, args: argparse.Namespace) -> RunReport:
    """Run the selected pages one by one; see the module docstring for the order."""
    public_root = repo_root / "docs" / "public"
    pages_dir = args.output_dir / "pages"
    pages_dir.mkdir(parents=True, exist_ok=True)
    all_pages = iter_doc_pages(public_root)
    names = _page_report_names(all_pages, public_root)
    selected = [
        page
        for page in all_pages
        if not args.only or selects(page.relative_to(public_root).as_posix(), args.only)
    ]
    selected.sort(key=lambda page: page.relative_to(public_root).as_posix())

    pages: list[PageReport] = []
    with (args.output_dir / "blocks.tsv").open("w", encoding="utf-8", newline="") as tsv:
        tsv.write(_tsv_line(("page", "block", "doc_line", "result", "detail")))
        tsv.flush()
        for page in selected:
            started = time.monotonic()
            report = run_page(page, public_root, repo_root, args.timeout)
            listed = [] if report.status == "no-python-blocks" else [report]
            single = RunReport(repo_root=str(repo_root), timeout=args.timeout, pages=listed)
            wall_seconds = round(time.monotonic() - started, 1)
            name = names[report.page]
            _write_atomically(pages_dir / name, json.dumps(report_payload(single, wall_seconds), indent=2))
            for row in block_rows(report):
                tsv.write(_tsv_line(row))
            tsv.flush()
            pages.extend(listed)
    return RunReport(repo_root=str(repo_root), timeout=args.timeout, pages=pages)


def format_text(report: RunReport, *, show_deprecations: bool) -> str:
    header = (
        f"{'page':40s} {'#blk':>4s} {'status':13s} {'fail@blk (doc line)':>20s}  exception"
    )
    lines = [f"repo_root: {report.repo_root}", f"timeout:   {report.timeout}s", "", header, "-" * 110]
    for page in report.pages:
        if page.first_failing_block is not None:
            where = f"{page.first_failing_block} (line {page.first_failing_doc_line})"
        else:
            where = "-"
        head = page.exception_head[0] if page.exception_head else "-"
        lines.append(f"{page.page:40s} {page.n_blocks:4d} {page.status:13s} {where:>20s}  {head[:60]}")
        for extra in page.exception_head[1:]:
            lines.append(f"{'':61s}  {extra[:60]}")
        for fragment in page.fragments:
            lines.append(
                f"{'':46s}fragment: blk{fragment.number} "
                f"(doc line {fragment.doc_line}) - {fragment.fragment_reason}"
            )
        if show_deprecations:
            for text in page.deprecations:
                lines.append(f"{'':46s}DeprecationWarning: {text[:80]}")
    lines.extend(
        [
            "-" * 110,
            f"pages executed: {len(report.executed)}   PASS: {report.n_pass}   "
            f"FAIL: {report.n_fail}   XFAIL: {report.n_xfail}   XPASS: {report.n_xpass}   "
            f"fragment-only: {report.n_fragment_only}",
            f"total blocks: {sum(p.n_blocks for p in report.pages)}   "
            f"fragments: {sum(len(p.fragments) for p in report.pages)}",
        ]
    )
    return "\n".join(lines)


def main() -> int:
    args = parse_args()
    repo_root = args.repo_root.resolve()
    public_root = repo_root / "docs" / "public"
    if not public_root.is_dir():
        raise SystemExit(f"docs/public not found under {repo_root}")

    started = time.monotonic()
    missing = []
    if args.only:
        names = [page.relative_to(public_root).as_posix() for page in iter_doc_pages(public_root)]
        for selector in dict.fromkeys(args.only):
            if not any(selects(name, [selector]) for name in names):
                missing.append(selector)
                print(f"warning: --only {selector!r} matched no document", file=sys.stderr)

    report = run_to_output_dir(repo_root, args) if args.output_dir else make_report(repo_root, args)
    elapsed = round(time.monotonic() - started, 1)

    if args.format == "json":
        print(json.dumps(report_payload(report, elapsed), indent=2))
    else:
        print(format_text(report, show_deprecations=args.grep_deprecations))
        print(f"wall time: {elapsed}s")
    return 1 if args.strict and (report.has_failures or missing) else 0


if __name__ == "__main__":
    raise SystemExit(main())
