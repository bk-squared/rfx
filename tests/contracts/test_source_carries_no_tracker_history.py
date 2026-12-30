"""Comments and documentation name the reason; Git carries tracker history.
A date embedded in a cited document's filename is path data, not prose chronology.
"""

import ast
import io
from pathlib import Path
import re
import tokenize

import pytest


HISTORY = re.compile(
    r"https?://github\.com/[^/\s]+/rfx/(?:issues|pull)/\d+\b"
    r"|#\d+\b|\b(?:issue\s+|PR\s+|gh-)\d+\b"
    r"|(?<!\d)\d{4}-\d{2}(?:-\d{2})?(?![\d-])"
    r"|(?<!\d)\d{4}/\d{2}/\d{2}(?!\d)",
    re.IGNORECASE,
)
URL = re.compile(r"https?://[^\s<>`\"']+")
RFX_TRACKER_URL = re.compile(
    r"https?://github\.com/[^/\s]+/rfx/(?:issues|pull)(?:/|$)", re.IGNORECASE,
)
KEEP = {}


def _documentation_nodes(tree):
    """Standard, attribute and additional docstrings (PEP 257)."""
    for owner in ast.walk(tree):
        for field in ("body", "orelse", "finalbody"):
            body = getattr(owner, field, None)
            if not isinstance(body, list):
                continue
            previous = None
            for index, node in enumerate(body):
                is_string = (isinstance(node, ast.Expr)
                             and isinstance(node.value, ast.Constant)
                             and isinstance(node.value.value, str))
                standard = index == 0 and isinstance(
                    owner, (ast.Module, ast.ClassDef, ast.FunctionDef, ast.AsyncFunctionDef))
                follows_documentation = isinstance(previous, ast.Expr) and isinstance(
                    previous.value, ast.Constant) and isinstance(previous.value.value, str)
                attribute = isinstance(previous, (ast.Assign, ast.AnnAssign))
                if is_string and (standard or attribute or follows_documentation):
                    yield node
                previous = node


def _history(source, relative):
    """Return locations and used Keep entries without importing the package.
    Only external citation URLs are masked because they may contain dates or numeric URL fragments.
    """
    tree = ast.parse(source)
    documentation = {(n.lineno, n.col_offset, n.end_lineno, n.end_col_offset)
                     for n in _documentation_nodes(tree)}
    violations = []
    used = set()
    for token in tokenize.generate_tokens(io.StringIO(source).readline):
        in_doc = any((start, column) <= token.start and token.end <= (end, end_column)
                     for start, column, end, end_column in documentation)
        if token.type != tokenize.COMMENT and not (token.type == tokenize.STRING and in_doc):
            continue
        text = token.string
        for entry in KEEP:
            if entry[0] == relative and entry[1] in text:
                used.add(entry)
                text = text.replace(entry[1], " " * len(entry[1]))
        text = URL.sub(lambda match: match.group() if RFX_TRACKER_URL.match(match.group())
                       else " " * len(match.group()), text)
        for match in HISTORY.finditer(text):
            line = token.start[0] + text[:match.start()].count("\n")
            violations.append(f"{relative}:{line}: {match.group()}")
    return violations, used


@pytest.mark.source_scan
def test_source_carries_no_tracker_history():
    package = Path(__file__).resolve().parents[2] / "rfx"
    violations = []
    used = set()
    for path in sorted(package.rglob("*.py")):
        found, kept = _history(path.read_text(encoding="utf-8"),
                               path.relative_to(package).as_posix())
        violations.extend(found)
        used.update(kept)
    assert not violations, "Tracker history in source documentation:\n" + "\n".join(violations)
    assert used == set(KEEP), f"Stale Keep entries: {set(KEEP) - used}"
