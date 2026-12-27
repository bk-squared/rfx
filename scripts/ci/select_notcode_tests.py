"""Select tests with literal file or directory readers of changed not-code paths.

Literal path joins count as the paths they build, without rereading their parts.
Standalone one-component constants match only an exact changed path; other
constants and joined directories can match ancestors, even after deletion.
Absolute paths, parent traversal and code paths are excluded. Imported helpers
propagate readers transitively to their test importers outside tests/contracts.
The literal text of an f-string is read as a constant, so its leading directory
can match. Paths built by helper functions, format, globs or variables, and the
variable parts of f-strings, are invisible; such tests must live in
tests/contracts to run on not-code changes.
"""

from __future__ import annotations

import argparse
import ast
import hashlib
import io
import json
import sys
import subprocess
from functools import lru_cache
from pathlib import Path
from collections.abc import Iterable, Sequence

from changed_paths import is_code_path, is_pytest_file, is_test_file, normalize


def _candidates(tree: ast.AST) -> set[tuple[str, bool]]:
    """Read trailing literal runs in joins once, excluding body docstrings."""
    excluded = set()
    joined = []

    def string(node):
        return isinstance(node, ast.Constant) and isinstance(node.value, str)

    def parts(node):
        if isinstance(node, ast.BinOp) and isinstance(node.op, ast.Div):
            return parts(node.left) + [node.right]
        if isinstance(node, ast.Call) and ast.unparse(node.func) in (
            "Path", "pathlib.Path", "PurePosixPath"
        ) and len(node.args) == 1 and not node.keywords and string(node.args[0]):
            return [node.args[0]]
        return [node]

    for node in ast.walk(tree):
        if isinstance(node, (ast.Module, ast.ClassDef, ast.FunctionDef, ast.AsyncFunctionDef)):
            if node.body and isinstance(node.body[0], ast.Expr) and string(node.body[0].value):
                excluded.add(id(node.body[0].value))
        run = []
        if isinstance(node, ast.BinOp) and isinstance(node.op, ast.Div):
            run = parts(node)
        elif isinstance(node, ast.Call) and ast.unparse(node.func) == "os.path.join":
            run = node.args
        trailing = []
        for part in reversed(run):
            if not string(part):
                break
            trailing.insert(0, part)
        if trailing:
            joined.append((node, trailing))
    consumed = set()
    candidates = set()
    for node, run in joined:
        if id(node) in consumed:
            continue
        consumed.update(id(part) for part in run)
        consumed.update(id(child) for child in ast.walk(node) if isinstance(child, ast.BinOp))
        candidates.add(("/".join(part.value for part in run), True))
    for node in ast.walk(tree):
        if string(node) and id(node) not in excluded and id(node) not in consumed:
            candidates.add((node.value, "/" in node.value.replace("\\", "/")))
    return candidates


def _literal_paths(candidates, root, changed, test_paths=False):
    paths = set()
    for value, directory in candidates:
        if Path(value.strip().replace("\\", "/")).is_absolute():
            continue
        path = normalize(value).rstrip("/")
        if (not path or path in (".", "..") or ".." in Path(path).parts
                or (is_code_path(path) and not (test_paths and path.startswith("tests/")))):
            continue
        try:
            if path in changed or directory and (
                any(target.startswith(path + "/") for target in changed) or (root / path).exists()
            ):
                paths.add((path, directory))
        except (OSError, ValueError):
            continue
    return paths


def literal_paths(source: str, root: Path, changed: Iterable[str] = ()) -> set[str]:
    """Find joined or standalone not-code readers outside body docstrings."""
    return {path for path, _ in _literal_paths(_candidates(ast.parse(source)), root, set(changed))}


def _imports(tree: ast.AST, module: str) -> set[str]:
    imports = set()
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            imports.update(alias.name for alias in node.names)
        elif isinstance(node, ast.ImportFrom):
            base = node.module or ""
            if node.level:
                base = ".".join(module.split(".")[:-node.level] + ([base] if base else []))
            imports.add(base)
            imports.update((base + "." if base else "") + alias.name for alias in node.names)
    return imports


@lru_cache(maxsize=None)
def _scan(root: Path):
    """Cache candidates and module imports once per repository root."""
    entries = {}
    modules = {}
    for file in sorted((root / "tests").rglob("*.py")):
        relative = file.relative_to(root).as_posix()
        if relative.startswith("tests/contracts/"):
            continue
        tree = ast.parse(file.read_text(encoding="utf-8"))
        module = relative[:-3].replace("/", ".")
        modules.setdefault(module.removesuffix(".__init__"), set()).add(relative)
        modules.setdefault(file.stem, set()).add(relative)
        imports = _imports(tree, module)
        entries[relative] = (_candidates(tree), imports, file.name.startswith("test_"))
    return {
        file: (candidates, {target for name in imports for target in modules.get(name, ())}, test)
        for file, (candidates, imports, test) in entries.items()
    }


def select_tests(paths: Iterable[str], root: Path) -> list[str]:
    """Return tests reading changed paths directly or through imported helpers."""
    changed = {normalize(path) for path in paths if normalize(path)}
    entries = _scan(root.resolve())
    matched = {
        file for file, (candidates, imports, test) in entries.items()
        if any(path == reader or directory and path.startswith(reader + "/")
               for reader, directory in _literal_paths(candidates, root, changed) for path in changed)
    }
    while True:
        propagated = {file for file, (_, imports, _) in entries.items()
                      if imports & {name for name in matched if not entries[name][2]}}
        if propagated <= matched:
            break
        matched.update(propagated)
    return sorted(file for file in matched if is_pytest_file(file))


def _dynamic_existence_check(tree: ast.AST) -> bool:
    """Keep runtime existence checks that leave no file-open audit event."""
    def literal(node):
        return isinstance(node, ast.Constant) and isinstance(node.value, str)

    predicates = {"is_file", "is_dir", "exists", "isfile", "isdir", "lexists"}
    aliases = {
        alias.asname or alias.name
        for node in ast.walk(tree)
        if isinstance(node, ast.ImportFrom) and node.module == "os.path"
        for alias in node.names if alias.name in predicates
    }
    for call in ast.walk(tree):
        if not isinstance(call, ast.Call):
            continue
        func = call.func
        if isinstance(func, ast.Attribute) and func.attr in predicates:
            path = call.args[0] if call.args else func.value
        elif isinstance(func, ast.Name) and func.id in aliases:
            if not call.args:
                return True
            path = call.args[0]
        else:
            continue
        while isinstance(path, ast.BinOp) and isinstance(path.op, ast.Div):
            if not literal(path.right):
                return True
            path = path.left
        if (isinstance(path, ast.Call) and ast.unparse(path.func) in ("Path", "pathlib.Path")
                and len(path.args) == 1 and not path.keywords):
            path = path.args[0]
        if (isinstance(path, ast.Call) and ast.unparse(path.func) == "os.path.join"
                and path.args and not path.keywords and all(map(literal, path.args))):
            continue
        if not literal(path):
            return True
    return False


def _valid_blobs(blobs):
    return isinstance(blobs, dict) and all(
        path and "\0" not in path and not Path(path).is_absolute() and ".." not in Path(path).parts
        and isinstance(blob, str) and len(blob) in (40, 64)
        and all(c in "0123456789abcdef" for c in blob)
        for path, blob in blobs.items()
    )


def select_contracts(paths: Iterable[str], root: Path) -> list[str] | None:
    """Return measured readers and unmeasured files, or None for the full suite."""
    try:
        data = json.loads((root / ".contract_readers.json").read_text(encoding="utf-8"))
    except (OSError, ValueError, RecursionError):
        return None
    if not isinstance(data, dict) or type(data.get("version")) is not int or data["version"] != 4:
        return None
    blobs = data.get("blobs")
    if not _valid_blobs(blobs):
        return None
    readers = data.get("files")
    if not isinstance(readers, dict) or any(
        not isinstance(items, list) or not all(isinstance(item, str) and item for item in items)
        for items in readers.values()
    ):
        return None

    dependencies = data.get("dependencies")
    if (not isinstance(dependencies, dict) or dependencies.keys() != readers.keys()
            or not all(map(_valid_blobs, dependencies.values()))):
        return None

    @lru_cache(maxsize=None)
    def matches(path, blob):
        file = root / path
        try:
            if not file.is_file() or not file.resolve().is_relative_to(resolved_root):
                return False
            source = file.read_bytes()
        except (OSError, RuntimeError):
            return False
        digest = hashlib.sha1 if len(blob) == 40 else hashlib.sha256
        return digest(f"blob {len(source)}\0".encode() + source).hexdigest() == blob

    changed = {path for path in paths if path and not is_code_path(path)}
    resolved_root = root.resolve()
    inventory = {
        file.relative_to(root).as_posix() for file in (root / "tests/contracts").rglob("*.py")
        if file.is_file()
    }
    inventory.update(name for name in ("conftest.py", "tests/conftest.py") if (root / name).is_file())
    if (not inventory or inventory != blobs.keys() or not readers.keys() <= inventory
            or not all(matches(name, blob) for name, blob in blobs.items())):
        return None

    covered = {path for items in readers.values() for path in items if path != "./"}
    targets = set()
    for path in changed:
        aliases = {path}
        try:
            resolved = (resolved_root / path).resolve()
        except (OSError, RuntimeError):
            return None
        if resolved.is_relative_to(resolved_root):
            aliases.add(resolved.relative_to(resolved_root).as_posix())
        parents = {parent.as_posix() + "/" for name in aliases for parent in Path(name).parents}
        if covered.isdisjoint(aliases | parents):
            return None
        targets.update(aliases | parents)

    selected = []
    for name in inventory:
        file = root / name
        if not is_pytest_file(name):
            continue
        if name in readers and targets.isdisjoint(readers[name]):
            if all(matches(path, blob) for path, blob in dependencies[name].items()):
                tree = ast.parse(file.read_bytes())
                literals = _literal_paths(_candidates(tree), root, changed)
                if not _dynamic_existence_check(tree) and not any(
                    path == reader or directory and path.startswith(reader + "/")
                    for reader, directory in literals for path in changed
                ):
                    continue
        if any(char.isspace() for char in name):
            return None
        selected.append(name)
    return sorted(selected)


def _test_sources(root: Path, head: str | None):
    """Read the requested revision in one batch, including tests outside contracts."""
    if not head:
        for file in (root / "tests").rglob("*.py"):
            name = file.relative_to(root).as_posix()
            if is_pytest_file(name) and file.is_file():
                yield name, file.read_bytes()
        return
    tree = subprocess.check_output(["git", "ls-tree", "-r", "-z", head, "--", "tests/"], cwd=root)
    entries = []
    for record in tree.split(b"\0"):
        if record:
            meta, raw_path = record.split(b"\t", 1)
            path = raw_path.decode()
            _, kind, oid = meta.split()
            if kind == b"blob" and is_pytest_file(path):
                entries.append((path, oid))
    objects = io.BytesIO(subprocess.check_output(
        ["git", "cat-file", "--batch"], cwd=root, input=b"".join(oid + b"\n" for _, oid in entries),
    ))
    for name, oid in entries:
        header = objects.readline().split()
        if header[:2] != [oid, b"blob"]:
            raise ValueError(f"Missing test source for {name}")
        source = objects.read(int(header[2]))
        if objects.read(1) != b"\n":
            raise ValueError(f"Incomplete test source for {name}")
        yield name, source


def select_test_only(paths: Iterable[str], root: Path, head: str | None = None) -> list[str]:
    """Select surviving changes, their direct test importers and literal contract readers."""
    changed = {normalize(path) for path in paths if is_test_file(path)}
    modules = {path[:-3].replace("/", ".") for path in changed}
    modules.update(Path(path).stem for path in changed)
    selected = set()
    for file, source in _test_sources(root, head):
        tree = ast.parse(source, filename=file)
        if file in changed or modules & _imports(tree, file[:-3].replace("/", ".")):
            selected.add(file)
            continue
        if not file.startswith("tests/contracts/"):
            continue
        readers = _literal_paths(_candidates(tree), root, changed, True)
        if any(path == reader or directory and path.startswith(reader + "/")
               for reader, directory in readers for path in changed):
            selected.add(file)
    if any(any(char.isspace() for char in path) for path in selected):
        raise ValueError("Selected paths cannot contain whitespace")
    return sorted(selected)


def main(argv: Sequence[str] | None = None) -> int:
    """Read arguments or a NUL-separated diff and print one selected file per line."""
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--contracts", action="store_true")
    parser.add_argument("--test-only", action="store_true")
    parser.add_argument("--head")
    parser.add_argument("paths", nargs="*")
    parser.add_argument("--stdin", action="store_true")
    parser.add_argument("--null", "-z", action="store_true")
    args = parser.parse_args(argv)
    paths = list(args.paths)
    if args.stdin:
        paths.extend(sys.stdin.read().split("\0") if args.null else sys.stdin.read().splitlines())
    root = Path(__file__).resolve().parents[2]
    if args.contracts:
        contracts = select_contracts(paths, root)
        print("all" if contracts is None else " ".join(contracts) or "none")
        return 0
    selected = select_test_only(paths, root, args.head) if args.test_only else select_tests(paths, root)
    if selected:
        print("\n".join(selected))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
