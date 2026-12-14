"""Merge raw shard directories with python -m scripts.ci.contract_reader_map DIR ..."""

import argparse
import json
import subprocess
from pathlib import Path

from scripts.ci.changed_paths import is_code_path
from scripts.ci.check_data_budget import TEXT_BYTE_BUDGET


def collect(folders):
    readers = {}
    fixtures = {}
    users = {}
    for folder in folders:
        for raw in folder.rglob("reads-*.json"):
            for name, paths in json.loads(raw.read_text()).items():
                if name.startswith("fixture:"):
                    fixtures.setdefault(name, set()).update(paths)
                elif name.startswith("users:"):
                    users[name.removeprefix("users:")] = paths
                else:
                    readers.setdefault(name, set()).update(paths)
    for fixture, paths in fixtures.items():
        for name in users[fixture]:
            readers[name].update(paths)
    if not readers:
        raise ValueError("No contract measurements found")
    return {name: sorted(paths) for name, paths in readers.items()}


def merge(root, readers, *, shard=False):
    commit = subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=root, text=True).strip()
    tree = subprocess.check_output(["git", "ls-tree", "-rz", commit], cwd=root).decode()
    blobs = {}
    directories = set()
    for entry in tree.split("\0"):
        if entry:
            metadata, path = entry.split("\t", 1)
            blobs[path] = metadata.split()[2]
            directories.update(parent.as_posix() for parent in Path(path).parents)
    allowed = {path: path for path in blobs}
    for directory in directories:
        allowed[directory] = allowed[directory + "/"] = directory + "/"
    safe = {
        name: sorted({allowed.get(path, "./") for path in paths})
        for name, paths in readers.items()
        if name in blobs and name.startswith("tests/contracts/")
    }
    if shard:
        return safe
    return {
        "version": 4,
        "rfx_commit": commit,
        "blobs": {
            name: blob for name, blob in blobs.items()
            if name in ("conftest.py", "tests/conftest.py")
            or (name.startswith("tests/contracts/") and name.endswith(".py"))
        },
        "dependencies": {
            name: {path: blobs[path] for path in paths
                   if path in blobs and not path.startswith(("rfx/", "validation/", "examples/"))}
            for name, paths in safe.items()
        },
        "files": {
            name: [path for path in paths if not is_code_path(path)]
            for name, paths in safe.items()
        },
    }


def compact(data, budget=TEXT_BYTE_BUDGET):
    """Fit whole rows under budget. Omitted files always run.

    The selector checks inventory blobs before any per-file dependencies.
    Only a root-only row adds no coverage and cannot avoid a test run.
    """
    def encode(value):
        return json.dumps(value, separators=(",", ":"), sort_keys=True)

    full = encode(data) + "\n"
    if len(full) <= budget:
        return full

    inventory = data["blobs"]
    dependencies = {
        name: {path: blob for path, blob in deps.items() if inventory.get(path) != blob}
        for name, deps in data["dependencies"].items()
    }
    data = {**data, "dependencies": dependencies}
    keys = ("files", "dependencies")
    result = {**data, **{key: {} for key in keys}}
    remaining = budget - len(encode(result)) - 1

    if remaining < 0:
        raise ValueError("Contract inventory alone exceeds the reader map budget")

    def cost(name):
        return sum(len(encode(name)) + 2 + len(encode(data[key][name])) for key in keys)

    rows = sorted((paths == ["./"], cost(name), name) for name, paths in data["files"].items())
    for _, size, name in rows:
        if size <= remaining:
            for key in keys:
                result[key][name] = data[key][name]
            remaining -= size
    return encode(result) + "\n"


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("folders", type=Path, nargs="+")
    parser.add_argument("--shard-output", type=Path)
    args = parser.parse_args()
    data = merge(Path.cwd(), collect(args.folders), shard=bool(args.shard_output))
    if args.shard_output:
        args.shard_output.write_text(json.dumps(data))
    else:
        Path(".contract_readers.json").write_text(compact(data))


if __name__ == "__main__":
    main()
