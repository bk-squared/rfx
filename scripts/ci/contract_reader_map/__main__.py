"""Merge raw shard directories with python -m scripts.ci.contract_reader_map DIR ..."""

import argparse
import json
import subprocess
from pathlib import Path

from scripts.ci.changed_paths import is_code_path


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


def merge(root, readers):
    commit = subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=root, text=True).strip()
    tree = subprocess.check_output(["git", "ls-tree", "-rz", commit], cwd=root, text=True)
    blobs = {}
    directories = set()
    for entry in tree.split("\0"):
        if entry:
            metadata, path = entry.split("\t", 1)
            blobs[path] = metadata.split()[2]
            directories.update(parent.as_posix() for parent in Path(path).parents)
    files = {}
    dependencies = {}
    for name, paths in readers.items():
        dependencies[name] = {
            path: blobs[path] for path in paths
            if path in blobs and not path.startswith(("rfx/", "validation/", "examples/"))
        }
        normalized = {path + "/" if path in directories else path for path in paths}
        files[name] = sorted(path for path in normalized if not is_code_path(path))
    return {
        "version": 3,
        "rfx_commit": commit,
        "blobs": {name: blobs[name] for name in readers if name in blobs},
        "dependencies": dependencies,
        "files": files,
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("folders", type=Path, nargs="+")
    parser.add_argument("--shard-output", type=Path)
    args = parser.parse_args()
    readers = collect(args.folders)
    if args.shard_output:
        args.shard_output.write_text(json.dumps(readers))
    else:
        data = merge(Path.cwd(), readers)
        Path(".contract_readers.json").write_text(json.dumps(data, indent=2, sort_keys=True) + "\n")


if __name__ == "__main__":
    main()
