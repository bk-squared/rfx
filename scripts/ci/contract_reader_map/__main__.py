"""Merge raw shard directories with python -m scripts.ci.contract_reader_map DIR ..."""

import argparse
import json
import subprocess
from pathlib import Path

from scripts.ci.changed_paths import is_code_path


def merge(root, folders):
    tracked = subprocess.check_output(["git", "ls-files", "-z"], cwd=root, text=True)
    paths = set(tracked.split("\0")) - {""}
    files = {path for path in paths if not is_code_path(path)}
    parents = {parent.as_posix() for path in paths for parent in Path(path).parents}
    directories = {name for name in parents if not is_code_path(name + "/")}
    readers = {}
    for folder in folders:
        for raw in folder.rglob("reads-*.json"):
            for name, paths in json.loads(raw.read_text()).items():
                selected = readers.setdefault(name, set())
                for path in paths:
                    if path in files:
                        selected.add(path)
                    elif path.rstrip("/") in directories:
                        selected.add(path.rstrip("/") + "/")
    if not readers:
        raise ValueError("No contract measurements found")
    commit = subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=root, text=True).strip()
    return {
        "version": 1,
        "rfx_commit": commit,
        "files": {name: sorted(paths) for name, paths in readers.items()},
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("folders", type=Path, nargs="+")
    parser.add_argument("--shard-output", type=Path)
    args = parser.parse_args()
    data = merge(Path.cwd(), args.folders)
    if args.shard_output:
        args.shard_output.write_text(json.dumps(data["files"]))
    else:
        Path(".contract_readers.json").write_text(json.dumps(data, indent=2, sort_keys=True) + "\n")


if __name__ == "__main__":
    main()
