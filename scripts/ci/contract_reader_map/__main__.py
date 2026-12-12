"""Merge raw shard directories with python -m scripts.ci.contract_reader_map DIR ..."""

import argparse
import json
import subprocess
from pathlib import Path

from scripts.ci.changed_paths import is_code_path


def merge(root, folders):
    commit = subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=root, text=True).strip()
    tree = subprocess.check_output(["git", "ls-tree", "-rz", commit], cwd=root, text=True)
    blobs = {}
    directories = set()
    for entry in tree.split("\0"):
        if entry:
            metadata, path = entry.split("\t", 1)
            blobs[path] = metadata.split()[2]
            directories.update(parent.as_posix() for parent in Path(path).parents)
    readers = {}
    for folder in folders:
        for raw in folder.rglob("reads-*.json"):
            for name, paths in json.loads(raw.read_text()).items():
                selected = readers.setdefault(name, set())
                for path in paths:
                    if path in directories:
                        path += "/"
                    if not is_code_path(path):
                        selected.add(path)
    if not readers:
        raise ValueError("No contract measurements found")
    return {
        "version": 2,
        "rfx_commit": commit,
        "blobs": {name: blobs[name] for name in readers if name in blobs},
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
