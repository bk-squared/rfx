"""Collect repository reads in one interpreter, deferring git filtering to merge."""

import json
import os
import sys
from pathlib import Path
from uuid import uuid4


def _import_listing():
    """Ignore finder scans, but keep explicit listings in a module being collected."""
    frame = sys._getframe(2)
    while frame:
        module = frame.f_globals.get("__name__") or ""
        if module not in ("pathlib", "os", "glob"):
            return module.startswith(("importlib.", "_frozen_importlib"))
        frame = frame.f_back
    return False


class Recorder:
    def __init__(self, root, output):
        self.root = os.path.realpath(root)
        self.output = Path(output)
        self.current = None
        self.reads = {}

    def dump(self):
        self.output.mkdir(parents=True, exist_ok=True)
        path = self.output / f"reads-{uuid4().hex}.json"
        path.write_text(json.dumps({k: sorted(v) for k, v in self.reads.items()}))

    def add(self, path, base=None, directory=False):
        if isinstance(path, int) or not path:
            return
        path = os.fsdecode(path)
        if not os.path.isabs(path):
            path = os.path.join(base or os.getcwd(), path)
        path = os.path.abspath(path)
        if path != self.root and not path.startswith(self.root + os.sep):
            return
        name = os.path.relpath(path, self.root)
        head, cache, tail = name.rpartition("__pycache__" + os.sep)
        if cache and tail.endswith(".pyc") and os.sep not in tail:
            name = head + tail.split(".", 1)[0] + ".py"
        if directory:
            name += "/"
        self.reads[self.current].add(name)

    def glob(self, base, pattern):
        prefix = Path(os.fsdecode(base))
        for part in Path(os.fsdecode(pattern)).parts:
            if any(char in part for char in "*?["):
                break
            prefix /= part
        else:
            prefix = prefix.parent
        self.add(prefix, directory=True)

    def hook(self, event, args):
        if self.current is None:
            return
        try:
            if event == "open":
                path, _, flags = args
                if flags & os.O_ACCMODE != os.O_WRONLY:
                    self.add(path)
            elif event in ("os.listdir", "os.scandir"):
                if not _import_listing():
                    self.add(args[0] if args[0] is not None else ".", directory=True)
            elif event == "glob.glob/2" and not _import_listing():
                self.glob(args[2] or ".", args[0])
            elif event in ("pathlib.Path.glob", "pathlib.Path.rglob") and not _import_listing():
                base, pattern = args
                self.glob(base, "**/" + pattern if event.endswith(".rglob") else pattern)
            elif event == "subprocess.Popen":
                executable, argv, cwd, _ = args
                base = os.fsdecode(cwd) if cwd else None
                self.add(executable, base)
                for arg in [argv] if isinstance(argv, (str, bytes)) else argv:
                    value = os.fsdecode(arg)
                    self.add(value, base)
                    for token in value.replace("=", " ").split():
                        self.add(token.strip("'\""), base)
        except (OSError, TypeError, ValueError, KeyError):
            return
