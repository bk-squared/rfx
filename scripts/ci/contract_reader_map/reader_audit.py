"""Collect repository reads in one interpreter, deferring git filtering to merge."""

import json
import os
import re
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


_PYTHON_FLAGS = r"-[bBdEhiIOPqRsStuvVx]*"


def _takes_option_value(arg):
    return arg == "--check-hash-based-pycs" or re.fullmatch(_PYTHON_FLAGS + "[WX]", arg) is not None


def _python_options(args):
    """Normalize attached -c and return only the interpreter options."""
    options = iter(enumerate(args[1:], 1))
    for index, arg in options:
        if _takes_option_value(arg):
            next(options, None)
            continue
        if not arg.startswith("-") or arg in ("-", "--") or arg.startswith("-m"):
            return args[1:index]
        match = re.match(f"({_PYTHON_FLAGS})c", arg)
        if match:
            prefix = match[1]
            parts = [prefix, "-c"] if prefix != "-" else ["-c"]
            if match.end() < len(arg):
                parts.append(arg[match.end():])
            args[index:index + 1] = parts
            return args[1:index] + parts[:1]
    return args[1:]


class Recorder:
    def __init__(self, root, output):
        self.root = os.path.realpath(root)
        self.output = Path(output)
        self.current = None
        self.reads = {}
        self.fixture_reads = None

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
        path = os.path.realpath(path)
        if path != self.root and not path.startswith(self.root + os.sep):
            return
        name = os.path.relpath(path, self.root)
        head, cache, tail = name.rpartition("__pycache__" + os.sep)
        if cache and tail.endswith(".pyc") and os.sep not in tail:
            name = head + tail.split(".", 1)[0] + ".py"
        if directory:
            name += "/"
        self.reads[self.current].add(name)
        if self.fixture_reads is not None:
            self.fixture_reads.add(name)
        return name

    def glob(self, base, pattern):
        prefix = Path(os.fsdecode(base))
        for part in Path(os.fsdecode(pattern)).parts:
            if any(char in part for char in "*?["):
                break
            prefix /= part
        else:
            prefix = prefix.parent
        self.add(prefix, directory=True)

    def listing(self, path, fd=None):
        if isinstance(path, int):
            path, fd = ".", path
        base = None
        if fd is not None and not os.path.isabs(path):
            try:
                base = os.readlink(f"/proc/self/fd/{fd}")
            except OSError:
                self.add(self.root, directory=True)
                return
        self.add(path, base, directory=True)

    def git(self, args, base):
        commands = {"ls-files", "ls-tree", "grep", "log", "diff"}
        for index, arg in enumerate(args):
            if arg == "-C" and index + 1 < len(args):
                base = os.path.join(base, args[index + 1])
            if arg in commands:
                rest = args[index + 1:]
                if "--" in rest:
                    specs = rest[rest.index("--") + 1:]
                elif arg == "ls-files" and all(x == "-z" or not x.startswith("-") for x in rest):
                    specs = [x for x in rest if x != "-z"]
                else:
                    self.add(self.root, directory=True)
                    specs = [x for x in rest if not x.startswith("-")]
                if not specs:
                    self.add(self.root, directory=True)
                for spec in specs:
                    if spec.startswith(":") or any(c in spec for c in "*?["):
                        self.add(self.root, directory=True)
                    else:
                        self.add(spec, base, directory=not Path(spec).suffix)
                return

    def subprocess(self, executable, argv, cwd, env):
        base = os.fsdecode(cwd) if cwd else os.getcwd()
        if cwd:
            self.add(base, directory=True)
        if isinstance(argv, (str, bytes, os.PathLike)):
            argv = [os.fspath(argv)]
        args = [os.fsdecode(arg) for arg in argv]
        program = os.path.basename(os.fsdecode(executable or args[0]))
        if program == "git":
            self.git(args[1:], base)
        self.add(executable or args[0], base)
        env = os.environ if env is None else env
        pythonpath = env.get("PYTHONPATH")
        if pythonpath is None and isinstance(env, dict):
            pythonpath = env.get(b"PYTHONPATH")
        entries = [] if pythonpath is None else os.fsdecode(pythonpath).split(os.pathsep)
        roots = [os.path.realpath(os.path.join(base, entry)) for entry in entries]
        for root in roots:
            self.add(root, directory=True)
        python = program.startswith(("python", "pypy"))
        flags = _python_options(args) if python else args[1:]
        isolated = any(arg.startswith("-") and not arg.startswith("--")
                       and any(flag in arg for flag in "ISE") for arg in flags)
        instrumented = (
            os.path.dirname(os.path.realpath(__file__)) in roots and not isolated
            and all(env.get(key) for key in ("RFX_READER_TEST", "RFX_READER_ROOT", "RFX_READER_DIR"))
        )
        for index, value in enumerate(args[1:], 1):
            if args[index - 1] == "-c":
                if not (index == 2 and instrumented and python):
                    self.add(self.root, directory=True)
                continue
            if not value.startswith("-"):
                self.add(value, base, directory=value.endswith(os.sep))
            for token in value.replace("=", " ").split():
                token = token.strip("'\"")
                if os.sep in token and not token.startswith("-"):
                    self.add(token, base)

        if instrumented or not program.startswith(("python", "pypy", "pytest")):
            return
        options = iter(args[1:])
        for arg in options:
            if _takes_option_value(arg):
                next(options, None)
                continue
            if arg in ("-m", "-c", "-"):
                break
            if not arg.startswith("-"):
                self.add(Path(arg).parent, base, directory=True)
                break
        for flag, module in zip(args, args[1:]):
            if flag in ("-m", "-p") and all(part.isidentifier() for part in module.split(".")):
                for root in [*roots, base]:
                    path = Path(root, *module.split("."))
                    for candidate in (path.with_suffix(".py"), path / "__init__.py"):
                        if candidate.is_file():
                            self.add(candidate)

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
                    self.listing(args[0] if args[0] is not None else ".")
            elif event == "os.fwalk":
                self.listing(args[0], args[4])
            elif event == "glob.glob/2" and not _import_listing():
                self.glob(args[2] or ".", args[0])
            elif event in ("pathlib.Path.glob", "pathlib.Path.rglob") and not _import_listing():
                base, pattern = args
                self.glob(base, "**/" + pattern if event.endswith(".rglob") else pattern)
            elif event == "subprocess.Popen":
                self.subprocess(*args)
        except (OSError, TypeError, ValueError, KeyError):
            return
