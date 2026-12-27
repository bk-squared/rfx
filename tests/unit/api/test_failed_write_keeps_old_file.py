"""A write that fails partway leaves the earlier result on disk, and nothing else beside it."""
from contextlib import nullcontext
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest

import rfx.io


def _touchstone(path, monkeypatch):
    original, calls = rfx.io._format_frequency_block, []

    def fails_on_the_second_frequency(*args, **kwargs):
        calls.append(1)
        if len(calls) == 2:
            raise OSError("disk full")
        return original(*args, **kwargs)

    monkeypatch.setattr(rfx.io, "_format_frequency_block", fails_on_the_second_frequency)
    rfx.io.write_touchstone(path, np.zeros((2, 2, 3), complex), np.array([1e9, 2e9, 3e9]))


def _training_data(path, monkeypatch):
    from rfx.surrogate import export_training_data

    def half(target, **_):
        with (open(target, "wb") if isinstance(target, str) else nullcontext(target)) as stream:
            stream.write(b"half")
        raise OSError("disk full")

    monkeypatch.setattr(np, "savez", half)
    sweep = SimpleNamespace(param_values=np.arange(2.0), param_name="gap", time_series=np.zeros((2, 5, 1)))
    export_training_data(sweep, output_path=path)


def _artifact_json(path, monkeypatch):
    from rfx.artifacts import _write_json

    def half(self, text, **_):
        with self.open("w") as stream:
            stream.write(text[:4])
        raise OSError("disk full")

    monkeypatch.setattr(Path, "write_text", half)
    _write_json(path, {"status": "new"})


@pytest.mark.parametrize("write, name", [(_touchstone, "line.s2p"), (_training_data, "sweep.npz"),
                                         (_artifact_json, "report.json")])
def test_a_failed_write_keeps_the_old_file(write, name, tmp_path, monkeypatch):
    path = tmp_path / name
    path.write_bytes(b"earlier result")
    with pytest.raises(OSError, match="disk full"):
        write(path, monkeypatch)
    assert path.read_bytes() == b"earlier result"
    assert list(tmp_path.iterdir()) == [path]
