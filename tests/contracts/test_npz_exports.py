"""Interrupted NPZ exports preserve the previous replay file."""

from io import BytesIO
from pathlib import Path
from zipfile import ZipFile

import numpy as np
import pytest

import rfx


class _WritablePath:
    def __init__(self, path):
        self.path = path

    def __fspath__(self):
        return str(self.path)

    def write(self, data):
        raise AssertionError("path used as a stream")


def _save(field, dest, scale):
    freqs = np.array([1e9, 2e9])
    values = np.array([scale, 2j * scale])
    if field == "H_t":
        normals = np.stack((-np.eye(3), np.eye(3)), axis=1).reshape(6, 3)
        electric = (1 - np.abs(normals)) * values[:, None, None]
        magnetic = np.cross(normals, electric)
        surface = rfx.NTFFSurface(
            freqs, normals / 2, normals, np.ones(6), electric, magnetic,
            np.arange(7), dt=1e-12, n_steps=12,
        )
        surface.save_npz(dest)
        return magnetic

    voltages = values[None, None, :]
    currents = voltages / 50
    rfx.save_port_vi_dump_npz(dest, voltages=voltages, currents=currents, freqs=freqs)
    return currents


@pytest.mark.parametrize("field", ["H_t", "currents"])
@pytest.mark.parametrize("name, wrap", [("run.npz", Path), ("run", str), ("run.npz", _WritablePath)])
@pytest.mark.parametrize("existing", [True, False], ids=["overwrite", "new"])
@pytest.mark.parametrize("fault", [TimeoutError, OSError])
def test_late_npz_failure_preserves_destination(
    tmp_path, monkeypatch, field, name, wrap, existing, fault,
):
    target = tmp_path / "run.npz"
    if existing:
        _save(field, target, 1)
        before = target.read_bytes()

    error = fault("interrupted ZIP write")
    original = ZipFile.open
    reached = []

    def interrupt(archive, name, mode="r", *args, **kwargs):
        if mode == "w" and getattr(name, "filename", name) == field + ".npy":
            reached.append(len(archive.namelist()))
            if len(reached) == 1:
                raise error
        return original(archive, name, mode, *args, **kwargs)

    monkeypatch.setattr(ZipFile, "open", interrupt)
    with pytest.raises(fault) as exc:
        _save(field, wrap(tmp_path / name), 7)
    assert exc.value is error
    assert len(reached) == 1 and reached[0] > 0
    assert list(tmp_path.iterdir()) == ([target] if existing else [])
    if existing:
        assert target.read_bytes() == before


@pytest.mark.parametrize("field", ["H_t", "currents"])
@pytest.mark.parametrize("stream", [False, True], ids=["implicit-suffix", "stream"])
def test_npz_round_trip(tmp_path, field, stream):
    dest = BytesIO() if stream else tmp_path / "run"
    expected = _save(field, dest, 7)
    if stream:
        dest.seek(0)
        source = dest
    else:
        source = tmp_path / "run.npz"
        assert list(tmp_path.iterdir()) == [source]
    load = rfx.NTFFSurface.load_npz if field == "H_t" else rfx.load_port_vi_dump_npz
    np.testing.assert_array_equal(getattr(load(source), field), expected)
    if stream:
        assert not dest.closed
