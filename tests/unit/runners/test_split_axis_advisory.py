"""The split-axis advisory travels with results without changing the fields."""

import jax
import jax.numpy as jnp
import numpy as np
import pytest

from rfx import Simulation

SLOWDOWN = "1.51-1.69"


def _model(*, x_long=False, graded=False):
    profile = np.array([1., .75, 1.25, 1., 1.25, .75, 1.]) * 1e-3
    sim = Simulation(
        freq_max=15e9, dx=1e-3, boundary="pec",
        domain=(15e-3, 7e-3, 7e-3) if x_long else (7e-3, 15e-3, 7e-3),
        **({"dz_profile" if x_long else "dx_profile": profile} if graded else {}),
    )
    sim.add_source((3e-3, 3e-3, 3e-3), "ez", amplitude_kind="field",
                   waveform=lambda t: jnp.ones_like(t))
    sim.add_probe((4e-3, 4e-3, 4e-3), "ez")
    return sim


def _records(diagnostics):
    return [d for d in diagnostics if d.code == "multi_device_split_axis"]


def _assert_advisory(diagnostics, grid, lane):
    assert grid.ny > grid.nx
    records = _records(diagnostics)
    assert len(records) == 1
    record = records[0]
    assert record.severity == "advisory"
    assert record.subject == "device split axis"
    assert record.path == lane
    assert record.values == {
        "nx": grid.nx, "ny": grid.ny, "nz": grid.nz, "n_devices": 2,
        "longest_axis": "y" if grid.ny >= grid.nz else "z",
        "measured_slowdown_3_devices": SLOWDOWN,
    }
    assert f"{SLOWDOWN} times" in record.message
    assert "The run is not changed." in record.message


def _two_devices():
    devices = jax.devices("cpu")[:2]
    assert len(devices) == 2, "requires the root conftest's two host devices"
    return devices


def test_split_axis_advisory():
    devices = _two_devices()
    with jax.default_device(devices[0]):
        single = _model().run(n_steps=3, devices=devices[:1])
        multi = _model().run(n_steps=3, devices=devices)
        skipped = _model().run(n_steps=3, devices=devices, skip_preflight=True)
        x_long = _model(x_long=True).run(n_steps=3, devices=devices)
        graded = _model(graded=True).run(n_steps=3, devices=devices)

    _assert_advisory(multi.diagnostics, multi.grid, "run_distributed")
    _assert_advisory(skipped.diagnostics, skipped.grid, "run_distributed")
    _assert_advisory(graded.diagnostics, graded.grid, "run_distributed_nu")
    assert not _records(single.diagnostics)
    assert x_long.grid.nx >= max(x_long.grid.ny, x_long.grid.nz)
    assert not _records(x_long.diagnostics)
    assert np.any(np.asarray(single.state.ez) != 0), "nonzero field witness"
    for result in (multi, skipped):
        assert result.grid.shape == single.grid.shape
        for field in ("ex", "ey", "ez", "hx", "hy", "hz"):
            got = np.asarray(getattr(result.state, field))
            expected = np.asarray(getattr(single.state, field))
            assert got.shape == expected.shape and got.dtype == expected.dtype
            assert np.isfinite(got).all()
            assert got.tobytes() == expected.tobytes(), field


@pytest.mark.parametrize("graded, lane", [
    (False, "fwd_distributed"), (True, "fwd_distributed_nu")])
def test_forward_carries_the_advisory(graded, lane):
    devices = _two_devices()

    def forward(sim, eps=None, **kwargs):
        return sim.forward(n_steps=8, distributed=True, devices=devices,
                           eps_override=eps, **kwargs)

    sim = _model(graded=graded)
    plain = forward(sim)
    grid = plain.grid
    _assert_advisory(plain.diagnostics, grid, lane)
    _assert_advisory(forward(sim, skip_preflight=True).diagnostics, grid, lane)
    x_long = forward(_model(x_long=True, graded=graded))
    assert x_long.grid.nx >= max(x_long.grid.ny, x_long.grid.nz)
    assert not _records(x_long.diagnostics)
    assert not _records(sim.forward(n_steps=8).diagnostics)

    def loss(eps):
        result = forward(sim, eps)
        return jnp.sum(result.time_series ** 2), result.diagnostics

    eps = jnp.ones(grid.shape, jnp.float32)
    differentiate = jax.value_and_grad(loss, has_aux=True)
    for call in (differentiate, jax.jit(differentiate)):
        (_, diagnostics), gradient = call(eps)
        _assert_advisory(diagnostics, grid, lane)
        assert np.isfinite(np.asarray(gradient)).all()
        assert np.any(np.asarray(gradient) != 0)
    _, diagnostics = jax.jit(loss)(eps)
    _assert_advisory(diagnostics, grid, lane)
