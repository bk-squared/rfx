"""Graded run and forward requests with the same probe, drive and S bins."""

import jax
import jax.numpy as jnp
import numpy as np
import pytest

from rfx import Box
from rfx.core.jax_utils import is_tracer
from tests.contracts import run_forward_census as census
from tests.contracts.path_equivalence.comparison import compare
from tests.unit.nonuniform import test_traced_graded_axis_nominal_profile as traced

STEPS = 150


def _check(name, kind, run, forward, shape):
    assert run.shape == forward.shape == shape
    assert run.dtype == forward.dtype
    assert np.any(run) and np.any(forward), name
    compare(run, forward, record=name, kind=kind, measurements=[])


def _box_pair(path, **options):
    def solve(entry, **request):
        sim = census.base_scene(path, source=False, **options)
        sim.add_material("block", eps_r=4.0)
        sim.add(Box(census.BOX_LO, census.BOX_HI), material="block")
        sim.add_port(census.SOURCE, "ez", impedance=50.0)
        return census.invoke(sim, entry, path, STEPS, request)

    run = solve("run")
    bins = np.asarray(run.freqs)
    assert bins.shape == (50,) and np.all(np.diff(bins) > 0)
    forward = solve("forward", port_s11_freqs=bins)
    assert run.dt == forward.dt
    assert len(run.time_series.devices()) == (2 if path == "multi-device-graded" else 1)
    np.testing.assert_array_equal(forward.freqs, bins)
    for result in (run, forward):
        assert len(result.lumped_port_sparams) == len(result.sparam_time_records) == 1
        np.testing.assert_array_equal(result.lumped_port_sparams[0][0].freqs, bins)
        assert result.sparam_time_records[0].samples.shape == (STEPS, 3)
    _check("probe", "step", run.time_series, forward.time_series, (STEPS, 1))
    _check("S11", "accumulated", run.s_params, forward.s_params, (1, 1, bins.size))
    time_a, time_b = run.sparam_time_records[0], forward.sparam_time_records[0]
    assert time_a.channels == time_b.channels
    for name in time_a.channels:
        _check(name, "step", time_a[name], time_b[name], (STEPS,))
    for name, a, b in zip(
        ("V", "I", "V_ref"), run.lumped_port_sparams[0][1],
        forward.lumped_port_sparams[0][1], strict=True,
    ):
        _check(name, "accumulated", a, b, bins.shape)
    witnesses = run.settling_witness, forward.settling_witness
    assert len(witnesses[0]["runs"]) == 2
    for left, right in zip(witnesses[0]["runs"], witnesses[1]["runs"], strict=True):
        assert left["route"] == right["route"]
        for key in ("share_per_bin", "error_per_bin"):
            np.testing.assert_array_equal(left[key], right[key])
    for key in ("share_per_bin", "error_per_bin"):
        assert witnesses[0][key].shape == bins.shape
        np.testing.assert_array_equal(witnesses[0][key], witnesses[1][key])

    fields = solve("run", compute_s_params=False)
    default = solve("forward")
    assert fields.dt == default.dt == run.dt
    assert fields.s_params is default.s_params is None
    _check("fields only", "exact", fields.time_series, default.time_series, (STEPS, 1))
    assert np.asarray(fields.time_series).tobytes() == np.asarray(default.time_series).tobytes()
    return run.dt


def test_dielectric_face_inside_graded_cell():
    _box_pair("graded", interface_eps="dual_average")


@pytest.mark.parametrize("path", ["graded", pytest.param("multi-device-graded", marks=pytest.mark.distributed)])
@pytest.mark.parametrize("with_floor", [False, True], ids=["dt", "dt-and-min-cell"])
def test_pinned_step(path, with_floor):
    dt = 0.9 * census.base_scene(path, source=False)._build_nonuniform_grid().dt
    floor = dict(dt_min_cell=min(census.PROFILE) * 1e-3) if with_floor else {}
    assert _box_pair(path, dt=dt, **floor) == dt


@pytest.mark.parametrize("measure", [True, False], ids=["S11", "fields"])
def test_traced_nominal_profile(measure):
    def solve(delta, entry):
        sim = traced._board(delta)
        assert is_tracer(sim._dx_profile)
        if entry == "run":
            request = dict(s_param_freqs=traced.FREQS, s_param_n_steps=traced.N_STEPS) if measure else {}
            result = sim.run(n_steps=traced.N_STEPS, compute_s_params=measure, **request)
        else:
            request = dict(port_s11_freqs=traced.FREQS) if measure else {}
            result = sim.forward(n_steps=traced.N_STEPS, **request)
        return result.time_series, result.s_params

    point, tangent = (jnp.float32(0),), (jnp.float32(1),)
    runs = jax.jvp(lambda d: solve(d, "run"), point, tangent)
    forwards = jax.jvp(lambda d: solve(d, "forward"), point, tangent)
    for label, a, b in zip(("value", "JVP"), runs, forwards, strict=True):
        assert a[0].shape == b[0].shape == (traced.N_STEPS, 2)
        for i in range(2):
            _check(f"probe {i} {label}", "step", a[0][:, i], b[0][:, i], (traced.N_STEPS,))
        if measure:
            _check(f"S11 {label}", "accumulated", a[1], b[1], (1, 1, traced.FREQS.size))
        else:
            assert a[1] is b[1] is None
            assert np.asarray(a[0]).tobytes() == np.asarray(b[0]).tobytes()
