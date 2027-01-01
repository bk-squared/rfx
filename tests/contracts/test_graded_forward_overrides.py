"""forward() on a graded mesh takes R, L, C and mu_r values and checkpoint_segments as on a uniform mesh.

The board is a metal strip over a ground plane with a 50 ohm port at one end and a lumped element at the other. The strip
lies in the first cells, so R, L and C load the port and the permeability under the strip sets its line inductance.

The comparison of the two meshes runs in float64: a flat profile stores its widths in float32, so a lone resistor's
conductance can round differently there from the uniform mesh, for a declared value as for an override."""
import re

import jax
import jax.numpy as jnp
import numpy as np
import pytest

from rfx import Box, GaussianPulse, Simulation, SnapshotSpec
from rfx.boundaries.spec import Boundary, BoundarySpec
from tests._x64_compat import enable_x64
from tests.contracts.path_equivalence.comparison import compare

MM = 1e-3
BAND = np.array([4e9, 8e9])
PROFILES = {
    "uniform": (np.full(16, MM), np.full(6, MM)),
    "flat": (np.full(16, MM), np.full(6, MM)),
    "graded": (np.r_[np.full(8, MM), .8 * MM, .7 * MM, .8 * MM, np.full(5, MM)],
               np.r_[.8 * MM, .8 * MM, MM, np.full(3, 1.2 * MM)]),
}
LOADS = {"R": dict(R=30.), "L": dict(R=30., L=1e-9), "C": dict(R=100., C=.3e-12, topology="parallel")}
VALUES = {"R": 80., "L": 3e-9, "C": .9e-12, "mu_r": 2.5}
STEPS = 400


def _board(mesh, name, *, precision="float32", ports=(4,), body_mu=None, **values):
    dx, dz = PROFILES[mesh]
    x = np.r_[0., np.cumsum(dx)]
    sim = Simulation(freq_max=10e9, domain=(float(x[-1]), 10 * MM, float(dz.sum())), dx=MM, cpml_layers=4,
                     precision=precision, snap="declared",
                     boundary=BoundarySpec(x="cpml", y="cpml", z=Boundary(lo="pec", hi="cpml")),
                     **({} if mesh == "uniform" else dict(dx_profile=dx, dz_profile=dz)))
    height, middle = float(dz[0]), float(dz[0]) / 2
    if body_mu is not None:
        sim.add_material("magnetic", eps_r=1., mu_r=body_mu)
        sim.add(Box((x[4], 0., 0.), (x[7], 10 * MM, height)), material="magnetic")
    sim.add(Box((x[3], 4 * MM, height), (x[10], 6 * MM, height)), material="pec")
    for number, index in enumerate(ports):
        sim.add_port((x[index], 5 * MM, middle), "ez", impedance=50., excite=number == 0,
                     waveform=GaussianPulse(f0=6e9, bandwidth=1.))
    sim.add_lumped_rlc((x[9], 5 * MM, middle), "ez", **{**LOADS.get(name, LOADS["R"]), **values})
    sim.add_probe((x[12], 5 * MM, middle), "ez")
    return sim


def _override(sim, name, value):
    if name != "mu_r":
        return dict(rlc_values_override={0: {name: value}})
    return dict(mu_r_override=jnp.ones(sim._build_realized_grid().shape).at[8:11, :, :1].set(value))


def _run(sim, n_steps=STEPS, **options):
    result = sim.forward(n_steps=n_steps, skip_preflight=True, port_s11_freqs=BAND, **options)
    return result.time_series, result.s_params


def _compare(first, second, name):
    for record, kind, a, b in zip(("time_series", "s_params"), ("step", "accumulated"), first, second, strict=True):
        measured = []
        compare(a, b, record=record, kind=kind, measurements=measured)
        print(name, measured[0])


@pytest.mark.parametrize("name", VALUES)
def test_flat_profiles_give_the_uniform_record(name):
    with enable_x64():
        runs = []
        for mesh in ("uniform", "flat"):
            sim = _board(mesh, name, precision="float64", ports=(4, 7))
            runs.append(_run(sim, **_override(sim, name, VALUES[name])))
        _compare(*runs, name)
        declared = _run(_board("flat", name, precision="float64", ports=(4, 7)))
        assert np.max(np.abs(declared[0] - runs[1][0])) > 1e-2 * np.max(np.abs(declared[0]))


@pytest.mark.parametrize("name", VALUES)
def test_an_override_gives_the_record_of_the_declared_value(name):
    value = VALUES[name]
    sim = _board("graded", name, ports=(4, 7))
    declared = _board("graded", name, ports=(4, 7), **{"body_mu" if name == "mu_r" else name: value})
    _compare(_run(sim, **_override(sim, name, value)), _run(declared), name)


@pytest.mark.parametrize("name,value", [("R", 30.), ("L", 1e-9), ("C", .3e-12), ("mu_r", 1.5)])
def test_gradient_meets_the_difference_and_a_longer_record(name, value):
    """d|S11|^2/d(ln value) at both frequencies: 1e-4 against the difference, 1e-2 against 1.5 times the record."""
    with enable_x64():
        sim = _board("graded", name, precision="float64")

        def reflected(scale, n_steps):
            return jnp.abs(jnp.ravel(_run(sim, n_steps, **_override(sim, name, value * scale))[1])) ** 2

        slope, longer = (np.asarray(jax.jacrev(reflected)(1., n)) for n in (STEPS, 3 * STEPS // 2))
        difference = np.asarray(reflected(1.001, STEPS) - reflected(.999, STEPS)) / .002
    print(name, slope, difference, longer)
    assert np.min(np.abs(slope)) > .05
    np.testing.assert_allclose(slope, difference, rtol=1e-4)
    np.testing.assert_allclose(slope, longer, rtol=1e-2)


def test_checkpoint_segments_keep_the_record_and_the_gradient():
    sim = _board("graded", "L")

    def objective(value, **options):
        records = _run(sim, **_override(sim, "L", value), **options)
        return jnp.sum(jnp.abs(records[1]) ** 2), records

    (_, plain), slope = jax.value_and_grad(objective, has_aux=True)(1e-9)
    (_, segmented), segmented_slope = jax.value_and_grad(objective, has_aux=True)(1e-9, checkpoint_segments=20)
    _compare(plain, segmented, "checkpoint_segments")
    compare(slope, segmented_slope, record="gradient", kind="accumulated", measurements=[])
    whole, twenty_segments, twenty_steps = [
        re.sub(r"0x[0-9a-fA-F]+", "", str(jax.make_jaxpr(jax.grad(lambda v: objective(v, **options)[0]))(1e-9)))
        for options in ({}, dict(checkpoint_segments=20), dict(checkpoint_every=STEPS // 20))]
    assert twenty_segments == twenty_steps != whole


@pytest.mark.parametrize("options,error,message", [
    (dict(checkpoint_segments=7), ValueError, "checkpoint_segments=7 does not divide n_steps=40"),
    (dict(checkpoint_segments=0), ValueError, "checkpoint_segments must be"),
    (dict(checkpoint_segments=4, snapshot=SnapshotSpec(interval=10, components=("ez",))), NotImplementedError,
     "does not support checkpoint_segments"),
    (dict(checkpoint_segments=4, distributed=True), NotImplementedError, "checkpoint_segments.*runs on one device"),
])
def test_checkpoint_segments_refuse_what_they_cannot_split(options, error, message):
    with pytest.raises(error, match=message):
        _board("graded", "R").forward(n_steps=40, skip_preflight=True, **options)
