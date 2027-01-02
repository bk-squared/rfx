"""Uniform forward() measures every S column with that port's own drive, as run() and the graded mesh do (#3271)."""

import re
import warnings
from dataclasses import replace

import jax
import jax.numpy as jnp
import numpy as np
import pytest

from rfx import Box, GaussianPulse, PolylineWire, Simulation
from rfx.errors import RfxRefusal, RfxUnsupported

FREQS = np.array([4e9, 5.5e9, 7e9], np.float32)
STEPS = 260
PULSE = GaussianPulse(f0=5e9, bandwidth=.8)


def _box(kinds, driven, *, loads=(50., 75.), graded=False):
    """A thin wire over the floor of a lossy box with an unequal port at each end."""
    dx = 1e-3
    mesh = {"dz_profile": np.full(6, dx)} if graded else {}
    sim = Simulation(freq_max=10e9, domain=(16e-3, 9e-3, 6e-3), dx=dx, boundary="pec", **mesh)
    sim.add_material("fill", eps_r=2.2, sigma=.05)
    sim.add(Box((0, 0, 0), (16e-3, 9e-3, 6e-3)), material="fill")
    height = 2e-3 if "wire" in kinds else 1e-3
    sim.add(PolylineWire(((4e-3, 4e-3, height), (12e-3, 4e-3, height)), radius=0), material="pec")
    for x, kind, on, load in zip((4e-3, 12e-3), kinds, driven, loads):
        sim.add_port((x, 4e-3, 0), "ez", impedance=load, excite=on,
                     **({"waveform": PULSE} if on else {}), **({"extent": 2e-3} if kind == "wire" else {}))
    return sim


def _forward(sim, **kwargs):
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        return sim.forward(n_steps=STEPS, skip_preflight=True, port_s11_freqs=FREQS, **kwargs)


def _close(actual, expected):
    actual, expected = np.asarray(actual), np.asarray(expected)
    assert actual.shape == expected.shape
    np.testing.assert_allclose(actual, expected, rtol=0, atol=1e-4 * np.abs(expected).max())
    for i, j in np.ndindex(expected.shape[:2]):
        np.testing.assert_allclose(actual[i, j], expected[i, j], rtol=0, atol=1e-3 * np.abs(expected[i, j]).max())


@pytest.mark.parametrize("kind", ["lumped", "wire"])
@pytest.mark.parametrize("driven", [(True, False), (False, True), (True, True), (False, False)])
def test_every_column_equals_run(kind, driven):
    result = _forward(_box((kind, kind), driven))
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        run = _box((kind, kind), driven).run(
            n_steps=STEPS, skip_preflight=True, compute_s_params=True, s_param_freqs=FREQS)
    _close(result.s_params, run.s_params)
    s = np.asarray(result.s_params)
    assert np.abs(s[0, 1]).max() > .1
    np.testing.assert_allclose(s[0, 1], s[1, 0], rtol=0, atol=1e-2 * np.abs(s[1, 0]).max())


def test_a_wire_and_a_lumped_port_give_the_graded_matrix():
    _close(_forward(_box(("lumped", "wire"), (True, False))).s_params,
           _forward(_box(("lumped", "wire"), (True, False), graded=True)).s_params)


def test_the_declared_drives_still_make_the_fields():
    asked, plain = _box(("lumped", "lumped"), (True, True)), _box(("lumped", "lumped"), (True, True))
    np.testing.assert_array_equal(
        _forward(asked).time_series, plain.forward(n_steps=STEPS, skip_preflight=True).time_series)


def test_the_gradient_of_the_passive_column_is_a_finite_difference():
    sim = _box(("lumped", "lumped"), (True, False))
    shape = sim._build_grid().shape

    def reflected(eps):
        s = _forward(sim, eps_override=jnp.full(shape, eps)).s_params
        return jnp.sum(jnp.abs(s[1, 1]) ** 2) + jnp.sum(jnp.abs(s[0, 1]) ** 2)

    slope = float(jax.grad(reflected)(2.2))
    step = .02
    central = float(reflected(2.2 + step) - reflected(2.2 - step)) / (2 * step)
    assert abs(slope) > 1e-4
    assert slope == pytest.approx(central, rel=1e-2)


def test_settling_is_reported_for_every_drive():
    result = _forward(_box(("lumped", "lumped"), (True, False)))
    assert len(result.sparam_read_ids.drives) == 2


def _on_one_edge(call, second=(50., 75.)):
    sim = _box(("lumped", "lumped"), (True, False), loads=second)
    sim._ports[1] = replace(sim._ports[1], position=sim._ports[0].position)
    return call(sim)


def test_two_ports_on_one_edge_load_each_other():
    """The structure's admittance follows from the first S11; it fixes the other three entries."""
    s = np.asarray(_on_one_edge(_forward).s_params)
    g = np.array([1 / 50., 1 / 75.])
    total = 2 * g[0] / (1 + s[0, 0])
    np.testing.assert_allclose(s[1, 1], 2 * g[1] / total - 1, rtol=0, atol=1e-4)
    np.testing.assert_allclose(s[0, 1], 2 * np.sqrt(g[0] * g[1]) / total, rtol=0, atol=1e-4)
    np.testing.assert_allclose(s[1, 0], s[0, 1], rtol=0, atol=1e-4)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        run = _on_one_edge(lambda sim: sim.run(
            n_steps=STEPS, skip_preflight=True, compute_s_params=True, s_param_freqs=FREQS))
    _close(run.s_params, s)
    assert len(run.settling_witness) and np.isfinite(s).all()


def test_the_compiled_gradient_with_two_ports_on_one_edge():
    def reflected(eps):
        def solve(sim):
            return _forward(sim, eps_override=jnp.full(sim._build_grid().shape, eps)).s_params
        return jnp.sum(jnp.abs(_on_one_edge(solve)[0, 0]) ** 2)

    slope = float(jax.jit(jax.grad(reflected))(2.2))
    central = float(reflected(2.22) - reflected(2.18)) / .04
    assert abs(slope) > 1e-4
    assert slope == pytest.approx(central, rel=1e-2)


@pytest.fixture
def no_step(monkeypatch):
    from rfx.stepping import prepared

    def stepped(*args, **kwargs):
        raise AssertionError("time steps ran before the refusal")

    monkeypatch.setattr(prepared, "advance", stepped)


def test_a_passive_port_inside_metal_is_refused_before_the_first_step(no_step):
    sim = Simulation(freq_max=10e9, domain=(12e-3,) * 3, dx=1e-3, boundary="pec")
    sim.add(Box((3e-3,) * 3, (9e-3,) * 3), material="pec")
    for x, on in ((2e-3, True), (6e-3, False)):
        sim.add_port((x, 6e-3, 6e-3), "ez", impedance=50., excite=on,
                     **({"waveform": PULSE} if on else {}))
    with pytest.raises(RfxRefusal, match=r"_ports\[1\] \(S drives every port in turn, this one too\)"):
        _forward(sim, subpixel_smoothing="kottke_pec")


@pytest.mark.parametrize("count", [1, 2])
def test_s_of_a_kerr_medium_is_refused_as_in_run(no_step, count):
    def solve(chi3, call):
        sim = _box(("lumped",) * 2, (True, False))
        del sim._ports[count:]
        sim.add_material("bent", eps_r=2.2, chi3=chi3)
        sim.add(Box((6e-3, 0, 0), (8e-3, 9e-3, 6e-3)), material="bent")
        return call(sim)

    with pytest.raises(NotImplementedError, match="Kerr"):
        solve(1e-8, lambda sim: sim.run(n_steps=4, skip_preflight=True, compute_s_params=True))
    with pytest.raises(RfxUnsupported, match="cannot form S with a Kerr material"):
        solve(1e-8, _forward)
    with pytest.raises(RfxUnsupported, match="cannot form S with a Kerr material"):
        jax.jit(lambda chi3: solve(chi3, _forward).s_params)(0.)


@pytest.mark.parametrize("ports", [2, 3])
def test_the_memory_estimate_names_the_tapes_of_every_port(ports):
    """Compared with what the pullback of S keeps, from shapes alone."""
    sim = Simulation(freq_max=10e9, domain=(40e-3, 30e-3, 20e-3), dx=1e-3, boundary="pec")
    for n in range(ports):
        sim.add_port(((n + 1) * 8e-3, 12e-3, 0), "ez", impedance=60., excite=n == 0,
                     **({} if n else {"waveform": PULSE}))
    shape = sim._build_grid().shape
    steps = 200

    def kept(eps):
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            return jax.vjp(lambda e: jnp.abs(sim.forward(
                n_steps=steps, skip_preflight=True, checkpoint=False, port_s11_freqs=FREQS,
                eps_override=e).s_params), eps)[1]

    held = sum(leaf.size * leaf.dtype.itemsize for leaf in jax.tree.leaves(
        jax.eval_shape(kept, jax.ShapeDtypeStruct(shape, jnp.float32))))
    warning = sim.estimate_ad_memory(steps, checkpoint=False).warning
    size, unit = re.search(rf"keeps {ports} tapes: ([\d.]+) (\w+)\.", warning).groups()
    named = float(size) * {"KB": 1e3, "MB": 1e6, "GB": 1e9}[unit]
    assert held <= named * 1.05 <= 1.5 * held
    assert sim.estimate_ad_memory(steps, checkpoint=False, available_memory_gb=64.).warning is None
