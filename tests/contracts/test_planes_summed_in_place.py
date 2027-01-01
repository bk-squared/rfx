"""On a GPU the time loop adds the samples of large planes in blocks, in place; everywhere else the loop is as before.

The tests run on a CPU that both choices take for a GPU, and compare with the update at every step.
"""
import jax
import jax.numpy as jnp
import numpy as np
import pytest

from rfx.backend import backend_class
from rfx.measurement import accumulators
from rfx.stepping import plane_blocks
from tests.unit.measurement.test_plane_sums_in_blocks import scene


@pytest.fixture
def both(monkeypatch):
    """Values of ``f()`` with the update at every step and with sums in place, and how many loops ran in place."""
    ran, finished = [], plane_blocks._finished
    monkeypatch.setattr(accumulators, "backend_class", lambda: backend_class("gpu"))
    monkeypatch.setattr(plane_blocks, "_finished", lambda *a: ran.append(1) or finished(*a))

    def values(f):
        out = []
        for in_place in (False, True):
            monkeypatch.setattr(plane_blocks, "_adds_in_place", lambda fields: in_place and len(fields.devices()) == 1)
            out.append(jax.tree_util.tree_map(np.asarray, f()))
        return *out, len(ran)
    return values


def record(result):
    fields = [getattr(result.state, c) for c in ("ex", "ey", "ez", "hx", "hy", "hz")]
    return {k: p.accumulator for k, p in result.dft_planes.items()}, [result.time_series, *fields]


@pytest.mark.parametrize("graded", (False, True), ids=("uniform", "graded"))
@pytest.mark.parametrize("n_steps", (48, 73))
def test_a_run_reads_the_same_planes_and_fields(both, graded, n_steps):
    (planes, rest), (placed, same), ran = both(
        lambda: record(scene(graded).run(n_steps=n_steps, compute_s_params=False)))
    assert ran == 1
    for name, total in planes.items():
        assert 0 < np.abs(total).max()
        assert np.abs(placed[name] - total).max() <= 1e-6 * np.abs(total).max()
    for a, b in zip(rest, same):
        assert np.abs(b - a).max() <= 9 * np.finfo(np.float32).eps * np.abs(a).max()


def stopped():
    return record(scene().run(until_decay=1e-1, decay_max_steps=331, decay_check_interval=50, compute_s_params=False))


def gradient():
    sim = scene()
    shape = sim._build_realized_grid().shape

    def energy(eps):
        planes = sim.forward(eps_override=eps * jnp.ones(shape), n_steps=40, skip_preflight=True).dft_planes
        return jnp.sum(jnp.abs(planes["whole"].accumulator) ** 2) * 1e24
    return jax.value_and_grad(energy)(1.)


def two_devices():
    return record(scene().run(n_steps=40, compute_s_params=False, devices=jax.devices()[:2]))[0]


def shorter_than_a_block():
    return record(scene().run(n_steps=10, compute_s_params=False))


@pytest.mark.parametrize("call", (stopped, gradient, two_devices, shorter_than_a_block))
def test_other_loops_are_unchanged(both, call):
    before, after, ran = both(call)
    assert ran == 0
    jax.tree_util.tree_map(np.testing.assert_array_equal, before, after)


def test_oblique_incidence_adds_its_complex_samples_at_every_step(both):
    from scripts.validation.oblique_slab_airy import FRONT, scene as oblique
    freqs = np.linspace(9e9, 12e9, 600)

    def planes():
        sim = oblique(1e-3, False, freqs[::200])
        sim.add_dft_plane_probe(axis="x", coordinate=FRONT, component="ez", freqs=freqs, name="E")
        return sim.run(n_steps=64, compute_s_params=False).dft_planes["E"].accumulator
    before, after, ran = both(planes)
    assert ran == 0 and before.size >= accumulators.BLOCK_MIN_SUMS
    np.testing.assert_array_equal(before, after)


def test_a_run_continues_from_the_sums_it_is_given(both):
    from rfx.core.yee import init_materials
    from rfx.grid import Grid
    from rfx.probes import init_dft_plane_probe
    from rfx.simulation import make_source, run
    from rfx.sources import GaussianPulse
    grid = Grid(freq_max=10e9, domain=(.012, .012, .012), dx=1e-3)
    source = make_source(grid, (.006, .006, .006), "ez", GaussianPulse(f0=5e9), 60)
    probe = init_dft_plane_probe(2, 6, "ez", jnp.linspace(2e9, 8e9, 40), grid.shape, stored=False)

    def total(start):
        planes = [probe if start is None else probe._replace(accumulator=start, compensation=None)]
        return run(grid, init_materials(grid.shape), 60, sources=[source], dft_planes=planes).dft_planes[0].accumulator
    every_step, _, ran = both(lambda: total(None))
    assert ran == 1
    peak = np.abs(every_step).max()
    given = np.full(every_step.shape, (2 + 3j) * peak, np.complex64)
    before, after, ran = both(lambda: total(given))
    assert ran == 1
    np.testing.assert_array_equal(before, after)
    assert np.abs(after - given - every_step).max() <= 1e-6 * 5 * peak
