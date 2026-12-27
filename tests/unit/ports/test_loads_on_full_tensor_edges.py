"""Capacitors and resistors on edges smoothed with the full tensor stay passive loads."""
import jax
import jax.numpy as jnp
import numpy as np
import pytest

from rfx import Cylinder, Simulation, Sphere
from rfx.boundaries.spec import BoundarySpec
from rfx.core.node_tensor import add_node_increment, load_couplings
from rfx.core.yee import EPS_0, e_update_coeffs
from rfx.geometry.node_tensor import compute_node_tensor_eps
from rfx.grid import Grid
from tests._x64_compat import enable_x64

LOOP = ((12, 8, "ex"), (12, 8, "ey"), (12, 9, "ex"), (13, 8, "ey"))


def box(**profile):
    """A closed box of 20 x 15 cells with a rod, one field impulse at its far corner and two probes."""
    dx = .001
    sim = Simulation(domain=(20 * dx, 15 * dx, dx), dx=dx, precision="float64", freq_max=8e9,
                     boundary=BoundarySpec(x="pec", y="pec", z="periodic"), **profile)
    sim.add_material("rod", eps_r=8.)
    sim.add(Cylinder((.0087, .0079, 0.), .0042, dx, "z"), material="rod")
    sim.add_source((16 * dx, 4 * dx, 0.), "ex", amplitude_kind="field", waveform=lambda t: jnp.where(t < 1e-13, 1., 0.))
    sim.add_probe((3 * dx, 11 * dx, 0.), "ey")
    sim.add_probe((15 * dx, 10 * dx, 0.), "ex")
    return sim


def field_steps(eps, nodes, sigma, shape, dt):
    """Field change per step from a curl of eps_0 / dt on each edge, and from a unit field on each edge, as dense matrices."""
    count = 3 * int(np.prod(shape))

    def step(curl, field):
        curls, before = tuple(curl.reshape((3, *shape))), tuple(field.reshape((3, *shape)))
        own = [e_update_coeffs(e, s, dt) for e, s in zip(eps, sigma)]
        updated = tuple(a * f + b * c for (a, b), f, c in zip(own, before, curls))
        return (jnp.stack(add_node_increment(updated, before, curls, nodes, eps, sigma, dt, periodic=(False,) * 3))
                - jnp.stack(before)).ravel()

    none = jnp.zeros(count)
    unit = jnp.eye(count)
    return (np.asarray(jax.jit(jax.vmap(lambda v: step(v * EPS_0 / dt, none)))(unit)).T,
            np.asarray(jax.jit(jax.vmap(lambda v: step(none, v)))(unit)).T)


def sphere(eps_r, load):
    """Unloaded inverse permittivity of a sphere in 6 cells, the loaded steps, and the loads on each edge."""
    grid = Grid(domain=(.006,) * 3, dx=.001, freq_max=9e9, cpml_layers=0)
    eps = compute_node_tensor_eps(grid, [(Sphere((.003,) * 3, .0021), eps_r)], field_dtype=jnp.float64)
    count, dt = 3 * int(np.prod(grid.shape)), float(grid.dt)
    split = lambda v: tuple(jnp.asarray(part.reshape(grid.shape)) for part in np.split(np.asarray(v, float), 3))
    none = split(np.zeros(count))
    bare, _ = field_steps(eps.diagonal, eps.nodes, none, grid.shape, dt)
    stamp, loss = load(bare)
    nodes = load_couplings(eps.nodes, eps.diagonal, split(stamp))
    sigma = split(loss * 2 * EPS_0 / dt)
    loaded, kept = field_steps([e + s for e, s in zip(eps.diagonal, split(stamp))], nodes, sigma, grid.shape, dt)
    return bare, loaded, kept, stamp, loss


def test_one_loaded_edge_enters_exactly():
    """A capacitor and a resistor on the most strongly coupled edge: its row and column in the inverse of the loaded matrix."""
    with enable_x64():
        def load(bare):
            edge = np.argmax(np.abs(bare - np.diag(np.diag(bare))).sum(axis=1))
            return 30. * (np.arange(len(bare)) == edge), 4. * (np.arange(len(bare)) == edge)
        bare, loaded, _, stamp, loss = sphere(4., load)
        edge = int(np.argmax(stamp))
        assert np.abs(bare[edge]).sum() - bare[edge, edge] > .05
        exact = np.linalg.inv(np.linalg.inv(bare) + np.diag(stamp + loss))
        np.testing.assert_allclose(loaded[edge], exact[edge], atol=1e-12)
        np.testing.assert_allclose(loaded[:, edge], exact[:, edge], atol=1e-12)


@pytest.mark.parametrize("eps_r, loads", [
    (4., "random"), (10., "random"), (38., "random"), (38., "conducting"), (100., "conducting"), (300., "conducting")])
def test_loads_on_any_edges_only_take_energy_out(eps_r, loads):
    """Random capacitors and resistors on half of the edges, or one conductivity on all of them.

    The step is E1 - E0 = 2 L (curl' - S E0), curl' = dt / (2 eps_0) curl. It is the
    midpoint step of a dielectric with inverse permittivity (1 / L - S)^-1 that loses
    2 E S E, E the mean field. So L has to be symmetric, below vacuum, and 1 / L above S.
    """
    with enable_x64():
        def load(bare):
            draw = np.random.default_rng(8)
            pick = lambda lo, hi: np.where(draw.random(len(bare)) < .5, 10. ** draw.uniform(lo, hi, len(bare)), 0.)
            return (pick(-2, 5), pick(-2, 5)) if loads == "random" else (np.zeros(len(bare)), np.full(len(bare), 100.))
        _, loaded, kept, _, loss = sphere(eps_r, load)
        np.testing.assert_allclose(loaded, loaded.T, atol=1e-12)
        np.testing.assert_allclose(kept, -2 * loaded * loss, atol=1e-12)
        values = np.linalg.eigvalsh(loaded)
        assert values[0] > 0 and values[-1] <= 1 + 1e-12
        root = np.sqrt(loss)
        assert np.linalg.eigvalsh(root[:, None] * loaded * root)[-1] < 1


def test_a_resistor_at_a_dielectric_face_does_not_feed_the_cavity():
    """One 100 ohm resistor beside a dielectric rod in a closed box, long after one impulse."""
    with enable_x64():
        sim = box()
        sim.add_lumped_rlc((.005, .005, 0.), "ex", R=100., topology="parallel")
        record = np.asarray(sim.run(n_steps=100000, subpixel_smoothing="full_tensor", skip_preflight=True).time_series)[20000:, 0]
        level = np.sqrt(np.mean(record.reshape(5, -1) ** 2, axis=1))
        assert 0 < level[-1] <= level.max() <= 1.001 * level[0], level


@pytest.mark.parametrize("entry", ["run", "forward"])
@pytest.mark.parametrize("graded", [False, True], ids=["uniform", "graded"])
@pytest.mark.parametrize("farad", [1.5e-12, 5e-12, 2e-11])
def test_field_stays_bounded_after_the_source(farad, graded, entry):
    """Four capacitors around one cell face at the surface of a rod, one field impulse, then silence."""
    with enable_x64():
        dx = .001
        sim = box(**(dict(dx_profile=np.full(20, dx)) if graded else {}))
        for x, y, component in LOOP:
            sim.add_lumped_rlc((x * dx, y * dx, 0.), component, C=farad, topology="parallel")
        record = np.abs(np.asarray(getattr(sim, entry)(
            n_steps=1200, subpixel_smoothing="full_tensor", skip_preflight=True).time_series))
        first, last = record[:300].max(axis=0), record[-300:].max(axis=0)
        assert (first > 0).all() and (last <= 1.5 * first).all(), (first, last)
