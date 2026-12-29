"""The preflight line on a surface-impedance sheet that carries current on both faces."""
import jax
import jax.numpy as jnp
import pytest

from rfx import Box, Cylinder, Simulation
from rfx.boundaries.spec import BoundarySpec

MM = 1e-3
CODE = "sheet_strip_loss"
STRIP, BOARD = ((0, 6, 2), (20, 10, 2)), ((0, 0, 0), (20, 16, 2))
PATCH, PLATE = ((6, 5, 2), (14, 11, 2)), ((2, 2, 0.5), (18, 14, 0.5))


def model(sheets=(), boards=(), metal=(), walls="pec", **how):
    sim = Simulation(9e9, (20 * MM, 16 * MM, 8 * MM), dx=0.5 * MM, boundary=walls, snap="declared")
    sim.add_material("board", eps_r=3.5)
    for name, corners in (*(("board", b) for b in boards), *(("pec", m) for m in metal)):
        sim.add(Box(*(tuple(v * MM for v in corner) for corner in corners)), material=name)
    for corners in sheets:
        sim.add_thin_conductor(Box(*(tuple(v * MM for v in corner) for corner in corners)),
                               **{**dict(sigma_bulk=5.8e7, thickness=35e-6, surface_impedance_f0=8e9), **how})
    return sim


def lines(sim):
    return [str(issue) for issue in sim.preflight(check_ntff=False).by_code(CODE)]


@pytest.mark.parametrize("sim, named", [
    (lambda: model([STRIP]), "on thin_conductor[0]:"),
    (lambda: model([STRIP], [BOARD, ((8, 7, 2), (12, 9, 3))]), "on thin_conductor[0]:"),
    (lambda: model([PLATE, PATCH]), "on thin_conductor[0], thin_conductor[1]:"),
    (lambda: model([((0, 6, 2), (20, 8, 2)), ((0, 8, 2), (20, 10, 2))]), "on thin_conductor[0], thin_conductor[1]:"),
], ids=["a strip in air", "a strip on a board under a chip", "a patch and its ground", "a strip in two halves"])
def test_a_strip_and_a_patch_are_named(sim, named):
    """The line does not say which sheet is a strip: it states where the resistance of one face is right."""
    line, = lines(sim())
    assert named in line and "as on a ground plane" in line and "add_wall_loss(shape=...)" in line


@pytest.mark.parametrize("sim", [
    lambda: model([((0, 0, 2), (20, 16, 2))]),
    lambda: model([STRIP], surface_impedance_f0=None),
    lambda: model([STRIP], sigma_bulk=1e4),
], ids=["from wall to wall", "perfect metal", "a resistive film"])
def test_a_plane_that_fills_the_domain_and_other_films_are_not_named(sim):
    assert not lines(sim())


@pytest.mark.parametrize("move", [0., 5., 9.])
def test_a_plane_of_one_period_is_not_named_wherever_it_starts(move):
    walls = BoundarySpec(x="periodic", y="periodic", z="pec")
    assert not lines(model([((0, move, 2), (20, 16 + move, 2))], walls=walls))
    assert lines(model([((0, move, 2), (20, 4 + move, 2))], walls=walls))


def test_a_disc_does_not_fill_its_plane():
    sim = model()
    sim.add_thin_conductor(Cylinder((10 * MM, 8 * MM, 2 * MM), 10 * MM, 1e-6 * MM), sigma_bulk=5.8e7, thickness=35e-6,
                           surface_impedance_f0=8e9)
    assert lines(sim)


def test_a_traced_conductivity_is_judged():
    def named(sigma):
        sim = model([STRIP], sigma_bulk=sigma)
        seen.append(len(lines(sim)))
        return sigma

    seen: list = []
    jax.jit(named)(jnp.float32(5.8e7))
    assert seen == [1]
