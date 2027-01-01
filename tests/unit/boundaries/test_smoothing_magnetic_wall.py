"""Beside a magnetic wall a smoothed dielectric is read with its mirror image, as in the doubled model."""
import math

import jax
import jax.numpy as jnp
import numpy as np
import pytest

from rfx import Box, Cylinder, Simulation, Sphere
from rfx.boundaries.spec import Boundary
from rfx.errors import RfxUnsupported
from rfx.geometry.smoothing import compute_smoothed_eps
from rfx.grid import Grid

H = .001
LENGTH = 15
READ_AT = [(.005, .006), (.006, .006), (.004, .005)]
BODIES = {
    "box flush": lambda x: Box((*x(0, 4)[:1], .0032, .0031), (*x(0, 4)[1:], .0083, .0079)),
    "box in the first cell": lambda x: Box((*x(.3, 4)[:1], .0032, .0031), (*x(.3, 4)[1:], .0083, .0079)),
    "cap flush": lambda x: Cylinder((sum(x(0, 4))/2, .0062, .006), .0031, .004, "x"),
    "sphere in the first cell": lambda x: Sphere((sum(x(4.55, 4.55))/2, .00628, .006), .004),
    "rod in the first cell": lambda x: Cylinder((sum(x(3.65, 3.65))/2, .0062, .006), .0031, .0052, "z"),
}
CROSSING = {
    "box flush": Box((.011, .0032, .0031), (.019, .0083, .0079)),
    "cap flush": Cylinder((.015, .0062, .006), .0031, .008, "x"),
}
FLAT = ["box flush", "box in the first cell", "cap flush"]
SCENES = [(name, smoothing, graded) for graded in (False, True) for name, smoothing in (
    *((name, True) for name in FLAT), *((name, "full_tensor") for name in BODIES))] + [
    ("box flush", "kottke_pec", False)]


def record(length, walls, bodies, sources, plane, smoothing, profile):
    sim = Simulation(freq_max=5e9, dx=H, domain=(length*H, .012, .012), boundary=dict(x=walls, y="pec", z="pec"),
                     **({} if profile is None else dict(dx_profile=profile)))
    for n, body in enumerate(bodies):
        sim.add_material(f"glass{n}", eps_r=math.nextafter(8., 9.) if n else 8.)
        sim.add(body, material=f"glass{n}")
    for x in sources:
        sim.add_source((x*H, .004, .006), "ey", waveform=lambda t: 1., amplitude_kind="field")
    for y, z in READ_AT:
        sim.add_probe((plane*H, y, z), "ey")
    return np.asarray(sim.run(n_steps=60, subpixel_smoothing=smoothing, compute_s_params=False).time_series)


@pytest.mark.parametrize("side", ["lo", "hi"])
@pytest.mark.parametrize("name,smoothing,graded", SCENES)
def test_half_model_is_half_of_the_doubled_one(name, smoothing, side, graded):
    """The body and its image are two media a last digit apart, so that neither is drawn over the other's face."""
    cells = np.r_[1., [.9, 1.1]*6, 1., 1.]*H if graded else None
    low = side == "lo"

    def placed(origin, inward):
        def ends(a, b):
            return tuple(sorted((origin + inward*a*H, origin + inward*b*H)))
        return BODIES[name](ends)
    if low:
        half = record(LENGTH, Boundary(lo="pmc", hi="pec"), [placed(0., 1)], [1], 0, smoothing, cells)
    else:
        half = record(LENGTH, Boundary(lo="pec", hi="pmc"), [placed(LENGTH*H, -1)], [LENGTH-1], LENGTH, smoothing,
                      None if cells is None else cells[::-1])
    middle = LENGTH*H
    bodies = [CROSSING[name]] if name in CROSSING else [placed(middle, 1), placed(middle, -1)]
    doubled = record(2*LENGTH, "pec", bodies, [LENGTH+1, LENGTH-1], LENGTH, smoothing,
                     None if cells is None else np.r_[cells[::-1], cells])
    np.testing.assert_allclose(half, doubled, rtol=0, atol=1e-6*np.abs(doubled).max())


def filled(y, beyond, smoothing=True, metal=False):
    """A periodic cell filled by a dielectric, or half filled by a conductor."""
    sim = Simulation(freq_max=6e9, dx=H, domain=(.018, .006, .003), boundary=dict(x="pmc", y="periodic", z="periodic"))
    if not metal:
        sim.add_material("fill", eps_r=8.)
    sim.add(Box((-beyond, y, 0.), (.018+beyond, y + (.003 if metal else .006), .003)),
            material="pec" if metal else "fill")
    sim.add_source((.001, .004 if metal else .002, .001), "ey", amplitude_kind="field", waveform=lambda t: 1.)
    sim.add_probe((0., .004 if metal else .002, .001), "ey")
    return np.asarray(sim.run(n_steps=3, subpixel_smoothing=smoothing, compute_s_params=False).time_series)


@pytest.mark.parametrize("smoothing", [True, "full_tensor"])
def test_drawing_moved_by_a_period_reads_the_same_wall(smoothing):
    """A dielectric that ends on the wall fills it, drawn in place, a period away, or through the wall."""
    through = filled(0., .002, smoothing)
    assert np.abs(through).max() > 0
    for y in (0., .006, -.012):
        np.testing.assert_array_equal(filled(y, 0., smoothing), through)


def test_conductor_on_the_wall_is_refused_a_period_away():
    with pytest.raises(RfxUnsupported, match="PMC magnetic face x_hi: conductor"):
        filled(.006, 0., "kottke_pec", metal=True)


def test_conductor_between_the_nodes_is_refused():
    """A cylinder whose nearest line to the wall lies between two rows of nodes, at .49 and at .6 of a cell."""
    def run(gap):
        sim = Simulation(freq_max=5e9, dx=H, domain=(8*H,)*3, boundary=dict(x="pmc", y="pec", z="pec"))
        sim.add(Cylinder(((2+gap)*H, 3.54*H, 4*H), 2*H, 4*H, "z"), material="pec")
        sim.add_source((5*H, 5*H, 5*H), "ey", amplitude_kind="field", waveform=lambda t: 1.)
        sim.add_probe((5*H, 5*H, 5*H), "ey")
        return sim.run(n_steps=1, subpixel_smoothing="kottke_pec", compute_s_params=False)
    with pytest.raises(RfxUnsupported, match="PMC magnetic face x_lo: conductor"):
        run(.49)
    assert np.isfinite(np.asarray(run(.6).time_series)).all()


@pytest.mark.parametrize("smoothing", [True, "full_tensor"])
def test_curved_body_centred_behind_the_wall_is_refused(smoothing):
    """What the wall shows of such a body is a lens, which no smoother here reads."""
    with pytest.raises(RfxUnsupported, match="centre of a Sphere lies .* behind the wall"):
        record(LENGTH, Boundary(lo="pmc", hi="pec"), [Sphere((-.001, .006, .006), .004)], [1], 0, smoothing, None)


@pytest.mark.parametrize("kind", ["ball", "rod"])
@pytest.mark.parametrize("side", ["lo", "hi"])
def test_a_round_body_wholly_behind_the_wall_gives_nothing_in_a_compiled_call(side, kind):
    """Its image lay inside the domain: 6.0 instead of 1.0 on the edge where the body touches the wall (#4020)."""
    grid = Grid(1e9, (6*H,)*3, dx=H, cpml_layers=0, pmc_faces={f"x_{side}"})

    def eps(depth):
        centre = (-depth*H if side == "lo" else (6 + depth)*H, 3*H, 3*H)
        body = Sphere(centre, 2*H) if kind == "ball" else Cylinder(centre, 2*H, 4*H, "z")
        return jnp.stack(compute_smoothed_eps(grid, [(body, 7.)], 1., dtype=jnp.float32))
    for depth in (2., 2.5):
        assert np.all(np.asarray(eps(depth)) == 1.)
        np.testing.assert_array_equal(jax.jit(eps)(jnp.float32(depth)), np.ones((3, *grid.shape)))
