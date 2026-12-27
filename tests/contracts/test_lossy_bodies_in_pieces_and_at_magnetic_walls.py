"""The conductivity of a smoothed body follows its volume: cut bodies, beside another medium, at a magnetic wall."""
import math

import numpy as np
import pytest

from rfx import Box, Cylinder, Simulation, Sphere
from rfx.boundaries.spec import Boundary
from rfx.geometry.smoothing import smoothed_shape_pairs
from rfx.model.tensor_operands import smoothed_eps
from tests._lossy_edge_scenes import MESHES, assembled, crossed, scene

H = .001
SMOOTHERS = pytest.mark.parametrize("smoothing", [True, "full_tensor"])


def edges(graded, bodies, smoothing):
    """The relative permittivity and the conductivity of every edge."""
    sim = scene(graded, *bodies)
    grid = sim._build_realized_grid()
    pairs, _ = smoothed_shape_pairs(sim, grid)
    result = smoothed_eps(sim, grid, assembled(sim), pairs, smoothing)
    return np.stack(result.diagonal), np.stack(result.sigma)


def box(low, high, start=(.0013, .0022, .0021), stop=(.0066, .0064, .0063)):
    return Box((low, *start[1:]), (high, *stop[1:]))


def rod(low, high):
    return Cylinder((.0041, .0039, (low + high)/2), .00231, high - low)


CUTS = {
    "box": (lambda *ends: box(*ends), (.0013, .0043, .0066)),
    "box in four": (lambda *ends: box(*ends), (.0013, .0026, .0036, .0051, .0066)),
    "rod": (lambda *ends: rod(*ends), (.0012, .0043, .0067)),
}


@MESHES
@SMOOTHERS
@pytest.mark.parametrize("loss", [.25, 20.], ids=["law", "cells"])
@pytest.mark.parametrize("name", CUTS)
def test_lossy_body_in_pieces_is_the_body_in_one(name, loss, smoothing, graded):
    piece, ends = CUTS[name]
    whole = edges(graded, [(piece(ends[0], ends[-1]), 4., loss)], smoothing)
    pieces = edges(graded, [(piece(a, b), 4., loss) for a, b in zip(ends, ends[1:])], smoothing)
    for a, b, scale in zip(pieces, whole, (4., loss)):
        np.testing.assert_allclose(a, b, rtol=0, atol=2e-5*scale)


@MESHES
@SMOOTHERS
@pytest.mark.parametrize("second", [(4., 1.), (4., 0.)], ids=["both lossy", "one lossy"])
def test_two_media_of_one_permittivity_share_an_edge_by_volume(second, smoothing, graded):
    """The cut leaves 0.8 and 0.2 of the support across x; the top face fills 3/4 of the edge that crosses it.

    The support of an edge along the face reaches 0.5 mm down, and up by half the cell above, 1.25 mm if graded.
    """
    eps, sigma = edges(graded, [
        (Box((0., 0., 0.), (.0043, .008, .00375)), 4., .25),
        (Box((.0043, 0., 0.), (.008, .008, .00375)), *second)], smoothing)
    loss = .8*.25 + .2*second[1]
    fill = .25/(.5 + (.625 if graded else .5))
    along, across = (1, 4, 4, 4), (2, 4, 4, 3)
    np.testing.assert_allclose((eps[along], sigma[along]), (1 + 3*fill, fill*loss), rtol=2e-5)
    np.testing.assert_allclose((eps[across], sigma[across]), crossed((.75, 4., loss), (.25, 1., 0.)), rtol=2e-5)


def ends(wall, inward, near, far):
    return tuple(sorted((wall + inward*near*H, wall + inward*far*H)))


def flush(wall, inward):
    low, high = ends(wall, inward, 0, 4)
    return Box((low, .0032, .0031), (high, .0083, .0079))


def gap(wall, inward):
    low, high = ends(wall, inward, .3, 4)
    return Box((low, .0032, .0031), (high, .0083, .0079))


BODIES = {
    "box flush": flush,
    "box a gap away": gap,
    "sphere across the wall": lambda wall, inward: Sphere((wall + inward*2.275*H, .00628, .006), .004),
    "rod across the wall": lambda wall, inward: Cylinder((wall + inward*1.825*H, .0062, .006), .0031, .0052, "z"),
    "sphere a gap away": lambda wall, inward: Sphere((wall + inward*4.55*H, .00628, .006), .004),
    "rod a gap away": lambda wall, inward: Cylinder((wall + inward*3.65*H, .0062, .006), .0031, .0052, "z"),
}
SINGLE = Box((.011, .0032, .0031), (.019, .0083, .0079))


def record(length, walls, bodies, sources, plane, smoothing, profile, sigma):
    sim = Simulation(freq_max=10e9, dx=H, domain=(length*H, .012, .012), boundary=dict(x=walls, y="pec", z="pec"),
                     **({} if profile is None else dict(dx_profile=profile)))
    for n, body in enumerate(bodies):
        apart = n and smoothing == "full_tensor"
        sim.add_material(f"lossy{n}", eps_r=math.nextafter(8., 9.) if apart else 8., sigma=sigma)
        sim.add(body, material=f"lossy{n}")
    for x in sources:
        sim.add_source((x*H, .004, .006), "ey", waveform=lambda t: 1., amplitude_kind="field")
    for y, z in ((.005, .006), (.006, .006), (.004, .005)):
        sim.add_probe((plane*H, y, z), "ey")
    return np.asarray(sim.run(n_steps=60, subpixel_smoothing=smoothing, compute_s_params=False).time_series)


@pytest.mark.parametrize("side", ["lo", "hi"])
@pytest.mark.parametrize("sigma", [2., 45.], ids=["law", "cells"])
@pytest.mark.parametrize("name,smoothing,graded", [
    *((name, True, False) for name in BODIES),
    *((name, "full_tensor", False) for name in ("box flush", "box a gap away", "sphere a gap away", "rod a gap away")),
    ("box a gap away", True, True), ("sphere a gap away", "full_tensor", True)])
def test_lossy_body_at_a_magnetic_wall_is_half_of_the_doubled_model(name, smoothing, graded, sigma, side):
    """With full_tensor the body and its image are two media a last digit apart, so that each keeps its own face.

    Its curved bodies stay half a cell off the wall: nearer, the two drawings differ without any loss too.
    """
    n, low = 15, side == "lo"
    cells = np.r_[1., [.9, 1.1]*6, 1., 1.]*H if graded else None
    walls = Boundary(lo="pmc", hi="pec") if low else Boundary(lo="pec", hi="pmc")
    half = record(n, walls, [BODIES[name](0., 1) if low else BODIES[name](n*H, -1)], [1 if low else n - 1],
                  0 if low else n, smoothing, cells if cells is None or low else cells[::-1], sigma)
    both = [SINGLE] if name == "box flush" else [BODIES[name](n*H, 1), BODIES[name](n*H, -1)]
    doubled = record(2*n, "pec", both, [n + 1, n - 1], n, smoothing,
                     None if cells is None else np.r_[cells[::-1], cells], sigma)
    np.testing.assert_allclose(half, doubled, rtol=0, atol=2e-6*np.abs(doubled).max())
