"""A traced drawing must not leave out a joint that the same drawing in plain numbers has."""
import jax
import jax.numpy as jnp
import numpy as np
import pytest

from rfx import Box, Cylinder
from rfx.geometry._smoothing_reach import can_join
from rfx.geometry._smoothing_solid import _extended, solver_pairs
from rfx.geometry._smoothing_support import in_double
from rfx.grid import Grid

H, EPS = 1e-3, 5.
FACES = {f"{axis}_{side}" for axis in "xyz" for side in ("lo", "hi")}
FAR = ("box", (6.5, 6.5, 6, 7.3, 7, 7), float)


def _grid(magnetic=(), periodic=""):
    walls = {face for face in FACES if face[0] not in periodic}
    return Grid(1e9, (8*H,)*3, dx=H, cpml_layers=0, periodic_axes=periodic, pmc_faces=walls & set(magnetic),
                pec_faces=walls - set(magnetic))


def _body(kind, numbers, number, traced=None):
    v = [number(x*H) for x in numbers]
    if traced is not None:
        v[traced[0]] = traced[1]
    return Box(tuple(v[:3]), tuple(v[3:])) if kind == "box" else Cylinder(tuple(v[:3]), v[3], v[4], axis=kind)


def _missed(grid, drawn, which, place):
    """The ends that the plain rule moves and the bodies that another one holds, but the traced one takes as fixed."""
    def bodies(value):
        traced = [(place, value) if n == which else None for n in range(len(drawn))]
        found = solver_pairs(grid, [(_body(*body, t), EPS) for body, t in zip(drawn, traced)])
        return found, [i for i in range(len(found)) if i not in found.images]

    def ask(value):
        found, real = bodies(value)
        shapes = [shape for shape, _ in found]
        answers.append([yes[real] for yes in can_join(grid, shapes, [in_double(s) for s in shapes], found.exact,
                                                      [i in real for i in range(len(found))])])
        return value
    answers = []
    value = np.float32(drawn[which][1][place]*H)
    jax.make_jaxpr(ask)(value)
    found, real = bodies(value)
    ids = list(range(len(found)))
    pieces, _ = _extended(grid, found, ["medium"]*len(ids), "medium", ids, found.images, found.rounding, np)
    moved = (pieces.lo != pieces.drawn[:, 0]) | (pieces.hi != pieces.drawn[:, 1])
    held = pieces.held()[real] & (np.array(real)[:, None] != np.array(ids)[None])
    (moves, holds), = answers
    assert len(moves) == len(real)
    return moved[real] & ~moves, held.any(axis=0)[real] & ~holds, moved[real].sum()


def test_a_mirror_image_carries_a_rod_into_its_partners():
    """The Boxes hold the section of the rod only together with their images behind the magnetic wall."""
    drawn = [("box", (1, 1, 0, 3.3, 5, .5), float), ("box", (1, 1, .5, 3.3, 5, 4), float), ("x", (4.45, 3, 0, 1.4, 2.3), float), FAR]
    missed, held, moved = _missed(_grid({"z_lo"}), drawn, 3, 3)
    assert moved and not missed.any() and not held.any()


def test_an_end_is_as_rough_as_the_piece_that_gives_it():
    """The Box in the middle is drawn in single precision and lends its ends to the others and to the rod."""
    drawn = [("box", (2, 2, 1, 4.3, 5, 2.3), float), ("box", (2, 1, 2.3, 4.3, 5, 4.2), np.float32),
             ("box", (2, 2, 4.2, 4.3, 6, 6.5), float), ("x", (5.15, 3.5, 3.5, 1.4, 1.7), float), FAR]
    missed, held, moved = _missed(_grid(), drawn, 4, 3)
    assert moved and not missed.any() and not held.any()


def test_a_face_traced_past_the_opposite_one_can_still_lie_in_another_body():
    """The lower face of the second Box is traced, and its value lies above the upper face."""
    drawn = [("box", (1, 1, 3.02, 7, 7, 6.5), float), ("box", (2, 2, 3.03, 5.3, 5.3, 3), float)]
    _, held, _ = _missed(_grid(), drawn, 1, 2)
    assert not held.any()


@pytest.mark.parametrize("periodic", ["", "z"])
def test_no_joint_of_random_cut_bodies_is_missed(periodic):
    """A Box cut into pieces of mixed precision, with rods and Boxes on its faces across the cuts, at any wall."""
    draw, joints = np.random.default_rng(7), 0
    for _ in range(300):
        def tenth(low, high):
            return float(np.round(draw.uniform(low, high), draw.integers(0, 3)))
        grid = _grid([face for face in sorted(FACES) if draw.random() < .35], periodic)
        low = [draw.choice([0., 0., 1., tenth(0, 3)]) for _ in range(3)]
        high = [draw.choice([8., tenth(a + 2, 8)]) for a in low]
        boxes = [(low, high)]
        for _ in range(draw.integers(1, 4)):
            n, a = draw.integers(len(boxes)), draw.integers(3)
            one, two = boxes[n]
            cut = tenth(one[a], two[a])
            if one[a] + .05 < cut < two[a] - .05:
                boxes[n:n + 1] = [(one, [*two[:a], cut, *two[a + 1:]]), ([*one[:a], cut, *one[a + 1:]], two)]
        kinds = [(float,), (np.float32,), (float, np.float32)][draw.integers(3)]
        drawn = [("box", (*one, *two), kinds[draw.integers(len(kinds))]) for one, two in boxes]
        a, up = draw.integers(3), draw.random() < .5
        face, length = (high if up else low)[a], tenth(.3, 3)
        ends = sorted((face, face + (length if up else -length)))
        centre = [draw.choice([low[b], high[b], tenth(low[b], high[b]), 0., 8.]) for b in range(3)]
        if draw.random() < .6:
            centre[a] = sum(ends) / 2
            drawn.append(("xyz"[a], (*centre, tenth(.4, 2.2), length), kinds[0]))
        else:
            sides = [sorted((c, tenth(l, h) + .05)) for c, l, h in zip(centre, low, high)]
            sides[a] = ends
            drawn.append(("box", (*(s[0] for s in sides), *(s[1] for s in sides)), kinds[0]))
        missed, held, moved = _missed(grid, [*drawn, FAR], len(drawn), 3)
        assert not missed.any() and not held.any(), (drawn, grid.pmc_faces)
        joints += moved
    assert joints > 300
