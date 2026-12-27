"""A periodic array of metal loops on a slab: a mesh graded along the wave against the uniform mesh."""

import jax.numpy as jnp
import numpy as np
import pytest

import rfx
from rfx.boundaries.spec import BoundarySpec

PERIOD, SPACE, PLANE = 10e-3, 30e-3, 12e-3
FREQS = np.arange(7e9, 19e9 + 1, 25e6)


def cells_along_the_wave(cell, graded):
    """Cells of 1/N of the slab in it; outside, up to 1.6 times as long on the graded mesh."""
    if not graded:
        return np.full(round((2 * SPACE + PERIOD) / cell), cell), round(SPACE / cell)
    near = cell * np.array([1.2, 1.44, 1.6])
    count = int(np.ceil((SPACE - near.sum()) / (1.6 * cell)))
    side = np.r_[near, np.full(count, (SPACE - near.sum()) / count)]
    return np.r_[side[::-1], np.full(round(PERIOD / cell), cell), side], len(side)


def solve(n, graded, loop):
    cell = PERIOD / n
    along, front = cells_along_the_wave(cell, graded)
    nodes = np.r_[0., np.cumsum(along)]
    face, back = float(nodes[front]), float(nodes[front + n])
    across = np.full(n, cell)
    mesh = dict(dx_profile=along, dy_profile=across, dz_profile=across) if graded else {}
    sim = rfx.Simulation(freq_max=20e9, domain=(float(nodes[-1]), PERIOD, PERIOD), dx=float(along[0]),
                         cpml_layers=10,
                         boundary=BoundarySpec(x="cpml", y="periodic", z="periodic"), snap="declared", **mesh)
    if loop:
        sim.add_material("slab", eps_r=2.2)
        sim.add(rfx.Box((face, 0., 0.), (back, PERIOD, PERIOD)), material="slab")
        for y0, y1, z0, z1 in ((2, 3, 2, 8), (7, 8, 2, 8), (3, 7, 2, 3), (3, 7, 7, 8)):
            sim.add(rfx.Box((face, y0 * 1e-3, z0 * 1e-3), (face, y1 * 1e-3, z1 * 1e-3)), material="pec")
    sim.add_tfsf_source(f0=13e9, bandwidth=.5, polarization="ez", direction="+x", margin=4)
    for name, x in (("front", face - PLANE), ("behind", back + PLANE)):
        sim.add_dft_plane_probe(axis="x", coordinate=x, component="ez", freqs=jnp.asarray(FREQS), name=name)
        sim.add_probe((x, 2e-3, 2e-3), "ez")
    grid = sim._build_nonuniform_grid() if graded else sim._build_grid()
    result = sim.run(n_steps=int(np.ceil(8e-9 / float(grid.dt))))
    assert result.settling_witness["status"] == "pass", result.settling_witness["reason"]
    return result, (face, back)


def coefficients(n, graded):
    (full, faces), (empty, _) = (solve(n, graded, loop) for loop in (True, False))
    out = rfx.slab_coefficients(full, empty, reflected="front", transmitted="behind", faces=faces)
    return np.asarray(out.transmission), np.asarray(out.reflection)


def null(values):
    """Frequency of the smallest magnitude, from a parabola through seven bins of the power."""
    i = int(np.argmin(np.abs(values)))
    curve = np.polyfit(FREQS[i - 3:i + 4] / 1e9, np.abs(values[i - 3:i + 4]) ** 2, 2)
    return -curve[1] / 2 / curve[0]


@pytest.mark.slow
def test_loop_array_agrees_with_the_uniform_mesh_over_three_meshes():
    def db(values):
        return 20 * np.log10(np.maximum(np.abs(values), 1e-12))

    apart, nulls = [], []
    for n in (20, 30, 40):
        uniform, graded = coefficients(n, False), coefficients(n, True)
        apart.append([np.max(np.abs(g - u)) for g, u in zip(graded, uniform)])
        nulls.append(abs(null(graded[0]) / null(uniform[0]) - 1))
        print(n, apart[-1], null(uniform[0]), null(graded[0]), flush=True)
    apart, nulls = np.array(apart), np.array(nulls)
    assert np.all(np.diff(apart, axis=0) < 0) and np.all(np.diff(nulls) < 0), (apart, nulls)
    assert nulls[-1] < .01
    for g, u in zip(graded, uniform):
        read = db(u) > -20
        assert np.max(np.abs(db(g) - db(u))[read]) < 2
