"""Size and numerical equivalence of the traced Yee smoothing program.

The unfolded references run operation by operation: compiled, one of them takes 7 GiB.
"""
import warnings
from unittest.mock import patch

import jax
import jax.numpy as jnp
import numpy as np
import pytest

from rfx import Box, Cylinder, Simulation
from rfx.geometry import _smoothing_fold
from rfx.geometry.smoothing import compute_smoothed_eps, compute_smoothed_eps_nonuniform
from rfx.grid import Grid
from rfx.model.graded_grid import make_nonuniform_grid


def _operations(program, branches):
    """Count nested loop bodies once, optionally descending into conditional branches too."""
    total = 0
    for equation in program.eqns:
        children = [p for p in equation.params.values() if hasattr(p, "jaxpr") or hasattr(p, "eqns")]
        if branches:
            children.extend(equation.params.get("branches", ()))
        total += sum(_operations(getattr(p, "jaxpr", p), branches) for p in children) if children else 1
    return total


def test_two_box_gradient_program_size():
    h = 5e-4
    length = 41 * h
    grid = Grid(20e9, (12 * h, length, length), dx=h, cpml_layers=0)

    def total(size):
        r = .08 * length * size
        boxes = [(Box((4*h, .14*length-r, z*length-r), (8*h, .14*length+r, z*length+r)), eps)
                 for z, eps in ((.3, 3.), (.7, 4.))]
        return sum(jnp.sum(edge) for edge in compute_smoothed_eps(grid, boxes, dtype=jnp.float32))

    with jax.enable_x64(False):
        program = jax.make_jaxpr(jax.grad(total))(jnp.float32(1.013))
    assert _operations(program.jaxpr, branches=False) <= 68437 // 5
    assert _operations(program.jaxpr, branches=True) <= 68437 // 3


def _four_boxes(grid, h, size, dtype):
    radius = 2*h*size
    boxes = [(Box((4*h, y-radius, 8*h-radius), (8*h, y+radius, 8*h+radius)), 2. + .5*i)
             for i in range(4) for y in [(5.2 + 10*i)*h]]
    return compute_smoothed_eps(grid, boxes, dtype=dtype)


def test_four_box_gradient_program_size():
    h = 5e-4
    grid = Grid(20e9, (12*h, 40*h, 40*h), dx=h, cpml_layers=0)

    def total(size):
        return sum(jnp.sum(edge) for edge in _four_boxes(grid, h, size, jnp.float32))

    with jax.enable_x64(False):
        program = jax.make_jaxpr(jax.value_and_grad(total))(jnp.float32(1.013))
    assert _operations(program.jaxpr, branches=True) <= 45000


def test_a_batched_call_still_leaves_out_empty_blocks():
    """A condition that differs from drawing to drawing turns into both of its sides, and every empty block is computed.

    The grid is small enough for one group of blocks, where no second condition hides the loss of the first.
    """
    h = 5e-4
    grid = Grid(20e9, (12*h, 40*h, 12*h), dx=h, cpml_layers=0)
    with jax.enable_x64(False):
        program = jax.make_jaxpr(jax.vmap(lambda size: _four_boxes(grid, h, size, jnp.float32)))(jnp.float32([1.013, .9]))
    always, whole = (_operations(program.jaxpr, branches=branches) for branches in (False, True))
    assert always < .8 * whole


@jax.enable_x64()
def test_four_boxes_match_unfolded():
    h = 2.**-10
    grid = Grid(1e9, (9*h, 40*h, 14*h), dx=h, cpml_layers=0)

    def edges(size):
        return jnp.stack(_four_boxes(grid, h, size, jnp.float64))

    q = jnp.float64(1.013)
    actual = jax.jit(edges)(q)
    with patch.object(_smoothing_fold, "fold_edges", return_value=None):
        expected, _ = jax.jvp(edges, (q,), (jnp.ones_like(q),))
    np.testing.assert_allclose(actual, expected, atol=1e-12 * np.max(np.abs(expected)), rtol=0, equal_nan=False)


def test_traced_face_limit_counts_distinct_cuts_in_one_cell():
    h = 2.**-10
    grid = Grid(1e9, (6*h,) * 3, dx=h, cpml_layers=0)

    def edge(gap):
        slabs = [(Box((0., 0., (a+gap)*h), (6*h, 6*h, (b+gap)*h)), 9.)
                 for a, b in ((2.625, 2.875), (3.125, 3.375), (3.375+gap, 5.))]
        own = Box((0., 0., 0.), (3.25*h, 6*h, 6*h))
        return compute_smoothed_eps(grid, [*slabs, (own, 3.)], dtype=jnp.float32)[1][3, 3, 3]

    compiled = jax.jit(edge)
    np.testing.assert_allclose(compiled(jnp.float32(0.)), edge(0.), rtol=1e-6)
    for read in (compiled, jax.grad(edge), jax.jit(jax.grad(edge))):
        with pytest.raises(Exception, match="5 flat faces of bodies with traced coordinates"):
            jax.block_until_ready(read(jnp.float32(.03125)))
            jax.effects_barrier()


@pytest.mark.parametrize("graded", [False, True])
@pytest.mark.parametrize("drawing", ["touching-boxes", "periodic-rod"])
@jax.enable_x64()
def test_mapped_edges_and_slopes_match_separate_readings(graded, drawing):
    h = 2.**-10
    periodic = "y" if drawing == "periodic-rod" else ""
    domain = (7*h,) * 3
    if graded:
        widths = h * np.array([1., .75, 1.25, 1.25, .75, 1., 1.])
        grid = make_nonuniform_grid(domain[:2], widths, h, cpml_layers=0, cpml_axes="",
                                    periodic_axes=periodic, domain=domain)
    else:
        grid = Grid(1e9, domain, dx=h, cpml_layers=0, periodic_axes=periodic)
    solve = compute_smoothed_eps_nonuniform if graded else compute_smoothed_eps

    def edges(q):
        if periodic:
            bodies = [(Cylinder((3*h, .8*h, 3*h), q*h, 4*h, "x"), 5.)]
        else:
            bodies = [(Box((a*h, (1.3+q)*h, 1.2*h), (b*h, (5.9+q)*h, 5.75*h)), eps)
                      for a, b, eps in ((1., 3., 3.), (3., 6., 5.))]
        return jnp.stack(solve(grid, bodies, dtype=jnp.float64))

    def reading(q):
        return jax.jvp(edges, (q,), (jnp.ones_like(q),))

    original = _smoothing_fold.fold_edges
    readings = []

    def mapped(*args):
        result = original(*args)
        readings.append(result is not None)
        return result

    q = jnp.float64(1.21 if periodic else .037)
    with patch.object(_smoothing_fold, "fold_edges", mapped):
        actual = jax.jit(reading)(q)
    assert readings and all(readings)
    with patch.object(_smoothing_fold, "fold_edges", return_value=None):
        reference = reading(q)
    for got, expected in zip(actual, reference, strict=True):
        peak = np.max(np.abs(expected))
        assert peak > 0
        np.testing.assert_allclose(got, expected, atol=1e-12 * peak, rtol=0, equal_nan=False)


def _drawing_edges(scene, size):
    h = 2.**-10
    plane = scene == "plane-rods"
    domain = (41*h, 41*h, h) if plane else (9*h,) * 3
    grid = Grid(1e9, domain, dx=h, cpml_layers=0,
                **({"mode": "2d_tmz", "periodic_axes": "y"} if plane else {}))
    r = size * h
    left = Box((3*h, 2*h-r, 2*h-r), (7*h, 2*h+r, 2*h+r))
    if plane:
        bodies = [(Cylinder((a*h, .6*h, 0.), r, 4*h, "z"), eps) for a, eps in ((2., 3.), (6., 4.))]
    elif scene in ("slab-box", "slab-rod"):
        part = left if scene == "slab-box" else Cylinder((5*h, 4*h, 4*h), r, 4*h, "x")
        bodies = [(Box((0., 0., 0.), (3*h, 9*h, 9*h)), 2.2), (part, 4.)]
    elif scene == "box-rod":
        bodies = [(left, 3.), (Cylinder((5*h, 6*h, 6*h), r, 4*h, "x"), 4.)]
    else:
        bodies = [(left, 3.), (Box((3*h, 4*h-r, 2*h-r), (7*h, 4*h+r, 2*h+r)), 3.)]
    return jnp.stack(compute_smoothed_eps(grid, bodies, dtype=jnp.float64))


@pytest.mark.parametrize("scene", ["slab-box", "slab-rod", "box-rod", "same-medium", "plane-rods"])
@jax.enable_x64()
def test_general_fold_matches_unfolded(scene):
    def reading(q):
        return jax.jvp(lambda x: _drawing_edges(scene, x), (q,), (jnp.ones_like(q),))

    q = jnp.float64(1.17)
    original = _smoothing_fold.fold_edges

    def folded(*args):
        result = original(*args)
        assert result is not None
        return result

    with patch.object(_smoothing_fold, "fold_edges", side_effect=folded) as fold:
        actual = jax.jit(reading)(q)
        fold.assert_called()
    with patch.object(_smoothing_fold, "fold_edges", return_value=None):
        expected = reading(q)
    for got, reference in zip(actual, expected, strict=True):
        peak = np.max(np.abs(reference))
        assert peak > 0
        np.testing.assert_allclose(got, reference, atol=1e-12 * peak, rtol=0, equal_nan=False)


@jax.enable_x64()
def test_a_wider_moving_rod_painted_between_two_touching_rods_ends_the_first_one():
    h = 2.**-10
    grid = Grid(1e9, (9*h,) * 3, dx=h, cpml_layers=0)
    drawn = [(1.7, 1.1, 5., 4.), (2.4, 2.2, 5.3, 1.5), (1.7, 5., 8., 9.8)]

    def reading(q):
        def edges(q):
            bodies = [(Cylinder(((4. + q)*h, (4. + q)*h, ((low + high)/2 + q)*h), radius*h, (high - low)*h, "z"), eps)
                      for radius, low, high, eps in drawn]
            return jnp.stack(compute_smoothed_eps(grid, bodies, dtype=jnp.float64))
        return jax.jvp(edges, (q,), (jnp.ones_like(q),))

    tables = []
    original = _smoothing_fold._painted_between

    def between(*args):
        tables.append(original(*args))
        return tables[-1]

    q = jnp.float64(.037)
    with patch.object(_smoothing_fold, "_painted_between", between):
        actual = jax.jit(reading)(q)
    assert tables and tables[0][2, 0].tolist() == [False, True, False]
    with patch.object(_smoothing_fold, "fold_edges", return_value=None):
        expected = reading(q)
    for got, reference in zip(actual, expected, strict=True):
        peak = np.max(np.abs(reference))
        assert peak > 0
        np.testing.assert_allclose(got, reference, atol=1e-12 * peak, rtol=0, equal_nan=False)


@pytest.mark.parametrize("far", ["first", "last"])
def test_a_box_drawn_from_far_below_keeps_its_own_rounding_beside_a_near_one(far):
    """One box starts 100,000 cells below the grid; its length must not widen the rounding of any other end."""
    h = 2.**-10
    grid = Grid(1e9, (9*h,) * 3, dx=h, cpml_layers=0)

    def edges(size, dtype):
        below = Box((1.6*h, 1.7*h, -1e5*h), ((4. + 1.3*size)*h, 6.2*h, 3.01*h)), 2.5
        above = Box((2.2*h, 2.3*h, 3.01*h), ((4.1 + 1.4*size)*h, 5.4*h, 5.3*h)), 4.
        return jnp.stack(compute_smoothed_eps(grid, [below, above] if far == "first" else [above, below], dtype=dtype))

    runs = []
    original = _smoothing_fold._runs

    def watched(*args):
        for run in original(*args):
            runs.append(len(run[0]))
            yield run

    with patch.object(_smoothing_fold, "_runs", watched), jax.enable_x64(False):
        compiled = jax.jit(lambda size: edges(size, jnp.float32))(jnp.float32(.97))
    assert set(runs) == {2}
    with jax.enable_x64():
        q = jnp.float64(.97)
        shared = jax.jit(lambda size: edges(size, jnp.float64))(q)
        with patch.object(_smoothing_fold, "fold_edges", return_value=None):
            expected = np.asarray(jax.jvp(lambda size: edges(size, jnp.float64), (q,), (jnp.ones_like(q),))[0])
    np.testing.assert_allclose(shared, expected, atol=1e-12 * expected.max(), rtol=0)
    np.testing.assert_allclose(compiled, expected, rtol=6e-3)


@jax.enable_x64()
def test_batched_gradients_match_single_unfolded_calls():
    def total(q):
        return jnp.sum(_drawing_edges("box-rod", q))

    sizes = jnp.array([.87, 1., 1.17])
    actual = jax.jit(jax.vmap(jax.grad(total)))(sizes)
    with patch.object(_smoothing_fold, "fold_edges", return_value=None):
        expected = jnp.stack([jax.grad(total)(q) for q in sizes])
    assert np.isfinite(actual).all()
    np.testing.assert_allclose(actual, expected, rtol=1e-12, atol=1e-12, equal_nan=False)


def test_permittivity_gradient_on_a_fixed_drawing_reports_smoothed_fills():
    """Smoothing represents a face between two nodes, so the size report has nothing to say about it."""
    h = 1e-3

    def energy(eps_r):
        sim = Simulation(freq_max=10e9, domain=(8*h,) * 3, dx=h, boundary="pec")
        sim.add_material("slab", eps_r=2.2)
        sim.add_material("part", eps_r=eps_r)
        sim.add(Box((0., 0., 0.), (8*h, 8*h, 2.3*h)), material="slab")
        sim.add(Box((2*h, 2*h, 4*h), (5.2*h, 6*h, 6*h)), material="part")
        sim.add_source((4*h, 4*h, 7*h), "ez")
        sim.add_probe((3*h, 3*h, 7*h), "ez")
        return jnp.sum(sim.forward(n_steps=2, subpixel_smoothing=True).time_series ** 2)

    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        jax.grad(energy)(4.)
    assert not [str(w.message) for w in caught if "extent miss" in str(w.message)]


@pytest.mark.parametrize("gap, allowed", [(0., True), (.125, False)])
def test_two_faces_that_only_rounding_holds_apart_count_as_one(gap, allowed):
    """Five nested rods, the top of the first drawn on that of the second: four planes in a cell, which is allowed.

    The rods start where a cell ends, 5.2 - 2.7 cells from zero. float32 places that end to 1e-6 of a cell, and the
    permittivity steps by 8 there.
    """
    h = 1e-3
    grid = Grid(10e9, (12*h, 8*h, 8*h), dx=h, cpml_layers=0)

    def edges(gap):
        tops = (3.1 + gap, 3.1, 2.9, 2.75, 2.6)
        rods = [(Cylinder((5.2*h, 4*h, (1.2 + top) / 2 * h), 2.7*h, (top - 1.2) * h, "z"), eps)
                for top, eps in zip(tops, (9., 4., 7., 3., 5.))]
        return jnp.stack(compute_smoothed_eps(grid, rods, dtype=jnp.float32))

    if allowed:
        np.testing.assert_allclose(jax.jit(edges)(jnp.float32(gap)), edges(gap), rtol=8e-6)
        return
    with pytest.raises(Exception, match="5 flat faces of bodies with traced coordinates"):
        jax.block_until_ready(jax.jit(edges)(jnp.float32(gap)))
        jax.effects_barrier()


def test_a_gpu_keeps_one_calculation_for_each_body(monkeypatch):
    h = 2.**-10
    grid, called, fold = Grid(1e9, (5 * h,) * 3, dx=h, cpml_layers=0), [], _smoothing_fold.fold_edges
    monkeypatch.setattr(_smoothing_fold, "fold_edges", lambda *a: called.append(1) or fold(*a))

    def edges(q):
        bodies = [(Box((1.2 * h,) * 3, (2.6 * h * q,) * 3), 4.), (Box((2.6 * h * q, 1.2 * h, 1.2 * h), (3.7 * h,) * 3), 2.)]
        return jnp.stack(compute_smoothed_eps(grid, bodies, dtype=jnp.float32))

    jax.eval_shape(edges, jnp.float32(1.))
    assert called
    called.clear()
    monkeypatch.setattr(jax, "default_backend", lambda: "gpu")
    jax.eval_shape(edges, jnp.float32(1.))
    assert not called


@pytest.mark.parametrize("h, end", [(3e-4, 4.5), (2.**-10, 3.3)], ids=["on-a-half-cell", "inside-a-cell"])
def test_a_gpu_reads_two_planes_for_each_body(monkeypatch, h, end):
    from rfx.geometry import _smoothing_cells
    monkeypatch.setattr(jax, "default_backend", lambda: "gpu")
    grid, sizes, whole = Grid(1e9, (24 * h,) * 3, dx=h, cpml_layers=0), [], _smoothing_cells._Samples
    monkeypatch.setattr(_smoothing_cells, "_Samples", lambda xp, shape, index: sizes.append(index[0].size) or whole(xp, shape, index))

    def edges(low):
        slab, body = Box((0.,) * 3, (24 * h, 24 * h, 4.3 * h)), Box((3.3 * h, low, 4.3 * h), (15.7 * h, low + 6 * h, 13.6 * h))
        return jnp.stack(compute_smoothed_eps(grid, [(slab, 2.2), (body, 4.)], dtype=jnp.float32))

    at = end * h
    near = [np.asarray(jax.jit(edges)(jnp.float32(at * (1 + step)))) for step in (-4e-6, 0., 4e-6)]
    assert sizes and max(sizes) <= 12 * 25**2
    np.testing.assert_allclose(near[1], (near[0] + near[2]) / 2, atol=3e-4)


def test_a_traced_end_on_a_half_cell_counts_for_one_support():
    from types import SimpleNamespace
    from rfx.geometry._smoothing_cells import _cut_lines
    h, n = 3e-4, 24
    line = np.arange(n + 1) * h
    lattice = SimpleNamespace(widths_at=lambda *_: (np.float64(h), np.float64(h)), _line=lambda *_: line, _local=lambda _, v: v)

    def planes(low):
        body = SimpleNamespace(index=0, shape=Box((low,) * 3, (low + 6 * h,) * 3), image=(0, 0, 0))
        return _cut_lines(lattice, 1, 0, [body])[0]

    for cell in range(3, n - 9):
        assert int(jax.jit(planes)(jnp.float32((cell + .5) * h)).sum()) <= 2
