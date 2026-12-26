"""Several material samples on one reading of the drawing give what separate builds give."""

import jax
import numpy as np
import pytest

from rfx import Box, Sphere
from rfx.geometry import smoothing
from rfx.geometry._smoothing_media import SAMPLE_BLOCKS, medium_keys, sampled_tangent
from rfx.geometry.node_tensor import compute_node_tensor_eps
from rfx.model.tensor_operands import smoothed_eps
from tests._lossy_edge_scenes import MESHES, SIDE, assembled, edges, layer, rod, scene

BODIES = ((layer(0., 0.0034), 2., 0.05), rod(0.4, 6.), (Sphere((0.0031, 0.0033, 0.0052), 0.0022), 9., 1.3),
          (Box((0.0052, 0.0013, 0.0046), (SIDE, 0.0036, 0.0071)), 6., 0.7))
STRONG = ((layer(0., 0.0034), 2., 5.5), rod(0.4, 6.), (Sphere((0.0031, 0.0033, 0.0052), 0.0022), 3., 9.3))
FULL = pytest.mark.parametrize("full", [False, True], ids=["diagonal", "full-tensor"])


def builder(grid, full):
    if full:
        return lambda pairs, **options: compute_node_tensor_eps(grid, pairs, **options)
    smooth = smoothing.compute_smoothed_eps_nonuniform if hasattr(grid, "dx_arr") else smoothing.compute_smoothed_eps
    return lambda pairs, **options: smooth(grid, pairs, dtype=np.float32, **options)


@FULL
@MESHES
def test_samples_equal_separate_builds(graded, full):
    grid = scene(graded, *BODIES)._build_realized_grid()
    build = builder(grid, full)
    pairs, losses = [(s, e) for s, e, _ in BODIES], tuple(v for *_, v in BODIES)
    keys = medium_keys(pairs, losses)
    eps = tuple(e for _, e in pairs)
    raised = tuple(e + 3 * v for e, v in zip(eps, losses))
    first, second = build(pairs, samples=[(eps, (losses, eps)), (raised, ())], keys=keys)
    if full:
        alone = [build(pairs, sigmas=s, keys=keys) for s in (losses, eps)]
        pairs_of = [(first.nodes, alone[0].nodes), (first.diagonal, alone[0].diagonal),
                    *((got, one.sigma) for got, one in zip(first.sigma, alone, strict=True)),
                    (second.diagonal, build([(s, e) for (s, _), e in zip(pairs, raised)], keys=keys).diagonal)]
    else:
        alone = [build(pairs, sigmas=s, keys=keys) for s in (losses, eps)]
        pairs_of = [(first[0], alone[0][0]), *((got, one[1]) for got, one in zip(first[1], alone, strict=True)),
                    (second[0], build([(s, e) for (s, _), e in zip(pairs, raised)], keys=keys))]
    for got, expected in pairs_of:
        for a, b in zip(jax.tree.leaves(got), jax.tree.leaves(expected), strict=True):
            np.testing.assert_array_equal(np.asarray(a), np.asarray(b))


@pytest.mark.parametrize("bodies", [BODIES, STRONG], ids=["law-alone", "very-lossy"])
def test_the_law_reads_the_drawing_once(monkeypatch, bodies):
    """The setup of a lossy scene costs one reading of its bodies, also where a loss tangent exceeds 6.4."""
    sim = scene(False, *bodies)
    grid, cells = sim._build_realized_grid(), assembled(sim)
    read, count = smoothing._medium_groups, []
    monkeypatch.setattr(smoothing, "_medium_groups", lambda *a, **k: count.append(1) or read(*a, **k))
    _, sigma = edges(sim, grid, cells)
    assert max(float(s.max()) for s in sigma) > 0.1
    assert len(count) == 1


_COMPILES = {"on": False, "count": 0}


def _count_compile(event, _seconds, **_):
    if _COMPILES["on"] and event == "/jax/core/compile/backend_compile_duration":
        _COMPILES["count"] += 1


jax.monitoring.register_event_duration_secs_listener(_count_compile)


@FULL
def test_bodies_of_other_sizes_reuse_the_compiled_derivative(full):
    """Every body cuts another number of edges; only the first setup of a process pays for the compilation."""
    def build(size):
        sim = scene(False, (Box((0.0012, 0.0013, 0.0014), (0.0012 + size, 0.0053, 0.0061)), 4., 0.3),
                    (Sphere((0.0071, 0.0066, 0.0052), 0.55 * size), 6., 0.7))
        grid, cells = sim._build_realized_grid(), assembled(sim)
        pairs, _ = smoothing.smoothed_shape_pairs(sim, grid)
        _COMPILES.update(on=True, count=0)
        try:
            smoothed_eps(sim, grid, cells, pairs, "full_tensor" if full else True)
        finally:
            _COMPILES["on"] = False
        return _COMPILES["count"]
    jax.clear_caches()
    assert build(0.0031) > 0
    assert build(0.0043) == 0


def test_the_derivative_in_blocks_is_the_derivative_of_every_marked_sample():
    x = np.linspace(-2., 3., 1300).reshape(10, 10, 13)
    scale, mask = np.arange(3.), x > 0.4
    assert np.count_nonzero(mask) > SAMPLE_BLOCKS[0]
    got, = sampled_tangent(lambda xp, depth, table: (table[2] * depth**2,), x, (scale,), (np.ones(3),), (x,), mask)
    np.testing.assert_array_equal(got, np.where(mask, x**2, x))
