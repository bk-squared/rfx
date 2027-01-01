"""Nested checkpointing in ``rfx.stepping.segmented_scan`` and its planner.

The toy is a 2-D leap-frog grid (Ez, Hx, Hy on 40 x 40 float32 cells, an
initial Ez bump and a point source) with a per-cell update coefficient as
the differentiable parameter, so the reverse pass needs a per-step record.
Lengths are outermost first. The one-level reference is BASE 1d5712706.
"""

import json
import sys

import jax
import jax.extend.core as jex
import jax.numpy as jnp
import numpy as np
import pytest

from rfx.stepping import plan_checkpoint_lengths, segmented_scan
from rfx.stepping.remat import checkpoint_lengths, checkpoint_memory
from rfx.stepping.scan import step_scan
from tests._loops import outermost_scans


def _main_effective_chunk(n, chunk):
    """The segment length a remat over ``n`` steps uses, or None (no remat).

    A chunk above n/2 leaves one full segment and a tail; XLA then keeps the
    whole per-step tape (measured: chunk 61 of 120 steps used the memory of
    no remat). Such a chunk is clamped to n // 2, so there are always at
    least two full segments. Only memory and compute depend on it, never a
    result.
    """
    if chunk is None or not (0 < chunk < n):
        return None
    return min(int(chunk), max(1, n // 2))


def _main_segmented_scan(step_fn, carry, xs, chunk, scan=step_scan):
    """Scan a pytree record in checkpointed chunks and a real partial tail.

    ``scan`` controls the outer scan, allowing callers to retain recording
    hooks. Inner scans always use ``step_scan``. Inactive segmentation
    delegates directly to ``scan`` without adding a checkpoint wrapper.
    """
    n = jax.tree_util.tree_leaves(xs)[0].shape[0]
    chunk = _main_effective_chunk(n, chunk)
    if chunk is None:
        return scan(step_fn, carry, xs)

    m, r = divmod(n, chunk)
    end = m * chunk
    segments = jax.tree_util.tree_map(
        lambda x: x[:end].reshape((m, chunk) + x.shape[1:]), xs
    )

    def segment_body(c, s):
        return step_scan(step_fn, c, s)

    body = jax.checkpoint(segment_body)
    carry, ys = scan(body, carry, segments)
    ys = jax.tree_util.tree_map(
        lambda y: y.reshape((end,) + y.shape[2:]), ys
    )
    if r:
        tail = jax.tree_util.tree_map(lambda x: x[end:][None], xs)
        carry, tail_ys = scan(body, carry, tail)
        ys = jax.tree_util.tree_map(
            lambda y, t: jnp.concatenate((y, t[0]), axis=0), ys, tail_ys
        )
    return carry, ys


N = 40


def _run(scan_fn, coef, n, chunk):
    """An initial field is already present so even a one-step record has a gradient."""
    def step(carry, x):
        ez, hx, hy = carry
        hx = hx - 0.4 * (jnp.roll(ez, -1, axis=1) - ez)
        hy = hy + 0.4 * (jnp.roll(ez, -1, axis=0) - ez)
        curl = (hy - jnp.roll(hy, 1, axis=0)) - (hx - jnp.roll(hx, 1, axis=1))
        ez = ez + coef * curl
        ez = ez.at[N // 3, N // 3].add(x)
        return (ez, hx, hy), ez[2 * N // 3, N // 2]

    t = jnp.arange(n, dtype=jnp.float32)
    xs = jnp.exp(-((t - 12.0) / 5.0) ** 2) * jnp.sin(0.6 * t)
    zeros = jnp.zeros((N, N), jnp.float32)
    r2 = (jnp.arange(N, dtype=jnp.float32)[:, None] - 0.6 * N) ** 2 + (
        jnp.arange(N, dtype=jnp.float32)[None, :] - 0.5 * N) ** 2
    ez0 = jnp.exp(-r2 / 8.0)
    return scan_fn(step, (ez0, zeros, zeros), xs, chunk)


def _loss(scan_fn, chunk, n):
    def loss(coef):
        (ez, hx, hy), ys = _run(scan_fn, coef, n, chunk)
        return jnp.sum(ys ** 2) + 1e-3 * jnp.sum(ez ** 2)
    return loss


COEF = 0.4 * (1.0 + 0.2 * jax.random.uniform(jax.random.PRNGKey(0), (N, N)))


def _values_and_grad(scan_fn, chunk, n):
    carry, ys = jax.jit(lambda c: _run(scan_fn, c, n, chunk))(COEF)
    grad = jax.jit(jax.grad(_loss(scan_fn, chunk, n)))(COEF)
    return [np.asarray(a) for a in (*carry, ys)], np.asarray(grad)


def _bitwise(a, b):
    return a.shape == b.shape and a.dtype == b.dtype and a.tobytes() == b.tobytes()


@pytest.mark.parametrize("c", (5, 12, 24))
@pytest.mark.parametrize("n", (1, 2, 23, 24, 25, 47, 97))
def test_one_length_tuple_is_bit_identical_to_int_and_to_main(c, n):
    ref_values, ref_grad = _values_and_grad(_main_segmented_scan, c, n)
    int_values, int_grad = _values_and_grad(segmented_scan, c, n)
    tup_values, tup_grad = _values_and_grad(segmented_scan, (c,), n)
    for ref, a, b in zip(ref_values, int_values, tup_values):
        assert _bitwise(ref, a) and _bitwise(ref, b)
    assert _bitwise(ref_grad, int_grad) and _bitwise(ref_grad, tup_grad)


LEVELS = ((24, 6), (12, 4), (5, 2), (24, 6, 2))


def _record_lengths(lengths):
    big = lengths[0]
    return sorted({1, 2, big - 1, big, big + 1, 2 * big - 1, 97, 288})


@pytest.mark.parametrize(
    "lengths,n",
    [(lengths, n) for lengths in LEVELS for n in _record_lengths(lengths)],
)
def test_nested_values_equal_plain_scan(lengths, n, record_property):
    plain_values, plain_grad = _values_and_grad(_main_segmented_scan, None, n)
    values, grad = _values_and_grad(segmented_scan, lengths, n)
    for ref, actual in zip(plain_values, values):
        assert actual.shape == ref.shape
        assert _bitwise(ref, actual), float(np.max(np.abs(actual - ref)))
    scale = float(np.max(np.abs(plain_grad)))
    assert scale > 0
    relative = float(np.max(np.abs(grad - plain_grad))) / scale
    record_property("gradient_relative_difference", relative)
    assert relative <= 1e-6, relative


def _remat_depth(jaxpr):
    """Nested checkpoints that hold a loop; from JAX 0.12.2 a step has some of its own around single operations."""
    return _remat_depth_and_loop(jaxpr)[0]


def _remat_depth_and_loop(jaxpr):
    depth, loop = 0, False
    for eqn in jaxpr.eqns:
        inner, holds = 0, eqn.primitive.name == "scan"
        for value in eqn.params.values():
            for sub in (value if isinstance(value, (tuple, list)) else (value,)):
                sub = sub.jaxpr if isinstance(sub, jex.ClosedJaxpr) else sub
                if isinstance(sub, jex.Jaxpr):
                    below, held = _remat_depth_and_loop(sub)
                    inner, holds = max(inner, below), holds or held
        if eqn.primitive.name in ("remat2", "checkpoint", "remat") and holds:
            inner += 1
        depth, loop = max(depth, inner), loop or holds
    return depth, loop


@pytest.mark.parametrize("chunk,n,expected", [
    (None, 288, 0),
    (24, 288, 1),
    ((24,), 288, 1),
    ((24, 6), 288, 2),
    ((24, 6, 2), 288, 3),
    ((24, 6), 30, 2),
    ((24, 6), 20, 1),
    ((24, 6), 5, 0),
    ((24, 6, 2), 97, 3),
])
def test_checkpoint_nesting_depth(chunk, n, expected):
    """The clamped outer lengths for 30, 20 and 5 steps are 15, inactive and inactive, respectively, leaving nesting depths of two, one and zero for lengths (24, 6)."""
    jaxpr = jax.make_jaxpr(_loss(segmented_scan, chunk, n))(COEF)
    assert _remat_depth(jaxpr.jaxpr) == expected


@pytest.mark.parametrize("chunk", [(), (6, 24), (6, 6), (6, 0), (6, -1),
                                   (True, 1), (6, 2.0), (6.0,)])
def test_invalid_lengths_are_refused(chunk):
    with pytest.raises(ValueError):
        segmented_scan(lambda c, x: (c, x), 0.0, jnp.zeros(8), chunk)


def _tail_unit_depth(chunk, n):
    """Checkpoint nesting depth inside the outermost tail unit only: the
    top-level scan of length 1 that runs the r leftover steps."""
    scans = list(outermost_scans(
        jax.make_jaxpr(_loss(segmented_scan, chunk, n))(COEF).jaxpr))
    lengths = [eqn.params["length"] for eqn in scans]
    assert sorted(lengths) == sorted([n // chunk[0], 1]), lengths
    return _remat_depth(scans[lengths.index(1)].params["jaxpr"].jaxpr)


@pytest.mark.parametrize("chunk,n,expected", [
    ((24, 6, 2), 118, 3),
    ((24, 6, 2), 100, 2),
    ((36, 6), 287, 2),
    ((24, 6, 2), 97, 1),
])
def test_outer_tail_is_split_by_the_inner_levels(chunk, n, expected):
    """The expected tail depth is one for the tail unit's checkpoint plus the inner levels the clamp leaves active on the leftover steps."""
    assert _tail_unit_depth(chunk, n) == expected


def test_two_levels_use_less_compiled_memory_than_their_outer_level(
        record_property):
    """On CPU the compiled temporary-byte comparison is a report of XLA's static analysis."""
    n = 288
    field = 3 * N * N * 4
    common = dict(boundary_bytes=field, step_bytes=field, static_bytes=0,
                  budget_bytes=0)
    one = plan_checkpoint_lengths(n, max_levels=1, **common)
    two = plan_checkpoint_lengths(n, max_levels=2, **common)
    assert one.levels == 1 and two.levels == 2

    def temp_bytes(chunk):
        compiled = jax.jit(jax.grad(_loss(segmented_scan, chunk, n))).lower(
            COEF).compile()
        try:
            analysis = compiled.memory_analysis()
        except Exception:
            return None
        value = getattr(analysis, "temp_size_in_bytes", None)
        return None if value is None else int(value)

    outer = (two.lengths[0],)
    nested, flat = temp_bytes(two.lengths), temp_bytes(outer)
    if not nested and not flat:
        pytest.skip(f"{jax.default_backend()} memory_analysis() gives no temp "
                    "bytes; the device gate is the GPU suite")
    report = dict(
        nested=nested, nested_lengths=two.lengths, outer_only=flat,
        outer_lengths=outer, planner_one_level=temp_bytes(one.lengths),
        planner_one_level_lengths=one.lengths, plain=temp_bytes(None),
        model_one_level=one.peak_bytes, model_two_levels=two.peak_bytes)
    record_property("temp_bytes", report)
    sys.stderr.write(f"compiled temp bytes: {report}\n")
    assert nested is not None and flat is not None, report
    assert nested < flat, report


BYTES = dict(boundary_bytes=1.45e6, step_bytes=3.85e6, static_bytes=2.0e8)


def _assert_clamp_leaves_lengths(n, lengths):
    enclosing = n
    for length in lengths:
        assert 0 < length < enclosing and length <= enclosing // 2, (n, lengths)
        enclosing = length


BYTES_EDGE = dict(boundary_bytes=1.0e8, step_bytes=1.0e6, static_bytes=0.0)


@pytest.mark.parametrize("byte_counts", (BYTES, BYTES_EDGE), ids=("fit", "edge"))
@pytest.mark.parametrize("n", (4, 17, 97, 288, 1000, 19092))
def test_planner_lengths_pass_validation_and_the_clamp(n, byte_counts):
    for budget in (1e8, 3e8, 1e9, 1e10, 1e12):
        for max_levels in (1, 2, 3):
            plan = plan_checkpoint_lengths(n, budget_bytes=budget,
                                           max_levels=max_levels, **byte_counts)
            assert plan.lengths is not None
            assert checkpoint_lengths(plan.lengths) == plan.lengths
            _assert_clamp_leaves_lengths(n, plan.lengths)
            assert plan.levels == len(plan.lengths) <= max_levels
            assert plan.forward_passes == 1 + plan.levels
            assert checkpoint_memory(n, plan.lengths, **byte_counts).lengths == plan.lengths


def test_planner_is_monotone_in_budget():
    n = 19092
    budgets = np.geomspace(2.0e8, 1.0e11, 25)
    levels = [plan_checkpoint_lengths(n, budget_bytes=b, **BYTES).levels
              for b in budgets]
    assert all(a >= b for a, b in zip(levels, levels[1:])), levels
    assert levels[0] > levels[-1]


def test_planner_reports_the_best_peak_when_nothing_fits():
    n = 19092
    plan = plan_checkpoint_lengths(n, budget_bytes=1.0, **BYTES)
    assert plan.fits is False
    best = [plan_checkpoint_lengths(n, budget_bytes=1.0, max_levels=k, **BYTES)
            for k in (1, 2, 3)]
    assert plan.peak_bytes == min(p.peak_bytes for p in best)
    assert plan.peak_bytes > BYTES["static_bytes"]


def test_memory_model_counts_held_boundaries_and_the_live_record():
    """The outer held-boundary counts are 288/24 = 12 and ceil(97/24) = 5 for the (24, 6) and (24, 6, 2) records, respectively."""
    memory = checkpoint_memory(288, (24, 6), **BYTES)
    assert memory.held_boundaries == 12 + 4 and memory.live_steps == 6
    assert memory.peak_bytes == pytest.approx(2.0e8 + 1.45e6 * 16 + 3.85e6 * 6)
    memory = checkpoint_memory(97, (24, 6, 2), **BYTES)
    assert memory.held_boundaries == 5 + 4 + 3 and memory.live_steps == 2
    assert memory.forward_passes == 4
