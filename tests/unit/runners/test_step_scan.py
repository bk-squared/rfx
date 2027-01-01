"""``step_scan`` forms what no step changes once, before the loop, on every JAX version from 0.12.2 (#3654).

The split is switched on here whatever JAX is installed, so the tests read the same code on each version.
"""
from collections import Counter
from functools import partial
import re

import jax
import jax.numpy as jnp
import numpy as np
import pytest

from jax.sharding import Mesh, PartitionSpec as P

from rfx.stepping.scan import step_scan
from rfx.stepping.segments import make_segment_scan
from tests._multi_device_scene import host_devices
from tests._x64_compat import enable_x64
from tests.unit.runners.test_distributed_packed_cotangent import scene

GRID = jnp.arange(24., dtype=jnp.float32).reshape(4, 6)
STEPS = 7


@pytest.fixture(autouse=True)
def split(monkeypatch):
    monkeypatch.setattr(jax, "__version_info__", max(jax.__version_info__, (0, 12, 2)))


def _step(design, checkpoint=False):
    def step(carry, i):
        coefficient = 1. / (1. + design * jnp.sin(GRID) ** 2)
        new = (carry * coefficient + 1e-3 * i).at[0].set(0.)
        new = jnp.where(GRID > 20., 0., new)
        new = new + jnp.concatenate([jnp.zeros((1, 6), jnp.float32), new[:-1]]) * .5
        return new, new[2, 3]
    return jax.checkpoint(step) if checkpoint else step


def _on_ranks(design, check_vma):
    """A step that runs under ``jax.shard_map``, as every step on several devices does.

    rfx's slab steps pass ``check_vma=False``; JAX then does not say which arrays differ between the devices.
    """
    mesh = Mesh(np.array(jax.devices()[:2]), ("x",))

    def rank_step(carry, i, grid):
        coefficient = 1. / (1. + design * jnp.sin(grid) ** 2)
        total = jax.lax.psum(jnp.sum(grid), "x")
        new = (carry * coefficient + 1e-3 * i / total).at[0].set(0.)
        return new, jax.lax.psum(jnp.sum(new[1:]), "x") / total

    ranked = jax.shard_map(rank_step, mesh=mesh, in_specs=(P("x"), P(), P("x")), out_specs=(P("x"), P()),
                           check_vma=check_vma)
    return lambda carry, i: ranked(carry, i, GRID)


def _record(scan, design, kind=False):
    step = _on_ranks(design, kind == "checked ranks") if "ranks" in str(kind) else _step(design, kind)
    carry, record = scan(step, GRID, jnp.arange(STEPS))
    return jnp.sum(carry ** 2) + jnp.sum(record ** 2)


@pytest.mark.parametrize("kind", (False, True, "ranks", "checked ranks"))
def test_values_and_gradient_equal_the_plain_loop(kind):
    for call in (lambda f: f, jax.jit):
        ours, plain = (call(jax.value_and_grad(lambda p: _record(scan, p, kind)))(jnp.float32(.7))
                       for scan in (step_scan, jax.lax.scan))
        np.testing.assert_allclose(ours, plain, rtol=2e-6)


@pytest.mark.parametrize("kind", (False, "ranks", "checked ranks"))
def test_the_gradient_keeps_one_grid_per_step(kind):
    _, pull = jax.vjp(lambda p: _record(step_scan, p, kind), jnp.float32(.7))
    kept = [leaf for leaf in jax.tree_util.tree_leaves(pull) if leaf.shape[:1] == (STEPS,)]
    assert sum(leaf.size // STEPS for leaf in kept) < 2 * GRID.size


def test_a_constant_result_of_a_call_adds_nothing_to_what_a_step_keeps():
    """The call also returns a drive that the design does not move; a zero tangent for it would store the drive."""
    def record(scan, design, constant):
        def step(carry, _):
            def update(field, drive, weight):
                moved = field * field * design + drive * weight, drive * drive * weight
                return (*moved, weight) if constant else moved

            field, drive, *rest = jax.jit(update)(*carry, jnp.cos(GRID))
            return (field, drive), rest

        (field, _), _ = scan(step, (GRID * .03, GRID * .02), None, length=STEPS)
        return jnp.sum(field ** 2)

    def kept(constant):
        _, pull = jax.vjp(lambda design: record(step_scan, design, constant), jnp.float32(.7))
        return sum(leaf.size for leaf in jax.tree_util.tree_leaves(pull) if leaf.shape[:1] == (STEPS,))

    assert kept(True) == kept(False)
    ours, plain = (jax.grad(partial(record, scan))(jnp.float32(.7), True) for scan in (step_scan, jax.lax.scan))
    np.testing.assert_allclose(ours, plain, rtol=2e-6)


@pytest.mark.parametrize("where", ("record", "state"))
def test_a_constant_result_leaves_a_state_that_the_design_does_not_move_without_a_derivative(where):
    """The state passes a function that has a reverse rule only, so a zero tangent for it would raise a TypeError."""
    @jax.custom_vjp
    def limited(drive):
        return jnp.tanh(drive)

    limited.defvjp(lambda drive: (jnp.tanh(drive), drive), lambda drive, rate: (rate / jnp.cosh(drive) ** 2,))

    def step(design, carry, _):
        field, drive, kept = carry
        weight = jnp.cos(GRID)
        drive = limited(drive)
        field = field * jnp.exp(-design * GRID) + drive * weight
        return (field, drive, weight if where == "state" else kept), weight if where == "record" else None

    def loss(scan, design):
        return jnp.sum(scan(partial(step, design), (GRID * .03, GRID * .02, GRID), None, length=STEPS)[0][0] ** 2)

    ours, plain = (jax.grad(partial(loss, scan))(jnp.float32(.7)) for scan in (step_scan, jax.lax.scan))
    np.testing.assert_allclose(ours, plain, rtol=2e-6)


@pytest.mark.parametrize("compiled", (False, True))
@pytest.mark.parametrize("moving", (False, True))
def test_a_debug_callback_runs_as_often_as_in_the_plain_loop(moving, compiled):
    """It reads a coefficient that no step changes, alone or beside the field."""
    seen = []

    def step(design, carry, _):
        def update(carry, coefficient):
            jax.debug.callback(lambda *_: seen.append(1), coefficient, *([carry] if moving else []))
            return carry * coefficient

        return (jax.jit(update) if compiled else update)(carry, jnp.exp(-design * GRID)), None

    def calls(scan, derivative):
        def loss(design):
            return jnp.sum(scan(partial(step, design), GRID, None, length=STEPS)[0] ** 2)

        seen.clear()
        jax.block_until_ready(derivative(loss)(jnp.float32(.1)))
        jax.effects_barrier()
        return len(seen)

    for derivative in (jax.grad, lambda loss: jax.grad(jax.grad(loss)), jax.jacfwd):
        assert calls(step_scan, derivative) == calls(jax.lax.scan, derivative) > 0


def test_a_run_without_a_derivative_compiles_the_plain_loop():
    """The compiler gets the operations and arguments of ``jax.lax.scan``, and no argument for an array nothing reads."""
    def record(scan, design, unread):
        def step(carry, i):
            unread[i] * design
            return _step(design)(carry, i)
        return scan(step, GRID, jnp.arange(STEPS))

    ours, plain = (jax.jit(lambda design, unread, scan=scan: record(scan, design, unread)).lower(
        jnp.float32(.7), jnp.ones(STEPS)).as_text() for scan in (step_scan, jax.lax.scan))
    for pattern in (r"= (?:stablehlo|func)\.\w+(?: @\w+)?", r"%arg\d+: (tensor<\w+>)"):
        assert Counter(re.findall(pattern, ours)) == Counter(re.findall(pattern, plain)) != Counter()


def test_a_run_in_pieces_has_the_same_derivative_bit_for_bit():
    """A resumed run may end in a piece of one step, which is no ``jax.lax.scan``."""
    def run(design, *lengths):
        closed, shape = jax.make_jaxpr(_step(design), return_shape=True)(GRID, jnp.int32(0))
        rows = jax.eval_shape(lambda out: out[None], shape[1])
        advance = make_segment_scan(closed.jaxpr, jax.tree_util.tree_structure(shape), rows)
        carry, records = GRID, []
        for steps in jnp.split(jnp.arange(STEPS), np.cumsum(lengths)[:-1]):
            carry, record = advance(closed.consts, carry, steps, checkpoint=False)
            records.append(record)
        return carry, jnp.concatenate(records)

    whole, pieces, last_step = (jax.jvp(lambda p: run(p, *lengths), (jnp.float32(.7),), (jnp.float32(1.),))
                                for lengths in ((STEPS,), (3, STEPS - 3), (STEPS - 1, 1)))
    for reference, *others in zip(*map(jax.tree_util.tree_leaves, (whole, pieces, last_step)), strict=True):
        for other in others:
            np.testing.assert_array_equal(other, reference)


def test_a_step_that_holds_only_constants_and_an_empty_loop():
    carry, record = step_scan(lambda c, _: (c, GRID * 2.), GRID, None, length=3)
    np.testing.assert_array_equal(record, jnp.broadcast_to(GRID * 2., (3, 4, 6)))
    np.testing.assert_array_equal(carry, GRID)
    carry, record = step_scan(_step(.7), GRID, jnp.arange(0))
    np.testing.assert_array_equal(carry, GRID)
    assert record.shape == (0,)


def test_one_body_serves_two_designs():
    body = _step(.7)
    first = step_scan(body, GRID, jnp.arange(STEPS))[1]
    second = step_scan(body, GRID * 2., jnp.arange(STEPS))[1]
    np.testing.assert_allclose(second, jax.lax.scan(body, GRID * 2., jnp.arange(STEPS))[1], rtol=2e-6)
    assert not np.array_equal(first, second)


def test_a_change_of_precision_forms_the_step_again():
    def step(carry, _):
        return carry, (jnp.asarray(16777217.) - jnp.asarray(16777216.) + carry).astype(jnp.float32)

    start, rows = jnp.float32(0.), jnp.arange(3, dtype=jnp.int32)
    np.testing.assert_array_equal(step_scan(step, start, rows)[1], 0.)
    with enable_x64():
        np.testing.assert_array_equal(step_scan(step, start, rows)[1], 1.)


def test_weakly_typed_numbers_keep_their_type():
    halves = jnp.full((3,), .5)
    for start, scale in ((jnp.float16(0), 1.), (jnp.asarray(0.), jnp.float16(1))):
        ours, plain = (scan(lambda c, x: (c * scale + x, x), start, halves) for scan in (step_scan, jax.lax.scan))
        for a, b in zip(ours, plain, strict=True):
            assert a.dtype == b.dtype
            np.testing.assert_array_equal(a, b)


@pytest.mark.distributed
@pytest.mark.parametrize("graded", (False, True), ids=("uniform", "graded"))
def test_the_gradient_of_a_run_on_two_devices_is_the_one_on_one(graded):
    devices = host_devices(2)

    def objective(eps_r, **where):
        record = scene(eps_r, 1., graded, .01).forward(
            n_steps=40, checkpoint=False, skip_preflight=True, **where).time_series
        return jnp.sum(jnp.asarray(record) ** 2)

    one = jax.grad(objective)(jnp.float32(2.))
    two = jax.grad(partial(objective, distributed=True, devices=devices))(jnp.float32(2.))
    assert one != 0
    np.testing.assert_allclose(two, one, rtol=1e-5)


def test_without_compilation_the_step_reads_arrays():
    """Under ``jax.disable_jit`` a step can be read, and stopped in, one step at a time."""
    seen = []

    def step(carry, i):
        seen.append(float(carry[2, 3]))
        return _step(.7)(carry, i)

    with jax.disable_jit():
        carry, record = step_scan(step, GRID, jnp.arange(STEPS))
        plain, _ = jax.lax.scan(_step(.7), GRID, jnp.arange(STEPS))
    assert seen == [float(GRID[2, 3]), *map(float, record[:-1])]
    np.testing.assert_array_equal(carry, plain)
