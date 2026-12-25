"""Every-leaf JVP continuation, durable restart, warmup, and transform contracts."""

import dataclasses

import jax
import jax.numpy as jnp
import numpy as np
import pytest

import rfx.resumable as rs

from . import observers
from .fixtures import TOTAL_STEPS, parameterized_model, zeros_tangent


def _initial_jvp(prepared, parameters, direction):
    return jax.jvp(lambda p: rs.initialize(prepared, p), (parameters,), (direction,))


def _jvp_chain(prepared, parameters, direction, lengths, *, directory=None, boundaries=None):
    continuation, tangent = _initial_jvp(prepared, parameters, direction)
    chunks, chunk_tangents = [], []
    for length in lengths:
        (continuation, chunk), (tangent, chunk_dot) = jax.jvp(
            lambda p, c: rs.advance(prepared, p, c, length),
            (parameters, continuation), (direction, tangent))
        chunks.append(chunk)
        chunk_tangents.append(chunk_dot)
        if directory is not None:
            rs.save_segment(directory, prepared, continuation, chunk, parameters=parameters,
                            continuation_tangent=tangent, parameter_tangent=direction, chunk_tangent=chunk_dot)
            loaded = rs.load_segment(directory, prepared, parameters=parameters, parameter_tangent=direction)
            continuation, tangent = loaded.continuation, loaded.continuation_tangent
        if boundaries is not None:
            boundaries.append((continuation, tangent, tuple(chunks), tuple(chunk_tangents)))
    return continuation, tangent, tuple(chunks), tuple(chunk_tangents)


@pytest.mark.slow
@pytest.mark.parametrize("lengths", [(3, 8, 7, 19), (11, 7, 19), (17, 7, 13), (7, 11, 19)])
def test_global_warmup_cut_before_at_after_and_crossing(tmp_path, lengths):
    warmup = 11
    sim, parameters, direction, request = parameterized_model(True, streaming=True)
    prepared = rs.prepare(sim, total_steps=TOTAL_STEPS, parameters=parameters, **request, checkpoint=False, n_warmup=warmup)
    before, before_dot = _initial_jvp(prepared, parameters, direction)
    (_, _), (live, _) = jax.jvp(lambda p, c: rs.advance(prepared, p, c, 3), (parameters, before), (direction, before_dot))
    assert any(np.any(np.asarray(a) != 0) for a in jax.tree_util.tree_leaves(live.carry) if np.asarray(a).dtype != jax.dtypes.float0)
    result = _jvp_chain(prepared, parameters, direction, lengths, directory=tmp_path)
    for primal, dot in zip(result[2], result[3], strict=True):
        width = max(0, min(primal.end, warmup) - primal.start)
        if width:
            for array in jax.tree_util.tree_leaves((dot.records, dot.outputs)):
                if np.asarray(array).dtype != jax.dtypes.float0:
                    np.testing.assert_array_equal(np.asarray(array)[:width], 0)


def _uniform_cpml_peak_sums(prepared, parameters, steps, direction=None):
    """Replay one prepared scan, retaining only continuous per-step family peaks.

    Tangent histories start from the fixed initial carry, matching directional().
    """
    consts, initial, xs = prepared.bind_operands(parameters)
    xs = jax.tree_util.tree_map(lambda a: a[:steps], xs)

    def step(constants, carry, x):
        leaves = jax.core.eval_jaxpr(prepared.step_jaxpr, constants,
                                    *jax.tree_util.tree_leaves((carry, x)))
        return jax.tree_util.tree_unflatten(prepared.step_output_tree, leaves)[0]

    if direction is None:
        def body(carry, x):
            carry = step(consts, carry, x)
            return carry, observers.family_peaks(carry)

        final, peaks = jax.lax.scan(body, initial, xs)
    else:
        def step_inputs(p):
            constants, _, inputs = prepared.bind_operands(p)
            return constants, jax.tree_util.tree_map(lambda a: a[:steps], inputs)

        (_, _), (consts_dot, xs_dot) = jax.jvp(step_inputs, (parameters,), (direction,))

        def body(pair, inputs):
            carry, dot = pair
            x, x_dot = inputs
            carry, dot = jax.jvp(step, (consts, carry, x), (consts_dot, dot, x_dot))
            return (carry, dot), observers.family_peaks(dot)

        (_, final), peaks = jax.lax.scan(body, (initial, zeros_tangent(initial)), (xs, xs_dot))
    return observers.family_running_peak_sums(final, peaks)


@pytest.mark.slow
@pytest.mark.parametrize("graded,streaming", [(False, False), (False, True), (True, True)])
def test_outer_jit_vmap_and_multiple_jvp_directions(graded, streaming):
    sim, parameters, direction, request = parameterized_model(graded, streaming=streaming)
    if not streaming:
        grid = sim._build_realized_grid()
        lo = grid.position_to_index((12e-3, 10e-3, 8e-3))
        hi = grid.position_to_index((14e-3, 12e-3, 10e-3))
        cells = tuple(slice(start, stop + 1) for start, stop in zip(lo, hi))
        direction = {**direction, "eps_override": jnp.zeros_like(direction["eps_override"]).at[cells].set(0.125)}
    steps = 13
    prepared = rs.prepare(sim, total_steps=steps, parameters=parameters, **request, checkpoint=False)
    initial = rs.initialize(prepared, parameters)
    uniform_cpml = not graded and streaming
    running_sums = _uniform_cpml_peak_sums(prepared, parameters, steps) if uniform_cpml else None
    plain, chunk = rs.advance(prepared, parameters, initial, steps)
    compiled, compiled_chunk = jax.jit(lambda p, c: rs.advance(prepared, p, c, steps))(parameters, initial)
    observers.compare_cross_trace_continuation(plain, compiled, running_peak_sums=running_sums)
    observers.compare_every_leaf(chunk, compiled_chunk)
    batched_parameters = jax.tree_util.tree_map(lambda p: jnp.stack((p, p)), parameters)
    batched, batch_chunks = jax.vmap(lambda p: rs.advance(prepared, p, initial, steps))(batched_parameters)
    observers.compare_cross_trace_continuation(plain, jax.tree_util.tree_map(lambda a: a[0], batched),
                                                 running_peak_sums=running_sums)
    observers.compare_every_leaf(chunk, jax.tree_util.tree_map(lambda a: a[1], batch_chunks))
    directions = jax.tree_util.tree_map(lambda p: jnp.stack((p, 2 * p, -p)), direction)

    def directional(d):
        zero = zeros_tangent(initial)
        return jax.jvp(lambda p, c: rs.advance(prepared, p, c, steps), (parameters, initial), (d, zero))[1]

    mapped = jax.vmap(directional)(directions)
    for index in range(3):
        repeated = directional(jax.tree_util.tree_map(lambda a: a[index], directions))
        mapped_cont, mapped_chunk = jax.tree_util.tree_map(lambda a: a[index], mapped)
        tangent_sums = (_uniform_cpml_peak_sums(
            prepared, parameters, steps, jax.tree_util.tree_map(lambda a: a[index], directions))
                        if uniform_cpml else None)
        observers.compare_cross_trace_continuation(repeated[0], mapped_cont, running_peak_sums=tangent_sums)
        observers.compare_every_leaf(repeated[1], mapped_chunk)


def test_changed_direction_and_float0_status(tmp_path):
    sim, parameters, direction, request = parameterized_model()
    prepared = rs.prepare(sim, total_steps=TOTAL_STEPS, parameters=parameters, **request, checkpoint=False)
    result = _jvp_chain(prepared, parameters, direction, (11,), directory=tmp_path)
    changed = jax.tree_util.tree_map(lambda a: -a, direction)
    with pytest.raises(rs.TangentDirectionMismatchError):
        rs.load_segment(tmp_path, prepared, parameters=parameters, parameter_tangent=changed)
    loaded = rs.load_segment(tmp_path, prepared, parameters=parameters, parameter_tangent=direction)
    assert loaded.continuation_tangent.carry["fdtd"].step.dtype == jax.dtypes.float0
    observers.bits(result[1].carry, loaded.continuation_tangent.carry)


def test_actual_fresh_reverse_mode_across_disk_is_refused(tmp_path):
    sim, parameters, direction, request = parameterized_model()
    prepared = rs.prepare(sim, total_steps=TOTAL_STEPS, parameters=parameters, **request, checkpoint=False)
    _jvp_chain(prepared, parameters, direction, (11,), directory=tmp_path)
    loaded = rs.load_segment(tmp_path, prepared, parameters=parameters, parameter_tangent=direction)

    def loss(carry):
        next_continuation, _ = rs.advance(prepared, parameters, dataclasses.replace(loaded.continuation, carry=carry), 5)
        return jnp.sum(next_continuation.carry["fdtd"].ez)

    with pytest.raises(rs.UnsupportedPersistedVJPError):
        _, pullback = jax.vjp(loss, loaded.continuation.carry)
        pullback(jnp.float32(1))


@pytest.mark.slow
def test_padded_uniform_jvp_preserves_padded_tangent_layout(tmp_path):
    from rfx.stepping.vector_pad import force_pad
    sim, parameters, direction, request = parameterized_model(streaming=True)
    with force_pad("aligned"):
        prepared = rs.prepare(sim, total_steps=TOTAL_STEPS, parameters=parameters, **request, checkpoint=False)
        assert prepared.pad is not None
        result = _jvp_chain(prepared, parameters, direction, (1, 17, 19), directory=tmp_path)
        assert tuple(result[1].carry["fdtd"].ex.shape) == tuple(prepared.pad.padded)


@pytest.mark.slow
def test_reverse_checkpoint_rematerialization_keeps_forward_jvp():
    sim, parameters, direction, request = parameterized_model()
    prepared = rs.prepare(sim, total_steps=TOTAL_STEPS, parameters=parameters, **request, checkpoint=True)
    initial, tangent = _initial_jvp(prepared, parameters, direction)
    ordinary = jax.jvp(lambda p, c: rs.advance(prepared, p, c, 7), (parameters, initial), (direction, tangent))
    rematerialized = jax.jvp(jax.checkpoint(lambda p, c: rs.advance(prepared, p, c, 7)), (parameters, initial), (direction, tangent))
    observers.compare_every_leaf(ordinary, rematerialized)


@pytest.mark.slow
def test_finalize_refuses_reverse_mode_and_supports_jvp(tmp_path):
    sim, parameters, direction, request = parameterized_model()
    prepared = rs.prepare(sim, total_steps=TOTAL_STEPS, parameters=parameters, **request, checkpoint=False)
    _jvp_chain(prepared, parameters, direction, (TOTAL_STEPS,), directory=tmp_path)
    loaded = rs.load_segment(tmp_path, prepared, parameters=parameters, parameter_tangent=direction)

    def finish(c, chunks):
        final = rs.finalize(prepared, c, chunks)
        return final.final_fields.ez, final.result.time_series

    jax.jvp(finish, (loaded.continuation, loaded.chunks),
            (loaded.continuation_tangent, loaded.chunk_tangents))
    with pytest.raises(rs.UnsupportedPersistedVJPError):
        values, pullback = jax.vjp(finish, loaded.continuation, loaded.chunks)
        pullback(jax.tree_util.tree_map(jnp.ones_like, values))


@pytest.mark.slow
def test_save_refuses_inconsistent_continuation_parameter_tangent(tmp_path):
    sim, parameters, direction, request = parameterized_model()
    prepared = rs.prepare(sim, total_steps=TOTAL_STEPS, parameters=parameters, **request, checkpoint=False)
    c, cd, chunks, dots = _jvp_chain(prepared, parameters, direction, (5,))
    changed = dataclasses.replace(cd, parameters=jax.tree_util.tree_map(lambda a: -a, direction))
    with pytest.raises(rs.TangentDirectionMismatchError):
        rs.save_segment(tmp_path, prepared, c, chunks[0], parameters=parameters,
                        continuation_tangent=changed, parameter_tangent=direction, chunk_tangent=dots[0])


@pytest.mark.slow
def test_cross_trace_kahan_sign_and_residual_rounding_bar():
    from rfx.resumable.types import Continuation
    total = np.asarray([1.0], dtype=np.float32)
    comp = np.asarray([0.0], dtype=np.float32)
    ulp = np.spacing(np.float32(1.0))
    reference = Continuation({"dft_planes": ((total, comp),)}, {}, 0, True, "synthetic")
    shifted_total = total + ulp
    shifted_comp = comp + ulp
    np.testing.assert_array_equal(total.astype(np.float64) - comp, shifted_total.astype(np.float64) - shifted_comp)
    shifted = dataclasses.replace(reference, carry={"dft_planes": ((shifted_total, shifted_comp),)})
    observers.compare_cross_trace_continuation(reference, shifted)


@pytest.mark.slow
@pytest.mark.parametrize("graded,streaming", [(False, False), (False, True), (True, True)])
def test_jitted_multi_segment_chain_matches_eager_intervals(graded, streaming):
    sim, parameters, direction, request = parameterized_model(graded, streaming=streaming)
    prepared = rs.prepare(sim, total_steps=TOTAL_STEPS, parameters=parameters, **request, checkpoint=False)

    def segment_chain(p):
        continuation = rs.initialize(prepared, p)
        chunks = []
        for length in (5, 11, 21):
            continuation, chunk = rs.advance(prepared, p, continuation, length)
            chunks.append(chunk)
        return continuation, tuple(chunks)

    plain, plain_chunks = segment_chain(parameters)
    compiled, chunks = jax.jit(segment_chain)(parameters)
    sums = _uniform_cpml_peak_sums(prepared, parameters, TOTAL_STEPS) if not graded and streaming else None
    observers.compare_cross_trace_continuation(plain, compiled, running_peak_sums=sums)
    observers.compare_every_leaf(plain_chunks, chunks)
    initial, dot = _initial_jvp(prepared, parameters, direction)
    plain = jax.jvp(lambda p, c: rs.advance(prepared, p, c, 7), (parameters, initial), (direction, dot))
    remat = jax.jvp(jax.remat(lambda p, c: rs.advance(prepared, p, c, 7)), (parameters, initial), (direction, dot))
    observers.compare_cross_trace_continuation(plain[0][0], remat[0][0])
    observers.compare_cross_trace_continuation(plain[1][0], remat[1][0])
    observers.compare_every_leaf(plain[0][1], remat[0][1])
    observers.compare_every_leaf(plain[1][1], remat[1][1])


@pytest.mark.parametrize("steps", [18, 1], ids=["long", "singleton"])
def test_in_memory_advance_refuses_grad(steps):
    sim, parameters, _, request = parameterized_model()
    prepared = rs.prepare(sim, total_steps=TOTAL_STEPS, parameters=parameters, **request, checkpoint=False)
    initial = rs.initialize(prepared, parameters)

    def loss(ez):
        fields = initial.carry["fdtd"]._replace(ez=ez)
        state = dataclasses.replace(initial, carry={**initial.carry, "fdtd": fields})
        advanced, _ = rs.advance(prepared, parameters, state, steps)
        return jnp.sum(advanced.carry["fdtd"].ez)

    with pytest.raises(rs.UnsupportedPersistedVJPError, match="Reverse mode.*resumable segments"):
        jax.grad(loss)(initial.carry["fdtd"].ez)
