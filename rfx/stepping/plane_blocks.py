"""The time loop of a run whose DFT planes start from zero, in one compiled program.

The program makes the planes' zeros itself, so that they are no second copy beside its results. On a GPU it also adds
the kept samples of large planes, ``BLOCK`` steps at a time, into one array per group of like planes that it updates
in place. ``ADDS_IN_PLACE = False`` turns that off; such planes are then updated at every step.

A run that something is differentiated, mapped or compiled through takes the plain loop.
"""
import jax
import jax.numpy as jnp
import numpy as np

from rfx.backend import backend_class
from rfx.core.jax_utils import _REGION, is_tracer
from rfx.measurement.accumulators import (
    BLOCK, _split_phase, add_block, block_weight, is_unstored, kept_samples, large_enough, stored, unstored_zeros)
from rfx.stepping.scan import recorded_scan

ADDS_IN_PLACE = True


def _adds_in_place(fields):
    names = [backend_class(d.platform).name for d in fields.devices()]
    return ADDS_IN_PLACE and len(names) == 1 and names[0] in ("gpu", "cuda", "rocm")


def like_planes(accumulators, metadata):
    """The large planes that start from unstored zeros, as lists of positions with one clock, frequency list and size."""
    groups: dict[tuple, list[int]] = {}
    for i, (acc, whole) in enumerate(zip(accumulators, metadata)):
        meta, phase = _split_phase(whole)
        window = meta[6] if len(meta) > 5 else 'rect'
        if (phase is None and all(map(is_unstored, acc)) and acc[1].dtype.kind == "c"
                and large_enough(acc[0].shape, window) and not is_tracer(meta[3])):
            freqs = np.asarray(meta[3])
            groups.setdefault((str(meta[0]), str(freqs.dtype), freqs.tobytes(), acc[0].shape), []).append(i)
    return list(groups.values())


def _add_group(stack, planes, group, weight):
    kept = jnp.stack([planes[i][1] for i in group])
    return jax.lax.fori_loop(0, len(group), lambda p, s: s.at[p].set(add_block(s[p], kept[p], weight)), stack)


@jax.jit
def _whole_sum(stack, position, samples, weight):
    paired = add_block(jax.lax.dynamic_index_in_dim(stack, position, keepdims=False), samples, weight)
    return jax.lax.complex(*paired.real)


def _finished(planes, stacks, groups, metadata, dt, first, count):
    """The planes with the sums read one at a time, each group's array given back before the next is read."""
    planes = list(planes)
    for group in groups:
        stack = stacks.pop(0)
        weight = block_weight(metadata[group[0]], dt, first, stack.dtype, count)
        for p, i in enumerate(group):
            total = jax.block_until_ready(_whole_sum(stack, p, planes[i][1], weight))
            planes[i] = total, unstored_zeros(total.shape, total.dtype)
        del stack
    return tuple(planes)


def plane_scan(step, carry, xs, metadata, dt, reads=()):
    """``recorded_scan(step, carry, xs)`` with the planes' zeros made in the loop; ``reads`` are arrays the step reads."""
    leaves, tree = jax.tree_util.tree_flatten(carry)
    left = [i for i, a in enumerate(leaves) if is_unstored(a)]
    if not left:
        return recorded_scan(step, carry, xs)
    if (_REGION.get() is not None or jax.config.jax_disable_jit
            or any(map(is_tracer, jax.tree_util.tree_leaves((leaves, xs, reads))))):
        return recorded_scan(step, stored(carry), xs)

    given_carry = carry
    steps = jax.tree_util.tree_leaves(xs)[0].shape[0]
    end = steps // BLOCK * BLOCK
    fields = carry["fdtd"].ex
    groups = (like_planes(carry["dft_planes"], metadata)
              if end and _adds_in_place(fields) and fields.dtype.kind == "f" and int(carry["fdtd"].step) == 0 else [])
    if groups:
        planes = list(carry["dft_planes"])
        sums = [(len(g), 2, *planes[g[0]][0].shape) for g in groups]
        kinds = [planes[g[0]][0].dtype for g in groups]
        for i in (i for g in groups for i in g):
            planes[i] = jnp.zeros((0,), planes[i][0].dtype), kept_samples(planes[i][0])
        carry = {**carry, "dft_planes": tuple(planes)}
        leaves, tree = jax.tree_util.tree_flatten(carry)
        left = [i for i, a in enumerate(leaves) if is_unstored(a)]
    shapes = {i: (leaves[i].shape, leaves[i].dtype) for i in left}
    given = [None if i in shapes else a for i, a in enumerate(leaves)]

    def loop(given, xs):
        start = tree.unflatten([jnp.zeros(*shapes[i]) if i in shapes else a for i, a in enumerate(given)])
        if not groups:
            return recorded_scan(step, start, xs)

        def block(state, rows):
            c, stacks = state
            first = c["fdtd"].step
            c, out = jax.lax.scan(step, c, rows)
            return (c, [_add_group(s, c["dft_planes"], g, block_weight(metadata[g[0]], dt, first, s.dtype))
                        for s, g in zip(stacks, groups)]), out

        rows = jax.tree_util.tree_map(lambda a: a[:end].reshape(end // BLOCK, BLOCK, *a.shape[1:]), xs)
        stacks = [jnp.zeros(*each) for each in zip(sums, kinds)]
        (last, stacks), out = recorded_scan(block, (start, stacks), rows)
        out = jax.tree_util.tree_map(lambda a: a.reshape(end, *a.shape[2:]), out)
        if end < steps:
            last, rest = recorded_scan(step, last, jax.tree_util.tree_map(lambda a: a[end:], xs))
            out = jax.tree_util.tree_map(lambda a, b: jnp.concatenate((a, b)), out, rest)
        return (last, stacks), out

    closed, shape = jax.make_jaxpr(loop, return_shape=True)(given, xs)
    if any(map(is_tracer, closed.consts)):
        return recorded_scan(step, stored(given_carry), xs)
    out = jax.jit(lambda consts, args: jax.core.eval_jaxpr(closed.jaxpr, consts, *args))(
        closed.consts, jax.tree_util.tree_leaves((given, xs)))
    final, outputs = jax.tree_util.tree_structure(shape).unflatten(out)
    if groups:
        del out
        final, stacks = final
        final = {**final, "dft_planes": _finished(final["dft_planes"], stacks, groups, metadata, dt, end, steps - end)}
    return final, outputs
