"""Bounded late-frame recording over the uniform runner's existing scans."""

import jax
import jax.numpy as jnp

from rfx.snapshots import plan_snapshot_pieces
from rfx.stepping.scan import recorded_scan, step_scan


def _write_frames(buffers, fields, row, write):
    """Update one row without passing the history through a conditional."""
    result = []
    for buffer, field in zip(buffers, fields):
        old = jax.lax.dynamic_index_in_dim(buffer, row, 0, keepdims=False)
        value = jnp.where(write, field, old)
        result.append(jax.lax.dynamic_update_index_in_dim(buffer, value, row, 0))
    return result


def window_recorder(body, take, spec):
    """Keep late frames without changing the interval's scan decomposition."""
    m, start = int(spec.interval), int(spec.start_step)

    def record(carry, xs, lo):
        n = int(jax.tree_util.tree_leaves(xs)[0].shape[0])
        first = max(lo // m, start // m)
        count = max(0, (lo + n) // m - first)
        shapes = jax.eval_shape(take, carry['fdtd'])
        frames = [jnp.zeros((count,) + s.shape, s.dtype) for s in shapes]

        def write(buffers, state, done):
            if not count:
                return buffers

            row = jnp.clip(done // m - first - 1, 0, count - 1)
            return _write_frames(buffers, take(state), row,
                                 (done > start) & (done % m == 0))

        def step(acc, row):
            state, buffers = acc
            state, output = body(state, row)
            buffers = write(buffers, state['fdtd'], row[0] + 1)
            return (state, buffers), output[0]

        def block(acc, rows):
            state, buffers = acc
            state, output = step_scan(body, state, rows)
            buffers = write(buffers, state['fdtd'], rows[0][-1] + 1)
            return (state, buffers), output[0]

        def plain(acc, row):
            state, buffers = acc
            state, output = body(state, row)
            return (state, buffers), output[0]

        if m == 1:
            (carry, frames), probes = recorded_scan(step, (carry, frames), xs)
            return carry, (probes, frames)
        probes = []
        for piece in plan_snapshot_pieces(n, lo, m):
            a, b = piece.start, piece.start + piece.length
            rows = jax.tree_util.tree_map(lambda x: x[a:b], xs)
            if piece.kind == 'blocks':
                nb = piece.length // m
                rows = jax.tree_util.tree_map(
                    lambda x: x.reshape(nb, m, *x.shape[1:]), rows)
                (carry, frames), p = recorded_scan(block, (carry, frames), rows)
                p = p.reshape(nb * m, *p.shape[2:])
            elif piece.kind == 'rec':
                (carry, frames), p = recorded_scan(step, (carry, frames), rows)
            else:
                (carry, frames), p = recorded_scan(plain, (carry, frames), rows)
                if piece.frame_rows:
                    frames = write(frames, carry['fdtd'], lo + b)
            probes.append(p)
        if not probes:
            (carry, frames), p = recorded_scan(plain, (carry, frames), xs)
            probes.append(p)
        return carry, (jnp.concatenate(probes, axis=0), frames)

    return record


def bounded_snapshot_scan(body, carry, xs, spec):
    """One graded scan with only the requested frames in its carry."""
    from rfx.snapshots import snapshot_extractor
    take = snapshot_extractor(spec)
    m, start = int(spec.interval), int(spec.start_step)
    n = int(xs[0].shape[0])
    count = n // m - start // m
    shapes = jax.eval_shape(take, carry['fdtd'])
    frames = tuple(jnp.zeros((count,) + s.shape, s.dtype) for s in shapes)

    def step(acc, row):
        state, buffers = acc
        state, probes = body(state, row)
        done = row[0] + 1
        if count:
            index = jnp.clip(done // m - start // m - 1, 0, count - 1)
            buffers = tuple(_write_frames(buffers, take(state['fdtd']), index,
                                          (done > start) & (done % m == 0)))
        return (state, buffers), probes

    (final, frames), probes = recorded_scan(step, (carry, frames), xs)
    return final, probes, dict(zip(spec.components, frames))
