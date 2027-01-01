"""The serial streams of a smoothed sample's support.

The merge stream turns the painted pieces of a line into runs of one medium;
the own-run stream turns the own group's intervals into runs over the
support; the cell stream adds up the cells of the support across the line.
``rfx.geometry.outside_content`` and ``rfx.geometry._smoothing_cells`` call
them while they build the smoothed permittivity, which is part of the realized
model; the streams are loops, so they live in the model layer.
"""

import jax
import numpy as np




def _merge_step(xp, carry, piece):
    """One piece of the merge stream: start a run, extend it or close it.

    Empty sort slots cannot split a run. Returns the new carry and the
    run (lo, hi, eps) this piece emits.
    """
    start, end, value, code = carry
    low, high, piece_value, piece_code = piece
    positive = high > low
    change = positive & (end > start) & (piece_code != code)
    emitted = (start, xp.where(change, end, start), value)
    new = positive & ((end == start) | change)
    start = xp.where(new, low, start)
    value = xp.where(new, piece_value, value)
    code = xp.where(new, piece_code, code)
    end = xp.where(positive, high, end)
    return (start, end, value, code), emitted


def _merge_stream(xp, low, high, values, codes, scan=None):
    """Stream through the painted pieces; stacked (lo, hi, eps) runs.

    One run per piece, then the run still open after the last piece.
    ``scan`` picks the driver; by default ``jax.numpy`` scans and NumPy loops.
    """
    if scan is None:
        scan = xp is not np
    first = (low[0], low[0], values[0], codes[0])
    if not scan:
        carry, emitted = first, []
        for piece in zip(low, high, values, codes):
            carry, run = _merge_step(xp, carry, piece)
            emitted.append(run)
        start, end, value, _ = carry
        emitted.append((start, end, value))
        return tuple(xp.stack(column) for column in zip(*emitted))
    carry, emitted = jax.lax.scan(lambda c, piece: _merge_step(xp, c, piece), first,
                                  (low, high, values, codes))
    start, end, value, _ = carry
    return tuple(xp.concatenate([column, last[None]])
                 for column, last in zip(emitted, (start, end, value)))


def _own_stream(xp, lo, hi, flat, end, shape, scan=None, start=None):
    """Stream through the own intervals in lo order: (thin, inside, gaps).

    The support is [start, end], or [-end, end] without a ``start``.
    ``inside`` is the summed length of the runs inside the support.
    ``scan`` picks the driver; by default ``jax.numpy`` scans and NumPy loops.
    """
    if scan is None:
        scan = xp is not np
    support = (-end if start is None else start, end)
    carry = (xp.zeros(shape, dtype=bool), xp.zeros(shape, dtype=lo.dtype),
             xp.broadcast_to(support[0], shape), lo[0], hi[0], flat[0])
    pieces = (lo[1:], hi[1:], flat[1:])
    if not scan:
        gaps = []
        for piece in zip(*pieces):
            carry, gap = _own_step(xp, carry, piece, support)
            gaps.append(gap)
    else:
        carry, (starts, ends) = jax.lax.scan(lambda c, piece: _own_step(xp, c, piece, support),
                                             carry, pieces)
        gaps = [(starts[i], ends[i]) for i in range(starts.shape[0])]
    carry, gap = _own_close(xp, carry, True, support)
    thin, inside, previous = carry[:3]
    gaps.append(gap)
    gaps.append((xp.maximum(previous, support[0]), xp.broadcast_to(end, shape)))
    return thin, inside, gaps


def _own_close(xp, carry, new, support):
    """Where ``new``, close the open run: mark it thin if it is planar with
    both ends inside the support, add its length inside the support and
    emit the gap before it."""
    thin, inside, previous, start, end, planar = carry
    first, last = support
    thin = thin | (new & planar & (start > first) & (end < last))
    held = xp.maximum(xp.minimum(end, last) - xp.maximum(start, first), 0)
    inside = inside + xp.where(new, held, 0)
    gap = (xp.maximum(previous, first), xp.where(new, xp.minimum(start, last), first))
    previous = xp.where(new, end, previous)
    return (thin, inside, previous, start, end, planar), gap


def _own_step(xp, carry, piece, support):
    """One own interval, in lo order: it opens a new run where it starts
    past the open run's end (closing that run), else it extends the run."""
    lo, hi, flat = piece
    new = lo > carry[4]
    (thin, inside, previous, start, end, planar), gap = _own_close(xp, carry, new, support)
    start = xp.where(new, lo, start)
    planar = xp.where(new, flat, planar & flat)
    end = xp.where(new, hi, xp.maximum(end, hi))
    return (thin, inside, previous, start, end, planar), gap



def _cell_stream(xp, step, carry, cells, scan=None, *, blocked=False, filled=None):
    """Add up the cells of a support: ``carry = step(carry, cell)`` over an integer array of cell indices.

    ``scan`` picks the driver; by default ``jax.numpy`` scans, keeping one cell's work at a time for the
    reverse pass, and NumPy loops. A bounded sample block already checkpoints
    its entire volume calculation, so it can retain the steps within one block. ``filled`` holds the last index of
    each axis that a sample uses: a cell beyond it is padding, with neither a volume nor a derivative.
    """
    if scan is None:
        scan = xp is not np
    if not scan:
        for cell in cells:
            carry = step(carry, cell)
        return carry
    if filled is not None:
        whole = step

        def step(carry, cell):
            return jax.lax.cond(jax.numpy.all(cell <= filled), whole, lambda carry, _: carry, carry, cell)
    body = step if blocked else jax.checkpoint(step, prevent_cse=False)
    return jax.lax.scan(lambda c, cell: (body(c, cell), None), carry, jax.numpy.asarray(cells))[0]


def _edge_stream(step, edges, count):
    """Paint each medium in order on the three Yee components."""
    def paint(carry, index):
        axis = index % 3
        value = step(index // 3, axis, carry[axis])
        return jax.lax.dynamic_update_index_in_dim(carry, value, axis, 0), None

    return tuple(jax.lax.scan(paint, jax.numpy.stack(edges), jax.numpy.arange(3 * count))[0])


def _largest(counts):
    if counts is None:
        return None
    return jax.numpy.max(jax.numpy.stack(counts)) if counts else jax.numpy.asarray(0)


def _checked_stream(step, edges, count):
    """Return the actual cut count alongside the edges, keeping the host check outside every loop."""
    def paint(carry, index):
        axis = index % 3
        maxima: list = []
        value = step(index // 3, axis, carry[axis], maxima)
        return jax.lax.dynamic_update_index_in_dim(carry, value, axis, 0), _largest(maxima)

    result, counts = jax.lax.scan(paint, jax.numpy.stack(edges), jax.numpy.arange(3 * count))
    return tuple(result), jax.numpy.max(counts)
