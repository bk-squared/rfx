"""The instantaneous Kerr law on the edges of the Yee grid.

A Kerr medium stores ``D = eps0 (eps_r + chi3 |E|^2) E``. The components of E lie on different edges, so ``|E|^2`` is
formed in the cell, where chi3 is given: for each component the mean square of its four edges in the cell. An edge
takes the mean of ``chi3 |E|^2`` over its four cells, as it takes the mean of their permittivity. The two means are
each other's transpose, so this D is the derivative of one energy, ``eps0 chi3 |E|^4 / 4`` summed over the cells, and
the leapfrog step keeps the energy of a box without loss. With ``|E|^2`` averaged from the neighbours edge by edge
there is no such energy, and a strong field grows.

The step's equation on an edge is ``d E + <chi3 |E|^2> E = d y``. ``d = dt / (eps0 Cb)`` holds all that the edge's
linear update divides by: the mean permittivity of its cells, half a step of conductivity, a port's or a folded
element's conductance, a sheet, the share of its poles. ``y`` is the field that the linear update would give, plus the
nonlinear displacement of the last step over ``d``. That displacement, the part of ``y`` above E, is the state that a
step hands to the next.

The cells couple the edges. A pass takes ``|E|^2`` of the cells from the last pass and solves each edge's own cubic
exactly in the edge's own field, which makes a quarter of its component's part. For a negative chi3 the passes come up
to the field from below, so an edge has a solution in every pass if the step has one. They come up slowly near the
largest field that the law has, so the edges of such cells take more passes, and three times the limit of the last
three is taken as that of a geometric series. For a positive chi3 the first pass lets the field around the edge grow
in the same proportion instead, which is exact for a field that is even over two cells.

On an edge that conformal metal cuts, the stored E is the mean over the whole edge and the field in the free part
is ``E / w``, with ``w`` the free share that the linear update divides the permittivity by. The law holds for the
field in the free part: ``|E|^2`` is formed from ``E / w``, and the edge's share is divided by ``w`` as the
permittivity is.
"""

from __future__ import annotations

import jax
import jax.numpy as jnp
import numpy as np


PASSES = 2
FALLING_ROUNDS = 4


def _index_strength(drive):
    """Solve ``u (1 + u)^2 = drive`` for ``u = chi3 |E|^2 / eps_r``, on the branch that starts at ``u = 0``.

    ``drive`` is ``chi3 |D|^2 / eps_r^3``, a pure number. With ``u = t^2`` (chi3 >= 0) the equation is
    ``t^3 + t = sqrt(drive)`` and has one real root; with ``u = -t^2`` (chi3 < 0) it is ``t - t^3 = sqrt(-drive)``
    and the branch ends at ``u = -1/3``, ``drive = -4/27``. A drive below that by more than
    rounding has no root on the branch: NaN.

    The closed form is a constant start for two Newton steps. The steps remove its rounding and carry the
    first and second derivatives, which the square root alone would make infinite at zero field.
    """
    fixed = jax.lax.stop_gradient(drive)
    scale, reach = 2.0 / 3.0 ** 0.5, 1.5 * 3.0 ** 0.5
    q = reach * jnp.sqrt(jnp.abs(fixed))
    rising = (scale * jnp.sinh(jnp.arcsinh(q) / 3.0)) ** 2
    falling = -(scale * jnp.sin(jnp.arcsin(jnp.where(fixed < 0, q, 0.0)) / 3.0)) ** 2
    u = jnp.where(fixed < 0, falling, rising)
    for _ in range(2):
        u = u - (u * (1.0 + u) ** 2 - drive) / ((1.0 + u) * (1.0 + 3.0 * u))
    return u


def free_edge_scale(weights):
    """``1 / w`` for each E component, the field in an edge's free part over the stored one; None without a cut."""
    return None if weights is None else tuple(1.0 / jnp.where(w > 0, w, 1.0) for w in weights)


def edge_strength(materials, dt, *, grid, periodic, dtype, scale=None, sheet=None, sheet_coeffs=None):
    """``1 / d`` for each E component, over the free share of a cut edge.

    ``Cb`` is read from the run's own coefficient, so ``d`` is what the linear update of the same edge divides by.
    An edge that a sheet steps takes the coefficient of the sheet's law.
    """
    from rfx.core.yee import EPS_0
    from rfx.model.materials import e_update_coefficient_at
    masks = (None,) * 3 if sheet is None else (sheet.mask_ex, sheet.mask_ey, sheet.mask_ez)
    out = []
    for axis, component in enumerate(("ex", "ey", "ez")):
        cb = e_update_coefficient_at(materials, (slice(None),) * 3, component, dt, periodic, grid=grid)
        if sheet_coeffs is not None and sheet_coeffs[axis] is not None:
            cb = jnp.where(masks[axis], sheet_coeffs[axis][1], cb)
        part = cb * (EPS_0 / dt)
        out.append((part if scale is None else part * scale[axis]).astype(dtype))
    from rfx.model.thin_wire import scale_electric
    return scale_electric(tuple(out), materials.wire_factors)


def edge_chi3(chi3, *, grid, periodic):
    """The mean chi3 of the four cells around each edge."""
    from rfx.core.yee import edge_mean_components
    from rfx.geometry.rasterize_grid import unpadded_high_walls
    return edge_mean_components(chi3, periodic, high_wall=unpadded_high_walls(grid))


def has_falling_edges(chi3):
    """The negative branch is needed unless all realized cells are known nonnegative."""
    from rfx.core.jax_utils import is_tracer
    chi3 = jax.lax.stop_gradient(chi3)
    return is_tracer(chi3) or bool(np.any(np.asarray(chi3) < 0))


def falling_edges(chi3, *, grid, periodic):
    """The edges that touch a cell of negative chi3, for each E component; None where the run is known to have none.

    ``jax.grad`` and ``jax.jvp`` alone leave the sign of chi3 readable; ``jax.jit`` and ``jax.vmap`` hide it.
    """
    if not has_falling_edges(chi3):
        return None
    chi3 = jax.lax.stop_gradient(chi3)
    return tuple(v < 0 for v in edge_chi3(jnp.minimum(chi3, 0.0), grid=grid, periodic=periodic))


def refuse_solved_elements(edges, metas):
    """A series element or an inductor is solved with a field that is linear in its current."""
    from rfx.core.jax_utils import is_tracer
    from rfx.errors import RfxUnsupported
    for m in metas:
        if not (m.is_series or m.has_inductor):
            continue
        value = edges["xyz".index(m.component[1])][m.i, m.j, m.k]
        if is_tracer(value) or float(value) != 0.0:
            raise RfxUnsupported(
                f"A lumped element that is solved with its edge (a series one, or one with an inductor) on the "
                f"{m.component} edge of cell {(int(m.i), int(m.j), int(m.k))} of a Kerr material is not supported: its solve takes the "
                "field as linear in its current. Put the element on an edge without chi3, or use a resistor or a "
                "capacitor alone." + (" While chi3 is traced (jax.jit, jax.grad), rfx cannot tell which edges it "
                                      "reaches, so any such element in the model is refused."
                                      if is_tracer(value) else ""))


def _rows(axis, part):
    return tuple(part if b == axis else slice(None) for b in range(3))


def _reach_down(q, axis, *, periodic, high_wall, shape):
    """``q`` plus its lower neighbour on one axis, for a cell value on the edges around it. The cells beyond a wall
    that is not periodic are the mirror image of the first and the last cell. ``shape`` is the number of rows that
    belong to the model on each axis; rows behind them are padding.
    """
    n = shape[axis]
    if high_wall[axis] and not periodic[axis]:
        q = q.at[_rows(axis, n - 1)].set(q[_rows(axis, n - 2)])
    first = q[_rows(axis, slice(n - 1, n) if periodic[axis] else slice(0, 1))]
    return q + jnp.concatenate([first, q[_rows(axis, slice(0, -1))]], axis=axis)


def _reach_up(q, axis, *, periodic, high_wall, shape):
    """``q`` plus its upper neighbour on one axis, for a value on the edges in the cell between them."""
    n = shape[axis]
    upper = jnp.concatenate([q[_rows(axis, slice(1, None))], q[_rows(axis, slice(-1, None))]], axis=axis)
    if periodic[axis] or n < q.shape[axis]:
        upper = upper.at[_rows(axis, n - 1)].set(q[_rows(axis, 0 if periodic[axis] else n - 1)])
    return q + upper


def cell_intensity(fields, *, scale=None, **geometry):
    """``|E|^2`` of each cell: for each component the mean square of its four edges in the cell."""
    total = 0.0
    for axis, field in enumerate(fields):
        square = field * field if scale is None else (field * scale[axis]) ** 2
        for t in range(3):
            if t != axis:
                square = _reach_up(square, t, **geometry)
        total = total + 0.25 * square
    return total


def edge_index(fields, chi3, strength, *, scale=None, **geometry):
    """The nonlinear share ``chi3 |E|^2 E / (d E)`` of each edge: the mean of ``chi3 |E|^2`` over its four cells."""
    return _edge_shares(chi3 * cell_intensity(fields, scale=scale, **geometry), strength, **geometry)


def _edge_shares(cells, strength, **geometry):
    out = []
    for axis, part in enumerate(strength):
        share = cells
        for t in range(3):
            if t != axis:
                share = _reach_down(share, t, **geometry)
        out.append(0.25 * share * part)
    return out


def _own_shares(fields, chi3, strength, *, scale=None, **geometry):
    """The part of :func:`edge_index` that each edge's own field makes: it is one of four edges in each of its cells."""
    weights = _edge_shares(0.25 * chi3, strength, **geometry)
    return tuple(w * (e if scale is None else e * scale[axis]) ** 2 for axis, (w, e) in enumerate(zip(weights, fields)))


def _own_cubic(share, own, index):
    """The index ``u`` of an edge from the ``share`` of the last pass, whose own part was ``own / (1 + index)^2``.

    Solves ``u = own / (1 + u)^2 + rest``. NaN where ``rest`` alone takes the permittivity below zero.
    """
    rest = share - own / (1.0 + index) ** 2
    held = 1.0 + rest
    solvable = held > 0
    held = jnp.where(solvable, held, 1.0)
    return jnp.where(solvable, rest + held * _index_strength(own / held ** 3), jnp.nan)


def _series_limit(first, second, third):
    """The limit of a series whose steps shrink by one factor, from three terms in a row. The terms are indices, which
    act through ``1 + u``: a step below the rounding of 1 is the end of the series. In cells below the largest field
    of the law no index is under -1/3, so an estimate stops there.
    """
    step, last = second - first, third - second
    moves = jnp.abs(step) > jnp.finfo(step.dtype).eps
    ratio = jnp.clip(jnp.where(moves, last / jnp.where(moves, step, 1.0), 0.0), 0.0, 0.9)
    return jnp.maximum(third + last * ratio / (1.0 - ratio), jnp.minimum(third, -1.0 / 3.0))


def kerr_step(state, stored, chi3, strength, *, falling=None, **geometry):
    """``(state, stored)`` after the Kerr law: ``state`` holds the linear update of E, all drives included.

    ``stored`` is the nonlinear part of the last step for each component, zero before the first. ``falling`` marks the
    edges that :func:`falling_edges` finds. An edge without chi3 keeps its bits.
    """
    wide = jnp.promote_types(state.ex.dtype, jnp.float32)
    given = (state.ex, state.ey, state.ez)
    total = tuple(e.astype(wide) + s for e, s in zip(given, stored))
    own = _own_shares(total, chi3, strength, **geometry)
    index = tuple(jnp.where(v < 0, _own_cubic(v, a, 0.0), _index_strength(jnp.where(v < 0, 0.0, v)))
                  for v, a in zip(edge_index(total, chi3, strength, **geometry), own))

    def once(index):
        share = edge_index(tuple(y / (1.0 + u) for y, u in zip(total, index)), chi3, strength, **geometry)
        return tuple(_own_cubic(v, a, u) for v, a, u in zip(share, own, index))

    terms = [index]
    for _ in range(PASSES - 1):
        index = once(index)
        terms.append(index)
    if falling is not None:
        def again(index):
            return tuple(jnp.where(f, new, old) for f, new, old in zip(falling, once(index), index))

        def limit(*terms):
            return tuple(jnp.where(f, _series_limit(*t), t[2]) for f, t in zip(falling, zip(*terms)))

        def two_passes(index, last):
            second = again(index)
            third = again(second)
            return tuple(jnp.where(last, t, x) for t, x in zip(third, limit(index, second, third))), None

        index = limit(*terms, again(index))
        index, _ = jax.lax.scan(two_passes, index, jnp.arange(FALLING_ROUNDS) == FALLING_ROUNDS - 1)
    fields = tuple((y / (1.0 + u)).astype(e.dtype) for y, u, e in zip(total, index, given))
    return (state._replace(ex=fields[0], ey=fields[1], ez=fields[2]),
            tuple((e * u).astype(s.dtype) for e, u, s in zip(fields, index, stored)))


def apply_kerr_ade(state, e_prev, chi3_arr, eps_r_arr):
    """The Kerr law for three components that lie at one point, without loss.

    ``state`` holds the field after the linear update and ``e_prev`` the field before it. Returns ``state`` with the E
    that satisfies ``eps_r E + chi3 |E|^2 E = eps_r E_lin + chi3 |E^n|^2 E^n``. For chi3 >= 0 there is one such field at
    every strength; for chi3 < 0 the displacement has a largest value, at |E|^2 = eps_r / (3 |chi3|), and NaN comes
    back above it. A run uses :func:`kerr_step`, which gives each component its own edge.
    """
    kappa = chi3_arr / eps_r_arr
    before = kappa * (e_prev[0] ** 2 + e_prev[1] ** 2 + e_prev[2] ** 2)
    total = tuple(e + before * p for e, p in zip((state.ex, state.ey, state.ez), e_prev))
    index = 1.0 + _index_strength(kappa * (total[0] ** 2 + total[1] ** 2 + total[2] ** 2))
    return state._replace(ex=total[0] / index, ey=total[1] / index, ez=total[2] / index)
