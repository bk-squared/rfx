"""Admission of the explicit Lorentz update on realized cell pole patterns.

The state is (e, h, p_1, v_1, ...), with polarization in eps0 units and
v the per-step polarization increment. Extrema can certify a passive set.
Any uncertain decision uses co-located materials, poles and curl budgets.
"""
from __future__ import annotations

import functools

from rfx.errors import RfxRefusal, RfxUnsupported
from rfx.model.cell_step import C0, ROOT_TOLERANCE, cell_permeability, face_shares, refined_product
from rfx.model.pole_hosts import Hosts, actual_rows, passive_cover

from typing import Any, NamedTuple

import numpy as np

EPS_0 = 8.8541878128e-12
X_SAMPLES = 129


def largest_growth(eps_inf, sigma, poles, dt, x_max, *, debye=(), x_min=0.0):
    """Maximum spectral radius of the actual combined ADE update.

    State: (e, h, p_1, v_1, ..., r_1, ...), with Lorentz p=P/eps0,
    v=(P-P_prev)/eps0, Debye r=P_D/eps0, and h=dt curl(H)/eps0.
    Faraday gives h'=h-x e, x=4(c0 dt)^2 sum sin(k_a d_a/2)^2/d_a^2.
    ``lorentz_p_component`` gives v'=(1-damping)v-restoring*p+C*e,
    p'=p+v', with increment terms from the shared elementwise core. ``debye_e_component`` and the mixed update
    in ``uniform_setup`` use a=(2 tau-dt)/(2 tau+dt), b=de dt/(2 tau+dt):
    gamma=eps_inf+sigma dt/(2 eps0)+sum b,
    gamma e'=(eps_inf-sigma dt/(2 eps0)-sum b)e+h'
             -sum(v')+sum((1-a)r), and r'=a r+b(e'+e).
    These are also the Debye-only rows when there are no Lorentz poles.
    The default samples the unchanged 129 modes; x_min=x_max isolates one
    Fourier mode for the independent time-domain kernel witness.
    """
    dt = float(dt)
    poles = [(float(w), float(d), float(k)) for w, d, k in poles if float(k) != 0.0]
    beta = float(sigma) * dt / (2.0 * EPS_0)
    a_eps, b_eps = float(eps_inf) + beta, float(eps_inf) - beta
    debye = [(float(de), float(tau)) for de, tau in debye if float(de) != 0.0]
    terms = [((2 * tau - dt) / (2 * tau + dt), de * dt / (2 * tau + dt))
             for de, tau in debye]
    a_eps += sum(b for a, b in terms)
    b_eps -= sum(b for a, b in terms)
    size = 2 + 2 * len(poles) + len(terms)
    matrix = np.zeros((X_SAMPLES, size, size), dtype=np.float64)
    matrix[:, 1, 0] = -np.linspace(x_min, x_max, X_SAMPLES)
    matrix[:, 1, 1] = 1.0
    matrix[:, 0, :] = matrix[:, 1, :]
    matrix[:, 0, 0] += b_eps
    if poles:
        from jax import enable_x64, ensure_compile_time_eval
        from rfx.materials.lorentz import pole_update_coeffs
        with enable_x64(), ensure_compile_time_eval():
            omega_0, delta, kappa = np.asarray(poles, dtype=np.float64).T
            damping, restoring, coupling = (np.asarray(v) for v in pole_update_coeffs(
                omega_0, delta, kappa, np.float64(dt), field_dtype=None))
        for i in range(len(poles)):
            p, v = 2 + 2 * i, 3 + 2 * i
            matrix[:, v, 0] = coupling[i] / EPS_0
            matrix[:, v, p] = -restoring[i]
            matrix[:, v, v] = 1.0 - damping[i]
            matrix[:, p, :] = matrix[:, v, :]
            matrix[:, p, p] += 1.0
            matrix[:, 0, :] -= matrix[:, v, :]
    start = 2 + 2 * len(poles)
    for i, (a, b) in enumerate(terms, start):
        matrix[:, 0, i] = 1 - a
    matrix[:, 0, :] /= a_eps
    for i, (a, b) in enumerate(terms, start):
        matrix[:, i, :] = b * matrix[:, 0, :]
        matrix[:, i, 0] += b
        matrix[:, i, i] += a
    return float(np.max(np.abs(np.linalg.eigvals(matrix))))


class CourantBudget(float):
    """``c0^2 * sum 1/d_min^2`` of the realized cells; times ``4 dt^2`` it is the largest ``x``.

    As a float it is the whole grid's value. :meth:`local` gives the value of the cells a pole set occupies
    (and one neighbour on each side): a medium on the coarse cells of a graded mesh supports no wave shorter
    than those cells carry, so the smallest cell elsewhere does not bound it (measured: a Drude medium on
    1 mm cells beside 0.25 mm cells is bounded up to the 1 mm limit).
    """

    cells: tuple
    periodic: tuple

    def __new__(cls, cells, periodic=(False, False, False)):
        self = super().__new__(cls, C0 * C0 * sum(1.0 / float(np.min(c)) ** 2 for c in cells))
        self.cells = tuple(np.asarray(c, dtype=np.float64) for c in cells)
        self.periodic = periodic
        return self

    def local(self, selected):
        return self.local_axes(tuple(
            np.any(selected, axis=tuple(a for a in range(selected.ndim) if a != axis))
            for axis in range(len(self.cells))))

    def local_axes(self, occupied_per_axis):
        """Budget of global axis projections, including one neighbour."""
        if any(_is_abstract(v) for v in occupied_per_axis):
            return _ArrayBudget(self.cells, self.periodic).local_axes(occupied_per_axis)
        total = 0.0
        for axis, (occupied, sizes) in enumerate(zip(occupied_per_axis, self.cells)):
            occupied = np.asarray(_concrete(occupied), dtype=bool)
            if sizes.size == occupied.size - 1:
                sizes = np.append(sizes, sizes[-1])
            if sizes.size != occupied.size or not occupied.any():
                return float(self)
            near = occupied.copy()
            near[1:] |= occupied[:-1]
            near[:-1] |= occupied[1:]
            if self.periodic[axis]:
                near[0] |= occupied[-1]
                near[-1] |= occupied[0]
            total += 1.0 / float(np.min(sizes[near])) ** 2
        return C0 * C0 * total


class _ArrayBudget:
    """Local metric reductions when the cell spine or occupancy is abstract."""

    def __init__(self, cells, periodic=(False, False, False)):
        self.cells = cells
        self.periodic = periodic

    def local_axes(self, occupied_per_axis):
        import jax.numpy as jnp
        total = 0.
        for axis, (occupied, sizes) in enumerate(zip(occupied_per_axis, self.cells)):
            occupied, sizes = jnp.asarray(occupied), jnp.atleast_1d(sizes)
            if sizes.size == occupied.size - 1:
                sizes = jnp.concatenate((sizes, sizes[-1:]))
            if sizes.size != occupied.size:
                raise ValueError("pole stability: occupied axes and cell sizes do not align")
            near = occupied | jnp.concatenate((occupied[1:], jnp.array([False])))
            near |= jnp.concatenate((jnp.array([False]), occupied[:-1]))
            if self.periodic[axis]:
                near = occupied | jnp.roll(occupied, 1) | jnp.roll(occupied, -1)
            total += 1. / jnp.min(jnp.where(near, sizes, jnp.inf)) ** 2
        return C0 * C0 * total


def _is_abstract(value):
    from rfx.core.jax_utils import is_tracer
    return is_tracer(_concrete(value))


def courant_budget(grid):
    """The grid's :class:`CourantBudget` (two axes on a 2-D grid)."""
    axes = (0, 1) if getattr(grid, "is_2d", False) else (0, 1, 2)
    if not callable(getattr(grid, "cells", None)):
        return None
    cells = tuple(_concrete(grid.cells(a)) for a in axes)
    periodic = tuple(a in getattr(grid, "periodic_axes", "") for a in "xyz")
    if any(_is_abstract(c) for c in cells):
        return _ArrayBudget(cells, periodic)
    return CourantBudget([_cells(grid, a) for a in axes], periodic)


def _cells(grid, axis):
    return np.atleast_1d(np.asarray(_concrete(grid.cells(axis)), dtype=np.float64))


def _host_checks_unavailable():
    """Mirror the two refusals of ``rfx._traced_check.require_host_callbacks``."""
    import rfx.backend
    backend = rfx.backend.backend_class()
    if not backend.host_callbacks or backend.name == "cpu":
        return not backend.host_callbacks
    try:
        rfx.backend.host_cpu_device()
    except RuntimeError:
        return True
    return False


def live_samples(xp, values, grid, periodic):
    """The electric components that a step updates, with ``inf`` where it does not: clamped edges and the storage row.

    A live sample on a high face joins the row before it, by the smaller of the two.
    """
    from rfx.boundaries.pec import resolve_wall_faces
    from rfx.core.drives import mode_field_axes

    pec, _ = resolve_wall_faces(grid, periodic)
    parts = []
    for c in mode_field_axes(getattr(grid, "mode", "3d"))[0]:
        value = xp.asarray(values[c])
        for a, letter in enumerate("xyz"):
            if periodic[a] or grid.shape[a] == 1:
                continue
            rows = xp.moveaxis(value, a, 0)
            if a != c and f"{letter}_lo" in pec:
                adjacent = rows[1:2] if len(rows) > 2 or f"{letter}_hi" not in pec else xp.full_like(rows[:1], xp.inf)
                rows = xp.concatenate((adjacent, rows[1:]))
            if a != c and f"{letter}_hi" not in pec:
                last = xp.minimum(rows[-2:-1], rows[-1:])
                rows = xp.concatenate((rows[:-2], last, xp.full_like(last, xp.inf)))
            else:
                rows = xp.concatenate((rows[:-1], xp.full_like(rows[-1:], xp.inf)))
            value = xp.moveaxis(rows, 0, a)
        parts.append(value)
    return xp.stack(parts)


def live_maximum(xp, values, grid):
    """The largest of nonnegative edge values per cell, over the edges that a step updates."""
    periodic = tuple(a in getattr(grid, "periodic_axes", "") for a in "xyz")
    return xp.maximum(0., -xp.min(live_samples(xp, [-v for v in values], grid, periodic), axis=0))


def _reserved(xp, eps, rows):
    from rfx.model.smoothed_poles import reserve_oscillators

    return reserve_oscillators(xp, eps, [tuple(map(xp.asarray, v)) for v in rows])


def _products(xp, eps, mu, local, widths, grid, periodic, box_eps, box):
    """Permittivity times permeability of every cell; ``eps`` holds the cells or, as a tuple, the edges of the step.

    An edge gives each cell around it a part of its permittivity in the ratio of what the cells need, their curl
    budget ``local`` over their permeability, and a cell has the least that its live edges leave it. A drawing of
    whole cells is then judged as by its cells.
    """
    from rfx.core.yee import edge_mean_components
    from rfx.geometry.rasterize_grid import unpadded_high_walls

    if not isinstance(eps, tuple):
        if box_eps is not None:
            eps = _put(xp, eps, box, box_eps)
        return eps if mu is None else eps * mu
    needs = edge_mean_components(local if mu is None else local / mu, periodic, high_wall=unpadded_high_walls(grid),
                                 cell_sizes=(*widths, None)[:3], array_module=xp)
    left = live_samples(xp, [e / need for e, need in zip(eps, needs)], grid, periodic)
    product = local * xp.min(left, axis=0)
    return product if box_eps is None else _put(xp, product, box, box_eps if mu is None else box_eps * mu[box])


def _put(xp, values, box, inside):
    if xp is not np:
        return values.at[box].set(inside)
    values = np.array(values, copy=True)
    values[box] = inside
    return values


class CellCourantRefusal(RfxRefusal):
    """Cells whose own Courant limit is below the time step, whole model or one slab."""

    def __init__(self, count, low, step, stable, bounds, *, graded, conservative):
        self.found = (count, low, step, stable, bounds)
        self.form = dict(graded=graded, conservative=conservative)
        remedy = (f"pass dt={stable:.16g}" if graded else
                  f"declare a dx_profile/dy_profile/dz_profile so that dt={stable:.16g} can be passed")
        if conservative:
            remedy = "conservative on this path; raise eps_r or mu_r to 1"
        spans = ', '.join(f"{'xyz'[axis]}=[{lo:.16g}, {hi:.16g}] m" for axis, (lo, hi) in enumerate(bounds))
        super().__init__(
            f"cell Courant limit: {count} cells; bounds {spans}; "
            f"(eps_r*mu_r)_min = {low:.16g}; dt = {step:.16g} s; "
            f"largest stable step = {stable:.16g} s; dt/stable = {step/stable:.9g}. "
            f"To run: {remedy}; or raise eps_r / eps_inf / mu_r to 1.")

    def join(self, failures):
        """One refusal for the slabs of one model, as a single device words it."""
        counts, lows, steps, stables, bounds = zip(
            *(f.found for f in failures if isinstance(f, CellCourantRefusal)))
        return CellCourantRefusal(
            sum(counts), min(lows), steps[0], min(stables),
            [(min(lo for lo, _ in axis), max(hi for _, hi in axis)) for axis in zip(*bounds)], **self.form)


def refuse_subluminal_cells(materials, grid, dt=None, *, budget=None, periodic=None,
                           design_box=None, stencil_order=2, in_program=True,
                           x_range=None, origin=None, conservative=None, subgridded=False):
    """Judge volume epsilon * mu against the step's local curl budget.

    Smoothing uses the live component minima, including PMC wall samples.
    Widths include one neighbour on each side, wrapping periodic seams. Material
    values belong to the cell itself, never to the conformally scaled H faces.
    The storage row beyond an electric or magnetic wall on a high face is no
    cell of the model and no update reads it, so it is not judged.
    ``x_range`` selects owned global rows when materials contain just one slab.
    ``conservative`` is either the fine-grid budget for coarse subgrid cells or
    ``'conformal'`` for the cut-cell floor's unmeasured material margin.
    The largest stable step comes from the tightest failing cell, because a
    union's smallest epsilon and smallest width may belong to different cells.
    Traced values of a multi-device run are judged before its first step, by
    ``device_checks``. They are not judged where no host callback can run,
    which keeps those compiled runs running.
    """
    import jax
    from rfx._traced_check import traced_check

    budget = courant_budget(grid) if budget is None else budget
    if budget is None:
        return
    dt = grid.dt if dt is None else dt
    periodic = (tuple(a in getattr(grid, 'periodic_axes', '') for a in 'xyz')
                if periodic is None else periodic)
    widths = budget.cells
    pads = tuple(getattr(grid, f'pad_{a}_lo', 0) for a in 'xyz')
    from rfx.model.volume_medium import smoothed_volume
    from rfx.core.yee import electric_cells
    components = getattr(materials, "components", None)
    magnetic = getattr(components, "smoothed_mu", False)
    medium = smoothed_volume(materials)
    eps = medium.eps if medium is not None else electric_cells(materials, "eps_r")
    mu = getattr(materials, 'mu_r', None)
    if components is not None and magnetic:
        import jax.numpy as jnp
        mu = (*components.mu, jnp.ones_like(components.mu[0]) if mu is None else mu)
    box_eps = None if design_box is None else design_box.eps_r
    box = None if design_box is None else tuple(slice(design_box.bounds[2*a], design_box.bounds[2*a+1]) for a in range(3))
    from rfx.geometry.rasterize_grid import unpadded_high_walls
    beyond = [(slice(None),) * axis + (-1,) for axis, wall in enumerate(unpadded_high_walls(grid))
              if wall and not periodic[axis] and grid.shape[axis] > 1
              and (axis or x_range is None or x_range[1] == grid.shape[0])]
    factor = 1.
    if stencil_order == 4:
        from rfx.core.yee import _C4_NEAR, _C4_FAR
        factor = (abs(_C4_NEAR) + abs(_C4_FAR)) ** 2

    def check(eps, mu, box_eps, step, oscillators, *widths):
        if mu is not None:
            mu = [np.asarray(v, dtype=np.float64) for v in mu] if magnetic else np.asarray(mu, dtype=np.float64)
        if medium is not None:
            eps = tuple(np.asarray(e, dtype=np.float64) for e in eps)
        else:
            eps = np.asarray(np.min(np.asarray(eps), axis=0) if isinstance(eps, (tuple, list)) else eps, dtype=np.float64)
        shape = eps[0].shape if medium is not None else eps.shape
        widths = tuple(np.atleast_1d(np.asarray(w, dtype=np.float64)) for w in widths)
        local = np.zeros(shape, dtype=np.float64)
        rates: list = []
        lengths: list = []
        positions: list[tuple[np.ndarray, np.ndarray]] = []
        spans: list = []
        for axis, sizes in enumerate(widths):
            size = shape[axis] if axis or x_range is None else x_range[1]
            if sizes.size == size - 1:
                sizes = np.append(sizes, sizes[-1])
            spans.append(None if np.all(sizes == sizes[0]) else sizes)
            lengths.append(sizes)
            previous, following = np.roll(sizes, 1), np.roll(sizes, -1)
            if not periodic[axis]:
                previous[0], following[-1] = sizes[0], sizes[-1]
            near = np.minimum(sizes, np.minimum(previous, following))
            nodes = np.concatenate(([0.], np.cumsum(sizes)))
            nodes += origin[axis] if origin is not None else -nodes[pads[axis]]
            rows = slice(*x_range) if axis == 0 and x_range is not None else slice(None)
            position = np.arange(sizes.size)[rows]
            positions.append((nodes[position], nodes[position + 1]))
            along = [1] * len(shape)
            along[axis] = near[rows].size
            rates.append(C0**2 / near[rows].reshape(along)**2)
            local += rates[-1]
        local *= factor
        if conservative is not None and conservative != 'conformal':
            local = np.full(shape, float(conservative))
        def judge(eps):
            """The product of every cell and the failing ones, from the better split, or None where one split passes."""
            best = None
            for halves in ((False, True) if magnetic else (False,)):
                if magnetic:
                    shares = face_shares(np, mu[:3], mu[3], spans, grid, periodic, halves=halves)
                    cells = cell_permeability(np, shares, rates)
                else:
                    cells = mu
                    shares = {a: (np.ones(shape) if mu is None else np.broadcast_to(1. / mu, shape),) * 2 for a in range(3)}
                product = np.array(_products(np, eps, cells, local, spans, grid, periodic, box_eps, box), copy=True)
                for row in beyond:
                    product[row] = np.inf
                failed = (product < 1.) & (float(step)**2 * local > product * (1. + ROOT_TOLERANCE))
                if conservative == 'conformal':
                    failed = product < 1.
                elif np.any(failed) and medium is not None and conservative is None and box is None and x_range is None:
                    product = refined_product(eps, cells, shares, local, lengths, step, grid, periodic)
                    failed = (product < 1.) & (float(step)**2 * local > product * (1. + ROOT_TOLERANCE))
                if not np.any(failed):
                    return None
                if best is None or np.min(product / local) > np.min(best[0] / local):
                    best = product, failed
            return best

        verdict = judge(eps)
        if verdict is None:
            if oscillators is not None and judge(_reserved(np, eps, oscillators)) is not None:
                raise RfxUnsupported("subpixel_smoothing=True cannot certify the Lorentz time step on a smoothed edge. "
                                     "Reduce dt or use subpixel_smoothing=False")
            return
        product, failed = verdict
        count = int(np.count_nonzero(failed))
        low = float(np.min(product[failed]))
        stable = float(np.sqrt(np.min(product[failed] / local[failed])))
        bounds = []
        for axis in range(product.ndim):
            occupied = np.any(failed, axis=tuple(a for a in range(product.ndim) if a != axis))
            lo, hi = positions[axis] if axis < len(positions) else (np.zeros(1), np.zeros(1))
            bounds.append((float(np.min(lo[occupied])), float(np.max(hi[occupied]))))
        raise CellCourantRefusal(count, low, float(step), stable, bounds,
                                 graded=type(grid).__name__ == 'NonUniformGrid',
                                 conservative=conservative is not None or subgridded)

    def cell_courant_maybe(eps, mu, box_eps, step, oscillators, *widths):
        """Delta covers operand-dtype rounding so every host-failed cell remains a possible refusal, and so does a NaN."""
        import jax.numpy as jnp

        if medium is not None:
            eps = tuple(map(jnp.asarray, eps))
            dtype = jnp.promote_types(eps[0].dtype, jnp.float32)
            eps = tuple(e.astype(dtype) for e in eps)
        else:
            if isinstance(eps, (tuple, list)):
                eps = jnp.min(jnp.stack([jnp.asarray(e) for e in eps]), axis=0)
            eps = jnp.asarray(eps)
            dtype = jnp.promote_types(eps.dtype, jnp.float32)
            eps = eps.astype(dtype)
        shape = eps[0].shape if medium is not None else eps.shape
        if mu is not None:
            mu = [jnp.asarray(v, dtype) for v in mu] if magnetic else jnp.asarray(mu, dtype)
        local, rates, spans = jnp.zeros(shape, dtype), [], []
        for axis, sizes in enumerate(widths):
            sizes = jnp.atleast_1d(jnp.asarray(sizes, dtype))
            size = shape[axis] if axis or x_range is None else x_range[1]
            if sizes.size == size - 1:
                sizes = jnp.concatenate((sizes, sizes[-1:]))
            spans.append(sizes)
            previous, following = jnp.roll(sizes, 1), jnp.roll(sizes, -1)
            if not periodic[axis]:
                previous = previous.at[0].set(sizes[0])
                following = following.at[-1].set(sizes[-1])
            near = jnp.minimum(sizes, jnp.minimum(previous, following))
            rows = slice(*x_range) if axis == 0 and x_range is not None else slice(None)
            along = [1] * len(shape)
            along[axis] = near[rows].size
            rates.append(jnp.asarray(C0**2, dtype) / near[rows].reshape(along)**2)
            local = local + rates[-1]
        local = local * jnp.asarray(factor, dtype)
        if conservative is not None:
            local = jnp.full(shape, 1. if conservative == 'conformal' else conservative, dtype)
        if magnetic:
            mu = cell_permeability(jnp, face_shares(jnp, mu[:3], mu[3], spans, grid, periodic), rates)
        product = _products(jnp, eps, mu, local, spans, grid, periodic, box_eps, box)
        if oscillators is not None:
            product = jnp.minimum(product, _products(jnp, _reserved(jnp, eps, oscillators), mu, local, spans, grid,
                                                     periodic, box_eps, box))
        for row in beyond:
            product = product.at[row].set(jnp.inf)
        delta = jnp.asarray(2. ** -16, dtype)
        if conservative == 'conformal':
            return ~(product >= 1. + delta)
        step = jnp.asarray(step, dtype)
        return ~((product >= 1. + delta) |
                 (step**2 * local * (1. + delta) <= product * (1. + ROOT_TOLERANCE)))

    operands = jax.tree.map(_concrete, (eps, mu, box_eps, dt, None if medium is None else medium.lorentz, *widths))
    leaves, tree = jax.tree.flatten(operands)
    members = _eager_batch_members(leaves)
    if members is not None:
        for member in members:
            check(*jax.tree.unflatten(tree, member))
        return
    from rfx.model.device_checks import collecting
    deferred = not in_program and collecting()
    if not in_program and not deferred and any(_is_abstract(v) for v in leaves):
        return
    if any(_is_abstract(v) for v in leaves) and _host_checks_unavailable():
        return
    if any(_is_abstract(v) for v in leaves):
        import jax.numpy as jnp

        maybe = cell_courant_maybe(*operands)
        n = jnp.sum(maybe)
        if deferred:
            traced_check('cell Courant limit', 'time-step stability', check, *operands, ordered=True, when=n > 0)
            return

        def host_branch():
            traced_check('cell Courant limit', 'time-step stability', check, *operands, ordered=True)

        jax.lax.cond(n > 0, host_branch, lambda: None)
        return
    traced_check('cell Courant limit', 'time-step stability', check, *operands, ordered=True)


def refuse_subgrid_cells(mats_c, mats_f, grid_c, config, dt):
    """Judge fine cells locally and coarse cells against the fine-grid budget."""
    fine_budget = CourantBudget(tuple(np.full(n, config.dx_f) for n in mats_f.eps_r.shape))
    fine_origin = tuple(grid_c.node_of(a, i) for a, i in enumerate(
        (config.fi_lo, config.fj_lo, config.fk_lo)))
    refuse_subluminal_cells(mats_f, None, dt, budget=fine_budget, origin=fine_origin,
                            subgridded=True)
    refuse_subluminal_cells(mats_c, grid_c, dt, conservative=float(fine_budget))


def largest_stable_step(eps_inf, sigma, poles, dt, budget, *, debye=()):
    """Bisect the stable step, or return None if the lower bracket is unstable."""
    def stable(step):
        return largest_growth(eps_inf, sigma, poles, step, 4.0 * step * step * budget,
                              debye=debye) <= 1.0 + ROOT_TOLERANCE
    if stable(dt):
        return dt
    lo, hi = 1e-3 * dt, dt
    if not stable(lo):
        return None
    for _ in range(50):
        mid = 0.5 * (lo + hi)
        lo, hi = (mid, hi) if stable(mid) else (lo, mid)
    return lo


class PoleSetExtremes(NamedTuple):
    """Exact reductions for one pole pattern, with global axis occupancy."""

    code: int
    poles: tuple
    eps_low: object
    sigma_low: object
    sigma_high: object
    count: object
    occupied: tuple
    debye: tuple = ()
    map_corners: tuple = ()
    mu_low: object = 1.
    hosts: tuple = ()
    readers: tuple = ()
    component: str | None = None


def pole_set_extremes(materials, lorentz_spec, *, view=None, debye_spec=None):
    """Reduce static pole patterns over owned cells only; never count halos."""
    import jax
    import jax.numpy as jnp
    from rfx.core.jax_utils import is_tracer

    if lorentz_spec is None and debye_spec is None:
        return ()
    lp, lm = lorentz_spec if lorentz_spec is not None else ((), ())
    dp, dm = debye_spec if debye_spec is not None else ((), ())
    def expand(poles, masks):
        masks = masks if isinstance(masks, (tuple, list)) else [masks] * len(poles)
        if len(masks) != len(poles):
            raise ValueError(f"Expected {len(poles)} pole masks, got {len(masks)}")
        return [_concrete(m) for m in masks]
    poles, masks = tuple(lp) + tuple(dp), expand(lp, lm) + expand(dp, dm)
    if not poles:
        return ()
    masks = masks if isinstance(masks, (tuple, list)) else [masks] * len(poles)
    if len(masks) != len(poles):
        raise ValueError(f"Expected {len(poles)} Lorentz masks, got {len(masks)}")
    abstract_masks = any(is_tracer(m) for m in masks)
    if abstract_masks and len(poles) > 8:
        raise ValueError(
            f"cannot judge Lorentz/Drude/Debye time-step stability: {len(poles)} distinct poles, "
            "with cell occupancy traced under jax.jit or jax.vmap (for example by a traced mesh "
            "profile or a traced Sphere radius). Any subset of them could share a cell, so all "
            f"{2**len(poles) - 1} subsets would be judged; at most 8 poles (255 subsets) are judged. "
            "Give poles that describe one medium equal values or one pole object (equal values "
            "of two bodies count once), list one pole of the summed strength where a material repeats "
            "a pole, keep that axis or shape concrete, or, for a traced mesh profile, take "
            "the gradient with jax.grad or jax.jvp without jax.jit or jax.vmap, where the cells "
            "are concrete and any number of poles is judged."
        )
    if view is not None:
        from types import SimpleNamespace
        input_shape = materials.eps_r.shape
        mu = getattr(materials, 'mu_r', None)
        materials = SimpleNamespace(mu_r=None if mu is None else view.own(mu), **{name: view.own(getattr(materials, name))
                                       for name in ("eps_r", "sigma")})
        masks = [None if m is None else view.own((jnp if abstract_masks else np).broadcast_to(m, input_shape)) for m in masks]
    shape = materials.eps_r.shape
    wide = len(poles) > 62
    codes = np.zeros(int(np.prod(shape)), dtype=object if wide else np.int64)
    for bit, m in enumerate(masks if not abstract_masks else ()):
        present = np.ones(shape, dtype=bool) if m is None else np.broadcast_to(np.asarray(m, dtype=bool), shape)
        codes = codes + (present.reshape(-1).astype(object if wide else np.int64) * (1 << bit))
    if abstract_masks:
        unique_codes = range(1, 1 << len(poles))
        inverse, counts = None, [None] * len(unique_codes)
    else:
        unique_codes, inverse, counts = np.unique(codes, return_inverse=True, return_counts=True)
    patterns = [[bool((int(code) >> bit) & 1) for bit in range(len(poles))] for code in unique_codes]
    mu = getattr(materials, 'mu_r', None)
    mu = 1. if mu is None else mu
    values = [materials.eps_r, materials.sigma, mu] + jax.tree.leaves([v for p in poles for v in p])
    traced = abstract_masks or any(is_tracer(v) for v in values)
    spread = not traced and any(not getattr(v, "is_fully_addressable", True) for v in values)
    xp = jnp if traced or spread else np
    sigma = values[1]
    xs = np if not (abstract_masks or is_tracer(sigma)
                    or not getattr(sigma, "is_fully_addressable", True)) else xp
    records: list = []
    for index, (pattern, count) in enumerate(zip(patterns, counts)):
        if not np.any(pattern):
            continue
        if abstract_masks:
            selected = jnp.ones(shape, dtype=bool)
            for m, present in zip(masks, pattern):
                active = jnp.ones(shape, dtype=bool) if m is None else jnp.broadcast_to(m, shape).astype(bool)
                selected &= active if present else ~active
            count = jnp.sum(selected)
        else:
            selected = (inverse == index).reshape(shape)
        from rfx.materials.pole_map import SampledPoleMap, pattern_corner
        chosen_list: list = []
        map_corners = []
        mapped = []
        for p, present in zip(lp, pattern):
            if not present:
                continue
            if isinstance(p, SampledPoleMap):
                mapped.append((p.delta, _concrete(p.kappa), p.centres))
                p, position = pattern_corner(p, selected, xp)
                map_corners.append((len(chosen_list), position))
            chosen_list.append(p)
        chosen = tuple(chosen_list)
        debye = tuple(p for p, present in zip(dp, pattern[len(lp):]) if present)
        eps_low = xp.min(xp.where(selected, materials.eps_r, xp.inf))
        mu_low = xp.min(xp.where(selected, mu, xp.inf))
        sigma_low = xs.min(xs.where(selected, materials.sigma, xs.inf))
        sigma_high = xs.max(xs.where(selected, materials.sigma, -xs.inf))

        occupied = tuple((jnp if abstract_masks else np).any(selected, axis=tuple(a for a in range(selected.ndim) if a != axis))
                         for axis in range(selected.ndim))
        if view is not None:
            global_x = jnp.zeros(view.nx, dtype=bool).at[view.x0:view.x1].set(occupied[0]) if abstract_masks else np.zeros(view.nx, dtype=bool)
            if not abstract_masks:
                global_x[view.x0:view.x1] = occupied[0]
            occupied = (global_x,) + occupied[1:]
        host = Hosts(selected, materials.eps_r, materials.sigma, mu,
                     0 if view is None else view.x0, shape[0] if view is None else view.nx,
                     tuple(mapped))
        records.append(PoleSetExtremes(int(unique_codes[index]), chosen, eps_low,
                                      sigma_low, sigma_high, count, occupied, debye,
                                      tuple(map_corners), mu_low, (host,)))
    return tuple(records)


def combine_pole_extremes(records_from_all_slabs):
    """Combine exact reductions in pole-code order, without cell arrays."""
    import jax.numpy as jnp
    from rfx.core.jax_utils import is_tracer

    combined = {}
    for records in records_from_all_slabs:
        for record in records:
            if record.code not in combined:
                combined[record.code] = record
                continue
            previous = combined[record.code]
            values = (previous.mu_low, record.mu_low, previous.eps_low, previous.sigma_low, previous.sigma_high,
                      record.eps_low, record.sigma_low, record.sigma_high,
                      previous.count, record.count, *previous.occupied, *record.occupied)
            xp = jnp if any(is_tracer(v) for v in values) else np
            combined[record.code] = previous._replace(
                hosts=previous.hosts + record.hosts,
                readers=previous.readers + record.readers,
                mu_low=xp.minimum(previous.mu_low, record.mu_low),
                eps_low=xp.minimum(previous.eps_low, record.eps_low),
                sigma_low=xp.minimum(previous.sigma_low, record.sigma_low),
                sigma_high=xp.maximum(previous.sigma_high, record.sigma_high),
                count=xp.add(previous.count, record.count),
                occupied=tuple(xp.logical_or(a, b) for a, b in zip(previous.occupied, record.occupied)))
    return tuple(combined[code] for code in sorted(combined))


def _concrete(value):
    """The concrete value under an eager trace (jvp, grad), else the value."""
    from rfx.core.jax_utils import is_tracer
    from rfx.materials.relative_strength import RelativeStrength

    if isinstance(value, RelativeStrength):
        return RelativeStrength(value.reference, _concrete(value.value)).si
    if not is_tracer(value):
        return value
    concrete = value.to_concrete_value()
    return value if concrete is None else concrete


def _refuse_traced_out_of_program():
    raise RfxRefusal(
        "cannot judge Lorentz/Drude time-step stability: this multi-device run's material values or "
        "cell sizes are traced by an outer jax.jit (or a nested jax.vmap), and a check cannot be raised "
        "from inside a multi-device program. Call it without jax.jit (jax.grad, jax.jvp and one "
        "jax.vmap alone keep concrete values and are judged), or run on one device.")


def _eager_batch_members(args):
    """Each member's concrete arguments under one eager ``jax.vmap``, else None.

    An eager vmap carries concrete values (``BatchTracer.val``); a vmap under
    ``jit`` or a nested vmap does not, and returns None.
    """
    from jax._src.interpreters.batching import BatchTracer

    batched = [v for v in args if isinstance(v, BatchTracer) and v.batch_dim is not None]
    if not batched or any(v._trace is not batched[0]._trace for v in batched):
        return None
    if any(_is_abstract(v) and not isinstance(v, BatchTracer) for v in args) or \
            any(_is_abstract(v.val) for v in args if isinstance(v, BatchTracer)):
        return None
    size = batched[0].val.shape[batched[0].batch_dim]

    def member(v, i):
        if not isinstance(v, BatchTracer):
            return v
        value = np.asarray(_concrete(v.val))
        return value if v.batch_dim is None else np.take(value, i, axis=v.batch_dim)
    return [tuple(member(v, i) for v in args) for i in range(size)]


def _passive_debye(record):
    """Concrete Debye poles with delta_eps >= 0, tau > 0 and a concrete sigma_low >= 0."""
    values = [_concrete(record.sigma_low)] + [_concrete(v) for p in record.debye for v in p]
    if any(_is_abstract(v) for v in values):
        return False
    sigma, *flat = (float(v) for v in values)
    return sigma >= 0 and all(de >= 0 and tau > 0 for de, tau in zip(flat[::2], flat[1::2]))


def judge_pole_sets(records, dt, budget, *, grid_kind, in_program=True, component=None):
    """Judge concrete values now and traced values when the program runs.

    Out of program (multi-device) the members of an eager ``jax.vmap`` are judged
    one by one. Any other traced value is judged on the host before the first step,
    each slab's cells by themselves, or refused where ``device_checks`` is not open.
    Cells whose step is above their Courant limit without any pole are left to
    ``refuse_subluminal_cells`` at step setup.
    """
    import jax
    from rfx._traced_check import require_host_callbacks, traced_check
    from rfx.model.device_checks import ask, collect_slabs, collecting

    if budget is None:
        return
    widths = getattr(budget, "cells", ())
    periodic = getattr(budget, "periodic", (False, False, False))

    def failures(eps, low, high, step, bound, mu, count, corners, hosts, sizes, *parameters,
                 n_lorentz, readers, member, component):
        if not int(count):
            return
        poles = np.asarray(parameters[:3 * n_lorentz], dtype=np.float64).reshape(-1, 3)
        debye = np.asarray(parameters[3 * n_lorentz:], dtype=np.float64).reshape(-1, 2)
        eps, low, high, step, bound, mu = map(float, (eps, low, high, step, bound, mu))
        if not hosts:
            yield evaluate(component, eps, low, high, step, bound, mu, int(count), corners, poles, debye)
            return
        if covered(eps, low, high, step, bound, mu, poles, debye):
            return
        for e, sigma, m, b, n, active, positions in actual_rows(
                hosts, sizes, periodic, bound, poles, corners, readers, member, debye, step):
            yield evaluate(component, e, sigma, sigma, step, b, m, n, positions, active, debye)

    def covered(eps, low, high, step, bound, mu, poles, debye):
        """Whether the extremes of the whole set already prove every cell stable."""
        if not passive_cover(eps, mu, low, high, poles, debye, step, bound):
            return False
        upper_x = 4.0 * step**2 * bound / mu
        return max(largest_growth(eps, s, poles, step, upper_x, debye=debye)
                   for s in (low, high)) <= 1.0 + ROOT_TOLERANCE

    def uncovered(eps, low, high, step, bound, mu, count, *parameters, n_lorentz):
        if not int(count):
            return False
        poles = np.asarray(parameters[:3 * n_lorentz], dtype=np.float64).reshape(-1, 3)
        debye = np.asarray(parameters[3 * n_lorentz:], dtype=np.float64).reshape(-1, 2)
        eps, low, high, step, bound, mu = map(float, (eps, low, high, step, bound, mu))
        return not covered(eps, low, high, step, bound, mu, poles, debye)

    def evaluate(component, eps, low, high, step, budget, mu, count, corners, pole_values, debye):
        if not (np.all(np.isfinite([eps, low, high, step, mu, budget]))
                and np.all(np.isfinite(pole_values)) and np.all(np.isfinite(debye))
                and eps > 0 and mu > 0):
            raise RfxRefusal("cannot judge pole stability on invalid material or cell data")
        budget /= float(mu)
        if eps * mu < 1. and step * step * budget > eps * (1.0 + ROOT_TOLERANCE):
            return
        growth = max(largest_growth(eps, s, pole_values, step, 4.0 * step * step * budget, debye=debye)
                     for s in (low, high))
        if growth <= 1.0 + ROOT_TOLERANCE:
            return
        return growth, (component, eps, low, high, step, budget, count, corners, pole_values, debye)

    def stable_step(tightest, component, eps, low, high, step, budget, count, corners, pole_values, debye):
        """The largest stable step of a failed host, or None where a tighter host already covers it."""
        sigmas = tuple(dict.fromkeys((low, high)))
        if tightest is not None and max(largest_growth(
                eps, s, pole_values, tightest, 4.0 * tightest * tightest * budget, debye=debye)
                for s in sigmas) <= 1.0 + ROOT_TOLERANCE:
            return None
        limits = [largest_stable_step(eps, s, pole_values, step, budget, debye=debye) for s in sigmas]
        return 0. if any(v is None for v in limits) else min(limits)

    def message(growth, stable, component, eps, low, high, step, budget, count, corners, pole_values, debye):
        if not stable:
            limit = "no stable step found"
            remedy = "use finer cells; or raise eps_inf"
        else:
            limit = (f"largest stable step for this set is {stable} s; "
                     f"dt/stable = {step / stable:.6g}")
            remedy = (f"pass dt={stable}" if grid_kind == "NonUniformGrid" else
                      "use finer cells, or declare a dz_profile/dx_profile/dy_profile "
                      f"so that dt={stable} can be passed") + "; or raise eps_inf"
        names = ", ".join(f"(omega_0={w:.6g}, delta={d:.6g}, kappa={k:.6g})"
                          for w, d, k in pole_values)
        if corners:
            names += "; " + ", ".join(
                f"LorentzPoleMap corner {int(i)} at {tuple(float(x) for x in position)} m"
                for i, position in corners)
        label = "Lorentz/Drude poles"
        if component is not None:
            label = f"CellComponents E{component} " + (label if len(pole_values) else "Debye poles")
        return (
            f"{label} {names} on {count} cells, eps_low={eps:.6g}, "
            f"sigma_low={low:.6g}, sigma_high={high:.6g}: unstable at this model's time step "
            f"dt = {step:.6g} s; growth per step = {growth:.9g}; {limit}. To run: {remedy}.")

    judged_in_program = collecting() and not _host_checks_unavailable()
    inputs, metadata = [], []
    for index, record in enumerate(records):
        local = budget.local_axes(record.occupied) if hasattr(budget, "local_axes") else float(budget)
        args = (record.eps_low, record.sigma_low, record.sigma_high, dt, local, record.mu_low,
                record.count, record.map_corners, record.hosts, widths,
                *(_concrete(v) for p in record.poles + record.debye for v in p))
        args = jax.tree.map(_concrete, args)
        if not in_program and not judged_in_program and not record.poles and _passive_debye(record) and any(
                _is_abstract(v) for v in jax.tree.leaves(args)):
            continue
        inputs.append(args)
        metadata.append((index, len(record.poles), record.readers, record.component or component))

    def refusal(failed):
        """The tightest failed host, with the equal hosts of one record counted over all tiles and slabs."""
        equal: dict = {}
        for growth, host, record in failed:
            *cell, count, corners, pole_values, debye = host
            key = (record, *cell, pole_values.tobytes(), debye.tobytes())
            if key in equal:
                count += equal[key][1][-4]
                corners = equal[key][1][-3]
            equal[key] = growth, (*cell, count, corners, pole_values, debye)
        tightest = worst = None
        for growth, host in sorted(equal.values(), key=lambda failure: -failure[0]):
            stable = stable_step(tightest, *host)
            if stable is not None and (tightest is None or stable < tightest):
                tightest, worst = stable, (growth, stable, *host)
                if not stable:
                    break
        if worst is None:
            return None
        error: Any = ValueError(message(*worst))
        error.failed = failed
        error.join = lambda errors: refusal([f for e in errors if getattr(e, 'judge', None) is refusal for f in e.failed])
        error.judge = refusal
        return error

    def check(*sets, member=None, metadata=metadata):
        """Report the tightest failed host across all tiles, components and pole patterns."""
        error = refusal([(*failure, record) for args, (record, n, readers, axis) in zip(sets, metadata, strict=True)
                         for failure in failures(*args, n_lorentz=n, readers=readers, member=member, component=axis)
                         if failure is not None])
        if error is not None:
            raise error

    def doubt(sets, metadata):
        """Whether the extremes of any set leave a cell unproven; asked with a few scalars."""
        def question(*scalars):
            return any(uncovered(*values, n_lorentz=n) for values, (_, n, _, _) in zip(scalars, metadata, strict=True))
        return ask(question, *((*args[:7], *args[10:]) for args in sets))

    def judge_slab(rank, tiles, sets):
        """One slab's cells of every record, each with the record's own extremes."""
        own_sets, own_metadata = [], []
        for cells, args, (record, n, readers, axis) in zip(tiles, sets, metadata, strict=True):
            for host, reader in zip(args[8], readers, strict=True):
                if reader.rank == rank:
                    eps, sigma, mu = map(reader.own, cells)
                    own_sets.append((*args[:8], (host._replace(eps=eps, sigma=sigma, mu=mu),), *args[9:]))
                    own_metadata.append((record, n, (), axis))
        if own_sets:
            traced_check("Lorentz/Drude poles", "time-step stability", functools.partial(check, metadata=own_metadata),
                         *own_sets, ordered=True, when=doubt(own_sets, own_metadata))

    leaves, tree = jax.tree.flatten(inputs)
    if not in_program and any(_is_abstract(v) for v in leaves):
        members = _eager_batch_members(leaves)
        if members is not None:
            for index, member in enumerate(members):
                check(*jax.tree.unflatten(tree, member), member=index)
            return
        if not collecting():
            _refuse_traced_out_of_program()
        require_host_callbacks("Lorentz/Drude poles", "time-step stability")
        if inputs and all(readers for _, _, readers, _ in metadata):
            tiles = tuple(jax.tree.map(_concrete, readers[0].tiles) for _, _, readers, _ in metadata)
            collect_slabs(metadata[0][2][0].mesh, judge_slab, tiles, tuple(inputs))
            return
        traced_check("Lorentz/Drude poles", "time-step stability", check, *inputs, ordered=True,
                     when=doubt(inputs, metadata) if inputs else None)
        return
    traced_check("Lorentz/Drude poles", "time-step stability", check, *inputs, ordered=True)


def loaded_cells(materials):
    """The cells as a loaded edge reads them, or nothing without a stamp."""
    from rfx.core.yee import cell_totals
    if getattr(materials, "eps_r_lumped", None) is None and getattr(materials, "sigma_lumped", None) is None:
        return ()
    return (materials._replace(eps_r=cell_totals(materials, "eps_r"), sigma=cell_totals(materials, "sigma"),
                               eps_r_lumped=None, sigma_lumped=None),)


def refuse_unstable_cells(materials, lorentz_spec, dt, budget, *, grid_kind, debye_spec=None,
                          in_program=True):
    """Judge whole-cell pole patterns, retaining the legacy entry point."""
    if (lorentz_spec is None and debye_spec is None) or budget is None:
        return
    from rfx.core.yee import electric_cells
    from rfx.model.device_checks import collecting
    if lorentz_spec is not None and collecting():
        from rfx.model.dispersive_poles import judge_relative_strengths
        judge_relative_strengths(pole.kappa for pole in lorentz_spec[0])
    if any(getattr(materials, f, None) is not None for f in ("eps_r_cells_xyz", "sigma_cells_xyz")):
        records: list = []
        for axis in range(3):
            pair = materials._replace(eps_r=electric_cells(materials, "eps_r", axis),
                                      sigma=electric_cells(materials, "sigma", axis),
                                      eps_r_cells_xyz=None, sigma_cells_xyz=None)
            records.extend(r._replace(component="xyz"[axis]) for r in
                           pole_set_extremes(pair, lorentz_spec, debye_spec=debye_spec))
        judge_pole_sets(records, dt, budget, grid_kind=grid_kind, in_program=in_program)
        return
    records = [record for cells in (materials, *loaded_cells(materials))
               for record in pole_set_extremes(cells, lorentz_spec, debye_spec=debye_spec)]
    judge_pole_sets(records, dt, budget, grid_kind=grid_kind, in_program=in_program)


def _prebuilt_cell_error(edges, component, precision):
    transverse = np.prod([edges.shape[a] for a in range(3) if a != component])
    return 8 * precision * transverse * np.max(abs(edges))


def _check_prebuilt_cells(values, edges, component, periodic, precision, *, positive=False,
                          invalid_message=None, high_wall: tuple[bool, bool, bool]):
    """Refuse uncertain positivity or a reconstruction that changes an edge."""
    from rfx.core.yee import _edge_mean_component
    error = _prebuilt_cell_error(edges, component, precision)
    if not np.all(np.isfinite(values)) or np.any(values <= error if positive else values < -error):
        raise ValueError(invalid_message or (
            "cannot judge prebuilt Lorentz coefficients: recovered cells are not "
            + ("finite and positive" if positive else "finite and nonnegative")))
    values = np.maximum(values, 0.)
    axes = [a for a in range(3) if a != component]
    averaged = _edge_mean_component(values, *axes, periodic, None, array_module=np, high_wall=high_wall)
    if not np.all(np.isfinite(averaged)) or np.any(abs(averaged - edges) > error):
        raise ValueError(f"cannot judge prebuilt Lorentz coefficients: recovered cells do not reproduce component {component} edges within rounding")
    return values


def _unaverage_prebuilt(edges, component, periodic, precision, *, positive=False, high_wall: tuple[bool, bool, bool]):
    """Invert clipped means or the odd periodic cyclic system, then check it.

    Along a periodic axis, y[i]+y[i-1]=2*edge[i], including the seam.
    Odd lengths fix y[0] from that seam. Even lengths have an alternating
    null mode: constant rows are retained; other rows are refused after the
    re-average check (the zero-null-mode candidate also detects inconsistent
    edges). No unchecked candidate is handed to the pole judge.
    """
    if not np.all(np.isfinite(edges)):
        raise ValueError("cannot judge prebuilt Lorentz coefficients: non-finite edge values")
    values = np.array(edges, dtype=np.float64, copy=True)
    ambiguous = None
    for axis in reversed([a for a in range(3) if a != component]):
        rows = np.moveaxis(values, axis, 0)
        first = rows[0].copy()
        if periodic[axis] and np.all(rows == first):
            continue
        if periodic[axis]:
            rows[0] = 0.
        for i in range(1, len(rows)):
            rows[i] = 2. * rows[i] - rows[i - 1]
        if periodic[axis]:
            signs = np.where(np.arange(len(rows)) % 2, -1., 1.).reshape((-1, 1, 1))
            if len(rows) % 2:
                seed = first - .5 * rows[-1]
            else:
                seed = -np.mean(signs * rows, axis=0)
                ambiguous = axis
            rows += signs * seed
    ambiguity = (f"cannot judge prebuilt Lorentz coefficients: periodic edge mean on even axis {ambiguous} does not determine unique cells"
                 if ambiguous is not None else None)
    values = _check_prebuilt_cells(values, edges, component, periodic, precision,
                                  positive=positive, invalid_message=ambiguity, high_wall=high_wall)
    if ambiguity is not None:
        raise ValueError(ambiguity)
    return values


def judge_prebuilt_poles(grid, lorentz, debye=None, *, periodic=(False, False, False),
                         in_program=True, mu_r=None):
    """Judge prebuilt component ADE terms, without assuming their source spec.

    Invert the coefficients actually used: gamma=1/cc, eps=(1-loss/2)gamma,
    sigma=loss*gamma/dt; 1+delta dt=2/(1-b), w0^2 dt^2=2-a(1+delta dt),
    kappa=c(1+delta dt)/(eps0 dt^2). Debye tau and delta_eps follow from
    relax and beta by the same inversion. Undo backward edge means with the
    run's periodic flags, check their round trip, then group pole parameters, reducing
    eps/sigma over their occupied cells and neighbours, never a global surrogate.
    """
    if lorentz is None:
        return
    from rfx.model.device_checks import collecting
    from rfx._traced_check import traced_check
    from rfx.materials.debye import per_component
    from rfx.geometry.rasterize_grid import unpadded_high_walls
    high_wall = unpadded_high_walls(grid)
    cells = getattr(grid, "cells", None)
    if not callable(cells) or getattr(grid, "dt", None) is None:
        raise ValueError("prebuilt Lorentz coefficients require cell sizes and dt for pole stability admission")
    axes = (0, 1) if getattr(grid, "is_2d", False) else (0, 1, 2)
    lc = lorentz[0]
    if isinstance(lc.damping, tuple) or isinstance(lc.restoring, tuple):
        raise ValueError("LorentzPoleMap tuple damping/restoring coefficients require a judged realization; judge_prebuilt_poles cannot recover them")
    dc = None if debye is None else debye[0]

    def check(step, widths, coeffs, debye_coeffs, mu):
        step = float(step)
        from rfx.core.yee import _material_wall_view, _walls_off_periodic
        budget = CourantBudget(widths, periodic)
        if mu is not None and np.ndim(mu):
            mu = _material_wall_view(np.asarray(mu), _walls_off_periodic(high_wall, periodic), array_module=np)
        groups = {}
        for component in range(3):
            loss = np.asarray(per_component(coeffs.loss, "loss")[component])
            cc = np.asarray(per_component(coeffs.cc, "cc")[component])
            precision = max(np.finfo(loss.dtype).eps, np.finfo(cc.dtype).eps)
            loss = loss.astype(np.float64)
            damping, restoring = np.asarray(coeffs.damping), np.asarray(coeffs.restoring)
            c = np.asarray(per_component(coeffs.c, "c")[component])
            shape, n = loss.shape, damping.shape[0]
            def unaverage(values, *, positive=False):
                return _unaverage_prebuilt(values, component, periodic, precision, positive=positive, high_wall=high_wall)

            def pole_cells(values):
                result = unaverage(values)
                scale = np.max(abs(result))
                if not scale:
                    return result
                binary = np.rint(result / scale)
                transverse = np.prod([shape[t] for t in range(3) if t != component])
                error = 4 * np.finfo(values.dtype).eps * transverse * scale
                if np.all(abs(result - binary * scale) <= error) and np.all((binary == 0) | (binary == 1)):
                    quarters = np.rint(4 * values / scale)
                    for q in (4, 2, 1):
                        if np.any(quarters == q):
                            scale = np.median(values[quarters == q]) * (4 / q)
                            break
                    result = binary * scale
                return _check_prebuilt_cells(result, values, component, periodic, precision, high_wall=high_wall)

            with np.errstate(divide="ignore", invalid="ignore"):
                eps = unaverage((2. - loss) / (2. * cc * EPS_0), positive=True)
                sigma = unaverage(loss / (cc * step))
            cell_c = np.stack([pole_cells(v) for v in c])
            columns = [v.reshape(-1) for terms in (damping, restoring, cell_c) for v in terms]
            nd = 0 if debye_coeffs is None else debye_coeffs.relax.shape[0]
            if nd:
                beta = per_component(debye_coeffs.beta, "beta")[component]
                cell_beta = np.stack([pole_cells(v) for v in beta])
                columns.extend(np.asarray(v).reshape(-1) for terms in
                               (debye_coeffs.relax, cell_beta) for v in terms)
            rows, inverse = np.unique(np.stack(columns, axis=1), axis=0, return_inverse=True)
            for index, row in enumerate(rows):
                dv, rv, cv = row[:3 * n].reshape(3, n)
                present = cv != 0.
                if not np.any(present):
                    continue
                dv, rv, cv = dv[present], rv[present], cv[present]
                ddt = dv / (2. - dv)
                denom = 1. + ddt
                poles = tuple(zip(np.sqrt(np.maximum(rv * denom, 0.)) / step,
                                  ddt / step, cv * denom / (EPS_0 * step * step)))
                selected = (inverse == index).reshape(shape)
                dp = ()
                if nd:
                    relax, beta = row[3 * n:].reshape(2, nd)
                    present = beta != 0.
                    dp = tuple(zip(2. * beta[present] / (EPS_0 * relax[present]),
                                   step * (2. - relax[present]) / (2. * relax[present])))
                if not np.all(np.isfinite([v for p in poles + dp for v in p])):
                    raise ValueError("cannot judge prebuilt Lorentz coefficients: non-finite recovered pole parameters")
                key = (poles, dp)
                low, sig_low, sig_high = np.min(eps[selected]), np.min(sigma[selected]), np.max(sigma[selected])
                host = Hosts(selected, eps, sigma, 1. if mu is None else mu, 0, shape[0])
                if key in groups:
                    previous, e, lo, hi, hosts = groups[key]
                    groups[key] = (previous | selected, min(e, low), min(lo, sig_low),
                                   max(hi, sig_high), hosts + (host,))
                else:
                    groups[key] = (selected, low, sig_low, sig_high, (host,))
        records = []
        for code, ((poles, dp), (selected, eps, low, high, hosts)) in enumerate(groups.items()):
            occupied = tuple(np.any(selected, axis=tuple(a for a in range(3) if a != axis))
                             for axis in range(3))
            records.append(PoleSetExtremes(code, poles, eps, low, high,
                                          np.count_nonzero(selected), occupied, dp,
                                          mu_low=1. if mu is None else np.min(np.broadcast_to(mu, selected.shape)[selected]),
                                          hosts=hosts))
        judge_pole_sets(records, step, budget, grid_kind=type(grid).__name__, in_program=in_program)

    import jax
    operands = (grid.dt, tuple(cells(a) for a in axes), lc, dc, mu_r)
    operands = jax.tree.map(_concrete, operands)
    if not in_program and not collecting() and any(_is_abstract(v) for v in jax.tree.leaves(operands)):
        _refuse_traced_out_of_program()
    traced_check("prebuilt Lorentz coefficients", "time-step stability", check, *operands, ordered=True)
