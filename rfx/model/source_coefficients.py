"""Run-specific source coefficient selection.

Standalone calls of ``make_current_source`` keep float32 sampling; run
callers pass their dtype.
"""
from __future__ import annotations

from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from numpy.typing import ArrayLike, DTypeLike
    from collections.abc import Callable
    from rfx.core.yee import MaterialArrays
    from collections.abc import Sequence

import jax
import jax.numpy as jnp
import numpy as np

from rfx.core.drives import ScaledPulse, SharedColumns, shared_pulse, stored_samples
from rfx.core.jax_utils import is_tracer, rounded_value
from rfx.core.yee import EPS_0
from rfx.grid import Grid
from rfx.model.graded_grid import NonUniformGrid, e_node_dual_spacing_at


def drive_columns(eps, sigma, keep, cells, owned, samples, volumes, dt, *, cb=None, sheet=None, dtype=jnp.float32):
    """Build graded increments from local realized edges in source order.

    Run eagerly (including eager vmap over ranks): compiling these products
    may replace division by a constant with reciprocal multiplication.
    ``cb`` supplies the unchanged ADE coefficients on dispersive edges.
    ``sheet`` holds, per source, whether an impedance sheet steps the edge
    and the sheet's own coefficient there.
    A None volume denotes an already resolved field increment.
    Stamped ports use the same SI value and scaled derivative as port_drive_waveform.
    """
    import jax.numpy as jnp
    from rfx.model.materials import drive_coefficient

    columns = []
    for n, ((axis, cell), volume) in enumerate(zip(cells, volumes)):
        if volume is None:
            column = jnp.where(owned[n], samples[:, n], 0.)
        else:
            port = isinstance(volume, tuple) and len(volume) == 4
            pole = volume[1] if isinstance(volume, tuple) else 0.
            coefficient = drive_coefficient(
                jnp.where(owned[n], eps[axis][cell], 1.),
                jnp.where(owned[n], sigma[axis][cell] + pole, 0.), dt,
                host=not port, cb=None if cb is None else cb[n])
            if sheet is not None:
                coefficient = jnp.where(sheet[0][n], sheet[1][n], coefficient)
            if port:
                scale = jnp.where(owned[n], coefficient * volume[2] * volume[3], 0.)
                column = scale * samples[:, n]
            else:
                volume = volume[0] if isinstance(volume, tuple) else volume
                column = jnp.where(owned[n], (1.0 / volume) * (coefficient * samples[:, n]), 0.)
        if keep is not None:
            column = column * jnp.where(owned[n], keep[axis][cell], 0.)
        columns.append(column)
    return (jnp.stack(columns, axis=-1) if columns else
            jnp.zeros((samples.shape[0], 0), dtype=jnp.promote_types(dtype, jnp.float32)))


def drive_table(series, meta, n_steps, *, occupancy=None, periodic=(False,) * 3,
                sheet_edge_masks=None, design=None, shape=None, pad=False, keep=None, dtype):
    """Stack resolved drives, storing each electric edge's occupancy weight.

    Occupancy is the released input used by this lane's step. The optional
    design window replaces its background weight, including static masks.
    Traced occupancy stays traced through the gather and table product.
    A supplied ``keep`` reuses the published factor only without a design window.
    With neither occupancy nor a design window, return the original stack
    without any multiplication. Magnetic columns are never multiplied.
    ``pad`` retains the decay runner's truncation/zero-padding to n_steps.
    """
    table = _stacked_drives([stored_samples(s) for s in series], n_steps, pad, dtype)
    weights = _drive_weights(series, meta, table.dtype, occupancy=occupancy, periodic=periodic,
                             sheet_edge_masks=sheet_edge_masks, design=design, shape=shape, keep=keep)
    return table if weights is None else weight_drive_columns(table, weights, meta)


def shared_drive_table(series, meta, n_steps, *, pad=False, dtype, **weighting):
    """:func:`drive_table` with a pulse that several sources share stored once.

    Returns the table and the :class:`rfx.core.drives.SharedColumns` that the step's layout needs to form
    each source's samples, None where every source has its own column. A source with a traced weight, or
    with samples that are not a :class:`rfx.core.drives.ScaledPulse`, keeps its own column.
    """
    pulses = {id(s.pulse) for s in series if isinstance(s, ScaledPulse)}
    if len(pulses) == sum(isinstance(s, ScaledPulse) for s in series) or len({s.dtype for s in series}) > 1:
        return drive_table(series, meta, n_steps, pad=pad, dtype=dtype, **weighting), None
    weights = _drive_weights(series, meta, series[0].dtype, **weighting) or [None] * len(series)
    columns, column_weights, column_meta, column, products = [], [], [], [], []
    position = {}
    for samples, weight, node in zip(series, weights, meta):
        scaled = isinstance(samples, ScaledPulse) and (
            weight is None or not is_tracer(weight) and weight.dtype == samples.dtype)
        key = ('pulse', id(samples.pulse)) if scaled else ('own', len(columns))
        if key not in position:
            position[key] = len(columns)
            columns.append(samples.pulse if scaled else stored_samples(samples))
            column_weights.append(None if scaled else weight)
            column_meta.append((*node[:3], None if scaled or weight is None else node[3]))
        column.append(position[key])
        factors = samples.factors if scaled else ()
        if scaled and weight is not None and weight != 1:
            factors = (*factors, np.asarray(weight))
        products.append(factors)
    table = weight_drive_columns(_stacked_drives(columns, n_steps, pad, dtype), column_weights, column_meta)
    one = np.ones((), series[0].dtype)
    factors = tuple(np.stack([row[n] if n < len(row) else one for row in products])
                    for n in range(max(map(len, products))))
    return table, SharedColumns(np.asarray(column, dtype=np.int32), factors)


def _stacked_drives(series, n_steps, pad, dtype):
    if pad:
        series = [s[:n_steps] if s.shape[0] >= n_steps else
                  jnp.pad(s, (0, n_steps - s.shape[0])) for s in series]
    return (jnp.stack(series, axis=-1) if series else
            jnp.zeros((n_steps, 0), dtype=jnp.promote_types(dtype, jnp.float32)))


def _drive_weights(series, meta, table_dtype, *, occupancy=None, periodic=(False,) * 3,
                   sheet_edge_masks=None, design=None, shape=None, keep=None):
    """The occupancy weight of each source's edge, None for a magnetic one, or None where no edge has one."""
    from rfx.model.occupancy import build_edge_keep

    if not series or (keep is None and occupancy is None and design is None):
        return None
    if keep is None or design is not None:
        keep = build_edge_keep(occupancy, dtype=table_dtype, periodic=periodic,
                               sheet_edge_masks=sheet_edge_masks,
                               design=design, shape=shape)
    return [keep[('ex', 'ey', 'ez').index(component)][i, j, k]
            if component in ('ex', 'ey', 'ez') else None
            for i, j, k, component in meta]


def weight_drive_columns(table, weights, meta):
    """Store per-column electric products; magnetic columns stay untouched.

    Weights are already resolved by the caller, in the table's dtype.
    This helper has no ownership, occupancy or material reads.
    """
    for column, (i, j, k, component) in enumerate(meta):
        if component in ('ex', 'ey', 'ez'):
            weight = weights[column]
            table = table.at[:, column].set(table[:, column] * weight)
    return table


def source_table(samples, kind=None, *, native="raw", coefficient=None, volume=1.0):
    """Build per-step E increments from samples and a final edge coefficient.

    A field increment has no material operand, including under AD. A callable
    coefficient is read only for a material-dependent drive, after all stamps.
    Every current path forms ``(1/dV)*(Cb*w)``, including native
    ``cb_over_dv`` and multi-device slabs in :func:`drive_columns`.
    On concrete profiles dV comes from declared float64 widths, multiplied
    in x*y*z order; traced profiles retain their float32 volume. Keeping Cb
    in the waveform product also makes eager and jit agree with traced Cb;
    the product is rounded before the volume, as in a plain call.
    """
    from rfx.api._source_semantics import needs_scale
    needs_scale(kind, native)
    if kind == "field" or (kind is None and native == "raw"):
        shared = shared_pulse(samples)
        return samples if shared is None else shared
    cb = coefficient() if callable(coefficient) else coefficient
    from rfx.model.host_assembly import assembly_device, coefficient_device
    from rfx.stepping.slab import place
    if assembly_device() is not None:
        target = coefficient_device()
        cb = place(cb, target)
        samples = place(samples, target)
    if native == "cb_over_dv" or kind == "current":
        shared = shared_pulse(samples, cb, 1.0 / volume)
        return (1.0 / volume) * rounded_value(cb * samples) if shared is None else shared
    shared = shared_pulse(samples, cb)
    return cb * samples if shared is None else shared


def uniform_source_table(grid, cell, component, waveform, n_steps, materials,
                         kind=None, *, native="raw", periodic=None, dtype=None):
    """Uniform and sweep adapters share samples, edge reads and product order.

    ``periodic=None`` takes the axes that the grid declares periodic, so an edge on the
    cut of a periodic axis reads the cells on both of its sides.

    ``dtype=None`` takes the materials' dtype, because the frozen
    ``simulation.make_source``, ``make_j_source``, ``make_port_source`` and
    ``make_wire_port_sources`` callers omit it.
    """
    import jax
    import jax.numpy as jnp
    from rfx.model.materials import e_update_coefficient_at, electric_grid_kwargs
    from rfx.sources._sampling import concrete_waveform_eval
    if dtype is None:
        dtype = materials.eps_r.dtype if materials is not None else jnp.float32
    with concrete_waveform_eval(waveform, grid.dt):
        times = jnp.arange(n_steps, dtype=jnp.promote_types(dtype, jnp.float32)) * grid.dt
        samples = jax.vmap(waveform)(times)
    if kind == "field" or (kind is None and native == "raw"):
        from rfx.measurement.cut_fields import stored_field
        samples = stored_field(samples, materials, component, cell)
    return source_table(
        samples, kind, native=native,
        volume=_uniform_cell_volume(grid),
        coefficient=lambda: e_update_coefficient_at(
            materials, cell, component, grid.dt, periodic_flags(grid) if periodic is None else periodic,
            **electric_grid_kwargs(grid)))


def periodic_flags(grid):
    """Per axis, whether the grid declares it periodic."""
    axes = getattr(grid, "periodic_axes", "")
    return tuple(axis in axes for axis in "xyz")


def vacuum_source_table(samples, kind, dt, volume):
    """The disjoint research stepper updates homogeneous vacuum only."""
    from rfx.model.materials import drive_coefficient
    return source_table(samples, kind, volume=volume,
                        coefficient=lambda: drive_coefficient(1.0, 0.0, dt, host=False))


def field_source_samples(waveform, n_steps, dt, *, dtype):
    """Prescribed field table sampled at the supplied timestep."""
    import jax
    import jax.numpy as jnp
    from rfx.sources._sampling import concrete_waveform_eval
    with concrete_waveform_eval(waveform, dt):
        samples = jax.vmap(waveform)(jnp.arange(n_steps, dtype=jnp.promote_types(dtype, jnp.float32)) * dt)
    return source_table(samples, "field")


def current_source_samples(grid, waveform_fn, n_steps, *, dtype):
    """The current moment ``I(t)`` in A·m at the ``n_steps`` step times
    ``t = coefficient_dtype(n)*dt``, promoted by dt, before ``Cb/dV`` normalisation."""
    from rfx.sources.port_drive import drive_samples
    return drive_samples(waveform_fn, grid.dt, n_steps, dtype)


def current_source_cb(eps_r_c, sigma_c, dt):
    """``Cb = (dt/eps) / (1 + sigma*dt/(2*eps))`` of the edge a current
    source feeds, from that edge's ``(eps_r, sigma)``.

    ``eps_r_c`` / ``sigma_c`` are the edge's own values -- the mean over the
    four cells incident to it, :func:`rfx.core.yee.cell_component_e_materials`. Concrete and traced inputs use the same
    jnp arithmetic,
    keeping a traced permittivity on the tape (GEO-C3).
    The one spelling of the drive coefficient: :func:`make_current_source`
    and the distributed graded forward, which builds it inside its jitted
    program from the slabs its E update receives, both call it.
    """
    eps_r = jnp.asarray(eps_r_c)
    sigma = jnp.asarray(sigma_c)
    return (dt / EPS_0) / (eps_r + rounded_value(sigma * (dt / (2.0 * EPS_0))))


def uniform_source_cb(eps, sigma, dt):
    """The uniform E update's own Cb of an edge, rounded in a compiled call as in a plain one."""
    from rfx.core.yee import _ca_cb_eps_r_units, e_update_coeffs, si_value_eps_r_grad

    if not any(isinstance(value, jax.Array) for value in (eps, sigma)):
        return e_update_coeffs(eps, sigma, dt)[1]

    def coefficient(eps_r, sigma, dt):
        permittivity = rounded_value(jax.lax.optimization_barrier(eps_r) * EPS_0)
        loss = rounded_value(rounded_value(sigma * dt) / rounded_value(2.0 * permittivity))
        return dt / rounded_value(permittivity * rounded_value(1.0 + loss))

    return si_value_eps_r_grad(coefficient, lambda *args: _ca_cb_eps_r_units(*args)[1], eps, sigma, dt)


def current_source_volume(grid, position_ijk, component):
    """``(dV, grid_traced)``: the control volume of the E node a current
    source at ``position_ijk`` injects into, and whether the profile is
    traced (then ``dV`` is a jnp scalar, else a Python float). An electric component lies on a cell edge along its own axis and on a node along the transverse axes.
    """
    i, j, k = position_ijk

    _axis_of = {"ex": 0, "ey": 1, "ez": 2}
    if component not in _axis_of:
        raise ValueError(
            f"make_current_source: unknown component {component!r} "
            f"(expected one of {sorted(_axis_of)}). The control volume is "
            f"component-dependent on a non-uniform mesh, so there is no safe "
            f"fallback."
        )
    p_axis = _axis_of[component]
    grid_traced = (
        is_tracer(grid.dx_arr) or is_tracer(grid.dy_arr) or is_tracer(grid.dz)
    )
    _profiles = tuple(store if grid_traced or exact is None else exact for store, exact in zip((grid.dx_arr, grid.dy_arr, grid.dz), (grid.dx_arr_f64, grid.dy_arr_f64, grid.dz_f64)))
    _idx = (i, j, k)
    _widths = []
    for _a in range(3):
        if _a == p_axis:
            _w = (jnp.asarray(_profiles[_a])[_idx[_a]] if grid_traced
                  else float(np.asarray(_profiles[_a])[_idx[_a]]))
        elif _idx[_a] == 0 and "xyz"[_a] in getattr(grid, "wrapped_axes", ""):
            _w = 0.5 * (_profiles[_a][-1] + _profiles[_a][0])
        elif grid_traced:
            _w = e_node_dual_spacing_at(jnp.asarray(_profiles[_a]), _idx[_a])
        else:
            _w = float(e_node_dual_spacing_at(
                np.asarray(_profiles[_a], dtype=np.float64), _idx[_a]))
        _widths.append(_w)
    dx_local, dy_local, dz_local = _widths
    return dx_local * dy_local * dz_local, grid_traced


def make_current_source(grid: NonUniformGrid, position_ijk: Sequence[int], component: str,
                        waveform_fn: Callable[[float], float] | Callable[[jax.Array], jax.Array], n_steps: int, materials: MaterialArrays, amplitude_kind: str | None = None, *, dtype: DTypeLike = jnp.float32) -> tuple[int, int, int, str, jax.Array | np.ndarray]:
    """Create a properly normalized current source for non-uniform grid.

    The waveform specifies a current moment I(t) in A·m. The E-field addition is:
    E += (dt/ε) × I_source / dV
    where dV is the E node's control volume: the PRIMAL per-cell width on
    the component's own axis and the DUAL spacing ``(d[k-1]+d[k])/2`` on the
    two transverse axes. On a uniform mesh the two coincide and
    this is the familiar ``dx × dy × dz``.

    This gives resolution-independent injected POWER regardless of cell size.
    Same approach as Meep's internal source normalization.

    Native amplitude convention: ``'current'`` —
    ``amplitude_kind`` of None or ``'current'`` is bit-identical to the
    historical output (no extra multiply). ``amplitude_kind='field'``
    returns the waveform directly, without reading a material coefficient.
    The shared builder preserves the current drive's differentiable Cb/dV.
    """
    i, j, k = position_ijk

    from rfx.model import e_update_coefficient_at
    if str(component).lower() not in ("ex", "ey", "ez"):
        raise ValueError(
            f"unknown component {component!r}: a current source injects an "
            f"electric field component, one of 'ex', 'ey', 'ez'.")
    from rfx.model import electric_materials_traced
    materials_traced = electric_materials_traced(materials)
    from rfx.model import source_table
    dV, grid_traced = current_source_volume(grid, (i, j, k), component)
    any_traced = materials_traced or grid_traced
    waveform = source_table(
        current_source_samples(grid, waveform_fn, n_steps, dtype=dtype), amplitude_kind,
        native="cb_over_dv", volume=dV,
        coefficient=lambda: e_update_coefficient_at(
            materials, (i, j, k), component, grid.dt, periodic=grid.step_periodic, host=True, grid=grid))

    plain = any_traced or is_tracer(waveform) or isinstance(waveform, ScaledPulse)
    waveform_out = waveform if plain else np.array(waveform)
    if amplitude_kind == "field":
        from rfx._internal._uniform_specs import FieldSourceSpec
        return FieldSourceSpec(i, j, k, component, waveform_out)
    return (i, j, k, component, waveform_out)


def _uniform_cell_volume(grid: Grid) -> float:
    """dV = dx*dy*dz with missing axes duck-typed to dx (engineering
    principle 3). A 2D grid is treated as ONE CELL DEEP (dz -> dx), so
    dV = dx**3 there too — the documented convention
    (``rfx/api/_source_semantics.py``), not per-unit-length dx**2."""
    return grid.dx * getattr(grid, "dy", grid.dx) * getattr(grid, "dz", grid.dx)

def subgrid_source_tables(requests, grid, materials, n_steps, *, high_wall, native,
                          fine_scale, volume, shadow_entries=None):
    """Resolve fine-grid drives after every load; project completed soft tables.

    Port descriptors retain their own Norton load and unit-voltage shape;
    their coefficient, like a soft current's, reads the final fine materials.
    """
    import jax
    import jax.numpy as jnp
    import numpy as np
    from rfx.model.materials import e_update_coefficient_at, with_components
    from rfx.sources.port_drive import port_drive_waveform
    from rfx.sources._sampling import concrete_waveform_eval

    materials = with_components(materials, grid, periodic=(False,) * 3, high_wall=high_wall)
    fine, coarse = [], []
    for pe, cell, drive in requests:
        if drive is None:
            with concrete_waveform_eval(pe.waveform, grid.dt):
                times = jnp.arange(n_steps, dtype=jnp.float32) * grid.dt
                samples = jax.vmap(pe.waveform)(times)
            waveform = source_table(
                samples, pe.amplitude_kind, native=native,
                volume=volume,
                coefficient=lambda: float(e_update_coefficient_at(
                    materials, cell, pe.component, grid.dt)))
            fine.append((*cell, pe.component, np.array(waveform) * fine_scale))
            if shadow_entries is not None:
                coarse.extend(shadow_entries(pe.position, cell, pe.component, waveform))
        else:
            sigma, unit_field = drive
            waveform = port_drive_waveform(
                grid, cell, pe.component, pe.waveform, n_steps, materials,
                sigma_port=sigma, unit_field=unit_field, dtype='float32')
            fine.append((*cell, pe.component, np.array(waveform)))
    return fine, coarse


def resolve_run_sources(queue, materials, sheet=None):
    """Resolve after all stamps, and after the run's tensor operands and sheet operator are known.

    ``sheet`` is the run's impedance-sheet operator: its edges are stepped by
    the sheet's law, and a drive there takes its coefficient from it.
    """
    from rfx.measurement.cut_fields import stored_field
    from rfx.model.floquet_source import FloquetSheet
    from rfx.model.materials import with_sheet_law
    return [src._replace(waveform=stored_field(src.waveform, materials, src.component, tuple(src[:3])))
            if isinstance(src, FloquetSheet) else src
            for src in queue.resolve(with_sheet_law(materials, sheet), shared=True)]


def dispersive_drive_model(materials, debye_spec, lorentz_spec, grid=None, *,
                           stability_grid=None, in_program=True, field_dtype=jnp.float32):
    """Materials a drive reads its coefficient from on a lane that keeps no
    realization of its own (the distributed lanes). Nothing whole-domain is
    built: a dispersive model carries its pole specs, read edge by edge."""
    judged = grid if grid is not None else stability_grid
    if judged is not None and lorentz_spec is not None:
        from rfx.model.pole_stability import courant_budget, refuse_unstable_cells
        refuse_unstable_cells(materials, lorentz_spec, judged.dt, courant_budget(judged),
                              grid_kind=type(judged).__name__, debye_spec=debye_spec,
                              in_program=in_program)
    if debye_spec is None and lorentz_spec is None and grid is None:
        return materials
    from rfx.model.materials import EdgePoles
    return materials._replace(components=EdgePoles(
        debye_spec, lorentz_spec, grid, field_dtype=field_dtype))


def debye_pole_term(drive_model, cell, component, dt):
    """The Debye poles' part of one edge's ADE coefficient, as the
    conductivity that adds the same term: ``Cb = dt/(eps + sum(beta) +
    sigma*dt/2)``, so ``sum(beta)`` equals a conductivity ``2*sum(beta)/dt``.
    It does not depend on eps_inf or sigma, so it stays a host constant
    under a traced override."""
    from rfx.model.materials import debye_share_at
    share = debye_share_at(drive_model, cell, component, dt)
    return 0. if share is None else 2. * share


def tensor_replaced_edges(materials, *, aniso_eps=None, aniso_inv_eps=None):
    """Audit predicate: edges whose tensor epsilon differs from the plain edge.

    This observes finished kernel operands, including the same final stamps.
    It does not refuse sources or change smoothing. Compare inverse values
    for Stage 2 so a frozen PEC edge (inverse=0) remains representable.
    """
    baseline = materials.components.eps_update
    if aniso_inv_eps is not None:
        return tuple(tensor != 1.0 / plain for tensor, plain in
                     zip(aniso_inv_eps, baseline))
    if aniso_eps is not None:
        return tuple(tensor != plain for tensor, plain in
                     zip(aniso_eps, baseline))
    return None
