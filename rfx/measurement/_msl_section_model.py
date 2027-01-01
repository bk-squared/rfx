"""Realized section operands for the discrete microstrip launch and wave reader."""

from contextvars import ContextVar
from dataclasses import dataclass, replace
from functools import partial
from typing import Callable, NamedTuple

import jax
import jax.numpy as jnp
import numpy as np

from rfx.errors import RfxUnsupported
from rfx.measurement.msl_planes import readable_values
from rfx.measurement.msl_section_reference import _section_refusal
from rfx.measurement._msl_section_masks import electric_keep
from rfx.measurement._msl_section_mirror import whole_section


_CAPTURE: ContextVar["_Capture | None"] = ContextVar("msl_section_capture", default=None)


def _checked(value):
    from rfx._traced_inputs import host_read, NotJudgedTraced
    from rfx._traced_refusal import TracedStructureRefusal
    try:
        return host_read([("Simulation.compute_msl_s_matrix", "eps_override")], value)
    except NotJudgedTraced:
        result = readable_values(value)
        if result is None:
            raise TracedStructureRefusal(
                "MSL section extraction cannot establish invariant realized structure "
                "under an unknown trace; use an eager call with concrete structure.")
        return result


def _drawn(value):
    """Whether any element is nonzero. A traced one counts, so every value of one drawing gives one answer."""
    from rfx.core.jax_utils import is_tracer
    return is_tracer(value) or bool(np.any(np.asarray(value) != 0))


def _known(value):
    """Whether any element holds: a host bool, or a traced one inside compiled code."""
    from rfx._traced_refusal import TracedStructureRefusal
    found = jnp.any(value)
    try:
        return bool(np.any(_checked(found)))
    except TracedStructureRefusal:
        return found


def _require_same_rear(found, remedy):
    from rfx._traced_check import traced_check
    def check(found):
        if np.any(found):
            raise RfxUnsupported(f"noninvariant_msl_section: mode='eigenmode' requires an unchanged rear line. Please {remedy}.")
    traced_check("MSL mode launch", "noninvariant_msl_section", check, _known(found))


def _may_occupy(masks, shape, component):
    """Edges the declared cells reach; every edge when the cells themselves are unknown."""
    from rfx._traced_refusal import TracedStructureRefusal
    try:
        cells = [np.asarray(_checked(mask)) for mask in masks]
    except (TracedStructureRefusal, TypeError, IndexError):
        return np.ones(shape, bool)
    if any(mask.shape[-3:] != tuple(shape) for mask in cells):
        return np.ones(shape, bool)
    found = np.zeros(shape, bool)
    for mask in cells:
        found |= (mask != 0).reshape((-1, *shape)).any(axis=0)
    for axis in {0, 1, 2} - {component}:
        found = found | np.roll(found, 1, axis)
    return found


def _declared_cells(product, item):
    """The cells of one declared shape, which every caller of the device kernel must hand over."""
    if id(item) not in product.geometry_masks:
        raise RuntimeError("MSL section extraction: the device call supplied no cells for a declared shape")
    return product.geometry_masks[id(item)]


def _kerr_cells(sim, product):
    """Cell masks of the shapes whose material was given a chi3, whatever its value."""
    if not any(sim._resolve_material(entry.material_name).kerr for entry in sim._geometry):
        return None
    entries = [(sim._resolve_material(entry.material_name), product.geometry_masks.get(id(entry)))
               for entry in sim._geometry]
    for entry, (material, _) in zip(sim._geometry, entries):
        if material.kerr:
            _declared_cells(product, entry)
    found = jnp.zeros(product.grid.shape, bool)
    for material, mask in entries:
        if mask is not None:
            found = jnp.where(jnp.asarray(mask), material.kerr, found)
    return [found]


def _film_edges(sim, product, grid, materials):
    """Edges of the declared lossy films, whatever their conductivity."""
    from rfx.core.yee import lumped_components
    from rfx.model.film_geometry import diagnostic_film_footprints
    from rfx.model.thin_conductors import _fold_dc_plane, dc_film_plane
    films = [(i, film) for i, film in enumerate(sim._thin_conductors)
             if film.surface_impedance_f0 is None and not film.is_pec]
    if not films:
        return (None,) * 3
    footprints = diagnostic_film_footprints(sim, grid)[1]
    unit = materials._replace(sigma_film=None)
    for i, film in films:
        unit, _ = _fold_dc_plane(grid, replace(film, sigma_bulk=1., thickness=1.), unit,
                                 _declared_cells(product, film), dc_film_plane(film.shape, grid)[0],
                                 getattr(footprints.get(i), 'share', None))
    return lumped_components(unit.sigma_film)


def _moved_widths(grid, nominal, axis):
    """Live over nominal cell widths and dual widths of one axis, or None on a fixed axis."""
    from rfx.core.jax_utils import is_tracer
    from rfx.model.graded_grid import e_node_dual_spacings
    name = {'x': 'dx_arr', 'y': 'dy_arr', 'z': 'dz'}[axis]
    live = getattr(grid, name, None)
    if not is_tracer(live):
        return None
    fixed = getattr(nominal, name)
    return live / fixed, e_node_dual_spacings(live) / e_node_dual_spacings(fixed)


def _on_nominal_mesh(moved, e, s, m):
    """The operands that give the nominal mesh the line voltages and currents of the live one.

    A cell that grows changes an edge length and the areas beside it. With E
    and H replaced by their integrals along the edges both enter the update
    only as a factor of the material on that edge.
    """
    one = jnp.ones(())
    (cell_w, dual_w), (cell_z, dual_z) = (
        (one, one) if pair is None else pair for pair in moved)
    if cell_w.ndim:
        cell_w, dual_w = cell_w[:, None], dual_w[:, None]
    electric = dual_w * dual_z, dual_z / cell_w, dual_w / cell_z
    magnetic = cell_w * cell_z, cell_z / dual_w, cell_w / dual_z
    scaled = [jnp.stack([value * factor for value, factor in zip(operand, factors)])
              for operand, factors in ((e, electric), (s, electric), (m, magnetic))]
    return *scaled, (cell_w, cell_z, dual_w, dual_z)


@dataclass
class SectionOperands:
    grid: object
    port: object
    span: dict
    trace: tuple
    eps: object
    sigma: object
    mu: object
    pec: np.ndarray
    widths: tuple
    differences: tuple
    ds: float
    dt: float
    parameters: object
    ratios: object
    offset: float
    field_dtype: object
    conductor_edges: object = None
    sample_index: int | None = None
    plane_ds: float | None = None
    half: str | None = None
    moved: tuple | None = None

    def nominal_fields(self, fields):
        """``(e_width, e_z, h_width, h_z)`` of the live mesh as those of the nominal one."""
        if self.moved is None:
            return fields
        return tuple(value * factor for value, factor in zip(fields, self.moved))


def _differences(nominal, live, width_axis):
    """Dual and cell widths that the graded update divides by; none on a uniform mesh."""
    if not hasattr(live, 'dx_arr'):
        return ()
    from rfx.core.jax_utils import is_tracer
    from rfx.model.graded_grid import _profile_to_inv_arrays
    pairs = []
    for axis in (width_axis, 'z'):
        pair = getattr(live, f'inv_d{axis}'), getattr(live, f'inv_d{axis}_h')
        if any(map(is_tracer, pair)):
            pair = _profile_to_inv_arrays(getattr(nominal, 'dz' if axis == 'z' else f'd{axis}_arr'),
                                          dtype=pair[0].dtype)
        with np.errstate(divide='ignore'):
            pairs.append([1 / np.asarray(value, dtype=float) for value in pair])
    return tuple(zip(*pairs))


class _Place(NamedTuple):
    """One port's line: the sampled nodes and cells along it, and its conductor and feed distance on demand."""
    port: object
    span: dict
    sample: int
    plane: int
    sample_cell: int
    nodes: tuple
    cells: tuple
    trace: Callable
    offset: Callable


def _strip_planes(span, sample, edges, periodic):
    from rfx.probes.msl_wave_decomp import realized_trace_planes_on_column
    column = tuple(sample if a == span['prop_idx'] else span['w_centre'] for a in (0, 1))
    return realized_trace_planes_on_column(edges, 2, column, span['n_hi'], periodic=periodic)


class _Capture:
    def __init__(self, sim, entries, probe_xs, stencils, drawn=None):
        self.sim, self.entries, self.drawn = sim, entries, drawn
        self.probe_xs, self.stencils = probe_xs, stencils
        self.materials = None
        self.edges = None
        self.sections: list[SectionOperands] | str | None = None
        self.allow_vi = False
        self.pole_couplings = None

    def realize_poles(self, product):
        """ADE couplings of a device that did not report its own.

        The coefficient guard is a custom linear solve, which JAX cannot batch
        inside ``ensure_compile_time_eval``; ``finish`` runs there.
        """
        if self.pole_couplings is not None:
            return
        specs = product.assembly[1:3]
        if all(spec is None for spec in specs):
            self.pole_couplings = (None, None)
            return
        from rfx._internal._precision import resolve_field_dtype
        from rfx.model.materials import ComponentCells, realize_components
        materials = self.materials if self.materials is not None else product.materials
        components = realize_components(ComponentCells(materials, *specs), product.grid,
                                         periodic=self.sim._periodic_flags(),
                                         field_dtype=resolve_field_dtype(self.sim._precision) or jnp.float32)
        self.pole_couplings = tuple(None if poles is None else poles.coefficients[-1]
                                    for poles in (components.debye, components.lorentz))

    def places(self, grid, edges, periodic):
        """The line and the samples of each port that asks for its section."""
        from rfx.sources.msl_port import msl_port_from_entry, msl_cross_section_span
        from rfx.measurement.msl_planes import msl_feed_to_probe0_distance
        for p, entry in enumerate(self.entries):
            port = msl_port_from_entry(entry)
            span = msl_cross_section_span(grid, port, require_contiguous_width=True)
            axis, sign, stencil = span['prop_idx'], int(span['sign']), self.stencils[p]
            plane = stencil['e_index']
            sample, count = plane - sign, grid.shape[axis]
            sample = sample % count if periodic[axis] else sample

            def offset(p=p, port=port, entry=entry):
                return msl_feed_to_probe0_distance(grid, port, entry.n_probe_offset, self.probe_xs[p][0])
            yield _Place(port, span, sample, plane, plane if sign < 0 else sample, (sample, plane),
                         stencil['h_indices'], partial(_strip_planes, span, sample, edges, periodic), offset)

    def finish(self, product):
        sections = _sections(self.sim, product, self.places,
                             self.materials if self.materials is not None else product.materials,
                             self.edges if self.edges is not None else product.pec_edges,
                             self.pole_couplings, allow_vi=self.allow_vi)
        if self.allow_vi:
            from rfx.measurement._msl_section_solve import static_conductors
            for section in sections:
                static_conductors(section)
        self.sections = sections


def _feed_place(entry, grid, edges, periodic):
    """The feed plane, with every node and cell of the line from there to the domain edge behind it."""
    from rfx.sources.msl_port import msl_port_from_entry, msl_cross_section_span
    port = msl_port_from_entry(entry)
    span = msl_cross_section_span(grid, port, require_contiguous_width=True)
    feed, last = span['i_feed'], grid.shape[span['prop_idx']] - 1
    if not 0 < feed < last:
        _section_refusal("noninvariant_msl_section", "move the feed inside the domain", launch=True)
    forward = span['sign'] > 0
    nodes = range(feed + 1) if forward else range(feed, last + 1)
    cells = range(feed + 1) if forward else range(feed - 1, last)
    yield _Place(port, span, feed, feed, feed if forward else feed - 1, tuple(nodes), tuple(cells),
                 partial(_strip_planes, span, feed, edges, periodic), lambda: 0.)


def feed_section(sim, product, entry, materials):
    """Read the actual feed update and check the continuation behind it."""
    components = materials.components
    poles = tuple(None if poles is None else poles.coefficients[-1]
                  for poles in (components.debye, components.lorentz))
    with jax.ensure_compile_time_eval():
        return _sections(sim, product, partial(_feed_place, entry), materials, product.pec_edges, poles,
                         launch=True)[0]


def _sections(sim, product, places, materials, edges, pole_couplings, *, launch=False, allow_vi=False):
    """Build each discrete section once from the corresponding realized Yee operands."""
    from rfx.measurement.sparam_assembly import _msl_cell_profile
    from rfx.core.yee import e_update_coeffs, EPS_0, MU_0
    from rfx.boundaries.cpml import init_cpml
    from rfx.boundaries.electric_coefficient import coefficient_dt, loss_terms, corrected_coefficient
    from rfx._internal._precision import resolve_field_dtype
    from rfx.model.graded_grid import host_nominal_grid
    from rfx.model.materials import ComponentCells, realize_components
    grid = host_nominal_grid(product.grid) if hasattr(product.grid, 'dx_arr') else product.grid
    periodic = sim._periodic_flags()
    field_dtype = resolve_field_dtype(sim._precision) or jnp.float32
    components = materials.components if launch else realize_components(
        ComponentCells(materials), product.grid, periodic=periodic, field_dtype=field_dtype)
    eps, sigma, mu = components.eps_update, components.sigma_update, components.mu_update
    profiles, _ = init_cpml(grid, field_dtype=field_dtype, state_allocator=lambda name, shape, dtype: None)
    from rfx.stepping.graded_precision import field_operands
    profiles = field_operands(profiles, field_dtype)
    dt = coefficient_dt(grid.dt, field_dtype)
    cb = tuple(e_update_coeffs(e, s, dt)[1] for e, s in zip(eps, sigma))
    loss = loss_terms((eps, sigma), dt)
    ce = tuple(corrected_coefficient(dt * (1 / e).astype(materials.eps_r.dtype) / EPS_0, term)
               for e, term in zip(eps, loss))
    db = tuple(dt / (m * MU_0) for m in mu)
    ratios_e = tuple(c / b for c, b in zip(ce, cb))
    ratios_h = tuple(d / d for d in db)

    kerr, films = _kerr_cells(sim, product), _film_edges(sim, product, grid, materials)
    refuse = partial(_section_refusal, launch=launch)
    remedy = "extend the strip and substrate from the feed through the rear absorber to the domain edge"
    if any(port.mode != "eigenmode" for port in sim._msl_ports):
        remedy += (". A port of another mode on the same strip takes the strip out of the absorber at both ends, "
                   "so end the strip at that port and pass terminates=[] to it")

    def section(at):
        port, span, sample, plane, sample_cell, nodes, cells = at[:7]
        axis, width = span['prop_idx'], span['width_idx']
        walls = [face for face in sim._boundary_spec.pmc_faces() if face[0] == span['width_axis']]
        if walls != ([] if span['half'] is None else [f"{span['width_axis']}_{span['half']}"]):
            refuse("msl_section_transverse_pmc", "centre the strip on the one magnetic wall across its "
                             "width, or model the full section")
        count = grid.shape[axis]
        if not launch and not periodic[axis] and (min(*nodes, *cells) == 0 or max(*nodes, *cells) == count - 1):
            refuse("msl_section_at_domain_end", "keep the first probe two cells inside the domain")
        place = "feed section" if launch else "line at the first probe"
        order = (axis, width, 2)
        def aligned(value):
            return jnp.transpose(jnp.broadcast_to(jnp.asarray(value), grid.shape), order)
        def local(value, location, active=None):
            a = aligned(value)
            index = sample_cell if location == 'cell' else sample
            if launch:
                differs = a[np.array(cells if location == 'cell' else nodes)] != a[index]
                _require_same_rear(jnp.any(differs if active is None else differs & active), remedy)
            return a[index]
        def refuse_drawn(value, location, name, what):
            held = np.array(cells if location == 'cell' else nodes)
            if _drawn(value) and _drawn(aligned(value)[held]):
                refuse(name, f"keep {what} off the {place}")
        e_locations = tuple('cell' if c == axis else 'node' for c in range(3))
        h_locations = tuple('node' if c == axis else 'cell' for c in range(3))
        masks = np.stack([np.asarray(local(a, location)) for a, location in zip(edges, e_locations)]) if edges is not None else np.zeros((3, grid.shape[width], grid.shape[2]), bool)
        permutation = np.array([axis, width, 2])
        active = electric_keep(masks[permutation])
        active_physical = [active[int(np.flatnonzero(permutation == c)[0])] for c in range(3)]
        e = jnp.stack([local(a, location) for a, location in zip(eps, e_locations)])
        s = jnp.stack([local(a, location, kept) for a, location, kept in zip(sigma, e_locations, active_physical)])
        m = jnp.stack([local(a, location) for a, location in zip(mu, h_locations)])
        e, s, m, masks = e[permutation], s[permutation], m[permutation], masks[permutation]
        for couplings, declared in zip(pole_couplings or (None, None), product.assembly[1:3]):
            if couplings is not None:
                for c, location in enumerate(e_locations):
                    refuse_drawn(_may_occupy(jax.tree.leaves(declared[1]), grid.shape, c), location,
                                 "msl_section_dispersive_feed", "dispersive material")
        if kerr:
            for c, location in enumerate(e_locations):
                refuse_drawn(_may_occupy(kerr, grid.shape, c), location, "msl_section_kerr_feed",
                             "Kerr material (a given chi3 of 0 counts, so leave chi3 out of a linear one)")
        if getattr(sim, '_wall_losses', ()):
            from rfx.model.wall_loss import build_wall_operator
            wall_operator = build_wall_operator(sim, product, None, lane='MSL section extraction')
            if wall_operator is not None:
                for name, location in zip(('mask_ex', 'mask_ey', 'mask_ez'), e_locations):
                    if getattr(wall_operator, name) is None:
                        continue
                    refuse_drawn(getattr(wall_operator, name), location, "msl_section_wall_loss_feed", "wall loss")
        film = product.sheet_context(product.pec_edges) if product.sheet_impedance else None
        if film is not None:
            for name, location in zip(('mask_ex', 'mask_ey', 'mask_ez'), e_locations):
                if getattr(film, name) is None:
                    continue
                refuse_drawn(getattr(film, name), location, "msl_section_f0_sheet_feed", "f0 sheets")
        from rfx.lumped import _series_needs_ade
        from rfx._internal._grid_metric import field_index
        for element in sim._lumped_rlc:
            held = cells if element.component == 'e' + span['prop_axis'] else nodes
            stateful = element.L > 0 or (element.topology == "series" and _series_needs_ade(element))
            if (allow_vi or stateful) and field_index(grid, element.position, element.component)[axis] in held:
                refuse("msl_section_rlc_feed", f"keep RLC elements off the {place}")
        trace = at.trace()
        if None in trace:
            refuse("msl_section_no_strip", f"carry the strip on to the {'feed' if launch else 'first probe'}")
        moved = tuple(_moved_widths(product.grid, grid, a) for a in ('xyz'[width], 'z'))
        sides = None
        if any(pair is not None for pair in moved):
            e, s, m, sides = _on_nominal_mesh(moved, e, s, m)
        widths = tuple(np.asarray(_msl_cell_profile(grid, a, grid.shape['xyz'.index(a)]), dtype=float)
                       for a in ('xyz'[width], 'z'))
        longitudinal = np.asarray(_msl_cell_profile(grid, 'xyz'[axis], grid.shape[axis]), dtype=float)
        if launch and np.any(longitudinal[plane - 1:plane + 1] != longitudinal[sample_cell]):
            refuse("noninvariant_msl_section", "use equal cells before and behind the feed")
        for side in ('lo', 'hi'):
            depth = int(getattr(grid, 'pad_' + span['prop_axis'] + '_' + side))
            if depth == 0:
                continue
            if launch:
                in_pad = plane < depth if side == 'lo' else plane >= count - depth
                if in_pad:
                    refuse("noninvariant_msl_section", "place the feed outside the absorber")
                continue
            for family in (profiles, profiles.magnetic):
                profile = getattr(family, span['prop_axis'] + '_' + side)
                for key in ('b', 'c', 'kappa'):
                    operand = np.full(grid.shape[axis], 0. if key == 'c' else 1.)
                    absorber_slice = slice(0, depth) if side == 'lo' else slice(-depth, None)
                    operand[absorber_slice] = np.asarray(getattr(profile, key))[absorber_slice]
                    if np.any(operand[np.array([*nodes, *cells])] != (0. if key == 'c' else 1.)):
                        refuse("msl_section_in_absorber", "keep the first probe outside the absorber")
        re = jnp.stack([local(a, location, kept) for a, location, kept in zip(ratios_e, e_locations, active_physical)])[permutation]
        rh = jnp.stack([local(a, location) for a, location in zip(ratios_h, h_locations)])[permutation]
        differences = _differences(grid, product.grid, span['width_axis'])
        film_edges = np.stack([np.zeros_like(masks[0]) if a is None else
            np.asarray(_checked(aligned(a)[sample_cell if location == 'cell' else sample] != 0)).reshape(-1, *masks.shape[1:]).any(axis=0)
            for a, location in zip(films, e_locations)])[permutation]
        return whole_section(SectionOperands(grid, port, span, trace, e, s, m, masks,
            widths, differences, float(longitudinal[sample_cell]), float(grid.dt), profiles,
            (re, rh),
            at.offset(), field_dtype,
            masks | film_edges, sample, float(longitudinal[plane]), moved=sides))

    return [section(at) for at in places(grid, edges, periodic)]


def before_msl_stamp(materials):
    """Retain excitation-free operands only during explicit S extraction."""
    capture = _CAPTURE.get()
    if capture is not None and capture.materials is None:
        capture.materials = materials


def at_dispersion(debye, lorentz):
    """Observe the actual ADE coupling arrays passed to this device kernel."""
    capture = _CAPTURE.get()
    if capture is not None:
        capture.pole_couplings = (None if debye is None else debye[0].beta,
                                  None if lorentz is None else lorentz[0].c)


def before_msl_geometry(edges):
    """Retain original PEC topology before excitation releases."""
    capture = _CAPTURE.get()
    if capture is not None and capture.edges is None:
        capture.edges = edges


def at_kernel(product):
    """Observe only the calculator's realized, complete global model."""
    capture = _CAPTURE.get()
    if capture is not None:
        if capture.drawn is not None:
            product = replace(product, **{name: getattr(capture.drawn, name) for name in
                                          ('assembly', 'assembly_entries', 'geometry_masks', 'sheet_impedance')})
        try:
            capture.realize_poles(product)
            with jax.ensure_compile_time_eval():
                capture.finish(product)
        except RfxUnsupported as exc:
            if not capture.allow_vi or not str(exc).startswith(('msl_section_', 'noninvariant_msl_section:')):
                raise
            capture.sections = str(exc)


def captured_call(sim, call, *, section_request, allow_vi=False, drawn=None, **kwargs):
    """Run the unchanged device call with extraction-owned operand capture.

    ``drawn`` is the assembled model, for a device call that keeps only its arrays.
    """
    entries, probe_xs, stencils = section_request
    capture = _Capture(sim, entries, probe_xs, stencils, drawn)
    capture.allow_vi = allow_vi
    token = _CAPTURE.set(capture)
    try:
        result = call(**kwargs)
    finally:
        _CAPTURE.reset(token)
    if capture.sections is None and allow_vi:
        return result, "msl_mode_unresolved: device preparation supplied no section operands"
    if capture.sections is None:
        raise RfxUnsupported("msl_mode_unresolved: device preparation supplied no section operands")
    return result, capture.sections
