"""Realized port geometry and metric weights for measurement owners."""
from __future__ import annotations

from rfx.model.graded_admission import host_cells

from collections import defaultdict
from itertools import product

import numpy as np
import jax.numpy as jnp

from .plan import Channel, Node, Owner, ReferencePlane, _frequencies, _phase_values, _UNSET, _concrete_nodes


def _metric_scalar(value):
    import jax
    return value if isinstance(value, jax.core.Tracer) else float(value)


def _port_cells(grid, axis, nu):
    if not nu:
        return np.asarray(host_cells(grid, axis))
    import jax
    values = (grid.dx_arr, grid.dy_arr, grid.dz)[axis]
    if isinstance(values, jax.core.Tracer):
        return values
    return np.asarray(host_cells(grid, axis, store=True), dtype=np.float64 if axis != 2 else None)


def lumped_wire_owner(grid, component, live_cells, *, nu, pmc_faces, periodic,
                      port_id, frequencies=(), reference_planes=(),
                      known_differences=(), availability='sampled', kind=None):
    """Compile realized edges and the runner's metric arithmetic into an owner.

    ``kind`` disambiguates a one-cell wire from a lumped port. Concrete weights
    are host scalars. Mesh-as-design-variable weights retain their tracers,
    since converting them to host values would discard the mesh derivative.
    """
    from rfx.boundaries.pmc import magnetic_image_faces
    from dataclasses import replace
    from jax.core import Tracer
    live = tuple(tuple(int(v) for v in cell) for cell in live_cells)
    if not live:
        raise ValueError(f'port:{port_id} has no live measurement edges')
    kind = kind or ('wire' if len(live) > 1 else 'lumped')
    faces = magnetic_image_faces(pmc_faces, grid.shape, periodic)
    mid = live[len(live)//2]
    axis = 'xyz'.index(component[1])
    widths = _port_cells(grid, axis, nu)
    voltage = tuple(Node(component, *p, -_metric_scalar(widths[p[axis]])) for p in live)
    v = (Node(component, *mid, -_metric_scalar(widths[mid[axis]])),)
    pairs = {'ez': (('hy', 0, 1), ('hx', 1, -1)),
             'ex': (('hz', 1, 1), ('hy', 2, -1)),
             'ey': (('hx', 2, 1), ('hz', 0, -1))}
    current = []
    for h_component, back_axis, sign in pairs[component]:
        length_axis = 'xyz'.index(h_component[1])
        c = _port_cells(grid, length_axis, nu)
        p = mid[length_axis]
        alone = not nu or p == 0 and not grid.closes_seam(length_axis)
        width = _metric_scalar(c[p] if alone else (c[p-1]+c[p])*0.5)
        wraps = periodic[back_axis] or grid.shape[back_axis] == 1
        factor = 1
        if not wraps and mid[back_axis] == 0 and f'{"xyz"[back_axis]}_lo' in faces:
            factor = 2
        if not wraps and mid[back_axis] == grid.shape[back_axis]-1 and f'{"xyz"[back_axis]}_hi' in faces:
            factor = 0
        if factor:
            current.append(Node(h_component, *mid, sign*width*factor))
        back = list(mid)
        back[back_axis] -= 1
        if back[back_axis] < 0:
            if periodic[back_axis] or grid.shape[back_axis] == 1:
                back[back_axis] %= grid.shape[back_axis]
            else:
                continue
        current.append(Node(h_component, *back, -sign*width*(2 if factor == 0 else 1)))
    channels = [Channel('V', 'E', v), Channel('I', 'H', tuple(current))]
    if kind == 'wire':
        channels.append(Channel('V_port', 'E', voltage))
    channels.append(Channel('V_ref', 'E', v, sample_stage='pre-injection'))
    channels = [replace(c, nodes=tuple(n for n in c.nodes
                if isinstance(n.weight, Tracer) or n.weight != 0)) for c in channels]
    return Owner(f'port:{port_id}:mode:0', kind, tuple(channels),
                 _phase_values(frequencies), tuple(reference_planes),
                 known_differences=tuple(known_differences), availability=availability)


def waveguide_owners(sim, grid, n_steps, nu):
    from rfx.measurement.waveguide_planes import admit_waveguide_entries
    from rfx.preflight.waveguide import resolve_waveguide_port_freqs
    from rfx.runners.nonuniform import _build_waveguide_port_config_nu
    admit_waveguide_entries(sim)
    result = []
    for i, entry in enumerate(sim._waveguide_ports):
        freqs = jnp.asarray(resolve_waveguide_port_freqs(sim, entry))
        cfgs = (_build_waveguide_port_config_nu(sim, entry, grid, freqs, n_steps) if nu
                else sim._build_waveguide_port_config(entry, grid, freqs, n_steps))
        if hasattr(cfgs, 'normal_axis'):
            cfgs = [cfgs]
        for mode, cfg in enumerate(cfgs):
            result.append(waveguide_owner(grid, cfg, port_id=i, mode_id=mode))
    return result


def waveguide_owner(grid, cfg, *, port_id=0, mode_id=0):
    """Copy the config's mode reference."""
    from rfx.model.waveguide_modes import component_areas
    from rfx.model.waveguide_planes import h_weights
    axis = 'xyz'.index(cfg.normal_axis)
    axes = [a for a in range(3) if a != axis]
    area_u, area_v = (np.asarray(area) for area in component_areas(cfg))
    channels = []
    for label, plane in (('probe', cfg.probe_x), ('ref', cfg.ref_x)):
        below, above = h_weights(cfg, plane)
        for kind, components, profiles, areas in (
                ('E', (cfg.e_u_component, cfg.e_v_component), (cfg.ey_profile, cfg.ez_profile), (area_u, area_v)),
                ('H', (cfg.h_u_component, cfg.h_v_component), (cfg.hy_profile, cfg.hz_profile), (area_v, area_u))):
            nodes = []
            for component, profile, area in zip(components, profiles, areas):
                weighted = np.asarray(profile) * area
                for u, v in np.ndindex(weighted.shape):
                    for p, factor in (((plane, 1.0),) if kind == 'E' else
                                      ((plane-1, below), (plane, above))):
                        idx = [0, 0, 0]
                        idx[axis] = p % grid.shape[axis]
                        idx[axes[0]], idx[axes[1]] = cfg.u_lo+u, cfg.v_lo+v
                        nodes.append(Node(component, *idx, float(weighted[u, v])*factor,
                                          float(area[u, v])))
            channels.append(Channel(f'{"V" if kind == "E" else "I"}_{label}', kind,
                                    tuple(nodes), slot_offset=0,
                                    e_time_offset=0.0, h_time_offset=0.0))
    refs = tuple(ReferencePlane(name, axis, int(index), float(value)) for name, index, value in (
        ('source', cfg.x_index, cfg.source_x_m), ('reference', cfg.ref_x, cfg.reference_x_m),
        ('probe', cfg.probe_x, cfg.probe_x_m)))
    return Owner(f'waveguide_port:{port_id}:mode:{mode_id}', 'waveguide', tuple(channels),
                 _phase_values(cfg.freqs), refs, tuple(cfg.mode_indices),
                 f'{cfg.mode_type}{tuple(cfg.mode_indices)}: config transverse profiles times their component areas',
                 ('every completed step n is written at slot n-1 with its physical leapfrog stamp',))


def _msl_ladder(cells_z, *, prop, width, voltage_indices, centre, ground, trace):
    channels = []
    for number, p in enumerate(voltage_indices):
        nodes = []
        for k in range(ground, trace):
            idx = [0, 0, k]
            idx[prop], idx[width] = int(p), centre
            nodes.append(Node('ez', *idx, float(cells_z[k])))
        channels.append(Channel(f'V:{number}', 'E', tuple(nodes),
                                e_time_offset=0.0, h_time_offset=0.0))
    return channels


def msl_voltage_owner(*, port_id, voltage_indices, centre, ground, trace, cells_z, frequencies):
    """The voltage ladder of an x-directed microstrip line whose calculator reads no current."""
    if trace <= ground:
        raise ValueError(f'MSL port {port_id} has no substrate edge between node {ground} and trace node {trace}')
    return Owner(f'msl_port:{port_id}:mode:0', 'msl',
                 tuple(_msl_ladder(cells_z, prop=0, width=1, voltage_indices=voltage_indices,
                                   centre=centre, ground=ground, trace=trace)),
                 _phase_values(frequencies), mode_profile_reference='V: primal ladder',
                 known_differences=('MSL voltage ladder; no H-current contour',))


def msl_owner(grid, *, port_id, direction, voltage_indices, span, trace_planes,
              h_stencil, frequencies, reference_index=None, nonuniform=False):
    """Describe the calculator's resolved V ladder and closed I contour.

    Arguments are the calculator setup's span, PEC trace planes and H stencil,
    not feed-profile normalization. Indices use the same propagation/width/z
    frame as msl_cross_section_span. No measurement convention is changed.

    The transverse current frame uses the right-handed orders ``(y, z)`` about +x and ``(z, x)`` about +y.
    On a magnetic wall the contour is that of the whole strip, as in ``msl_loop_current``.
    """
    from rfx.sources.msl_port import msl_node_widths
    from rfx.model.graded_admission import refuse_window_cells
    for a in range(3):
        refuse_window_cells(grid, a, slice(None), "waveguide ports MSL owner")
    prop, width = 'xyz'.index(direction[1]), 1 if direction[1] == 'x' else 0
    cells = [np.asarray(host_cells(grid, a, store=True), dtype=float) if nonuniform
             else np.asarray(host_cells(grid, a)) for a in range(3)]
    offset = 0.0
    channels = _msl_ladder(cells[2], prop=prop, width=width, voltage_indices=voltage_indices,
                           centre=span['w_centre'], ground=span['n_lo'], trace=trace_planes[0])
    a, b = ((1, 2) if prop == 0 else (2, 0))
    alo, ahi, blo, bhi = ((span['w_lo'], span['w_hi'], *trace_planes) if prop == 0
                          else (*trace_planes, span['w_lo'], span['w_hi']))
    sign = -1.0 if direction[0] == '+' else 1.0
    half = span.get('half')
    nodes = []
    for p, interpolation in zip(h_stencil['h_indices'], h_stencil['weights']):
        for comp, fixed_axis, fixed, varying_axis, start, stop, s in (
                (a, b, blo-1, a, alo, ahi, 1), (a, b, bhi, a, alo, ahi, -1),
                (b, a, ahi, b, blo, bhi, 1), (b, a, alo-1, b, blo, bhi, -1)):
            lengths = msl_node_widths(cells[comp], start, stop)
            if half is not None and fixed_axis == width:
                if fixed == (span['w_lo'] - 1 if half == 'lo' else span['w_hi']):
                    continue
                lengths = 2.0 * lengths
            elif half is not None:
                lengths = msl_node_widths(cells[comp], start, stop, half)
            for q, length in zip(range(start, stop+1), lengths):
                idx = [0, 0, 0]
                idx[prop], idx[fixed_axis], idx[varying_axis] = int(p), fixed, q
                nodes.append(Node('h'+'xyz'[comp], *idx,
                                  float(sign*s*interpolation*length)))
    channels.append(Channel('I', 'H', tuple(nodes), e_time_offset=offset,
                            h_time_offset=offset))
    refs = [ReferencePlane(f'probe:{i}', prop, int(p), float(grid.node_of(prop, int(p))))
            for i, p in enumerate(voltage_indices)]
    if reference_index is not None:
        refs.append(ReferencePlane('deembedding', prop, int(reference_index),
                                   float(grid.node_of(prop, int(reference_index)))))
    return Owner(f'msl_port:{port_id}:mode:0', 'msl', tuple(channels),
                 _phase_values(frequencies), tuple(refs),
                 mode_profile_reference='V: primal ladder; I: PEC trace planes and H stencil',
                 known_differences=('MSL calculator projector requires PEC trace',))


def coax_owner(grid, *, port_id, plane_indices, center_xy, pin_radius, outer_radius,
               frequencies, reference_index=None, pec_cell_mask=None):
    """Describe the voltage ladders of the existing coax line calculators.

    These calculators fit plane voltages; they do not sample an H current
    contour. Keep that absence explicit instead of inventing a coax I channel.
    The plane indices must come from the selected calculator's setup because
    reflection, two-port and transition calculators choose different planes.
    """
    from rfx.model.graded_grid import NonUniformGrid
    from rfx.model.coax_mesh import CoaxMesh
    if not isinstance(grid, CoaxMesh) and (
            isinstance(grid, NonUniformGrid) or any(not grid.is_constant(a) for a in range(3))):
        raise ValueError('coax calculators require a uniform grid')
    from .coax_voltage import coax_voltage_weights
    channels = tuple(Channel(f'V:{n}', 'E', tuple(Node('ex', i, j, int(p), w)
        for i, j, w in coax_voltage_weights(grid, center_xy=center_xy,
            pec_cell_mask=pec_cell_mask, plane_index=p)),
        e_time_offset=0.0, h_time_offset=0.0) for n, p in enumerate(plane_indices))
    refs = [ReferencePlane(f'probe:{i}', 2, int(p), float(grid.node_of(2, int(p))))
            for i, p in enumerate(plane_indices)]
    if reference_index is not None:
        refs.append(ReferencePlane('deembedding', 2, int(reference_index),
                                   float(grid.node_of(2, int(reference_index)))))
    return Owner(f'coax_port:{port_id}:mode:0', 'coax', channels,
                 _phase_values(frequencies), tuple(refs),
                 mode_profile_reference='positive-x ray, whole Yee edges between realized conductor faces',
                 known_differences=('coax voltage fit; no H-current contour',))


def build_msl_owners(sim, grid, *, frequencies, pec_edges=_UNSET):
    """Build calculator observations from its resolved declarations and grid.

    Uses the calculator's plane-placement and realized-trace setup APIs, with
    no registration or run. An invalid calculator layout raises its setup
    error, even if the same declaration can be used as a run-only feed.
    """
    from rfx.sources.msl_port import (
        msl_port_from_entry, msl_cross_section_span, msl_probe_x_coords_n,
        msl_h_plane_stencil, msl_physical_point, msl_solved_width, _msl_position_to_index,
    )
    from rfx.probes.msl_wave_decomp import realized_trace_planes_on_column
    from rfx.model.graded_grid import NonUniformGrid
    from .plan import _pec_edges
    edges = _pec_edges(sim, grid) if pec_edges is _UNSET else pec_edges
    _concrete_nodes(sim, edges)
    result = []
    for i, entry in enumerate(sim._resolve_msl_probe_entries(grid)):
        port = msl_port_from_entry(entry)
        span = msl_cross_section_span(grid, port, require_contiguous_width=True)
        positions = msl_probe_x_coords_n(grid, port, n_probes=int(entry.n_probes),
                                        n_offset_cells=entry.n_probe_offset,
                                        n_spacing_cells=entry.n_probe_spacing)
        stencil = msl_h_plane_stencil(grid, port, positions[0])
        column = tuple(span['i_feed'] if a == span['prop_idx'] else span['w_centre']
                       for a in range(3) if a != span['normal_idx'])
        trace = realized_trace_planes_on_column(edges, span['normal_idx'], column,
                                                span['n_hi'], periodic=sim._periodic_flags(), line=span['prop_idx'],
                                                magnetic=sim._boundary_spec.pmc_faces())
        if trace[0] is None:
            raise ValueError(f'MSL port {i} has no realized PEC trace for measurement')
        indices = tuple(int(_msl_position_to_index(grid, msl_physical_point(
            port.direction, p, msl_solved_width(grid, port)[0], port.z_lo))[span['prop_idx']]) for p in positions)
        result.append(msl_owner(grid, port_id=i, direction=port.direction,
                                voltage_indices=indices, span=span, trace_planes=trace,
                                h_stencil=stencil, frequencies=frequencies,
                                nonuniform=isinstance(grid, NonUniformGrid)))
    return tuple(result)
