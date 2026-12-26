"""Assemble graded lumped and wire ports before source realization."""

from __future__ import annotations

from typing import NamedTuple

import jax
import numpy as np

from rfx._internal._grid_metric import field_index
from rfx._traced_refusal import TracedStructureRefusal
from rfx.boundaries.pec import edge_is_pec as _edge_is_pec
from rfx.core.jax_utils import is_tracer
from rfx.core.yee import MaterialArrays
from rfx.model.conductors import lumped_port_stage, publish_port_release
from rfx.model.graded_grid import e_node_dual_spacing_at, position_to_index
from rfx.sources.sources import stamp_lumped_sigma as _stamp_lumped_sigma


class GradedPorts(NamedTuple):
    """Realized loads, conductors, indexed drives, and ordered V/I specs.

    Each drive is ``(port_index, (cell, component, waveform, sigma_port,
    unit_field))``. Its waveform is the declared excitation; the caller
    realizes it against the final materials when resolving its source queue.
    """

    materials: MaterialArrays
    materials_drive: MaterialArrays
    conductors: object
    drives: list
    port_specs: list


class TracedWireLiveCellsError(TracedStructureRefusal, jax.errors.TracerArrayConversionError):
    """Named host-read refusal compatible with the optimizer's eager fallback."""

    def __init__(self, message):
        TracedStructureRefusal.__init__(self, message)


def port_metric_axes(grid):
    """The three cell-size arrays a port sizes itself on, each with a flag
    saying whether it has a host value.

    Returns ``((dx, x_host), (dy, y_host), (dz, z_host))``.

    A CONCRETE x/y axis comes back as the float64 host copy — the same
    numbers :func:`_build_wp_meta` reads — so the termination conductance,
    the Ampere-loop weights and the gap-voltage line integral are sized on
    one set of numbers rather than three roundings of it. z is never
    converted: ``grid.dz`` is already the float32 array both sites index,
    and a float64 round trip would move the last bits of every shipped
    non-uniform port.

    A TRACED axis comes back untouched, so the cell sizes at the port's own
    cells keep their gradient. That is the whole point: when the mesh is the
    design variable, the port's cells change size with the deformation, and
    a port sized on a host copy of the nominal mesh drops that term out of
    the derivative while the physics keeps it.
    """
    dx_arr = grid.dx_arr
    dy_arr = grid.dy_arr
    x_traced, y_traced = is_tracer(dx_arr), is_tracer(dy_arr)
    return (
        (dx_arr if x_traced else np.asarray(dx_arr, dtype=np.float64),
         not x_traced),
        (dy_arr if y_traced else np.asarray(dy_arr, dtype=np.float64),
         not y_traced),
        (grid.dz, not is_tracer(grid.dz)),
    )


def port_metric(value, host):
    """``float(value)`` on an axis with a host value, the tracer itself
    otherwise. Keeps the concrete spelling byte-for-byte what it was."""
    return float(value) if host else value


def assemble_graded_ports(sim, grid, materials, materials_drive, conductors, *,
                          pec_edge_masks, sizing_n, lane, s_param_freqs, compute_s_params=None, msl=False, msl_drawn_eps=None, n_warmup=0):
    """Stamp positive-impedance ports without owning the source queue.

    Liveness precedes each port's release. Only lumped releases advance the
    masks read by subsequent ports, preserving the runner's existing order.
    The injected source tables stay deferred in the caller until all material
    stamps have been applied; each driven port's spec carries the
    recipe of its source voltage over ``sizing_n`` steps, from which S is formed.

    Port conductance uses primal spacing along the electric edge and dual spacings across its transverse face.
    """
    msl_geometry_edges = pec_edge_masks
    drives = []
    wire_port_specs = []
    lumped_port_specs = []

    from rfx._internal._precision import resolve_coefficient_dtype, resolve_field_dtype
    from rfx.sources._sampling import field_time_step
    from rfx.sources.port_drive import DriveRecipe
    drive_dt = field_time_step(grid.dt, resolve_field_dtype(sim._precision))
    reads_terminals = getattr(sim, "_terminal_preparation", None) is not None

    def port_source(pe):
        return (DriveRecipe(pe.waveform, drive_dt, sizing_n, resolve_coefficient_dtype(sim._precision),
                            n_warmup)
                if pe.excite and not reads_terminals else None)

    dom_lx = float(sim._domain[0])
    dom_ly = float(sim._domain[1])

    def _auto_direction(position) -> str:
        """Pick the outward-normal direction (+x/-x/+y/-y) of the port
        by finding the smallest *relative* distance to a boundary
        face. Relative (not absolute) distance avoids the trap where
        a short domain extent makes a completely-centered port appear
        "close" to its narrow-axis boundary.
        """
        x, y, _z = position
        rel = {
            "-x": float(x) / max(dom_lx, 1e-30),
            "+x": float(dom_lx - x) / max(dom_lx, 1e-30),
            "-y": float(y) / max(dom_ly, 1e-30),
            "+y": float(dom_ly - y) / max(dom_ly, 1e-30),
        }
        return min(rel, key=rel.get)

    for _port_index, pe in enumerate(sim._ports):
        if pe.is_soft_source:
            continue
        idx = (position_to_index(grid, pe.position) if getattr(pe, "extent", None) is not None
               else field_index(grid, pe.position, pe.component))
        if pe.extent is not None:
            axis_map = {"ex": 0, "ey": 1, "ez": 2}
            axis = axis_map[pe.component]
            end_pos = list(pe.position)
            end_pos[axis] += pe.extent
            from rfx._internal._periodic import interval_indices
            idx, idx_end = interval_indices(grid, pe.position, tuple(end_pos))
            lo_k = min(idx[axis], idx_end[axis])
            hi_k = max(idx[axis], idx_end[axis])

            from rfx.sources.sources import wire_port_edge_span
            _first_k, _last_k = wire_port_edge_span(
                grid, axis, lo_k, hi_k,
                float(pe.position[axis]), float(end_pos[axis]))
            wire_cells = list(range(_first_k, _last_k + 1))

            _cells_ijk = []
            for k in wire_cells:
                cell = list(idx)
                cell[axis] = k
                _cells_ijk.append(tuple(cell))
            if pec_edge_masks is not None:
                if any(isinstance(mask, jax.core.Tracer)
                       for mask in jax.tree.leaves(pec_edge_masks)):
                    raise TracedWireLiveCellsError(
                        "A graded wire port beside a conductor cannot choose "
                        "live cells from traced PEC edge masks. Use a concrete "
                        "mesh, or eager jax.jvp/jax.grad. For optimization, "
                        "use optimize(jit=False) to select the eager route.")
                live_flags = [
                    not _edge_is_pec(pec_edge_masks, pe.component,
                                     c[0], c[1], c[2])
                    for c in _cells_ijk]
            else:
                live_flags = [True] * len(_cells_ijk)
            n_live = sum(live_flags)
            if n_live == 0:
                raise ValueError(
                    f"WirePort at {pe.position} ({pe.component}, extent "
                    f"{pe.extent}): all {len(_cells_ijk)} extent cells land "
                    "inside PEC geometry, so the port has no live cell to "
                    "terminate or drive. Shorten the extent or "
                    "move the port so at least one cell center sits outside "
                    "PEC."
                )

            (_dx_np, _x_host), (_dy_np, _y_host), (_dz_m, _z_host) = \
                port_metric_axes(grid)
            drive_stamps = {}
            for (ci, cj, ck), live in zip(_cells_ijk, live_flags):
                dxi = port_metric(_dx_np[ci], _x_host)
                dyj = port_metric(_dy_np[cj], _y_host)
                dual_xi = port_metric(
                    e_node_dual_spacing_at(_dx_np, ci), _x_host)
                dual_yj = port_metric(
                    e_node_dual_spacing_at(_dy_np, cj), _y_host)
                dual_zk = port_metric(
                    e_node_dual_spacing_at(_dz_m, ck), _z_host)
                if live:
                    if axis == 2:
                        d_cell = port_metric(_dz_m[ck], _z_host)
                        dp1, dp2 = dual_xi, dual_yj
                    elif axis == 1:
                        d_cell = dyj
                        dp1, dp2 = dual_xi, dual_zk
                    else:
                        d_cell = dxi
                        dp1, dp2 = dual_yj, dual_zk
                    sigma_port = n_live * d_cell / (pe.impedance * dp1 * dp2)
                    drive_stamps[(ci, cj, ck)] = (sigma_port, 1 / (n_live * d_cell))
                    materials = _stamp_lumped_sigma(
                        materials, (ci, cj, ck), sigma_port, pe.component)
                    materials_drive = _stamp_lumped_sigma(
                        materials_drive, (ci, cj, ck), sigma_port, pe.component)
                    observer = getattr(sim, "_terminal_preparation", None)
                    if observer is not None:
                        observer.stamped(f"port[{_port_index}]", grid, materials,
                            (ci, cj, ck), pe.component, sigma_port,
                            "assemble_graded_ports wire", metrics=(d_cell, dp1, dp2),
                            aggregate_only=True)

            _live_cells = tuple(
                c for c, live in zip(_cells_ijk, live_flags) if live)
            conductors = publish_port_release(conductors, _live_cells,
                component=pe.component, entity_id=f"port[{_port_index}]", kind="wire")
            mid_cell = list(_live_cells[len(_live_cells) // 2])

            if pe.radius is not None:
                from rfx.sources.wire_radius import stamp_wire_radius, require_radius_pole_clearance
                require_radius_pole_clearance(
                    sim, grid, pe.component, _live_cells, port=f"port[{_port_index}]")
                materials = stamp_wire_radius(
                    grid, materials, pe.component, pe.radius, _live_cells, pole_clearance=True,
                    port=f"port[{_port_index}]")
                materials_drive = stamp_wire_radius(
                    grid, materials_drive, pe.component, pe.radius, _live_cells, pole_clearance=True,
                    port=f"port[{_port_index}]")

            if pe.excite:
                for cell_ijk, live in zip(_cells_ijk, live_flags):
                    if not live:
                        continue
                    drives.append((_port_index, (
                        cell_ijk, pe.component, pe.waveform,
                        drive_stamps[tuple(cell_ijk)][0],
                        drive_stamps[tuple(cell_ijk)][1])))

            port_direction = pe.direction or _auto_direction(pe.position)
            wire_port_specs.append({
                'mid_i': mid_cell[0], 'mid_j': mid_cell[1],
                'mid_k': mid_cell[2],
                'component': pe.component,
                'impedance': pe.impedance,
                'excite': bool(pe.excite),
                'direction': port_direction,
                'live_cells': _live_cells,
                'n_live': int(n_live),
                'source': port_source(pe),
                'kind': 'wire', 'port_id': _port_index,
            })
        else:
            i, j, k = idx
            (_dx_np, _x_host), (_dy_np, _y_host), (_dz_m, _z_host) = \
                port_metric_axes(grid)
            dxi = port_metric(_dx_np[i], _x_host)
            dyj = port_metric(_dy_np[j], _y_host)
            dual_xi = port_metric(e_node_dual_spacing_at(_dx_np, i), _x_host)
            dual_yj = port_metric(e_node_dual_spacing_at(_dy_np, j), _y_host)
            dual_zk = port_metric(e_node_dual_spacing_at(_dz_m, k), _z_host)
            axis_map = {"ex": 0, "ey": 1, "ez": 2}
            port_axis = axis_map[pe.component]
            if port_axis == 2:
                d_parallel = port_metric(_dz_m[k], _z_host)
                d_perp1, d_perp2 = dual_xi, dual_yj
            elif port_axis == 1:
                d_parallel = dyj
                d_perp1, d_perp2 = dual_xi, dual_zk
            else:
                d_parallel = dxi
                d_perp1, d_perp2 = dual_yj, dual_zk
            sigma_port = d_parallel / (pe.impedance * d_perp1 * d_perp2)
            observer = getattr(sim, "_terminal_preparation", None)
            materials = _stamp_lumped_sigma(
                materials, (i, j, k), sigma_port, pe.component)
            materials_drive = _stamp_lumped_sigma(
                materials_drive, (i, j, k), sigma_port, pe.component)
            if observer is not None:
                observer.stamped(f"port[{_port_index}]", grid, materials, idx,
                    pe.component, sigma_port, "assemble_graded_ports",
                    metrics=(d_parallel, d_perp1, d_perp2))
            conductors = lumped_port_stage(conductors, pe, f"port[{_port_index}]")
            pec_edge_masks = conductors.pec_edges
            if pe.excite:
                drives.append((_port_index, (
                    idx, pe.component, pe.waveform, sigma_port, 1 / d_parallel)))

            from rfx.measurement.port_s_contract import passive_record_diagnostic
            lumped_port_specs.append({
                'mid_i': i, 'mid_j': j, 'mid_k': k,
                'component': pe.component,
                'impedance': pe.impedance,
                'excite': bool(pe.excite),
                'direction': pe.direction or _auto_direction(pe.position),
                'live_cells': ((i, j, k),),
                'n_live': 1,
                'source': port_source(pe),
                'kind': 'lumped', 'port_id': _port_index,
                'record_only': not (s_param_freqs is not None or (lane == 'run_nonuniform' and (
                    compute_s_params is True or passive_record_diagnostic(sim)))),
            })

    if msl and sim._msl_ports:
        from rfx.model.msl_stamp import realize_msl_ports
        realized = realize_msl_ports(sim, grid, materials, conductors,
            eps_source=materials_drive.eps_r if msl_drawn_eps is None else msl_drawn_eps,
            stamp_drive_materials=materials_drive,
            edge_release="forward_graded" if lane == "fwd_nonuniform" else "run",
            eigenmode=lane,
            geometry_edges=msl_geometry_edges)
        materials, materials_drive, conductors = realized[:3]
        drives.extend((len(sim._ports), drive) for drive in realized.drives)

    wire_port_specs.extend(lumped_port_specs)

    return GradedPorts(materials, materials_drive, conductors, drives, wire_port_specs)
