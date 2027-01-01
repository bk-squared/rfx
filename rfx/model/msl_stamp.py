"""Whole-grid microstrip realization, before any slab owns an update."""

from typing import Any, NamedTuple

import jax.numpy as jnp
import numpy as np

from rfx._internal._precision import resolve_coefficient_dtype


class MSLRealization(NamedTuple):
    materials: object
    materials_drive: object
    conductors: object
    drives: list


def realize_msl_ports(sim, grid, materials, conductors, *, eps_source,
                      stamp_drive_materials, edge_release, eigenmode,
                      geometry_edges, sources=None, n_steps=None):
    """Validate, profile, stamp, release, then defer electric drives.

    ``eps_source`` is the path's concrete fixture permittivity;
    ``stamp_drive_materials`` is the graded drive copy, or None;
    ``edge_release`` selects run, uniform forward, or graded forward release; ``eigenmode`` names
    the caller for the multi-device refusal. Drives retain declaration
    and stamp order and contain (cell, component, waveform, sigma, field).
    """
    from rfx.model.conductors import clear_conductor_edges, forward_port_stage
    from rfx.sources.msl_port import (
        _msl_yz_cells, compute_msl_mode_profile, make_msl_port_sources,
        msl_cell, msl_cross_section_span, msl_normal_component,
        msl_port_from_entry, setup_msl_port, validate_msl_port_geometry,
    )

    drives: list[tuple[Any, str, Any, Any, Any]] = []
    for index, entry in enumerate(sim._msl_ports):
        port = msl_port_from_entry(entry)
        validate_msl_port_geometry(
            grid, port, pec_edge_masks=geometry_edges, conductors=conductors,
            periodic=sim._periodic_flags(),
            pec_faces=sim._boundary_spec.pec_faces(), name=entry.name)
        mode = entry.mode
        if mode == "eigenmode":
            raise NotImplementedError(
                f"{eigenmode} refuses microstrip mode='eigenmode': "
                "the transverse current sheet requires one device.")
        profile = None
        if mode == "laplace":
            span = msl_cross_section_span(grid, port)
            cell = msl_cell(entry.direction, span['i_board'], span['w_substrate'],
                            (span['n_lo'] + span['n_hi']) // 2)
            from rfx.model.msl_mesh import msl_launch_permittivity
            eps = (float(entry.eps_r_sub) if entry.eps_r_sub is not None
                   else msl_launch_permittivity(entry, eps_source[cell]))
            profile = compute_msl_mode_profile(grid, port, eps)
        elif mode != "uniform":
            raise ValueError(f"Unsupported microstrip mode: {mode!r}")
        materials = setup_msl_port(grid, port, materials, mode_profile=profile)
        if stamp_drive_materials is not None:
            stamp_drive_materials = setup_msl_port(
                grid, port, stamp_drive_materials, mode_profile=profile)
        cells = list(_msl_yz_cells(grid, port))
        if edge_release == "forward_uniform":
            conductors, _, _ = forward_port_stage(
                conductors, cells, msl_normal_component(port), f"msl_port[{index}]",
                port_kind="microstrip", skip_empty=True, released_edges=cells)
        elif edge_release in ("run", "forward_graded"):
            conductors = clear_conductor_edges(
                conductors, cells, component=msl_normal_component(port),
                entity_id=f"msl_port[{index}]", port_kind="microstrip",
                released_edges=cells)
        else:
            raise ValueError(f"Unsupported microstrip edge release: {edge_release!r}")
        if entry.excite and entry.waveform is not None:
            drives.extend((cell, "ez", entry.waveform, sigma, field)
                          for cell, (sigma, field) in port._drive_stamps.items())
            if sources is not None:
                sources.defer(make_msl_port_sources, grid, port,
                              n_steps=n_steps, mode_profile=profile,
                              dtype=resolve_coefficient_dtype(sim._precision))
    return MSLRealization(materials, stamp_drive_materials, conductors, drives)


LAUNCH_DELAYS = (0.125, 0.3, 0.5, 0.7, 0.9, 1.2, 1.7, 2.5, 4, 6)
"""Delays of the mode launch in periods of ``freq_max``. The short ones shape the top of the band. The long ones follow
the absorber cells beside the line, whose stretch has corners from about 1 GHz up. The drive ends the longest after its
waveform. Delays much closer than these make currents hundreds of times the line's own that cancel only in part in
float32."""


def launch_lags(dt, freq_max):
    """The delays as whole time steps, each once."""
    return np.unique([max(1, round(delay / (freq_max * dt))) for delay in LAUNCH_DELAYS])


def launch_waves(samples, dt, freq_max):
    """The drive, then its change over each delay: no sample depends on a later one, so a shorter record is a prefix."""
    yield samples
    count = len(samples)
    for lag in launch_lags(dt, freq_max):
        held = min(int(lag), count)
        yield samples - jnp.concatenate((jnp.zeros(held, samples.dtype), samples[:count - held]))
