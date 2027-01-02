"""The public referee model's production section, captured without S assembly."""

import numpy as np
from dataclasses import replace

from rfx.measurement._msl_section_model import captured_call
from rfx.sources.msl_port import msl_port_from_entry, msl_probe_x_coords_n, msl_h_plane_stencil
from tests.unit.autodiff.test_msl_ad_fd_converged import _build_msl_sim


FREQUENCIES = np.linspace(.5e9, 5e9, 8)


def referee_section(*, conductivity=None):
    sim = _build_msl_sim()
    if conductivity is not None:
        sim._materials['ro4350b'] = replace(sim._materials['ro4350b'], sigma=conductivity)
    section = captured_section(sim)
    assert section.eps.shape[1:] == (53, 18)
    return section


def captured_section(sim):
    """The first microstrip port's section as one step of ``sim`` realizes it."""
    grid = sim._build_realized_grid()
    entries = sim._resolve_msl_probe_entries(grid)
    ports = [msl_port_from_entry(entry) for entry in entries]
    probes = [msl_probe_x_coords_n(grid, port, n_probes=entry.n_probes,
                                   n_offset_cells=entry.n_probe_offset,
                                   n_spacing_cells=entry.n_probe_spacing) for entry, port in zip(entries, ports)]
    stencils = [msl_h_plane_stencil(grid, port, coordinates[0]) for port, coordinates in zip(ports, probes)]
    _, sections = captured_call(sim, sim.run, section_request=(entries, probes, stencils),
                                n_steps=1, compute_s_params=False)
    return sections[0]
