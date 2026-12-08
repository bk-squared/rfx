"""Recorded coax one-port drive and its two-port-compatible settling witness."""

import numpy as np


def run_reflection_record(grid, materials, n_steps, *, spec, conductors, cpml_axes,
                          planes, probes_z, center_xy, a, b, eps_scale, freqs, freq_max):
    """Return the unchanged runner result plus one settling value and witness."""
    from rfx.simulation import run as _run, ProbeSpec
    from rfx.measurement.calculator_plan import calculator_plan, coax_plane_voltages
    from rfx.measurement.ports import coax_owner

    dz = float(grid.dx)
    witness_probes = [ProbeSpec(
        i=int(round((center_xy[0] + 0.5 * (a + b)) / dz)) + int(grid.pad_x_lo),
        j=int(round(center_xy[1] / dz)) + int(grid.pad_y_lo),
        k=int(probes_z[len(probes_z) // 2]), component="ex",
    )]
    measurement_kwargs = {}
    if eps_scale is None:
        owner = coax_owner(
            grid, port_id=0, plane_indices=probes_z, center_xy=center_xy,
            pin_radius=a, outer_radius=b, frequencies=freqs,
            pec_cell_mask=conductors.pec_cells)
        measurement_kwargs["measurement"] = calculator_plan(
            grid, int(n_steps), probes=witness_probes, planes=planes,
            extra_owners=(owner,))
    result = _run(
        grid, materials, int(n_steps), boundary="cpml", cpml_axes=cpml_axes,
        sources=list(spec.electric_sources), mag_sources=list(spec.magnetic_sources),
        probes=witness_probes, dft_planes=planes, record_dft=False,
        pec_edge_masks=conductors.pec_edges,
        return_state=False, **measurement_kwargs,
    )
    if result.dft_planes is None:
        raise RuntimeError("compute_coaxial_line_reflection(): runner returned no DFT planes")

    settling_db = float("nan")
    settling_witness = {"status": "undetermined", "reason": "traced or unavailable S channels"}
    if eps_scale is None:
        ts = np.asarray(result.time_series)
        if ts.ndim == 2 and ts.shape[1] == len(witness_probes):
            voltages = coax_plane_voltages(result, owner)
            channels = [(f"coax/plane{pi}/V", voltages[:, pi])
                        for pi in range(len(probes_z))] if voltages is not None else []
            if channels:
                channels.extend((f"probe{i}", ts[:, i]) for i in range(ts.shape[1]))
            from rfx.measurement._calculator_record_end import calculator_record_request
            settling_witness = calculator_record_request(
                result, grid, n_steps, sources=spec.electric_sources, mag_sources=spec.magnetic_sources,
                owner=owner, channels=channels, probes=witness_probes, planes=(),
                groups={**{f"coax/plane{pi}/V": "coax/V" for pi in range(len(probes_z))},
                        **{f"probe{i}": probe.component for i, probe in enumerate(witness_probes)}},
                freqs=freqs, freq_max=freq_max, materials=materials)
    return result, settling_db, settling_witness
