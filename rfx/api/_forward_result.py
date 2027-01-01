"""ForwardResult assembly shared by the two nonuniform API lanes."""


def pack_nu_forward_result(
    *,
    diagnostics=(),
    time_series,
    snapshots=None,
    energy_windows=None,
    snapshot_axes=None,
    grid,
    ntff_data=None,
    ntff_box=None,
    s_params=None,
    freqs=None,
    dft_planes=None,
    flux_monitors=None,
    waveguide_ports=None,
    waveguide_sparams=None,
    wire_port_sparams=None,
    lumped_port_sparams=None,
    sparam_time_records=None,
    sparam_read_ids=None,
    dft_time_records=None,
    dt=None,
    current_moment_data=None,
    current_moment_monitor=None,
    realized_geometry=None,
    settling_echo_bound=None,
    coax_port_metadata=None,
):
    """Assemble the minimal ``ForwardResult`` for both NU forward lanes.

    The single-device (:meth:`_forward_nonuniform_from_materials`) and
    distributed (:meth:`_forward_distributed_nonuniform_from_materials`)
    lanes are a hand-maintained mirror pair whose only shared concern is
    this final ``ForwardResult`` assembly. Each lane extracts its own
    per-lane field values (the single-device lane reads a ``Result``
    object; the distributed lane reads a runner dict and forces the
    unsupported observables to ``None``) and passes them here as explicit
    parameters — there is no closure capture of caller locals, matching
    the W6.1 ``_StepContext`` / W6.6 builder precedents. Centralising the
    constructor keeps the two lanes' output schema from drifting apart.

    Both device paths publish wire and lumped ``(meta, accs)`` pairs in
    separate fields, or ``None`` for a kind with no spectra.
    """
    from rfx.api._spec import ForwardResult
    if realized_geometry is None:
        from rfx.model.realization_transport import take_forward_geometry
        realized_geometry = take_forward_geometry(grid)
    return ForwardResult(
        settling_echo_bound=settling_echo_bound,
        realized_geometry=realized_geometry,
        diagnostics=diagnostics,
        time_series=time_series,
        energy_windows=energy_windows,
        snapshots=snapshots, snapshot_axes=snapshot_axes,
        ntff_data=ntff_data,
        ntff_box=ntff_box,
        grid=grid,
        s_params=s_params,
        freqs=freqs,
        dft_planes=dft_planes,
        flux_monitors=flux_monitors,
        waveguide_ports=waveguide_ports,
        waveguide_sparams=waveguide_sparams,
        wire_port_sparams=wire_port_sparams,
        lumped_port_sparams=lumped_port_sparams,
        sparam_time_records=sparam_time_records,
        sparam_read_ids=sparam_read_ids,
        coax_port_metadata=coax_port_metadata,
        dft_time_records=dft_time_records,
        dt=dt,
        current_moment_data=current_moment_data,
        current_moment_monitor=current_moment_monitor,
    )


def pack_uniform_forward_result(sim, grid, result, *, diagnostics, s_params, freqs,
                                current_moment_monitor, realized_geometry=None, settling_echo_bound=None,
                                coax_port_metadata=None):
    """Assemble the uniform forward lane's ``ForwardResult`` from its scan result.

    Plane probes and DFT time records are keyed by the names they were
    registered with, as on ``run()``; declared flux monitors and waveguide
    ports go through the measurement layer's one packaging.
    """
    from rfx.api._spec import ForwardResult
    from rfx.measurement import package_declared_measurements
    from rfx.measurement.plane_records import named_plane_records
    planes = getattr(result, "dft_planes", None)
    return ForwardResult(
        settling_echo_bound=settling_echo_bound,
        realized_geometry=realized_geometry,
        diagnostics=diagnostics,
        time_series=result.time_series,
        energy_windows=getattr(result, 'energy_windows', None),
        snapshots=result.snapshots, snapshot_axes=result.snapshot_axes,
        coax_port_metadata=coax_port_metadata,
        ntff_data=result.ntff_data,
        ntff_box=result.ntff_box,
        grid=result.grid,
        s_params=s_params,
        freqs=freqs,
        lumped_port_sparams=result.lumped_port_sparams,
        sparam_time_records=result.sparam_time_records,
        dft_time_records=named_plane_records(sim, result.dft_time_records),
        wire_port_sparams=result.wire_port_sparams,
        dft_planes=({entry.name: probe for entry, probe in zip(sim._dft_planes, planes)}
                    if sim._dft_planes and planes else None),
        **package_declared_measurements(
            sim, grid, entry="forward()", flux_monitors=result.flux_monitors or (),
            waveguide_cfgs=result.waveguide_ports or ()),
        dt=result.dt,
        current_moment_data=result.current_moment_data,
        current_moment_monitor=current_moment_monitor,
        adjoint_settling=result.adjoint_settling,
    )
