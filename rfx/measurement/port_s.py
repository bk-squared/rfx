"""Port S extraction from one production record on either mesh."""

import jax.numpy as jnp


def main_record_port_s(sim, result, *, compute_s_params, s_param_freqs, off_record):
    """Use the uniform run entry's single-port main-record rule, or defer to a drive scan."""
    import numpy as np
    from rfx.sparams._record_selection import read_ids

    lumped_ports = [pe for pe in sim._ports if pe.is_port and pe.extent is None]
    wire_ports = [pe for pe in sim._ports if pe.is_port and pe.extent is not None]
    _single_lumped_main_record = (
        compute_s_params
        and len(sim._ports) == 1
        and len(lumped_ports) == 1
        and sim._ports[0].excite
        and off_record is None
        and bool(getattr(result, 'lumped_port_sparams', None))
    )
    _single_wire_fastpath = (
        compute_s_params
        and wire_ports
        and not lumped_ports
        and len(wire_ports) == 1
        and bool(result.wire_port_sparams)
    )
    if _single_lumped_main_record or _single_wire_fastpath:
        pairs = result.lumped_port_sparams if _single_lumped_main_record else result.wire_port_sparams
        from rfx.core.jax_utils import is_tracer
        if any(is_tracer(channel) for _, channels in pairs for channel in channels):
            raise NotImplementedError(
                "run() cannot assemble port S-parameters inside a user jax.jit; "
                "use forward() with port_s11_freqs or call run() directly (plain call).")
    if _single_lumped_main_record:
        s_params = np.asarray(port_s_from_record(
            [channels for _, channels in pairs], [meta for meta, _ in pairs],
            dt=result.dt, wire_mode=False))
        freqs = np.asarray(s_param_freqs if s_param_freqs is not None
                           else pairs[0][0].freqs)
    elif _single_wire_fastpath:
        s_params = np.asarray(port_s_from_record(
            [channels for _, channels in pairs], [meta for meta, _ in pairs],
            dt=result.dt, wire_mode=True))
        freqs = np.asarray(s_param_freqs if s_param_freqs is not None
                           else pairs[0][0].freqs)
    else:
        return None
    return s_params, freqs, read_ids(result.sparam_time_records)


def port_s_from_record(channels, metas, *, wire_mode, dt, freqs=None):
    """Return (receive, drive, frequency); unmeasured drive columns are NaN.

    Uniform metadata are port specs and carry the bins; graded metadata use
    _build_wp_meta's slots and take ``freqs``. Each port gives the voltage
    over its whole gap: channel V_port when the record holds wires, else V.
    A uniform lumped port's record ends before V_port: its one cell is the gap.
    """
    from rfx.measurement.port_s_contract import require_driven_record_s
    from rfx.measurement.port_waves import (
        mid_step_average, port_metadata, power_wave_column, source_spectrum,
    )

    channels, metas = tuple(channels), tuple(metas)
    ports = [port_metadata(meta) for meta in metas]
    driven = [k for k, (_, excite, _) in enumerate(ports) if excite]
    if len(driven) > 1:
        raise NotImplementedError(
            "Port S extraction requires at most one driven port per record.")
    require_driven_record_s(excite for _, excite, _ in ports)
    d, = driven
    bins = metas[0].freqs if freqs is None else freqs
    voltages = jnp.stack([jnp.asarray(ch[3 if wire_mode and len(ch) > 3 else 0]) for ch in channels])
    voltages = voltages.astype(jnp.result_type(voltages, jnp.complex64))
    column = power_wave_column(
        voltages, source_spectrum(ports[d][2], bins, dt, voltages.dtype),
        [impedance for impedance, _, _ in ports], d, mid_step_average(bins, dt))
    missing = jnp.asarray(complex(float("nan"), float("nan")), dtype=column.dtype)
    return jnp.full((len(ports), *column.shape), missing).at[:, d].set(column)


def observed_port_s(s_params, pairs):
    """Select measured columns for health checks on one-record S outputs."""
    indices = [k for k, (meta, _) in enumerate(pairs)
               if (meta.excite if hasattr(meta, "impedance") else meta[7])]
    return s_params[:, indices, :] if indices else s_params


def assemble_graded_ports_result(wire_sparams, wp_meta, records, request, *, dt, n_steps=None):
    """Package the same in-loop port spectra and named records on graded lanes.

    ``n_steps`` is the record's length when it ended before the planned one.
    """
    import jax
    import numpy as np
    from rfx.measurement.time_records import from_owners
    from rfx.sparams._record_selection import SReadPorts
    context = request.context
    result = {}
    if context.use_wire_ports and wire_sparams is not None:
        from rfx.measurement.port_records import recorded_drive
        freqs = context.sp_freqs
        wp_meta = [recorded_drive(meta, n_steps) for meta in wp_meta]
        result['s_param_freqs'] = freqs if isinstance(freqs, jax.core.Tracer) else np.array(freqs)
        result['wire_sparams_raw'] = wire_sparams
        result['wire_sparams_meta'] = tuple(wp_meta)
        from rfx.measurement.port_records import pack_port_records
        kinds = (tuple(request.port_owners[i].kind for i in request.port_acc_indices)
                 if request.port_acc_indices else tuple(p['kind'] for p in context.wire_ports))
        result['s_params'] = (port_s_from_record(
            wire_sparams, wp_meta, wire_mode=any(kind == 'wire' for kind in kinds),
            dt=dt, freqs=context.sp_freqs)
            if any(meta[7] for meta in wp_meta)
            and getattr(context, '_record_port_s', True)
            and all(p.get('record_s', True) for p in getattr(context, 'wire_ports', ())) else None)
        result['wire_port_sparams'], result['lumped_port_sparams'] = pack_port_records(
            kinds, wire_sparams, wp_meta, graded=True, freqs=context.sp_freqs)
    result['sparam_time_records'] = from_owners(records, request.port_owners)
    result['sparam_read_ids'] = SReadPorts(tuple(
        request.port_owners[i].id for i in request.port_acc_indices)
        if result.get('s_params') is not None else ())
    return result
