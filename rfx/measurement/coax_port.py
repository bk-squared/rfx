"""Coax voltage spectra, reference-plane reflection and record witnesses."""
import jax
import jax.numpy as jnp
import numpy as np

from rfx.model.coax_mesh import feed_mesh
from rfx.measurement.dft import compensated_add


def port_owner(sim, grid, conductors, frequencies):
    from rfx.model.coax_line import coax_port_layout
    from .ports import coax_owner
    port = sim._coaxial_ports[0]
    grid = feed_mesh(grid, port)
    refuse_bins_outside_band(frequencies, port.freq_min, sim._freq_max)
    release = getattr(conductors, 'coax_bore_release', None)
    layout = release.layout if release is not None else coax_port_layout(
        grid, port, absorber_pads=tuple(getattr(grid, f'pad_{a}_{s}')
            for a in 'xyz' for s in ('lo', 'hi')), ntff=sim._ntff, freq_max=sim._freq_max)
    return coax_owner(grid, port_id=0, plane_indices=layout.plane_indices,
        center_xy=port.position[:2], pin_radius=port.pin_radius,
        outer_radius=port.outer_radius, frequencies=() if frequencies is None else frequencies,
        reference_index=layout.reference_index, pec_cell_mask=_line_metal(conductors))


def _line_metal(conductors):
    """The metal the voltage planes cross; traced user metal never enters the cleared bore."""
    from rfx.core.jax_utils import is_tracer
    if not is_tracer(conductors.pec_cells):
        return conductors.pec_cells
    return np.logical_or.reduce([np.asarray(e.cells, dtype=bool) for e in conductors.stamped_entities
                                 if e.kind != 'material'])


def init_coax_records(carry, plan, n_steps):
    owners = tuple(o for o in plan.owners if o.kind == 'coax' and o.channels) if plan else ()
    if not owners:
        return
    owner, = owners
    dtype = carry['fdtd'].ex.dtype
    from rfx.model.host_assembly import commit_to_device, target_device_scope
    with target_device_scope(carry) as target:
        carry['coax_sparam_accs'] = commit_to_device(
            jnp.zeros((len(owner.channels), len(owner.frequencies)),
                      dtype=jnp.result_type(dtype, jnp.complex64)), target)
        carry['_coax_sparam_comp'] = commit_to_device(
            jnp.zeros_like(carry['coax_sparam_accs']), target)
        carry['coax_time_records'] = commit_to_device(
            jnp.zeros((n_steps, len(owner.channels)), dtype=dtype), target)


def _coax_dft_term(volts, phase):
    """Form the original plane-major voltage term."""
    return volts[:, None] * phase[None, :]


def update_coax(carry, state, step, dt, table, freqs):
    from .projector import project
    from rfx.core.dft_utils import port_dft_phase
    volts = project(state, table)
    acc = carry['coax_sparam_accs']
    phase = port_dft_phase(step, freqs, dt, dtype=acc.dtype)
    total, comp = compensated_add(acc, carry['_coax_sparam_comp'],
                                  _coax_dft_term(volts, phase))
    return dict(coax_sparam_accs=total, _coax_sparam_comp=comp,
                coax_time_records=carry['coax_time_records'].at[step].set(volts))


def coax_records(carry, plan, n_steps=None):
    from .time_records import from_owners
    if 'coax_time_records' not in carry:
        return ()
    owners = tuple(o for o in plan.owners if o.kind == 'coax' and o.channels)
    return from_owners((carry['coax_time_records'],), owners, n_steps)


def coax_port_s11(voltages, *, owner, z_tem_ohm, impedance, freq_min=None, freq_max=None):
    """Return S11 and fit metadata, with planes ordered by distance from the reference."""
    from .coax_records import coaxial_line_reflection_from_plane_voltages
    from rfx.sparams._port_reference import renormalize_power_waves
    planes = [p.coordinate_m for p in owner.reference_planes if p.name.startswith('probe:')]
    reference = next(p.coordinate_m for p in owner.reference_planes if p.name == 'deembedding')
    planes = np.abs(np.asarray(planes) - reference)
    reference = 0.0
    order = np.argsort(planes)
    voltage = jnp.asarray(voltages)[order]
    from .coax_records import STATUS_OUT_OF_BAND, COAX_STATUS_NAMES
    band_ok = jnp.ones((voltage.shape[1],), dtype=bool)
    if freq_max is not None:
        bins = jnp.asarray(owner.frequencies)
        low = freq_max / 10 if freq_min is None else freq_min
        band_ok = (bins >= jnp.asarray(low, dtype=bins.dtype)) & (bins <= jnp.asarray(freq_max, dtype=bins.dtype))
    fits = [coaxial_line_reflection_from_plane_voltages(
        np.asarray(planes)[order], voltage[:, i], reference_plane_m=reference,
        _prefer_jnp=True, _bin_ok=band_ok[i]) for i in range(voltage.shape[1])]
    propagating_ok = jnp.stack([fit.propagating_ok for fit in fits]) & band_ok
    codes = jnp.where(band_ok, jnp.stack([fit.status_code for fit in fits]), STATUS_OUT_OF_BAND)
    native = jnp.where(band_ok, jnp.stack([fit.reflection for fit in fits]), jnp.nan + 1j * jnp.nan)
    s11 = renormalize_power_waves(native[None, None, :], [z_tem_ohm], [impedance])
    metadata = dict(native_gamma=native, z_tem_ohm=z_tem_ohm,
        propagating_ok=propagating_ok, status_codes=codes,
        forward_voltage=jnp.where(band_ok, jnp.stack([fit.forward_amp for fit in fits]), jnp.nan + 1j * jnp.nan),
        backward_voltage=jnp.where(band_ok, jnp.stack([fit.backward_amp for fit in fits]), jnp.nan + 1j * jnp.nan),
        recurrence_residual=jnp.stack([fit.recurrence_residual for fit in fits]),
        plane_voltages=voltage, plane_positions_m=jnp.asarray(planes[order]))
    if not isinstance(codes, jax.core.Tracer):
        metadata["status_names"] = tuple(COAX_STATUS_NAMES[int(code)] for code in np.asarray(codes))
    return s11, metadata


def port_result(sim, product, result):
    plan = product._prepared_solve.measurement
    owner, = (o for o in plan.owners if o.kind == 'coax')
    if not len(owner.frequencies):
        return None, None, None
    accs = result.get('coax_sparam_accs') if isinstance(result, dict) else result.coax_sparam_accs
    if accs is None:
        raise ValueError('coax port has no in-scan voltage accumulators')
    z_tem = product.coax_bore_release.z_tem_ohm
    s11, metadata = coax_port_s11(accs, owner=owner,
        z_tem_ohm=z_tem, impedance=sim._coaxial_ports[0].impedance,
        freq_min=sim._coaxial_ports[0].freq_min, freq_max=sim._freq_max)
    grid = feed_mesh(product.grid, sim._coaxial_ports[0])
    metadata['voltage_node_positions_m'] = tuple(
        tuple(grid.node_of(a, v) for a, v in enumerate((n.i, n.j, n.k)))
        for channel in owner.channels for n in channel.nodes)
    return s11, owner.frequencies, {owner.id: metadata}


def declared_drive(sim, grid, port):
    from rfx._internal._axis_frame import Direction
    from rfx.model.coax_line import coax_port_layout
    from rfx.sources.sources import GaussianPulse
    grid = feed_mesh(grid, port)
    layout = coax_port_layout(grid, port, absorber_pads=tuple(getattr(grid, f'pad_{a}_{s}')
        for a in 'xyz' for s in ('lo', 'hi')), ntff=sim._ntff, freq_max=sim._freq_max)
    waveform = port.excitation or GaussianPulse(f0=sim._freq_max / 2, bandwidth=0.8)
    delta = .5 * grid.dt + .5 * grid.dx * np.sqrt(2.1) / 299792458
    e_plane, h_plane = Direction.from_coax_face(port.face).launch_planes(layout.source_index)
    return ((waveform, (*port.position[:2], grid.node_of(2, e_plane))),
            (lambda t: waveform(t + jnp.float32(delta)),
             (*port.position[:2], grid.node_of(2, h_plane))))


def record_witness(records, dt, source_end, freqs, freq_max):
    from .port_time import recorded_values
    from .settling import settling_db_from_named_records
    channels = [(f'{r.id}/{name}', np.asarray(recorded_values(r.samples)[:, i]))
                for r in records for i, name in enumerate(r.channels)]
    db, detail = settling_db_from_named_records(channels, dt=dt, freqs=freqs,
        source_end_index=source_end, freq_max=freq_max,
        scale_groups={name: 'coax/V' for name, _ in channels}, return_detail=True)
    return db, {**detail, 'scored_port_record_ids': [r.id for r in records]}


def refuse_bins_outside_band(frequencies, freq_min, freq_max):
    """Concrete bins use their dtype's closed endpoints; traced bins defer to masking."""
    from rfx.errors import RfxRefusal
    if frequencies is None or isinstance(frequencies, jax.core.Tracer):
        return
    bins = np.asarray(frequencies)
    if bins.size == 0:
        return
    low = freq_max / 10 if freq_min is None else freq_min
    low, high = np.asarray(low, dtype=bins.dtype), np.asarray(freq_max, dtype=bins.dtype)
    if np.any(~np.isfinite(bins)) or np.any(bins < low):
        raise RfxRefusal(f'coaxial line: requested bins below freq_min={float(low):.6g} Hz or non-finite')
    if np.any(bins > high):
        raise RfxRefusal(f'coaxial line: requested bins above freq_max={float(high):.6g} Hz')
