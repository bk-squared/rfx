"""Frequency coordinates of the outputs read from a time record."""

from dataclasses import dataclass, field

import jax.numpy as jnp
import numpy as np

from rfx.core.jax_utils import is_tracer
from rfx.measurement.waveguide_power import (
    driven_waveguide_indices, modal_waves, mode_impedance, power_wave_defined, power_wave_pair,
)


def _wave_per_unit(cfg, record, bins):
    """The power wave of a unit voltage or current at the plane of ``record``, at each frequency of ``bins``."""
    cfg = cfg._replace(freqs=jnp.asarray(bins, cfg.freqs.dtype))
    unit, none = jnp.ones(len(bins)), jnp.zeros(len(bins))
    wave, _ = modal_waves(cfg, *((unit, none) if record[0] == 'v' else (none, unit)),
                          cfg.ref_x if record.endswith('_ref_t') else cfg.probe_x)
    return jnp.abs(wave / jnp.sqrt(jnp.where(power_wave_defined(cfg), mode_impedance(cfg), 1.)))


def _driven_spectra(records, port, plane, bins, dt):
    """|V| and |I| of the driven mode at ``plane``, or None where they carry no power that a record can hold.

    The power Re(V I*) must be a normal number of the record's type and at least 1e-4 of what the samples add up to
    without their phase: below that, pulses that cancel at a frequency leave mostly rounding there.
    """
    from rfx.measurement.ringdown_tail import plain_dft

    pair = [records.get(f'{port}/{kind}{plane}') for kind in 'vi']
    if any(y is None for y in pair):
        return None
    v, i = (plain_dft(y[:, None], dt, bins).reshape(-1) for y in pair)
    total = np.prod([dt * np.sum(np.abs(y), dtype=np.float64) for y in pair])
    power = np.abs(np.real(v * np.conj(i)))
    if np.all((power >= 1e-4 * total) & (power >= np.finfo(pair[0].dtype).tiny)):
        return dict(v=np.abs(v), i=np.abs(i))
    return None


def undriven_reference_rounding(named, configs, drive_index, channel_bins, bins, dt):
    """Undriven modes of a reference run that hold only the rounding of the driven one.

    A reference guide couples no modes, so an undriven one stays below one rounding step of the driven record.
    It is left out up to four steps, while its largest sample held for 100 more records adds a power wave
    below the bar of 1e-2 and the driven mode carries power at every bin read. Any other record is judged.
    """
    from rfx.measurement.record_end import _MINUS_40_DB_AMPLITUDE as bar

    drives = (driven_waveguide_indices(configs, amplitude_field='src_amp')
              if drive_index is None else [drive_index])
    if len(drives) != 1 or any(is_tracer(y) for _, y in named):
        return ()
    records = {name: np.asarray(y).reshape(-1) for name, y in named}
    main, rows = f'port{drives[0]}', []
    for name, y in records.items():
        port, kind = name.split('/')
        driven, read = records.get(f'{main}/{kind}'), channel_bins[name]
        if port == main or driven is None or not read.any():
            continue
        rounding = 4 * float(np.finfo(y.dtype).eps)
        ratio = float(np.max(np.abs(y))) / (float(np.max(np.abs(driven))) or 1.)
        axis = np.asarray(bins)[read]
        spectra = _driven_spectra(records, main, kind[1:], axis, dt) if ratio <= rounding else None
        if spectra is None:
            continue
        waves = [_wave_per_unit(configs[int(p[4:])], kind, axis) for p in (port, main)]
        if any(map(is_tracer, waves)):
            return ()
        own, drive = (np.asarray(wave, dtype=np.float64) for wave in waves)
        reach = dt * y.size * float(np.max(np.abs(y))) * own
        if np.all(reach <= bar**2 * spectra[kind[0]] * drive):
            rows.append(dict(name=name, group=f'{main}/{kind}', peak_ratio=ratio, threshold=rounding,
                             reason='undriven mode of the reference guide: rounding only'))
    return tuple(rows)


def waveguide_read_masks(configs, bins, drive_index, reference_only, result_axis, port_of=None):
    """Keep own waves for each drive and the column for a single drive.

    Compare on each realized grid, before conversion to the host report axis.
    A reference simulation contributes only its driven port.
    """
    if not configs or bins is None or is_tracer(bins):
        return None
    fields = ('freqs', 'f_cutoff', 'src_amp')
    if any(not hasattr(cfg, key) or is_tracer(getattr(cfg, key))
           for cfg in configs for key in fields):
        return None
    drives = (driven_waveguide_indices(configs, amplitude_field='src_amp')
              if drive_index is None else [drive_index])
    axis = np.asarray(bins).reshape(-1)
    if not np.isfinite(axis).all():
        return None
    if port_of is None:
        port_of = [getattr(cfg, "port_name", "") or i for i, cfg in enumerate(configs)]
    masks = {}
    for index, cfg in enumerate(configs):
        grid = np.asarray(cfg.freqs)
        if index in drives:
            defined = power_wave_defined(cfg)
        elif len(drives) == 1 and (not reference_only or port_of[index] == port_of[drives[0]]):
            defined = power_wave_pair(cfg, configs[drives[0]])
        else:
            defined = np.zeros(grid.shape, dtype=bool)
        requested = axis if result_axis else axis.astype(grid.dtype)
        masks[f'port{index}'] = np.isin(requested, grid[np.asarray(defined)])
    own = {f'port{i}' for i in drives} if drive_index is None else set()
    return masks, own


def select_reader(reader, selected, channel_bins):
    """Restrict modal impedances and operands to the bins of their S entry."""
    if reader is None or reader.get('reason') or not channel_bins:
        return reader
    entries, masks = {}, {}
    for entry, operands in reader['entries'].items():
        mask = np.logical_and.reduce([channel_bins[name] for weights in operands for name in weights])
        if not mask.any():
            continue
        masks[entry] = mask
        entries[entry] = tuple({
            name: np.asarray(w)[selected] if np.ndim(w) else w
            for name, w in weights.items()} for weights in operands)
    return {**reader, 'entries': entries, 'entry_bins': masks}


def aligned_detail(row, selected):
    """Restore the common result axis, marking every placeholder ineligible."""
    row = {**row, 'eligible_per_bin': selected}
    if selected.all():
        return row

    def restore(values):
        aligned = np.zeros(len(selected), dtype=np.asarray(values).dtype)
        aligned[selected] = values
        return aligned

    for key in ('share_per_bin', 'error_per_bin', 'drive_share_per_bin',
                'record_end_error_per_bin', 'kappa_per_bin', 'record_end_floor_per_bin', 'static_share_per_bin'):
        if key in ('share_per_bin', 'error_per_bin') or len(row.get(key, ())):
            row[key] = restore(row[key])
    for key in ('pole_contributions', 'record_end_error_per_entry',
                'record_end_error_second_per_entry', 'tails_per_channel',
                'second_tails_per_channel'):
        if row.get(key):
            row[key] = {name: restore(values) for name, values in row[key].items()}
    return row


def eligible_values(row, key):
    values = np.asarray(row.get(key, ()))
    if values.size and 'eligible_per_bin' in row:
        return values[row['eligible_per_bin']]
    return values


@dataclass
class ModalRead:
    """Delivered channel masks and a separate check for evanescent growth."""

    bins: dict
    cutoffs: dict
    repeated: list = field(default_factory=list)

    def restart(self):
        """Each fit of the record brings its own evidence; return that of the fit before."""
        earlier, self.repeated = self.repeated, []
        return earlier

    def window(self, names, active, y, scale, groups, dt):
        from rfx.measurement.record_end import _MINUS_40_DB_AMPLITUDE as limit
        from rfx.measurement.ringdown_tail import plain_dft

        cutoff = np.array([self.cutoffs[name] for name in names])
        evidence = []

        def observe(pole, samples):
            frequency = float(abs(pole.imag) / (2 * np.pi))
            below = active & (frequency < cutoff)
            if not below.any():
                return
            denominator = np.abs(plain_dft(y, dt, [frequency])[0])
            physical = denominator * scale
            peak = physical.copy()
            for columns in groups.values():
                peak[columns] = physical[columns].max()
            eligible = below & (physical >= limit * peak) & (denominator > 0)
            term = np.abs(plain_dft(samples, dt, [frequency])[0])
            with np.errstate(divide='ignore', invalid='ignore'):
                share = term / denominator
            for col in np.flatnonzero(eligible & np.isfinite(share) & (share > limit)):
                evidence.append((names[col], dict(
                    frequency_hz=frequency, growth_per_step=float(pole.real * dt),
                    max_share=float(share[col]), rule='discarded growing')))

        return observe, evidence

    def match(self, first, second):
        from rfx.measurement.ringdown_resolution import same_growing_pole

        for name, a in first:
            for other, b in second:
                if name == other and same_growing_pole(a, b):
                    self.repeated.extend((a, b))

    def apply(self, db, detail):
        from rfx.measurement.ringdown_resolution import merge_growing_poles

        if not self.repeated:
            return db, detail
        detail['growing_poles'] = merge_growing_poles(detail['growing_poles'], self.repeated)
        reason = 'repeated growing term below modal cutoff in both identification windows'
        detail['reason'] = '; '.join(filter(None, (detail['reason'], reason)))
        if detail['status'] == 'pass':
            db = float('nan')
            detail.update(status='undetermined', db=db, worst_freq_hz=None, modal_growth_only=True)
            if detail.get('status_per_entry'):
                detail['status_per_entry'] = dict.fromkeys(detail['status_per_entry'], 'undetermined')
        return db, detail
