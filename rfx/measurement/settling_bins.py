"""Frequency coordinates of the outputs read from a time record."""

from dataclasses import dataclass, field

import numpy as np

from rfx.core.jax_utils import is_tracer
from rfx.measurement.waveguide_power import (
    driven_waveguide_indices, power_wave_defined, power_wave_pair,
)


def waveguide_read_masks(configs, bins, drive_index, reference_only, result_axis):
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
    masks = {}
    for index, cfg in enumerate(configs):
        grid = np.asarray(cfg.freqs)
        if index in drives:
            defined = power_wave_defined(cfg)
        elif len(drives) == 1 and not reference_only:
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
                'record_end_error_per_bin', 'kappa_per_bin', 'record_end_floor_per_bin'):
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
        from rfx.measurement.record_end import same_growing_pole

        for name, a in first:
            for other, b in second:
                if name == other and same_growing_pole(a, b):
                    self.repeated.extend((a, b))

    def apply(self, db, detail):
        from rfx.measurement.record_end import merge_growing_poles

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
