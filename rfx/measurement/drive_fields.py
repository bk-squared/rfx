"""Completed NTFF surfaces and incident power waves from isolated S drives."""
from collections import Counter
from typing import NamedTuple

import jax.numpy as jnp
import numpy as np

from rfx.measurement.farfield import (
    NTFFBox, NTFFData, _require_numpy_far_field, compute_far_field,
)


class DriveField(NamedTuple):
    """One physical drive, indexed by terminal ID and returned S column.

    The raw six faces use ntff_box.freqs and the parent result's grid.
    Their storage in complex words is 8 F (ij + ik + jk) for F box bins
    and spans i,j,k. The Kahan residuals needed to continue a run are omitted.
    The interval starts at step_start and spans n_steps of duration dt.
    incident_wave is the driven entry in sqrt(W) s at the realized S freqs.
    For wire reference planes the full incident_column[port, frequency]
    is required to express a pattern per unit incident wave.
    A far-field witness judges the run's own record, not these six faces:
    ntff_box carries none here and a pattern read from them has no verdict.
    """
    port_id: str
    column: int
    ntff_data: NTFFData
    ntff_box: NTFFBox
    dt: float
    n_steps: int
    step_start: int
    freqs: object
    incident_wave: object
    incident_column: object = None

    @property
    def basis(self):
        return "whole-gap" if self.incident_column is None else "reference-plane"

    @property
    def ntff_to_s(self):
        """Index of each box bin in freqs, or None for absent or ambiguous bins."""
        box = np.asarray(self.ntff_box.freqs).tolist()
        bins = np.asarray(self.freqs).tolist()
        counts = Counter(bins)
        unique = {f: i for i, f in enumerate(bins) if counts[f] == 1}
        repeats = Counter(box)
        return tuple(unique.get(f) if repeats[f] == 1 and np.isfinite(f) else None
                     for f in box)


def drive_field(*, port_id, column, ntff_data, ntff_box, dt, n_steps, freqs,
                pair, wire, step_start=0):
    """Express the driven port's own source voltage as its incident wave."""
    from rfx.measurement.port_waves import incident_wave, port_metadata
    meta, channels = pair
    if not port_metadata(meta)[1]:
        raise ValueError(f"NTFF drive {port_id} has no driven port record")
    dtype = jnp.asarray(channels[3 if wire else 0]).dtype
    a = incident_wave(meta, freqs, dt, dtype)
    return DriveField(port_id, column, NTFFData(*ntff_data[:6]), ntff_box._replace(witness=None),
                      dt, n_steps, step_start, freqs, a)


def main_drive_field(sim, record, data, box, dt, steps, freqs):
    """The one-port shortcut already measured an isolated drive."""
    from rfx.measurement.port_records import port_record_pairs
    index, = (i for i, port in enumerate(sim._ports) if port.is_port)
    pair, = port_record_pairs(record)
    return drive_field(
        port_id=f"port:{index}:mode:0", column=0, ntff_data=data, ntff_box=box,
        dt=dt, n_steps=steps, freqs=getattr(pair[0], "freqs", freqs),
        pair=pair, wire=sim._ports[index].extent is not None)


def reference_plane_fields(fields, incident_matrix, port_indices):
    """Attach A[frequency, port, drive] directly from the S A = B solve."""
    columns = tuple(range(len(fields)))
    if (not fields or tuple(port_indices) != columns
            or tuple(f.column for f in fields) != columns
            or incident_matrix.shape != (len(fields[0].freqs), len(fields), len(fields))):
        raise ValueError("Wire reference planes require every drive in S column order")
    return tuple(f._replace(incident_wave=incident_matrix[:, j, j],
                            incident_column=incident_matrix[:, :, j].T)
                 for j, f in enumerate(fields))


def normalized_far_fields(fields, grid, theta, phi):
    """Compute complex patterns per unit incident wave on the host.

    Pass result.drive_fields and result.grid from one scan. Returns one
    FarFieldResult per S column in box frequency order, in V/sqrt(W) with
    1/r omitted. Nonzero waves and numerical rank do not certify settling
    or measurement accuracy. Raw records survive a failed normalization.
    """
    if not fields:
        raise ValueError("No isolated drive fields were recorded")
    _require_numpy_far_field((fields, grid, theta, phi), "normalized_far_fields")
    first = fields[0]
    indices = first.ntff_to_s
    if not indices or None in indices:
        raise ValueError("Each NTFF frequency must match a unique realized S bin")
    for j, field in enumerate(fields):
        if (field.column != j or field.basis != first.basis
                or field.dt != first.dt or field.n_steps != first.n_steps
                or field.step_start != first.step_start
                or not np.array_equal(field.freqs, first.freqs)
                or not np.array_equal(field.ntff_box.freqs, first.ntff_box.freqs)
                or field.ntff_box._replace(freqs=None) != first.ntff_box._replace(freqs=None)):
            raise ValueError("Use the drive fields of one scan in S column order")
    bins = list(indices)
    if first.incident_column is None:
        a = np.stack([f.incident_wave for f in fields], axis=1)[bins]
        if not np.all(np.isfinite(a)) or np.any(a == 0):
            raise ValueError("Unit incident fields need finite, nonzero incident waves")
    else:
        a = np.stack([f.incident_column.T for f in fields], axis=-1)[bins]
        if (a.shape[1] != len(fields) or not np.all(np.isfinite(a))
                or np.any(np.linalg.matrix_rank(a) < len(fields))):
            raise ValueError("Unit incident fields need a finite, full-rank incident matrix")
    raw = [compute_far_field(f.ntff_data, f.ntff_box, grid, theta, phi) for f in fields]

    def unit(component, records):
        values = np.stack([getattr(record, component) for record in records], axis=1)
        if first.incident_column is None:
            return values / a.reshape(a.shape + (1,) * (values.ndim - 2))
        rhs = values.reshape(len(bins), len(fields), -1)
        return np.linalg.solve(a.swapaxes(1, 2), rhs).reshape(values.shape)

    def fields_of(records):
        et, ep = unit("E_theta", records), unit("E_phi", records)
        return [record._replace(E_theta=et[:, j], E_phi=ep[:, j]) for j, record in enumerate(records)]

    lobes = ([None] * len(raw) if raw[0].array_lobes is None
             else fields_of([ff.array_lobes for ff in raw]))
    return tuple(ff._replace(array_lobes=lobe) for ff, lobe in zip(fields_of(raw), lobes))
