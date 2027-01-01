"""What an E edge that conformal metal shortens stores, and what each reader and source makes of it.

The step stores the voltage of the edge divided by the length of a whole cell: ``stored = open fraction * field``.
Without conformal metal every fraction is one and the three quantities are the same number.

=================================================================  ==========================================
Reader or source                                                   Quantity
=================================================================  ==========================================
point probe, identification probe, snapshot, DFT plane and what    field: ``stored / fraction``
it keeps of every step
``amplitude_kind="field"`` source                                  field: adds ``fraction * w`` to the store
port channel, ``port_power`` probe, ``edge_voltage_plane``,        voltage per cell length: ``stored``
``edge_voltage_records``
flux and power planes, NTFF box, waveguide port, final ``state``   voltage per cell length: ``stored``
current source and port drive                                      current: the update's own coefficient
=================================================================  ==========================================

A design document keeps the quantity of each probe.
"""

from typing import NamedTuple

import jax.numpy as jnp

COMPONENTS = ("ex", "ey", "ez")


def _field(stored, fraction):
    return (stored / jnp.where(fraction > 0, fraction, 1.0)).astype(stored.dtype)


def _stored(field, fraction):
    from rfx.core.drives import stored_samples
    return stored_samples(field) * jnp.asarray(fraction, jnp.result_type(field, jnp.float32))


def _open_fractions(materials):
    """The open fractions the run steps with, as the stability clamp left them, or None where no edge is cut."""
    tensor = getattr(getattr(materials, "components", None), "tensor", None)
    weights = getattr(tensor, "conformal_weights", None)
    return None if weights is None else dict(zip(COMPONENTS, weights, strict=True))


def stored_field(samples, materials, component, cell):
    """A field on one edge as the value the step stores there."""
    fractions = _open_fractions(materials)
    if fractions is None or component not in fractions:
        return samples
    return _stored(samples, fractions[component][cell])


def stored_sources(sources, materials, weights):
    """Field sources of a direct caller of the step loop as what the step stores.

    A runner attaches the open fractions to its materials before it builds a source, so its waveforms are
    stored values already. A direct caller passes the fractions beside sources that still hold fields.
    """
    from rfx._internal._uniform_specs import FieldSourceSpec
    if weights is None or _open_fractions(materials) is not None:
        return sources
    fractions = dict(zip(COMPONENTS, weights, strict=True))
    return [s._replace(waveform=_stored(s.waveform, fractions[s.component][s.i, s.j, s.k]))
            if isinstance(s, FieldSourceSpec) and s.component in fractions else s for s in sources]


class CutReadout(NamedTuple):
    """Open fraction of every E edge, as the stability clamp left it, and of the edge of each probe."""

    fractions: dict
    probes: jnp.ndarray

    @classmethod
    def of(cls, materials, probes):
        """The read-out of a run, or None where no edge is cut."""
        fractions = _open_fractions(materials)
        if fractions is None:
            return None
        columns = [fractions[p.component][p.i, p.j, p.k] if p.component in fractions and not p.edge_voltage else 1.0
                   for p in probes or ()]
        return cls(fractions, jnp.asarray(columns))

    def series(self, stored):
        """Probe columns as fields."""
        return _field(stored, self.probes) if self.probes.size else stored

    def planes(self, planes):
        """Field planes as fields, each E plane with the open fractions of its edges."""
        from rfx.measurement.accumulators import plane_sample
        if planes is None:
            return None
        result = []
        for plane in planes:
            fraction = self.fractions.get(plane.component)
            if fraction is not None:
                fraction = plane_sample(_Edges(**{plane.component: fraction}), plane.component, plane.axis,
                                        plane.index, plane.region)
                plane = plane._replace(accumulator=_field(plane.accumulator, fraction), open_fraction=fraction)
            result.append(plane)
        return tuple(result)

    def plane_records(self, records, planes):
        """The kept samples of field planes as fields; ``records`` has one slot per plane, or is empty."""
        return tuple(record if record is None or plane.open_fraction is None else _field(record, plane.open_fraction)
                     for record, plane in zip(records, planes or ()))

    def snapshots(self, frames, spec):
        """Snapshot frames as fields."""
        from rfx.snapshots import snapshot_extractor
        if frames is None:
            return None
        cut = [c for c in frames if c in self.fractions]
        taken = snapshot_extractor(spec._replace(components=tuple(cut)))(_Edges(**self.fractions))
        return {**frames, **{c: _field(frames[c], w) for c, w in zip(cut, taken)}}


class _Edges(NamedTuple):
    ex: object = None
    ey: object = None
    ez: object = None


def edge_voltage_plane(plane):
    """The accumulator of an E plane as voltage per cell length, for a line integral over whole cells."""
    fraction = getattr(plane, "open_fraction", None)
    return plane.accumulator if fraction is None else plane.accumulator * jnp.where(fraction > 0, fraction, 1.0)


def edge_voltage_records(records, planes):
    """The kept samples of named E planes as voltage per cell length, beside :func:`edge_voltage_plane`."""
    fractions = {name: getattr((planes or {}).get(name), "open_fraction", None) for name in records}
    return {name: record if fractions[name] is None else record * jnp.where(fractions[name] > 0, fractions[name], 1.)
            for name, record in records.items()}
