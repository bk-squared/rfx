"""Available source power and signed power delivered through a port."""

from __future__ import annotations

from typing import TYPE_CHECKING, Any, NamedTuple

import jax
import jax.numpy as jnp
import numpy as np

from rfx._internal._grid_metric import field_index
from rfx._traced_check import traced_check
from rfx.boundaries.pmc import magnetic_image_faces
from rfx.core.jax_utils import is_tracer
from rfx.measurement.dft import host_stamp, transform
from rfx.measurement.plan import build_measurement_plan
from rfx.measurement.ringdown_tail import plain_dft
from rfx.sources._sampling import concrete_waveform_eval

if TYPE_CHECKING:
    from collections.abc import Callable


class _Power(NamedTuple):
    freqs: np.ndarray | jax.Array
    available: np.ndarray | jax.Array
    accepted: np.ndarray | jax.Array


def _declarations(sim):
    groups = (sim._ports, sim._probes, sim._coaxial_ports, sim._msl_ports,
              sim._waveguide_ports, sim._floquet_ports, sim._geometry,
              sim._thin_conductors, sim._pinned_sheets)
    entries = tuple(tuple((id(p), p) for p in group) for group in groups)
    positions = tuple(tuple(p.position) for p in (*sim._ports, *sim._probes))
    return entries, positions


def _probe_sites(sim, grid, port, entry, plan=None):
    """Position and voltage weight of every live edge of a lumped or wire port."""
    plan = plan or build_measurement_plan(sim, grid, n_steps=0)
    owner = next(o for o in plan.owners if o.id == f"port:{port}:mode:0")
    voltage = "V" if entry.extent is None else "V_port"
    nodes = next(c.nodes for c in owner.channels if c.name == voltage)
    faces = magnetic_image_faces(sim._boundary_spec.pmc_faces(), grid.shape, sim._periodic_flags())
    for node in nodes:
        cell = (node.i, node.j, node.k)
        for face in faces:
            axis = "xyz".index(face[0])
            if cell[axis] == (0 if face.endswith("lo") else grid.shape[axis] - 1):
                raise ValueError(f"port_power cannot measure port {port} on PMC face {face}")
        position = tuple(float(grid.node_of(a, i)) for a, i in enumerate(cell))
        if field_index(grid, position, entry.component, allow_in_absorber=entry.allow_in_absorber) != cell:
            raise ValueError(f"port_power probe cannot resolve {entry.component} edge {cell}")
        yield position, node.weight


def _check_bins(freqs):
    if not np.all(np.isfinite(freqs) & (np.asarray(freqs) > 0)):
        raise ValueError("port_power frequencies must be positive and finite")


def _check_dt(value, expected):
    value = np.asarray(value)
    if value.ndim or value.dtype.kind != "f" or value != value.dtype.type(expected):
        raise ValueError("port_power result dt does not match the model")


def _check_live(recorded):
    if np.any(recorded) and not np.all(recorded):
        raise ValueError("port_power found a port cell without a field: metal added to the run covers it, "
                         "or the field is zero there by symmetry")


def _add_edge_probes(sim, positions, entry):
    from rfx.api._spec import _EdgeVoltageProbeEntry
    for position in positions:
        sim.add_probe(position, entry.component, allow_in_absorber=entry.allow_in_absorber)
        sim._probes[-1] = _EdgeVoltageProbeEntry(**vars(sim._probes[-1]))


def edge_voltages(series, freqs, dt, weights):
    """Voltage phasors ``(freq, edge)`` of a port's live edges from their recorded columns.

    An edge in a closed space that no field enters has zero voltage and takes no power.
    """
    samples = np.asarray(series)
    return plain_dft(samples, dt, freqs) * host_stamp(freqs, dt, ("H", "E"))[:, 1:] * np.asarray(weights)


def resistor_loss(voltages, freqs, dt, impedance):
    """Power an undriven port's own resistor takes, as the time sum ``Re(V I*)`` of the flux monitors.

    Each of the ``m`` live edges holds ``impedance / m`` and carries its own
    voltage. This is minus twice the ``accepted`` power of ``port_power``.
    """
    return voltages.shape[1] * np.cos(np.pi * freqs * dt) / impedance * np.sum(np.abs(voltages) ** 2, axis=1)


def _power(series, freqs, dt, weights, entry, dtype):
    traced = is_tracer(series) or is_tracer(freqs)
    xp = jnp if traced else np
    bins = jnp.atleast_1d(freqs) if is_tracer(freqs) else np.atleast_1d(freqs)
    if bins.ndim != 1 or not bins.size or bins.dtype.kind not in "iuf":
        raise ValueError("port_power needs a nonempty vector of positive and finite frequencies")
    traced_check("port_power", "frequencies", _check_bins, bins)
    if not is_tracer(bins):
        bins = bins.astype(np.float64)
    samples = xp.asarray(series)
    traced_check("port_power", "port cells", _check_live, xp.any(samples != 0, axis=0))
    if entry.excite:
        with concrete_waveform_eval(entry.waveform, dt):
            times = jnp.arange(len(samples), dtype=dtype) * dt
            drive = xp.asarray(jax.vmap(entry.waveform)(times))
    else:
        drive = xp.zeros(len(samples), dtype=dtype)
    if traced:
        vs = -transform(drive, bins, dt, "H")
        field = transform(samples, bins, dt, "E")
    else:
        stamps = host_stamp(bins, dt, ("H", "E"))
        vs = -plain_dft(drive, dt, bins) * stamps[:, 0]
        field = plain_dft(samples, dt, bins) * stamps[:, 1:]
    vc = field * xp.asarray(weights)
    average = xp.cos(xp.pi * bins * dt)
    current = (vs[:, None] - len(weights) * average[:, None] * vc) / entry.impedance
    accepted = 0.5 * xp.real(xp.sum(vc * xp.conj(current), axis=1))
    return _Power(xp.asarray(bins), xp.abs(vs) ** 2 / (8 * entry.impedance * average), accepted)


def port_power(sim: Any, port: int = 0) -> Callable[[Any, Any], _Power]:
    """Attach a power meter after completing the model, before run() or forward().

    The zero-based index counts add_port and add_source declarations in order.
    Select a lumped or wire port. One E probe per live edge appends a column
    to time_series after your probes. A model without probes first gets one at
    each declared port and source, the columns forward() records by default.
    On an edge that conformal metal shortens, a column of the meter holds the
    edge voltage per cell length; your own probes read the field.
    Keep the structure, ports, probes and mesh fixed.

    Call meter(result, freqs) with positive frequencies in Hz. The returned
    freqs, available and accepted arrays use the same peak-phasor time sums
    as compute_far_field: E and H each at its own time. Use available (W) for
    realized gain and accepted (W) for radiation efficiency on a single driven
    antenna. Both are of this port alone, not of an array. An undriven
    port has zero available power and negative accepted power when its
    resistor absorbs energy. The meter preserves that sign.
    """
    if sim._refinement is not None:
        raise ValueError("port_power does not support subgridding")
    if sim._stencil_order != 2:
        raise ValueError("port_power requires stencil_order=2 for a shared drive and field dt")
    if (not isinstance(port, (int, np.integer)) or isinstance(port, bool)
            or not 0 <= port < len(sim._ports) or sim._ports[port].is_soft_source):
        raise ValueError("port_power needs a lumped or wire port index, excluding soft sources, "
                         "coaxial, microstrip and waveguide ports")
    entry = sim._ports[port]
    grid = sim._build_realized_grid()
    positions, weights = zip(*_probe_sites(sim, grid, port, entry))
    if not sim._probes:
        for declared in sim._ports:
            sim.add_probe(declared.position, declared.component,
                          allow_in_absorber=declared.allow_in_absorber)
    start = len(sim._probes)
    _add_edge_probes(sim, positions, entry)
    declarations = _declarations(sim)
    shape, dt = grid.shape, float(grid.dt)
    dtype = jnp.float64 if sim._precision == "float64" else jnp.float32

    def meter(result, freqs):
        if sim._refinement is not None:
            raise ValueError("port_power does not support subgridding")
        if _declarations(sim) != declarations:
            raise ValueError("the structure, ports or probes changed after port_power was attached")
        if getattr(result.grid, "shape", None) != shape:
            raise ValueError("port_power result grid shape does not match the model")
        for value in (result.dt, result.grid.dt):
            traced_check("port_power", "dt", _check_dt, value, dt)
        series = result.time_series
        if getattr(series, "ndim", None) != 2 or series.shape[1] != start + len(weights):
            raise ValueError("port_power result probe count does not match the model")
        return _power(series[:, start:], freqs, dt, weights, entry, dtype)

    return meter
