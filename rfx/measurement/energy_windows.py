"""Windowed leapfrog energy and centred Ohmic power on the realized Yee lattice."""
from __future__ import annotations

from dataclasses import dataclass
import heapq
import operator
import re
from typing import NamedTuple

import jax
import jax.numpy as jnp
import numpy as np

from rfx._traced_inputs import declared_as_pec
from rfx.core.jax_utils import traced_or_nonzero
from rfx.core.yee import EPS_0, MU_0
from rfx.errors import RfxUnsupported
from .decay import _interior, field_axes


class EnergyWindows(NamedTuple):
    """Weighted energy in joules and component losses in watts, in window order."""

    stored: jax.Array
    loss: dict[str, jax.Array]


@dataclass(frozen=True)
class WindowSpec:
    name: str
    windows: tuple
    loss: tuple[str, ...]


def _bound(value):
    if isinstance(value, (bool, np.bool_, jax.core.Tracer)) or getattr(value, "dtype", None) == np.bool_:
        raise ValueError("energy_windows bounds must be concrete integers, excluding bool")
    try:
        return operator.index(value)
    except TypeError as error:
        raise ValueError("energy_windows bounds must be concrete integers") from error


def _finite(valid):
    if not valid:
        raise ValueError("energy_windows weights must be finite")


def _window(window):
    try:
        start, stop, weights = window
    except (TypeError, ValueError) as error:
        raise ValueError("energy_windows expects (start, stop, weights)") from error
    start, stop = _bound(start), _bound(stop)
    if not 0 <= start < stop:
        raise ValueError("energy_windows requires 0 <= start < stop")
    if weights is not None:
        traced = any(isinstance(x, jax.core.Tracer) for x in jax.tree.leaves(weights))
        weights = jnp.asarray(weights) if traced else np.array(weights, copy=True)
        if weights.shape != (stop - start,) or weights.dtype.kind not in "iuf":
            raise ValueError("energy_windows weights must be real, 1-D and of length stop - start")
        if not traced:
            _finite(np.isfinite(weights).all())
            weights.flags.writeable = False
    return start, stop, weights


def declare_energy_windows(sim, name, windows, loss):
    if not isinstance(name, str) or not name:
        raise ValueError("energy_windows needs a nonempty observer name")
    if any(entry.name == name for entry in getattr(sim, "_energy_windows", ())):
        raise ValueError(f"duplicate energy_windows observer name {name!r}")
    if isinstance(loss, str) or loss is None:
        raise ValueError("energy_windows loss must be a sequence of labels")
    try:
        labels = tuple(loss)
    except TypeError as error:
        raise ValueError("energy_windows loss must be a sequence of labels") from error
    if any(not isinstance(label, str) or not label for label in labels):
        raise ValueError("energy_windows needs nonempty loss labels")
    if len(set(labels)) != len(labels):
        raise ValueError("duplicate energy_windows loss label")
    if windows is None:
        raise ValueError("energy_windows needs at least one window")
    try:
        rows = tuple(_window(window) for window in windows)
    except TypeError as error:
        raise ValueError("energy_windows windows must be a sequence of (start, stop, weights)") from error
    if not rows:
        raise ValueError("energy_windows needs at least one window")
    if not hasattr(sim, "_energy_windows"):
        sim._energy_windows = []
    sim._energy_windows.append(WindowSpec(name, rows, labels))
    return sim


def _film_index(label):
    match = re.fullmatch(r"thin_conductor\[(0|[1-9][0-9]*)\]", label)
    return int(match[1]) if match else None


def _validate_label(sim, label):
    index = _film_index(label)
    if index is not None:
        if label in sim._materials:
            raise ValueError(f"energy_windows label {label!r} collides with a material name")
        if index >= len(sim._thin_conductors):
            raise ValueError(f"energy_windows unknown loss label {label!r}")
        film = sim._thin_conductors[index]
        pec = film.is_pec
    else:
        try:
            material = sim._resolve_material(label)
        except KeyError as error:
            raise ValueError(f"energy_windows unknown loss label {label!r}") from error
        pec = declared_as_pec(material.sigma, sim._PEC_SIGMA_THRESHOLD, label)
        if not pec and not any(g.material_name == label for g in sim._geometry):
            raise ValueError(f"energy_windows unplaced loss label {label!r}")
        if material.sigma == 0:
            raise ValueError(f"energy_windows empty loss label {label!r} has zero conductivity")
    if pec:
        raise ValueError(f"energy_windows cannot measure PEC loss label {label!r}")


def admit_energy_windows(sim, options):
    """Check the complete declaration, including physics added after the observer."""
    if not getattr(sim, "_energy_windows", ()):
        return
    from rfx.sources.tfsf import is_oblique

    def refuse(reason):
        raise RfxUnsupported(f"energy_windows does not support {reason}")

    for key in ("until_decay", "stop_fn", "eps_override", "sigma_override", "mu_r_override",
                "design_box", "pec_mask_override", "pec_occupancy_override",
                "design_occupancy_override"):
        if options.get(key) is not None:
            refuse(key)
    for key in ("until_identified", "subpixel_smoothing", "conformal_pec", "distributed"):
        if options.get(key):
            refuse(key)
    if options.get("devices") is not None and len(options["devices"]) > 1:
        refuse("multiple devices")
    if options.get("gradient") == "adjoint":
        refuse("gradient='adjoint'")
    if sim._boundary_spec.pmc_faces():
        refuse("PMC domain faces")
    if sim._boundary_spec.conformal_faces():
        refuse("conformal_pec domain faces")
    if sim._stencil_order == 4:
        refuse("stencil_order=4")
    if sim._refinement is not None:
        refuse("subgridding (add_refinement)")
    if sim._lumped_rlc:
        refuse("lumped RLC")
    if getattr(sim, "_wall_losses", ()):
        refuse("add_wall_loss")
    if (options.get("tfsf_angle_override") is not None or
            (sim._tfsf is not None and sim._tfsf.method == "bloch" and is_oblique(sim._tfsf.angle_deg))):
        refuse("Bloch incidence")
    for entry in sim._geometry:
        material = sim._resolve_material(entry.material_name)
        if material.debye_poles or material.lorentz_poles:
            refuse("Debye or Lorentz poles")
        if traced_or_nonzero(material.chi3):
            refuse("Kerr (chi3)")
    if sim._coaxial_ports and any(spec.loss for spec in sim._energy_windows):
        refuse("loss labels with coaxial ports")
    for spec in sim._energy_windows:
        for label in spec.loss:
            _validate_label(sim, label)


def _dtype():
    return jnp.float64 if jax.config.x64_enabled else jnp.float32


def _columns(windows):
    """Share columns between windows that do not overlap: as many columns as windows that hold one step."""
    columns: list[list[int]] = []
    busy: list[tuple[int, int]] = []
    for i in sorted(range(len(windows)), key=lambda i: windows[i][0]):
        start, stop, _ = windows[i]
        if busy and busy[0][0] <= start:
            _, column = heapq.heappop(busy)
        else:
            column = len(columns)
            columns.append([])
        columns[column].append(i)
        heapq.heappush(busy, (stop, column))
    return columns


def _weights(spec, count):
    """Return the window each column serves at each step and its weight.

    A column that serves no window at a step points past the windows, to a row of its own.
    """
    from rfx._traced_check import traced_check
    for _, stop, _ in spec.windows:
        if stop > count:
            raise ValueError(f"energy_windows {spec.name!r} stop {stop} exceeds n_steps={count}")
    xp = jnp if any(isinstance(w, jax.core.Tracer) for _, _, w in spec.windows) else np
    columns = _columns(spec.windows)
    served = np.tile(len(spec.windows) + np.arange(len(columns), dtype=np.int32), (count, 1))
    table = []
    for column, members in enumerate(columns):
        parts, filled = [], 0
        for i in members:
            start, stop, weight = spec.windows[i]
            served[start:stop, column] = i
            parts.append(np.zeros(start - filled, _dtype()))
            parts.append(np.ones(stop - start, _dtype()) if weight is None else xp.asarray(weight, _dtype()))
            filled = stop
        table.append(xp.concatenate([*parts, np.zeros(count - filled, _dtype())]))
    table = xp.stack(table, axis=1)
    traced_check("energy_windows", "weights", _finite, xp.isfinite(table).all())
    return jnp.asarray(served), jnp.asarray(table)


def _integral(values, widths, region):
    """Contract the three one-dimensional metrics without forming a volume tensor."""
    for axis in (2, 1, 0):
        values = jnp.sum(values * widths[axis][region[axis]], axis=-1)
    return values


def _add(carry, term):
    """Neumaier's correction retains a small total even when the next term dominates."""
    total, correction = carry
    updated = total + term
    if correction is not None:
        error = jnp.where(jnp.abs(total) >= jnp.abs(term),
                          (total - updated) + term, (term - updated) + total)
        correction = correction + error
    return updated, correction


def _accumulate(carry, served, weights, value, windows):
    """Add one step's value to the rows of the windows it belongs to."""
    term = jnp.where((served < windows)[:, None], weights[:, None] * value, 0)
    rows = _add(tuple(None if part is None else part[served] for part in carry), term)
    return tuple(None if part is None else part.at[served].set(row, unique_indices=True)
                 for part, row in zip(carry, rows))


@dataclass(frozen=True)
class EnergyPlan:
    specs: tuple[WindowSpec, ...]
    losses: dict
    region: tuple
    axes: tuple
    widths: tuple
    sheets: tuple = ()

    def attach(self, step, carry, xs, components):
        """Augment only a declared scan, after the same source injection as snapshots."""
        dtype = _dtype()
        weights = tuple(_weights(s, xs[0].shape[0]) for s in self.specs)
        totals = tuple(jnp.zeros((len(s.windows) + table.shape[1], 1 + 3 * len(s.loss)), dtype)
                       for s, (_, table) in zip(self.specs, weights))
        carry["energy_windows"] = tuple(
            (t, None if jax.config.x64_enabled else jnp.zeros_like(t)) for t in totals)
        eps, mu = components.eps_update, components.mu_update
        tensor = components.tensor
        if not eps and tensor is not None and tensor.inv_eps is None and tensor.conformal_weights is None \
                and tensor.node_smoothing is None:
            eps = tensor.eps
        if not eps or not mu:
            raise RfxUnsupported("energy_windows cannot read the permittivity or permeability this update uses")
        region = self.region
        e_axes, h_axes = self.axes
        ve, vh = self.widths
        sheets = tuple((a, box, jnp.where(mask, stored.astype(dtype) - eps[a][box].astype(dtype), 0))
                       for a, box, mask, stored in self.sheets if a in e_axes)

        def observe(old, new):
            electric = sum(_integral(
                eps[a][region].astype(dtype) * old[a][region].astype(dtype) ** 2, ve[a], region)
                for a in e_axes)
            electric = electric + sum(_integral(
                extra * old[a][box].astype(dtype) ** 2, ve[a], box) for a, box, extra in sheets)
            magnetic = sum(_integral(
                mu[a][region].astype(dtype) * old[3+a][region].astype(dtype)
                * new[3+a][region].astype(dtype), vh[a], region) for a in h_axes)
            stored = (EPS_0 * electric + MU_0 * magnetic) * 0.5
            power = {}
            for label, support in self.losses.items():
                parts = [jnp.zeros((), dtype)] * 3
                for a, box, sigma in support:
                    if a in e_axes:
                        midpoint = (old[a][box].astype(dtype) + new[a][box].astype(dtype)) * 0.5
                        parts[a] = _integral(sigma.astype(dtype) * midpoint**2, ve[a], box)
                power[label] = jnp.stack(parts)
            return tuple(jnp.concatenate((stored[None], *(power[k] for k in s.loss)))
                         for s in self.specs)

        def measured(previous, row):
            following, output = step(previous, row[:-1])
            values = observe(previous["fdtd"], following["fdtd"])
            following["energy_windows"] = tuple(
                _accumulate(acc, served, w, value, len(s.windows))
                for s, acc, (served, w), value in zip(
                    self.specs, previous["energy_windows"], row[-1], values))
            return following, output

        return measured, (*xs, weights)

    def result(self, carry):
        result = {}
        for spec, (total, correction) in zip(self.specs, carry["energy_windows"]):
            if correction is not None:
                total = total + correction
            total = total[:len(spec.windows)]
            result[spec.name] = EnergyWindows(total[:, 0], {
                label: total[:, 1 + 3*i:4 + 3*i] for i, label in enumerate(spec.loss)})
        return result


def prepare(sim, product):
    """Read geometry ownership before the prepared solve releases its cell arrays."""
    from .energy_loss import loss_support, sheet_storage
    grid = product.grid
    region = tuple(slice(lo, hi) for lo, hi in _interior(grid))
    primal = tuple(jnp.asarray(grid.cells(a), _dtype()) for a in range(3))
    dual = tuple(jnp.asarray(grid.duals(a), _dtype()) for a in range(3))
    widths = tuple(tuple(tuple(p[b] if a == b else d[b] for b in range(3)) for a in range(3))
                   for p, d in ((primal, dual), (dual, primal)))
    labels = dict.fromkeys(k for spec in sim._energy_windows for k in spec.loss)
    losses = {k: loss_support(sim, product, k, _film_index(k), region) for k in labels}
    return EnergyPlan(tuple(sim._energy_windows), losses, region, field_axes(grid), widths,
                      sheet_storage(product, region))
