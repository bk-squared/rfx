"""Stamped-load source-voltage drive for ports."""

import jax
import jax.numpy as jnp

from rfx.model.materials import e_update_coefficient_at, electric_grid_kwargs
from rfx.sources._sampling import concrete_waveform_eval


def stamped_drive(port, cell):
    """The ``(sigma_port, unit_field)`` the port's setup stamped at ``cell``.

    A port is driven through the load its setup stamped; a drive built for a
    cell with no stamp would have no source impedance to stand behind, so it
    is refused with a message naming the missing step.
    """
    try:
        return port._drive_stamps[tuple(int(c) for c in cell)]
    except KeyError:
        raise RuntimeError(
            f"port drive at cell {tuple(int(c) for c in cell)} has no stamped "
            "load: the port's setup (setup_lumped_port / setup_wire_port / "
            "setup_msl_port) must stamp its conductance before its drive is "
            "built") from None


def port_drive_waveform(grid, cell, component, excitation, n_steps, materials,
                        *, sigma_port, unit_field, time=None, dtype=None):
    """Return ``Cb * sigma_port * unit_field * w(t)`` for one live edge.

    ``w`` is the open-circuit Thevenin source voltage across the WHOLE
    port. ``sigma_port`` is this port's own stamped load, excluding other
    ports, RLC elements and bulk conductivity. ``unit_field`` is its
    unit-voltage field shape in inverse metres. A wire
    has n_live series edges, each stamped with resistance R/n_live and
    assigned source voltage w/n_live. Its Norton current is therefore
    w/R on every live edge: no additional 1/n_live belongs in this drive.

    Read Cb from the realized E-update materials, including overrides and
    port/RLC stamps; do not reconstruct permittivity. JAX operations retain
    material and mesh derivatives. ``n_steps=None, time=t`` selects the
    eager single-step application instead of a precomputed waveform.

    ``dtype=None`` takes the materials' dtype, because the frozen
    ``simulation.make_source``, ``make_j_source``, ``make_port_source`` and
    ``make_wire_port_sources`` callers omit it.
    """
    if dtype is None:
        dtype = materials.eps_r.dtype if materials is not None else jnp.float32
    from rfx.model.source_coefficients import periodic_flags, source_table
    cb = e_update_coefficient_at(materials, cell, component, grid.dt, periodic_flags(grid), **electric_grid_kwargs(grid))
    if n_steps is None:
        samples = excitation(time)
    else:
        with concrete_waveform_eval(excitation, grid.dt):
            times = jnp.arange(n_steps, dtype=jnp.promote_types(dtype, jnp.float32)) * grid.dt
            samples = jax.vmap(excitation)(times)
    from rfx.model.host_assembly import assembly_device, coefficient_device
    from rfx.stepping.slab import place
    if assembly_device() is not None:
        target = coefficient_device()
        cb, sigma_port, unit_field = jax.tree.map(
            lambda a: place(a, target), (cb, sigma_port, unit_field))
    return source_table(samples, native="cb", coefficient=cb * sigma_port * unit_field)


class PortSourceQueue(list):
    """Preserve source order while deferring port builders until realization.

    Ordinary source specs can be appended/extended as usual. A deferred builder
    receives final materials at resolve time; its other arguments (including
    pre-clearing wire masks) are captured at registration time.
    """

    def __init__(self, *, preparation=None):
        super().__init__()
        self._preparation = preparation

    def defer(self, builder, *args, **kwargs):
        from functools import partial
        self.append(partial(builder, *args, **kwargs))

    def resolve(self, materials):
        if self._preparation is not None:
            return self._preparation.sources(self)
        from functools import partial
        sources = []
        for entry in self:
            if isinstance(entry, partial):
                built = entry(materials=materials)
                sources.extend(built if isinstance(built, list) else [built])
            else:
                sources.append(entry)
        return sources


def soft_source(grid, position, component, waveform, n_steps, *, materials,
                amplitude_kind, field_dtype=None):
    """Build a declared soft source after the final material and load realization.

    The declared kind alone decides the drive, on every entry and boundary:
    'field' adds ``w``, 'current' adds ``(1/dV)*(Cb*w)`` (run()/forward() census
    row D2: the entries used to pick different helpers on a closed boundary).
    """
    from rfx._internal._grid_metric import field_index
    from rfx.api._source_semantics import (
        SOURCE_AMPLITUDE_KINDS, guard_float16_source_increment)
    from rfx.model.source_coefficients import uniform_source_table
    from rfx._internal._uniform_specs import FieldSourceSpec, SourceSpec
    if amplitude_kind not in SOURCE_AMPLITUDE_KINDS:
        raise ValueError(
            f"a declared soft source needs amplitude_kind 'field' or 'current' "
            f"(add_source resolves None to 'current'), got {amplitude_kind!r}")
    cell = field_index(grid, position, component)
    table = uniform_source_table(grid, cell, component, waveform, n_steps,
                                 materials, amplitude_kind, dtype=field_dtype or jnp.float32)
    kind = FieldSourceSpec if amplitude_kind == "field" else SourceSpec
    return kind(i=cell[0], j=cell[1], k=cell[2], component=component,
                waveform=guard_float16_source_increment(table, field_dtype, amplitude_kind))


def defer_soft_source(sources, grid, entry, n_steps, *, field_dtype):
    """Queue an ``add_source`` entry's drive; run() and forward() both call this."""
    sources.defer(soft_source, grid, entry.position, entry.component,
                  entry.waveform, n_steps, amplitude_kind=entry.amplitude_kind,
                  field_dtype=field_dtype)
