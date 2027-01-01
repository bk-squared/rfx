"""Realized source tables and component-grouped soft-source injection."""
from contextlib import contextmanager
from contextvars import ContextVar
import hashlib
from typing import NamedTuple

import jax
import jax.numpy as jnp
import numpy as np

from rfx.core.jax_utils import is_tracer, rounded_value


def mode_field_axes(mode):
    """Electric and magnetic axes shared by drive admission and energy reads."""
    if mode == "2d_tmz":
        return (2,), (0, 1)
    if mode == "2d_tez":
        return (0, 1), (2,)
    return (0, 1, 2), (0, 1, 2)


@jax.tree_util.register_pytree_node_class
class ScaledPulse:
    """The samples of one source, held as a pulse that other sources share and this source's own factors.

    The samples are ``pulse * factors[0] * factors[1] * ...``, each product rounded before the next. Every
    value is concrete. An array reader gets the samples and does not keep them here.
    """

    __slots__ = ("pulse", "factors")

    def __init__(self, pulse, factors=()):
        self.pulse, self.factors = pulse, tuple(factors)

    shape = property(lambda self: self.pulse.shape)
    dtype = property(lambda self: self.pulse.dtype)
    ndim = property(lambda self: self.pulse.ndim)
    size = property(lambda self: self.pulse.size)
    nbytes = property(lambda self: self.pulse.nbytes)

    def samples(self):
        with jax.ensure_compile_time_eval():
            values = jnp.asarray(self.pulse)
            for factor in self.factors:
                values = values * factor
            return values

    def __len__(self):
        return len(self.pulse)

    def __getitem__(self, index):
        return self.samples()[index]

    def __array__(self, dtype=None, copy=None):
        values = np.asarray(self.samples())
        return values if dtype is None else values.astype(dtype)

    def __jax_array__(self):
        return self.samples()

    def tree_flatten(self):
        return (self.pulse, self.factors), None

    @classmethod
    def tree_unflatten(cls, _, children):
        return cls(*children)


def stored_samples(waveform):
    """The samples of a source as one array."""
    return waveform.samples() if isinstance(waveform, ScaledPulse) else waveform


def _scaled(pulse, factors):
    if any(is_tracer(value) for value in (pulse, *factors)) or any(
            np.ndim(factor) or jnp.result_type(pulse, factor) != pulse.dtype for factor in factors):
        return None
    return ScaledPulse(pulse, [np.asarray(factor, dtype=pulse.dtype) for factor in factors])


def scaled_samples(pulse, factor):
    """``factor * pulse`` for a pulse that several sources share; stored as a product where either is traced."""
    scaled = _scaled(pulse, (factor,))
    return factor * pulse if scaled is None else scaled


_PULSES = ContextVar("rfx_shared_pulses", default=None)


@contextmanager
def shared_pulses():
    """Let the sources built inside keep equal samples once (:func:`shared_pulse`)."""
    token = _PULSES.set({})
    try:
        yield
    finally:
        _PULSES.reset(token)


def shared_pulse(samples, *factors):
    """``samples`` and a source's factors on the pulse that equal samples share.

    None outside :func:`shared_pulses`, and where a value is traced or a product would change the dtype:
    the caller then stores the product.
    """
    pulses = _PULSES.get()
    scaled = None if pulses is None else _scaled(samples, factors)
    if scaled is None:
        return None
    host = np.asarray(samples)
    key = host.shape, host.dtype.str, hashlib.blake2b(host.tobytes()).digest()
    scaled.pulse = pulses.setdefault(key, samples)
    return scaled


class SharedColumns(NamedTuple):
    """The table column of every source, and per product the factor of every source."""

    column: np.ndarray
    factors: tuple


class Drives(NamedTuple):
    """Nodes and coefficients keyed by Yee component; waves are (wave, time).

    ``owner`` identifies the drive, not a device. ``source_end_step`` reserves
    per-waveform end metadata for the drives/measurement assemblers. The
    builders use NumPy index/coefficient arrays; step layouts omit ``waves``
    because samples enter the step through scan arguments. ``factors`` holds, where sources share a
    waveform, the products that turn it into the samples of each node.
    """

    nodes: dict
    coef: dict
    wave_id: dict
    waves: object
    owner: dict
    source_end_step: object = None
    factors: dict | None = None


class StepDrives(NamedTuple):
    """The two Yee injection stages, owned by one step-context field.

    Tables stay separate to retain their original sample dtypes and timing:
    magnetic drives after H, electric drives after E. Clearing the context's
    ``drives`` field suppresses both stages without changing the scan inputs.
    """

    electric: Drives
    magnetic: Drives


def drive_layout(meta, dtype, *, electric_only_path=None, carried=(), shared=None):
    """Static, host-side injection layout; never retains a waveform table.

    Scan bodies close over this layout and receive samples as scan arguments.
    NumPy indices/coefficients avoid capturing arrays pinned to one device in
    multi-process runners. ``Drives.waves`` is only populated by the assembler.

    A metadata component of None leaves the column entirely to its carried rows.
    ``carried`` adds nodes that a source of ``meta`` also drives: rows
    ``(source, component, cells, share)``, ``share`` the field per unit of the source's own
    (:func:`rfx.stepping.lumped.coupled_drive_columns`). ``shared`` names the table column and the
    factors of each source of ``meta`` where the table holds shared pulses (:class:`SharedColumns`).
    """
    nodes, coef, wave_id, owner = {}, {}, {}, {}
    for component in dict.fromkeys(s[3] for s in meta if s[3] is not None):
        if electric_only_path and component not in ("ex", "ey", "ez"):
            raise ValueError(f"{electric_only_path}: unsupported source component {component}")
        ids = [i for i, s in enumerate(meta) if s[3] == component]
        nodes[component] = tuple(
            np.asarray([meta[i][axis] for i in ids], dtype=np.int32)
            for axis in range(3))
        coef[component] = np.ones(len(ids), dtype=dtype)
        wave_id[component] = np.asarray(ids, dtype=np.int32)
        owner[component] = np.asarray(ids, dtype=np.int32)
    for source, component, cells, share in carried:
        ids = np.full(len(cells), source, dtype=np.int32)
        none = np.zeros(0, dtype=np.int32)
        old = nodes.get(component, (none,) * 3)
        nodes[component] = tuple(np.concatenate([old[axis], np.asarray(cells, dtype=np.int32)[:, axis]]) for axis in range(3))
        before = coef.get(component, np.ones(0, dtype=dtype))
        coef[component] = (jnp if is_tracer(share) or is_tracer(before) else np).concatenate(
            [before, share.astype(dtype)])
        for table in (wave_id, owner):
            table[component] = np.concatenate([table.get(component, none), ids])
    if shared is None:
        return Drives(nodes, coef, wave_id, None, owner)
    return Drives(nodes, coef, {component: shared.column[ids] for component, ids in wave_id.items()}, None, owner,
                  factors={component: tuple(factor[ids] for factor in shared.factors)
                           for component, ids in wave_id.items()})


def drives_from_sources(meta, waves):
    """Assemble sources without renormalizing; step builders use drive_layout."""
    return drive_layout(meta, waves.dtype)._replace(waves=waves)


def inject_drives(state, drives, wave_t):
    """Add one scatter per populated component, retaining duplicate-node adds.

    ``wave_t`` is a column of the assembled waveform table, passed separately
    so step layouts need not retain that table. Cast updates to the destination dtype, as required by mixed-precision runs.
    No uniqueness promise is made to XLA: overlapping drives must accumulate.
    """
    updates = {}
    for component, nodes in drives.nodes.items():
        field = getattr(state, component)
        values = wave_t[drives.wave_id[component]]
        for factor in () if drives.factors is None else drives.factors[component]:
            values = rounded_value(values * factor)
        values = drives.coef[component] * values
        updates[component] = field.at[nodes].add(values.astype(field.dtype))
    return state._replace(**updates)
