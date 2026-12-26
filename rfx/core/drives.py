"""Realized source tables and component-grouped soft-source injection."""
from typing import NamedTuple

import jax.numpy as jnp
import numpy as np

from rfx.core.jax_utils import is_tracer


def mode_field_axes(mode):
    """Electric and magnetic axes shared by drive admission and energy reads."""
    if mode == "2d_tmz":
        return (2,), (0, 1)
    if mode == "2d_tez":
        return (0, 1), (2,)
    return (0, 1, 2), (0, 1, 2)


class Drives(NamedTuple):
    """Nodes and coefficients keyed by Yee component; waves are (wave, time).

    ``owner`` identifies the drive, not a device. ``source_end_step`` reserves
    per-waveform end metadata for the drives/measurement assemblers. The
    builders use NumPy index/coefficient arrays; step layouts omit ``waves``
    because samples enter the step through scan arguments.
    """

    nodes: dict
    coef: dict
    wave_id: dict
    waves: object
    owner: dict
    source_end_step: object = None


class StepDrives(NamedTuple):
    """The two Yee injection stages, owned by one step-context field.

    Tables stay separate to retain their original sample dtypes and timing:
    magnetic drives after H, electric drives after E. Clearing the context's
    ``drives`` field suppresses both stages without changing the scan inputs.
    """

    electric: Drives
    magnetic: Drives


def drive_layout(meta, dtype, *, electric_only_path=None, carried=()):
    """Static, host-side injection layout; never retains a waveform table.

    Scan bodies close over this layout and receive samples as scan arguments.
    NumPy indices/coefficients avoid capturing arrays pinned to one device in
    multi-process runners. ``Drives.waves`` is only populated by the assembler.

    ``carried`` adds nodes that a source of ``meta`` also drives: rows
    ``(source, component, cells, share)``, ``share`` the field per unit of the source's own
    (:func:`rfx.stepping.lumped.coupled_drive_columns`).
    """
    nodes, coef, wave_id, owner = {}, {}, {}, {}
    for component in dict.fromkeys(s[3] for s in meta):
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
    return Drives(nodes, coef, wave_id, None, owner)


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
        values = drives.coef[component] * wave_t[drives.wave_id[component]]
        updates[component] = field.at[nodes].add(values.astype(field.dtype))
    return state._replace(**updates)
