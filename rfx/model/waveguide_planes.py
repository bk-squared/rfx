"""Where a waveguide port measures, computed from the declaration for admission."""
from __future__ import annotations

from rfx.model.graded_admission import host_cells

import jax.numpy as jnp
import numpy as np

from rfx.core.jax_utils import is_tracer
from rfx.model.waveguide_modes import propagation_pitch


def with_segment_declaration(config, entry):
    """Carry the declared reference to setup, including every mode of a port."""
    if isinstance(config, list):
        return [with_segment_declaration(cfg, entry) for cfg in config]
    return config._replace(
        segment_planes=() if entry.reference_plane is None else (entry.reference_plane,),
        port_name=entry.name or "")


def for_s_matrix(configs):
    """The ports of an S-matrix run, which splits the waves at the reference planes only."""
    if isinstance(configs, (list, tuple)) and not hasattr(configs, "_replace"):
        return [for_s_matrix(cfg) for cfg in configs]
    return configs._replace(splits_probe_wave=False)


def with_h_weights(configs, cells):
    """Give the ports the weights and distances of the two H samples beside every E node of a graded normal axis.

    A uniform axis needs none: both weights are one half and both distances half a cell there.
    """
    if isinstance(configs, list):
        return [with_h_weights(cfg, cells) for cfg in configs]
    cells = np.asarray(cells, dtype=float)
    if np.all(cells == cells[0]):
        return configs
    from rfx.measurement.flux_weights import normal_weights
    nodes = np.insert(np.cumsum(cells), 0, 0.)
    half = (cells / 2).tolist()
    return configs._replace(h_weights=tuple(normal_weights(nodes, i) for i in range(len(cells))),
                            h_offsets=tuple(zip([half[0], *half[:-1]], half)))


def h_weights(cfg, plane):
    """The weights of the H samples half a cell below and above E node ``plane``."""
    return cfg.h_weights[plane] if getattr(cfg, "h_weights", ()) else (.5, .5)


def h_offsets(cfg, plane):
    """The distances of those two H samples from E node ``plane`` in metres."""
    return cfg.h_offsets[plane] if getattr(cfg, "h_offsets", ()) else (propagation_pitch(cfg) / 2,) * 2


def longest_cell(cfg, plane=None):
    """The longest cell from the source plane to the planes the waves are split at."""
    if not getattr(cfg, "h_offsets", ()):
        return propagation_pitch(cfg)
    planes = ([cfg.x_index, cfg.ref_x] + [cfg.probe_x] * bool(cfg.splits_probe_wave)
              if plane is None else [plane])
    halves = [half for pair in cfg.h_offsets[min(planes):max(planes) + 1] for half in pair]
    return 2 * (jnp.max(jnp.stack(halves)) if any(is_tracer(half) for half in halves) else max(halves))


def offset_plane(source_m, source_index, offset, dx, *, grid=None, axis="x"):
    """Signed cell offset, integrating primal spacing on a graded axis."""
    if grid is None:
        return source_m + offset * dx
    cells = np.asarray(host_cells(grid, axis))
    target = source_index + offset
    lo, hi = sorted((source_index, target))
    return source_m + float(np.sum(cells[lo:hi])) * (1.0 if offset >= 0 else -1.0)


def entry_planes(entry, grid):
    """Source and measured reflection plane, without solving a mode."""
    axis = entry.direction[1]
    from rfx.model.waveguide_mesh import host_index
    index = host_index(grid, axis, entry.x_position)
    if hasattr(grid, "dx_arr"):
        pad = getattr(grid, f"pad_{axis}_lo")
        cells = np.asarray(host_cells(grid, axis))
        source = float(np.insert(np.cumsum(cells[pad:]), 0, 0.0)[index - pad])
        metric_grid = grid
    else:
        source = grid.node_of(axis, index)
        metric_grid = None
    sign = 1 if entry.direction.startswith("+") else -1
    reference = offset_plane(source, index, sign * entry.ref_offset,
                             float(host_cells(grid, axis)[index]),
                             grid=metric_grid, axis=axis)
    return source, reference
