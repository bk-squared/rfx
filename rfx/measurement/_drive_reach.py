"""Distance from a drive to the points of the named records."""
from contextlib import contextmanager
from contextvars import ContextVar

import numpy as np

TRACED = "cannot judge: traced"
_COMPONENT_AXIS = {"ex": 0, "ey": 1, "ez": 2}
SHARED_SAMPLES: ContextVar[dict | None] = ContextVar("rfx_record_end_samples", default=None)


@contextmanager
def shared_drive_samples():
    """Sample each drive once while one result is judged, since every record asks for the end of the same drives."""
    token = SHARED_SAMPLES.set({})
    try:
        yield
    finally:
        SHARED_SAMPLES.reset(token)


def _drive_samples(waveform, n_steps, dt):
    import jax
    import jax.numpy as jnp
    from rfx.core.drives import ScaledPulse
    from rfx.core.jax_utils import is_tracer
    from rfx.sources.port_drive import PreparedDrive

    if isinstance(waveform, PreparedDrive):
        return waveform.samples
    if isinstance(waveform, ScaledPulse):
        table = np.asarray(waveform)[:n_steps]
        return np.pad(table, (0, n_steps - len(table)))
    if not callable(waveform):
        return waveform
    if dt is None or is_tracer(dt) or not np.isfinite(dt) or dt <= 0:
        return None
    shared = SHARED_SAMPLES.get()
    key = id(waveform), n_steps, float(dt), jnp.result_type(dt)
    if shared is not None and key in shared:
        return shared[key][1]
    with jax.ensure_compile_time_eval():
        times = jnp.arange(n_steps, dtype=jnp.float32) * dt
        samples = jax.vmap(waveform)(times)
    if shared is not None and not is_tracer(samples):
        shared[key] = waveform, samples
    return samples


def _record_points(records, grid):
    """Physical points of the named records (extents add their far end), None
    when one has no position, TRACED when a realized node is on a traced mesh."""
    from rfx.core.jax_utils import is_tracer

    points = []
    for record in records:
        if hasattr(record, "position"):
            if record.position is None:
                return None
            point = np.asarray(record.position, dtype=float)
            points.append(point)
            if getattr(record, "extent", None):
                end = point.copy()
                end[_COMPONENT_AXIS[record.component]] += record.extent
                points.append(end)
            continue
        values = ([grid.node_of(axis, getattr(record, index)) for axis, index in zip("xyz", "ijk")]
                  if all(hasattr(record, index) for index in "ijk") else list(record))
        if any(is_tracer(value) for value in values):
            return TRACED
        points.append(np.asarray(values, dtype=float))
    return points


def _node(grid, entry):
    return np.array([grid.node_of(axis, getattr(entry, index))
                     for axis, index in zip("xyz", "ijk")])


def _node_reach(grid, src):
    from rfx.model.floquet_source import FloquetSheet
    from rfx.sources.msl_mode_launch import ModeSheet
    if isinstance(src, ModeSheet):
        return _plane_reach(src.plane_axis, grid.node_of(src.plane_axis, src[src.plane_axis]))
    if isinstance(src, FloquetSheet):
        return _plane_reach(src.plane_axis, grid.node_of(src.plane_axis, src.normal_index))

    def reach(points):
        start = (_node(grid, src) if hasattr(src, "i")
                 else np.array([grid.node_of(axis, src[n]) for n, axis in enumerate("xyz")]))
        return max(float(np.linalg.norm(start - p)) for p in points)
    return reach


def _points_reach(starts):
    return lambda points: max(float(np.linalg.norm(start - p))
                              for start in starts for p in points)


def _plane_reach(axis, coordinate):
    return lambda points: max(abs(float(p[axis]) - coordinate) for p in points)
