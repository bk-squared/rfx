"""Legacy drive declaration and record-coordinate compatibility adapters."""
from __future__ import annotations
import numpy as np
from rfx._internal._precision import resolve_coefficient_dtype
from rfx.measurement.record_end import (
    TRACED, STILL_ON, _COMPONENT_AXIS, source_end_step,
)

def injection_end(n_steps, dt, *, records=None, grid=None, sim=None,
                  sources=(), mag_sources=(), waveguide_ports=(), tfsf=None, tfsf_angle_deg=None,
                  return_detail=False):
    """The step after which every applied drive has ended, plus transit.

    ``records=None`` reads incident transit through TF/SF boxes (zero for other drives). Each
    drive adds the free-space transit from its farthest injecting point to
    the farthest record (an object with ``position`` and optional ``extent``,
    a low-level probe with ``i, j, k``, or a point). Drives:

    * ``sources``, ``mag_sources``: built tables (``.waveform`` or entry 4),
      zero padded or cut to ``n_steps`` as the loops read them, at their nodes;
    * ``waveguide_ports`` (sequence or mapping of configs): a driven port's
      ``e_inc_table``, held at its last entry past its end, from its source
      plane;
    * ``tfsf``: a built TF/SF config, its waveform plus launch and scattered transit;
    * ``sim``: what a run builds from the declarations: port and MSL
      waveforms sampled as the runners sample them (a port without one gets
      the default pulse), each Floquet port's table from its runner's builder,
      the TF/SF built from the declaration. A declared waveguide port needs
      its built config in ``waveguide_ports``; coaxial ports use their realized
      TEM source plane and declared pulse.

    Returns the step, or None when it cannot be judged. ``return_detail``
    returns ``(step, reason, rows)``, a row ``(name, kind, value)`` per drive,
    kind "ok", "still_on", "traced" or "unavailable". On a traced mesh (a
    design variable) a record at a realized node and the TF/SF box cannot be
    judged; declared positions still can.
    """
    from rfx.core.jax_utils import is_tracer

    from rfx.sources._sampling import field_time_step
    dt = field_time_step(dt, getattr(sim, "_precision", None))
    drives = []

    def refuse(name, kind, reason):
        drives.append((name, None, (kind, reason)))

    for kind, entries in (("source", sources), ("magnetic source", mag_sources)):
        for index, src in enumerate(entries or ()):
            table = src.waveform if hasattr(src, "waveform") else src[4]
            if table is not None and not is_tracer(table):
                table = np.asarray(table)[:n_steps]
                table = np.pad(table, (0, n_steps - len(table)))
            drives.append((f"{kind}[{index}]", table, _node_reach(grid, src)))
    if tfsf is not None:
        from rfx.measurement.settling import tfsf_source_drive
        if is_tracer(tfsf_angle_deg):
            refuse("TF/SF source", "traced", TRACED)
        else:
            if tfsf_angle_deg is not None:
                from rfx.sources.tfsf_2d import with_angle
                tfsf = with_angle(tfsf, tfsf_angle_deg)
            drives.append(("TF/SF source", *tfsf_source_drive(tfsf, grid)))
    configs = (list(waveguide_ports.values()) if hasattr(waveguide_ports, "values")
               else list(waveguide_ports or ()))
    for index, cfg in enumerate(configs):
        name = f"waveguide port[{index}]"
        table = getattr(cfg, "e_inc_table", None)
        if any(is_tracer(v) for v in (cfg.src_amp, table, getattr(cfg, "source_x_m", 0.))):
            refuse(name, "traced", TRACED)
            continue
        if not cfg.src_amp:
            continue
        if table is None or np.shape(table)[0] <= 1:
            refuse(name, "unavailable", f"cannot judge: {name} was initialised without dt, "
                   "so the incident table it applies is not available")
            continue
        table = np.asarray(table)[:n_steps]
        drives.append((name, np.pad(table, (0, n_steps - len(table)), mode="edge"),
                       _plane_reach("xyz".index(getattr(cfg, "normal_axis", "x")),
                                    float(getattr(cfg, "source_x_m", 0.)))))
    if sim is not None:
        _declared_drives(sim, n_steps, grid, bool(configs), drives, refuse, tfsf_angle_deg)

    rows, reasons = [], []
    points = None if records is None else _record_points(records, grid)
    if points is TRACED:
        reasons.append(TRACED)
        points = None
    elif records is not None and not points:
        reasons.append("cannot judge: a record has no position")
    end = 0
    for name, samples, reach in drives:
        if samples is None and isinstance(reach, tuple):
            rows.append((name, reach[0], None))
            reasons.append(reach[1])
            continue
        distance = (reach if not callable(reach) else
                    (reach(None) if name == "TF/SF source" else 0.0)
                    if points is None else reach(points) if points else None)
        value, detail = source_end_step([(samples, distance)], n_steps, dt, return_detail=True)
        if value is not None:
            rows.append((name, "ok", value))
            end = max(end, value)
        else:
            if (detail and detail[0] is not None and detail[0][1] > 0 and detail[0][2] >= len(detail[0][0])
                    and np.isfinite(detail[0][0]).all()):
                kind, why = "still_on", STILL_ON.format(source=name)
            elif is_tracer(dt) or is_tracer(samples):
                kind, why = "traced", TRACED
            else:
                kind, why = "unavailable", (
                    f"cannot judge: the end of {name} cannot be computed (its samples or "
                    "position are missing, nonfinite or of the wrong length)")
            rows.append((name, kind, None))
            reasons.append(why)
    if not rows:
        reasons.append("cannot judge: no drive")
    step = None if reasons else end
    reason = reasons[0] if reasons else ""
    return (step, reason, rows) if return_detail else step


def _declared_drives(sim, n_steps, grid, have_configs, drives, refuse, tfsf_angle_deg):
    """The drives a run builds from ``sim``'s declarations, for ``injection_end``."""
    from rfx.sources.sources import GaussianPulse
    from rfx.core.jax_utils import is_tracer

    if getattr(sim, "_waveguide_ports", ()) and not have_configs:
        refuse("waveguide port", "unavailable",
               "cannot judge: the waveguide port's built configuration is not available")
    for pe in (*getattr(sim, "_ports", ()), *getattr(sim, "_msl_ports", ())):
        if getattr(pe, "impedance", None) != 0 and not getattr(pe, "excite", True):
            continue
        waveform = pe.waveform
        if waveform is None:
            waveform = GaussianPulse(f0=sim._freq_max / 2, bandwidth=0.8)
        name = f"port at {getattr(pe, 'position', None)}"
        if getattr(pe, "position", None) is None:
            refuse(name, "unavailable", f"cannot judge: {name} has no position")
            continue
        starts = [np.asarray(pe.position, dtype=float)]
        if getattr(pe, "extent", None):
            end = starts[0].copy()
            end[_COMPONENT_AXIS[pe.component]] += pe.extent
            starts.append(end)
        drives.append((name, waveform, _points_reach(starts)))
    for index, pe in enumerate(getattr(sim, "_floquet_ports", ())):
        name = f"Floquet port[{index}]"
        if grid is None:
            refuse(name, "unavailable", f"cannot judge: {name} needs the grid its table is built on")
            continue
        import jax
        from rfx.floquet import floquet_port_source
        with jax.ensure_compile_time_eval():
            center, spec = floquet_port_source(grid, pe, sim._freq_max, sim._domain, n_steps, dtype=resolve_coefficient_dtype(sim._precision))
            table = np.asarray(spec.waveform)
        drives.append((name, table, _points_reach([np.asarray(center)])))
    tf = getattr(sim, "_tfsf", None)
    if tf is not None:
        if is_tracer(tfsf_angle_deg):
            refuse("TF/SF source", "traced", TRACED)
        elif grid is None:
            refuse("TF/SF source", "unavailable", "cannot judge: TF/SF needs the grid it is built on")
        else:
            from rfx.measurement.settling import tfsf_source_drive
            from rfx.sources.tfsf import tfsf_from_declaration
            cfg, _ = tfsf_from_declaration(tf, grid, sim._freq_max, line_steps=n_steps, dtype=resolve_coefficient_dtype(sim._precision))
            if tfsf_angle_deg is not None:
                from rfx.sources.tfsf_2d import with_angle
                cfg = with_angle(cfg, tfsf_angle_deg)
            drives.append(("TF/SF source", *tfsf_source_drive(cfg, grid)))
    for index, port in enumerate(getattr(sim, "_coaxial_ports", ()) or ()):
        from .coax_port import declared_drive
        if grid is None:
            refuse(f"coaxial port[{index}]", "unavailable", "coax drive needs its realized grid")
        else:
            for kind, (waveform, point) in zip(("E", "H"), declared_drive(sim, grid, port)):
                drives.append((f"coaxial port[{index}] {kind}", waveform, _points_reach([np.asarray(point)])))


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

