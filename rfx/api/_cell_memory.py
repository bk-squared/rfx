"""The memory a mesh takes for its cells, judged from the grid's shape before the first array of that size.

The count is a lower bound: the field components every time step holds together, or the three material
arrays every assembly holds together, whichever is more. A model that fits can therefore never be refused.
"""
from __future__ import annotations

import math

_AXES = "xyz"


def bytes_per_cell(sim) -> int:
    """Bytes that every solve of ``sim`` holds at once for each cell of its grid."""
    import jax.numpy as jnp
    import numpy as np
    from rfx._internal._precision import resolve_field_dtype
    field = np.dtype(resolve_field_dtype(sim._precision) or jnp.float32).itemsize
    components = 6 if getattr(sim, "_mode", "3d") == "3d" else 3
    return max(components * field, 3 * max(field, 4))


def _memory():
    """All a solve of this process could use, and what one device holds without paging."""
    import jax
    from rfx.api._record_memory import _host_memory, machine_memory
    one = machine_memory()
    if one.host:
        return one.limit, one
    try:
        every = machine_memory(jax.devices())
    except RuntimeError:
        every = one
    host = _host_memory()
    if every.limit is None or host.limit is None:
        return None, one
    return max(every.limit, host.limit), one


def _smallest_part(sim):
    """The drawn part whose thinnest side is the smallest, as ``(thickness, axis, name)``."""
    found = None
    parts = [(entry.shape, entry.material_name) for entry in sim._geometry]
    parts += [(sheet.shape, f"thin conductor {i}") for i, sheet in enumerate(sim._thin_conductors)]
    for index, (shape, name) in enumerate(parts):
        try:
            low, high = shape.bounding_box()
            sides = [(abs(float(b) - float(a)), axis) for a, b, axis in zip(low, high, _AXES)]
        except (AttributeError, NotImplementedError, TypeError):
            continue
        sides = [side for side in sides if side[0] > 1e-12]
        if sides and (found is None or min(sides)[0] < found[0]):
            found = (*min(sides), f"{name!r} (part {index + 1} of the drawing)")
    return found


def _spacings(sim):
    mesh = sim._resolve_mesh()
    steps = []
    for name in ("_dx_profile", "_dy_profile", "_dz_profile"):
        profile = mesh.get(name)
        steps.append(mesh.get("_dx") if profile is None else min(float(v) for v in profile))
    return None if any(step is None for step in steps) else [float(step) for step in steps]


def _origin(sim, spacings):
    declared = sim._declared_mesh
    if any(declared[name] is not None for name in ("_dx", "_dx_profile", "_dy_profile", "_dz_profile")):
        return " Use larger cells, a graded mesh or a smaller domain."
    part = None if spacings is None else _smallest_part(sim)
    if part is not None and any(step < part[0] <= 8 * step for step in spacings):
        return (f" rfx chose this mesh, and the thinnest part set its cell: {part[2]} is {part[0] * 1e3:.4g} mm "
                f"thick along {part[1]}. Draw a thin metal with zero thickness and give dx=.")
    return " rfx chose this mesh. Give dx= to set the cell yourself."


def judge_cells(sim, grid=None, *, subject="run"):
    """A finding where the cells alone do not fit, or None.

    ``error`` above everything this machine can hold, ``warning`` above what one device holds without
    paging or, for a large mesh, where the memory cannot be read.
    """
    from rfx.api._record_memory import _UNKNOWN_LIMIT_FLOOR, _size
    grid = sim._build_realized_grid() if grid is None else grid
    shape = tuple(int(n) for n in grid.shape)
    cells = math.prod(shape)
    each = bytes_per_cell(sim)
    need = cells * each
    if need <= 1e8:
        return None
    limit, memory = _memory()
    bound = memory.resident if memory.resident is not None else memory.limit
    if need <= (_UNKNOWN_LIMIT_FLOOR if bound is None else bound):
        return None
    from rfx.preflight._common import PreflightIssue
    from rfx.preflight.findings import Quantity, measured
    refused = limit is not None and need > limit
    has = "its memory cannot be read" if bound is None else f"{memory.where} has {_size(bound)}" + (
        f" ({_size(limit)} with all it can use)" if limit is not None and limit > bound else "")
    spacings = _spacings(sim)
    steps = "" if spacings is None else " The smallest cells are " + ", ".join(
        f"{step * 1e3:.4g} mm in {axis}" for step, axis in zip(spacings, _AXES)) + "."
    return PreflightIssue(measured(
        "{who}: the mesh has {cells:.3g} cells ({nx} x {ny} x {nz}) and needs at least {needed_text} "
        "({per_cell} for each cell), and {has}.{steps}{origin}",
        who=subject, cells=Quantity(cells, "cell"), nx=Quantity(shape[0], "cell"), ny=Quantity(shape[1], "cell"), nz=Quantity(shape[2], "cell"),
        needed_text=_size(need), per_cell=Quantity(each, "byte"), has=has, steps=steps,
        origin=_origin(sim, spacings),
        needed=Quantity(need, "byte", None if limit is None else int(limit)),
        expected=Quantity(need, "byte", None if bound is None else int(bound))),
        severity="error" if refused else "warning", code="cell_memory", source="cell_memory")


def admit_cells(sim, grid=None, *, subject="run", warn=True):
    """Refuse a mesh that cannot fit before the first array of its size."""
    from rfx.api._record_memory import _deliver
    finding = judge_cells(sim, grid, subject=subject)
    if finding is not None and (warn or finding.severity == "error"):
        _deliver(finding)
