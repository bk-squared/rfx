"""Resolve ring-down identification channels before the time loop."""
from rfx.errors import ConfigurationWarning
from contextlib import contextmanager
from contextvars import ContextVar
import inspect
import warnings

from rfx._internal._grid_metric import field_index


def resolve_identification_probes(probes, grid, pads, add, *, warn_duplicates=True):
    """Keep declared columns and warn once for repeated cell/component keys."""
    from rfx._traced_check import traced_check

    def interior(lower, upper, coord):
        if not (lower <= coord <= upper):
            raise ValueError("identification probe position is outside the probeable interior (absorber pad or domain)")

    keys = []
    groups = {}
    for number, (position, component) in enumerate(probes):
        for ax, coord in enumerate(position):
            lo = pads[ax]
            hi = grid.shape[ax] - int(getattr(grid, f"pad_{'xyz'[ax]}_hi", 0))
            traced_check("graded mesh", "identification probe bounds", interior,
                         grid.node_of(ax, lo), grid.node_of(ax, hi - 1), coord)
        idx = tuple(int(v) for v in field_index(grid, position, component))
        key = (component, idx)
        keys.append(key)
        groups.setdefault(key, []).append(number)
        add(component, idx, wire=False)
    duplicates = [indices for indices in groups.values() if len(indices) > 1]
    if duplicates and warn_duplicates:
        frame = inspect.currentframe().f_back
        stacklevel = 2
        while frame is not None and frame.f_globals.get("__name__", "").startswith("rfx."):
            stacklevel += 1
            frame = frame.f_back
        del frame
        warnings.warn(
            f"Duplicate ring-down identification probe indices {duplicates} "
            "(zero-based) resolve to the same cell and component and produce "
            "identical columns. Remove the repeated probes or move them to "
            "different cells.", ConfigurationWarning, stacklevel=stacklevel)
    return tuple(keys)


_ringdown_probes: ContextVar[tuple | None] = ContextVar("ringdown_probes", default=None)


@contextmanager
def ringdown_probes(probes, entries, entry_point):
    """Lend probes to lanes sharing the declaration list, including drive copies."""
    token = _ringdown_probes.set((probes, tuple(entries), entry_point))
    try:
        yield
    finally:
        _ringdown_probes.reset(token)


def read_ringdown_probes(probes, reader):
    """Return scoped entries; a changed declaration-list identity is an error."""
    context = _ringdown_probes.get()
    if context is None:
        return ()
    key, entries, entry_point = context
    if key is not probes:
        raise RuntimeError(f"{entry_point}: {reader} missed the ring-down probe-list key")
    return entries
