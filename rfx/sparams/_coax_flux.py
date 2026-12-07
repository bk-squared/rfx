"""Refuse flux windows that can see a calculator's shielded coax feed end."""
import numpy as np

from rfx.errors import RfxRefusal


def refuse_feed_region_flux(entries, grid, domain, name, *, low, high=None):
    """Judge every axial endpoint, including tangential finite windows."""
    for entry in entries or ():
        if entry.axis == 'z':
            lo = hi = int(grid.position_to_index((0., 0., entry.coordinate))[2])
        elif entry.size is None:
            lo, hi = grid.pad_z_lo, grid.shape[2] - 1 - grid.pad_z_hi
        else:
            center = domain[2] / 2 if entry.center is None else entry.center[1]
            extent = entry.size[1] / 2
            lo = int(np.floor((center - extent) / grid.dx)) + grid.pad_z_lo
            hi = int(np.ceil((center + extent) / grid.dx)) + grid.pad_z_lo
        side = 'bottom' if lo <= low else 'top' if high is not None and hi >= high else None
        if side is not None:
            raise RfxRefusal(f'{name}(): extra flux monitor {entry.name!r} reaches the shielded {side} feed end '
                             '(at or beyond its feed sheet); keep the monitor inside the active TEM section')
