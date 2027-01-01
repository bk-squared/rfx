"""Electric degrees of freedom retained by the discrete section operator."""

import numpy as np


def electric_keep(pec):
    """PEC edges and outer/terminal held rows carry no electric unknown."""
    keep = ~np.asarray(pec, dtype=bool).copy()
    keep[0, (0, -1), :] = False
    keep[0, :, (0, -1)] = False
    keep[1, :, (0, -1)] = False
    keep[2, (0, -1), :] = False
    keep[1, -1, :] = False
    keep[2, :, -1] = False
    return keep
