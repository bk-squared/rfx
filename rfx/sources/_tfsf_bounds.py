"""Inclusive total-field nodes measured inwards from realized face pads."""

from rfx.boundaries.depths import grid_face_depths


def grid_pads(grid):
    return {face.name: face.realized for face in grid_face_depths(grid)}


def axis_nodes(axis, size, margin, layers, pads):
    lo, hi = (layers, layers) if pads is None else (pads[axis + "_lo"], pads[axis + "_hi"])
    return lo + margin, size - 1 - hi - margin
