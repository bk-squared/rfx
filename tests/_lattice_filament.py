"""The round wire that a filament on one line of Yee edges stands for, and its reactance.

A lattice filament has the inductance of a thin round wire whose radius follows the cells around it. For square
cells the static lattice Green function gives exp(-EulerGamma)/sqrt(8) = 0.1985 of the cell. For other cells
`filament_radius` solves the static lattice problem.
"""
import numpy as np

MU_0 = 4e-7 * np.pi


def filament_radius(x_cells, y_cells, pad=60):
    """Radius of the wire at the middle node of ``x_cells`` by ``y_cells`` (even counts); the outer cells continue."""
    def lines(cells):
        cells = np.asarray(cells, dtype=float)
        assert cells.size % 2 == 0, "the filament stands at the middle node"
        cells = np.concatenate([np.full(pad, cells[0]), cells, np.full(pad, cells[-1])])
        at = np.concatenate([[0.0], np.cumsum(cells)])
        return cells, at - at[cells.size // 2]

    def modes(cells):
        dual = (cells[:-1] + cells[1:]) / 2
        scale = 1 / np.sqrt(dual)
        stiff = (np.diag(1 / cells[:-1] + 1 / cells[1:])
                 - np.diag(1 / cells[1:-1], 1) - np.diag(1 / cells[1:-1], -1))
        return (*np.linalg.eigh(scale[:, None] * stiff * scale), scale, dual)

    (dx, x), (dy, y) = lines(x_cells), lines(y_cells)
    (lx, vx, sx, wx), (ly, vy, sy, wy) = modes(dx), modes(dy)

    def far(a, b):
        return -np.log(np.hypot(a, b)) / (2 * np.pi)

    load = np.zeros((dx.size - 1, dy.size - 1))
    middle = dx.size // 2 - 1, dy.size // 2 - 1
    load[middle] = 1.0
    load[0] += far(x[0], y[1:-1]) * wy / dx[0]
    load[-1] += far(x[-1], y[1:-1]) * wy / dx[-1]
    load[:, 0] += far(x[1:-1], y[0]) * wx / dy[0]
    load[:, -1] += far(x[1:-1], y[-1]) * wx / dy[-1]
    solved = vx.T @ (sx[:, None] * load * sy) @ vy / (lx[:, None] + ly)
    potential = (sx[:, None] * (vx @ solved @ vy.T) * sy)[middle]
    return float(np.exp(-2 * np.pi * potential))


def on_wire(impedance, freqs_hz, length, radius, target_radius):
    """``impedance`` of a probe of ``length`` after its radius changes: j omega mu0 l / (2 pi) ln(radius / target)."""
    return (np.asarray(impedance, dtype=complex)
            + 1j * np.asarray(freqs_hz, dtype=float) * MU_0 * length * np.log(radius / target_radius))
