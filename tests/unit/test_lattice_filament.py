"""The wire that a filament on the lattice stands for, against closed forms."""
import numpy as np

from tests._lattice_filament import filament_radius, on_wire


def test_square_cells_give_the_lattice_green_function():
    exact = np.exp(-np.euler_gamma) / np.sqrt(8)
    assert abs(filament_radius([2e-4] * 4, [2e-4] * 4) / 2e-4 - exact) < 2e-4


def test_oblong_cells_give_the_anisotropic_green_function():
    """Far from the line, the static lattice solution of cells a by b belongs to a wire of
    radius exp(-EulerGamma)/4 * sqrt(a^2 + b^2), which is the square's value at a = b."""
    for a, b in ((1.0, 1.0), (1.0, 1.4), (1.7, 1.0)):
        exact = np.exp(-np.euler_gamma) / 4 * np.hypot(a, b)
        assert abs(filament_radius([a] * 4, [b] * 4) / exact - 1) < 2e-3


def test_a_thinner_probe_adds_the_reactance_of_a_thin_wire():
    """2 pi f * 0.2 nH per mm * ln 2: 6.64 ohm for 3.175 mm at 2.4 GHz."""
    moved = on_wire(np.array([73.0 + 40.0j]), np.array([2.4e9]), 3.175e-3, 156e-6, 78e-6)
    np.testing.assert_allclose(moved, [73.0 + 46.637j], atol=2e-3)
