"""Tests for Smith chart plotting.

Validates that plot_smith runs without error and returns Axes objects.
Uses matplotlib Agg backend to avoid display requirements.
"""

import numpy as np
import pytest

try:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    HAS_MPL = True
except ImportError:
    HAS_MPL = False


@pytest.mark.skipif(not HAS_MPL, reason="matplotlib not installed")
def test_reactance_arcs_stay_on_the_correct_half_plane():
    import matplotlib.pyplot as plt
    from rfx.smith import _draw_reactance_arc

    fig, ax = plt.subplots()
    for reactance in (1.0, -1.0):
        _draw_reactance_arc(ax, reactance, 1.0 / abs(reactance))
        x, y = ax.lines[-1].get_data()
        assert len(x) > 0
        assert np.all(reactance * y >= -1e-6)
        assert np.max(reactance * y) > 0.1
        assert np.all(x * x + y * y <= 1.0 + 1e-6)
    plt.close(fig)


@pytest.mark.skipif(not HAS_MPL, reason="matplotlib not installed")
def test_smith_grid_draws_five_reactance_arcs_in_each_half_plane():
    from rfx.smith import _draw_smith_grid

    fig, ax = plt.subplots()
    _draw_smith_grid(ax)
    arcs = [np.asarray(line.get_ydata()) for line in ax.lines
            if line.get_color() == "0.70" and len(line.get_xdata()) > 2]
    assert len(arcs) == 10
    assert sum(y.max() <= 1e-6 and y.min() < -0.1 for y in arcs) == 5
    assert sum(y.min() >= -1e-6 and y.max() > 0.1 for y in arcs) == 5
    plt.close(fig)


@pytest.mark.skipif(not HAS_MPL, reason="matplotlib not installed")
def test_smith_creates_figure():
    """plot_smith with minimal input should return an Axes."""
    from rfx.smith import plot_smith

    n = 50
    freqs = np.linspace(1e9, 10e9, n)
    gamma = 0.5 * np.exp(1j * np.linspace(0, 2 * np.pi, n))

    ax = plot_smith(gamma, freqs)
    assert ax is not None
    assert hasattr(ax, "figure")
    assert hasattr(ax.figure, "savefig")
    plt.close(ax.figure)
    print("\ntest_smith_creates_figure: OK")


@pytest.mark.skipif(not HAS_MPL, reason="matplotlib not installed")
def test_smith_with_real_data():
    """Plot S11 = (Z - Z0) / (Z + Z0) for known impedances.

    At Z = Z0, S11 = 0 is the chart centre.
    """
    from rfx.smith import plot_smith

    z0 = 50.0
    MIN_RESISTANCE_OHM = 10
    MAX_RESISTANCE_OHM = 200
    z_real = np.linspace(MIN_RESISTANCE_OHM, MAX_RESISTANCE_OHM, 100)
    s11 = (z_real - z0) / (z_real + z0)
    freqs = np.linspace(1e9, 5e9, 100)

    ax = plot_smith(s11.astype(complex), freqs, z0=z0)
    assert ax is not None

    trajectory = next(line for line in ax.lines if line.get_zorder() == 3)
    assert np.allclose(trajectory.get_ydata(), 0.0)
    idx_match = np.argmin(np.abs(z_real - z0))
    assert abs(trajectory.get_xdata()[idx_match]) < 0.05

    plt.close(ax.figure)

    z_complex = 50 + 1j * np.linspace(-100, 100, 100)
    s11_complex = (z_complex - z0) / (z_complex + z0)
    freqs2 = np.linspace(1e9, 5e9, 100)
    ax2 = plot_smith(s11_complex, freqs2, z0=z0)
    assert ax2 is not None
    trajectory2 = next(line for line in ax2.lines if line.get_zorder() == 3)
    assert np.all(np.hypot(trajectory2.get_xdata(), trajectory2.get_ydata()) <= 1.0 + 1e-10)
    plt.close(ax2.figure)
    print("\ntest_smith_with_real_data: OK")


@pytest.mark.skipif(not HAS_MPL, reason="matplotlib not installed")
def test_smith_markers():
    """Frequency markers should not raise and should add annotations."""
    from rfx.smith import plot_smith

    n = 80
    freqs = np.linspace(1e9, 10e9, n)
    gamma = 0.6 * np.exp(1j * np.linspace(0, np.pi, n))

    marker_freqs = [2e9, 5e9, 8e9]
    ax = plot_smith(gamma, freqs, markers=marker_freqs)
    assert ax is not None

    texts = [t.get_text() for t in ax.texts]
    assert any("GHz" in t for t in texts), f"Expected GHz markers, got {texts}"
    plt.close(ax.figure)
    print("\ntest_smith_markers: OK")


@pytest.mark.skipif(not HAS_MPL, reason="matplotlib not installed")
def test_smith_custom_ax():
    """plot_smith should draw on a user-provided Axes."""
    from rfx.smith import plot_smith

    fig, ax_in = plt.subplots(figsize=(7, 7))
    n = 40
    freqs = np.linspace(2e9, 6e9, n)
    gamma = 0.3 * np.exp(1j * np.linspace(0, np.pi / 2, n))

    ax_out = plot_smith(gamma, freqs, ax=ax_in, show_vswr=False)
    assert ax_out is ax_in
    plt.close(fig)
    print("\ntest_smith_custom_ax: OK")
