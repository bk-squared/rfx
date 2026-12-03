"""Synthetic field rendering preserves geometry and amplitude selection."""

from types import SimpleNamespace
import sys

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pytest

from rfx import GaussianPulse, Simulation
import rfx.visualize3d as visual


@pytest.fixture
def scene():
    sim = Simulation(freq_max=10e9, domain=(0.004, 0.004, 0.004),
                     dx=0.001, boundary="pec")
    sim.add_port(position=(0.002, 0.002, 0.002), component="ez",
                 waveform=GaussianPulse(f0=5e9), extent=0.001)
    grid = sim._build_realized_grid()
    values = np.broadcast_to(np.linspace(0, 1, grid.shape[0])[:, None, None], grid.shape)
    return sim, grid, SimpleNamespace(ez=values)


@pytest.mark.parametrize("three_d", [True, False])
def test_screenshot_retains_geometry_and_field_on_same_axes(scene, monkeypatch, tmp_path, three_d):
    from matplotlib.figure import Figure

    sim, _, state = scene
    if not three_d:
        monkeypatch.setattr(visual, "_mpl3d", lambda: None)
    saved = []
    original = Figure.savefig

    def capture(fig, *args, **kwargs):
        if three_d:
            saved.append((len(fig.axes), len(fig.axes[0].lines), len(fig.axes[0].collections)))
        else:
            saved.append([(len(ax.patches), len(ax.lines), len(ax.collections))
                          for ax in fig.axes[:3]])
        return original(fig, *args, **kwargs)

    monkeypatch.setattr(Figure, "savefig", capture)
    path = visual.save_screenshot(sim, state, str(tmp_path / "overlay"), dpi=40)
    assert (tmp_path / "overlay.png").stat().st_size > 100
    assert path.endswith("overlay.png")
    print(f"screenshot three_d={three_d}: artists={saved}", file=sys.stderr)
    if three_d:
        assert saved == [(1, 6, 4)], "domain, port and three field slices must share one axes"
    else:
        assert saved == [[(1, 1, 1)] * 3], "each slice must retain the domain and port overlay"


def _pyvista_double(monkeypatch):
    meshes, volumes = [], []

    class Mesh:
        def __init__(self, *axes):
            self.axes = tuple(np.asarray(axis) for axis in axes)
            self.cell_data = {}
            self.point_data = {}
            meshes.append(self)

        def save(self, path):
            from pathlib import Path
            Path(path).write_text("synthetic VTK renderer double")

    class Plotter:
        def __init__(self, **kwargs):
            pass

        def add_volume(self, mesh, **kwargs):
            volumes.append(kwargs)

        def add_axes(self):
            pass

        def set_background(self, color):
            pass

    monkeypatch.setattr(visual, "_pyvista", lambda **kwargs: SimpleNamespace(
        RectilinearGrid=Mesh, Plotter=Plotter))
    return meshes, volumes


@pytest.mark.parametrize("backend", ["matplotlib", "matplotlib-2d", "pyvista"])
@pytest.mark.parametrize("sign", [-1, 1])
def test_threshold_filters_fraction_of_absolute_peak(scene, monkeypatch, backend, sign):
    _, grid, original_state = scene
    state = SimpleNamespace(ez=sign * original_state.ez)
    captured = []
    if backend == "pyvista":
        _, captured = _pyvista_double(monkeypatch)
    elif backend == "matplotlib-2d":
        monkeypatch.setattr(visual, "_mpl3d", lambda: None)
    else:
        from mpl_toolkits.mplot3d.axes3d import Axes3D
        original = Axes3D.plot_surface

        def surface(self, *args, **kwargs):
            captured.append(np.array(kwargs["facecolors"]))
            return original(self, *args, **kwargs)

        monkeypatch.setattr(Axes3D, "plot_surface", surface)
    figures = []
    masks = []
    try:
        for threshold in (0.25, 0.75):
            fig = visual.plot_field_3d(state, grid, threshold=threshold,
                                      backend="pyvista" if backend == "pyvista" else "matplotlib")
            figures.append(fig)
            if backend == "matplotlib-2d":
                masks.append(np.ma.getmaskarray(fig.axes[0].collections[0].get_array()))
        if backend == "pyvista":
            low, high = (np.asarray(item["opacity"]) for item in captured)
            assert low.ndim == high.ndim == 1, "threshold needs an explicit opacity transfer table"
            levels = np.linspace(-1, 1, low.size)
            np.testing.assert_array_equal(low > 0, np.abs(levels) >= 0.25)
            np.testing.assert_array_equal(high > 0, np.abs(levels) >= 0.75)
        elif backend == "matplotlib":
            np.testing.assert_array_equal(captured[0][..., 3] > 0, np.abs(state.ez[:, :, 2]) >= 0.25)
            np.testing.assert_array_equal(captured[3][..., 3] > 0, np.abs(state.ez[:, :, 2]) >= 0.75)
        else:
            expected = state.ez[:-1, :-1, 2].T
            np.testing.assert_array_equal(masks[0], np.abs(expected) < 0.25)
            np.testing.assert_array_equal(masks[1], np.abs(expected) < 0.75)
    finally:
        for fig in figures:
            if backend != "pyvista":
                plt.close(fig)
