"""Synthetic field rendering preserves geometry and amplitude selection."""

from pathlib import Path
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
    values = np.broadcast_to(np.linspace(0, 2, grid.shape[0])[:, None, None], grid.shape)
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
            assert fig.axes[0].get_title() == "Simulation Geometry"
            saved.append((len(fig.axes), len(fig.axes[0].lines), len(fig.axes[0].collections)))
        else:
            for ax in fig.axes[:3]:
                field_order = ax.collections[0].get_zorder()
                assert all(field_order < patch.get_zorder() for patch in ax.patches)
                assert all(field_order < line.get_zorder() for line in ax.lines)
            saved.append([(len(ax.patches), len(ax.lines), len(ax.collections))
                          for ax in fig.axes[:3]])
        return original(fig, *args, **kwargs)

    monkeypatch.setattr(Figure, "savefig", capture)
    prior = plt.get_fignums()
    path = visual.save_screenshot(sim, state, str(tmp_path / "overlay"), dpi=120)
    assert plt.get_fignums() == prior
    assert (tmp_path / "overlay.png").stat().st_size > 100
    assert path.endswith("overlay.png")
    print(f"screenshot three_d={three_d}: artists={saved}", file=sys.stderr)
    if three_d:
        assert saved == [(1, 6, 4)], "domain, port and three field slices must share one axes"
    else:
        assert saved == [[(1, 1, 1)] * 3], "each slice must retain the domain and port overlay"


@pytest.mark.parametrize("three_d", [True, False])
@pytest.mark.parametrize("shape", [(6, 4, 3), (5, 3, 3), (4, 5, 3)])
def test_screenshot_rejects_slices_from_a_different_grid(tmp_path, monkeypatch, three_d, shape):
    sim = Simulation(freq_max=10e9, domain=(0.004, 0.003, 0.002), dx=0.001, boundary="pec")
    grid = sim._build_realized_grid()
    assert grid.shape == (5, 4, 3)
    if not three_d:
        monkeypatch.setattr(visual, "_mpl3d", lambda: None)
    stem = tmp_path / "view.v2"
    target = tmp_path / "view.v2.png"
    if three_d:
        target.write_bytes(b"previous")
    state = SimpleNamespace(hx=np.ones(shape))
    prior = plt.get_fignums()
    with pytest.raises(ValueError, match="hx") as exc:
        visual.save_screenshot(sim, state, str(stem), component="hx", dpi=40)
    assert str(shape) in str(exc.value)
    assert str(grid.shape) in str(exc.value)
    assert plt.get_fignums() == prior
    assert list(tmp_path.iterdir()) == ([target] if three_d else [])
    if three_d:
        assert target.read_bytes() == b"previous"


@pytest.mark.parametrize("existing", [True, False])
@pytest.mark.parametrize("stage", ["component", "overlay", "save"])
def test_failed_screenshot_preserves_file_and_open_figures(scene, tmp_path, monkeypatch, existing, stage):
    from matplotlib.figure import Figure

    sim, _, state = scene
    stem = tmp_path / "view.v2"
    target = tmp_path / "view.v2.png"
    if existing:
        visual.save_screenshot(sim, filename=str(stem), dpi=40)
        before = target.read_bytes()

    error = TimeoutError(stage)
    calls = []

    def interrupt(*args, **kwargs):
        calls.append(stage)
        if stage == "save":
            Path(args[1]).write_bytes(b"partial")
        raise error

    if stage == "component":
        state = type("UnreadableField", (), {"ez": property(interrupt)})()
    elif stage == "overlay":
        monkeypatch.setattr(visual, "_plot_field_mpl", interrupt)
    else:
        monkeypatch.setattr(Figure, "savefig", interrupt)

    caller = plt.figure()
    try:
        prior = plt.get_fignums()
        with pytest.raises(TimeoutError) as caught:
            visual.save_screenshot(sim, state, str(stem), dpi=40)
        assert caught.value is error
        assert calls == [stage]
        assert plt.get_fignums() == prior
        assert plt.figure(caller.number) is caller
        assert list(tmp_path.iterdir()) == ([target] if existing else [])
        if existing:
            assert target.read_bytes() == before
    finally:
        plt.close(caller)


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
    amplitudes = np.abs(state.ez)
    peak = amplitudes.max()
    i, j, k = (n // 2 for n in grid.shape)
    slices = (amplitudes[:, :, k], amplitudes[:, j, :], amplitudes[i, :, :])
    thresholds = (0.25, 0.75)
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
        for threshold in thresholds:
            fig = visual.plot_field_3d(state, grid, threshold=threshold,
                                      backend="pyvista" if backend == "pyvista" else "matplotlib")
            figures.append(fig)
            if backend == "matplotlib-2d":
                masks.extend(np.ma.getmaskarray(ax.collections[0].get_array()) for ax in fig.axes[:3])
        if backend == "pyvista":
            for item, threshold in zip(captured, thresholds, strict=True):
                opacity = np.asarray(item["opacity"])
                assert opacity.ndim == 1, "threshold needs an explicit opacity transfer table"
                assert opacity.dtype == np.uint8
                np.testing.assert_array_equal(np.unique(opacity), [0, 127])
                np.testing.assert_array_equal(item["clim"], [-peak, peak])
                levels = np.linspace(*item["clim"], opacity.size)
                np.testing.assert_array_equal(opacity > 0, np.abs(levels) >= threshold * peak)
        else:
            expected = [slc >= threshold * peak for threshold in thresholds for slc in slices]
            if backend == "matplotlib":
                for colors, visible in zip(captured, expected, strict=True):
                    np.testing.assert_array_equal(colors[..., 3] > 0, visible)
            else:
                for mask, visible in zip(masks, expected, strict=True):
                    np.testing.assert_array_equal(mask, ~visible[:-1, :-1].T)
    finally:
        for fig in figures:
            if backend != "pyvista":
                plt.close(fig)


def test_pyvista_lookup_table_keeps_visible_opacity(scene, monkeypatch):
    """Exercise real PyVista transfer and byte-alpha lookup when installed."""
    pv = pytest.importorskip("pyvista", reason="PyVista visualization extra is not installed")
    from pyvista.plotting.lookup_table import LookupTable
    from pyvista.plotting.tools import opacity_transfer_function

    print(f"PyVista installed version={pv.__version__}", file=sys.stderr)
    _, grid, state = scene
    _, calls = _pyvista_double(monkeypatch)
    visual.plot_field_3d(state, grid, backend="pyvista", threshold=0.75)
    table = calls[0]["opacity"]
    transferred = opacity_transfer_function(table, 256)
    lut = LookupTable(n_values=256)
    lut.apply_opacity(table)
    expected = np.where(np.abs(np.linspace(-1, 1, 256)) >= 0.75, 127, 0)
    np.testing.assert_array_equal(transferred, expected)
    np.testing.assert_array_equal(lut.values[:, -1], expected)
