"""Tests for 3D visualization module."""

import os
import pytest

import matplotlib
matplotlib.use("Agg")

from rfx import Simulation, Box, GaussianPulse
from rfx.visualize3d import (
    plot_geometry_3d, plot_field_3d, save_field_vtk, save_screenshot,
)


@pytest.fixture
def simple_sim():
    """A simple board: ground foil, substrate, trace foil.

    Ownership (#931 §1.5): ground and trace are foil, declared as SHEETS —
    zero-thickness Boxes on the substrate's two faces. Drawn one cell thick
    they were volumes, and the ground's cell then overlapped the substrate's,
    which is exactly the stack-up ambiguity #702 was about: under the contract
    a sheet owns no cell, so the substrate keeps its whole 2 mm.

    The board is lifted one cell off z = 0 so the ground has vacuum under it.
    Sitting on the domain floor it did not: the CPML pad extension replicates
    the substrate into the pad, which puts laminate on BOTH sides of the ground
    plane and (correctly) trips the buried-sheet warning.
    """
    sim = Simulation(snap="declared", freq_max=5e9, domain=(0.02, 0.02, 0.01), dx=0.001)
    sim.add_material("substrate", eps_r=4.4, sigma=0.01)
    sim.add(Box((0, 0, 0.001), (0.02, 0.02, 0.001)), material="pec")
    sim.add(Box((0, 0, 0.001), (0.02, 0.02, 0.003)), material="substrate")
    sim.add(Box((0.005, 0.005, 0.003), (0.015, 0.015, 0.003)), material="pec")
    sim.add_port(
        position=(0.01, 0.01, 0.002),
        component="ez",
        waveform=GaussianPulse(f0=3e9),
        extent=0.001,
    )
    return sim


def test_plot_geometry_3d_mpl(simple_sim):
    """plot_geometry_3d should produce a matplotlib figure."""
    fig = plot_geometry_3d(simple_sim, backend="matplotlib")
    assert fig is not None
    import matplotlib.pyplot as plt
    plt.close(fig)


def test_plot_field_3d_mpl(simple_sim):
    """plot_field_3d should produce a figure from simulation state."""
    result = simple_sim.run(n_steps=50, compute_s_params=False)
    grid = simple_sim._build_grid()
    fig = plot_field_3d(result.state, grid, component="ez", backend="matplotlib")
    assert fig is not None
    import matplotlib.pyplot as plt
    plt.close(fig)


def test_save_field_vtk(simple_sim, tmp_path):
    """save_field_vtk should write a VTK file."""
    result = simple_sim.run(n_steps=50, compute_s_params=False)
    grid = simple_sim._build_grid()
    out = save_field_vtk(result.state, grid, str(tmp_path / "test_field"),
                         components=("ez",))
    assert os.path.exists(out)
    assert out.endswith(".vtk")
    assert os.path.getsize(out) > 100


def test_save_screenshot(simple_sim, tmp_path):
    """save_screenshot should write a PNG file."""
    out = save_screenshot(simple_sim, filename=str(tmp_path / "test_geom"),
                          dpi=72)
    assert os.path.exists(out)
    assert out.endswith(".png")
    assert os.path.getsize(out) > 1000


def test_save_screenshot_with_field(simple_sim, tmp_path):
    """save_screenshot with state should write a PNG with field overlay."""
    result = simple_sim.run(n_steps=50, compute_s_params=False)
    out = save_screenshot(simple_sim, state=result.state,
                          filename=str(tmp_path / "test_field"),
                          dpi=72)
    assert os.path.exists(out)
    assert out.endswith(".png")


def test_the_two_foils_realize_as_sheets_and_leave_the_substrate_whole(simple_sim):
    """Build-time (no solve) ownership check for the fixture above (#931 §1.7).

    Two sheets on the substrate's two faces, no PEC cell anywhere, and the
    substrate's permittivity written at the ground plane too — which is the
    "a sheet owns no cell" clause read on a stack-up whose dielectric and
    metal were drawn on the same plane.
    """
    import numpy as np
    from tests._realized_geometry import (
        assert_sheet_planes, assert_wall_planes, node_index, realized)

    rz = realized(simple_sim)
    assert rz.pec_mask is None, "foil declared as a sheet owns no cell"
    assert_sheet_planes(simple_sim, 2, expected_m=(0.001, 0.003),
                        what="ground and trace")
    assert_wall_planes(simple_sim, 2, expected_m=(0.001, 0.003),
                       what="ground and trace")

    grid = simple_sim._build_grid()
    mats = simple_sim._assemble_materials(grid, pec_sheets=[])[0]
    i, j = grid.shape[0] // 2, grid.shape[1] // 2
    k_gnd = node_index(grid, 2, 0.001)
    assert float(np.asarray(mats.eps_r)[i, j, k_gnd]) == pytest.approx(4.4)


def _box_bounds_mm(sim, axes):
    return sorted(
        tuple(corner[a] * 1e3 for corner in (entry.shape.corner_lo, entry.shape.corner_hi)
              for a in axes)
        for entry in sim._geometry
    )


def test_plot_geometry_3d_mpl_renders_all_box_entries(simple_sim, monkeypatch):
    """Matplotlib 3D geometry plot renders a Poly3DCollection for every Box entry."""
    import matplotlib.pyplot as plt
    import numpy as np
    from mpl_toolkits.mplot3d.art3d import Poly3DCollection

    bounds = {}
    set_verts = Poly3DCollection.set_verts

    def capture(collection, verts, *args, **kwargs):
        points = np.asarray(verts).reshape(-1, 3)
        bounds[collection] = (*points.min(axis=0), *points.max(axis=0))
        return set_verts(collection, verts, *args, **kwargs)

    monkeypatch.setattr(Poly3DCollection, "set_verts", capture)
    fig = plot_geometry_3d(
        simple_sim, show_domain=False, show_ports=False, backend="matplotlib",
    )
    try:
        collections = fig.axes[0].collections
        assert len(collections) == len(simple_sim._geometry)
        assert sorted(bounds[c] for c in collections) == _box_bounds_mm(simple_sim, (0, 1, 2))
    finally:
        plt.close(fig)


def test_plot_geometry_3d_mpl_2d_fallback_renders_all_box_entries(
    simple_sim, monkeypatch,
):
    """Matplotlib 2D multi-view fallback renders a rectangle patch for every Box entry."""
    import matplotlib.pyplot as plt

    monkeypatch.setattr("rfx.visualize3d._mpl3d", lambda: None)
    fig = plot_geometry_3d(
        simple_sim, show_domain=False, show_ports=False, backend="matplotlib",
    )
    try:
        assert len(fig.axes) == 3
        for ax, axes in zip(fig.axes, ((0, 1), (0, 2), (1, 2)), strict=True):
            assert len(ax.patches) == len(simple_sim._geometry)
            drawn = sorted(tuple(patch.get_bbox().extents) for patch in ax.patches)
            assert drawn == _box_bounds_mm(simple_sim, axes)
    finally:
        plt.close(fig)


def test_plot_geometry_3d_pyvista_renders_all_box_entries(simple_sim, monkeypatch):
    """PyVista geometry plot adds a box mesh with scaled corner bounds for every Box entry."""
    class _FakePlotter:
        def __init__(self, off_screen=True):
            self.off_screen = off_screen
            self.meshes = []

        def add_mesh(self, mesh, **kwargs):
            self.meshes.append((mesh, kwargs))

        def add_axes(self):
            return None

        def set_background(self, color):
            self.background = color

        def add_title(self, title):
            self.title = title

    class _FakePyVista:
        Plotter = _FakePlotter

        @staticmethod
        def Box(bounds):
            return ("box", list(bounds))

        @staticmethod
        def Line(p0, p1):
            return ("line", list(p0), list(p1))

    monkeypatch.setattr("rfx.visualize3d._pyvista", lambda required=False: _FakePyVista)
    pl = plot_geometry_3d(
        simple_sim, show_domain=False, show_ports=False, backend="pyvista",
    )
    assert len(pl.meshes) == len(simple_sim._geometry)
    for (mesh_kind, bounds), entry in zip((m for m, _ in pl.meshes), simple_sim._geometry):
        assert mesh_kind == "box"
        lo, hi = entry.shape.corner_lo, entry.shape.corner_hi
        expected = [lo[0] * 1e3, hi[0] * 1e3, lo[1] * 1e3, hi[1] * 1e3, lo[2] * 1e3, hi[2] * 1e3]
        assert bounds == pytest.approx(expected)


@pytest.mark.parametrize("renderer", ("matplotlib", "matplotlib-2d", "pyvista"))
def test_plot_geometry_3d_does_not_draw_sphere_as_solid_box(renderer, monkeypatch):
    """An enclosing bound is not the curved shape's material geometry."""
    from types import SimpleNamespace
    import matplotlib.pyplot as plt
    from rfx import Sphere

    sim = Simulation(freq_max=5e9, domain=(0.02, 0.02, 0.02), dx=0.001)
    sim.add(Sphere(center=(0.01, 0.01, 0.01), radius=0.002), material="pec")
    meshes = []
    if renderer == "pyvista":
        plotter = SimpleNamespace(
            add_mesh=lambda *args, **kwargs: meshes.append(args),
            add_axes=lambda: None,
            set_background=lambda color: None,
        )
        pv = SimpleNamespace(Plotter=lambda **kwargs: plotter, Box=lambda bounds: bounds)
        monkeypatch.setattr("rfx.visualize3d._pyvista", lambda required=False: pv)
    elif renderer == "matplotlib-2d":
        monkeypatch.setattr("rfx.visualize3d._mpl3d", lambda: None)

    backend = "pyvista" if renderer == "pyvista" else "matplotlib"
    result = plot_geometry_3d(sim, show_domain=False, show_ports=False, backend=backend)
    if renderer == "pyvista":
        assert meshes == [], "Sphere must not become a filled cuboid"
    else:
        try:
            if renderer == "matplotlib-2d":
                assert len(result.axes) == 3
                assert all(len(ax.patches) == 0 for ax in result.axes)
            else:
                assert len(result.axes[0].collections) == 0
        finally:
            plt.close(result)
