"""Grid selection and physical coordinates agree with nonuniform solves."""

from types import SimpleNamespace

import numpy as np
import pytest

matplotlib = pytest.importorskip("matplotlib")
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

from rfx import Box, Simulation  # noqa: E402


def _graded_sim(axis):
    profile = ([0.0005, 0.0015, 0.002] if axis == "z"
               else [0.0005, 0.0015, 0.0015, 0.0005])
    sim = Simulation(
        freq_max=10e9, domain=(0.004, 0.004, 0.004), dx=0.0005,
        boundary="pec", **{f"d{axis}_profile": np.array(profile)},
    )
    sim.add_material("dielectric", eps_r=4.0)
    sim.add(Box((0, 0, 0), (0.004, 0.004, 0.004)), material="dielectric")
    return sim


@pytest.mark.parametrize("graded_axis", ["x", "z"])
def test_geometry_slice_draws_realized_cell_widths(graded_axis):
    from rfx.visualize import plot_geometry_2d_slice

    sim = _graded_sim(graded_axis)
    fig = plot_geometry_2d_slice(sim, axis=1)
    try:
        mesh = fig.axes[0].collections[0]
        coordinates = mesh.get_coordinates()
        rendered = coordinates[0, :, 0] if graded_axis == "x" else coordinates[:, 0, 1]
        expected = [0.0, 0.5, 2.0, 3.5, 4.0] if graded_axis == "x" else [0.0, 0.5, 2.0, 4.0]
        np.testing.assert_allclose(rendered, expected, atol=1e-6)
        np.testing.assert_allclose(np.asarray(mesh.get_array()), 4.0)
    finally:
        plt.close(fig)


def test_geometry_slice_draws_a_body_where_it_was_declared_behind_an_absorber():
    from rfx.visualize import plot_geometry_2d_slice

    sim = Simulation(freq_max=10e9, domain=(0.02, 0.016, 0.012), dx=1e-3, boundary="cpml", cpml_layers=6)
    sim.add_material("dielectric", eps_r=4.0)
    sim.add(Box((0.005, 0.004, 0), (0.012, 0.010, 0.012)), material="dielectric")
    fig = plot_geometry_2d_slice(sim, axis=2)
    try:
        image = fig.axes[0].images[0]
        x0, x1, y0, y1 = image.get_extent()
        rows, columns = np.nonzero(np.asarray(image.get_array()) > 2)
        ny, nx = image.get_array().shape
        x = x0 + np.array([columns.min(), columns.max() + 1]) * (x1 - x0) / nx
        y = y0 + np.array([rows.min(), rows.max() + 1]) * (y1 - y0) / ny
        np.testing.assert_allclose([*x, *y], [5, 12, 4, 10], atol=1e-6)
    finally:
        plt.close(fig)


def test_rasterized_slice_and_stack_exclude_bounding_nodes():
    from rfx.visualize import plot_rasterized_slice, plot_stack_profile

    sim = _graded_sim("x")
    grid = sim._build_realized_grid()
    fig = plot_rasterized_slice(sim, axis=1, index=1)
    try:
        mesh = fig.axes[0].collections[0]
        coords = mesh.get_coordinates()
        assert coords.shape[:2] == (grid.nz, grid.nx)
        assert np.asarray(mesh.get_array()).size == (grid.nz - 1) * (grid.nx - 1)
        np.testing.assert_allclose(coords[0, :, 0], [0, 0.5, 2, 3.5, 4], atol=1e-6)
    finally:
        plt.close(fig)

    fig = plot_stack_profile(sim, axis=0, at=(0.001, 0.001))
    try:
        cells = [p for p in fig.axes[0].patches
                 if p.get_x() == 1.15 and p.get_fill() and p.get_alpha() is None]
        assert len(cells) == 4
        np.testing.assert_allclose([p.get_height() for p in cells],
                                   [0.5, 1.5, 1.5, 0.5], atol=1e-6)
    finally:
        plt.close(fig)


def test_radiation_pattern_clips_and_shifts_decibels():
    from rfx.measurement.farfield import FarFieldResult
    from rfx.visualize import plot_radiation_pattern

    threshold_db = -40.0
    power = 10.0 ** (np.array([-41.0, -40.0, -39.0, 0.0]) / 10.0)
    field = np.sqrt(power).reshape(1, -1, 1)
    ff = FarFieldResult(field, np.zeros_like(field), np.arange(4.0),
                        np.array([0.0]), np.array([1e9]))
    fig = plot_radiation_pattern(ff)
    try:
        np.testing.assert_allclose(fig.axes[0].lines[0].get_ydata(),
                                   [0.0, 0.0, 1.0, -threshold_db], atol=1e-10)
    finally:
        plt.close(fig)


@pytest.mark.parametrize("kind", ["pattern", "rcs"])
def test_polar_plot_draws_the_opposite_cut_or_leaves_it_empty(kind):
    from rfx.measurement.farfield import FarFieldResult
    from rfx.rcs import RCSResult
    from rfx.visualize import plot_radiation_pattern, plot_rcs

    theta = np.radians([30.0, 60.0, 90.0])
    phi = np.radians([0.0, 90.0, 180.0, 270.0])
    level = np.array([[-3.0, -9.0, -20.0, -9.0], [-1.0, -9.0, -15.0, -9.0], [0.0, -9.0, -12.0, -30.0]])

    def curves(columns, phi_idx):
        power = 10 ** (level[None][:, :, columns] / 10)
        if kind == "pattern":
            fig = plot_radiation_pattern(FarFieldResult(
                np.sqrt(power) + 0j, 0j * power, theta, phi[columns], np.array([1e9])), phi_idx=phi_idx)
        else:
            fig = plot_rcs(RCSResult(
                freqs=np.array([1e9]), theta=theta, phi=phi[columns], rcs_dbsm=10 * np.log10(power),
                rcs_linear=power, monostatic_rcs=np.array([0.0])), phi_idx=phi_idx)
        out = [(np.degrees(line.get_xdata()), line.get_ydata()) for line in fig.axes[0].lines]
        plt.close(fig)
        return out

    for phi_idx, expected_near, expected_far in (
        (0, [37, 39, 40], [20, 25, 28]), (3, [40, 40, 19], [40, 40, 40]),
    ):
        (a, near), (b, far) = curves([0, 1, 2, 3], phi_idx)
        np.testing.assert_allclose(a, [30, 60, 90])
        np.testing.assert_allclose(b, [330, 300, 270])
        np.testing.assert_allclose(near, expected_near, atol=1e-9)
        np.testing.assert_allclose(far, expected_far, atol=1e-9)
    np.testing.assert_allclose(curves([1], 0)[0][1], 40)
    assert len(curves([0, 1], 0)) == 1


@pytest.mark.parametrize("three_dimensional", [True, False])
def test_screenshot_uses_nonuniform_physical_coordinates(monkeypatch, tmp_path, three_dimensional):
    import rfx.visualize3d as visual

    sim = _graded_sim("z")
    grid = sim._build_nonuniform_grid()
    state = SimpleNamespace(ez=np.ones(grid.shape))
    original = visual._mpl3d
    monkeypatch.setattr(visual, "_mpl3d", original if three_dimensional else lambda: None)
    if three_dimensional:
        from mpl_toolkits.mplot3d.axes3d import Axes3D
        original = Axes3D.plot_surface
        surfaces = []

        def capture(self, x, y, z, *args, **kwargs):
            surfaces.append(np.asarray(z))
            return original(self, x, y, z, *args, **kwargs)

        monkeypatch.setattr(Axes3D, "plot_surface", capture)
    else:
        from matplotlib.axes import Axes
        original = Axes.pcolormesh
        meshes = []

        def capture(self, *args, **kwargs):
            mesh = original(self, *args, **kwargs)
            meshes.append(mesh)
            return mesh

        monkeypatch.setattr(Axes, "pcolormesh", capture)

    output = visual.save_screenshot(sim, state, filename=str(tmp_path / "graded"), dpi=40)
    assert (tmp_path / "graded.png").stat().st_size > 100
    assert output.endswith("graded.png")
    if three_dimensional:
        np.testing.assert_allclose(surfaces[1][0], [0.0, 0.5, 2.0, 4.0], atol=1e-6)
    else:
        xz = next(mesh for mesh in meshes if mesh.axes.get_title().startswith("ez @ y="))
        np.testing.assert_allclose(xz.get_coordinates()[:, 0, 1],
                                   [0.0, 0.5, 2.0, 4.0], atol=1e-6)


@pytest.mark.parametrize("graded_axis", ["x", "y"])
def test_farfield_selects_realized_grid_with_only_transverse_profile(monkeypatch, graded_axis):
    pytest.importorskip("plotly")
    from rfx.nonuniform import NonUniformGrid
    from rfx.visualize import visualize_farfield_3d

    sim = _graded_sim(graded_axis)
    result = SimpleNamespace(ntff_data=object(), ntff_box=object())

    class GridCaptured(Exception):
        pass

    def capture(_data, _box, grid, *_angles):
        assert isinstance(grid, NonUniformGrid)
        assert grid.shape["xyz".index(graded_axis)] == 5
        raise GridCaptured

    monkeypatch.setattr("rfx.measurement.farfield.compute_far_field", capture)
    with pytest.raises(GridCaptured):
        visualize_farfield_3d(result, sim)


@pytest.mark.parametrize("axis, extent", [
    (0, (0, 28, -4, 24)),
    (1, (-16, 20, -4, 24)),
    (2, (-16, 20, 0, 28)),
])
def test_uniform_slice_uses_physical_faces(axis, extent):
    from rfx.boundaries.spec import Boundary, BoundarySpec
    from rfx.visualize import plot_geometry_2d_slice

    boundary = BoundarySpec(x=Boundary("cpml", "pec", lo_thickness=16),
                            y=Boundary("pec", "cpml", hi_thickness=8),
                            z=Boundary("cpml", "cpml", lo_thickness=4, hi_thickness=4))
    sim = Simulation(5e9, (0.020,) * 3, dx=0.001, boundary=boundary, cpml_layers=16)
    sim.add_material("dielectric", eps_r=4.0)
    sim.add(Box((0.007,) * 3, (0.013,) * 3), material="dielectric")
    sim.add(Box((0.014, 0.014, 0.009), (0.016, 0.016, 0.011)), material="pec")
    fig = plot_geometry_2d_slice(sim, axis=axis, index=(26, 10, 14)[axis])
    try:
        images = fig.axes[0].images
        if axis == 2:
            assert len(images) == 2
        for image in images:
            np.testing.assert_allclose(image.get_extent(), extent, atol=1e-6)
        image = images[0]
        columns = np.flatnonzero(np.any(image.get_array() == 4, axis=0))
        lo, hi = image.get_extent()[:2]
        edges = np.linspace(lo, hi, image.get_array().shape[1] + 1)
        np.testing.assert_allclose(edges[[columns[0], columns[-1] + 1]], [7, 13], atol=1e-6)
    finally:
        plt.close(fig)


def test_farfield_identifies_sampled_peak(monkeypatch):
    pytest.importorskip("plotly")
    from rfx.visualize import visualize_farfield_3d

    def stronger_below(data, box, grid, theta, phi):
        field = (2 - np.cos(theta[:, None])) * np.ones_like(phi)
        return SimpleNamespace(E_theta=field[None], E_phi=np.zeros_like(field)[None])

    monkeypatch.setattr("rfx.measurement.farfield.compute_far_field", stronger_below)
    result = SimpleNamespace(ntff_data=object(), ntff_box=SimpleNamespace(freqs=[1e9]), grid=None)
    upper = visualize_farfield_3d(result, title="Test beam")
    assert "Test beam" in upper.layout.title.text and "upper hemisphere" in upper.layout.title.text
    assert "sampled" in upper.data[-1].name.lower()
    both = visualize_farfield_3d(result, theta_grid=np.linspace(0, np.pi, 31))
    assert "upper hemisphere" not in both.layout.title.text
    assert both.data[-1].z[-1] < 0
