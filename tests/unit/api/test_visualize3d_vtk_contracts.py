"""VTK field routes preserve canonical anchors and raw point-associated values."""

from pathlib import Path
from types import SimpleNamespace
import sys

import numpy as np
import pytest

from rfx import Simulation
from rfx.grid import Grid
import rfx.visualize3d as visual


@pytest.fixture(params=["graded", "padded", "periodic"])
def field_case(request):
    if request.param == "graded":
        sim = Simulation(
            freq_max=10e9, domain=(0.004, 0.004, 0.004), dx=0.0005, boundary="pec",
            dx_profile=np.array([0.0005, 0.0015, 0.0015, 0.0005]),
            dy_profile=np.array([0.0005, 0.001, 0.002, 0.0005]),
            dz_profile=np.array([0.0005, 0.0015, 0.002]))
        grid = sim._build_realized_grid()
        expected = ([0, 0.5, 2, 3.5, 4], [0, 0.5, 1.5, 3.5, 4], [0, 0.5, 2, 4])
    elif request.param == "padded":
        grid = Grid(freq_max=10e9, domain=(0.004, 0.003, 0.002), dx=0.001,
                    cpml_layers=2)
        expected = ([-2, -1, 0, 1, 2, 3, 4, 5, 6],
                    [-2, -1, 0, 1, 2, 3, 4, 5], [-2, -1, 0, 1, 2, 3, 4])
        assert grid.axis_pads == (2, 2, 2)
    else:
        grid = Grid(freq_max=10e9, domain=(0.004, 0.003, 0.002), dx=0.001,
                    cpml_layers=0, cpml_axes="", periodic_axes="x")
        expected = ([0, 1, 2, 3], [0, 1, 2, 3], [0, 1, 2])
        assert grid.periodic_axes == "x"
    values = np.arange(np.prod(grid.shape), dtype=float).reshape(grid.shape)
    return grid, SimpleNamespace(ez=values, hx=-values), expected


def pyvista_double(monkeypatch):
    meshes = []

    class Mesh:
        def __init__(self, *axes):
            self.axes = axes
            self.point_data = {}
            self.cell_data = {}
            meshes.append(self)

        def save(self, path):
            Path(path).write_text("structural PyVista double")

    class Plotter:
        def __init__(self, **kwargs):
            pass

        def add_volume(self, mesh, **kwargs):
            pass

        def add_axes(self):
            pass

        def set_background(self, color):
            pass

    monkeypatch.setattr(visual, "_pyvista", lambda **kwargs: SimpleNamespace(
        RectilinearGrid=Mesh, Plotter=Plotter))
    return meshes


@pytest.mark.parametrize("route", ["plot", "pyvista-vtk", "manual-vtk"])
def test_all_field_routes_use_true_point_anchors(field_case, monkeypatch, tmp_path, route):
    grid, state, expected = field_case
    if route == "manual-vtk":
        monkeypatch.setattr(visual, "_pyvista", lambda **kwargs: None)
        path = visual.save_field_vtk(state, grid, str(tmp_path / "field"),
                                     components=("ez", "hx"))
        lines = Path(path).read_text().splitlines()
        axes = []
        for label, wanted in zip("XYZ", expected):
            i = next(i for i, line in enumerate(lines) if line.startswith(label + "_COORDINATES"))
            assert lines[i].split()[1:] == [str(len(wanted)), "float"]
            axes.append(np.fromstring(lines[i + 1], sep=" "))
        assert lines[4] == "DIMENSIONS " + " ".join(str(len(a)) for a in expected)
        assert f"POINT_DATA {np.prod(grid.shape)}" in lines
        assert not any(line.startswith("CELL_DATA") for line in lines)
        data = {}
        for comp in ("ez", "hx"):
            i = lines.index(f"SCALARS {comp} float 1")
            assert lines[i + 1] == "LOOKUP_TABLE default"
            data[comp] = np.array([float(v) for v in lines[i + 2:i + 2 + np.prod(grid.shape)]])
        assert len(lines) == i + 2 + np.prod(grid.shape)
    else:
        meshes = pyvista_double(monkeypatch)
        if route == "plot":
            visual.plot_field_3d(state, grid, component="ez", backend="pyvista")
        else:
            visual.save_field_vtk(state, grid, str(tmp_path / "field"), components=("ez", "hx"))
        assert len(meshes) == 1
        axes = meshes[0].axes
        assert not meshes[0].cell_data, "raw field samples belong to points"
        data = meshes[0].point_data
    for actual, wanted in zip(axes, expected):
        np.testing.assert_allclose(actual, wanted, atol=1e-6, rtol=0)
    assert tuple(map(len, axes)) == grid.shape
    assert set(data) == ({"ez"} if route == "plot" else {"ez", "hx"})
    for comp, actual in data.items():
        np.testing.assert_array_equal(actual, getattr(state, comp).ravel(order="F"))
    print(f"{route}: shape={grid.shape}, anchors_mm={[list(a) for a in axes]}, POINT_DATA", file=sys.stderr)


def test_real_pyvista_export_readback(field_case, tmp_path):
    pv = pytest.importorskip("pyvista", reason="PyVista visualization extra is not installed")
    grid, state, expected = field_case
    path = visual.save_field_vtk(state, grid, str(tmp_path / "field"), components=("ez", "hx"))
    mesh = pv.read(path)
    assert tuple(mesh.dimensions) == grid.shape
    assert mesh.n_points == np.prod(grid.shape)
    assert not mesh.cell_data
    assert set(mesh.point_data) == {"ez", "hx"}
    for actual, wanted in zip((mesh.x, mesh.y, mesh.z), expected):
        np.testing.assert_allclose(actual, wanted, atol=1e-6, rtol=0)
    for comp in ("ez", "hx"):
        np.testing.assert_array_equal(mesh.point_data[comp], getattr(state, comp).ravel(order="F"))
    print(f"PyVista {pv.__version__}: real exported-file readback passed", file=sys.stderr)


@pytest.mark.parametrize("existing", [False, True])
@pytest.mark.parametrize("route", ["manual", "pyvista"])
def test_interrupted_vtk_export_preserves_destination(field_case, monkeypatch, tmp_path, existing, route):
    grid, state, _ = field_case
    stem = tmp_path / "samples.v2"
    target = tmp_path / "samples.v2.vtk"
    monkeypatch.setattr(visual, "_pyvista", lambda **kwargs: None)
    if existing:
        visual.save_field_vtk(state, grid, str(stem), components=("ez", "hx"))
        before = target.read_bytes()

    failure = TimeoutError("second component or writer interrupted")
    attempts = []

    if route == "manual":
        class PartialState:
            ez = state.ez

            @property
            def hx(self):
                attempts.append("manual")
                raise failure

        source = PartialState()
    else:
        pyvista_double(monkeypatch)

        def interrupted(self, path):
            attempts.append("pyvista")
            Path(path).write_bytes(b"partial")
            raise failure

        monkeypatch.setattr(visual._pyvista().RectilinearGrid, "save", interrupted)
        source = state

    with pytest.raises(TimeoutError) as caught:
        visual.save_field_vtk(source, grid, str(stem), components=("ez", "hx"))

    assert caught.value is failure
    assert attempts == [route]
    assert list(tmp_path.iterdir()) == ([target] if existing else [])
    if existing:
        assert target.read_bytes() == before


@pytest.mark.parametrize("route", ["manual", "pyvista"])
@pytest.mark.parametrize("layout", ["short", "long", "transposed"])
def test_vtk_rejects_mismatched_field_before_staging(monkeypatch, tmp_path, route, layout):
    import rfx.io

    grid = Grid(freq_max=10e9, domain=(0.004, 0.003, 0.002), dx=0.001, cpml_layers=0)
    values = np.arange(np.prod(grid.shape)).reshape(grid.shape)
    invalid = {
        "short": values.ravel()[:-1],
        "long": np.arange(values.size + 1),
        "transposed": values.T,
    }[layout]
    state = SimpleNamespace(ez=values, hx=invalid)
    stem = tmp_path / "fields.v2"
    target = tmp_path / "fields.v2.vtk"
    if route == "manual":
        monkeypatch.setattr(visual, "_pyvista", lambda **kwargs: None)
        target.write_bytes(b"prior")
    else:
        pyvista_double(monkeypatch)

    monkeypatch.setattr(rfx.io, "_staged_output", lambda path: pytest.fail("started a file"))
    with pytest.raises(ValueError, match="hx") as exc:
        visual.save_field_vtk(state, grid, str(stem), components=("ez", "hx"))
    assert str(invalid.shape) in str(exc.value)
    assert str(grid.shape) in str(exc.value)
    if route == "manual":
        assert target.read_bytes() == b"prior"
    else:
        assert not target.exists()


@pytest.mark.parametrize("existing", [False, True])
def test_ascii_vtk_refuses_selected_complex_field(field_case, monkeypatch, tmp_path, existing):
    grid, state, _ = field_case
    state.hx = state.hx + 1j
    monkeypatch.setattr(visual, "_pyvista", lambda **kwargs: None)
    stem = str(tmp_path / "fields")
    target = tmp_path / "fields.vtk"
    if existing:
        visual.save_field_vtk(state, grid, stem, components=("ez",))
        before = target.read_bytes()
        values = before.split(b"LOOKUP_TABLE default\n")[1].split()
        np.testing.assert_array_equal(np.asarray(values, dtype=float), state.ez.ravel(order="F"))

    with pytest.raises(ValueError, match="complex field hx"):
        visual.save_field_vtk(state, grid, stem, components=("ez", "hx"))

    if existing:
        assert target.read_bytes() == before
    else:
        assert not target.exists()


def test_vtk_preserves_flat_point_order(field_case, monkeypatch, tmp_path):
    grid, state, _ = field_case
    points = state.ez.ravel(order="F")
    monkeypatch.setattr(visual, "_pyvista", lambda **kwargs: None)
    path = visual.save_field_vtk(SimpleNamespace(ez=points), grid, str(tmp_path / "flat"),
                                 components=("ez",))
    lines = Path(path).read_text().splitlines()
    start = lines.index("LOOKUP_TABLE default") + 1
    np.testing.assert_array_equal(np.asarray(lines[start:], dtype=float), points)
