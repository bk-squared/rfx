"""Mesh bounds supply two three-coordinate corners to every mask reader."""

from types import SimpleNamespace

import numpy as np
import pytest

from rfx.geometry import mesh_import


@pytest.fixture
def wrapped_mesh(monkeypatch):
    monkeypatch.setattr(mesh_import, "_require_trimesh", lambda: None)

    def wrap(bounds):
        return mesh_import.MeshShape(SimpleNamespace(is_watertight=True, bounds=bounds))

    return wrap


@pytest.mark.parametrize("shape", [(2, 2), (2, 4), (3, 2), (2, 3, 1), ()])
def test_mesh_bounds_reject_wrong_shape(wrapped_mesh, shape):
    mesh = wrapped_mesh(np.zeros(shape))
    with pytest.raises(ValueError, match=r"MeshShape\.bounds") as error:
        mesh.bounding_box()
    assert f"got {shape}" in str(error.value)


def test_mesh_bounds_report_shape_even_if_values_are_not_numeric(wrapped_mesh):
    mesh = wrapped_mesh(np.full((2, 4), "bad"))
    with pytest.raises(ValueError, match=r"MeshShape\.bounds.*got \(2, 4\)") as error:
        mesh.bounding_box()
    assert isinstance(error.value.__cause__, ValueError)


def test_mesh_bounds_name_ragged_corners(wrapped_mesh):
    mesh = wrapped_mesh([[1, 2], [3, 4, 5]])
    with pytest.raises(ValueError, match=r"MeshShape\.bounds"):
        mesh.bounding_box()


def test_mesh_bounds_keep_corner_order_and_precision(wrapped_mesh):
    corners = np.array([[-0.0, -0.25, 0.1], [0.1, 2.0, 3.25]])
    mesh = wrapped_mesh(corners)
    lo, hi = mesh.bounding_box()
    assert all(type(v) is float for v in (*lo, *hi))
    assert np.asarray((lo, hi)).tobytes() == corners.tobytes()
    assert mesh.min_feature_size() == 0.1
