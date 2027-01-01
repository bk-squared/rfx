"""The far field summed along one axis of a face and then the other equals the sum over its cells (#3401)."""
import tracemalloc

import jax
import jax.numpy as jnp
import numpy as np
import pytest

from rfx.farfield import NTFFBox, NTFFData, init_ntff_data
from rfx.grid import C0, Grid
from rfx.measurement import farfield
from rfx.nonuniform import make_nonuniform_grid

FACES = ("x_lo", "x_hi", "y_lo", "y_hi", "z_lo", "z_hi")
SCENES = ("uniform", "graded", "one cell wide", "no absorber below")


def _records(scene, seed=3401):
    if scene == "graded":
        grid = make_nonuniform_grid((0.012, 0.012), np.array([1, 2, 3, 2, 1, 1]) * 1e-3, 1e-3, cpml_layers=2,
                                    dx_profile=np.array([1, 2, 1, 3, 2, 1]) * 1e-3,
                                    dy_profile=np.array([1, 3, 2, 1, 2, 1]) * 1e-3)
    else:
        layers = {"face_layers": {"z_lo": 0}, "pec_faces": {"z_lo"}} if scene == "no absorber below" else {}
        grid = Grid(20e9, (0.012, 0.014, 0.010), dx=1e-3, cpml_layers=2, **layers)
    spans = dict(i_lo=3, i_hi=7, j_lo=3, j_hi=8, k_lo=3, k_hi=6)
    if scene == "one cell wide":
        spans["i_hi"] = 4
    elif scene == "no absorber below":
        spans["k_lo"] = 1
    box = NTFFBox.from_grid(grid, **spans, freqs=np.array([8e9, 20e9]))
    rng = np.random.default_rng(seed)
    empty = init_ntff_data(box)
    data = empty._replace(**{name: jnp.asarray(
        rng.normal(size=(shape := getattr(empty, name).shape)) + 1j * rng.normal(size=shape), jnp.complex64)
        for name in FACES})
    return data, box, grid


def _cell_by_cell(data, box, grid, theta, phi):
    TH, PH = np.meshgrid(theta, phi, indexing="ij")
    radial, th, ph = (v.reshape(-1, 3) for v in farfield._direction_basis(TH, PH))
    k = 2 * np.pi * np.asarray(box.freqs, dtype=np.float64) / C0
    N, L = np.zeros((2, len(k), len(radial), 3), dtype=np.complex128)
    for name, axis, sign, positions, area in farfield._face_geometry(box, grid):
        J, M = farfield._surface_currents(
            np.asarray(getattr(data, name), dtype=np.complex128).reshape(len(k), -1, 4), axis, sign)
        phase = np.exp(1j * k[:, None, None] * (radial @ positions.T)) * area
        N += phase @ J
        L += phase @ M
    scale = 1j * k[:, None] / (4 * np.pi)
    fields = (-scale * (np.sum(L * ph, -1) + farfield.ETA_0 * np.sum(N * th, -1)),
              scale * (np.sum(L * th, -1) - farfield.ETA_0 * np.sum(N * ph, -1)))
    return np.stack(fields).reshape(2, len(k), *TH.shape)


def _difference(result, reference):
    fields = np.stack([np.asarray(result.E_theta), np.asarray(result.E_phi)])
    return np.max(np.abs(fields - reference) / np.max(np.abs(reference), axis=(0, 2, 3), keepdims=True))


@pytest.fixture(params=["cell by cell", "axis by axis"])
def jax_form(request, monkeypatch):
    if request.param == "axis by axis":
        monkeypatch.setattr(farfield, "_CELL_SUM_TERMS", 0)


@pytest.mark.usefixtures("jax_form")
@pytest.mark.parametrize("scene", SCENES)
def test_both_transforms_equal_the_sum_over_cells(scene):
    data, box, grid = _records(scene)
    theta, phi = np.linspace(0, np.pi, 13), np.linspace(0, 6, 7)
    reference = _cell_by_cell(data, box, grid, theta, phi)
    assert _difference(farfield.compute_far_field(data, box, grid, theta, phi), reference) < 1e-12
    for budget in (4e9, 5e3):
        fields = farfield.compute_far_field_jax(data, box, grid, theta, phi, max_phase_bytes=budget)
        assert _difference(fields, reference) < 1e-5


@pytest.mark.usefixtures("jax_form")
@pytest.mark.parametrize("scene", SCENES)
def test_the_gradient_equals_that_of_the_sum_over_cells(scene):
    """The power is quadratic in the records: its slope along a record is the mixed term of the two patterns."""
    data, box, grid = _records(scene)
    along, _, _ = _records(scene, seed=1)
    theta, phi = np.linspace(0, np.pi, 13), np.linspace(0, 6, 7)

    def power(step):
        moved = NTFFData(*(a + step * b for a, b in zip(data[:6], along[:6])), *data[6:])
        fields = farfield.compute_far_field(moved, box, grid, theta, phi)
        return jnp.sum(jnp.abs(fields.E_theta) ** 2 + jnp.abs(fields.E_phi) ** 2)

    here, there = (_cell_by_cell(d, box, grid, theta, phi) for d in (data, along))
    size = 2 * np.sqrt(np.sum(np.abs(here) ** 2) * np.sum(np.abs(there) ** 2))
    assert abs(float(jax.grad(power)(0.0)) - 2 * np.sum(np.real(np.conj(here) * there))) < 1e-5 * size


def test_a_large_pattern_takes_its_directions_in_groups(monkeypatch):
    """The peak of the post-processing stays far below one phase for every direction and cell."""
    n = 60
    grid = Grid(10e9, ((n + 4) * 1e-3,) * 3, dx=1e-3, cpml_layers=0)
    box = NTFFBox.from_grid(grid, i_lo=2, i_hi=2 + n, j_lo=2, j_hi=2 + n, k_lo=2, k_hi=2 + n, freqs=np.array([9e9]))
    data = init_ntff_data(box)
    data = data._replace(**{name: getattr(data, name) + (1 + 2j) for name in FACES})
    theta, phi = np.linspace(0, np.pi, 37), np.linspace(0, 2 * np.pi, 25)
    whole = farfield.compute_far_field(data, box, grid, theta, phi)
    monkeypatch.setattr(farfield, "_FACE_SUM_BYTES", 1e6)
    tracemalloc.start()
    grouped = farfield.compute_far_field(data, box, grid, theta, phi)
    peak = tracemalloc.get_traced_memory()[1]
    tracemalloc.stop()
    assert _difference(grouped, np.stack([whole.E_theta, whole.E_phi])) < 1e-12
    assert peak < 16 * theta.size * phi.size * n ** 2 / 4


@pytest.mark.parametrize("bins", [1, 3])
def test_the_groups_of_directions_keep_their_byte_limit(monkeypatch, bins):
    n, limit = 40, 1e7
    grid = Grid(10e9, ((n + 4) * 1e-3,) * 3, dx=1e-3, cpml_layers=0)
    box = NTFFBox.from_grid(grid, i_lo=2, i_hi=2 + n, j_lo=2, j_hi=2 + n, k_lo=2, k_hi=2 + n,
                            freqs=np.linspace(8e9, 10e9, bins))
    data = init_ntff_data(box)
    data = data._replace(**{name: getattr(data, name) + (1 + 2j) for name in FACES})
    monkeypatch.setattr(farfield, "_FACE_SUM_BYTES", limit)

    def peak(directions):
        tracemalloc.start()
        farfield.compute_far_field(data, box, grid, np.linspace(0, np.pi, directions), np.zeros(1))
        size = tracemalloc.get_traced_memory()[1]
        tracemalloc.stop()
        return size

    peak(1)
    assert peak(4000) - peak(1) < limit + 4000 * 16 * 24 * (bins + 1)


def test_a_box_long_in_y_takes_no_more_memory_than_one_long_in_z():
    """The two axes of a face are summed in the order that suits its shape, whichever axis of the mesh is long."""
    def temporary_bytes(cells):
        grid = Grid(10e9, tuple((n + 4) * 1e-3 for n in cells), dx=1e-3, cpml_layers=0)
        box = NTFFBox.from_grid(grid, i_lo=2, i_hi=2 + cells[0], j_lo=2, j_hi=2 + cells[1], k_lo=2,
                                k_hi=2 + cells[2], freqs=np.array([9e9]))
        theta, phi = np.linspace(0, np.pi, 181), np.linspace(0, 2 * np.pi, 72)

        def pattern(data):
            fields = farfield.compute_far_field_jax(data, box, grid, theta, phi)
            return fields.E_theta, fields.E_phi

        return jax.jit(pattern).lower(init_ntff_data(box)).compile().memory_analysis().temp_size_in_bytes

    assert 181 * 72 * (4 * 20 * 500 + 2 * 20 * 20) > farfield._CELL_SUM_TERMS
    long_z, long_y = temporary_bytes((20, 20, 500)), temporary_bytes((20, 500, 20))
    assert long_y < 1.2 * long_z

