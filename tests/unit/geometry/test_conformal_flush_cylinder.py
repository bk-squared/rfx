"""Conformal PEC cylinder fractions and cavity traces at unpadded walls."""

import numpy as np
import pytest

from rfx import Cylinder, GaussianPulse, Simulation, matrix_pencil
from rfx.boundaries.spec import Boundary, BoundarySpec
from rfx.geometry.cell_table import build_cell_table


H = 0.5e-3
WIDTH = 16e-3
RADIUS = 1.75e-3
EXTRA_HEIGHT = 10e-3


def _cavity(nz, *, axis='z', boundary='pec', cpml_layers=0):
    """Build a plate cavity with nz physical intervals along the cylinder axis."""
    axial = 'xyz'.index(axis)
    domain = [WIDTH] * 3
    domain[axial] = nz * H
    center = tuple(length / 2 for length in domain)
    height = domain[axial]
    sim = Simulation(40e9, tuple(domain), dx=H, boundary=boundary,
                     cpml_layers=cpml_layers, snap='declared')
    flush = Cylinder(center, RADIUS, height, axis)
    extended = Cylinder(center, RADIUS, height + EXTRA_HEIGHT, axis)
    return sim, flush, extended


def _physical_cells(grid, domain):
    """Select intervals inside the cavity, excluding halos and the final node."""
    return tuple(slice(1 + pad, 1 + pad + round(length / H))
                 for length, pad in zip(domain, (grid.pad_x_lo, grid.pad_y_lo, grid.pad_z_lo)))


def _driven_cavity(sim, cylinder):
    sim.add(cylinder, material='pec')
    sim.add_source((3.25e-3, 4.75e-3, 0.25e-3), 'ez',
                   waveform=GaussianPulse(f0=20e9, bandwidth=0.8, amplitude=1.0, cutoff=3.0),
                   amplitude_kind='current')
    sim.add_probe((12.25e-3, 10.75e-3, 0.25e-3), 'ez')
    return sim


@pytest.mark.parametrize('nz', (1, 2, 4))
@pytest.mark.parametrize('include_trailing_node', (False, True), ids=('sc', 'cut_cell_floor'))
def test_flush_cylinder_cell_table_matches_extended_across_layers(nz, include_trailing_node):
    sim, flush, extended = _cavity(nz)
    grid = sim._build_grid()
    cells = _physical_cells(grid, (WIDTH, WIDTH, nz * H))
    actual, reference = (
        build_cell_table(grid, (shape,), include_trailing_node=include_trailing_node)
        for shape in (flush, extended)
    )
    for fractions, expected in zip((*actual.lengths, *actual.areas),
                                   (*reference.lengths, *reference.areas), strict=True):
        assert np.max(np.abs(fractions[cells] - expected[cells])) <= 1e-12

    for area in actual.areas[:2]:
        layers = area[cells]
        assert layers.shape[-1] == nz
        assert np.any((layers > 0.0) & (layers < 1.0))
        assert np.max(np.abs(layers - layers[:, :, :1])) == 0.0


def _fundamental(result):
    """Extract the lowest TM-z pole in the band around the post cavity fundamental."""
    trace = np.asarray(result.time_series)[:, 0]
    modes = matrix_pencil(trace[1000:], float(result.dt), 18e9, 24e9)
    assert modes, 'No cavity resonance found between 18 and 24 GHz'
    return min(mode.freq for mode in modes)


def test_flush_cylinder_cavity_resonance_matches_extended():
    frequencies = []
    for nz in (2, 4):
        sim, flush, extended = _cavity(nz)
        actual = _driven_cavity(sim, flush).run(n_steps=4000, conformal_pec=True)
        reference = _driven_cavity(_cavity(nz)[0], extended).run(n_steps=4000, conformal_pec=True)
        actual_trace = np.asarray(actual.time_series)
        reference_trace = np.asarray(reference.time_series)
        assert actual_trace.shape == reference_trace.shape == (4000, 1)
        assert np.max(np.abs(actual_trace - reference_trace)) == 0.0
        assert actual_trace.tobytes() == reference_trace.tobytes()
        f_flush, f_extended = _fundamental(actual), _fundamental(reference)
        assert abs(f_flush / f_extended - 1.0) <= 1e-6
        frequencies.append(f_flush)
    assert abs(frequencies[0] / frequencies[1] - 1.0) <= 1e-6


def test_flush_cylinder_mixed_boundary_axes_and_forward():
    mixed = BoundarySpec(x=Boundary(lo='pec', hi='cpml'), y='pec', z='pec')
    cases = (('z', mixed, 4), ('x', 'pec', 0), ('y', 'pec', 0))
    for axis, boundary, cpml_layers in cases:
        sim, flush, extended = _cavity(4, axis=axis, boundary=boundary, cpml_layers=cpml_layers)
        grid = sim._build_grid()
        assert grid.pad_z_lo == grid.pad_z_hi == 0
        if cpml_layers:
            assert grid.pad_x_lo == 0 < grid.pad_x_hi
        actual, reference = (build_cell_table(grid, (shape,)) for shape in (flush, extended))
        for area, expected in zip(actual.areas, reference.areas, strict=True):
            assert np.max(np.abs(area - expected)) <= 1e-12, axis

    conformal_box = BoundarySpec(x='pec', y=Boundary('pec', 'pec', conformal=True), z='pec')
    sim, flush, extended = _cavity(2, boundary=conformal_box)
    actual = _driven_cavity(sim, flush).forward(n_steps=40)
    reference = _driven_cavity(_cavity(2, boundary=conformal_box)[0], extended).forward(n_steps=40)
    np.testing.assert_array_equal(actual.time_series, reference.time_series)


@pytest.mark.parametrize('gap', (0.25 * H, 0.5 * H))
def test_recessed_cylinder_keeps_capacitive_gap(gap):
    nz = 4
    lz = nz * H
    sim, flush, extended = _cavity(nz)
    grid = sim._build_grid()
    cells = _physical_cells(grid, (WIDTH, WIDTH, lz))
    cap_hi = lz - gap
    recessed = Cylinder((WIDTH / 2, WIDTH / 2, cap_hi / 2), RADIUS, cap_hi, 'z')
    cap_lo = -10e-3
    bottom_only = Cylinder((WIDTH / 2, WIDTH / 2, (cap_lo + cap_hi) / 2),
                           RADIUS, cap_hi - cap_lo, 'z')
    actual, full, through, reference = (
        build_cell_table(grid, (shape,)) for shape in (recessed, flush, extended, bottom_only)
    )
    for cut, full_cut, through_cut, reference_cut in zip(
        actual.areas[:2], full.areas[:2], through.areas[:2], reference.areas[:2], strict=True
    ):
        cut, full_cut, through_cut, reference_cut = (
            area[cells] for area in (cut, full_cut, through_cut, reference_cut)
        )
        assert np.max(np.abs(cut[:, :, 0] - through_cut[:, :, 0])) == 0.0
        assert np.max(np.abs(cut[:, :, -1] - full_cut[:, :, -1])) > 0.1
        assert np.max(np.abs(cut[:, :, -1] - reference_cut[:, :, -1])) <= 1e-12
