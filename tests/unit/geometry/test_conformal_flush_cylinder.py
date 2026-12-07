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
    """Extract the lowest TM-z pole passing the band, Q and amplitude cuts."""
    trace = np.asarray(result.time_series)[:, 0]
    modes = matrix_pencil(trace[1000:], float(result.dt), 18e9, 24e9)
    modes = [mode for mode in modes if 18e9 <= mode.freq <= 24e9]
    assert modes, 'No cavity resonance found between 18 and 24 GHz'
    top = max(mode.amplitude for mode in modes)
    frequencies = [mode.freq for mode in modes if mode.Q > 20 and mode.amplitude > 1e-2 * top]
    assert frequencies, 'No cavity resonance passed the Q and amplitude cuts'
    return min(frequencies)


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
        for include_trailing_node in (False, True):
            actual, reference = (
                build_cell_table(grid, (shape,), include_trailing_node=include_trailing_node)
                for shape in (flush, extended)
            )
            for area, expected in zip(actual.areas, reference.areas, strict=True):
                assert np.max(np.abs(area - expected)) <= 1e-12, (axis, include_trailing_node)

    conformal_box = BoundarySpec(x='pec', y=Boundary('pec', 'pec', conformal=True), z='pec')
    sim, flush, extended = _cavity(2, boundary=conformal_box)
    actual = _driven_cavity(sim, flush).forward(n_steps=40)
    reference = _driven_cavity(_cavity(2, boundary=conformal_box)[0], extended).forward(n_steps=40)
    np.testing.assert_array_equal(actual.time_series, reference.time_series)


@pytest.mark.parametrize('boundary_case', ('pmc', 'graded_z'))
def test_flush_cylinder_pmc_and_graded_z(boundary_case):
    if boundary_case == 'pmc':
        sim, flush, extended = _cavity(2, boundary=BoundarySpec(x='pec', y='pec', z='pmc'))
        grid = sim._build_grid()
    else:
        height = 1.0e-3
        sim = Simulation(40e9, (WIDTH, WIDTH, height), dx=H, boundary='pec',
                         snap='declared', dz_profile=np.array([0.4e-3, 0.6e-3]))
        grid = sim._build_nonuniform_grid()
        center = (WIDTH / 2, WIDTH / 2, height / 2)
        flush = Cylinder(center, RADIUS, height, 'z')
        extended = Cylinder(center, RADIUS, height + EXTRA_HEIGHT, 'z')
    actual, reference = (build_cell_table(grid, (shape,)) for shape in (flush, extended))
    for area, expected in zip(actual.areas, reference.areas, strict=True):
        assert np.max(np.abs(area - expected)) <= 1e-12


def _assert_recessed_gap(axis, side, gap):
    axial = 'xyz'.index(axis)
    nz = 4
    height = nz * H
    sim, flush, extended = _cavity(nz, axis=axis)
    grid = sim._build_grid()
    domain = tuple(height if index == axial else WIDTH for index in range(3))
    cells = _physical_cells(grid, domain)
    cap_lo, cap_hi = (gap, height) if side == 'lo' else (0.0, height - gap)
    reference_lo, reference_hi = (
        (gap, height + EXTRA_HEIGHT) if side == 'lo' else (-EXTRA_HEIGHT, height - gap)
    )

    def post(lo, hi):
        center = tuple((lo + hi) / 2 if index == axial else WIDTH / 2 for index in range(3))
        return Cylinder(center, RADIUS, hi - lo, axis)

    recessed = post(cap_lo, cap_hi)
    one_side_extended = post(reference_lo, reference_hi)
    actual, full, through, reference = (
        build_cell_table(grid, (shape,))
        for shape in (recessed, flush, extended, one_side_extended)
    )
    gap_layer, flush_layer = (0, -1) if side == 'lo' else (-1, 0)
    for normal in range(3):
        if normal == axial:
            continue
        cut, full_cut, through_cut, reference_cut = (
            np.moveaxis(table.areas[normal][cells], axial, -1)
            for table in (actual, full, through, reference)
        )
        assert np.max(np.abs(cut[..., flush_layer] - through_cut[..., flush_layer])) == 0.0
        assert np.max(np.abs(cut[..., gap_layer] - full_cut[..., gap_layer])) > 0.1
        assert np.max(np.abs(cut[..., gap_layer] - reference_cut[..., gap_layer])) <= 1e-12


@pytest.mark.parametrize('side', ('lo', 'hi'))
@pytest.mark.parametrize('gap', (1e-3 * H, 0.25 * H, 0.5 * H))
def test_recessed_cylinder_keeps_capacitive_gap(side, gap):
    _assert_recessed_gap('z', side, gap)


@pytest.mark.parametrize('axis', ('x', 'y'))
@pytest.mark.parametrize('side', ('lo', 'hi'))
def test_horizontal_recessed_cylinder_keeps_capacitive_gap(axis, side):
    _assert_recessed_gap(axis, side, 0.25 * H)
