"""A Box wider than the period: the image fold is per axis, and equals the nested fold.

A PEC sheet or PEC volume declared across many periods (the natural way to say
"infinite" on a periodic axis) used to sample the whole grid once per PAIR of
images: 2 m of sheet on two periodic axes of 0.75 mm took 1602 s to assemble.
"""
import time
import warnings

import numpy as np
import pytest

from rfx import Box, Simulation
from rfx.boundaries.spec import BoundarySpec
from rfx._internal._periodic import periodic_mask

DX = 1e-3


def _sim(kind, lo, hi, nx=12, ny=3, nz=2):
    sim = Simulation(freq_max=15e9, domain=(nx * DX, ny * DX, nz * DX), dx=DX,
                     boundary=BoundarySpec(x='pec', y='periodic', z='periodic'))
    x0 = 5 * DX
    with warnings.catch_warnings():
        warnings.simplefilter('ignore')
        if kind == 'sheet':
            sim.add_thin_conductor(Box((x0, lo[0], lo[1]), (x0, hi[0], hi[1])),
                                   sigma_bulk=5.8e7, thickness=35e-6)
        else:
            sim.add(Box((x0, lo[0], lo[1]), (x0 + 3 * DX, hi[0], hi[1])), material='pec')
    return sim


def _assembled(sim):
    grid = sim._build_grid()
    sheets, wires = [], []
    with warnings.catch_warnings():
        warnings.simplefilter('ignore')
        out = sim._assemble_materials(grid, pec_sheets=sheets, pec_wires=wires)
    if sheets:
        return np.asarray(sheets[0].unwrapped_footprint)
    return np.asarray(out[3])


CASES = [((-0.0004, 0.0003), (0.0011, 0.0009)),
         ((-0.0052, -0.0031), (0.0047, 0.0029)),
         ((0.0007, -0.0100), (0.0008, 0.0100)),
         ((-0.0300, -0.0200), (0.0300, 0.0200)),
         ((0.0061, 0.0041), (0.0079, 0.0052)),
         ((-0.0052, 0.0021), (-0.0034, 0.0032)),
         ((0.0, 0.0), (0.003, 0.002)),
         ((-0.003, 0.001), (0.0, 0.004)),
         ((0.001, -0.002), (0.015, 0.0))]


@pytest.mark.parametrize('kind', ['sheet', 'volume'])
@pytest.mark.parametrize('lo,hi', CASES)
def test_per_axis_fold_equals_the_nested_fold(kind, lo, hi, monkeypatch):
    import rfx._internal._periodic as periodic
    try:
        fast = _assembled(_sim(kind, lo, hi))
    except ValueError as exc:
        fast = str(exc)
    original = periodic.periodic_mask

    def nested(*args, **kwargs):
        kwargs.pop('axis_samplers', None)
        return original(*args, **kwargs)
    monkeypatch.setattr(periodic, 'periodic_mask', nested)
    try:
        slow = _assembled(_sim(kind, lo, hi))
    except ValueError as exc:
        slow = str(exc)
    if isinstance(fast, str) or isinstance(slow, str):
        assert fast == slow
    else:
        assert fast.dtype == slow.dtype and np.array_equal(fast, slow)
        assert fast.any()


@pytest.mark.parametrize('kind', ['sheet', 'volume'])
def test_assembly_time_grows_with_the_sum_of_image_counts(kind):
    """An earlier nested fold took 18 s (sheet) and 45 s (volume), and the per-axis fold about 0.02 s, giving a bound a product law cannot meet and a loaded machine can."""
    def seconds(half):
        sim = _sim(kind, (-half, -half), (half, half), nx=40, ny=2, nz=2)
        start = time.perf_counter()
        _assembled(sim)
        return time.perf_counter() - start
    seconds(0.004)
    MANY_PERIOD_HALF_SPAN_METRES = 1.024
    many = seconds(MANY_PERIOD_HALF_SPAN_METRES)
    assert many < 2.0, many


def test_a_periodic_pec_volume_mask_is_a_jax_array_as_before():
    import jax
    sim = _sim('volume', (-0.0052, -0.0031), (0.0047, 0.0029))
    grid = sim._build_grid()
    with warnings.catch_warnings():
        warnings.simplefilter('ignore')
        mask = sim._assemble_materials(grid, pec_sheets=[], pec_wires=[])[3]
    assert isinstance(mask, jax.Array) and mask.dtype == bool


def _line_sheet_footprint(y, boundary="periodic"):
    from rfx import Box, Simulation
    from rfx.boundaries.spec import BoundarySpec

    sim = Simulation(freq_max=10e9, domain=(0.02, 0.02, 0.02), dx=1e-3,
                     boundary=BoundarySpec(x="pec", y=boundary, z="pec"))
    sim.add_thin_conductor(Box((0.01, y, 0.005), (0.01, y, 0.015)),
                           sigma_bulk=5.8e7, thickness=35e-6)
    return np.asarray(sim.realized_geometry().sheets[0].footprint)


def test_zero_width_sheet_on_the_periodic_seam_is_the_same_line_as_anywhere_else():
    """A sheet of zero in-plane width is one line of nodes. On the seam of a
    periodic axis (y = 0 or y = L) it used to get no periodic image at all and
    die with an internal error; alone, it is the line at node 0, like the same
    sheet drawn mid-domain and shifted there. (How it joins a NEIGHBOURING sheet
    across the seam follows the rule wide sheets already have there; not pinned.)"""
    middle = _line_sheet_footprint(0.01)
    expected = np.zeros_like(middle)
    expected[10, 0, 5:16] = True
    assert np.array_equal(np.roll(middle, -10, axis=1), expected)
    for y in (0.0, 0.02):
        assert np.array_equal(_line_sheet_footprint(y), expected), y


def test_zero_width_sheet_on_the_seam_runs():
    from rfx import Box, Simulation
    from rfx.boundaries.spec import BoundarySpec

    sim = Simulation(snap="declared", freq_max=10e9, domain=(0.02, 0.02, 0.02), dx=1e-3,
                     boundary=BoundarySpec(x="pec", y="periodic", z="pec"))
    sim.add_thin_conductor(Box((0.01, 0.0, 0.005), (0.01, 0.0, 0.015)),
                           sigma_bulk=5.8e7, thickness=35e-6)
    sim.add_source((0.005, 0.01, 0.01), "ez")
    sim.add_probe((0.012, 0.01, 0.01), "ez")
    result = sim.run(n_steps=20, skip_preflight=True)
    assert np.all(np.isfinite(np.asarray(result.time_series)))


def test_sheet_endpoint_on_periodic_seam_has_no_gap_edge():
    from rfx.boundaries.pec import realized_pec_edge_masks

    sim = _sim('sheet', (0.0, 0.0), (2 * DX, 2 * DX))
    grid = sim._build_grid()
    sheets = []
    with warnings.catch_warnings():
        warnings.simplefilter('ignore')
        sim._assemble_materials(grid, pec_sheets=sheets, pec_wires=[])
    assert len(sheets) == 1
    edges = realized_pec_edge_masks(None, sheets=sheets, periodic=(False, True, True))
    y_edges = np.asarray(edges[1])
    assert y_edges[5, 0, 0]
    assert y_edges[5, 1, 0]
    assert not y_edges[5, 2, 0]


def test_closed_image_ranges_round_one_ulp_endpoints():
    from rfx._internal._periodic import _fill_image_range

    grid = _sim('sheet', (0.0, 0.0), (DX, 2 * DX))._build_grid()
    length = grid.domain[1]
    for lo, hi in ((0.0, length), (np.nextafter(0.0, -np.inf),
                                     np.nextafter(length, np.inf))):
        box = Box((5 * DX, lo, 0.0), (5 * DX, hi, DX))
        assert list(_fill_image_range(grid, box, 1, closed_footprint=True)) == [0]
    box = Box((5 * DX, -length / 2, 0.0), (5 * DX, length / 2, DX))
    assert list(_fill_image_range(grid, box, 1, closed_footprint=True)) == [-1, 0]


def test_closed_zero_width_periodic_rim_has_one_image():
    from rfx._internal._periodic import _fill_image_range

    grid = _sim('sheet', (0.0, 0.0), (DX, 2 * DX))._build_grid()
    length = grid.domain[1]
    for multiple in (-1, 0, 1):
        y = multiple * length
        box = Box((5 * DX, y, 0.0), (5 * DX, y, DX))
        assert list(_fill_image_range(grid, box, 1, closed_footprint=True)) == [multiple]
