"""Two structures on unequal cells along a periodic axis: a patch array with a narrow gap, and a microstrip line."""
import jax
import numpy as np
import pytest

from rfx import Box, Simulation
from rfx.boundaries.spec import Boundary, BoundarySpec
from tests._x64_compat import enable_x64

MM = 1e-3
HALF = np.array([.46, .46, .46, .42, .34, .26, .2, .2, .2]) * MM
ALONG = np.r_[np.full(10, .5), [.4, .34, .26], np.full(11, .2)] * MM
LENGTH, SIDE, PATCH, BOARD = 8.2 * MM, 6 * MM, 5.6 * MM, 1.6 * MM
BAND = np.linspace(7e9, 14e9, 57)


@pytest.fixture(autouse=True)
def _few_programs_kept():
    yield
    jax.clear_caches()


def _reflected(graded, metal):
    """Mean field behind the wave source of a grounded patch array, or of a plain sheet in its place."""
    across = np.r_[HALF, HALF[::-1]]
    mesh = (dict(dx=float(ALONG[0]), cpml_layers=8, dx_profile=ALONG, dy_profile=across, dz_profile=across)
            if graded else dict(dx=.2 * MM, cpml_layers=15))
    sim = Simulation(freq_max=15e9, snap="declared", domain=(LENGTH, SIDE, SIDE),
                     boundary=BoundarySpec(x=Boundary(lo="cpml", hi="pec"), y="periodic", z="periodic"), **mesh)
    sim.add_material("board", eps_r=2.2)
    sim.add(Box((LENGTH - BOARD, 0., 0.), (LENGTH, SIDE, SIDE)), material="board")
    lo, hi = (-PATCH / 2, PATCH / 2) if metal == "patch" else (-SIDE, 2 * SIDE)
    sim.add(Box((LENGTH - BOARD, lo, lo), (LENGTH - BOARD, hi, hi)), material="pec")
    sim.add_tfsf_source(f0=10e9, bandwidth=.8, polarization="ez", margin=3 if graded else 5)
    sim.add_dft_plane_probe(axis="x", coordinate=(.5 if graded else .6) * MM, component="ez", freqs=BAND, name="back")
    grid = sim._build_nonuniform_grid() if graded else sim._build_grid()
    result = sim.run(n_steps=int(round(2e-9 / float(grid.dt))), skip_preflight=True)
    y, z = grid.duals("y"), grid.cells("z")
    field = np.asarray(result.dft_planes["back"].accumulator)
    return np.einsum("fjk,j,k->f", field, y, z) / (y.sum() * z.sum()), int(np.prod(grid.shape))


def _in_phase(graded):
    """The frequency at which the array reflects in phase, and the number of cells."""
    (patch, cells), (sheet, _) = _reflected(graded, "patch"), _reflected(graded, "sheet")
    ratio = -patch / sheet
    assert np.max(np.abs(np.abs(ratio) - 1)) < 2e-3, "a lossless array on a ground plane reflects everything"
    phase = np.unwrap(np.angle(ratio))
    phase -= 2 * np.pi * np.round(phase[np.argmin(np.abs(phase))] / (2 * np.pi))
    k = int(np.flatnonzero(np.diff(np.sign(phase)))[0])
    return BAND[k] - phase[k] * (BAND[k + 1] - BAND[k]) / (phase[k + 1] - phase[k]), cells


def test_a_patch_array_with_a_narrow_gap_resonates_as_on_uniform_cells():
    """Period 6 mm, gap 0.4 mm on two cells of 0.2 mm; the graded mesh has the same cells at the gap."""
    (graded, few), (uniform, many) = _in_phase(True), _in_phase(False)
    print(f"in phase at {graded / 1e9:.4f} GHz on {few} graded cells, {uniform / 1e9:.4f} GHz on {many} uniform cells")
    assert 4 * few < many
    assert abs(graded / uniform - 1) < .004


WIDTHS = np.r_[[1.3, 1.2, 1.1, 1., .9, .9], np.full(12, .8), [.9, 1., 1.1, 1.2, 1.3, 1.4]] * MM
UP = np.r_[np.full(8, .5), [.6, .7, .8, .9], np.full(8, 1.)] * MM


def _line_s(shift):
    cells = np.roll(WIDTHS, shift)
    y, width = np.r_[0., np.cumsum(cells)], float(cells.sum())
    sim = Simulation(freq_max=10e9, domain=(.032, width, float(UP.sum())), dx=MM, cpml_layers=6, precision="float64",
                     dy_profile=cells, dz_profile=UP, snap="declared",
                     boundary=BoundarySpec(x="cpml", y="periodic", z=Boundary(lo="pec", hi="cpml")))
    sim.add_material("board", eps_r=3.)
    sim.add(Box((0., 0., 0.), (.032, width, .002)), material="board")
    lo, hi = y[10 + shift], y[14 + shift]
    sim.add(Box((.008, lo, .002), (.024, hi, .002)), material="pec")
    for x, direction in ((.008, "+x"), (.024, "-x")):
        sim.add_msl_port((x, (lo + hi) / 2, 0.), width=hi - lo, height=.002, direction=direction,
                         n_probe_offset=3, n_probe_spacing=2, n_probes=3)
    result = sim.compute_msl_s_matrix(freqs=np.array([4e9, 8e9]), n_steps=600)
    return np.asarray(result.S)


def test_microstrip_s_is_the_same_wherever_the_unequal_period_starts():
    """The feed's own window may not cross the seam, and is refused there; the fields beside the line do cross it."""
    with enable_x64():
        reference = _line_s(0)
        assert np.min(np.abs(reference[1, 0])) > .1
        for shift in (-4, 4):
            assert np.max(np.abs(_line_s(shift) - reference)) < 1e-12, shift
        with pytest.raises(ValueError, match="crosses the seam"):
            _line_s(-9)
