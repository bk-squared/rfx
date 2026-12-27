"""Check returned sheet heights on the planned and frozen columns."""
import numpy as np
import pytest

from rfx import Box, Simulation, auto_configure
from rfx.errors import RfxRefusal
from rfx.materials.thin_conductor import ThinConductor
from tests._realized_geometry import assert_sheet_planes

M = 1.e-3
TOL = 1.e-12
BAND = (2.e9, 6.e9)
DOMAIN = (.04, .04, .04)
MEDIA = {"fr4": {"eps_r": 4.4, "sigma": .025}, "pec": {"sigma": 5.8e7}}


def _foil(z):
    return Box((.008, .005, z), (.032, .035, z))


def _board_plan(heights, thickness=1.6, origin=0., **kwargs):
    board = Box((0., 0., origin), (.04, .04, origin + thickness * M))
    foils = (ThinConductor(_foil(origin + h * M), sigma_bulk=5.8e7,
                           thickness=35e-6) for h in heights)
    return auto_configure([(board, "fr4")], BAND, MEDIA, thin_conductors=foils, **kwargs)


def _check(cfg, planes, board=None):
    def inspect(cells):
        assert np.all(np.isfinite(cells) & (cells > 0))
        nodes = np.r_[0., np.cumsum(cells)]
        assert nodes[-1] == pytest.approx(cfg.domain[2], abs=TOL)
        z = nodes - cfg.offset[2]

        def index(p):
            k = int(np.argmin(abs(z - p)))
            assert z[k] == pytest.approx(p, abs=TOL)
            return k

        assert len({index(p) for p in planes}) == len(set(planes))
        ratios = cells[1:] / cells[:-1]
        keep = np.ones(len(ratios), dtype=bool)
        if board is not None:
            i, j = map(index, board)
            if j - i >= 3 and abs(cells[i+1] - 2*cells[i]) <= 1.e-12*cells[i+1]:
                keep[i:i+2] = False
            if j - i >= 3 and abs(cells[j-2] - 2*cells[j-1]) <= 1.e-12*cells[j-2]:
                keep[j-3:j-1] = False
        assert np.all(np.maximum(ratios, 1 / ratios)[keep] <= 1.3 + 1.e-10)

    if cfg.dz_profile is not None:
        inspect(np.asarray(cfg.dz_profile))
    sim = Simulation(**cfg.to_sim_kwargs())
    grid = sim.freeze_mesh()
    inspect(np.asarray(grid.cells(2))[grid.pad_z_lo:grid.nz - grid.pad_z_hi - 1])


@pytest.mark.parametrize("height", [3., 5., 7.77, 11.1])
def test_air_sheet_above_a_thin_board(height):
    cfg = _board_plan([height])
    _check(cfg, [height*M], (0., .0016))
    sim = Simulation(**cfg.to_sim_kwargs())
    x, y, z = cfg.offset
    plane = z + height*M
    sim.add(Box((x, y, z), (x+.04, y+.04, z+.0016)), material="fr4")
    sim.add_thin_conductor(Box((x+.008, y+.005, plane), (x+.032, y+.035, plane)),
                           sigma_bulk=5.8e7, thickness=35.e-6)
    assert_sheet_planes(sim, 2, [plane])


def test_several_sheets_including_interface_and_inside_laminate():
    z0 = -.005
    heights = [7.77, 1.6, .8, 3., 3.]
    cfg = _board_plan(heights, origin=z0)
    _check(cfg, [z0 + h*M for h in heights], (z0, z0+.0016))
    other = _board_plan([.8, 1.6, 3., 7.77], origin=z0)
    np.testing.assert_array_equal(cfg.dz_profile, other.dz_profile)


def test_thick_board_and_bare_column():
    cfg = _board_plan([24.5], thickness=20., domain=DOMAIN, dx_override=M)
    _check(cfg, [.0245], (0., .020))
    bare = auto_configure([(_foil(.0055), "pec")], BAND, MEDIA,
                          domain=DOMAIN, dx_override=M, boundary="pec")
    _check(bare, [.0055])
    on_node = _board_plan([25.], thickness=20., domain=DOMAIN, dx_override=M)
    assert on_node.dz_profile is None
    _check(on_node, [.025], (0., .020))


def test_matching_thin_interface_does_not_change_the_profile():
    plan = _board_plan([1.6])
    original = _board_plan([])
    np.testing.assert_array_equal(plan.dz_profile, original.dz_profile)
    _check(plan, [.0016], (0., .0016))


def test_memory_retry_rechecks_the_pitch():
    base = _board_plan([25.], thickness=20., domain=DOMAIN)
    assert base.dz_profile is None
    limit = .99 * base.estimated_memory_mb
    plan = _board_plan([25.], thickness=20., domain=DOMAIN, max_memory_mb=limit)
    assert plan.dx > base.dx
    assert plan.estimated_memory_mb <= limit
    _check(plan, [.025], (0., .020))


def test_distinct_heights_are_never_silently_merged():
    with pytest.raises(RfxRefusal, match="sheet planes.*finer dx_override"):
        _board_plan([5., 5.1], domain=DOMAIN, dx_override=M)
    finer = _board_plan([5., 5.1], domain=DOMAIN, dx_override=.25*M)
    _check(finer, [.005, .0051], (0., .0016))
    with pytest.raises(RfxRefusal, match="outside"):
        _board_plan([45.], domain=DOMAIN)
    _check(_board_plan([45.]), [.045], (0., .0016))
    with pytest.raises(RfxRefusal, match="dt_override"):
        _board_plan([24.5], thickness=20., domain=DOMAIN,
                    dx_override=M, dt_override=1.e-13)


def test_declared_simulation_still_uses_its_initial_grid():
    sim = Simulation(domain=DOMAIN, freq_max=BAND[1], boundary="pec", snap="declared")
    sim.add(Box((0., 0., 0.), (.04, .04, .02)), material="fr4")
    sim.add_thin_conductor(_foil(.0245), sigma_bulk=5.8e7, thickness=35.e-6)
    grid = sim.freeze_mesh()
    np.testing.assert_allclose(grid.cells(2), M, atol=TOL, rtol=0)


@pytest.mark.parametrize("prop", ["mu_r", "eps_r"])
@pytest.mark.parametrize("height", [.00122, .00343, .01878])
def test_sheet_preserves_phase_resolution_after_grading(prop, height):
    domain = (.02,)*3
    band = (1.e9, 4.9e9)
    volume = Box((0.,)*3, domain)
    sheet = Box((0., 0., height), (.02, .02, height))
    material = {prop: 9.}
    bodies = [(volume, "host"), (sheet, "pec")]
    cfg = auto_configure(bodies, band, {"host": material}, domain=domain, boundary="pec")
    sim = Simulation(**cfg.to_sim_kwargs())
    sim.add_material("host", **material)
    for shape, name in bodies:
        sim.add(shape, material=name)
    grid = sim.freeze_mesh()
    widest = max(max(grid.cells(a)) for a in range(3))
    assert min(abs(np.cumsum(grid.cells(2))-height)) < TOL
    observed = 299792458./band[1]/3/widest
    assert observed >= 20.
    assert cfg.cells_per_wavelength == pytest.approx(observed)
    assert sim.realized_geometry().cells_per_wavelength.medium == pytest.approx(observed)
