"""Drawn film size: literal cell areas and the measured sheet edge model.
In the half-cell-end drawing, cell centres 3.25..6.75 mm lie in [3.25, 7), giving cells 3.0..7.0 mm spanning 4 mm.
"""
import warnings
import re

import jax
import jax.numpy as jnp
import numpy as np
import pytest

from rfx import Box, Simulation
from rfx.core.yee import init_materials
from rfx.model.materials import assemble_cells
from rfx.model.thin_conductors import (
    DCFilmAdmissionError, admit_dc_film, dc_film_refusals, fold_thin_conductor,
)


def film(*, snap='strict', aligned=False):
    """For the 3.5 x 7 mm drawing, the low edge at 3.5 mm meets cell 3's centre, kept by Box's inclusive low face: 4 x 7 cells."""
    sim = Simulation(10e9, (.024, .016, .012), dx=.001, boundary='pec', snap=snap)
    lo, hi = (.003, .006) if aligned else (.0035, .007)
    shape = Box((lo, .003, .005), (hi, .010, .005))
    sim.add_thin_conductor(shape, sigma_bulk=100., thickness=35e-6)
    return sim, sim._build_realized_grid(), shape


def test_t1_box_area_strict_refusal_and_declared_warning():
    """By hand, sqrt(28/24.5) - 1 = sqrt(8/7) - 1 = +0.0690449676497."""
    sim, grid, shape = film()
    with pytest.raises(DCFilmAdmissionError, match='dc|DC') as caught:
        assemble_cells(sim, grid)
    assert caught.value.code == 'dc_film_area'
    message = str(caught.value)
    assert float(re.search(r'A_d=([^ ]+)', message)[1]) == pytest.approx(2.45e-5, abs=1e-18)
    assert float(re.search(r'A_r=([^ ]+)', message)[1]) == pytest.approx(2.8e-5, abs=1e-18)
    assert 'e=sqrt(A_r/A_d)-1=+0.0690449676497' in message
    assert 0 in dc_film_refusals(sim, grid)
    report = sim.preflight(check_ntff=False, check_resolution=False)
    assert any(i.code == 'dc_film_area' and i.severity == 'error' for i in report)
    sim._snap = 'declared'
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter('always')
        admitted = admit_dc_film(shape, grid, snap='declared')
    assert admitted.declared_area == pytest.approx(2.45e-5, abs=1e-18)
    assert admitted.realized_area == pytest.approx(2.8e-5, abs=1e-18)
    assert any(getattr(w.message, 'code', '') == 'dc_film_area'
               and w.message.severity == 'warning' for w in caught)


def test_t2_on_lattice_area_and_traced_fold():
    sim, grid, shape = film(aligned=True)
    admitted = admit_dc_film(shape, grid)
    assert admitted.declared_area == pytest.approx(2.1e-5, abs=1e-18)
    assert admitted.realized_area == pytest.approx(2.1e-5, abs=1e-18)
    cells = assemble_cells(sim, grid)[0]
    def traced(profile):
        model = Simulation(10e9, (.024, .016, .012), dx=.001,
                           boundary='pec', dx_profile=profile)
        model.add_thin_conductor(shape, sigma_bulk=100., thickness=35e-6)
        g = model._build_realized_grid()
        return fold_thin_conductor(g, model._thin_conductors[0], init_materials(g.shape))[0].sigma_film[0]
    actual = jax.jit(traced)(jnp.full(24, .001))
    np.testing.assert_allclose(actual, cells.sigma_film[0], rtol=2e-7, atol=0)


@pytest.mark.parametrize('snap,severity', [('strict', 'error'), ('declared', 'warning')])
def test_t3_f0_sheet_effective_size(snap, severity):
    """Closed nodes 4..7 span 3 mm, giving a solved span of 3 + sqrt(2)/2 = 3.707 mm vs 3.5 mm drawn."""
    sim = Simulation(10e9, (.024, .016, .012), dx=.001, boundary='pec', snap=snap)
    with warnings.catch_warnings():
        warnings.simplefilter('ignore')
        sim.add_thin_conductor(Box((.0035, .003, .005), (.007, .010, .005)),
                               sigma_bulk=5.8e7, surface_impedance_f0=5e9)
    report = sim.preflight(check_ntff=False, check_resolution=False)
    issues = [i for i in report if i.code == 'sheet_effective_size']
    assert len(issues) == 1
    assert issues[0].severity == severity
    assert 'add_thin_conductor(surface_impedance_f0=...)' in str(issues[0])
    assert '+5.92%' in str(issues[0])



@pytest.mark.parametrize('f0', [None, 5e9])
def test_t6_round_pec_and_f0_sheets_are_named_without_a_size(f0):
    """A round PEC or f0 sheet has no single solved size (#1958)."""
    from rfx.geometry.csg import Cylinder
    sim = Simulation(10e9, (.024, .016, .012), dx=.001, boundary='pec', snap="declared")
    disc = Cylinder(center=(.012, .008, .005), radius=.004, height=0.)
    options = {} if f0 is None else {'surface_impedance_f0': f0}
    with warnings.catch_warnings():
        warnings.simplefilter('ignore')
        sim.add_thin_conductor(disc, sigma_bulk=5.8e7, **options)
    report = sim.preflight(check_ntff=False, check_resolution=False)
    findings = [i for i in report if i.code in ('sheet_effective_size', 'sheet_outline_unjudged')]
    assert [(f.code, f.severity) for f in findings] == [('sheet_outline_unjudged', 'warning')]

@pytest.mark.parametrize('graded', [False, True])
def test_t4_whole_plane_on_cpml_grid(graded):
    """The whole plane spans 16 + 2*8 mm by 12 + 2*8 mm, including CPML padding."""
    kw = {'dy_profile': .001 * np.array([1.] * 4 + [.8, 1.2] * 4 + [1.] * 4)} if graded else {}
    sim = Simulation(10e9, (.024, .016, .012), dx=.001, boundary='cpml', cpml_layers=8, **kw)
    shape = Box((.010, -1., -1.), (.010, 1., 1.))
    sim.add_thin_conductor(shape, sigma_bulk=100., thickness=35e-6)
    grid = sim._build_realized_grid()
    admitted = admit_dc_film(shape, grid)
    assert admitted.declared_area == pytest.approx(.000896, abs=1e-16)
    assert admitted.realized_area == pytest.approx(.000896, abs=1e-16)
    assert abs(np.sqrt(admitted.realized_area / admitted.declared_area) - 1) <= 1e-12
    assemble_cells(sim, grid)


def test_t5a_2d_whole_line_is_admitted_under_strict():
    """The y span is 10 + 2*8*0.5 = 18 mm, with invariant z contributing a factor of 1."""
    sim = Simulation(15e9, (.024, .010, .0005), dx=.0005,
                     boundary='cpml', cpml_layers=8, mode='2d_tmz', snap='strict')
    shape = Box((.012, -1., -1.), (.0125, 1., 1.))
    sim.add_thin_conductor(shape, sigma_bulk=(2. / 376.730) / 35e-6, thickness=35e-6)
    grid = sim._build_realized_grid()
    admitted = admit_dc_film(shape, grid)
    assert admitted.declared_area == pytest.approx(.018, abs=1e-16)
    assert admitted.realized_area == pytest.approx(.018, abs=1e-16)
    assert abs(admitted.realized_area / admitted.declared_area - 1) <= 1e-12
    assemble_cells(sim, grid)


def test_t5b_2d_half_cell_end_is_refused_under_strict():
    """By hand, 4/3.75 - 1 = +1/15 in one tangential dimension."""
    sim = Simulation(15e9, (.024, .010, .0005), dx=.0005,
                     boundary='pec', mode='2d_tmz', snap='strict')
    shape = Box((.012, .00325, -1.), (.0125, .007, 1.))
    sim.add_thin_conductor(shape, sigma_bulk=(2. / 376.730) / 35e-6, thickness=35e-6)
    grid = sim._build_realized_grid()
    with pytest.raises(DCFilmAdmissionError) as caught:
        assemble_cells(sim, grid)
    assert caught.value.code == 'dc_film_area'
    message = str(caught.value)
    assert float(re.search(r'A_d=([^ ]+)', message)[1]) == pytest.approx(.00375, abs=1e-18)
    assert float(re.search(r'A_r=([^ ]+)', message)[1]) == pytest.approx(.004, abs=1e-18)
    assert 'e=(A_r/A_d)^(1/1)-1=+0.0666666666667' in message


@pytest.mark.parametrize("entry", ["Ru", "Fu", "Rg", "Fg", "R2u", "F2u", "R2g", "F2g"])
def test_film_area_refused_before_step(entry, before_step):
    """A 5.8 mm square film covers 6 mm on each axis, exceeding the 1% tolerance."""
    from tests.admission import solve

    profile = {"dz_profile": np.full(10, .001)} if entry.endswith("g") else {}
    sim = Simulation(10e9, (.010,)*3, dx=.001, boundary="pec", **profile)
    shape = Box((.0021, .0021, .005), (.0079, .0079, .005))
    sim.add_thin_conductor(shape, sigma_bulk=100., thickness=35e-6)
    with pytest.raises(ValueError, match=r"Box DC film: .*sqrt\(A_r/A_d\)-1=\+0\.03448"):
        solve(sim, entry)
