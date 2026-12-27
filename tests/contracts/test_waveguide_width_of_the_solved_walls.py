"""A waveguide port is as wide as the guide the run solves."""
import numpy as np
import pytest

from rfx import Simulation
from rfx.boundaries.spec import Boundary, BoundarySpec

MM, C0 = 1e-3, 299792458.0


def guide(width, dx, *, axis="y", span=None, conformal=False, profile="analytic", freqs=(8.86e9, 10e9)):
    normal, across = ("x", "y") if axis == "y" else ("y", "x")
    size = {normal: 40*MM, across: width*MM, "z": 8*MM}
    wall = Boundary(lo="pec", hi="pec", conformal=True) if conformal else "pec"
    sim = Simulation(freq_max=13e9, domain=tuple(size[a] for a in "xyz"), dx=dx*MM, cpml_layers=8, snap="declared",
                     boundary=BoundarySpec(**{normal: "cpml", across: wall, "z": "pec"}))
    ranges = {} if span is None else {f"{across}_range": (0., span*MM)}
    for name, at, sign in (("low", 10*MM, "+"), ("high", 30*MM, "-")):
        sim.add_waveguide_port(at, direction=sign + normal, name=name, mode=(1, 0), mode_type="TE", f0=10e9,
                               freqs=np.array(freqs), mode_profile=profile, **ranges)
    return sim


def port(sim):
    entry = sim._waveguide_ports[0]
    return sim._build_waveguide_port_config(entry, sim._build_grid(), entry.freqs, 1)


@pytest.mark.parametrize("axis", ["x", "y"])
@pytest.mark.parametrize("dx,solved", [(1., 17.), (.5, 17.), (.25, 16.75)])
def test_analytic_cutoff_is_that_of_the_solved_walls(axis, dx, solved):
    for span in (None, 16.8):
        cfg = port(guide(16.8, dx, axis=axis, span=span))
        assert cfg.a == pytest.approx(solved*MM, rel=1e-12)
        assert cfg.f_cutoff == pytest.approx(C0/(2*solved*MM), rel=1e-6)


@pytest.mark.parametrize("dx", [1., .5, .25])
def test_a_width_on_the_mesh_keeps_its_bits(dx):
    assert port(guide(17., dx)).a == 17*MM


@pytest.mark.parametrize("span", [None, 16.8])
def test_a_conformal_wall_keeps_the_drawn_width(span):
    assert port(guide(16.8, 1., conformal=True, span=span)).a == pytest.approx(16.8*MM, rel=1e-12)


def test_a_guide_between_mesh_lines_reads_the_s_matrix_of_its_solved_width():
    drawn, ranged, solved = (np.asarray(sim.compute_waveguide_s_matrix(normalize=False, n_steps=1500).s_params)
                             for sim in (guide(16.8, 1.), guide(16.8, 1., span=16.8), guide(17., 1.)))
    assert np.isfinite(solved).all() and abs(solved[0, 0, 1]) < .01
    np.testing.assert_allclose(drawn, solved, rtol=0, atol=1e-6)
    np.testing.assert_allclose(ranged, solved, rtol=0, atol=1e-6)
