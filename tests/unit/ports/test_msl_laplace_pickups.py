"""A symmetric Laplace launch stays centred on the realized strip (#3717)."""
import jax
import numpy as np
import pytest

from rfx import Box, GaussianPulse, Simulation
from rfx.grid import Grid
from rfx.sources.msl_port import MSLPort, compute_msl_mode_profile, msl_physical_point


@pytest.mark.parametrize("direction,refine", [("+x", 3), ("-y", 4)])
def test_clipping_preserves_the_same_part_of_the_laplace_profile(direction, refine):
    """The symmetric fine box leaves two extra columns per side at either refinement."""
    d = 2.0**-12
    grid = Grid(freq_max=20e9, domain=(20*d, 20*d, 12*d), dx=d, cpml_layers=0, cpml_axes="")
    width = 4.125*d
    assert round(5 * width * refine / d) % refine == 2

    def profile(centre, start, stop):
        port = MSLPort(feed_x=6*d, y_lo=centre*d - width/2, y_hi=centre*d + width/2,
                       z_lo=0., z_hi=4*d, direction=direction, impedance=50.)
        mode = compute_msl_mode_profile(grid, port, eps_r_sub=2.2, refine=refine)
        assert mode["j_grid_lo"] == start
        assert (mode["trace_j_lo"], mode["trace_j_hi"]) == (centre-2, centre+2)
        field = mode["ez_profile"]
        assert field.shape == (stop-start, 4)
        assert np.isfinite(field).all()
        voltage = field.sum(axis=1)*d
        mid = centre-start
        np.testing.assert_allclose(voltage[mid-2:mid+3], 1., rtol=0., atol=1e-12)
        assert 0 < voltage[mid+3] < 1 and 0 < voltage[mid-3] < 1
        return field

    full = profile(10, 4, 17)
    left = profile(4, 0, 11)
    right = profile(16, 10, 21)
    scale = np.max(np.abs(full))
    np.testing.assert_allclose(left, full[2:], rtol=0., atol=1e-10*scale)
    np.testing.assert_allclose(right, full[:-2], rtol=0., atol=1e-10*scale)
    np.testing.assert_allclose(left, right[::-1], rtol=0., atol=1e-10*scale)


def _pickup_board(direction):
    def point(along, across, z):
        return msl_physical_point(direction, along, across, z)

    sim = Simulation(freq_max=18e9, domain=point(.048, .012, .008), dx=.0005,
                     boundary="cpml", cpml_layers=8, precision="float64")
    sim.add_material("board", eps_r=3.2, sigma=.002)
    sim.add(Box(point(.002, .002, .002), point(.046, .010, .004)), material="board")
    sim.add(Box(point(.001825, .001825, .002), point(.046175, .010175, .002)), material="pec")
    sim.add(Box(point(.003825, .004825, .004), point(.044175, .007175, .004)), material="pec")
    feed, pickup = (.004, .0045) if direction[0] == "+" else (.044, .0435)
    sim.add_msl_port(point(feed, .006, .002), direction=direction, width=.00235, height=.002,
                     n_probe_offset=20, n_probe_spacing=4, n_probes=3,
                     waveform=GaussianPulse(f0=9e9, bandwidth=.9))
    for across in (.0045, .0075):
        site = point(pickup, across, .0035)
        sim.add_lumped_rlc(site, "ez", R=50., topology="parallel")
        sim.add_probe(site, "ez")
    return sim


@pytest.mark.slow
@pytest.mark.parametrize("route,direction", [
    ("run", "+x"), ("run", "-y"), ("forward", "-x"), ("forward", "+y"),
])
def test_mirrored_pickups_receive_equal_work(route, direction):
    """Symmetry applies at every update, including a partial pulse record."""
    with jax.enable_x64():
        sim = _pickup_board(direction)
        print(route, direction, "preflight", sim.preflight())
        result = (sim.run(n_steps=3600, compute_s_params=False) if route == "run"
                  else sim.forward(n_steps=3600, checkpoint=False))
        field = np.asarray(result.time_series)
        assert field.shape == (3600, 2)
        assert np.isfinite(field).all()
        voltage = .0005 * field
        midpoint = .5 * (voltage + np.vstack((np.zeros(2), voltage[:-1])))
        for stop in (900, 1800, 3600):
            pair = field[:stop]
            peak = np.max(np.abs(pair))
            assert peak > 0
            work = result.dt * np.sum(midpoint[:stop]**2, axis=0) / 50.
            print(route, direction, stop, "work (J)", work, "relative field gap",
                  np.max(np.abs(pair[:, 0] - pair[:, 1])) / peak)
            assert np.isfinite(work).all() and np.all(work > 0)
            assert abs(work[0] - work[1]) <= 1e-8 * max(work)
            assert np.max(np.abs(pair[:, 0] - pair[:, 1])) <= 1e-8 * peak
