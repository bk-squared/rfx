"""A rectangular port beside a conformal wall that runs inside the last row of cells.

A TE10 field does not vary along the narrow side, so the guide of that height must carry the wave and give the
S-parameters of a guide whose walls lie on nodes. Along the broad side the cut sets the cutoff.
"""
import jax
import jax.numpy as jnp
import numpy as np
import pytest

from rfx import Simulation
from rfx.boundaries.spec import Boundary, BoundarySpec
from rfx.boundaries.waveguide_edges import default_conformal_weights
from rfx.core.yee import MaterialArrays
from rfx.errors import RfxRefusal
from rfx.grid import C0
from rfx.model.waveguide_modes import on_cut_rows, ports_on_cut_rows
from rfx.simulation import run, run_until_decay

MM = 1e-3
FREQS = np.linspace(5e9, 7e9, 5)


def _guide(height, ports, width=39 * MM, freqs=FREQS):
    wall = Boundary(lo="pec", hi="pec", conformal=True)
    sim = Simulation(freq_max=7e9, domain=(width, 150 * MM, height), dx=3 * MM, cpml_layers=12, snap="declared",
                     boundary=BoundarySpec(x=wall, y="cpml", z=wall))
    for name, y, direction in (("near", 30 * MM, "+y"), ("far", 120 * MM, "-y"))[:ports]:
        sim.add_waveguide_port(y, direction=direction, mode=(1, 0), mode_type="TE", f0=6e9, bandwidth=.4,
                               freqs=freqs, name=name)
    return sim


def _wave(height):
    """Ez at each row in front of the port and one behind it, for one watt whatever the height."""
    sim = _guide(height, 1)
    rows = int(np.ceil(height / (3 * MM) - 1e-9))
    for y in (120 * MM, 12 * MM):
        for row in range(rows):
            sim.add_probe((18 * MM, y, (row + .5) * 3 * MM), "ez")
    record = np.asarray(sim.run(n_steps=700, skip_preflight=True).time_series, float) * np.sqrt(height)
    return record[:, :rows], record[:, rows:]


@pytest.mark.parametrize("height", [20 * MM, 19.7 * MM])
def test_the_launched_wave_is_that_of_a_guide_with_walls_on_nodes(height):
    ahead, behind = _wave(18 * MM)
    cut_ahead, cut_behind = _wave(height)
    share = np.ones(7)
    share[-1] = height / (3 * MM) - 6
    peak = np.abs(ahead).max()
    np.testing.assert_allclose(cut_ahead, ahead[:, :1] * share, rtol=0, atol=1e-5 * peak)
    np.testing.assert_allclose(cut_behind, behind[:, :1] * share, rtol=0, atol=1e-5 * peak)
    assert np.abs(behind).max() < 5e-3 * peak


def test_the_s_matrix_without_a_reference_run_is_that_of_a_guide_with_walls_on_nodes():
    on_nodes, cut = (np.asarray(_guide(height, 2).compute_waveguide_s_matrix(n_steps=1500, normalize=False).s_params)
                     for height in (18 * MM, 20 * MM))
    np.testing.assert_allclose(cut, on_nodes, rtol=0, atol=1e-4)


@pytest.mark.parametrize("width", [37.8 * MM, 38.4 * MM])
def test_the_port_takes_the_cutoff_of_the_free_width(width):
    result = _guide(18 * MM, 2, width).compute_waveguide_s_matrix(n_steps=1500, normalize=False)
    reflected, sent = np.asarray(result.s_params)[:, 0]
    assert np.abs(reflected).max() < .015
    beta = np.sqrt((2 * np.pi * FREQS / C0) ** 2 - (np.pi / width) ** 2)
    planes = np.asarray(result.reference_planes, float)
    delay, expected = (np.polyfit(2 * np.pi * FREQS, phase, 1)[0]
                       for phase in (-np.unwrap(np.angle(sent)), beta * abs(planes[1] - planes[0])))
    assert delay == pytest.approx(expected, rel=.01)


def test_the_checks_of_an_s_matrix_read_the_cutoff_of_the_free_width():
    """3.9 GHz lies between the cutoff of 13 whole cells and that of the free 37.8 mm: no wave, so no failed extraction."""
    sim = _guide(18 * MM, 2, 37.8 * MM, np.array([3.9e9, 5e9, 6e9, 7e9]))
    result = sim.compute_waveguide_s_matrix(n_steps=1100, normalize=False, strict_passivity=True, skip_preflight=True)
    s = np.asarray(result.s_params)
    assert np.isnan(s[..., 0]).all() and np.isfinite(s[..., 1:]).all()
    assert result.s21_phase_residual_deg_rms < 1


@pytest.mark.parametrize("entry", ["run", "forward"])
def test_the_longest_echo_is_timed_with_the_cutoff_of_the_free_width(entry):
    result = getattr(_guide(18 * MM, 1, 37.8 * MM, np.array([4.2e9, 6e9])), entry)(n_steps=2, skip_preflight=True)
    assert float(result.settling_echo_bound["g"]) == pytest.approx(np.sqrt(1 - (C0 / 75.6e-3 / 4.2e9) ** 2), rel=.03)


def _overlaps(ports):
    """The power that the E profile of each mode carries with the H profile of each other one."""
    area = np.outer(ports[0].u_widths, ports[0].v_widths)
    parts = [[np.asarray(p, float) for p in (c.ey_profile, c.ez_profile, c.hy_profile, c.hz_profile)] for c in ports]
    return np.array([[np.sum((a[0] * b[3] - a[1] * b[2]) * area) for b in parts] for a in parts])


def _cut(sim):
    """The grid of ``sim``, its port as built on whole cells, and the free share of every E edge."""
    grid = sim._build_grid()
    port = sim._build_waveguide_port_config(sim._waveguide_ports[0], grid, sim._waveguide_ports[0].freqs, 60)
    return grid, port, default_conformal_weights(sim, grid)


def test_the_modes_of_each_port_beside_a_cut_wall_stay_orthogonal_in_any_order():
    wall = Boundary(lo="pec", hi="pec", conformal=True)
    sim = Simulation(freq_max=9e9, domain=(38 * MM, 150 * MM, 26 * MM), dx=3 * MM, cpml_layers=12, snap="declared",
                     boundary=BoundarySpec(x=wall, y="cpml", z=wall))
    sim.add_waveguide_port(30 * MM, direction="+y", n_modes=4, f0=8.5e9, bandwidth=.3, freqs=np.array([8.5e9]))
    _, modes, shares = _cut(sim)
    other = [mode._replace(x_index=mode.x_index + 20) for mode in modes]
    ports = ports_on_cut_rows([cfg for pair in zip(modes, other) for cfg in pair], shares)
    for of_one in (ports[::2], ports[1::2]):
        assert [c.mode_indices for c in of_one] == [(1, 0), (0, 1), (1, 1), (1, 1)]
        np.testing.assert_allclose(_overlaps(of_one), -np.eye(4), rtol=0, atol=1e-6)
    assert all(a is b for a, b in zip(ports_on_cut_rows(ports, shares), ports))
    alone = [ports_on_cut_rows([mode._replace(multimode=False)], shares)[0] for mode in modes]
    np.testing.assert_allclose(_overlaps(ports_on_cut_rows(alone, shares)), -np.eye(4), rtol=0, atol=1e-6)
    twice = ports_on_cut_rows([alone[2], alone[2]], shares)
    assert all(cfg is alone[2] for cfg in twice)


def test_a_port_from_the_result_of_other_walls_is_refused():
    _, port, shares = _cut(_guide(18 * MM, 1, 37.8 * MM))
    fitted = on_cut_rows(port, shares)
    closed = (shares[0].at[fitted.u_hi - 1, fitted.x_index, 2].set(0.0), *shares[1:])
    beside = on_cut_rows(port, closed)
    assert on_cut_rows(beside, tuple(jnp.where(s == 0, -0.0, s) for s in closed)) is beside
    for walls in (_cut(_guide(18 * MM, 1, 38.4 * MM))[2], closed, None):
        with pytest.raises(RfxRefusal, match="other|another"):
            on_cut_rows(fitted, walls)


@pytest.mark.parametrize("n_end", [None, 7])
def test_a_given_end_of_the_drive_and_a_given_echo_stand_beside_a_port(n_end):
    grid, port, shares = _cut(_guide(18 * MM, 1, 37.8 * MM))
    ones = jnp.ones(grid.shape)
    result = run_until_decay(grid, MaterialArrays(ones, jnp.zeros(grid.shape), ones), decay_by=.01, n_end=n_end, max_steps=4,
                             min_steps=1, check_interval=2, boundary="cpml", cpml_axes="y", pec_axes="xz",
                             waveguide_ports=[port], conformal_weights=shares, echo_bound=dict(tau_max=1e-7))
    assert result.decay_stop.values["echo_tau_max_s"] == pytest.approx(1e-7)
    assert result.decay_stop.values["drive_end_step"] == pytest.approx(np.nan if n_end is None else n_end, nan_ok=True)


def test_a_compiled_run_takes_fixed_shares_of_its_edges():
    grid, port, shares = _cut(_guide(18 * MM, 1, 37.8 * MM))
    ones = jnp.ones(grid.shape)

    def ahead(eps):
        materials = MaterialArrays(ones.at[6, 30, 3].set(eps), jnp.zeros(grid.shape), ones)
        return run(grid, materials, 60, boundary="cpml", cpml_axes="y", pec_axes="xz", waveguide_ports=[port],
                   conformal_weights=shares, return_state=True).state.ez[6, 24, 3]

    assert abs(float(ahead(1.5))) > 0
    assert float(jax.jit(ahead)(1.5)) == pytest.approx(float(ahead(1.5)), rel=1e-4)


def test_analytic_port_uses_the_staircase_when_the_cut_is_disabled():
    from contextlib import redirect_stdout
    from io import StringIO
    from rfx.measurement.waveguide_s import extract_waveguide_s11

    wall = Boundary("pec", "pec", conformal=True)
    sim = Simulation(freq_max=25e9, domain=(.022, .0164, .008), dx=MM, snap="declared",
                     boundary=BoundarySpec(x="cpml", y=wall, z="pec"), cpml_layers=5)
    sim.add_waveguide_port(.005, name="src", mode_profile="analytic", f0=20e9,
                           freqs=np.array([9e9, 20e9]), probe_offset=8)
    with redirect_stdout(StringIO()) as log:
        result = sim.run(n_steps=100, conformal_pec=False)
    port = result.waveguide_ports["src"]
    assert port.a == pytest.approx(.017)
    assert port.f_cutoff == pytest.approx(C0 / .034)
    assert "fc_TE10=8.817 GHz" in log.getvalue()
    assert "at or below the TE10 cutoff" not in log.getvalue()
    np.testing.assert_allclose(extract_waveguide_s11(port)[0], -.614171 + .007533j, atol=1e-4)
