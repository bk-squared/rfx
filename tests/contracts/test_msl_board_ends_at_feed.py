"""A microstrip port reads its substrate on the line's side of the feed plane, whichever way it looks."""

import jax
import numpy as np
import pytest

import rfx

MM, EPS = 1e-3, 6.15
FREQS = np.array([3e9, 5e9, 7e9])
LENGTH = 32
GRADED = np.full(LENGTH, MM)
GRADED[14:18] = np.array([.8, 1.2, .8, 1.2]) * MM


def _board(reference=None, *, eps=EPS, along="x", graded=False, mode="laplace", second="msl", ends=(6, 26), region=None):
    def at(s, t, z):
        point = (s * MM, t * MM, z * MM)
        return point if along == "x" else (point[1], point[0], point[2])

    sim = rfx.Simulation(
        domain=at(LENGTH, 16, 10), dx=MM, freq_max=10e9, boundary="pec", cpml_layers=0,
        precision="float64", snap="declared", **({f"d{along}_profile": GRADED} if graded else {}))
    sim.add_material("board", eps_r=eps, sigma=.02)
    sim.add(rfx.Box(at(ends[0], 2, 0), at(ends[1], 14, 3)), material="board")
    if region is not None:
        sim.add_material("region", eps_r=4., sigma=.02)
        sim.add(rfx.Box(at(region[0], 2, 0), at(region[1], 14, 3)), material="region")
    sim.add(rfx.Box(at(6, 6, 3), at(26, 10, 3)), material="pec")
    ports = [(26, "-", "far")] + ([(6, "+", "near")] if second == "msl" else [])
    for s, sign, name in ports:
        sim.add_msl_port(at(s, 8, 0), width=4 * MM, height=3 * MM, direction=sign + along,
                         impedance=50., mode=mode, name=name, eps_r_sub=reference,
                         n_probe_offset=5, n_probe_spacing=2, n_probes=3)
    if second == "wire":
        sim.add_port(at(6, 8, 0), "ez", extent=3 * MM, impedance=50.)
    sim.add_probe(at(16, 8, 1), "ez")
    return sim


def _close(actual, expected):
    actual, expected = np.asarray(actual), np.asarray(expected)
    assert np.isfinite(expected).all() and np.abs(expected).max() > 0
    np.testing.assert_allclose(actual, expected, rtol=0, atol=1e-5 * np.abs(expected).max())


@pytest.mark.parametrize("along,graded", [("x", False), ("y", False), ("x", True)])
def test_board_that_ends_at_its_feeds_is_read_as_the_board(along, graded):
    """The equal boards are compared on a short record. The equal ends need a settled one: both ports read H half a
    cell beyond E on the same side, so S11 and S22 of a record cut at 400 steps differ by 1.2e-3."""
    with jax.enable_x64():
        def solve(reference, n_steps=400):
            return np.asarray(_board(reference, along=along, graded=graded).compute_msl_s_matrix(
                freqs=FREQS, n_steps=n_steps).S)

        _close(solve(None), solve(EPS))
        if not graded:
            settled = solve(None, n_steps=8000)
            _close(settled[0, 0], settled[1, 1])


def test_mixed_calculator_reads_the_board():
    with jax.enable_x64():
        def solve(reference):
            return _board(reference, second="wire").compute_mixed_s_matrix(freqs=FREQS, n_steps=400).S[:, 1]

        _close(solve(None), solve(EPS))


@pytest.mark.parametrize("graded", [False, True])
@pytest.mark.parametrize("call", ["run", "forward"])
def test_launch_field_is_solved_on_the_board(call, graded):
    with jax.enable_x64():
        def record(reference):
            return getattr(_board(reference, graded=graded), call)(n_steps=200).time_series

        _close(record(None), record(EPS))


def test_slope_to_the_board_permittivity_is_given():
    with jax.enable_x64():
        def reflection(eps):
            return _board(eps=eps, mode="uniform").compute_msl_s_matrix(freqs=FREQS, n_steps=400).S[0, 0]

        step = 1e-3
        value, slope = jax.jvp(reflection, (EPS,), (1.,))
        difference = np.asarray(reflection(EPS + step) - reflection(EPS - step)) / (2 * step)
        _close(value, reflection(EPS))
        np.testing.assert_allclose(slope, difference, rtol=0, atol=.01 * np.abs(difference).max())


def _with_override(region):
    sim = _board(ends=(0, LENGTH))
    drawn = _board(ends=(0, LENGTH), region=region)
    eps = drawn._assemble_materials(drawn._build_grid(), pec_sheets=[], pec_wires=[])[0].eps_r
    return sim.compute_msl_s_matrix(freqs=FREQS, n_steps=150, eps_override=eps).S, drawn


@pytest.mark.parametrize("region", [(16, 21), (11, 16)], ids=["at_far_probe", "at_near_probe"])
def test_design_region_may_begin_at_the_first_probe(region):
    with jax.enable_x64():
        overridden, drawn = _with_override(region)
        _close(overridden, drawn.compute_msl_s_matrix(freqs=FREQS, n_steps=150).S)


@pytest.mark.parametrize("region,port", [((16, 22), "far"), ((10, 16), "near")])
def test_design_region_inside_the_shifted_line_is_refused(region, port):
    with jax.enable_x64(), pytest.raises(NotImplementedError, match=f"{port!r} sees a permittivity from 4 to 6.15"):
        _with_override(region)


def test_preflight_measures_the_board_under_both_ports():
    with jax.enable_x64():
        sim = _board()
        far, near = [sim._msl_realized_substrate(port, 2) for port in sim._msl_ports]
    assert far["n"] == near["n"] == 3
    np.testing.assert_allclose([far["h_real"], near["h_real"]], 3 * MM)
