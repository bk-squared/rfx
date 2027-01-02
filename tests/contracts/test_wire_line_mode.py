"""Wire reference planes read with the mode of the line's section: S of a short, and what happens without that mode."""
import warnings

import jax
import jax.numpy as jnp
import numpy as np
import pytest

import rfx
from rfx.errors import AccuracyWarning, RfxRefusal, RfxUnsupported

CELL, SHORT, SPEED = 1e-3, .056, 299792458.
MIDDLE = {n: SPEED / (4 * (SHORT - 1.5 * n * CELL)) for n in (10, 14)}
BAND = np.array([1.2e9, MIDDLE[10], 2.142e9, MIDDLE[14], 3.4e9])
STEPS = 5000


def shorted(planes, *extra):
    """An air strip in a metal box with a metal plate 56 mm from either port."""
    sim = rfx.Simulation(domain=(.124, .008, .004), dx=CELL, freq_max=4e9, snap="declared", cpml_layers=8,
                         boundary=dict(x="cpml", y="pec", z="pec"))
    sim.add(rfx.Box((.005, .003, .002), (.119, .005, .002)), material="pec")
    sim.add(rfx.Box((.062, 0., 0.), (.062, .008, .004)), material="pec")
    for box in extra:
        sim.add(box, material="pec")
    for x, way in ((.006, "-x"), (.118, "+x")):
        sim.add_port((x, .004, 0.), "ez", extent=.002, direction=way, impedance=85., reference_plane_cells=planes,
                     waveform=rfx.GaussianPulse(f0=2.5e9, bandwidth=.85))
    return sim


def reflection(freqs, dt, eps_r=1.):
    """S11 of the short for a plane wave on this grid."""
    q = 2 / CELL * np.arcsin(np.sin(np.pi * freqs * dt) * CELL * np.sqrt(eps_r) / (SPEED * dt))
    return -np.exp(-2j * q * SHORT)


def ran(sim, freqs=BAND, steps=STEPS):
    result = sim.run(n_steps=steps, compute_s_params=True, s_param_freqs=freqs, skip_preflight=True)
    return np.asarray(result.s_params), result


def test_a_short_has_the_closed_form_phase_a_quarter_wave_from_the_planes():
    found = {}
    for planes in (10, 14):
        with warnings.catch_warnings(record=True) as told:
            warnings.simplefilter("always")
            s, result = ran(shorted(planes))
        assert not [w for w in told if "reference-plane port" in str(w.message)]
        assert np.max(result.settling_db) < -40
        error = np.angle(s[0, 0] / reflection(BAND, result.dt), deg=True)
        assert np.abs(error).max() < 1, (planes, error)
        np.testing.assert_allclose(np.abs(s[0, 0]), 1., atol=.01)
        found[planes] = s[0, 0]
    np.testing.assert_allclose(found[10], found[14], atol=.0175)


def test_forward_returns_the_same_s_and_its_derivative_by_the_filling():
    sim = shorted(14)
    shape = sim._build_grid().shape

    def reflected(eps_r):
        return sim.forward(eps_override=eps_r * jnp.ones(shape, jnp.float32), n_steps=STEPS, port_s11_freqs=BAND,
                           skip_preflight=True).s_params[0, 0]

    value, slope = jax.jvp(reflected, (jnp.float32(1.),), (jnp.float32(1.),))
    s, result = ran(sim)
    np.testing.assert_allclose(value, s[0, 0], atol=1e-4)
    step = 1e-5
    exact = (reflection(BAND, result.dt, 1 + step) - reflection(BAND, result.dt, 1 - step)) / (2 * step)
    np.testing.assert_allclose(slope, exact, atol=.01 * np.abs(exact).max())


def test_a_third_conductor_is_named_and_planes_in_the_near_field_too():
    floating = rfx.Box((.002, .006, .002), (.050, .007, .002))
    with pytest.warns(AccuracyWarning, match="port 0: its line impedance is measured.*msl_section_multiconductor"):
        ran(shorted(10, floating), steps=200)
    with pytest.warns(AccuracyWarning, match=r"port 0: from .* GHz the waves at its two planes"):
        ran(shorted(3))


def planted(monkeypatch, bad):
    """The solve of the section finds no mode at ``bad``."""
    from rfx.measurement._msl_section_solve import _Operator
    solve = _Operator.solve

    def failing(self, *start):
        if abs(self.omega / (2 * np.pi) - bad) < 1e6:
            raise RfxUnsupported("msl_mode_ambiguous: planted")
        return solve(self, *start)
    monkeypatch.setattr(_Operator, "solve", failing)


def test_a_frequency_without_a_mode_is_measured_and_leaves_the_others(monkeypatch):
    """The far frequency would stop a measured line: its planes are more than half a wavelength apart."""
    freqs, steps = np.array([2.2e9, 6.1e9]), 800
    solved, _ = ran(shorted(26), freqs, steps)
    planted(monkeypatch, freqs[1])
    with pytest.raises(ValueError, match="phase-wrap"):
        ran(shorted(26), freqs, steps)
    monkeypatch.undo()
    planted(monkeypatch, freqs[0])
    with pytest.warns(AccuracyWarning, match="no mode at 2.2 to 2.2 GHz, 1 of 2 frequencies: msl_mode_ambiguous"):
        mixed, _ = ran(shorted(26), freqs, steps)
    np.testing.assert_allclose(mixed[..., 1], solved[..., 1], atol=1e-5)
    assert np.isfinite(mixed).all() and np.abs(mixed[..., 0] - solved[..., 0]).max() > 1e-4

    sim = shorted(26)
    ones = jnp.ones(sim._build_grid().shape, jnp.float32)

    def compiled(eps_r):
        return sim.forward(eps_override=eps_r * ones, n_steps=steps, port_s11_freqs=freqs, skip_preflight=True).s_params
    with warnings.catch_warnings(record=True) as told:
        warnings.simplefilter("always")
        value, slope = jax.jit(lambda e: jax.jvp(compiled, (e,), (jnp.ones_like(e),)))(jnp.float32(1.))
        jax.effects_barrier()
    assert any("no mode at 2.2 to 2.2 GHz" in str(w.message) for w in told)
    np.testing.assert_allclose(value, mixed, atol=1e-3)
    assert np.isfinite(slope).all()


def through(height=.004, width=.008, z="pec", filling=None):
    """A matched air strip of 68 mm between two ports in a box with metal side walls."""
    sim = rfx.Simulation(domain=(.080, width, height), dx=CELL, freq_max=4e9, snap="declared", cpml_layers=8,
                         boundary=dict(x="cpml", y="pec", z=z))
    if filling:
        sim.add_material("filling", **filling)
        sim.add(rfx.Box((0., 0., 0.), (.080, width, height)), material="filling")
    sim.add(rfx.Box((.005, width / 2 - .001, .002), (.075, width / 2 + .001, .002)), material="pec")
    for x, way in ((.006, "-x"), (.074, "+x")):
        sim.add_port((x, width / 2, 0.), "ez", extent=.002, direction=way, impedance=85., reference_plane_cells=10,
                     waveform=rfx.GaussianPulse(f0=2.5e9, bandwidth=.85))
    return sim


THROUGH = np.array([1.5e9, 2.5e9, 3.2e9])


def test_a_magnetic_lid_is_named_and_the_line_measured():
    """Solved as a metal lid the line has 82 ohm instead of 110, and a matched line reflects 0.28."""
    lid = rfx.boundaries.spec.Boundary(lo="pec", hi="pmc")
    with pytest.warns(AccuracyWarning, match="port 0: its line impedance is measured.*a magnetic wall .* at z_hi"):
        s, _ = ran(through(z=lid), THROUGH, 1500)
    assert np.abs(s[0, 0]).max() < .01


@pytest.mark.parametrize("low, high", [((0., 0., .006), (.079, .019, .009)), ((0., 0., 0.), (.079, .003, .009))])
def test_a_design_box_beside_the_line_enters_its_mode(low, high):
    """The box starts more than two gap heights from the strip. The same cells as an override give the same line."""
    sim = through(height=.010, width=.020)
    grid = sim._build_grid()
    b = sim._design_box_bounds_from_corners(grid, (low, high))
    cells, ones = tuple(slice(*b[2 * a:2 * a + 2]) for a in range(3)), jnp.ones([b[1] - b[0], b[3] - b[2], b[5] - b[4]])
    call = dict(n_steps=600, port_s11_freqs=THROUGH, skip_preflight=True)

    def boxed(eps_r):
        return sim.forward(design_box=(low, high), design_eps_override=eps_r * ones,
                           design_sigma_override=.02 * ones, **call).s_params

    def drawn(eps_r):
        return sim.forward(eps_override=jnp.ones(grid.shape).at[cells].set(eps_r),
                           sigma_override=jnp.zeros(grid.shape).at[cells].set(.02), **call).s_params

    (s, slope), (same, expected) = (jax.jvp(f, (jnp.float32(10.),), (jnp.float32(1.),)) for f in (boxed, drawn))
    np.testing.assert_allclose(s, same, atol=1e-5)
    np.testing.assert_allclose(slope, expected, atol=1e-3 * np.abs(expected).max())


def test_the_slope_by_empty_occupancy_holds_its_effect_on_the_line():
    """Faint metal in the gap of a lossy line, from port to port, against runs whose line is measured.

    Such a run leaves the loss over its 20 of 68 mm between port and plane out of S21, and has the phase whole.
    """
    sim = through(filling=dict(eps_r=1.5, sigma=.01))
    grid = sim._build_grid()
    rows = tuple(slice(a, b + 1) for a, b in zip(*(grid.position_to_index((x, .004, .001)) for x in (0., .080))))
    metal = jnp.zeros(grid.shape).at[rows].set(1.)

    def called(value):
        return sim.forward(n_steps=1000, port_s11_freqs=THROUGH, skip_preflight=True,
                           pec_occupancy_override=value * metal).s_params[:, 0]

    with warnings.catch_warnings(record=True) as told:
        warnings.simplefilter("always")
        s, slope = (np.asarray(v) for v in jax.jvp(called, (jnp.float32(0.),), (jnp.float32(1.),)))
    assert not [w for w in told if "reference-plane port" in str(w.message)]
    np.testing.assert_allclose(s, np.asarray(sim.forward(n_steps=1000, port_s11_freqs=THROUGH,
                                                         skip_preflight=True).s_params[:, 0]), atol=1e-5)
    step = 2e-4
    one, two, three = (np.asarray(called(jnp.float32(n * step))) for n in (1, 2, 3))
    found = slope[1] / s[1]
    measured = (-5 * one + 8 * two - 3 * three)[1] / (2 * step) / (3 * one - 3 * two + three)[1]
    np.testing.assert_allclose(found.real, measured.real * 68 / 48, rtol=.01)
    np.testing.assert_allclose(found.imag, measured.imag, atol=.002 * np.abs(found.real).max())
    assert np.abs(slope[0]).max() < .005 * np.abs(slope[1]).max()


def test_a_design_box_that_fills_part_of_the_line_is_refused():
    """The planes stand at 20 and 34 mm: S over the filled part would be that of an air line."""
    sim = shorted(14)
    low, high = (.010, 0., 0.), (.014, .008, .004)
    b = sim._design_box_bounds_from_corners(sim._build_grid(), (low, high))
    ones = jnp.ones([b[1] - b[0], b[3] - b[2], b[5] - b[4]])

    def called(eps_r, **loss):
        return sim.forward(n_steps=100, port_s11_freqs=BAND, skip_preflight=True, design_box=(low, high),
                           design_eps_override=eps_r * ones, **loss).s_params

    called(1.)
    with pytest.raises(RfxRefusal, match=r"reference_plane_cells: the wire port.*permittivity 4 against 1 .*x = 10 to"):
        called(4.)
    with pytest.raises(RfxRefusal, match="conductivity in S/m 0.5 against 0"):
        called(1., design_sigma_override=.5 * ones)
    with pytest.raises(Exception, match="permittivity 4 against 1"):
        jax.block_until_ready(jax.jit(called)(4.))
        jax.effects_barrier()


def test_occupancy_along_the_line_is_named_and_refused_in_a_compiled_call():
    """The same conductor beside the strip from the port past both planes is a uniform line, and changes its mode."""
    sim = shorted(14)
    grid = sim._build_grid()

    def solved(low, high):
        window = tuple(slice(a, b + 1) for a, b in zip(*(grid.position_to_index((x, .001, .003)) for x in (low, high))))
        occupied = jnp.zeros(grid.shape).at[window]

        def call(value):
            return sim.forward(n_steps=100, port_s11_freqs=BAND, skip_preflight=True,
                               pec_occupancy_override=occupied.set(value)).s_params
        return call

    with pytest.warns(AccuracyWarning, match="conductor occupancy lies on the section"):
        solved(.004, .045)(.5)
    with pytest.raises(Exception, match="a compiled call cannot choose the reading"):
        jax.block_until_ready(jax.jit(solved(.004, .045))(.5))
        jax.effects_barrier()
    assert np.isfinite(jax.jit(solved(.050, .055))(.5)).all()
