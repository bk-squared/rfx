"""Feed-plane S and its derivatives on a shielded h/4 microstrip."""

import jax
import jax.numpy as jnp
import numpy as np
import pytest

from rfx import Box, Simulation
from rfx.preflight.line_port_coverage import port_node_coordinate
from rfx.sources.msl_port import msl_physical_point


FREQUENCIES = np.array([4., 6., 8.]) * 1e9


def _line(direction="+x", *, wall=False, unlike=False):
    h, length, width = .8e-3, 9.6e-3, 4e-3

    def point(x, y, z):
        return msl_physical_point(direction, x, y, z)

    sim = Simulation(freq_max=12e9, domain=point(length, width, 2.4e-3),
                     dx=h / 4, precision="float64", snap="declared",
                     boundary="pec", cpml_layers=0)
    sim.add_material("substrate", eps_r=2.2, sigma=0. if wall else .25)
    sim.add(Box((0., 0., 0.), point(length, width, h)), material="substrate")
    if unlike:
        sim.add_material("beside", eps_r=6.)
        sim.add_material("over", eps_r=3.5)
        lower, upper = np.sort([point(0., 0., 0.), point(length, 1.6e-3, h)], axis=0)
        sim.add(Box(tuple(lower), tuple(upper)), material="beside")
        sim.add(Box(point(0., 0., h), point(length, width, 1.2e-3)), material="over")
    ends = [1.6e-3, length if wall else length - 1.6e-3]
    if direction[0] == "-":
        ends = [length - x for x in ends]
    lo, hi = [port_node_coordinate(sim, point(x, width / 2, 0.), axis=direction[1])
              for x in sorted(ends)]
    sim.add(Box(point(lo, width / 2 - h, h), point(hi, width / 2 + h, h)), material="pec")
    for index in range(1 if wall else 2):
        sim.add_msl_port(point(ends[index], width / 2, 0.), name=f"p{index}",
                         width=2 * h, height=h, impedance=(43., 67.)[index],
                         direction=direction if index == 0 else "+-"[direction[0] == "+"] + direction[1],
                         eps_r_sub=2.2, n_probe_offset=8, n_probe_spacing=2, n_probes=3)
    return sim, hi - lo


def _permittivity(sim):
    grid = sim._build_realized_grid()
    return sim._assemble_materials(grid, sheet_specs=[], pec_sheets=[], pec_wires=[])[0].eps_r


def _network(sim, **options):
    result = sim.compute_msl_s_matrix(**options)
    assert result.wave_reader == "mode_overlap", result.wave_reader_reason
    return result


def _line_waves(result):
    """Launch unit power waves at each real reference and recover modal voltages."""
    s = np.moveaxis(np.asarray(result.S), -1, 0)
    root = np.sqrt(result.reference_impedances)[:, None]
    unit = np.eye(s.shape[-1])
    v = root * (unit + s)
    i = (unit - s) / root
    zi = np.asarray(result.modal_line_impedances).T[:, :, None] * i
    return (v - zi) @ np.linalg.inv(v + zi)


@pytest.mark.parametrize("wall", [False, True], ids=["lossy", "short"])
def test_feed_plane_waves(wall):
    with jax.enable_x64():
        sim, distance = _line(wall=wall)
        result = _network(sim, n_steps=5000, freqs=FREQUENCIES)
        gamma = np.asarray(result.line_gammas)[0]
        if wall:
            expected = -np.exp(-2 * gamma * distance)[:, None, None]
        else:
            assert np.all(gamma.real > 0.)
            expected = np.exp(-gamma * distance)[:, None, None] * np.array([[0., 1.], [1., 0.]])
        np.testing.assert_allclose(_line_waves(result), expected, atol=.01, rtol=0.)


@pytest.mark.parametrize("direction", ["+x", "-y"])
def test_waves_on_a_line_with_a_cover_and_an_unlike_side(direction):
    """The time-domain wave between the ports travels as the solved section says, and nothing returns."""
    with jax.enable_x64():
        sim, distance = _line(direction, unlike=True)
        plain, _ = _line(direction)
        result = _network(sim, n_steps=6000, freqs=FREQUENCIES)
        travelled = np.exp(-np.asarray(result.line_gammas)[0] * distance)
        without = np.exp(-np.asarray(_network(plain, n_steps=800, freqs=FREQUENCIES).line_gammas)[0] * distance)
        assert np.all(np.abs(travelled - without) > .1)
        expected = travelled[:, None, None] * np.array([[0., 1.], [1., 0.]])
        np.testing.assert_allclose(_line_waves(result), expected, atol=.01, rtol=0.)


def test_run_forward_same_section(monkeypatch):
    from rfx.measurement._msl_section_solve import _Operator

    calls = []
    solve = _Operator.solve

    def counted(operator):
        calls.append(operator.omega)
        return solve(operator)

    monkeypatch.setattr(_Operator, "solve", counted)
    with jax.enable_x64():
        sim, _ = _line()
        options = dict(n_steps=800, freqs=FREQUENCIES)
        direct = _network(sim, **options)
        expected = sorted(2 * np.pi * FREQUENCIES)
        np.testing.assert_array_equal(sorted(calls), expected)
        calls.clear()
        forward = _network(sim, eps_override=_permittivity(sim), **options)
        np.testing.assert_array_equal(sorted(calls), expected)
        np.testing.assert_allclose(forward.S, direct.S, rtol=0., atol=1e-4 * np.max(np.abs(direct.S)))


@pytest.mark.parametrize("direction", ["-x", "+y", "-y"])
def test_turned_short(direction):
    with jax.enable_x64():
        options = dict(n_steps=5000, freqs=FREQUENCIES)
        reference = _network(_line(wall=True)[0], **options)
        turned = _network(_line(direction, wall=True)[0], **options)
        np.testing.assert_allclose(turned.S, reference.S, rtol=0., atol=1e-4 * np.max(np.abs(reference.S)))


@pytest.mark.parametrize("region", ["section", "block"])
def test_s_material_derivative(region):
    with jax.enable_x64():
        sim, _ = _line()
        base = _permittivity(sim)
        x = (jnp.arange(base.shape[0]) + .5) * sim._build_realized_grid().dx
        substrate = base > 1.
        block = substrate & (jnp.abs(x - 4.8e-3) < .8e-3)[:, None, None]
        changed = block if region == "block" else substrate & ~block

        def observables(delta):
            eps = base + block + delta * changed
            result = _network(sim, n_steps=800, freqs=np.array([6e9]),
                              eps_override=eps, checkpoint_every=32)
            s = result.S[..., 0]
            return jnp.stack((jnp.abs(s[0, 0])**2, jnp.angle(s[1, 0]),
                              s[0, 0].real, s[0, 0].imag, s[1, 0].real, s[1, 0].imag))

        step = 1e-4
        difference = (observables(step) - observables(-step)) / (2 * step)
        assert np.all(np.abs(difference) > 1e-8)
        _, tangent = jax.jvp(observables, (0.,), (1.,))
        _, pull = jax.vjp(observables, 0.)
        adjoint = jnp.stack([pull(row)[0] for row in jnp.eye(len(difference))])
        np.testing.assert_allclose(tangent, difference, rtol=.01, atol=0.)
        np.testing.assert_allclose(adjoint, difference, rtol=.01, atol=0.)


def test_orthogonal_transverse_field_and_plane_derivatives():
    from rfx.measurement.msl_mode_reader import modal_amplitudes

    with jax.enable_x64():
        q, ds = jnp.array([160. - 2j]), .2e-3
        area = jnp.array([[1., 2.], [2., 3.]]) * 1e-8
        ew = jnp.array([[[1. + .3j, 1.j], [2., .5j]]])
        ez = ew * (.4 + .2j)
        hw, hz = -ez / 47., ew / 47.
        phase = jnp.exp(-.5j * q * ds)
        a, b = 1.2 - .4j, -.7 + .1j
        e, h = a + b, a * phase - b / phase
        foreign = jnp.array([[[2.j, -1. - .3j], [0., 0.]]])
        fields = jnp.stack((e * ew + foreign, e * ez, h * hw, h * hz))

        def amplitudes(x):
            return jnp.stack(modal_amplitudes(x, (ew, ez, hw, hz), q, ds, (area, area), 1))[:, 0]

        np.testing.assert_allclose(amplitudes(fields), [a, b], rtol=1e-12)
        direction = jnp.array([1j, .1, -.02j, .03])[:, None, None, None] * jnp.ones_like(fields)
        step = 1e-5
        fd = (amplitudes(fields + step * direction) - amplitudes(fields - step * direction)) / (2 * step)
        _, tangent = jax.jvp(amplitudes, (fields,), (direction,))
        weights = jnp.array([1j, .5 - .2j])
        _, pull = jax.vjp(amplitudes, fields)
        np.testing.assert_allclose(tangent, fd, rtol=1e-8)
        np.testing.assert_allclose(jnp.sum(pull(weights)[0] * direction).real,
                                   jnp.dot(weights, fd).real, rtol=1e-8)


def test_dump_replays_vi_only(tmp_path):
    from rfx import load_port_vi_dump_npz, replay_smatrix_from_port_vi_dump

    with jax.enable_x64():
        sim, _ = _line()
        path = tmp_path / "vi.npz"
        _network(sim, n_steps=800, freqs=FREQUENCIES, raw_3probe_dump_path=str(path))
        dump = load_port_vi_dump_npz(path)
        replay = replay_smatrix_from_port_vi_dump(dump)
        assert replay.wave_reader == "voltage_current"
        assert replay.wave_reader_reason
        np.testing.assert_allclose(replay.s_params, dump.production_smatrix, atol=1e-10, rtol=1e-10)


@pytest.mark.parametrize("operand", ["eps", "sigma", "mu", "electric_ratio", "magnetic_ratio"])
def test_overlap_material_derivatives(operand):
    from dataclasses import replace
    from rfx.measurement.msl_mode_reader import _port_waves
    from rfx.measurement.msl_section_reference import section_reference
    from tests.unit.sparams._section_fixture import referee_section

    with jax.enable_x64():
        section = referee_section(conductivity=.0073)
        rng = np.random.default_rng(127)
        shape = (4, 2, 1, *section.eps.shape[1:])
        fields = rng.normal(size=shape) + 1j * rng.normal(size=shape)
        fields[2:] /= 100.
        values = (section.eps, section.sigma, section.mu, *section.ratios)
        index = ("eps", "sigma", "mu", "electric_ratio", "magnetic_ratio").index(operand)
        direction = np.asarray(values[index], dtype=float) * rng.normal(size=values[index].shape)

        def waves(t):
            changed = list(values)
            changed[index] = jnp.asarray(values[index], dtype=jnp.float64) + t * direction
            feed = replace(section, eps=changed[0], sigma=changed[1], mu=changed[2], ratios=changed[3:])
            return jnp.stack(_port_waves(feed, fields, 61., section_reference(feed, [2.e9]), [2.e9])[:2])

        step = 1e-5
        expected = (waves(step) - waves(-step)) / (2 * step)
        _, tangent = jax.jvp(waves, (0.,), (1.,))
        _, pull = jax.vjp(waves, 0.)
        norm = jnp.linalg.norm(expected)
        assert norm > 0
        assert jnp.linalg.norm(tangent - expected) < .01 * norm
        np.testing.assert_allclose(pull(expected.conj() / norm)[0], norm, rtol=.01, atol=0.)


@pytest.mark.parametrize("band", [(1.e9, 12.e9), (.2e9, 5.e9)])
def test_interpolated_mode_and_derivatives(monkeypatch, band):
    from rfx.measurement import _msl_section_solve as solver
    from tests.unit.sparams._section_fixture import referee_section

    with jax.enable_x64():
        section = referee_section(conductivity=.0073)
    values = np.stack([np.asarray(x, dtype=float) for x in (section.eps, section.sigma, section.mu, *section.ratios)])
    frequencies = np.linspace(*band, 40)
    rng = np.random.default_rng(5)
    direction = np.zeros_like(values)
    direction[0] = values[0] * rng.normal(size=values[0].shape)
    factors = {}
    mode, tangent, _ = solver.host_reference(section, frequencies, values, direction=direction, factors=factors)
    size = np.linalg.norm(tangent, axis=1, keepdims=True)
    seed = np.divide(tangent.conj(), size, out=np.zeros_like(tangent), where=size > 0)
    _, gradient, _ = solver.host_reference(section, frequencies, values, cotangent=seed, factors=factors)
    assert len(factors) < 20
    monkeypatch.setattr(solver, "FREQUENCY_LEVELS", ())
    direct, slope, _ = solver.host_reference(section, frequencies, values, direction=direction)
    half = (len(mode) + 2) // 2
    for rows in (slice(0, 1), slice(1, 2), slice(2, half), slice(half, None)):
        assert np.linalg.norm(mode[rows] - direct[rows]) < 1e-5 * np.linalg.norm(direct[rows])
        assert np.linalg.norm(tangent[rows] - slope[rows]) < 1e-4 * np.linalg.norm(slope[rows])
    np.testing.assert_allclose(np.sum(gradient * direction), np.sum(seed * tangent).real, rtol=1e-6)


def test_no_value_beside_the_feed_chooses_the_reader():
    """A slight step in the board before the first probe, alone, in a batch and under a derivative."""
    def reflected(step):
        sim, _ = _line(wall=True)
        sim.add_material("step", eps_r=2.2 + step)
        sim.add(Box((1.8e-3, .8e-3, 0.), (2.4e-3, 1.6e-3, .8e-3)), material="step")
        return _network(sim, n_steps=600, freqs=FREQUENCIES).S[0, 0]

    with jax.enable_x64():
        alone = {step: np.asarray(reflected(step)) for step in (-1e-5, 0., 1e-5)}
        batch = jax.vmap(reflected)(jnp.array([0., 1e-5]))
        slope = jax.jvp(reflected, (0.,), (1.,))[1]
        difference = (alone[1e-5] - alone[-1e-5]) / 2e-5
        np.testing.assert_allclose(batch, [alone[0.], alone[1e-5]], atol=1e-9, rtol=0)
        assert np.abs(difference).max() > 0
        np.testing.assert_allclose(slope, difference, atol=1e-3 * np.abs(difference).max(), rtol=0)


def test_a_feed_with_graded_cells_reads_like_an_even_one():
    def reflected(cells):
        length, d = 9.6e-3, .2e-3
        along = np.full(48, d)
        along[8:24] *= cells
        sim = Simulation(freq_max=12e9, domain=(length, 4e-3, 2.4e-3), dx=d, dx_profile=along, precision="float64",
                         snap="declared", boundary="pec", cpml_layers=0)
        sim.add_material("substrate", eps_r=2.2, sigma=.25)
        sim.add(Box((0., 0., 0.), (length, 4e-3, .8e-3)), material="substrate")
        sim.add(Box((1.6e-3, 1.2e-3, .8e-3), (length, 2.8e-3, .8e-3)), material="pec")
        sim.add_msl_port((1.6e-3, 2e-3, 0.), width=1.6e-3, height=.8e-3, direction="+x", eps_r_sub=2.2,
                         n_probe_offset=8, n_probe_spacing=2, n_probes=3)
        return np.asarray(_network(sim, n_steps=5000, freqs=FREQUENCIES).S)

    with jax.enable_x64():
        np.testing.assert_allclose(reflected(np.linspace(.8, 1.2, 16)), reflected(1.), atol=1e-3, rtol=0)


def test_failed_mode_keeps_the_voltage_current_reader(monkeypatch):
    from rfx.errors import RfxUnsupported
    from rfx.measurement import _msl_section_solve as solve

    def failed(*args):
        raise RfxUnsupported("msl_mode_ambiguous: planted")

    with jax.enable_x64():
        sim, _ = _line()
        monkeypatch.setattr(solve._Operator, "solve", failed)
        result = sim.compute_msl_s_matrix(n_steps=200, freqs=FREQUENCIES)
        assert result.wave_reader == "voltage_current"
        assert "msl_mode_ambiguous" in result.wave_reader_reason
        assert np.isfinite(result.S).all()


def _covered_section(rng, cover=None):
    """A closed line under a dielectric cover, by default a drawn one, with the frequencies to read."""
    from rfx import Box, Simulation
    from tests.unit.sparams._section_fixture import captured_section

    if cover is None:
        substrate, cover, width = rng.uniform(2, 11), rng.uniform(2, 12), .014
        thick, strip, shift = rng.choice([.0005, .001]), rng.choice([.001, .002]), rng.choice([0., .001])
        freqs = 3e9, 14e9, 22e9
    else:
        substrate, width, thick, strip, shift, freqs = 2.7, .020, .001, .002, .003, (16e9,)
    sim = Simulation(freq_max=26e9, domain=(.016, width, .004), dx=.0005, boundary="pec", snap="declared")
    for name, eps, low, high in (("substrate", substrate, 0., .001), ("cover", cover, .001, .001 + thick)):
        sim.add_material(name, eps_r=eps)
        sim.add(Box((0, 0, low), (.016, width, high)), material=name)
    middle = width / 2 - shift
    sim.add(Box((.002, middle - strip / 2, .001), (.016, middle + strip / 2, .001)), material="pec")
    sim.add_msl_port((.002, middle, 0.), width=strip, height=.001, direction="+x", impedance=50.)
    return captured_section(sim), freqs


@pytest.mark.parametrize("scene", [0, 7, 18, 28, "review"])
def test_the_mode_of_a_covered_line_leads_its_whole_spectrum(scene):
    """The mode read is the one that a dense solve of every mode of the section ranks first by its static overlap."""
    import scipy.linalg
    from rfx.measurement import _msl_section_solve as solver

    with jax.enable_x64():
        section, freqs = _covered_section(*((None, 11.1031) if scene == "review" else (np.random.default_rng(scene),)))
    values = np.stack([np.asarray(x, dtype=float) for x in (section.eps, section.sigma, section.mu, *section.ratios)])
    for freq in freqs:
        operator = solver._Operator(section, freq, values)
        operator.solve()
        w0, w1, w2 = (a[operator.ids][:, operator.ids].toarray() for a in (operator.a0, operator.a1, operator.a2))
        nx = int(operator.keep[0].sum())
        mass = w1[nx:, :nx] @ np.linalg.solve(w0[:nx, :nx], w1[:nx, nx:]) - w2[nx:, nx:]
        squares, fields = scipy.linalg.eig(w0[nx:, nx:], mass)
        first = squares[np.argmax(operator._overlap(fields))]
        assert abs(operator.k**2 - first) < 1e-6 * abs(first)


def _strip_step(direction):
    """A lossless step from a 1.905 to a 5.08 mm strip on 1.27 mm of permittivity 6.15, in a closed metal box."""
    h, length, width = 1.27e-3, 50.8e-3, 15.24e-3
    strips, feed = (1.905e-3, 5.08e-3), 3.81e-3

    def point(x, y, z):
        return msl_physical_point(direction, x, y, z)

    sim = Simulation(freq_max=6e9, domain=point(length, width, 5 * h), dx=h / 4, precision="float64", snap="declared",
                     boundary="pec", cpml_layers=0)
    sim.add_material("substrate", eps_r=6.15)
    sim.add(Box((0., 0., 0.), point(length, width, h)), material="substrate")
    ends = [port_node_coordinate(sim, point(x, width / 2, 0.), axis=direction[1]) for x in (feed, length - feed)]
    spans = (ends[0], length / 2), (length / 2, ends[1])
    for (lo, hi), strip in zip(spans, strips):
        sim.add(Box(point(lo, (width - strip) / 2, h), point(hi, (width + strip) / 2, h)), material="pec")
    for name, x, strip, sign in zip(("narrow", "wide"), (feed, length - feed), strips, "+-"):
        sim.add_msl_port(point(x, width / 2, 0.), name=name, width=strip, height=h, impedance=50.,
                         direction=sign + direction[1], eps_r_sub=6.15, n_probe_offset=24, n_probe_spacing=2, n_probes=3)
    return sim


@pytest.mark.parametrize("direction", ["+x", "+y"])
def test_unlike_strips_conserve_power(direction):
    """A mode's voltage times current is not its power, by another amount on each strip: unscaled, S21/S12 is 1.020."""
    with jax.enable_x64():
        result = _network(_strip_step(direction), n_steps=6000, freqs=np.array([3e9]))
        s = np.asarray(result.S)[..., 0]
        assert abs(s[1, 0]) > .5
        np.testing.assert_allclose(s[1, 0], s[0, 1], rtol=1e-3)
        np.testing.assert_allclose(s.conj().T @ s, np.eye(2), atol=1e-3)


def test_power_scale_is_the_power_the_mode_carries():
    """A plane wave of 1 V over three air cells carries 3 V²/eta, whatever impedance names its current."""
    from rfx.measurement.msl_mode_reader import power_scale

    with jax.enable_x64():
        eta, d = 376.730313668, 1e-3
        area = jnp.full((3, 1), d * d)
        ez = jnp.full((1, 3, 1), 1. / d)
        fields = jnp.zeros_like(ez), ez, -ez / eta, jnp.zeros_like(ez)
        carried = 3. / eta
        for impedance in (eta / 3., eta / 2.):
            scale = power_scale(fields, jnp.array([impedance]), jnp.array([0.]), d, (area, area))
            np.testing.assert_allclose(scale**2 / impedance, carried, rtol=1e-12)
            assert scale[0].real > 0.


def test_measured_power_and_waves_agree_on_a_lossy_line():
    length, width, height = 24e-3, 8e-3, 4e-3
    sim = Simulation(freq_max=10e9, domain=(length, width, height), dx=.25e-3, snap="declared", boundary="pec", cpml_layers=0)
    sim.add_material("board", eps_r=4.4, sigma=.0294)
    sim.add(Box((0, 0, 0), (length, width, 1e-3)), material="board")
    sim.add(Box((3e-3, 3e-3, 1e-3), (20e-3, 5e-3, 1e-3)), material="pec")
    sim.add_port((20e-3, 4e-3, 0.), "ez", impedance=5., extent=1e-3)
    sim.add_msl_port((3e-3, 4e-3, 0.), width=2e-3, height=1e-3, direction="+x", impedance=50., mode="uniform",
                     eps_r_sub=4.4, n_probe_offset=24, n_probe_spacing=2, n_probes=3)
    result = sim.compute_mixed_s_matrix(freqs=np.array([3e9, 7e9]), n_steps=12000, skip_preflight=True)
    assert result.wave_reader == "mode_overlap"
    np.testing.assert_allclose(np.abs(result.S[0, 1]), np.abs(result.S_wave[0, 1]), rtol=2e-3)


def test_a_port_narrower_than_its_strip_reads_the_strip():
    def impedance(width):
        sim = Simulation(freq_max=10e9, domain=(14e-3, 8e-3, 4e-3), dx=.25e-3, snap="declared", boundary="pec", cpml_layers=0)
        sim.add_material("board", eps_r=4.)
        sim.add(Box((0, 0, 0), (14e-3, 8e-3, 1e-3)), material="board")
        sim.add(Box((2e-3, 2.5e-3, 1e-3), (14e-3, 5.5e-3, 1e-3)), material="pec")
        sim.add_msl_port((2e-3, 4e-3, 0.), width=width, height=1e-3, direction="+x", impedance=50., mode="uniform",
                         eps_r_sub=4., n_probe_offset=20, n_probe_spacing=2, n_probes=3)
        return np.asarray(sim.compute_msl_s_matrix(freqs=np.array([4e9]), n_steps=200).modal_line_impedances)

    np.testing.assert_allclose(impedance(1e-3), impedance(3e-3), rtol=1e-5)


def test_s_of_a_line_beside_an_absorber_is_that_of_its_mode():
    """A symmetric open line, its field reaching the absorber: S is the closed form of a line with the mode's q and Zc."""
    from tests.unit.runners._msl_multidevice_scene import FREQS, build_scene

    result = build_scene("T1", excite_all=True).sim.compute_msl_s_matrix(freqs=FREQS, n_steps=4200)
    assert result.wave_reader == "mode_overlap"
    step = (np.asarray(result.modal_line_impedances)[0] - 50) / (np.asarray(result.modal_line_impedances)[0] + 50)
    turn = np.exp(-np.asarray(result.line_gammas)[0] * .008)
    through, back = turn * (1 - step**2), step * (1 - turn**2)
    expected = np.array([[back, through], [through, back]]) / (1 - step**2 * turn**2)
    np.testing.assert_allclose(np.asarray(result.S), expected, rtol=0, atol=9e-6)
