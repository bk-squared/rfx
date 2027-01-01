"""Microstrip mode launch on a uniform line and its rotation."""

from unittest.mock import patch

import jax
import jax.numpy as jnp
import numpy as np
import pytest

from rfx import Box, CWSource, DebyePole, GaussianPulse, Simulation
from rfx.boundaries.spec import Boundary, BoundarySpec
from rfx.measurement import msl_mode_reader as reader
from rfx.model.graded_grid import e_node_dual_spacings
from rfx.sources.port_drive import drive_samples


FREQUENCIES = np.array([8.25e9, 10e9])


def _line(*, mode="eigenmode", graded=False, rotate=False, short=False, small=False,
          terminates=None, layers=None, waveform=None, far=None, end=None):
    dx = .4e-3 if small else .2e-3
    length, breadth, top = (.0128, .008, .004) if small else (.0144, .0128, .0032)
    centre, h, width = breadth / 2, .0008, .0024
    margin = .0024 if small else .0026
    profile = dx * np.array([1.] * 6 + [.9, 1.1, 1., 1.]) if graded else None

    def point(x, y, z):
        return (y, x, z) if rotate else (x, y, z)

    sim = Simulation(freq_max=20e9, domain=point(length, breadth, top), dx=dx, dz_profile=profile,
                     cpml_layers=(8 if small else 16) if layers is None else layers,
                     boundary=BoundarySpec(x="cpml", y="cpml", z=Boundary(lo="pec", hi="cpml")),
                     snap="declared")
    sim.add_material("board", eps_r=2.2)
    sim.add(Box((0, 0, 0), point(length, breadth, h)), material="board")
    sim.add(Box(point(.0012 if short else 0, centre - width / 2, h),
                point(end or length, centre + width / 2, h)), material="pec")
    for x, sign in ((margin, "+"), (length - margin, "-")):
        sim.add_msl_port(position=point(x, centre, 0), width=width, height=h,
                         direction=sign + ("y" if rotate else "x"), excite=sign == "+",
                         mode=mode if sign == "+" else far or mode, waveform=waveform,
                         impedance=50. if small else 5000., eps_r_sub=2.2,
                         n_probes=3, n_probe_spacing=3, n_probe_offset=5 if small else 10,
                         terminates=terminates)
    sim.add_probe(point(margin + .002, centre, h / 2), "ez")
    return sim


def _projection(section, fields, modes, frequencies):
    _, q, mode = modes
    width, height = section.widths
    areas = (width[:, None] * e_node_dual_spacings(height)[None, :],
             e_node_dual_spacings(width)[:, None] * height[None, :])
    weighted = reader.wave_areas(section, frequencies)
    p, b = reader.modal_amplitudes(fields, jnp.moveaxis(mode, 1, 0), q, section.ds, weighted, 1)
    p, b = np.asarray(p[0]), np.asarray(b[0])
    grid = section.grid
    inside = (slice(None), slice(grid.pad_y_lo, -grid.pad_y_hi), slice(grid.pad_z_lo, -grid.pad_z_hi))

    def norm(pair):
        energy = sum(np.abs(field)**2 * np.asarray(section.eps[c]) * areas[c - 1]
                     for c, field in enumerate(pair, 1))
        return np.sqrt(energy[inside].sum(axis=(-2, -1)))

    electric = np.asarray(mode)[:, :2]
    other = [np.asarray(fields[c][0]) - (p + b)[:, None, None] * electric[:, c] for c in range(2)]
    return norm(other) / norm([p[:, None, None] * electric[:, c] for c in range(2)]), (
        p * np.exp(1j * np.real(q) * section.offset))


def test_outgoing_voltage_and_field_beside_the_mode():
    """At 2 mm, read both waves and compare the complex forward voltage at the feed, down to a tenth of the band."""
    frequencies = np.array([2e9, 4e9, *FREQUENCIES])
    original = reader._port_waves
    n = 3000
    for kind in ("eigenmode", "laplace"):
        sim = _line(mode=kind, terminates=[])
        observed = []

        def capture(section, fields, reference, modes, frequencies):
            if not observed:
                observed.append((*_projection(section, fields, modes, frequencies), section.dt))
            return original(section, fields, reference, modes, frequencies)

        with patch.object(reader, "_port_waves", capture):
            result = sim.compute_msl_s_matrix(freqs=frequencies, n_steps=n, enforce_passivity=False)
        assert result.wave_reader == "mode_overlap", result.wave_reader_reason
        residual, voltage, dt = observed[0]
        if kind == "laplace":
            assert np.all(residual[2:] > .05), residual
        else:
            assert np.all(residual <= .02), residual
            wave = drive_samples(sim._msl_ports[0].waveform, dt, n, jnp.float32)
            spectrum = np.exp(-2j * np.pi * frequencies[:, None] * (dt * np.arange(n))) @ np.asarray(wave) * dt
            np.testing.assert_allclose(voltage, spectrum, rtol=.02, atol=0.)


def test_a_shorter_record_is_the_start_of_a_longer_one():
    """The drive is still on at the end of both records."""
    def record(steps):
        sim = _line(small=True, waveform=lambda t: jnp.sin(2 * jnp.pi * 10e9 * t) * (1 - jnp.exp(-(t / 1e-10)**2)))
        sim.add_probe((.0044, .004, .002), "ez")
        return np.asarray(sim.run(n_steps=steps, compute_s_params=False, skip_preflight=True).time_series)

    short, long = record(300), record(600)
    peak = np.abs(long).max(axis=0)
    assert np.all(peak > 1)
    assert np.all(np.abs(short - long[:300]) <= 9 * np.spacing(peak))


def test_nothing_stands_at_the_feed_after_the_pulse():
    """A pulse with a mean leaves no charge above the strip, and a run until decay stops."""
    sim = _line(small=True, layers=16, waveform=lambda t: jnp.exp(-((t - 1.2e-10) / 2.5e-11)**2))
    sim.add_probe((.0044, .004, .002), "ez")
    above = np.asarray(sim.run(n_steps=2500, compute_s_params=False, skip_preflight=True).time_series)[:, 1]
    assert np.abs(above[-1]) < 1e-2 * np.abs(above).max()
    sim = _line(small=True, layers=16)
    sim.add_probe((.0044, .004, .002), "ez")
    steps = len(sim.run(until_decay=1e-5, decay_max_steps=6000, compute_s_params=False, skip_preflight=True).time_series)
    assert steps < 6000


@pytest.mark.parametrize("waveform, share", [
    (lambda t: jnp.sin(2 * jnp.pi * 10e9 * t), "15.6"),
    (GaussianPulse(f0=20e9, bandwidth=.8), "19.3"),
    (lambda t: jnp.sin(2 * jnp.pi * 10e9 * t) * (1 - jnp.exp(-(t / 5e-11)**2)), "1.4"),
    (lambda t: jnp.sin(2 * jnp.pi * 10e9 * t) * (1 - jnp.exp(-(t / 1e-10)**2)), None),
    (CWSource(f0=20e9), None),
    (GaussianPulse(f0=10e9, bandwidth=.8), None),
])
def test_a_waveform_above_the_band_is_named(waveform, share):
    """The first two leave a field beside the line more than twice the line's own near the feed."""
    found = _line(small=True, layers=16, waveform=waveform).preflight().by_code("msl_mode_waveform_band")
    assert len(found) == (share is not None)
    if found:
        assert f"reaches {share} % of its peak" in str(found[0])
        assert "Switch a sine on smoothly. For a short pulse, raise freq_max" in str(found[0])
    assert not _line(small=True, mode="laplace", waveform=waveform).preflight().by_code("msl_mode_waveform_band")


def test_a_table_read_at_the_nearest_step_is_judged_as_the_run_applies_it():
    dt = float(_line(small=True, layers=16)._build_grid().dt)
    times = np.arange(4000) * dt
    table = jnp.asarray(np.sin(2 * np.pi * 10e9 * times) * np.exp(-((times - 5e-10) / 1.2e-10)**2), jnp.float32)
    sim = _line(small=True, layers=16, waveform=lambda t: table[jnp.clip(jnp.round(t / dt).astype(int), 0, 3999)])
    assert not sim.preflight().by_code("msl_mode_waveform_band")


@pytest.mark.parametrize("columns, port", [((4, 8), "msl_0"), ((6, 10), "msl_0"), ((22, 26), "msl_1"), ((7, 25), None)])
def test_a_switched_sheet_stays_ahead_of_the_feeds(columns, port):
    """The feeds stand on columns 6 and 26, and the sheet lies one cell above the strip."""
    sim = _line(small=True, graded=True)
    sim.add_pinned_sheet(plane_index=3, i_range=columns, j_range=(4, 16), name="lid")
    length = columns[1] - columns[0]
    layout = ((np.ones((length, 13)), np.ones((length + 1, 12))),)
    if port is None:
        assert np.asarray(sim.forward(n_steps=2, skip_preflight=True, pinned_sheet_layout=layout).time_series).shape == (2, 1)
        return
    with pytest.raises(ValueError, match=f"'lid'.*{port}.*ahead of the feed"):
        sim.forward(n_steps=2, skip_preflight=True, pinned_sheet_layout=layout)


def test_a_default_port_on_the_same_strip():
    """The default port ends the strip at itself unless it is told not to."""
    with pytest.raises(NotImplementedError, match=r"end the strip at that port and pass terminates=\[\]"):
        _line(small=True, far="laplace", end=.0104).run(n_steps=2, skip_preflight=True, compute_s_params=False)
    _line(small=True, far="laplace", end=.0104, terminates=[]).run(
        n_steps=2, skip_preflight=True, compute_s_params=False)


def test_probe_record():
    for graded in (False, True):
        sim = _line(small=True, graded=graded)
        run = np.asarray(sim.run(n_steps=360, compute_s_params=False, skip_preflight=True).time_series)
        forward = np.asarray(sim.forward(n_steps=360, skip_preflight=True).time_series)
        peak = np.max(np.abs(run))
        assert peak > 0
        np.testing.assert_allclose(run, forward, rtol=0, atol=9 * np.spacing(np.float32(peak)))


def test_rotated_line():
    values = []
    for rotate in (False, True):
        result = _line(rotate=rotate, small=True, graded=True).compute_msl_s_matrix(
            freqs=FREQUENCIES, n_steps=1200, enforce_passivity=False)
        assert result.wave_reader == "mode_overlap", result.wave_reader_reason
        values.append(np.asarray(result.S))
    assert np.all(np.abs(values[0][1, 0]) > .5)
    np.testing.assert_allclose(*values, atol=1e-4 * np.max(np.abs(values[0])), rtol=0)


def _substrate_record(graded, precision):
    sim = _line(small=True, graded=graded)
    sim._precision = precision
    shape = sim.freeze_mesh().shape
    mask = jnp.arange(shape[2]) < 2

    def field(eps):
        substrate = jnp.broadcast_to(jnp.where(mask, eps, 1.), shape)
        return sim.forward(eps_override=substrate, n_steps=600, skip_preflight=True).time_series[:, 0]

    return field


def test_substrate_derivative():
    """Check the whole probe derivative and the reverse pass at its strongest sample.

    The difference is taken in float64: in float32 the rounding of the record is up to 2 % of a difference this small.
    """
    for graded in (False, True):
        step = .005
        with jax.enable_x64():
            exact = _substrate_record(graded, "float64")
            difference = np.asarray((exact(2.2 + step) - exact(2.2 - step)) / (2 * step))
        assert difference.dtype == np.float64
        peak = int(np.argmax(np.abs(difference)))
        assert abs(difference[peak]) > .01
        field = _substrate_record(graded, "float32")
        _, derivative = jax.jvp(field, (2.2,), (1.,))
        reverse = jax.grad(lambda eps: field(eps)[peak])(2.2)
        np.testing.assert_allclose(derivative, difference, rtol=0, atol=.002 * abs(difference[peak]))
        np.testing.assert_allclose(reverse, difference[peak], rtol=.002, atol=0)


def test_rear_continuation():
    with pytest.raises(NotImplementedError, match="extend the strip and substrate"):
        _line(small=True, short=True).run(n_steps=2, skip_preflight=True, compute_s_params=False)
    with pytest.raises(NotImplementedError, match="requires an absorber behind"):
        _line(small=True, layers=0).run(n_steps=2, skip_preflight=True, compute_s_params=False)
    with pytest.raises(ValueError, match="Omit terminates"):
        _line(small=True, terminates=[1])


def test_several_devices():
    with pytest.raises(NotImplementedError, match="transverse current sheet on one device"):
        _line(small=True).forward(n_steps=2, distributed=True, skip_preflight=True)


@pytest.mark.parametrize("kind, reason", [
    ("dispersive", "msl_section_dispersive_feed"), ("rlc", "msl_section_rlc_feed")])
def test_what_the_line_mode_cannot_hold_is_refused_before_the_run(kind, reason):
    """A plain run would drive nothing here either, so the message must not send the user there."""
    sim = _line(small=True)
    if kind == "dispersive":
        sim.add_material("lossy", eps_r=2.2, debye_poles=[DebyePole(delta_eps=1., tau=1e-11)])
        sim.add(Box((0, 0, 0), (.0128, .008, .0004)), material="lossy")
    else:
        sim.add_lumped_rlc((.0024, .004, .0004), "ez", R=50., L=1e-9)
    with pytest.raises(NotImplementedError, match=reason) as refusal:
        sim.run(n_steps=2, skip_preflight=True, compute_s_params=False)
    assert "without the S extraction" not in str(refusal.value)


def test_a_dispersive_block_beyond_the_feed_runs():
    """The drive must not depend on the path that couples sources through the dispersive update."""
    records = []
    for poles in ((), (DebyePole(delta_eps=1., tau=1e-11),)):
        sim = _line(small=True)
        sim.add_material("block", eps_r=3., debye_poles=list(poles) or None)
        sim.add(Box((.0076, 0, .002), (.0088, .008, .0028)), material="block")
        records.append(np.asarray(sim.run(n_steps=360, skip_preflight=True, compute_s_params=False).time_series))
    plain, lossy = records
    assert np.abs(plain).max() > 1
    assert 0 < np.abs(lossy - plain).max() < .2 * np.abs(plain).max()
