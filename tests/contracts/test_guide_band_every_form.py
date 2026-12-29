"""A frequency bin travels in a guide, or does not, whatever the compiled form and at every limit of the band."""

import jax
import jax.numpy as jnp
import numpy as np
import pytest

from rfx.model.waveguide_modes import C0_LOCAL, PortMedium, guided_dispersion
from tests._x64_compat import enable_x64


def _around(edge, dtype):
    edge = np.asarray(edge, dtype)
    word = np.dtype(f"i{edge.itemsize}")
    return (edge.view(word) + np.arange(-10, 11, dtype=word)).view(dtype)


@pytest.mark.parametrize("x64", [False, True])
def test_a_jitted_reader_keeps_the_band_of_the_plain_one(x64):
    dtype = np.float64 if x64 else np.float32
    rng = np.random.default_rng(3)
    with enable_x64(x64):
        for _ in range(12):
            dx = 10 ** rng.uniform(-4, -2)
            dt = rng.uniform(.3, .57) * dx / C0_LOCAL
            cutoff = rng.uniform(.02, .2) / dt
            medium = PortMedium(float(rng.uniform(1, 4)), 1.)
            speed = C0_LOCAL / np.sqrt(medium.eps_r)
            mesh = .5 * speed * dt * np.hypot(2 / dx, 2 * np.pi * cutoff / speed)
            edges = [np.arcsin(min(1., s)) / (np.pi * dt) for s in (np.pi * dt * cutoff, mesh, 1.)]
            for pitch in (dx, 0.):
                def band(freqs):
                    return guided_dispersion(freqs, cutoff, medium=medium, dt=dt, dx=pitch)[:2]

                freqs = jnp.asarray(np.concatenate([_around(e, dtype) for e in edges]))
                assert freqs.dtype == dtype
                plain, jitted = band(freqs), jax.jit(band)(freqs)
                np.testing.assert_array_equal(plain[0], jitted[0])
                np.testing.assert_array_equal(plain[1], jitted[1])
                host = np.asarray(freqs, np.float64)
                if not pitch:
                    np.testing.assert_array_equal(jitted[1], host * dt >= .5)
                assert np.any(plain[0]) and not np.all(plain[0])


@pytest.mark.parametrize("sine", [.99, .999])
def test_margin_is_applied_to_stepped_frequency(sine):
    dt = 1e-12
    fc = sine / (np.pi * dt)
    f = jnp.asarray(np.arcsin(sine) / (np.pi * dt) * np.array([1., 1.00001, 1.0001, 1.001]), jnp.float32)
    expected = np.sin(np.pi * dt * np.asarray(f, float)) > sine * (1 + 8 * float(np.finfo(np.float32).eps))

    def travels(bins):
        return guided_dispersion(bins, fc, medium=PortMedium(), dt=dt, dx=.00055).travels

    for call in (travels, jax.jit(travels), jax.vmap(travels)):
        np.testing.assert_array_equal(call(f), expected)


@pytest.mark.parametrize("sine,ratio", [(.99, .8), (.8, .6)])
def test_travelling_phase_and_its_slope_when_the_mesh_reaches_nyquist(sine, ratio):
    dt = 1e-12
    dx = C0_LOCAL * dt / ratio
    fc = np.float32(sine / (np.pi * dt))
    bins = jnp.asarray([.25 / dt, .48 / dt, .5 / dt], jnp.float32)
    f = np.asarray(bins, float)[1:]
    q = np.sqrt(np.sin(np.pi * dt * f)**2 - (np.pi * dt * float(fc))**2) / ratio
    expected = np.arcsin(q)
    slope = -(np.pi * dt)**2 * float(fc) / (ratio**2 * q * np.sqrt(1 - q**2))

    def phase(cutoff):
        d = guided_dispersion(bins, cutoff, medium=PortMedium(), dt=dt, dx=dx)
        return d.beta.real[1:] * (dx / 2)

    for read in (phase, jax.jit(phase)):
        np.testing.assert_allclose(read(fc), expected, atol=1e-5)
        np.testing.assert_allclose(jax.jacrev(read)(fc), slope, rtol=1e-4)


@pytest.mark.parametrize("beside", [0., 1e-16, -1e-16, 1e-13, -1e-13, 1e-10, -1e-10, 1e-7, -1e-7])
def test_slope_where_the_mesh_limit_meets_nyquist(beside):
    """The slope is one smooth function there, although the limit in Hz stops at Nyquist."""
    dt = 1e-12
    fc = np.float32(.3 / (np.pi * dt))
    sine = np.pi * dt * float(fc)
    dx = C0_LOCAL * dt / (np.sqrt(1 - sine**2) * (1 + beside))
    ratio = C0_LOCAL * dt / dx
    bins = jnp.asarray([.35 / dt, .48 / dt], jnp.float32)
    q = np.sqrt(np.sin(np.pi * dt * np.asarray(bins, float))**2 - sine**2) / ratio
    slope = -np.pi * dt * sine / (ratio**2 * q * np.sqrt(1 - q**2))

    def phase(cutoff):
        return guided_dispersion(bins, cutoff, medium=PortMedium(), dt=dt, dx=dx).beta.real * (dx / 2)

    for derivative in (jax.jacfwd, jax.jacrev):
        for read in (phase, jax.jit(phase)):
            np.testing.assert_allclose(derivative(read)(fc), slope, rtol=2e-6)


def test_a_wave_one_rounding_below_nyquist_keeps_its_phase_in_every_form():
    """The mesh limit rounds to Nyquist here while its squared sine rounds below one."""
    bins, fc = jnp.asarray([499999997952.], jnp.float32), np.float32(3200478976.)

    def beta(cutoff):
        return guided_dispersion(bins, cutoff, medium=PortMedium(), dt=1e-12, dx=.0002998076129092617).beta.real[0]

    plain = beta(fc)
    assert np.isfinite(plain) and plain > 0
    value, slope = jax.jvp(beta, (fc,), (np.float32(1.),))
    for read in (jax.jit(beta)(fc), value, jax.value_and_grad(beta)(fc)[0]):
        np.testing.assert_array_equal(read, plain)
    for derivative in (slope, jax.grad(beta)(fc), jax.grad(jax.jit(beta))(fc)):
        assert np.isfinite(derivative)


def _filled_port(mode, freqs):
    from rfx.model.waveguide_modes import WaveguidePort, init_waveguide_port

    port = WaveguidePort(35, None, None, .017, .007, (mode, 0), direction="-x",
                         u_slice=(0, 17), v_slice=(0, 7))
    return init_waveguide_port(port, .001, jnp.asarray(freqs, jnp.float32), dt=0,
                               medium=PortMedium(2.25, 1.))._replace(dt=1.7e-12)


@pytest.mark.parametrize("mode", [1, 2])
def test_forward_wave_at_both_ends_of_the_read_band(mode):
    from rfx.core.yee import MU_0
    from rfx.measurement.waveguide_s import extract_waveguide_sparams

    cfg = _filled_port(mode, [15e9])
    h, dt, speed = cfg.dx, cfg.dt, C0_LOCAL / 1.5
    kt = 2 * np.sin(mode * np.pi / 34) / h
    cutoff = np.arcsin(kt * speed * dt / 2) / (np.pi * dt)
    upper = np.arcsin(np.hypot(kt * speed * dt / 2, speed * dt / h)) / (np.pi * dt)
    f = np.array([cutoff * 1.0000011, cutoff * 1.00001, 15e9,
                  np.nextafter(np.float32(upper), np.float32(0))], np.float32)
    w = 2 * np.sin(np.pi * f.astype(float) * dt) / dt
    q = np.sqrt((w / speed)**2 - kt**2)
    angle = np.arcsin(q * h / 2)
    t = jnp.asarray(np.exp(-2j * angle * .007 / h), jnp.complex64)
    current = jnp.asarray(-np.cos(angle) * q / (MU_0 * w), jnp.complex64)

    def read(bins):
        return extract_waveguide_sparams(
            cfg._replace(freqs=bins), v_ref_dft=jnp.ones_like(t), i_ref_dft=current,
            v_probe_dft=t, i_probe_dft=current * t)

    for call in (read, jax.jit(read), jax.checkpoint(read)):
        r, transmitted = call(jnp.asarray(f))
        np.testing.assert_allclose(r, 0., atol=1e-4)
        np.testing.assert_allclose(transmitted, t, atol=1e-4)


@pytest.mark.parametrize("rejected", [2e9, 66e9, 300e9])
def test_a_missing_wave_does_not_enter_the_derivative_of_another_bin(rejected):
    from rfx.measurement.waveguide_s import extract_waveguide_sparams

    cfg = _filled_port(1, [14e9, rejected, 15e9])

    def read(voltage):
        unit = jnp.ones(3, jnp.complex64)
        r, _ = extract_waveguide_sparams(cfg, v_ref_dft=voltage * unit, i_ref_dft=-.003 * unit,
                                         v_probe_dft=unit, i_probe_dft=-.003 * unit)
        return r.real

    r = read(1.)
    assert np.isnan(r[1])
    expected = (1 - np.asarray(r)[[0, 2]]**2) / 2

    def valid(v):
        return read(v)[::2]

    for fn in (jax.jacfwd(valid), jax.jacrev(valid), jax.jit(jax.jacrev(jax.checkpoint(valid)))):
        np.testing.assert_allclose(fn(1.), expected, atol=1e-6)


@pytest.mark.parametrize("mode", [1, 2])
def test_snapshot_and_echo_use_the_read_band_of_the_cells_at_the_plane(mode):
    from rfx.measurement.record_end import echo_group_factor
    from rfx.measurement.waveguide_modal import overlap_modal_amplitude
    from rfx.measurement.waveguide_power import power_wave_defined
    from rfx.model.waveguide_planes import with_h_weights

    cfg = _filled_port(mode, [18e9])
    fc = np.arcsin(np.pi * cfg.dt * cfg.f_cutoff) / (np.pi * cfg.dt)
    cfg = with_h_weights(cfg._replace(ref_x=29, probe_x=27, freqs=jnp.array([fc*1.0000005, 18e9, 40e9], jnp.float32)),
                         np.r_[np.full(31, .002), np.full(19, .001)])
    np.testing.assert_array_equal(power_wave_defined(cfg), [False, True, False])
    with pytest.raises(ValueError, match="mesh propagation limit"):
        overlap_modal_amplitude(None, cfg, cfg.ref_x, cfg.dx, freq=40e9)
    assert echo_group_factor([cfg]) == echo_group_factor([cfg._replace(freqs=cfg.freqs[1:2])])
