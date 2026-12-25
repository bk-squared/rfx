"""A normalized result does not depend on the strength of the drive or on the number type of its input.

The drives are powers of two, about 1e-12 and 1e6 of the declared one. They scale
every field of a linear run without rounding, so only a reader can make a difference.
"""

from types import SimpleNamespace

import jax
import jax.numpy as jnp
import numpy as np
import pytest

import rfx
from rfx.boundaries.spec import Boundary, BoundarySpec
from rfx.core.scale import Scaled, over_power_of_two, wave_ratio
from rfx.deembed import deembed_series_impedance, deembed_thru
from tests._scene_changes import assert_same, run_pair, scale_drive

DRIVES = [pytest.param(scale_drive(2.**e), id=f"2^{e}") for e in (-40, 20)]
_RNG = np.random.default_rng(5)
_WAVES = _RNG.normal(size=(2, 400)) + 1j * _RNG.normal(size=(2, 400))


@pytest.mark.parametrize("kind", [np.complex64, np.complex128])
def test_a_quotient_in_range_keeps_its_bits(kind):
    above, below = _WAVES.astype(kind)
    np.testing.assert_array_equal(wave_ratio(above, below, xp=np), above / below)
    if kind is np.complex64:
        np.testing.assert_array_equal(wave_ratio(above, below), jnp.asarray(above) / jnp.asarray(below))


@pytest.mark.parametrize("exponent", [-100, -60, 0, 60, 120])
def test_quotient_and_its_derivatives_at_every_strength(exponent):
    """At 2^-100 every part of the fields still has all its digits; from about 2^-120 the input itself loses some."""
    above, below = _WAVES.astype(np.complex64)
    strength = np.float32(2.**exponent)

    def power(t):
        return jnp.sum(jnp.abs(wave_ratio(strength * above, strength * (below + t * above))) ** 2)

    exact = _WAVES[0] / _WAVES[1]
    slope = np.sum(-2 * np.abs(exact) ** 2 * exact.real)
    for wrap in (lambda f: f, jax.jit):
        assert float(wrap(power)(0.)) == pytest.approx(np.sum(np.abs(exact) ** 2), rel=1e-5)
        assert float(wrap(jax.grad(power))(0.)) == pytest.approx(slope, rel=1e-4)
        assert float(wrap(jax.jacfwd(power))(0.)) == pytest.approx(slope, rel=1e-4)


def test_an_absent_wave_stays_out_of_the_other_bins():
    below = jnp.asarray([2., 0., jnp.nan, 4.], jnp.complex64)

    def read(t, missing=0.):
        return wave_ratio(t * jnp.ones(4, jnp.complex64), below, missing=missing)

    np.testing.assert_array_equal(read(1.), [.5, 0., complex(np.nan, np.nan), .25])
    assert np.isnan(np.asarray(read(1., np.nan))[1])
    slope = jax.jacfwd(lambda t: read(t).real)(1.)
    np.testing.assert_array_equal(slope[jnp.asarray([0, 1, 3])], [.5, 0., .25])
    assert float(jax.grad(lambda t: read(t).real[0])(1.)) == .5


def test_an_undefined_numerator_stays_undefined():
    assert np.isnan(float(wave_ratio(jnp.nan, 0., missing=0.)))
    assert np.isnan(float(wave_ratio(1., 0.)))
    assert float(wave_ratio(1., 0., missing=0.)) == 0


def test_scaled_fields_return_to_themselves():
    fields = (_WAVES * 1e-30).astype(np.complex64)
    (scaled,), exponent = over_power_of_two(fields, axis=1)
    scaled = np.asarray(scaled)
    np.testing.assert_array_equal(scaled * np.ldexp(np.float32(1), np.asarray(exponent)), fields)
    peak = np.maximum(abs(scaled.real), abs(scaled.imag)).max(axis=1)
    assert np.all((peak >= .5) & (peak < 1))


def _two_ports(wire):
    h = 1e-3
    sim = rfx.Simulation(domain=(.016, .012, .012), dx=h, freq_max=14e9, boundary="pec")
    for x, driven in ((.005, True), (.011, False)):
        sim.add_port((x, .006, .005), "ez", impedance=50., excite=driven, **(dict(extent=2 * h) if wire else {}),
                     waveform=rfx.GaussianPulse(f0=9e9, bandwidth=.5))
    return sim


def _scattering_and_slope(sim):
    shape = sim._build_grid().shape

    def objective(eps):
        result = sim.forward(n_steps=400, port_s11_freqs=jnp.linspace(8e9, 10e9, 5), skip_preflight=True,
                             eps_override=jnp.full(shape, eps))
        s = result.s_params[:, 0]
        return jnp.sum(jnp.abs(s[0]) ** 2 + 3 * jnp.abs(s[1]) ** 2), s

    (_, s), slope = jax.value_and_grad(objective, has_aux=True)(2.)
    return {"s": s, "slope": slope}


@pytest.mark.parametrize("wire", [False, True])
@pytest.mark.parametrize("drive", DRIVES)
def test_port_scattering_and_its_gradient(drive, wire):
    pair = run_pair(_two_ports(wire), drive, run=_scattering_and_slope)
    assert np.abs(pair.first.result["s"][1]).max() > 1e-3
    assert assert_same(pair)["s"] <= 1e-6


@pytest.mark.parametrize("graded, normalize", [(False, False), (False, True), (False, "flux"),
                                               (True, True), (True, "flux")])
@pytest.mark.parametrize("drive", DRIVES)
def test_waveguide_scattering(drive, graded, normalize):
    sim = rfx.Simulation(domain=(.060, .022, .010), dx=.002, freq_max=12e9, cpml_layers=8,
                         boundary=BoundarySpec(x="cpml", y="pec", z="pec"),
                         **(dict(dz_profile=np.full(5, .002)) if graded else {}))
    sim.add_material("block", eps_r=2.)
    sim.add(rfx.Box((.026, 0., 0.), (.034, .022, .010)), material="block")
    for x, direction, name in ((.010, "+x", "left"), (.050, "-x", "right")):
        sim.add_waveguide_port(x, direction=direction, name=name, freqs=np.linspace(9e9, 11e9, 3), f0=10e9)
    pair = run_pair(sim, drive, run=lambda s: np.asarray(
        s.compute_waveguide_s_matrix(n_steps=500, normalize=normalize).s_params))
    assert np.abs(pair.first.result[1, 0]).min() > .1
    assert_same(pair, summed=1e-5)


def test_a_modal_power_keeps_its_digits():
    from rfx.measurement.waveguide_s import _modal_net_power

    t = np.arange(400) * 3e-12
    tone = np.cos(2 * np.pi * 6e9 * t).astype(np.float32)

    def power(strength):
        record = jnp.asarray(tone * strength)
        value, exponent = _modal_net_power(SimpleNamespace(
            v_ref_t=record, i_ref_t=record, freqs=jnp.asarray([6e9]), dt=3e-12, n_steps_recorded=400))
        return np.ldexp(np.asarray(value, float), np.asarray(exponent))

    np.testing.assert_allclose(power(np.float32(2.**-60)) * 2.**120, power(np.float32(1.)), rtol=1e-6)


def _far_field_quantities(sim):
    theta, phi = np.linspace(0, np.pi, 19), np.arange(12) * np.pi / 6
    run = sim.run(n_steps=300, compute_s_params=False)
    far = rfx.compute_far_field_jax(run.ntff_data, run.ntff_box, run.grid, theta, phi)
    plain = far._replace(E_theta=np.asarray(far.E_theta), E_phi=np.asarray(far.E_phi))

    def level(t):
        tilt = 1 + t * jnp.cos(jnp.asarray(theta, jnp.float32))[None, :, None]
        return rfx.directivity(far._replace(E_theta=far.E_theta * tilt, E_phi=far.E_phi * tilt))

    minor_over_major = 10 ** (-np.asarray(rfx.axial_ratio_dB(plain)) / 20)
    return {"directivity": jax.jit(level)(0.), "reverse slope": jax.jacrev(level)(.1),
            "forward slope": jax.jacfwd(level)(.1), "gain": rfx.antenna_gain(plain),
            "minor over major axis": minor_over_major,
            "sense of a wave that is not linear": np.where(minor_over_major > .01, rfx.polarization_sense(plain), 0.)}


@pytest.mark.parametrize("drive", DRIVES)
def test_far_field_quantities(drive):
    """Two crossed pulses a quarter period of 8 GHz apart radiate a circular wave along z."""
    sim = rfx.Simulation(domain=(.036,) * 3, dx=.002, freq_max=9e9, boundary="cpml", cpml_layers=6)
    for component, cutoff in (("ex", 5.), ("ey", 5. + np.pi / 8)):
        sim.add_source((.018,) * 3, component, amplitude_kind="field",
                       waveform=rfx.GaussianPulse(f0=8e9, bandwidth=.5, cutoff=cutoff))
    sim.add_ntff_box((.006,) * 3, (.030,) * 3, freqs=np.array([7e9, 8e9]))
    pair = run_pair(sim, drive, run=_far_field_quantities)
    assert np.abs(pair.first.result["reverse slope"]).min() > .01
    assert pair.first.result["minor over major axis"][1, 0, 0] > .7
    assert_same(pair)


def test_a_reference_probe_divides_at_every_strength():
    from rfx.differentiable_material_fit import _normalize_probe_spectra

    probes = _WAVES[:, :5].astype(np.complex64)
    for normalization in ("per_probe_max", "reference_probe"):
        read = [np.asarray(_normalize_probe_spectra(jnp.asarray(probes * np.float32(2.**e)), 2, (2, 2, 5),
                                                    normalization=normalization, reference_probe=1))
                for e in (-110, 0, 100)]
        np.testing.assert_array_equal(read[0], read[1])
        np.testing.assert_array_equal(read[2], read[1])


def test_integer_tables_are_read_as_numbers():
    for kind in (np.int8, np.int16, np.uint8):
        report = rfx.network_quality_metrics(np.full((2, 2, 1), 8, kind))
        assert report["max_singular_value"] == pytest.approx(16.) and not report["is_passive"]
    s = jnp.zeros((1, 1), jnp.complex64)
    for kind in (jnp.uint8, jnp.int16, jnp.float16, jnp.float32):
        z = jnp.asarray([120], kind), jnp.asarray([150], kind)
        for refer in (rfx.renormalize_power_waves, jax.jit(rfx.renormalize_power_waves)):
            assert complex(refer(s, *z)[0, 0]) == pytest.approx(-1 / 9, rel=1e-6)


@pytest.mark.parametrize("s", [[[0, 1], [0, 0]], [[0, 0], [1, 0]], [[-1, 0], [0, -1]], [[.2, .1j], [0, .3]]])
def test_a_device_without_transmission_is_deembedded(s):
    s = np.array(s, complex)[:, :, None]
    turn = np.exp(-.3j)
    thru = np.array([[0, turn], [turn, 0]])[:, :, None]
    np.testing.assert_allclose(deembed_thru(s * turn, thru), s, atol=1e-14)
    np.testing.assert_allclose(deembed_series_impedance(s, np.array([1e9]), np.zeros((2, 1))), s, atol=1e-14)


def test_the_sweep_returns_the_frequencies_it_integrated():
    from rfx.ntff_sweep import ntff_sweep

    requested = 7e9 + np.array([-200., 200., 1e6])
    sim = rfx.Simulation(domain=(.036,) * 3, dx=.002, freq_max=8e9, boundary="cpml", cpml_layers=6)
    sim.add_source((.018,) * 3, "ez")
    sim.add_ntff_box((.006,) * 3, (.030,) * 3, freqs=requested)
    data, hz = ntff_sweep(sim, requested, batch_size=2, run_kwargs={"n_steps": 60})
    np.testing.assert_array_equal(hz, requested.astype(np.float32).astype(np.float64))
    np.testing.assert_array_equal(np.asarray(data.x_lo)[0], np.asarray(data.x_lo)[1])


def _plane(electric, magnetic):
    """A flux plane of one cell of 1 m2 whose field pair is (E1, H2)."""
    none = jnp.zeros((1, 1, 1), jnp.complex64)
    cell = jnp.ones((1, 1, 1), jnp.complex64)
    return SimpleNamespace(e1_dft=electric * cell, e2_dft=none, h1_dft=none, h2_dft=magnetic * cell,
                           dA=jnp.ones((1, 1), jnp.float32), dA2=None)


@pytest.mark.parametrize("exponent", [-70, -20, 0, 20, 70])
def test_a_waveguide_magnitude_keeps_its_range(exponent):
    """Power t^2 over power 1 is far out of single precision; its root is t."""
    from rfx.measurement.flux_weights import scaled_flux

    def magnitude(t):
        return scaled_flux(_plane(t, t)).root_over(scaled_flux(_plane(1., 1.)))[0]

    t = jnp.float32(2.**exponent)
    assert float(magnitude(t)) == pytest.approx(2.**exponent, rel=1e-6)
    assert float(jax.grad(magnitude)(t)) == pytest.approx(1., rel=1e-5)
    assert float(jax.jacfwd(magnitude)(t)) == pytest.approx(1., rel=1e-5)


def test_a_difference_of_scaled_powers_keeps_the_larger():
    large, small = Scaled(jnp.float32(.75), jnp.int32(200)), Scaled(jnp.float32(.5), jnp.int32(-200))
    assert float(small.minus(large).root_over(large)) == 1
    assert float(large.minus(small).root_over(large)) == 1
    third = Scaled(jnp.float32(.75), jnp.int32(198))
    assert float(large.minus(third).root_over(large)) == pytest.approx(.75 ** .5, rel=1e-6)


@pytest.mark.parametrize("exponent", [-550, 0, 550])
def test_a_multimode_magnitude_in_double_precision(exponent):
    from rfx.measurement.waveguide_s import _modal_net_power

    def power(strength):
        record = np.full(16, strength)
        return _modal_net_power(SimpleNamespace(v_ref_t=record, i_ref_t=record, freqs=np.array([6e9]), dt=3e-12,
                                                n_steps_recorded=16))

    with jax.enable_x64(True):
        one, half = power(2.**exponent), power(2.**(exponent - 1))
        assert float(one.root_over(one, xp=np)[0]) == pytest.approx(1., rel=1e-12)
        assert float(half.root_over(one, xp=np)[0]) == pytest.approx(.5, rel=1e-12)
        assert float(one.minus(half, xp=np).root_over(one, xp=np)[0]) == pytest.approx(.75 ** .5, rel=1e-12)


@pytest.mark.parametrize("drive", DRIVES)
def test_mixed_port_scattering(drive):
    """A microstrip port drives a lumped one; the magnitude between them comes from power fluxes."""
    h = 5e-4
    sim = rfx.Simulation(domain=(.012, .006, .004), dx=h, freq_max=10e9, cpml_layers=6,
                         boundary=BoundarySpec(x="cpml", y="cpml", z=Boundary(lo="pec", hi="cpml")))
    sim.add_material("board", eps_r=2.2)
    sim.add(rfx.Box((0., 0., 0.), (.012, .006, 2 * h)), material="board")
    sim.add(rfx.Box((.002, .002, 2 * h), (.012, .004, 2 * h)), material="pec")
    sim.add_port((.002, .003, 0.), "ez", impedance=50., extent=2 * h)
    sim.add_msl_port((.0095, .003, 0.), width=.002, height=2 * h, direction="-x", impedance=50.)
    pair = run_pair(sim, drive, run=lambda s: np.asarray(s.compute_mixed_s_matrix(
        freqs=np.linspace(4e9, 8e9, 3), n_steps=600, skip_preflight=True).S)[:, 1])
    assert np.abs(pair.first.result[0]).min() > .5
    assert_same(pair)


def _lobes(field, xp=jnp):
    from rfx.measurement.farfield import ArrayLobes

    return ArrayLobes(E_theta=field, E_phi=xp.zeros((1, 2), np.complex64), direction=np.zeros((1, 2, 3)),
                      solid_angle=np.ones((1, 2), np.float32))


@pytest.mark.parametrize("strength", [1., 2.**-70, 2.**60, 2.**70])
def test_directivity_of_a_periodic_array(strength):
    """Two lobes of 1 sr with fields t and 1/2: D = 4 pi t^2 / (t^2 + 1/4)."""
    fixed = np.zeros((1, 1, 1), np.complex64)
    plain = rfx.FarFieldResult(E_theta=fixed, E_phi=fixed, theta=np.zeros(1), phi=np.zeros(1), freqs=np.ones(1),
                               array_lobes=None)

    def level(t):
        field = strength * jnp.stack([t, jnp.float32(.5)])[None].astype(jnp.complex64)
        return rfx.directivity(plain._replace(array_lobes=_lobes(field)))[0]

    value, slope = jax.jit(jax.value_and_grad(level))(1.)
    assert float(value) == pytest.approx(10 * np.log10(4 * np.pi / 1.25), abs=1e-4)
    assert float(slope) == pytest.approx(10 / np.log(10) * 2 * (1 - 1 / 1.25), rel=1e-5)


@pytest.mark.parametrize("strength", [1., 2.**-106])
def test_the_fitted_microstrip_impedance(strength):
    from rfx.probes.msl_wave_decomp import extract_msl_nprobe

    x = np.arange(6) * 1e-3
    v = strength * (np.exp(-300j * x) + .25 * np.exp(300j * x))
    fit = extract_msl_nprobe(v.astype(np.complex64), x, np.array([.75 * strength / 50], np.complex64), beta0=300.)
    assert complex(fit["z0"][0]).real == pytest.approx(50., rel=2e-4)
    assert complex(fit["s11"][0]).real == pytest.approx(.25, rel=2e-4)


def test_an_empty_bin_leaves_the_solved_bins_alone():
    """A through line whose far ends reflect a quarter; nothing was launched in the second bin."""
    from rfx.measurement.sparam_assembly import msl_solve_s_from_waves

    a = np.array([[1, .25], [.25, 1]])
    b = np.array([[0, 1], [1, 0]]) @ a

    def solve(t):
        waves = [[[jnp.asarray([t * m[port, drive], 0.], jnp.complex64) for port in (0, 1)] for drive in (0, 1)]
                 for m in (a, b)]
        return msl_solve_s_from_waves(*waves)

    s, cond = solve(1.)
    np.testing.assert_allclose(s[..., 0], [[0, 1], [1, 0]], atol=1e-6)
    assert np.isnan(np.asarray(s[..., 1])).all() and cond[1] >= 1e300 and cond[0] == pytest.approx(5 / 3, rel=1e-5)
    np.testing.assert_allclose(jax.jit(lambda t: solve(t)[0])(1.)[..., 0], s[..., 0], atol=1e-6)
    slope = jax.grad(lambda t: solve(t)[0][1, 0, 0].real)(1.)
    assert abs(float(slope)) < 1e-6


@pytest.mark.parametrize("exponent", [-100, 0, 100, 124, 126, 127])
def test_a_driven_port_at_every_normal_strength(exponent):
    """V = tA, I = A, Z0 = 1: S = (t - 1) / (t + 1), dS/dt = 2 / (t + 1)^2."""
    from rfx.probes.probes import driven_port_reflection

    size = jnp.float32(2.**exponent)

    def read(t):
        return driven_port_reflection(t * size, size, 1.)

    assert float(read(jnp.float32(1.))) == 0
    assert float(read(jnp.float32(.75))) == pytest.approx(-1 / 7, rel=1e-6)
    assert float(jax.jacfwd(read)(jnp.float32(.75))) == pytest.approx(32 / 49, rel=1e-5)
    if exponent <= 120:
        assert float(jax.grad(read)(jnp.float32(.75))) == pytest.approx(32 / 49, rel=1e-5)


@pytest.mark.parametrize("size", [1., 1e-24])
@pytest.mark.parametrize("reader", ["passive", "legacy"])
def test_the_other_port_readers_with_weak_records(size, reader):
    """V = -2A, I = tA, Z0 = 1: S = (2 - t) / (2 + t), dS/dt = -4 / (2 + t)^2."""
    from rfx.probes.probes import decompose_lumped_s_matrix, extract_lumped_s11

    size = jnp.complex64(size)

    def read(t):
        if reader == "passive":
            return extract_lumped_s11(-2 * size[None], t * size[None], 1.)[0].real
        return decompose_lumped_s_matrix(-2 * size[None, None, None], t * size[None, None, None], jnp.ones(1))[0, 0, 0].real

    assert float(read(1.)) == pytest.approx(1 / 3, rel=1e-6)
    assert float(jax.grad(read)(1.)) == pytest.approx(-4 / 9, rel=1e-5)
    assert float(jax.jacfwd(read)(1.)) == pytest.approx(-4 / 9, rel=1e-5)


def test_a_port_without_a_wave_has_no_reflection():
    from rfx.probes.probes import decompose_lumped_s_matrix, driven_port_reflection, extract_lumped_s11

    none = jnp.zeros(1, jnp.complex64)
    assert np.isnan(np.asarray(driven_port_reflection(none, none, 50.))).all()
    assert np.isnan(np.asarray(extract_lumped_s11(none, none))).all()
    v = jnp.asarray([[0, 2], [2, 0]], jnp.complex64)[..., None]
    old = np.asarray(decompose_lumped_s_matrix(v, jnp.zeros_like(v), jnp.ones(2)))[..., 0]
    np.testing.assert_array_equal(abs(old[[0, 1], [1, 0]]), 1.)
