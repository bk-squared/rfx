"""S of lumped and wire ports from the voltage over the gap and the port's own drive.

The references are a resistor network solved by hand, a lossless box (whatever
enters one port leaves through the ports) and the same element drawn one cell
beside the port.
"""
import jax
import jax.numpy as jnp
import numpy as np
import pytest

import rfx
from rfx.boundaries.spec import BoundarySpec
from rfx.measurement.port_waves import power_wave_matrix


def test_three_edge_port_of_a_resistor_network():
    """Three edges in series (1 S across each, plus 2 S of network) coupled by 1 S to a one-edge port."""
    x_drive = [2 / 3 + 2 / 7, 1 / 7]
    y_drive = [1 / 7, 4 / 7]
    scale = np.exp(.7j) * np.array([1., 3e-6])
    voltages = np.array([x_drive, y_drive])[:, :, None] * scale
    S = power_wave_matrix(voltages, np.ones((2, 1)) * scale, [1., 1.], np.ones(2))
    np.testing.assert_allclose(S, np.array([[19, 6], [6, 3]])[:, :, None] / 21 * np.ones(2), atol=1e-12)
    single = power_wave_matrix(jnp.asarray(voltages, jnp.complex64),
                               jnp.asarray(np.ones((2, 1)) * scale, jnp.complex64), [1., 1.], np.ones(2))
    np.testing.assert_allclose(single, S, atol=2e-6)


def test_a_bin_without_drive_is_not_a_number():
    S = power_wave_matrix(np.ones((1, 1, 2), complex), np.array([[0., 2.]]), [50.], np.ones(2))
    assert np.isnan(S[0, 0, 0]) and S[0, 0, 1] == 0


BINS = np.array([1e9, 3e9, 5e9])


def _plates(mesh, extent, z=(40., 160.)):
    """Two metal plates with magnetic side walls and a port at either end: nothing is lost inside."""
    h = 2e-3
    height = 2 * h if extent else h
    profiles = {} if mesh == "uniform" else dict(
        dx_profile=h * np.array([1., .9, 1.1, .8, 1.2, 1.]), dy_profile=np.full(5, h),
        dz_profile=np.full(round(height / h), h))
    sim = rfx.Simulation(freq_max=8e9, domain=(6 * h, 5 * h, height), dx=h, cpml_layers=0,
                         boundary=BoundarySpec(x="pmc", y="pmc", z="pec"), **profiles)
    for x, impedance in zip((h, 4 * h), z):
        sim.add_port((x, 2 * h, 0.), "ez", impedance=impedance, extent=height if extent else None,
                     waveform=rfx.GaussianPulse(f0=3e9, bandwidth=1.2))
    return sim


@pytest.mark.parametrize("mesh", ["uniform", "graded"])
@pytest.mark.parametrize("extent", [False, True], ids=["lumped", "wire"])
def test_unlike_ports_on_a_lossless_box(mesh, extent):
    """S is symmetric and unitary, and forward() reads the column run() reads."""
    result = _plates(mesh, extent).run(n_steps=6000, compute_s_params=True, s_param_freqs=BINS)
    S = np.asarray(result.s_params)
    print(np.abs(S).round(5), result.settling_db)
    np.testing.assert_allclose(S[1, 0], S[0, 1], atol=1e-4)
    for k in range(len(BINS)):
        np.testing.assert_allclose(S[:, :, k].conj().T @ S[:, :, k], np.eye(2), atol=5e-4)
    forward = _plates(mesh, extent)
    forward._ports[1] = forward._ports[1].__class__(
        **{**vars(forward._ports[1]), "excite": False})
    column = np.asarray(forward.forward(n_steps=6000, port_s11_freqs=BINS).s_params)[:, 0]
    np.testing.assert_allclose(column, S[:, 0], atol=1e-4)


def _node(place, axis="z"):
    """Two 50 ohm ports and one 50 ohm resistor between plates 0.12 mm wide: one circuit node at 3 GHz."""
    h = 2e-5
    gap = "xyz".index(axis)
    across = [k for k in range(3) if k != gap]
    cells = [1, 1, 1]
    cells[across[0]], cells[across[1]] = 6, 5

    def at(i, j):
        point = [0., 0., 0.]
        point[across[0]], point[across[1]] = i * h, j * h
        return tuple(point)

    sim = rfx.Simulation(domain=tuple(n * h for n in cells), dx=h, freq_max=60e9, cpml_layers=0,
                         boundary=BoundarySpec(**{k: "pec" if k == axis else "pmc" for k in "xyz"}))
    pulse = rfx.GaussianPulse(f0=30e9, bandwidth=1.5)
    for i in (2, 3):
        sim.add_port(at(i, 2), "e" + axis, impedance=50., waveform=pulse)
    sim.add_lumped_rlc(at(*place), "e" + axis, R=50., topology="parallel")
    return np.asarray(sim.run(n_steps=4000, compute_s_params=True, s_param_freqs=np.array([2e9, 3e9])).s_params)


def test_a_resistor_on_a_port_edge_reads_as_one_beside_it():
    """Three equal resistors at one node: |S11| = 1/3 and |S21| = 2/3 wherever the third one stands."""
    for place, axis in (((2, 3), "z"), ((2, 2), "z"), ((3, 2), "z"), ((2, 2), "x")):
        S = _node(place, axis)
        print(place, axis, np.abs(S).round(4).tolist())
        np.testing.assert_allclose(np.abs(S[0, 0]), 1 / 3, atol=.02)
        np.testing.assert_allclose(np.abs(S[1, 1]), 1 / 3, atol=.02)
        np.testing.assert_allclose(np.abs(S[1, 0]), 2 / 3, atol=.02)
        np.testing.assert_allclose(S[1, 0], S[0, 1], atol=1e-3)


def _dipole(turned):
    h, length = 1e-3, 30e-3
    ends = [7e-3, 10e-3, 14e-3, 23e-3]
    if turned:
        ends = [length - z for z in ends[::-1]]
    sim = rfx.Simulation(freq_max=9e9, domain=(14e-3, 14e-3, length), dx=h, boundary="cpml", cpml_layers=6)
    for a, b in (ends[:2], ends[2:]):
        sim.add(rfx.PolylineWire(((7e-3, 7e-3, a), (7e-3, 7e-3, b)), radius=0.), material="pec")
    sim.add_port((7e-3, 7e-3, ends[1]), "ez", extent=ends[2] - ends[1], impedance=50., radius=6e-5,
                 waveform=rfx.GaussianPulse(f0=7e9, bandwidth=.9))
    return np.asarray(sim.run(n_steps=2500, compute_s_params=True,
                              s_param_freqs=np.array([5e9, 7e9, 9e9])).s_params)[0, 0]


def test_a_four_cell_gap_reads_the_same_when_the_antenna_is_turned():
    np.testing.assert_allclose(_dipole(True), _dipole(False), atol=1e-4)


@pytest.mark.parametrize("order", [2, 4])
def test_a_lossless_one_port_reflects_everything_at_either_time_step(order):
    """stencil_order=4 steps at 0.857 of the grid's dt; the drive is the one that step applied."""
    sim = rfx.Simulation(freq_max=10e9, domain=(12e-3, 1e-3, 1e-3), dx=1e-3, stencil_order=order,
                         boundary=BoundarySpec(x="pec", y="periodic", z="pec"))
    sim.add_port((4e-3, 0., 0.), "ez", impedance=50., waveform=rfx.GaussianPulse(f0=4e9, bandwidth=1.2))
    S = np.asarray(sim.forward(n_steps=20000, port_s11_freqs=np.array([2e9, 4e9, 6e9])).s_params)[0, 0]
    np.testing.assert_allclose(np.abs(S), 1., atol=1e-3)


@pytest.mark.parametrize("order", [2, 4])
def test_s_of_a_lossy_one_port_uses_the_samples_the_step_applied(order):
    """The recorded voltage over the pulse, sampled here at the executed step, gives the same S11."""
    sim = rfx.Simulation(freq_max=10e9, domain=(12e-3, 1e-3, 1e-3), dx=1e-3, stencil_order=order,
                         boundary=BoundarySpec(x="pec", y="periodic", z="pec"))
    pulse = rfx.GaussianPulse(f0=4e9, bandwidth=1.2)
    sim.add_port((4e-3, 0., 0.), "ez", impedance=50., waveform=pulse)
    shape = sim._build_grid().shape
    loss = jnp.zeros(shape).at[8:].set(2.)
    freqs = np.array([2e9, 4e9, 6e9])
    result = sim.forward(n_steps=6000, port_s11_freqs=freqs, sigma_override=loss)
    S = np.asarray(result.s_params)[0, 0]
    spec, channels = result.lumped_port_sparams[0]
    dt = float(result.dt)
    drive = np.array([float(pulse(jnp.float32(n * dt))) for n in range(1200)])
    W = -np.exp(-2j * np.pi * freqs[:, None] * (np.arange(1200) + .5) * dt) @ drive * dt
    c = np.cos(np.pi * freqs * dt)
    np.testing.assert_allclose(S, 2 * c * np.asarray(channels[0]) / W - 1, atol=1e-4)
    assert .02 < np.min(1 - np.abs(S) ** 2) and np.max(np.abs(S)) < 1


def test_the_gradient_is_finite_where_the_port_current_underflows():
    """A bin 60 dB and more under the pulse's peak: S and its float32 gradient stay finite."""
    sim = rfx.Simulation(freq_max=180e9, domain=(2.1e-5,) * 3, dx=2.1e-6, boundary="pec")
    sim.add_port((1.05e-5, 1.05e-5, 1.05e-5), "ez", impedance=50.,
                 waveform=rfx.GaussianPulse(f0=90e9, bandwidth=.8))
    shape = sim._build_grid().shape

    def loss(scale):
        out = sim.forward(eps_override=jnp.ones(shape, jnp.float32) * scale, n_steps=200,
                          port_s11_freqs=jnp.array([180e9]))
        return jnp.sum(jnp.abs(out.s_params[0, 0]) ** 2)

    value, slope = jax.value_and_grad(loss)(jnp.float32(1.))
    assert np.isfinite(value) and np.isfinite(slope)


@pytest.mark.parametrize("mesh, amplitude, n_warmup", [
    ("graded", 2., 0), ("graded", 2., 700), ("uniform", 1e-10, 0), ("graded", 1e-10, 0)])
def test_s_does_not_change_with_the_drive_amplitude(mesh, amplitude, n_warmup):
    """The derivative stays zero when reverse mode skips the steps that hold the pulse."""
    def loss(amplitude):
        sim = _plates(mesh, False)
        for k, port in enumerate(sim._ports):
            sim._ports[k] = port.__class__(**{**vars(port), "excite": k == 0, "waveform": rfx.GaussianPulse(
                f0=3e9, bandwidth=1.2, amplitude=amplitude)})
        S = sim.forward(n_steps=2000, port_s11_freqs=BINS, n_warmup=n_warmup).s_params[:, 0]
        return jnp.sum(jnp.abs(S[0]) ** 2)

    value, slope = jax.value_and_grad(loss)(jnp.float32(amplitude))
    assert value > .1 and abs(slope * amplitude) < 2e-3 * value


def test_a_drive_that_float16_fields_cannot_hold_is_refused():
    """The fields stayed zero and S11 read -1, a perfect short."""
    def run(amplitude):
        sim = rfx.Simulation(freq_max=8e9, domain=(12e-3, 2e-3, 2e-3), dx=1e-3, boundary="pec", precision="mixed")
        sim.add_port((4e-3, 1e-3, 0.), "ez", impedance=50.,
                     waveform=rfx.GaussianPulse(f0=4e9, bandwidth=1.2, amplitude=amplitude))
        return sim.forward(n_steps=64, port_s11_freqs=np.array([4e9]))

    with pytest.raises(ValueError, match="rounds to zero in float16"):
        run(1e-12)
    assert np.isfinite(np.asarray(run(1.).s_params)).all()


def test_the_eager_reader_takes_a_waveform_written_with_math():
    import math
    from rfx.measurement.probes import extract_s_matrix
    from rfx.model.materials import MaterialArrays
    from rfx.sources.sources import LumpedPort

    def reading(waveform):
        grid = rfx.Grid(freq_max=10e9, domain=(5e-3,) * 3, dx=1e-3, cpml_layers=0)
        materials = MaterialArrays(*(jnp.full(grid.shape, v, jnp.float32) for v in (1., 0., 1.)))
        port = LumpedPort(position=(2e-3,) * 3, component="ez", impedance=50., excitation=waveform)
        return np.asarray(extract_s_matrix(grid, materials, [port], jnp.array([4e9]), n_steps=20))

    np.testing.assert_allclose(reading(lambda t: math.cos(2 * math.pi * 4e9 * float(t))),
                               reading(lambda t: jnp.cos(2 * jnp.pi * 4e9 * t)), atol=1e-4)


def test_half_period_impulses_cancel_at_a_traced_frequency():
    """The same two impulses are a quarter period apart at the usable bin."""
    from rfx.grid import C0

    dt = 2.**-39
    h = dt * C0 * np.sqrt(3) / .99
    sim = rfx.Simulation(domain=(10*h, 8*h, 6*h), dx=h, freq_max=16e9, boundary="pec")
    sim.add_port((4*h, 4*h, 2*h), "ez", impedance=50.,
                 waveform=lambda t: jnp.where((t == 0) | (t == 64*dt), 1., 0.))

    def read(freqs):
        return sim.forward(n_steps=96, port_s11_freqs=freqs, skip_preflight=True).s_params[0, 0]

    for wide in (False, True):
        with jax.enable_x64(wide):
            bins = jnp.array([2.**31, 2.**32])
            for evaluate in (read, jax.jit(read)):
                s = evaluate(bins)
                np.testing.assert_allclose(s[0], .999294 - .02949j, atol=2e-6)
                assert np.isnan(s[1])


def test_drive_rounding_scales_with_the_samples():
    from rfx.measurement.port_waves import source_spectrum

    dt = 2.**-39
    bins = jnp.array([2.**31, 2.**32])

    def read(samples, freqs):
        drive = source_spectrum(samples, freqs, dt, jnp.complex64)
        return power_wave_matrix(jnp.ones((1, 1, 2)) * dt, drive[None], [50.], jnp.ones(2))[0, 0]

    compiled = jax.jit(read)
    for strength in (1e-12, 1., 1e12):
        for delta in (2.**-23, 2.**-14):
            samples = jnp.zeros(96, jnp.float32).at[0].set(strength).at[64].set(strength * (1 + delta))
            for evaluate in (read, compiled):
                s = evaluate(samples, bins)
                assert np.isfinite(s[0])
                assert bool(jnp.isnan(s[1])) == (delta == 2.**-23)


def test_each_soft_source_must_survive_float16():
    for entry in ("run", "forward"):
        sim = rfx.Simulation(domain=(.016, .008, .006), dx=.001, freq_max=8e9,
                             boundary="pec", precision="mixed")
        sim.add_source((.004, .004, .002), "ez", waveform=lambda t: 1e-10 + 0*t, amplitude_kind="field")
        sim.add_source((.012, .004, .002), "ez", waveform=lambda t: 1. + 0*t, amplitude_kind="field")
        with pytest.raises(ValueError, match="rounds to zero in float16"):
            getattr(sim, entry)(n_steps=4, skip_preflight=True)


def test_waveguide_drive_must_survive_float16():
    """A lost magnetic half alone would send the wave both ways, the one behind the port 1.2 times as strong."""
    for amplitude, part in ((1e-12, "waveguide port 'src'"), (1.3e-7, "waveguide port 'src' .magnetic field.")):
        sim = rfx.Simulation(freq_max=25e9, domain=(.022, .016, .008), dx=.001, precision="mixed",
                             boundary=dict(x="cpml", y="pec", z="pec"), cpml_layers=5)
        sim.add_waveguide_port(.005, name="src", f0=20e9, freqs=np.array([20e9]), amplitude=amplitude, probe_offset=8)
        sim.add_probe((.009, .008, .004), "ez")
        for entry in (sim.run, sim.forward):
            with pytest.raises(ValueError, match=f"{part}.*rounds to zero in float16"):
                entry(n_steps=220, skip_preflight=True)


@pytest.mark.parametrize("tables", [True, False])
def test_the_waveguide_drive_check_reads_the_steps_that_run(tables):
    from rfx.stepping.waveguide_source import guard_waveguide_drive

    sim = rfx.Simulation(freq_max=25e9, domain=(.022, .016, .008), dx=.001,
                         boundary=dict(x="cpml", y="pec", z="pec"), cpml_layers=5)
    sim.add_waveguide_port(.005, name="src", f0=20e9, freqs=np.array([20e9]), amplitude=2e-5, probe_offset=8)
    result = sim.run(n_steps=300, skip_preflight=True)
    cfg, grid = result.waveguide_ports["src"], result.grid
    if not tables:
        cfg = cfg._replace(e_inc_table=cfg.e_inc_table[:1], h_inc_table=cfg.h_inc_table[:1])
    guard_waveguide_drive(cfg, grid.dt, grid.dx, grid.dx, 300)
    with pytest.raises(ValueError, match="rounds to zero in float16"):
        guard_waveguide_drive(cfg, grid.dt, grid.dx, grid.dx, 8)
