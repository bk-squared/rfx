"""``add_tfsf_source(amplitude=A)`` launches a wave whose E is ``A``, in every engine (#3854)."""

import numpy as np
import pytest

from rfx import CustomWaveform, Simulation
from rfx.errors import RfxRefusal

C0 = 299792458.0
F0 = 8e9
AMPLITUDE = 1.7
SIDES = dict(x="cpml", y="periodic", z="periodic")


def _launched(sim, components, periods, pulse=None, **options):
    """|E| over ``AMPLITUDE`` at F0: a sine fitted to the steady end, or record over declared pulse."""
    for component in components:
        sim.add_probe(tuple(0.5 * d for d in sim._domain), component)
    dt = float(sim.freeze_mesh().dt)
    run = sim.run(n_steps=int(periods / F0 / dt), compute_s_params=False, **options)
    record = np.asarray(run.time_series)
    t = np.arange(len(record)) * float(run.dt)
    if pulse is not None:
        turn = np.exp(2j * np.pi * F0 * t)
        fields = (turn @ record) / (turn @ pulse(t))
    else:
        end = t > t[-1] - 5 / F0
        basis = np.stack([np.sin(2 * np.pi * F0 * t[end]), np.cos(2 * np.pi * F0 * t[end])], axis=1)
        fields = np.hypot(*np.linalg.lstsq(basis, record[end], rcond=None)[0])
    return float(np.sqrt(np.sum(np.abs(fields) ** 2))) / AMPLITUDE


def _pulse(bandwidth):
    tau = 1.0 / (F0 * bandwidth * np.pi)
    return lambda t: np.exp(-((t - 5 * tau) / tau) ** 2) * np.cos(2 * np.pi * F0 * (t - 5 * tau))


def _slab(**mesh):
    options = dict(freq_max=16e9, domain=(.036, .004, .004), dx=1e-3, cpml_layers=12, boundary=SIDES)
    options.update(mesh)
    return Simulation(**options)


MESHES = {
    "cubic": {},
    "half cells across the beam": dict(domain=(.036, .002, .004), dx_profile=np.full(36, 1e-3),
                                       dy_profile=np.full(4, .5e-3), dz_profile=np.full(4, 1e-3)),
    "cells graded along the beam": dict(
        domain=(.03, .004, .004), dy_profile=np.full(4, 1e-3), dz_profile=np.full(4, 1e-3),
        dx_profile=1e-3 * np.concatenate([np.ones(10), np.linspace(.96, .64, 5), np.linspace(.64, .96, 5), np.ones(12)])),
    "half time step": None,
}


@pytest.mark.parametrize("source,frequency,reason", [
    (dict(waveform="continuous_wave"), 110e9, "carries no travelling plane wave"),
    (dict(waveform="modulated_gaussian", direction="-x"), 560e9, "Nyquist"),
    (dict(waveform="continuous_wave", closed_box=True), 110e9, "carries no travelling plane wave"),
    (dict(waveform="modulated_gaussian", closed_box=True, theta_deg=45., polarization="p"),
     180e9, "carries no travelling plane wave"),
    (dict(waveform="modulated_gaussian", method="methodB", angle_deg=45.),
     180e9, "carries no travelling plane wave"),
])
def test_no_launch_beyond_the_travelling_band(source, frequency, reason):
    sim = _slab(domain=(.016,) * 3, boundary="cpml", cpml_layers=5, freq_max=frequency)
    sim.add_tfsf_source(f0=frequency, margin=3, **source)
    assert any(reason in str(issue) and issue.severity == "error" for issue in sim.preflight())
    for solve in (sim.run, sim.forward):
        with pytest.raises(RfxRefusal, match=reason):
            solve(n_steps=4, skip_preflight=True)


@pytest.mark.parametrize("direction", ["+x", "-x"])
def test_the_carrier_has_to_cross_the_coarsest_part_of_the_line(direction):
    cells = .001 * np.r_[np.ones(8), 1.3, 1.6, 1.6, 1.3, np.ones(8)]
    sim = _slab(domain=(float(cells.sum()), .004, .004), dx_profile=cells, freq_max=80e9)
    sim.add_tfsf_source(f0=80e9, margin=3, waveform="continuous_wave", direction=direction)
    with pytest.raises(RfxRefusal, match="carries no travelling plane wave"):
        sim.run(n_steps=4, skip_preflight=True)


@pytest.mark.parametrize("angle", [-45., 45.])
def test_diagonal_carrier_can_travel_above_the_axial_limit(angle):
    """Along a diagonal, the two equal spatial sine terms give a line pitch of h / sqrt(2)."""
    from rfx.sources.tfsf import init_tfsf

    h = .001
    dt = .99 * h / (C0 * np.sqrt(3))
    cfg, _ = init_tfsf(41, h, dt, ny=41, nz=4, cpml_layers=5, tfsf_margin=4, f0=140e9,
                       angle_deg=angle, method="methodB", waveform="modulated_gaussian", dtype="float32")
    assert cfg.d_aux == pytest.approx(h / np.sqrt(2), rel=1e-9)


@pytest.mark.parametrize("mesh", list(MESHES))
@pytest.mark.parametrize("polarization,direction", [("ez", "+x"), ("ey", "-x")])
def test_normal_wave(mesh, polarization, direction):
    declared, options = MESHES[mesh], {}
    if declared is None:
        declared, options = dict(dt=0.5 * float(_slab().freeze_mesh().dt)), dict(conformal_pec="cut_cell_floor")
    sim = _slab(**declared)
    sim.add_tfsf_source(f0=F0, amplitude=AMPLITUDE, margin=4, polarization=polarization,
                        direction=direction, waveform="continuous_wave")
    assert abs(_launched(sim, [polarization], 20, **options) - 1) < 5e-3


def test_a_custom_waveform_is_the_launched_field():
    import jax.numpy as jnp
    sim = _slab()
    wave = CustomWaveform(lambda t: jnp.sin(2 * jnp.pi * F0 * t) * jnp.minimum(t * F0 / 8, 1.0))
    sim.add_tfsf_source(f0=F0, amplitude=AMPLITUDE, margin=4, waveform=wave)
    assert abs(_launched(sim, ["ez"], 20) - 1) < 5e-3


@pytest.mark.parametrize("direction", [{}, dict(theta_deg=45., phi_deg=0., polarization="p"),
                                       dict(theta_deg=30., phi_deg=20., polarization="s",
                                            direction_tol_deg=1., max_component=16)])
def test_closed_box(direction):
    sim = Simulation(freq_max=16e9, domain=(.016,) * 3, dx=1e-3, cpml_layers=6, boundary="cpml")
    sim.add_tfsf_source(f0=F0, amplitude=AMPLITUDE, margin=4, closed_box=True,
                        waveform="continuous_wave", **direction)
    assert abs(_launched(sim, ["ex", "ey", "ez"], 24) - 1) < 5e-3


def test_method_b():
    sim = Simulation(freq_max=16e9, domain=(.024, .024, .003), dx=1e-3, cpml_layers=8, boundary="cpml")
    sim.add_tfsf_source(f0=F0, amplitude=AMPLITUDE, margin=4, angle_deg=45., method="methodB",
                        waveform="modulated_gaussian")
    assert abs(_launched(sim, ["ez"], 12, _pulse(.5)) - 1) < 5e-3


@pytest.mark.parametrize("polarization,components", [("ez", ["ez"]), ("ey", ["ey"]), ("p", ["ex", "ey"])])
def test_bloch_wave_at_an_angle(polarization, components):
    sim = _slab(cpml_layers=16)
    sim.add_tfsf_source(f0=F0, bandwidth=.05, amplitude=AMPLITUDE, margin=4, angle_deg=60.,
                        polarization=polarization)
    assert abs(_launched(sim, components, 82, _pulse(.05)) - 1) < 5e-3


@pytest.mark.parametrize("polarization", ["ez", "p"])
def test_the_angle_override_keeps_the_amplitude(polarization):
    def scene(angle):
        sim = _slab()
        sim.add_tfsf_source(f0=F0, bandwidth=.2, amplitude=AMPLITUDE, margin=4, angle_deg=angle,
                            polarization=polarization)
        sim.add_probe((.018, .002, .002), "ez" if polarization == "ez" else "ey")
        return sim
    moved = np.asarray(scene(20.).forward(n_steps=900, tfsf_angle_override=60., skip_preflight=True).time_series)
    declared = np.asarray(scene(60.).forward(n_steps=900, skip_preflight=True).time_series)
    np.testing.assert_allclose(moved, declared, rtol=0, atol=1e-5 * np.abs(declared).max())
