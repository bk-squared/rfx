"""Thin-wire observables against independent field and geometry checks."""
import warnings

import jax
import jax.numpy as jnp
import numpy as np
import pytest

from rfx import Box, GaussianPulse, PolylineWire, Simulation, compute_far_field, current_moment_far_field
from rfx.boundaries.spec import BoundarySpec
from rfx.core.yee import EPS_0, MU_0
from rfx.measurement._radiated_power import integrate_radiated_power
from rfx.measurement.decay import yee_volumes
from rfx.model.materials import with_components
from tests.admission import solve


def _cavity(radius, **options):
    sim = Simulation(40e9, (.010,) * 3, dx=.001, **options)
    sim.add(PolylineWire(((.005, .005, .002), (.005, .005, .008)), radius), material="pec")
    return sim


@pytest.mark.parametrize("radius", [5e-6, 50e-6, 198.5e-6])
@pytest.mark.parametrize("label", ["block", "thin_conductor[0]"])
def test_joule_loss_balances_ringdown(radius, label):
    sim = _cavity(radius, boundary="pec")
    if label == "block":
        sim.add_material(label, eps_r=2., sigma=.1)
        sim.add(Box((.004,) * 3, (.006,) * 3), material=label)
    else:
        sim.add_thin_conductor(Box((.004, .004, .005), (.006, .006, .005)),
                               thickness=10e-6, sigma_bulk=10.)
    sim.add_source((.0055, .005, .005), "ex", waveform=GaussianPulse(40e9, .9))
    sim.add_energy_windows("balance", [(100, 101, None), (250, 251, None), (100, 250, None)], (label,))
    result = sim.run(n_steps=251, skip_preflight=True)
    window = result.energy_windows["balance"]
    decrease = window.stored[0] - window.stored[1]
    loss = result.dt * window.loss[label][2].sum()
    assert decrease > 0
    assert abs(loss / decrease - 1) < 1e-4


def test_sheet_and_port_on_a_lossy_block_keep_separate_losses():
    sim = _cavity(50e-6, boundary="pec")
    sim.add_material("block", sigma=.1)
    sim.add(Box((.003,) * 3, (.007,) * 3), material="block")
    sim.add_thin_conductor(Box((.004, .004, .005), (.006, .006, .005)),
                           sigma_bulk=.08, surface_impedance_f0=5e9)
    sim.add_source((.0055, .005, .005), "ex", amplitude_kind="field", waveform=jnp.ones_like)
    sim.add_port((.005, .0055, .006), "ey", waveform=jnp.ones_like)
    sim.add_energy_windows("parts", [(0, 1, None)], ("block", "thin_conductor[0]"))
    result = sim.run(n_steps=1, compute_s_params=False, skip_preflight=True)
    loss = result.energy_windows["parts"].loss
    ex = float(result.state.ex[5, 5, 5])
    ey = float(result.state.ey[5, 5, 6])
    assert ex and ey
    divisor = 1 + 2 / np.pi * np.log(np.exp(-np.euler_gamma) * np.sqrt(2) / (4 * .05))
    conductance = np.sqrt(.08 / (np.pi * 5e9 * MU_0))
    np.testing.assert_allclose(loss["block"][0], .1 * 1e-9 / 4 * np.array([ex**2 / divisor, ey**2, 0.]),
                               rtol=1e-5)
    np.testing.assert_allclose(loss["thin_conductor[0]"][0], [conductance * 1e-6 * ex**2 / 4, 0., 0.],
                               rtol=1e-5)


def _dipole(radius, pin=None, graded=False):
    profile = np.full(20, .001)
    profile[[5, 6, 13, 14]] = [.0009, .0011, .0011, .0009]
    sim = Simulation(12e9, (.030, .020, .020), dx=.001, boundary="cpml", cpml_layers=5,
                     dz_profile=profile if graded else None)
    for lo, hi in ((.008, .014), (.016, .022)):
        sim.add(PolylineWire(((lo, .010, .010), (hi, .010, .010)), radius), material="pec")
    if pin is None:
        sim.add_source((.015, .010, .010), "ex", waveform=GaussianPulse(12e9, .9))
    else:
        sim.add_port((.014, .010, .010), "ex", extent=.002, radius=pin,
                     waveform=GaussianPulse(12e9, .9))
    freqs = np.array([6e9, 8e9, 10e9])
    sim.add_ntff_box((.004,) * 3, (.026, .016, .016), freqs=freqs)
    sim.add_current_moment_monitor((.005, .007, .008), (.025, .013, .012),
                                   block_size=.002, freqs=freqs)
    return sim


def _power_error(sim, entry="Ru"):
    options = {"checkpoint_every": 50} if entry == "F2g" else {"checkpoint": entry != "F2u"}
    result = solve(sim, entry, n_steps=550, **options)
    theta, phi = np.linspace(0, np.pi, 19), np.linspace(0, 2 * np.pi, 24, endpoint=False)

    def power(ff):
        return integrate_radiated_power(abs(ff.E_theta)**2 + abs(ff.E_phi)**2, theta, phi)

    box = compute_far_field(result.ntff_data, result.ntff_box, result.grid, theta, phi)
    moments = current_moment_far_field(result, theta, phi)
    return 10 * np.log10(power(moments) / power(box))


@pytest.fixture(scope="module")
def zero_radius_error():
    return _power_error(_dipole(0.))


@pytest.mark.parametrize("entry", ["Ru", "F2u", "Fg", "F2g"])
def test_wire_radiation_matches_ntff_as_closely_as_zero_radius(entry, zero_radius_error):
    error = _power_error(_dipole(5e-6, graded=entry.endswith("g")), entry)
    np.testing.assert_allclose(error, zero_radius_error, atol=.02, rtol=0)


def test_pin_radiation_matches_ntff_as_closely_as_zero_radius(zero_radius_error):
    np.testing.assert_allclose(_power_error(_dipole(0., 5e-6)), zero_radius_error, atol=.02, rtol=0)


def test_periodic_endpoint_in_conductor_mask_and_plot():
    pytest.importorskip("matplotlib").use("Agg")
    import matplotlib.pyplot as plt
    from rfx.visualize import plot_geometry_2d_slice

    sim = Simulation(30e9, (.010,) * 3, dx=.001, boundary=BoundarySpec(x="pec", y="pec", z="periodic"))
    sim.add(PolylineWire(((.005, .005, .008), (.005, .005, .010)), 50e-6), material="pec")
    mask = sim.conductor_mask()
    figure = plot_geometry_2d_slice(sim, axis=0, index=5)
    overlay = figure.axes[0].images[-1].get_array()
    plt.close(figure)
    np.testing.assert_array_equal(np.flatnonzero(mask[5, 5]), [0, 8, 9])
    np.testing.assert_array_equal(np.flatnonzero(~np.ma.getmaskarray(overlay)[:, 5]), [0, 8, 9])


@pytest.mark.parametrize("graded", [False, True])
def test_end_field_does_not_trigger_static_remnant(graded):
    sim = _cavity(5e-6, boundary="cpml", cpml_layers=3, dz_profile=np.full(10, .001) if graded else None)
    sim.add_source((.005, .005, .0085), "ez", amplitude_kind="field",
                   waveform=lambda t: jnp.where(t < 1e-12, 1., 8.))
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        result = sim.run(n_steps=2, skip_preflight=True, compute_s_params=False,
                         until_decay=.001, decay_min_steps=0, decay_max_steps=2, decay_check_interval=1)
    assert any(d.code == "until_decay.stop" and d.values["criterion"] == "cap" for d in result.diagnostics)
    grid, state = result.grid, result.state
    assemble = sim._assemble_materials_nu if graded else sim._assemble_materials
    materials = assemble(grid, pec_wires=[])[0]
    components = with_components(materials, grid, periodic=(False,) * 3).components
    e2 = [np.asarray(e)**2 for e in state[:3]]
    magnetic = MU_0 * sum(np.sum(mu * h**2) for mu, h in zip(components.mu_update, state[3:6]))
    electric = EPS_0 * sum(np.sum(eps * v) for eps, v in zip(components.eps_update, e2))
    raw = EPS_0 * np.sum(e2)
    assert magnetic / (magnetic + raw) < .01 < magnetic / (magnetic + electric)
    assert not any("electrostatic" in str(w.message) for w in caught)


@pytest.mark.parametrize("graded", [False, True])
def test_static_remnant_counts_what_a_lumped_capacitor_holds(graded):
    sim = Simulation(10e9, (.012,) * 3, dx=.001, boundary="cpml" if graded else "pec",
                     dz_profile=np.full(12, .001) if graded else None)
    sim.add_lumped_rlc((.006,) * 3, "ez", C=1e-8, topology="parallel")
    sim.add_source((.006,) * 3, "ez", amplitude_kind="current", waveform=lambda t: jnp.where(t < .9e-12, 1e-9, 0.))
    with pytest.warns(match="100.0% of the final interior energy is electrostatic"):
        sim.run(until_decay=.001, decay_max_steps=40, decay_check_interval=5, skip_preflight=True)


def test_static_remnant_weighs_each_field_with_its_cell_volume(monkeypatch):
    """Two driven edges hold no static field, so the test of its curl is off: the energy share alone is judged."""
    monkeypatch.setattr("rfx.measurement.decay._curl_share", lambda *args: 0.0)
    widths = np.array([.6, .6, .6, .6, .8, 1., 1.3, 1.5, 1.5, 1.5]) * 1e-3
    nodes = np.r_[0., np.cumsum(widths)]
    sim = Simulation(40e9, (.010,) * 3, dx=.001, boundary="cpml", cpml_layers=3, dz_profile=widths)
    sim.add(PolylineWire(((.005, .005, float(nodes[3])), (.005, .005, float(nodes[8]))), 5e-6), material="pec")
    for k, waveform in ((2, lambda t: jnp.where(t < 1e-12, 1., 0.)), (8, lambda t: jnp.where(t < 1e-12, 0., 7.))):
        sim.add_source((.005, .005, float(nodes[k] + widths[k] / 2)), "ez", amplitude_kind="field", waveform=waveform)
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        result = sim.run(n_steps=2, skip_preflight=True, compute_s_params=False,
                         until_decay=.001, decay_min_steps=0, decay_max_steps=2, decay_check_interval=1)
    grid, state = result.grid, result.state
    materials = sim._assemble_materials_nu(grid, pec_wires=[])[0]
    components = with_components(materials, grid, periodic=(False,) * 3).components
    pads = tuple(slice(getattr(grid, f"pad_{a}_lo"), n - getattr(grid, f"pad_{a}_hi")) for a, n in zip("xyz", grid.shape))
    shares = {}
    for name, (ve, vh) in dict(plain=((1.,) * 3,) * 2, weighted=yee_volumes(grid, pads)).items():
        electric = EPS_0 * sum(np.sum(np.asarray(c[pads]) * np.asarray(e[pads])**2 * np.asarray(v))
                               for c, e, v in zip(components.eps_update, state[:3], ve))
        magnetic = MU_0 * sum(np.sum(np.asarray(c[pads]) * np.asarray(h[pads])**2 * np.asarray(v))
                              for c, h, v in zip(components.mu_update, state[3:6], vh))
        shares[name] = magnetic / (magnetic + electric)
    assert shares["weighted"] < .01 < shares["plain"]
    assert any("electrostatic" in str(w.message) for w in caught)


@pytest.mark.parametrize("entry", ["Ru", "Rg"])
def test_wire_echo_uses_volume_index(entry):
    from rfx.measurement.record_end import echo_delay_bound

    profile = np.full(12, .001) if entry == "Rg" else None
    sim = Simulation(40e9, (.012,) * 3, dx=.001, boundary="pec", dz_profile=profile)
    sim.add_material("core", mu_r=4.)
    sim.add(Box((.0012, .001, .001), (.011,) * 3), material="core")
    sim.add(PolylineWire(((.005, .005, .003), (.005, .005, .009)), 198.5e-6), material="pec")
    sim.add_source((.005, .0055, .006), "ey", waveform=GaussianPulse(40e9, .9))
    bound = echo_delay_bound(sim._build_realized_grid(), sim=sim)
    actual = solve(sim, entry, subpixel_smoothing=True).settling_echo_bound
    np.testing.assert_allclose(actual["n_max"], 2., rtol=1e-6)
    assert bound["tau_max"] >= actual["tau_max"]


@pytest.mark.parametrize("graded", [False, True])
@pytest.mark.parametrize("capacitance", [1e-6, 200e-9])
@pytest.mark.parametrize("corrected", [False, True])
def test_large_capacitor_echo_bound_with_and_without_wire(graded, capacitance, corrected):
    sim = Simulation(12e9, (.012,) * 3, dx=.001, boundary="pec", snap="declared",
                     dz_profile=np.full(12, .001) if graded else None)
    if corrected:
        sim.add(PolylineWire(((.009, .009, 0.), (.009, .009, .012)), 50e-6), material="pec")
    sim.add_lumped_rlc((.005,) * 3, "ez", C=capacitance, topology="parallel")
    sim.add_source((.004, .005, .0055), "ez", amplitude_kind="field", waveform=lambda t: jnp.where(t < 1e-13, 1., 0.))
    sim.add_probe((.005, .005, .0055), "ez")
    for entry in (sim.run, sim.forward):
        out = entry(n_steps=48)
        np.testing.assert_allclose(out.settling_echo_bound["n_max"], 1., rtol=2e-7)
        assert 0 < np.max(np.abs(out.time_series)) < 1e-6


def test_a_shunt_keeps_the_echo_index_of_its_cell():
    sim = Simulation(12e9, (.012,) * 3, dx=.001, boundary="pec", snap="declared")
    sim.add_material("glass", eps_r=3.1)
    sim.add(Box((.005,) * 3, (.006,) * 3), material="glass")
    sim.add_lumped_rlc((.005, .005, .0055), "ez", C=100e-12, topology="parallel")
    sim.add_source((.004, .005, .0055), "ez", amplitude_kind="field", waveform=jnp.ones_like)
    sim.add_probe((.005, .005, .0055), "ez")
    expected = np.nextafter(np.sqrt(np.float32(3.1)), np.float32(np.inf))
    assert solve(sim, "Ru").settling_echo_bound["n_max"] == expected
