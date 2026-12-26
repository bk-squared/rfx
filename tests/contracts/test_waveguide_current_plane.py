"""What a waveguide port reads at its planes: the averaged current, the cells of each plane, the power of a wave."""
import jax
import jax.numpy as jnp
import numpy as np
import pytest

from rfx import Box, Simulation
from rfx.grid import C0
from rfx.measurement.record_readers import waveguide_s_reader
from rfx.measurement.waveguide_power import averaged_current, modal_waves, mode_impedance, power_wave_defined
from rfx.measurement.waveguide_s import extract_waveguide_s11, extract_waveguide_sparams

FREQS = np.array([5e9, 5.5e9, 6e9, 6.5e9])


def guide(*, unequal=False, side="+x", drives=1):
    """42 mm wide; 3 mm cells along x, or cells that shrink to 2.1 mm and grow back over the left port's planes."""
    along = np.arange(120)
    dip = np.tanh((along - 29.5) / 7) - np.tanh((along - 89.5) / 7)
    cells = 3e-3 * (1 - .3 * unequal * (dip - dip[0]) / (dip.max() - dip[0]))
    nodes = np.r_[0, np.cumsum(cells)]
    sim = Simulation(
        freq_max=7e9, domain=(nodes[-1], .042, .012), dx=3e-3, precision="float64", cpml_layers=12,
        boundary={"x": "cpml", "y": "pec", "z": "pec"}, **({"dx_profile": cells} if unequal else {}))
    for plane, direction in [(20, "+x"), (100, "-x")][:: 1 if side == "+x" else -1][:drives]:
        sim.add_waveguide_port(nodes[plane], direction=direction, name=direction, f0=5.75e9, bandwidth=.5, freqs=FREQS,
                               ref_offset=8, probe_offset=24, calibration_preset="measured")
    return sim


@pytest.mark.parametrize("unequal, side", [(False, "+x"), (True, "+x"), (True, "-x")])
def test_an_empty_guide_reads_no_reflection_and_all_the_power(unequal, side):
    """The reference plane lies where the cells change, the probe plane on shorter cells."""
    with jax.enable_x64(True):
        cfg, = guide(unequal=unequal, side=side).run(
            num_periods=60, compute_s_params=False, skip_preflight=True).waveguide_ports.values()
        s11, s21 = (np.asarray(value) for value in extract_waveguide_sparams(cfg))
    assert np.max(abs(s11)) < 1e-3
    np.testing.assert_allclose(abs(s21), 1, atol=1e-5)


def test_an_empty_two_port_reads_no_reflection():
    with jax.enable_x64(True):
        s = np.asarray(guide(drives=2).compute_waveguide_s_matrix(
            num_periods=60, normalize=False, skip_preflight=True).s_params)
    assert np.max(abs(s[[0, 1], [0, 1]])) < 1e-3
    np.testing.assert_allclose(abs(s[[0, 1], [1, 0]]), 1, atol=1e-5)


def test_a_shifted_reference_plane_uses_the_cells_it_lies_on():
    """A wall behind the plane, all on 2 mm cells of a mesh whose boundary cells are 1 mm."""
    fine, coarse, freqs = 1e-3, 2e-3, np.array([10e9, 12.5e9, 15e9])
    ramp = [1.2e-3, 1.44e-3, 1.7e-3]
    cells = np.r_[np.full(30, fine), ramp, np.full(30, coarse), ramp[::-1], np.full(20, fine)]
    nodes = np.r_[0, np.cumsum(cells)]
    source, record, plane, wall = 39, 43, 55, 58
    with jax.enable_x64(True):
        sim = Simulation(freq_max=15e9, domain=(nodes[-1], .022, .010), dx=fine, dx_profile=cells, precision="float64",
                         boundary={"x": "cpml", "y": "pec", "z": "pec"}, cpml_layers=12)
        sim.add_waveguide_port(nodes[source], direction="+x", name="port", f0=12.5e9, bandwidth=.5, freqs=freqs,
                               ref_offset=record - source, probe_offset=record - source + 2, reference_plane=nodes[plane])
        sim.add(Box((nodes[wall], 0, 0), (nodes[wall + 1], .022, .010)), material="pec")
        result = sim.run(num_periods=80, compute_s_params=False, skip_preflight=True)
        cfg, s11 = result.waveguide_ports["port"], np.asarray(result.waveguide_sparams["port"].s11)
    stepped = 2 * np.sin(np.pi * freqs * cfg.dt) / (C0 * cfg.dt)
    across = 2 / fine * np.sin(np.pi / 44)
    beta = 2 / coarse * np.arcsin(coarse / 2 * np.sqrt(stepped ** 2 - across ** 2))
    np.testing.assert_allclose(s11, -np.exp(-2j * beta * (nodes[wall] - nodes[plane])), atol=1e-4)


def test_a_mode_too_short_for_a_crossed_cell_is_not_read():
    """At 42 GHz the 2 mm boundary cells carry TE10 of a 20 mm guide and the 2.6 mm cells of the planes do not."""
    cells = np.r_[np.full(6, 2e-3), 2.3e-3, np.full(12, 2.6e-3), 2.3e-3, np.full(6, 2e-3)]
    nodes = np.r_[0, np.cumsum(cells)]
    sim = Simulation(freq_max=42e9, domain=(.020, .010, nodes[-1]), dx=1e-3, dz_profile=cells, cpml_layers=4,
                     boundary={"x": "pec", "y": "pec", "z": "cpml"})
    sim.add_waveguide_port(nodes[4], direction="+z", name="port", f0=30e9, freqs=np.array([20e9, 42e9]),
                           ref_offset=6, probe_offset=8, calibration_preset="measured")
    cfg = sim.forward(n_steps=20, skip_preflight=True).waveguide_ports["port"]
    assert np.asarray(power_wave_defined(cfg)).tolist() == [True, False]
    assert np.asarray(jax.jit(lambda f: power_wave_defined(cfg._replace(freqs=f)))(cfg.freqs)).tolist() == [True, False]


@pytest.mark.parametrize("unequal", [False, True])
def test_two_waves_come_back_from_the_fields_they_make(unequal):
    """The H planes lie half a cell below and above the node and are weighted by distance."""
    with jax.enable_x64(True):
        cfg, = guide(unequal=unequal).forward(n_steps=20, skip_preflight=True).waveguide_ports.values()
        impedance = np.asarray(mode_impedance(cfg))
        stepped = 2 * np.sin(np.pi * FREQS * cfg.dt) / (C0 * cfg.dt)
        along = np.sqrt(stepped ** 2 - (2 / 3e-3 * np.sin(np.pi / 28)) ** 2)
        for plane in (cfg.ref_x, cfg.probe_x):
            down, up = cfg.h_offsets[plane] if unequal else (1.5e-3, 1.5e-3)
            going_up, going_down = 1.3 - .2j, .4 + .5j
            at_h = [(going_up * np.exp(-1j * turn) - going_down * np.exp(1j * turn)) / impedance
                    for turn in (-np.arcsin(along * down), np.arcsin(along * up))]
            current = (up * at_h[0] + down * at_h[1]) / (down + up)
            got = modal_waves(cfg, jnp.asarray(going_up + going_down), jnp.asarray(current), plane)
            scale = np.sqrt(np.real(np.asarray(averaged_current(cfg, plane))))
            assert np.all((.97 < scale) & (scale < 1))
            np.testing.assert_allclose(np.asarray(got) / scale, np.outer([going_up, going_down], np.ones(4)), atol=1e-6)


@pytest.mark.parametrize("side", ["+x", "-x"])
def test_the_settling_reader_forms_the_same_reflection(side):
    from rfx.measurement.modal import rect_dft
    with jax.enable_x64(True):
        cfg, = cfgs = list(guide(unequal=True, side=side).forward(
            n_steps=600, skip_preflight=True).waveguide_ports.values())
        outgoing, incoming = waveguide_s_reader(cfgs, 0)["entries"]["S11"]
        spectra = {f"port0/{name}": np.asarray(rect_dft(
            getattr(cfg, name), cfg.freqs, cfg.dt, cfg.n_steps_recorded, "E" if name[0] == "v" else "H"))
            for name in ("v_ref_t", "i_ref_t")}
        ratio = (sum(weight * spectra[name] for name, weight in outgoing.items())
                 / sum(weight * spectra[name] for name, weight in incoming.items()))
        np.testing.assert_allclose(ratio, extract_waveguide_s11(cfg), rtol=1e-9)
