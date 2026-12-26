"""The modal current is a mean of two H planes beside the E plane; the split into waves uses what that mean reads."""
import jax
import jax.numpy as jnp
import numpy as np
import pytest

from rfx import Simulation
from rfx.measurement.record_readers import waveguide_s_reader
from rfx.measurement.waveguide_power import modal_waves
from rfx.measurement.waveguide_s import extract_waveguide_s11
from rfx.model.waveguide_modes import _compute_beta, _compute_mode_impedance

FREQS = np.array([5e9, 5.5e9, 6e9, 6.5e9])


def guide(cell=3e-3, *, unequal=False):
    length, count = .24, round(.24 / cell)
    profile = 1 + .25 * np.cos(np.pi * np.arange(count) / 8)
    sim = Simulation(
        freq_max=7e9, domain=(length, .042, .012), dx=cell, precision="float64", cpml_layers=round(.048 / cell),
        boundary={"x": "cpml", "y": "pec", "z": "pec"},
        **({"dx_profile": profile * length / profile.sum()} if unequal else {}))
    drive = dict(f0=5.75e9, bandwidth=.5, freqs=FREQS, ref_offset=3, probe_offset=10)
    sim.add_waveguide_port(.036, direction="+x", name="left", **drive)
    sim.add_waveguide_port(.204, direction="-x", name="right", **drive)
    return sim


@pytest.mark.parametrize("unequal", [False, True])
def test_an_empty_guide_reads_no_reflection(unequal):
    with jax.enable_x64(True):
        s = np.asarray(guide(unequal=unequal).compute_waveguide_s_matrix(
            num_periods=60, normalize=False, skip_preflight=True).s_params)
    print(abs(s[0, 0]), abs(s[1, 1]), abs(s[1, 0]))
    assert np.max(abs(s[[0, 1], [0, 1]])) < 1e-3
    np.testing.assert_allclose(abs(s[[0, 1], [1, 0]]), 1, atol=1e-3)


@pytest.mark.parametrize("unequal", [False, True])
@pytest.mark.parametrize("side", ["left", "right"])
def test_two_waves_come_back_from_the_fields_they_make(unequal, side):
    """The H planes lie half a cell below and above the node and are weighted by distance."""
    with jax.enable_x64(True):
        cfg = guide(unequal=unequal).forward(n_steps=20, skip_preflight=True).waveguide_ports[side]
        at = dict(medium=cfg.medium, dt=cfg.dt, dx=cfg.dx)
        beta = np.real(np.asarray(_compute_beta(cfg.freqs, cfg.f_cutoff, **at)))
        impedance = np.asarray(_compute_mode_impedance(cfg.freqs, cfg.f_cutoff, "TE", **at))
        cells = np.full(200, cfg.dx)
        if unequal:
            cells = 2 * np.array([above for _, above in cfg.h_offsets])
            assert abs(cells[cfg.ref_x] / cells[cfg.ref_x - 1] - 1) > .02
        for plane in (cfg.ref_x, cfg.probe_x):
            down, up = cells[plane - 1] / 2, cells[plane] / 2
            going_up, going_down = 1.3 - .2j, .4 + .5j
            at_h = [(going_up * np.exp(-1j * beta * x) - going_down * np.exp(1j * beta * x)) / impedance
                    for x in (-down, up)]
            current = (up * at_h[0] + down * at_h[1]) / (down + up)
            got = modal_waves(cfg, jnp.asarray(going_up + going_down), jnp.asarray(current), plane)
            np.testing.assert_allclose(got[0], going_up, atol=1e-9)
            np.testing.assert_allclose(got[1], going_down, atol=1e-9)


@pytest.mark.parametrize("side", [0, 1])
def test_the_settling_reader_forms_the_same_reflection(side):
    from rfx.measurement.modal import rect_dft
    with jax.enable_x64(True):
        cfgs = list(guide(unequal=True).forward(n_steps=600, skip_preflight=True).waveguide_ports.values())
        cfg = cfgs[side]
        outgoing, incoming = waveguide_s_reader(cfgs, side)["entries"][f"S{side + 1}{side + 1}"]
        spectra = {f"port{side}/{name}": np.asarray(rect_dft(
            getattr(cfg, name), cfg.freqs, cfg.dt, cfg.n_steps_recorded, "E" if name[0] == "v" else "H"))
            for name in ("v_ref_t", "i_ref_t")}
        ratio = (sum(weight * spectra[name] for name, weight in outgoing.items())
                 / sum(weight * spectra[name] for name, weight in incoming.items()))
        np.testing.assert_allclose(ratio, extract_waveguide_s11(cfg), rtol=1e-9)
