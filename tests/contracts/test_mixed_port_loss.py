"""The power that a lumped or wire port receives from a microstrip is the loss in its own resistor (#3724).

One air microstrip ends on a port. Metal below the port and a resistor beside
it must not enter that power, and drawing the port through metal must not
change it. The bars were fixed before the first run: 1e-4.
"""
import warnings

import numpy as np
import pytest

import rfx
from rfx.boundaries.spec import Boundary, BoundarySpec

H, F, STEPS = 5e-4, np.array([5e9, 7e9, 9e9]), 700
Y, E, N = .0035, 1.75e-4, 6


def _scene(gap=None, start=0., resistor=None, impedance=50.):
    """Strip ``N`` cells above the ground; ``gap`` cells between it and a metal post, or no post."""
    top = N * H
    s = rfx.Simulation(freq_max=14e9, domain=(.022, .007, .006), dx=H, cpml_layers=8,
                       boundary=BoundarySpec(x="cpml", y="cpml", z=Boundary(lo="pec", hi="cpml")))
    if gap:
        s.add(rfx.Box((.002, Y - .001, 0.), (.004, Y + .001, top - gap * H)), material="pec")
    strip = rfx.Box((.003 - E, Y - .0015 - E, top), (.018 + E, Y + .0015 + E, top))
    s.add(strip, material="pec")
    s.add_port((.003, Y, start), "ez", impedance=impedance, extent=top - start, excite=False, terminates=strip)
    for k in range(N if resistor else 0):
        s.add_lumped_rlc((.003, Y - 2 * H, k * H), "ez", R=resistor / N, topology="parallel")
    s.add_msl_port((.018, Y, 0.), width=.003 + 2 * E, height=top, direction="-x", eps_r_sub=1., n_probes=3,
                   n_probe_offset=12, n_probe_spacing=2, waveform=rfx.GaussianPulse(f0=7e9, bandwidth=.9))
    return s


def _measure(sim):
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        result, raw = sim.compute_mixed_s_matrix(freqs=F, n_steps=STEPS, return_diagnostics=True, skip_preflight=True)
    assert not [w for w in caught if "NEGATIVE" in str(w.message)]
    run = raw["drive_plan"].index(("msl", 0))
    return np.asarray(result.S)[0, 1], raw["port_loss_lw"][run, 0], -raw["box_lw_flux"][run, 0]


@pytest.mark.parametrize("gap", [1, 2])
def test_a_port_on_a_metal_post_reads_the_same_wherever_its_drawing_starts(gap):
    on_the_post, loss, box = _measure(_scene(gap, start=(N - gap) * H))
    from_the_ground, same, _ = _measure(_scene(gap))
    assert np.all(np.abs(from_the_ground) > .1)
    assert np.all(np.abs(box) < .9 * loss)
    np.testing.assert_allclose(on_the_post, from_the_ground, rtol=1e-4)
    np.testing.assert_allclose(loss, same, rtol=1e-4)


@pytest.mark.parametrize("resistor", [None, 90.])
def test_a_resistor_beside_the_port_is_not_received_by_it(resistor):
    _, loss, box = _measure(_scene(resistor=resistor))
    alone = _scene(resistor=resistor)
    meter = rfx.port_power(alone)
    own = -2 * np.asarray(meter(alone.run(n_steps=STEPS, compute_s_params=False), F).accepted).reshape(-1)
    np.testing.assert_allclose(loss, own, rtol=1e-4)
    if resistor:
        assert np.all(box > 1.5 * own)
    else:
        np.testing.assert_allclose(box, own, rtol=2e-2)


def test_the_part_of_a_port_in_a_closed_space_takes_no_power():
    """A metal can encloses the lowest two of the six cells, so the other four carry the port's whole circuit."""
    def scene(**port):
        sim = _scene(**port)
        x, y, z = (.002, .004), (Y - .001, Y + .001), (0., 2 * H)
        for walls in ((x[:1] * 2, y, z), (x[1:] * 2, y, z), (x, y[:1] * 2, z), (x, y[1:] * 2, z), (x, y, z[1:] * 2)):
            sim.add(rfx.Box(*zip(*walls)), material="pec")
        return sim

    s, loss, _ = _measure(scene())
    above, same, _ = _measure(scene(start=2 * H, impedance=50. * 4 / 6))
    assert np.all(np.abs(s) > .1)
    np.testing.assert_allclose(loss, same, rtol=1e-4)
    np.testing.assert_allclose(s, above, rtol=1e-4)


def test_the_loss_is_summed_edge_by_edge():
    from rfx.measurement.port_power import resistor_loss
    dt = np.arccos(.8) / np.pi / 1e9
    for edges in ([1., -1.], [1., 1.]):
        np.testing.assert_allclose(resistor_loss(np.array([edges]), np.array([1e9]), dt, 50.), .064, rtol=1e-12)
