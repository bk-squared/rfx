"""One cell with periodic faces is an infinite array; its gain and efficiency are read from the lobes.

A lossless array radiates all the power its feeds accept, so the efficiency is 1
whatever the pitch, the number of grating lobes and the substrate that runs
through the periodic faces. The directivity per cell of an array that radiates one
broadside beam to each side is 2 pi A / wavelength**2, half of the aperture limit.
"""
import jax
import numpy as np
import pytest

import rfx
from rfx.optimize_objectives import maximize_directivity

C0 = 299792458.0
THETA, PHI = np.array([np.pi / 2]), np.array([0.0])
MESHES = [1.5e-3, pytest.param(1e-3, marks=pytest.mark.slow), pytest.param(.75e-3, marks=pytest.mark.slow)]


def _cell(d, freqs, *, pitch=(.015, .015), box="whole", board=None, metal=True, faces="yz", pulse=(10e9, .4)):
    boundary = {a: "periodic" if a in faces else "cpml" for a in "xyz"}
    sim = rfx.Simulation(freq_max=15e9, domain=(.060, *pitch), dx=d, cpml_layers=12, boundary=boundary)
    if board is None:
        y, z = (.006 if a in faces else p / 2 for a, p in zip("yz", pitch))
        extent = .003
    else:
        y, z, extent = .009, .006, .006
        sim.add_material("board", eps_r=2.2, sigma=board)
        sim.add(rfx.Box((.024, 0, 0), (.030, *pitch)), material="board")
        if metal:
            sim.add(rfx.Box((.021, 0, 0), (.024, *pitch)), material="pec")
            for lo, hi in ((.003, .006), (.012, .015)):
                sim.add(rfx.Box((.030, .006, lo), (.033, .012, hi)), material="pec")
    sim.add_port((.030, y, z), "ez", extent=extent, impedance=50., radius=1e-4,
                 waveform=rfx.ModulatedGaussian(f0=pulse[0], bandwidth=pulse[1]))
    sim.add_probe((.045, y, z), "ez")
    if box == "whole":
        low, high = (.012, 0., 0.), (.048, *pitch)
    else:
        low, high = (.012, y - .003, z - .003), (.048, y + .006, z + .006)
    sim.add_ntff_box(low, high, freqs=freqs)
    for x in (.006, .054):
        sim.add_flux_monitor(axis="x", coordinate=x, freqs=freqs, name=str(x))
    return sim


def _solve(d, freqs, record=15e-9, **scene):
    """The run, its far field, the efficiency from the lobes and from the flux through the open sides."""
    sim = _cell(d, freqs, **scene)
    meter = rfx.port_power(sim, port=0)
    result = sim.run(n_steps=round(record / (.99 * d / (C0 * 3 ** .5))), compute_s_params=False)
    far = rfx.compute_far_field(result.ntff_data, result.ntff_box, result.grid, THETA, PHI)
    accepted = np.asarray(meter(result, freqs).accepted)
    through = (np.asarray(rfx.flux_spectrum(result.flux_monitors["0.054"]))
               - np.asarray(rfx.flux_spectrum(result.flux_monitors["0.006"]))) / 2
    efficiency = rfx.antenna_efficiency(far, accepted)
    print(d, scene, "lobes", np.round(efficiency, 4), "flux", np.round(through / accepted, 4),
          "dB", np.max(result.settling_db))
    return result, far, efficiency, through / accepted


BAND = np.arange(6e9, 14.5e9, 1e9)
LOBES = dict(freqs=np.array([11.5e9, 12e9, 12.5e9]), pitch=(.030, .030), pulse=(12e9, .06), record=20e-9)
BOARD = dict(freqs=np.arange(7e9, 10.5e9, 1e9), pitch=(.018, .018), pulse=(8.5e9, .2), record=20e-9)
LOSSLESS = {"one lobe on each side": dict(freqs=BAND), "five lobes on each side": LOBES,
            "board and ground through the faces": dict(BOARD, board=0.)}


@pytest.mark.parametrize("d", MESHES)
@pytest.mark.parametrize("name", LOSSLESS)
def test_a_lossless_array_radiates_what_it_accepts(name, d):
    _, _, efficiency, _ = _solve(d, **LOSSLESS[name])
    np.testing.assert_allclose(efficiency, 1.0, atol=.02)


@pytest.mark.parametrize("d", MESHES)
def test_the_loss_in_the_board_is_the_power_missing_from_the_lobes(d):
    _, _, efficiency, flux = _solve(d, **BOARD, board=.05)
    assert efficiency.max() < .95
    np.testing.assert_allclose(efficiency, flux, atol=.02)


@pytest.mark.parametrize("d", MESHES)
@pytest.mark.parametrize("scene", [dict(box="inside"), dict(faces="z")], ids=["box inside the cell", "row of feeds"])
def test_a_box_in_the_air_around_the_feed_reads_the_same_power(scene, d):
    """Its side faces stand two to four cells from the feed: 3 % at 14 cells per wavelength, 1.5 % from 21."""
    if "faces" in scene:
        scene = dict(scene, pitch=(.060, .015), box="inside")
    _, _, efficiency, _ = _solve(d, BAND, **scene)
    np.testing.assert_allclose(efficiency, 1.0, atol=.03 if d > 1e-3 else .015)


def test_directivity_per_cell_is_the_aperture_shared_by_two_beams():
    result, far, _, _ = _solve(1.5e-3, BAND, record=4e-9)
    limit = 2 * np.pi * .015 ** 2 * (BAND / C0) ** 2
    np.testing.assert_allclose(10 ** (rfx.directivity(far) / 10), limit, rtol=2e-3)
    np.testing.assert_allclose(rfx.antenna_gain(far)[:, 0, 0], limit, rtol=2e-3)
    np.testing.assert_allclose(float(maximize_directivity(np.pi / 2, 0.)(result)),
                               -np.mean(np.log(limit / (4 * np.pi))), atol=2e-3)
    with pytest.raises(ValueError, match="the array radiates nothing there"):
        maximize_directivity(np.pi / 2 - .3, 0.)(result)


def test_the_cell_may_be_cut_anywhere():
    """Moving the source by half a period moves the seam through it and changes no lobe."""
    freqs = np.array([9e9, 12e9])

    def lobes(y, z):
        sim = rfx.Simulation(freq_max=15e9, domain=(.045, .030, .030), dx=1.5e-3, cpml_layers=8,
                             boundary=dict(x="cpml", y="periodic", z="periodic"))
        sim.add_source((.021, y, z), "ez", waveform=rfx.GaussianPulse(f0=10e9, bandwidth=.5))
        sim.add_source((.024, y, z), "ey", waveform=rfx.GaussianPulse(f0=10e9, bandwidth=.5))
        sim.add_probe((.030, y, z), "ez")
        sim.add_ntff_box((.0105, 0, 0), (.0345, .030, .030), freqs=freqs)
        result = sim.run(n_steps=600, compute_s_params=False)
        return rfx.compute_far_field(result.ntff_data, result.ntff_box, result.grid, THETA, PHI).array_lobes

    middle, seam = lobes(.015, .015), lobes(0., 0.)
    assert (middle.solid_angle > 0).sum(axis=1).tolist() == [2, 10]
    np.testing.assert_allclose(seam.intensity, middle.intensity, atol=2e-5 * middle.intensity.max())


def test_the_lobes_differentiate():
    result, far, _, _ = _solve(1.5e-3, BAND, record=2e-9)

    def power(scale):
        data = jax.tree.map(lambda a: a * scale, result.ntff_data)
        lobes = rfx.compute_far_field(data, result.ntff_box, result.grid, THETA, PHI).array_lobes
        return lobes.power[4] / far.array_lobes.power[4]

    value, slope = jax.value_and_grad(power)(1.0)
    np.testing.assert_allclose([value, slope], [1, 2], rtol=1e-4)


def test_a_box_that_leaves_part_of_the_cell_out_is_named():
    cell = dict(d=1.5e-3, freqs=np.array([10e9]), pitch=(.018, .018), board=0.)
    cut, metal, whole = (_cell(**cell, **more).preflight()
                         for more in (dict(box="inside", metal=False), dict(box="inside"), {}))
    assert len(cut.by_code("ntff_cell_cut")) == 2
    assert "span the whole period" in str(metal.by_code("ntff_pec_overlap")[0])
    assert not whole.by_code("ntff_cell_cut")
    assert not any(" y_" in str(m) or " z_" in str(m) for m in whole.by_code("ntff_near_field"))
    assert not whole.by_code("ntff_small_ground_plane")
