"""What lies between a port and its planes is measured right, or the request is refused.

Each scene has a known answer: a closed form, the same structure read from another plane, or its mirror image. A
scene that rfx still answers wrongly is a strict ``xfail`` with its public issue. The repair removes the mark.
"""

import numpy as np
import pytest

from rfx import Box, GaussianPulse, Simulation
from rfx.boundaries.spec import Boundary, BoundarySpec
from rfx.errors import RfxRefusal
from tests._scene_changes import assert_same, mirror, run_pair

C0 = 299792458.0
STEP = 1e-3


def known(number, what):
    return pytest.mark.xfail(strict=True, raises=AssertionError, reason=f"#{number}: {what}")


def answer(call):
    """The result of ``call``, or None when rfx refuses the request."""
    try:
        return call()
    except (RfxRefusal, ValueError, NotImplementedError):
        return None


def db_apart(a, b):
    return np.max(np.abs(20 * np.log10(np.abs(a) / np.abs(b))))


BAND = np.array([3e9, 4e9, 5e9])


def microstrip(*, shunt=None, planes=None):
    """A 50 ohm line on 1 mm of eps 4 between two ports, with 50 ohm to ground at x = ``shunt``."""
    length, width, strip = .044, .012, 2.35e-3
    dx = STEP / 2
    sim = Simulation(freq_max=10e9, domain=(length, width, .005), dx=dx, cpml_layers=8,
                     boundary=BoundarySpec(x="cpml", y="cpml", z=Boundary(lo="pec", hi="cpml")))
    sim.add_material("board", eps_r=4.)
    sim.add(Box((0, 0, 0), (length, width, STEP)), material="board")
    first = .004
    sim.add_thin_conductor(Box((first, width / 2 - strip / 2, STEP),
                               (length - .004, width / 2 + strip / 2, STEP)))
    place = {} if planes is None else dict(n_probe_offset=round(planes / dx), n_probe_spacing=2)
    for x, way in ((first, "+x"), (length - .004, "-x")):
        sim.add_msl_port((x, width / 2, 0.), width=strip, height=STEP, direction=way, eps_r_sub=4., name=way,
                         **(place if way == "+x" else {} if planes is None else dict(place, n_probe_offset=10)))
    if shunt is not None:
        for y in (-1e-3, 0., 1e-3):
            for k in range(2):
                sim.add_lumped_rlc((shunt, width / 2 + y, k * dx), "ez", R=75., topology="parallel")
    return np.asarray(sim.compute_msl_s_matrix(freqs=BAND, n_steps=2100).S)


@known(3754, "the automatic probes of a microstrip port go behind a resistor near the feed")
def test_a_resistor_near_a_microstrip_port_is_seen():
    """50 ohm across a matched 50 ohm line: S11 = -1/3, S21 = 2/3."""
    s = answer(lambda: microstrip(shunt=.007))
    if s is not None:
        np.testing.assert_allclose(np.abs(s[0, 0]), 1 / 3, atol=.07)
        np.testing.assert_allclose(np.abs(s[1, 0]), 2 / 3, atol=.07)


def test_a_resistor_beyond_the_planes_of_a_microstrip_port_is_measured():
    s = microstrip(shunt=.016, planes=5e-3)
    np.testing.assert_allclose(np.abs(s[0, 0]), 1 / 3, atol=.07)
    np.testing.assert_allclose(np.abs(s[1, 0]), 2 / 3, atol=.07)


def test_microstrip_impedance_is_that_of_the_mirror_image():
    """The mesh is graded across the strip and turned over; the structure is symmetric (#3065)."""
    cells = [1.] * 6 + [.8, 1.2, .8, 1.2] + [1.] * 6
    sim = Simulation(domain=(.032, .016, .008), dx=STEP, freq_max=16e9, boundary="pec", cpml_layers=0,
                     snap="declared", dy_profile=np.asarray(cells) * STEP)
    for name, eps, z in (("board", 2.2, (0, .003)), ("cover", 1., (.003, .008))):
        sim.add_material(name, eps_r=eps, sigma=.5)
        sim.add(Box((0, 0, z[0]), (.032, .016, z[1])), material=name)
    sim.add(Box((.006, .006, .003), (.028, .010, .003)), material="pec")
    sim.add_msl_port((.006, .008, 0), width=.004, height=.003, direction="+x", impedance=50., eps_r_sub=2.2,
                     n_probe_offset=6, n_probe_spacing=3, n_probes=3, mode="uniform", name="launch")

    def read(s):
        out = s.compute_msl_s_matrix(freqs=np.array([6e9, 9e9, 12e9]), n_steps=2048)
        return {"impedance": np.asarray(out.Z0), "s": np.asarray(out.S)}

    assert_same(run_pair(sim, mirror("y"), run=read))


def channel(*, planes=.010, sample=None, start=0., sheet=False, short=False, band=BAND):
    """A strip in the middle of a metal channel of 10 x 6 mm, with a wire port at each end.

    The short stands 40 mm from the first port. The second port then keeps both its planes behind it."""
    sim = Simulation(freq_max=1.2 * band[-1], domain=(.066, .010, .006), dx=STEP, snap="declared", cpml_layers=8,
                     boundary=BoundarySpec(x="cpml", y="pec", z="pec"))
    if sample is not None:
        sim.add_material("sample", **sample)
        sim.add(Box((start, 0., 0.), (start + .004, .010, .006)), material="sample")
    sim.add(Box((.006, .003, .003), (.060, .007, .003)), material="pec")
    if sheet:
        sim.add(Box((.037, .002, 0.), (.052, .008, 0.)), material="pec")
    if short:
        sim.add(Box((.047, 0., 0.), (.047, .010, .006)), material="pec")
    for x, way, plane in ((.007, "-x", planes), (.059, "+x", .005 if short else planes)):
        sim.add_port((x, .005, 0.), "ez", extent=.003, direction=way, impedance=75.,
                     waveform=GaussianPulse(f0=band[1], bandwidth=.85), reference_plane_cells=round(plane / STEP))
    result = sim.run(n_steps=6000 if short else 2400, compute_s_params=True, s_param_freqs=band)
    return np.asarray(result.s_params), result.dt


@known(3732, "wire reference planes leave out the first cell above a metal sheet")
def test_a_sheet_under_the_planes_of_one_wire_port_keeps_the_line_reciprocal():
    """The sheet lies on the metal wall, so it changes no field."""
    result = answer(lambda: channel(sheet=True))
    if result is not None:
        s = result[0]
        assert db_apart(s[1, 0], s[0, 1]) < .05


@pytest.mark.parametrize("start", [
    pytest.param(.010, id="before the first plane",
                 marks=known(3746, "a sample between a wire port and its planes is counted wrongly")),
    pytest.param(.020, id="between the planes",
                 marks=known(3746, "a sample between a wire port and its planes is counted wrongly"))])
def test_a_sample_reads_the_same_wherever_it_stands(start):
    """A slab with the wave impedance of air reflects nothing and adds 4 mm of path at every place."""
    slab = dict(eps_r=2., mu_r=2.)
    moved = answer(lambda: channel(sample=slab, start=start)[0])
    if moved is not None:
        clear = channel(sample=slab, start=.031)[0]
        turned = np.angle(moved[1, 0] / clear[1, 0])
        assert np.max(np.abs(turned)) < np.deg2rad(3.), np.rad2deg(turned)


@known(3766, "the phase of a short jumps where the planes sit at a multiple of a quarter wave")
def test_the_phase_of_a_short_follows_the_line():
    """The short is 40 mm from the port."""
    band = np.linspace(2e9, 4e9, 81)
    result = answer(lambda: channel(planes=.012, short=True, band=band))
    if result is not None:
        s, dt = result
        k = 2 / STEP * np.arcsin(np.sin(np.pi * band * dt) * STEP / (C0 * dt))
        off = np.angle(s[0, 0] / -np.exp(-2j * k * .040))
        assert np.max(np.abs(off - np.median(off))) < np.deg2rad(5.), np.rad2deg(off)


def guide(layers, *, planes, plate=False):
    """Layers across a 30 mm guide from x = 18 mm on, the power planes ``planes`` inside the ports."""
    freqs = np.array([7e9, 8e9, 9e9])
    sim = Simulation(domain=(.070, .030, .006), dx=STEP, freq_max=freqs[-1], cpml_layers=14,
                     boundary=dict(x="cpml", y="pec", z="pec"))
    x = .018
    for index, (eps, sigma, depth) in enumerate(layers):
        if eps != 1 or sigma:
            sim.add_material(f"layer {index}", eps_r=eps, sigma=sigma)
            sim.add(Box((x, 0., 0.), (x + depth, .030, .006)), material=f"layer {index}")
        x += depth
    if plate:
        sim.add(Box((x, 0., 0.), (x + .002, .030, .006)), material="pec")
    for position, way in ((.012, "+x"), (.058, "-x")):
        sim.add_waveguide_port(position, direction=way, f0=8e9, bandwidth=.4, freqs=freqs, ref_offset=4,
                               probe_offset=round(planes / STEP), name=way)
    return np.abs(np.asarray(sim.compute_waveguide_s_matrix(normalize="flux", n_steps=3000).s_params))


def test_an_absorber_reads_the_same_from_either_power_plane():
    layers = ((1., 1., .002), (1., 0., .012))
    far = answer(lambda: guide(layers, planes=.010, plate=True))
    if far is not None:
        np.testing.assert_allclose(far[0, 0], guide(layers, planes=.004, plate=True)[0, 0], atol=.02)


def coax(**options):
    sim = Simulation(domain=(.007, .007, .040), freq_max=20e9, dx=2.5e-4, boundary="cpml", cpml_layers=8)
    sim.add_coaxial_port((.0035, .0035, .020), face="top", pin_radius=.5e-3, outer_radius=1.67e-3, freq_min=4e9,
                         waveform=GaussianPulse(f0=8e9, bandwidth=1.2))
    result = sim.compute_coaxial_line_reflection(termination="matched", freqs=np.array([5e9, 8e9, 11e9]),
                                                 n_steps=4200, **options)
    return np.abs(np.asarray(result.s11))


@known(3721, "the impedance of the source changes the load at the far end")
def test_the_source_impedance_does_not_change_a_matched_coax_line():
    s11 = answer(lambda: coax(feed_impedance=75.))
    if s11 is not None:
        assert np.max(s11) < .06, s11


def box_with_two_ports(second):
    sim = Simulation(domain=(.030, .012, .006), dx=STEP, freq_max=10e9, boundary="pec", cpml_layers=0)
    sim.add_material("fill", eps_r=2., sigma=.02)
    sim.add(Box((0, 0, 0), (.030, .012, .006)), material="fill")
    for x, amplitude in ((.008, 1.), (.022, second)):
        sim.add_port((x, .006, .003), "ez", impedance=50.,
                     waveform=GaussianPulse(f0=5e9, bandwidth=.8, amplitude=amplitude))
    result = sim.run(n_steps=3000, compute_s_params=True, s_param_freqs=np.array([4e9, 5e9, 6e9]))
    return np.asarray(result.s_params)


def test_a_port_that_sends_nothing_has_no_reflection():
    """The two ports are mirror images, so a reflection that is given must be equal."""
    s = answer(lambda: box_with_two_ports(0.))
    if s is not None and np.any(np.isfinite(s[1, 1])):
        np.testing.assert_allclose(s[1, 1], s[0, 0], atol=1e-3)


def tapped_line(tap):
    """A 50 ohm microstrip with 50 ohm to ground in the middle, as a passive wire port or as resistors."""
    dx, length, y, height, width = .4e-3, .048, .0072, .0012, .0036
    band = np.array([4e9, 5e9, 6e9, 7e9, 8e9])
    sim = Simulation(freq_max=9e9, domain=(length, 2 * y, .006), dx=dx, snap="declared", cpml_layers=8,
                     boundary=BoundarySpec(x="cpml", y="cpml", z=Boundary("pec", "cpml")))
    sim.add_material("board", eps_r=2.2)
    sim.add(Box((0., 0., 0.), (length, 2 * y, height)), material="board")
    strip = Box((.0024, y - width / 2, height), (length - .0024, y + width / 2, height))
    sim.add(strip, material="pec")
    if tap == "port":
        sim.add_port((length / 2, y, 0.), "ez", extent=height, impedance=50., excite=False, terminates=strip)
    else:
        for k in range(3):
            sim.add_lumped_rlc((length / 2, y, k * dx), "ez", R=50. / 3, topology="parallel")
    for x, way in ((.0024, "+x"), (length - .0024, "-x")):
        sim.add_msl_port((x, y, 0.), width=width, height=height, direction=way, name=way, impedance=50.,
                         eps_r_sub=2.2, n_probes=3, n_probe_offset=15, n_probe_spacing=3,
                         waveform=GaussianPulse(f0=6e9, bandwidth=.9), terminates=strip)
    if tap == "port":
        return np.asarray(sim.compute_mixed_s_matrix(n_steps=6000, freqs=band).S)[1:, 1:]
    return np.asarray(sim.compute_msl_s_matrix(n_steps=6000, freqs=band).S)


@known(3736, "the echo of the second line is counted as reflection of the device")
def test_a_tap_reads_the_same_as_a_port_and_as_resistors():
    port = answer(lambda: tapped_line("port"))
    if port is not None:
        resistors = tapped_line("resistors")
        assert np.max(np.abs(port[0, 0] - resistors[0, 0])) < .02
