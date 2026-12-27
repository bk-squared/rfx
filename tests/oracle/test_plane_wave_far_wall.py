"""A plane wave reaches the PEC or PMC wall declared at the end of its travel."""
import jax
import numpy as np
import pytest

from rfx import Box, Simulation
from rfx.boundaries.spec import Boundary, BoundarySpec

C = 299792458.0
WALL, OPEN = .030, .040
ULP = 9*2.0**-23


def scene(h, end, *, direction="+x", polarization="ez", slab=False, probe=.015, graded=False):
    """``end`` is a declared wall ("pec", "pmc"), a drawn "sheet" at the same place, or "open"."""
    length = WALL if end in ("pec", "pmc") else OPEN
    face = end if end in ("pec", "pmc") else "cpml"
    forward = direction == "+x"

    def at(depth):
        return depth if forward else length - depth

    x = Boundary("cpml", face) if forward else Boundary(face, "cpml")
    mesh = {"dz_profile": h*np.array([1., 1., 1.5, 1.5, 1., 1.])} if graded else {}
    width = 6*h
    height = 7*h if graded else width
    beyond = h if graded else 0.
    sides = dict(y="periodic", z="periodic")
    if graded:
        sides = dict(y="pmc", z="pec") if polarization == "ez" else dict(y="pec", z="pmc")
    sim = Simulation(freq_max=15e9, domain=(length, width, height), dx=h, cpml_layers=round(.008/h),
                     snap="declared", boundary=BoundarySpec(x=x, **sides), **mesh)
    if slab:
        sim.add_material("glass", eps_r=4.)
        a, b = sorted((at(WALL - .006), at(WALL)))
        sim.add(Box((a, 0, 0), (b, width + beyond, height + beyond)), material="glass")
    if end == "sheet":
        sim.add(Box((at(WALL), 0, 0), (at(WALL), width + beyond, height + beyond)), material="pec")
    sim.add_tfsf_source(f0=8e9, bandwidth=.8, polarization=polarization, direction=direction,
                        margin=round(.003/h))
    sim.add_probe((at(probe), 2*h, 2*h), polarization)
    return sim


def record(sim, h, entry="run", seconds=.35e-9):
    n = round(seconds/float(sim.freeze_mesh().dt))
    out = getattr(sim, entry)(n_steps=n, **({"compute_s_params": False} if entry == "run" else {}))
    return np.asarray(out.time_series, dtype=float)[:, 0], float(sim.freeze_mesh().dt)


def delayed(series, dt, delay):
    n = 2*len(series)
    f = np.fft.rfftfreq(n, dt)
    return np.fft.irfft(np.fft.rfft(series, n)*np.exp(-2j*np.pi*f*delay), n)[:len(series)]


@pytest.mark.parametrize("entry", ["run", "forward"])
@pytest.mark.parametrize("graded", [False, True])
def test_mirrored_plane_wave_at_centre(entry, graded):
    """In float64: float32 rounding alone reaches 4 to 19 ULP of the peak, by the amplitude of the source."""
    profile = np.array([1, 1, .8, .8, 1] + [1]*20 + [1, .8, .8, 1, 1]) * .001 if graded else None
    length = .0292 if graded else .030
    sides = dict(y="pmc", z="pec") if graded else dict(y="periodic", z="periodic")
    records = []
    for direction in ("+x", "-x"):
        with jax.enable_x64(True):
            sim = Simulation(15e9, (length, .006, .006), dx=.001, cpml_layers=8, dx_profile=profile,
                             precision="float64", boundary=BoundarySpec(x="cpml", **sides))
            sim.add_tfsf_source(f0=8e9, bandwidth=.8, margin=3, direction=direction)
            sim.add_probe((length / 2, .003, .003), "ez")
            records.append(np.asarray(getattr(sim, entry)(n_steps=220).time_series))
    assert records[0].dtype == np.float64
    peak = np.float32(np.max(np.abs(records[0])))
    assert peak > 0
    np.testing.assert_allclose(records[1], records[0], atol=9 * np.spacing(peak), rtol=0)


def closed_form_error(h, wall):
    """Largest difference from the incident record plus its image, over the incident peak."""
    probe = .015
    incident, dt = record(scene(h, "open"), h)
    total, _ = record(scene(h, wall), h)
    sign = -1. if wall == "pec" else 1.
    image = delayed(incident, dt, 2*(WALL - probe)/C)
    return float(np.abs(total - incident - sign*image).max()/np.abs(incident).max())


@pytest.mark.parametrize("entry", ["run", "forward"])
@pytest.mark.parametrize("direction,polarization,slab,graded", [
    ("+x", "ez", False, False), ("+x", "ey", True, False), ("-x", "ez", True, False),
    ("-x", "ey", False, False), ("+x", "ez", True, True), ("-x", "ey", True, True)])
def test_declared_wall_equals_drawn_sheet(direction, polarization, slab, graded, entry):
    h = 1e-3
    wall, sheet = (record(scene(h, end, direction=direction, polarization=polarization, slab=slab, graded=graded),
                          h, entry)[0] for end in ("pec", "sheet"))
    assert np.abs(wall - sheet).max() <= ULP*np.abs(sheet).max()


@pytest.mark.parametrize("wall", ["pec", "pmc"])
def test_standing_wave_converges_to_the_closed_form(wall):
    errors = [closed_form_error(h, wall) for h in (1e-3, .5e-3, .25e-3)]
    assert errors[0] > errors[1] > errors[2]
    assert errors[2] < .02


def oblique_reflection(h, polarization="ez"):
    """|reflected / incident| at the carrier of a 30 degree wave on a declared PEC wall."""
    f0, values = 10e9, []
    for face, at in (("cpml", .030), ("pec", .003)):
        sim = Simulation(freq_max=15e9, domain=(.060, 4*h, 4*h), dx=h, cpml_layers=round(.012/h),
                         boundary=BoundarySpec(x=Boundary("cpml", face), y="periodic", z="periodic"))
        sim.add_tfsf_source(f0=f0, bandwidth=.15, polarization=polarization, angle_deg=30.,
                            waveform="modulated_gaussian", margin=round(.006/h))
        sim.add_probe((at, 0., 0.), polarization)
        grid = sim.freeze_mesh()
        n = round(6e-9/float(grid.dt))
        y = np.asarray(sim.run(n_steps=n, compute_s_params=False).time_series)[:, 0]
        values.append(abs(np.exp(-2j*np.pi*f0*float(grid.dt)*np.arange(n)) @ y))
    return float(values[1]/values[0])


def test_oblique_wave_returns_from_the_declared_wall():
    assert oblique_reflection(.5e-3) == pytest.approx(1., abs=.01)


def test_method_b_names_the_wall_it_cannot_reach():
    sim = Simulation(freq_max=15e9, domain=(.050, .050, .004), dx=1e-3, cpml_layers=8,
                     boundary=BoundarySpec(x=Boundary("cpml", "pec"), y="cpml", z="periodic"))
    sim.add_tfsf_source(f0=8e9, polarization="ez", angle_deg=20., method="methodB", margin=5)
    sim.add_probe((.025, .025, .002), "ez")
    with pytest.raises(ValueError, match="x_hi.*metal Box"):
        sim.run(n_steps=5)
