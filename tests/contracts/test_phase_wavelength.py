"""The same scalar phase bound drives mesh choice and reporting."""

import numpy as np
import pytest

from rfx import Box, GaussianPulse, Simulation
from rfx.materials.debye import DebyePole
from rfx.materials.lorentz import lorentz_pole
from rfx.model.phase_resolution import phase_bound


def filled(fill, dx, freq_max=4.e9):
    s = Simulation(domain=(.012,)*3, freq_max=freq_max, dx=dx, boundary="pec")
    if isinstance(fill, dict):
        s.add_material("fill", **fill)
        fill = "fill"
    s.add(Box((0.,)*3, (.012,)*3), material=fill)
    s.add_source((.006,)*3, "ez", waveform=GaussianPulse(f0=2.e9))
    s.add_probe((.006,)*3, "ez")
    return s


@pytest.mark.parametrize("fill,n", [
    (dict(eps_r=9.), 3.),
    (dict(mu_r=9.), 3.),
    (dict(eps_r=4.9, debye_poles=[DebyePole(74.1,8.3e-12)]), 8.7536221),
    ("water_20c", 8.7859798),
    (dict(eps_r=5.6, debye_poles=[DebyePole(74.61,9.36e-12)]), 8.7859798),
])
def test_medium_grid_and_given_pitch_advisory(fill,n):
    s = filled(fill, None)
    h = float(s.freeze_mesh().dx)
    assert 299792458./(4.e9*n*h) >= 20
    s = filled(fill, .001)
    report = s.preflight()
    assert float(s.freeze_mesh().dx) == pytest.approx(.001)
    found = any(f.code == "mesh_resolution" and "cells per" in str(f) for f in report)
    assert found == (n > 8)
    scale = s.realized_geometry().cells_per_wavelength
    assert scale.medium == pytest.approx(299792458./(4.e9*n*.001), rel=2.e-6)


def test_phase_maximum_can_be_interior():
    f0 = 2.e9
    pole = lorentz_pole(20., 2*np.pi*f0, 2*np.pi*1.e6)
    bound = phase_bound(dict(eps_r=2., lorentz_poles=[pole]), 4.e9)
    w = 2*np.pi*np.array([f0-1.e6, f0, f0+1.e6, 4.e9])
    eps = 2 + pole.kappa/(pole.omega_0**2-w*w+2j*w*pole.delta)
    ratios = w*np.real(np.sqrt(eps))/(2*np.pi*4.e9)
    assert bound >= np.max(ratios) > 10*ratios[-1]


@pytest.mark.parametrize("sigma,pitch,warn", [
    (1000., .001, True),
    (100., .001, True),
    (100., .0005, False),
    (0., .001, False),
])
def test_skin_depth_is_a_separate_bulk_warning(sigma, pitch, warn):
    s = filled(dict(sigma=sigma), pitch, freq_max=8.e9)
    notices = [t for t in s.preflight() if "skin depth" in str(t)]
    assert len(notices) == int(warn)
    if warn:
        assert notices[0].code == "mesh_resolution"
        assert "add_wall_loss" in str(notices[0])
        assert "surface_impedance_f0" in str(notices[0])
        if sigma == 1000.:
            assert "0.178 cells" in str(notices[0])
    assert float(s.freeze_mesh().dx) == pytest.approx(pitch)


@pytest.mark.parametrize("count", [1, 3, 10])
def test_separated_resonances_bound_the_curve_locally(count):
    top = 4.e9
    poles = [lorentz_pole(.2*(3.e9/f)**2, 2*np.pi*f, 2*np.pi*f*.001)
             for f in np.linspace(2.1e9, 3.9e9, count)]
    bound = phase_bound(dict(eps_r=4., lorentz_poles=poles), top)
    x = np.linspace(0., 1., 200001)
    w = 2*np.pi*top*x
    eps = 4 + sum(p.kappa/(p.omega_0**2 - w*w + 2j*w*p.delta) for p in poles)
    peak = np.max(x*np.sqrt(eps).real)
    assert peak <= bound < 1.002*peak


@pytest.mark.parametrize("material", [
    dict(debye_poles=[DebyePole(.1, 8.e-12)]),
    dict(lorentz_poles=[lorentz_pole(.1, 2*np.pi*7.e9, 2*np.pi*1.e9)]),
])
def test_conducting_volume_with_poles_reports_skin_depth(material):
    s = filled(dict(material, sigma=1000., eps_r=2.), .001, freq_max=8.e9)
    assert any("skin depth" in str(n) and "178µm" in str(n) for n in s.preflight())


@pytest.mark.parametrize("split", [None, 0, 1, 2])
def test_only_surviving_conductors_set_the_mesh(split):
    from rfx import auto_configure
    d = (.04,) * 3
    volume = Box((0.,)*3, d)
    bodies = [(volume, "loss")]
    if split is None:
        bodies.append((Box((0.,)*3, d), "air"))
    else:
        mid = np.eye(3)[split] * .02
        bodies.extend([(Box((0.,)*3, tuple(d-mid)), "air"), (Box(tuple(mid), d), "air")])
    materials = {"loss": dict(sigma=1.e5)}

    def pitch(pairs):
        return auto_configure(pairs, (2.e9, 4.e9), materials, domain=d, boundary="pec").dx

    assert pitch(bodies) == pytest.approx(.003)
    assert pitch(bodies[:-1]) == pytest.approx(7.5e-6)
    assert pitch([bodies[0], (volume, "pec")]) == pytest.approx(7.5e-6)
    sim = Simulation(domain=d, freq_max=4e9, boundary="pec")
    sim.add_material("loss", **materials["loss"])
    for shape, name in bodies:
        sim.add(shape, material=name)
    with pytest.warns(UserWarning) as notices:
        assert sim.freeze_mesh().dx == pytest.approx(.04/14)
    assert not any("skin depth" in str(n) for n in sim.preflight())
    expected = 299792458./4e9/(.04/14)/np.sqrt(1.0006)
    assert sim.realized_geometry().cells_per_wavelength.medium == pytest.approx(expected, rel=1e-6)
    assert any(f"{expected:.2f} cells/λ" in str(w.message) for w in notices)


@pytest.mark.parametrize("kind", ["sphere", "x", "y", "z"])
def test_only_complete_round_covers_remove_a_conductor(kind):
    from rfx import Cylinder, Sphere, auto_configure

    def body(radius):
        center = np.full(3, .02)
        return Sphere(center, radius) if kind == "sphere" else Cylinder(center, radius, .02, kind)

    def pitch(radius):
        return auto_configure([(body(.01), "loss"), (body(radius), "air")],
                              (2.e9, 4.e9), {"loss": dict(sigma=1.e5)},
                              domain=(.04,) * 3, boundary="pec").dx

    assert pitch(.01) == pytest.approx(.003)
    assert pitch(.011) == pytest.approx(.003)
    assert pitch(.009) == pytest.approx(7.5e-6)


@pytest.mark.parametrize("relative", [False, True])
def test_explicit_pitch_preserves_observed_product_for_spatial_poles(relative):
    from rfx import auto_configure
    from rfx.errors import RfxRefusal
    from rfx.materials.lorentz import lorentz_pole_map
    w = 2*np.pi*3e9
    m = dict(eps_r=4., lorentz_poles=[lorentz_pole_map(lambda x, y, z: .1+x, w, w*.02, relative=relative)])
    shape = Box((.002,)*3, (.006,)*3)
    args = ([(shape, "slab")], (1.e9, 4.e9), {"slab": m})
    with pytest.raises(RfxRefusal, match="dx_override"):
        auto_configure(*args)
    cfg = auto_configure(*args, dx_override=.0005, boundary="pec", domain=(.008,)*3)
    assert cfg.dx == .0005 and cfg.cells_per_wavelength is None
    assert "unknown" in cfg.summary()
    sim = Simulation(**cfg.to_sim_kwargs())
    sim.add_material("slab", **m)
    sim.add(shape, material="slab")
    scale = sim.realized_geometry().cells_per_wavelength
    assert scale.max_eps_mu == 4.
    assert scale.medium is None and "spatial" in scale.error


@pytest.mark.parametrize("materials", [None, {}, {"custom": dict(mu_r=9.)}])
def test_plans_resolve_builtin_bodies_and_sheets(materials):
    from rfx import auto_configure
    d = (.04,)*3
    geometry = [(Box((0.,)*3, d), "water_20c"), (Box((0., 0., .0055), (.04, .04, .0055)), "pec")]
    plan = auto_configure(geometry, (2.e9, 4.e9), materials, domain=d, boundary="pec")
    assert plan.dx == pytest.approx(.0004)
    assert plan.cells_per_wavelength == pytest.approx(21.326055)
    assert min(abs(np.cumsum(plan.dz_profile)-.0055)) < 1.e-12
