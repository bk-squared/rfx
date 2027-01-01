"""A body solved as perfect metal leaves the medium around it alone: its own poles and chi3 act nowhere."""
import numpy as np
import pytest

from rfx import Box, DebyePole, LorentzPole, PolylineWire, Simulation, Sphere

BESIDE_SOLID = Box((.001, .001, .001), (.005, .008, .009))
BODIES = {
    "sheet": Box((.002, .002, .004), (.008, .008, .004)),
    "filament": PolylineWire(((.0055, .0055, .003), (.0055, .0055, .007)), 0.),
    "wire on a solid": PolylineWire(((.00546, .00546, .003), (.00546, .00546, .007)), 8.4e-5),
    "sphere": Sphere((.005, .005, .005), .0023),
}


@pytest.mark.parametrize("graded", [False, True])
@pytest.mark.parametrize("body", BODIES)
@pytest.mark.parametrize("medium", [
    dict(debye_poles=[DebyePole(delta_eps=10., tau=2e-12)]),
    dict(lorentz_poles=[LorentzPole(omega_0=6e10, delta=1e10, kappa=1e21)]),
    dict(chi3=1e-15),
], ids=["debye", "lorentz", "chi3"])
def test_the_medium_of_a_metal_acts_nowhere(body, medium, graded):
    def field(**own):
        options = dict(dz_profile=np.array([1., 1., .9, 1.1, 1., 1., 1., 1., 1., 1.]) * 1e-3) if graded else {}
        sim = Simulation(8e9, (.01,) * 3, dx=.001, boundary="pec", snap="declared", **options)
        if body == "wire on a solid":
            sim.add(BESIDE_SOLID, material="pec")
        sim.add_material("metal", sigma=5.8e7, **own)
        sim.add(BODIES[body], material="metal")
        sim.add_source((.0055, .006, .0085), "ex", amplitude_kind="current", waveform=lambda t: 1. * (t == 0.))
        for at, component in (((.0055, .006, .005), "ex"), ((.005, .005, .0045), "ez"), ((.0055, .006, .0085), "ex")):
            sim.add_probe(at, component)
        return np.asarray(sim.run(n_steps=40, compute_s_params=False, skip_preflight=True).time_series)

    alone = field()
    assert np.abs(alone[:, 1:]).max() > 0
    np.testing.assert_array_equal(field(**medium), alone)


@pytest.mark.parametrize("sigma,named", [(5.8e7, False), (0., True)])
def test_the_poles_of_a_metal_at_an_absorber_are_not_reported(sigma, named):
    sim = Simulation(8e9, (.012,) * 3, dx=.001, boundary="cpml", cpml_layers=8, snap="declared")
    sim.add_material("body", sigma=sigma, lorentz_poles=[LorentzPole(omega_0=2e10, delta=5e9, kappa=4e20)])
    sim.add(Box((.010, .003, .003), (.012, .009, .009)), material="body")
    assert ("dispersive_pole_at_absorber_face" in [issue.code for issue in sim.preflight()]) == named


def test_the_poles_of_a_metal_in_a_fine_region_do_not_move_the_echo_bound():
    def bound(**own):
        sim = Simulation(8e9, (.012,) * 3, dx=.001, boundary="pec", snap="declared")
        sim.add_refinement((.002, .010), ratio=2, validation="off")
        sim.add_material("metal", sigma=5.8e7, **own)
        sim.add(Box((.002, .002, .004), (.006, .009, .008)), material="metal")
        sim.add_source((.0075, .006, .006), "ex", amplitude_kind="current", waveform=lambda t: 1. * (t == 0.))
        sim.add_probe((.0075, .006, .006), "ex")
        return sim.run(n_steps=4, skip_preflight=True, compute_s_params=False).settling_echo_bound

    alone, own = bound(), bound(debye_poles=[DebyePole(delta_eps=10., tau=2e-12)], chi3=1e-15)
    assert alone.keys() == own.keys()
    for key, value in alone.items():
        np.testing.assert_array_equal(own[key], value)
