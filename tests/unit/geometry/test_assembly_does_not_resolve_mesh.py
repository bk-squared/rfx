"""Public material fits and frozen models retain their declared mesh."""
import sys

import numpy as np
import pytest

from rfx import Box, DebyePole, GaussianPulse, Simulation
from rfx.boundaries.spec import Boundary, BoundarySpec
from rfx.differentiable_material_fit import differentiable_material_fit
from rfx.errors import RfxRefusal
from rfx.material_fit import DebyeFitResult


def _conformal_walls():
    return BoundarySpec(x="cpml", y=Boundary(lo="pec", hi="pec", conformal=True), z="cpml")


def test_auto_mesh_material_fit_solves_the_mesh_of_its_first_model():
    """The fit's traced models are solved on the mesh planned for the starting material."""
    truth = DebyeFitResult(eps_inf=2.0, poles=[DebyePole(delta_eps=3.0, tau=50e-12)], fit_error=0.0)

    def fitted(**mesh):
        def factory(eps_inf, debye_poles, lorentz_poles):
            sim = Simulation(freq_max=5e9, domain=(0.024, 0.009, 0.009), **mesh)
            sim.add_material("dut", eps_r=eps_inf, debye_poles=debye_poles,
                             lorentz_poles=lorentz_poles)
            sim.add(Box((0.010, 0.0, 0.0), (0.016, 0.009, 0.009)), material="dut")
            sim.add_port((0.003, 0.004, 0.003), "ez", waveform=GaussianPulse(f0=3e9, bandwidth=0.5))
            sim.add_probe((0.020, 0.004, 0.003), "ez")
            sim.add_probe((0.007, 0.004, 0.003), "ez")
            return sim

        grid = factory(truth.eps_inf, truth.poles, []).freeze_mesh()
        fit = differentiable_material_fit(
            factory, np.zeros((1, 1, 5), complex), np.linspace(2e9, 4e9, 5),
            n_debye_poles=1, n_iterations=1, learning_rate=0.0,
            initial_guess=truth, verbose=False,
            normalization="reference_probe", reference_probe=1,
        )
        return grid, np.asarray(fit.final_s_params)

    grid, automatic = fitted()
    assert automatic.shape == (1, 1, 5) and np.isfinite(automatic).all()
    declared_grid, declared = fitted(dx=float(grid.dx))
    assert declared_grid.shape == grid.shape
    np.testing.assert_array_equal(automatic, declared)


def _cube(sim):
    """A 6 mm PEC cube filled with the fitted material, driven by one port."""
    sim.add(Box((0, 0, 0), (0.006,) * 3), material="dut")
    sim.add_port((0.0015, 0.003, 0.003), "ez", waveform=GaussianPulse(f0=9e9, bandwidth=0.8))
    sim.add_probe((0.0045, 0.003, 0.003), "ez")
    return sim


def _fit_once(factory, eps_inf):
    fit = differentiable_material_fit(
        factory, np.zeros((1, 1, 1), complex), np.array([9e9]), n_debye_poles=1, n_iterations=1,
        learning_rate=0.0, verbose=False,
        initial_guess=DebyeFitResult(eps_inf=eps_inf, poles=[DebyePole(delta_eps=0.5, tau=5e-12)], fit_error=0.0))
    return np.asarray(fit.final_s_params)


def test_a_second_fit_plans_its_own_mesh():
    """A factory that updates one simulation gets the mesh of each fit's starting material, as a fresh one does."""
    def factory(sim=None):
        def build(eps_inf, debye_poles, lorentz_poles):
            built = Simulation(freq_max=15e9, domain=(0.006,) * 3, boundary="pec") if sim is None else sim
            built.add_material("dut", eps_r=eps_inf, debye_poles=debye_poles, lorentz_poles=lorentz_poles)
            return _cube(built) if built._geometry == [] else built
        return build

    reused = Simulation(freq_max=15e9, domain=(0.006,) * 3, boundary="pec")
    first = _fit_once(factory(reused), 1.0)
    assert "_frozen_mesh" not in reused.__dict__
    np.testing.assert_array_equal(first, _fit_once(factory(), 1.0))
    np.testing.assert_array_equal(_fit_once(factory(reused), 4.0), _fit_once(factory(), 4.0))


def test_a_trial_model_with_another_mesh_is_refused():
    """The traced trial declares a graded z axis; the starting model declared equal cells."""
    def factory(eps_inf, debye_poles, lorentz_poles):
        graded = {} if isinstance(eps_inf, float) else {"dz_profile": np.array([0.0008, 0.0012] + [0.001] * 4)}
        sim = Simulation(freq_max=15e9, domain=(0.006,) * 3, boundary="pec", dx=0.001, **graded)
        sim.add_material("dut", eps_r=eps_inf, debye_poles=debye_poles, lorentz_poles=lorentz_poles)
        return _cube(sim)

    with pytest.raises(RfxRefusal, match="another .*dz_profile.*one mesh"):
        _fit_once(factory, 1.0)


def _frozen_model(domain):
    sim = Simulation(freq_max=5e9, domain=domain, dx=1.5e-3, boundary=_conformal_walls())
    sim.add_material("dut", eps_r=2.0)
    sim.add(Box((0.010, 0.0, 0.0), (0.016, 0.009, 0.009)), material="dut")
    sim.add_source((0.006, 0.003, 0.003), "ez", waveform=GaussianPulse(f0=3e9))
    sim.add_probe((0.0075, 0.003, 0.003), "ez")
    return sim


def test_frozen_domain_mutation_preserves_probe_record():
    """The y dimension is read through the frozen snapshot for conformal walls."""
    domain = [0.024, 0.009, 0.009]
    sim = _frozen_model(domain)
    sim.freeze_mesh()
    domain[2] = 0.050
    domain[1] = 0.006
    expected = _frozen_model((0.024, 0.009, 0.009)).run(n_steps=16)
    actual = sim.run(n_steps=16)
    a, b = np.asarray(actual.time_series), np.asarray(expected.time_series)
    assert np.isfinite(a).all() and np.isfinite(b).all()
    assert np.any(b), "frozen-domain reference probe record is zero"
    difference = float(np.max(np.abs(a - b)))
    print(f"frozen-domain: max_abs={difference:.12g}, bar=0 (byte equality), "
          f"peak={np.max(np.abs(b)):.12g}, steps=16, "
          f"expected_mesh={expected.grid.shape}, measured_mesh={actual.grid.shape}", file=sys.stderr)
    assert a.shape == b.shape and a.dtype == b.dtype and a.tobytes() == b.tobytes(), (
        f"caller domain mutation changed the frozen probe record: max_abs={difference}, bar=0")
