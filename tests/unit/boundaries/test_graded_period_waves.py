"""Plane waves, gradients, far fields and stops on unequal cells along a periodic axis."""
import warnings

import jax
import jax.numpy as jnp
import numpy as np
import pytest

from rfx import GaussianPulse, Simulation
from rfx.boundaries.spec import BoundarySpec
from tests._x64_compat import enable_x64
from tests.unit.boundaries.graded_period_scenes import (
    FREQS, MM, PERIOD, Scene, bodies, differences, ports, record, smooth_bodies)

OTHER = np.array([.6, .7, .9, 1.1, 1.3, 1.1, .8]) * MM


@pytest.fixture(autouse=True)
def _few_programs_kept():
    yield
    jax.clear_caches()


def _uneven(field):
    """Largest departure of a field from its mean over each yz plane."""
    field = np.asarray(field, dtype=np.float64)
    return float(np.max(np.abs(field - field.mean(axis=(1, 2), keepdims=True))))


@pytest.mark.parametrize("precision,bar", [("float32", 1e-6), ("float64", 1e-14)])
@pytest.mark.parametrize("polarization", ["ey", "ez"])
def test_a_plane_wave_in_an_empty_cell_stays_flat(polarization, precision, bar):
    """The wave crosses the cell; its fields across x then hold one value per plane and no other component."""
    with enable_x64(precision == "float64"):
        sim = Simulation(freq_max=30e9, domain=(.030, float(PERIOD.sum()), float(OTHER.sum())), dx=MM, cpml_layers=8,
                         boundary=BoundarySpec(x="cpml", y="periodic", z="periodic"), precision=precision,
                         dy_profile=PERIOD, dz_profile=OTHER)
        sim.add_tfsf_source(f0=15e9, bandwidth=.8, polarization=polarization, margin=3)
        sim.add_probe((.015, .002, .002), polarization)
        for y, z in ((0., 0.), (.0068, .0064), (.0035, 0.)):
            sim.add_probe((.015, y, z), polarization)
        result = sim.run(n_steps=170, skip_preflight=True)
        series = np.asarray(result.time_series, dtype=np.float64)
        state = {c: np.asarray(getattr(result.state, c), dtype=np.float64) for c in ("ex", "ey", "ez", "hx", "hy", "hz")}
    amplitude = float(np.max(np.abs(series)))
    assert amplitude > .5
    assert np.max(np.abs(state[polarization])) > .5 * amplitude, "the wave has left the cell"
    impedance = 376.73
    flat = {c: _uneven(v) * (impedance if c[0] == "h" else 1.) / amplitude for c, v in state.items()}
    flat["probes"] = float(np.max(np.abs(series - series[:, :1]))) / amplitude
    print(f"plane wave {polarization} {precision}: {max(flat.values()):.2e} of the amplitude")
    assert max(flat.values()) <= bar, flat


@pytest.mark.parametrize("axis", range(3), ids="xyz")
@pytest.mark.parametrize("scene", [ports, smooth_bodies], ids=lambda s: s.__name__)
def test_forward_of_a_shifted_model_is_the_same(scene, axis):
    with enable_x64():
        reference = record(scene, axis, 0, entry="forward")
        for shift in (3, 6):
            found = differences(reference, record(scene, axis, shift, entry="forward"))
            assert max(found.values()) <= 1e-12, (shift, found)


@pytest.mark.parametrize("axis", range(3), ids="xyz")
def test_gradient_by_permittivity_matches_its_difference(axis):
    """Ports and probes lie on and beside the seam; the direction is a random change of every cell."""
    with enable_x64():
        def model():
            s = Scene(axis, 6)
            ports(s)
            s.sim.add_probe(s.point(3, 5, 7), "e" + s.name(2))
            s.sim.add_probe(s.point(2, 5, 7), "e" + s.name(1))
            return s.sim

        shape = model()._build_nonuniform_grid().shape
        change = np.random.default_rng(3).uniform(-1, 1, shape)

        def read(scale):
            with warnings.catch_warnings():
                warnings.simplefilter("ignore")
                result = model().forward(n_steps=160, skip_preflight=True, port_s11_freqs=FREQS,
                                         eps_override=2. + scale * jnp.asarray(change))
            series = result.time_series
            return jnp.array([jnp.sum(series[:, 0]**2), jnp.sum(series[:, 1]**2),
                              jnp.sum(jnp.abs(result.s_params)**2)])

        slope = np.asarray(jax.jacrev(read)(0.))
        step = 1e-4
        solved = (np.asarray(read(step)) - np.asarray(read(-step))) / (2 * step)
    error = np.abs(slope - solved) / np.abs(solved)
    print("gradient", "xyz"[axis], "probes and S:", error)
    assert np.all(error <= 1e-6), (slope, solved)


def test_a_traced_mesh_across_an_unequal_period_has_its_own_derivative():
    """The up cells are traced; the seam of the period is closed on the compiled grid too."""
    with enable_x64():
        widths = np.array([1., 1., .9, .8, .8, .9, 1., 1.]) * MM

        def energy(profile, **declared):
            sim = Simulation(freq_max=30e9, domain=(.006, float(PERIOD.sum()), float(widths.sum())), dx=MM,
                             cpml_layers=0, precision="float64", dy_profile=PERIOD, dz_profile=profile, dt=8e-13,
                             dt_min_cell=.7 * MM, boundary=BoundarySpec(x="pec", y="periodic", z="pec"), **declared)
            sim.add_source((.003, 0., 3 * MM), "ex", amplitude_kind="current",
                           waveform=GaussianPulse(f0=15e9, bandwidth=.8))
            sim.add_probe((.002, float(PERIOD[:-1].sum()), 5 * MM), "ex")
            return 1e6 * jnp.sum(sim.forward(n_steps=200, skip_preflight=True).time_series**2)

        value, slope = jax.value_and_grad(lambda p: energy(p, nominal_profiles={"z": widths}))(jnp.asarray(widths))
        assert float(value) == pytest.approx(float(energy(widths)), rel=1e-12)
        for cell in (2, 4):
            step = np.zeros(len(widths))
            step[cell] = 1e-8
            solved = (float(energy(widths + step)) - float(energy(widths - step))) / 2e-8
            assert float(slope[cell]) == pytest.approx(solved, rel=1e-6)


@pytest.mark.parametrize("axis", range(3), ids="xyz")
def test_broadside_far_field_and_energy_stop_of_a_shifted_model(axis):
    """Straight up, the phase of a radiating cell does not depend on where the period begins."""
    from rfx.farfield import compute_far_field

    def solve(shift):
        s = Scene(axis, shift, side="cpml")
        bodies(s)
        corners = zip(*((0., s.length) if a == axis else
                        tuple(s.at(s.axes.index(a), n) for n in ((1, 7) if s.axes.index(a) == 1 else (1, 13)))
                        for a in range(3)))
        s.sim.add_ntff_box(*corners, freqs=FREQS)
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            result = s.sim.run(until_decay=1e-2, decay_max_steps=1200, decay_check_interval=20, skip_preflight=True)
            up = s.axes[2]
            theta, phi = (0. if up == 2 else np.pi / 2), (np.pi / 2 if up == 1 else 0.)
            far = compute_far_field(result.ntff_data, result.ntff_box, result.grid, np.array([theta]), np.array([phi]))
        return result.time_series.shape[0], np.stack([np.asarray(far.E_theta), np.asarray(far.E_phi)])

    with enable_x64():
        steps, field = solve(0)
        assert 100 < steps < 1200 and np.max(np.abs(field)) > 0
        for shift in (4, 5):
            again, other = solve(shift)
            assert again == steps
            assert np.max(np.abs(np.abs(other) - np.abs(field))) <= 1e-12 * np.max(np.abs(field))
