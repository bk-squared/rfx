"""Derivatives of declared numbers that forward() follows, against a central difference and the compiled call."""

import jax
import jax.numpy as jnp
import numpy as np
import pytest

from rfx import Box, DebyePole, GaussianPulse, LorentzPole, LorentzPoleMap, Simulation
from rfx._traced_inputs import TracedStaticInput
from rfx.sources.sources import CustomWaveform, CWSource, ModulatedGaussian
from tests._x64_compat import enable_x64

MM = 1e-3
BAND = np.asarray([6e9, 9e9])
PULSE = dict(f0=8e9, bandwidth=1.0)
LORENTZ = dict(omega_0=6e10, delta=3e9, kappa=4e21)
RLC_AT = (8 * MM, 6 * MM, 5 * MM)


def scene(waveform=None, **kwargs):
    sim = Simulation(**{**dict(domain=(16 * MM, 12 * MM, 12 * MM), dx=MM, freq_max=15e9, boundary="cpml",
                               cpml_layers=2, precision="float64", snap="declared"), **kwargs})
    sim.add_source((5 * MM, 6 * MM, 5 * MM), "ez", waveform=waveform or GaussianPulse(**PULSE), amplitude_kind="field")
    sim.add_probe((11 * MM, 6 * MM, 5 * MM), "ez")
    return sim


def record(sim, **kwargs):
    return sim.forward(n_steps=120, skip_preflight=True, **kwargs)


def body(**material):
    sim = scene()
    sim.add_material("m", **{**dict(eps_r=2.2), **material})
    sim.add(Box((6 * MM, 4 * MM, 4 * MM), (12 * MM, 8 * MM, 6 * MM)), material="m")
    return record(sim).time_series


def lumped(**values):
    sim = scene()
    sim.add_lumped_rlc(RLC_AT, "ez", **values)
    return record(sim).time_series


def film(**values):
    sim = scene()
    sim.add_thin_conductor(Box((6 * MM, 4 * MM, 5 * MM), (10 * MM, 8 * MM, 5 * MM)), **values)
    return record(sim).time_series


def wall(**values):
    sim = scene(boundary="pec")
    sim.add_wall_loss(**{**dict(sigma_bulk=5.8e4, f0=8e9, faces=("y_lo", "y_hi")), **values})
    return record(sim).time_series


def driven(waveform):
    return record(scene(waveform)).time_series


def monitored(declare, read):
    sim = scene()
    declare(sim)
    return read(record(sim))


def plane(scale):
    return monitored(lambda s: s.add_dft_plane_probe(axis="x", coordinate=10 * MM, component="ez",
                                                     freqs=scale * jnp.asarray(BAND), name="q"),
                     lambda r: r.dft_planes["q"].accumulator)


def flux(scale):
    return monitored(lambda s: s.add_flux_monitor(axis="x", coordinate=10 * MM, freqs=scale * jnp.asarray(BAND), name="q"),
                     lambda r: r.flux_monitors["q"].e1_dft)


def far(scale):
    return monitored(lambda s: s.add_ntff_box((4 * MM,) * 3, (12 * MM, 8 * MM, 8 * MM), freqs=scale * jnp.asarray(BAND)),
                     lambda r: jnp.concatenate([jnp.ravel(x) for x in jax.tree_util.tree_leaves(r.ntff_data)]))


def grid_override(name, background):
    def run(value):
        sim = scene()
        whole = jnp.full(sim._build_grid().shape, background).at[8:12, 6:10, 6:9].set(value)
        return record(sim, **{name: whole}).time_series
    return run


def box_override(name, **fixed):
    return lambda value: record(scene(), design_box=((7 * MM, 4 * MM, 4 * MM), (9 * MM, 6 * MM, 6 * MM)),
                                **{k: jnp.full((3, 3, 3), v) for k, v in {**fixed, name: value}.items()}).time_series


def oscillator_map(name, value):
    given = dict(omega_0=6e10, delta=lambda x, y, z: 3e9 * (1 + 50 * x), kappa=lambda x, y, z: 4e21 * (1 + 50 * x))
    given[name] = value if name == "omega_0" else lambda x, y, z: value * (1 + 50 * x)
    return body(lorentz_poles=[LorentzPoleMap(**given)])


def polarized(amplitude):
    sim = scene(CWSource(f0=8e9, amplitude=0.0))
    sim.add_polarized_source((5 * MM, 6 * MM, 5 * MM), polarization=(0.7, 1.0), amplitude_kind="field",
                             waveform=GaussianPulse(**PULSE, amplitude=amplitude))
    return record(sim).time_series


def widths(axis, entry="forward"):
    def run(value):
        cells = [MM] * (16 if axis == "dx_profile" else 12)
        cells[7], cells[8] = value, 2 * MM - value
        profile = jnp.stack(cells) if isinstance(value, jax.Array) else np.asarray(cells)
        return getattr(scene(**{axis: profile}), entry)(n_steps=120, skip_preflight=True).time_series
    return run


CASES = {
    **{f"map_{k}": (p, lambda v, k=k: oscillator_map(k, v)) for k, p in LORENTZ.items()},
    "polarized_amplitude": (1.3, polarized),
    **{f"{axis}_{entry}": (1.1 * MM, widths(axis, entry)) for axis in ("dx_profile", "dy_profile")
       for entry in ("forward", "run")},
    "mu_r": (1.4, lambda v: body(mu_r=v)),
    "chi3": (1e-3, lambda v: body(chi3=v)),
    "debye_delta_eps": (1.5, lambda v: body(debye_poles=[DebyePole(v, 1e-11)])),
    "debye_tau": (1e-11, lambda v: body(debye_poles=[DebyePole(1.5, v)])),
    **{f"lorentz_{k}": (p, lambda v, k=k: body(lorentz_poles=[LorentzPole(**{**LORENTZ, k: v})])) for k, p in LORENTZ.items()},
    "film_thickness": (35e-6, lambda v: film(sigma_bulk=1e3, thickness=v)),
    "sheet_f0": (8e9, lambda v: film(sigma_bulk=5.8e7, surface_impedance_f0=v)),
    "wall_sigma": (5.8e4, lambda v: wall(sigma_bulk=v)),
    "wall_f0": (8e9, lambda v: wall(f0=v)),
    "pulse_amplitude": (1.3, lambda v: driven(GaussianPulse(**PULSE, amplitude=v))),
    "pulse_cutoff": (3.0, lambda v: driven(GaussianPulse(**PULSE, cutoff=v))),
    "modulated_cutoff": (5.0, lambda v: driven(ModulatedGaussian(**PULSE, cutoff=v))),
    "cw_f0": (8e9, lambda v: driven(CWSource(f0=v))),
    "cw_amplitude": (1.3, lambda v: driven(CWSource(f0=8e9, amplitude=v))),
    "cw_ramp": (50.0, lambda v: driven(CWSource(f0=8e9, ramp_steps=v))),
    "custom_closure": (1.3, lambda v: driven(CustomWaveform(lambda t: v * jnp.exp(-((t - 1e-10) / 3e-11) ** 2)))),
    "plane_freqs": (1.0, plane),
    "flux_freqs": (1.0, flux),
    "far_field_freqs": (1.0, far),
    "sigma_override": (0.02, grid_override("sigma_override", 0.0)),
    "mu_r_override": (1.4, grid_override("mu_r_override", 1.0)),
    "pec_occupancy_override": (0.3, grid_override("pec_occupancy_override", 0.0)),
    "design_eps_override": (2.2, box_override("design_eps_override")),
    "design_sigma_override": (0.02, box_override("design_sigma_override", design_eps_override=2.2)),
    "design_occupancy_override": (0.3, box_override("design_occupancy_override")),
}
HIDDEN = {
    "sigma": (0.02, lambda v: body(sigma=v)),
    "R": (30.0, lambda v: lumped(R=v)),
    "L": (1e-9, lambda v: lumped(L=v)),
    "C": (2e-13, lambda v: lumped(C=v)),
    "film_sigma": (1e3, lambda v: film(sigma_bulk=v)),
}


@pytest.mark.parametrize("name", [*CASES, *HIDDEN])
def test_followed_input_meets_the_difference(name):
    point, run = {**CASES, **HIDDEN}[name]
    with enable_x64():
        value, tangent = jax.jvp(run, (jnp.asarray(point),), (jnp.asarray(1.0),))
        step = 1e-3 if name == "far_field_freqs" else 1e-4
        slope = (run(point * (1 + step)) - run(point * (1 - step))) / (2 * point * step)
        assert jnp.max(jnp.abs(slope)) * point > 1e-6 * jnp.max(jnp.abs(value))
        assert jnp.max(jnp.abs(tangent - slope)) <= 1e-4 * jnp.max(jnp.abs(slope))
        if name in CASES:
            compiled = jax.jit(run)(jnp.asarray(point))
            assert jnp.max(jnp.abs(compiled - value)) <= 9 * np.finfo(np.float32).eps * jnp.max(jnp.abs(value))


@pytest.mark.parametrize("name,route", [("sigma", "sigma_override"), *((k, "rlc_values_override") for k in "RLC")])
@pytest.mark.parametrize("transform", ["jit", "vmap"])
def test_a_value_that_picks_a_model_is_refused_under_jit(name, route, transform):
    point, run = HIDDEN[name]
    with enable_x64(), pytest.raises(TracedStaticInput, match=rf"{name}=\.\.\.\).*forward\({route}=\)"):
        jax.jit(run)(point) if transform == "jit" else jax.vmap(run)(jnp.full(2, point))


@pytest.mark.parametrize("name", ["eps_override", "sigma_override"])
def test_an_override_of_the_waveguide_calculator(name):
    def run(value):
        sim = Simulation(domain=(40 * MM, 20 * MM, 8 * MM), dx=MM, freq_max=12e9, cpml_layers=6,
                         boundary=dict(x="cpml", y="pec", z="pec"), precision="float64")
        for x, direction in ((8 * MM, "+x"), (32 * MM, "-x")):
            sim.add_waveguide_port(x, direction=direction, name=direction, f0=10.5e9, bandwidth=0.4,
                                   freqs=np.asarray([9e9, 11e9]), ref_offset=3, probe_offset=3)
        slab = jnp.zeros(sim._build_grid().shape).at[22:30].set(1.0)
        overrides = dict(eps_override=1 + 0.3 * slab, sigma_override=0.02 * slab)
        overrides[name] = 1 + value * slab if name == "eps_override" else value * slab
        s = sim.compute_waveguide_s_matrix(n_steps=300, skip_preflight=True, **overrides).s_params
        return jnp.stack([jnp.real(s), jnp.imag(s)])

    point = dict(eps_override=0.3, sigma_override=0.02)[name]
    with enable_x64():
        tangent = jax.jvp(run, (jnp.asarray(point),), (jnp.asarray(1.0),))[1]
        slope = (run(point * 1.001) - run(point * 0.999)) / (0.002 * point)
        assert jnp.max(jnp.abs(tangent - slope)) <= 1e-4 * jnp.max(jnp.abs(slope))


def test_a_hidden_conductivity_is_refused_on_a_graded_mesh():
    def run(sigma):
        sim = scene(dz_profile=np.r_[np.full(6, MM), 0.9 * MM, 1.1 * MM, np.full(4, MM)])
        sim.add_material("m", eps_r=2.2, sigma=sigma)
        sim.add(Box((6 * MM, 4 * MM, 4 * MM), (12 * MM, 8 * MM, 6 * MM)), material="m")
        return record(sim).time_series

    with enable_x64(), pytest.raises(TracedStaticInput, match=r"sigma=.*forward\(sigma_override=\)"):
        jax.jit(run)(0.02)


@pytest.mark.parametrize("via", [False, True], ids=["box", "via"])
@pytest.mark.parametrize("sigma", [1e6, 5.8e7])
def test_perfect_metal_refuses_inactive_conductivity(via, sigma):
    from rfx.geometry.via import Via

    def cells(value):
        sim = Simulation(domain=(0.012,) * 3, freq_max=10e9, dx=MM, boundary="pec")
        sim.add_material("metal", sigma=value)
        shape = (Via(center=(0.006, 0.006), drill_radius=MM, pad_radius=0.003, layers=[(0.003, 0.008)])
                 if via else Box((0.005, 0.005, 0.003), (0.007, 0.007, 0.008)))
        sim.add(shape, material="metal")
        return jnp.sum(sim._assemble_materials(sim._build_grid(), pec_sheets=[])[3], dtype=float)

    assert cells(sigma) == 20
    with pytest.raises(TracedStaticInput, match="add_material.*sigma=.*metal.*PEC"):
        jax.jvp(cells, (sigma,), (1.,))
    with pytest.raises(TracedStaticInput, match="add_material.*sigma=.*metal.*PEC"):
        jax.grad(cells)(sigma)


@pytest.mark.parametrize("key", ["eps_r", "mu_r", "sigma", "debye_poles", "lorentz_poles"])
def test_auto_mesh_names_the_traced_material_input(key):
    def pitch(value):
        sim = Simulation(domain=(0.008,) * 3, freq_max=15e9, boundary="pec")
        parameter = {"debye_poles": [DebyePole(value, 1.e-11)],
                     "lorentz_poles": [LorentzPole(**{**LORENTZ, "delta": value})]}.get(key, value)
        sim.add_material("slab", **{key: parameter})
        sim.add(Box((0.004, 0., 0.), (0.006, 0.008, 0.008)), material="slab")
        return sim._dx

    with pytest.raises(TracedStaticInput, match=rf"add_material.*{key}=.*slab.*dx="):
        jax.jit(jax.value_and_grad(pitch))(2.)
    with pytest.raises(TracedStaticInput, match=rf"add_material.*{key}=.*slab.*dx="):
        jax.jvp(pitch, (2.,), (1.,))


def automatic_mesh(name, value):
    sim = Simulation(domain=(9 * MM,) * 3, freq_max=15e9, boundary="pec", precision="float64",
                     snap="declared")
    if name == "chi3":
        sim.add_material("slab", eps_r=2., chi3=value)
        sim.add(Box((1.5 * MM, 0., 0.), (6 * MM, 9 * MM, 9 * MM)), material="slab")
    else:
        sim.add_thin_conductor(Box((1.5 * MM, 1.5 * MM, 4.5 * MM), (6 * MM, 6 * MM, 4.5 * MM)), sigma_bulk=value,
                               thickness=35e-6, surface_impedance_f0=8e9)
    sim.add_source((3 * MM, 4 * MM, 4 * MM), "ez", waveform=GaussianPulse(f0=8e9, bandwidth=.8, amplitude=300.),
                   amplitude_kind="field")
    sim.add_probe((5 * MM, 5 * MM, 3 * MM), "ez")
    return sim


@pytest.mark.parametrize("name, value", [("chi3", 1e-3), ("sigma_bulk", 5e7)])
def test_auto_mesh_follows_an_input_it_does_not_read(name, value):
    """The planner's mesh is the same for every value, so the derivative is that of the fixed mesh."""
    meshes = set()

    def run(value):
        sim = automatic_mesh(name, value)
        meshes.add((sim._dx, None if sim._dz_profile is None else tuple(sim._dz_profile)))
        return sim.forward(n_steps=100, skip_preflight=True, checkpoint=False).time_series

    with enable_x64():
        tangent = jax.jvp(run, (value,), (value,))[1]
        slope = (run(1.001 * value) - run(0.999 * value)) / 0.002
    assert len(meshes) == 1
    assert np.max(np.abs(slope)) > 0
    np.testing.assert_allclose(tangent, slope, rtol=0, atol=1e-4 * np.max(np.abs(slope)))


def test_auto_mesh_names_a_sheet_value_hidden_by_jit():
    with pytest.raises(TracedStaticInput, match=r"add_thin_conductor\(sigma_bulk=.*dx="):
        jax.jit(lambda value: automatic_mesh("sigma_bulk", value)._dx)(5e7)
