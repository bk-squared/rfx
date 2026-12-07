import jax
import jax.numpy as jnp
import numpy as np
import pytest

from rfx import Box, Simulation
from rfx._traced_check import traced_check
from rfx._traced_input_table import ROWS
from rfx._traced_inputs import TracedStaticInput, host_read


@pytest.mark.parametrize("owner,parameter", [(o, p) for o, p, state, _ in ROWS
                                              if state == "static"])
def test_static_host_read_refuses_jit(owner, parameter):
    with pytest.raises(TracedStaticInput, match=parameter):
        jax.jit(lambda value: host_read(((owner, parameter),), value))(1.)


@pytest.mark.parametrize("transform", [jax.jit, jax.grad])
def test_current_moment_frequency_entry_refusal(transform):
    from rfx.measurement.current_moments import monitor_for_simulation

    def run(freq):
        sim = Simulation(2e9, (.016, .016, .016), dx=.001,
                         boundary="cpml", cpml_layers=2)
        sim.add_current_moment_monitor((.003, .003, .003), (.012, .012, .012),
                                       .003, jnp.reshape(freq, (1,)))
        monitor_for_simulation(sim, sim._build_grid())
        return freq

    with pytest.raises(TracedStaticInput, match=r"freqs.*controls a count, choice or host threshold"):
        transform(run)(1e9)


@pytest.mark.parametrize("transform", [jax.jit, jax.grad])
def test_msl_line_uniformity(transform):
    from rfx.measurement.msl_planes import msl_line_permittivity

    def run(value):
        eps = jnp.ones((8, 6, 6)) * value
        return msl_line_permittivity(eps, port_name="p", direction="+x", i_feed=2,
                                     sign=1, n_probe_offset=2, j_centre=3, k_lo=1, k_hi=3)

    expected = 3. if transform is jax.jit else 1.
    np.testing.assert_allclose(transform(run)(3.), expected, rtol=1e-6)


def test_msl_nonuniform_line_refuses_inside_jit():
    from rfx.measurement.msl_planes import msl_line_permittivity

    def run(eps):
        return msl_line_permittivity(eps, port_name="p", direction="+x", i_feed=2,
                                     sign=1, n_probe_offset=2, j_centre=3, k_lo=1, k_hi=3)

    eps = np.ones((8, 6, 6), dtype=np.float32) * 3
    eps[3, 3, 1] = 4
    with pytest.raises(jax.errors.JaxRuntimeError, match="MSL port 'p'.*permittivity"):
        jax.jit(run)(jnp.asarray(eps)).block_until_ready()


@pytest.mark.parametrize("transform", [jax.jit, jax.grad,
                                        lambda f: lambda x: jax.jvp(f, (x,), (jnp.ones_like(x),))[0],
                                        lambda f: lambda x: jax.vmap(f)(x[None])],
                         ids=["jit", "grad", "jvp", "vmap"])
@pytest.mark.parametrize("declared", [False, True])
def test_film_on_traced_graded_mesh(transform, declared):
    from rfx.model.thin_conductors import admit_dc_film

    nominal = np.array([.0005, .0005, .0003, .0007, .0003, .0007, .0005, .0005])
    observed = []

    def run(profile):
        options = {"nominal_profiles": {"x": nominal}} if declared else {}
        sim = Simulation(12e9, (.004, .004, .004), dx=.0005,
                         dx_profile=profile, boundary="pec", cpml_layers=0, **options)
        film = admit_dc_film(Box((.0013, .001, .002), (.003, .003, .002)),
                             sim._build_nonuniform_grid(), snap="declared")
        observed.append(film.realized_area)
        return profile.sum()

    jax.block_until_ready(transform(run)(jnp.asarray(nominal)))
    if declared:
        assert observed[0] == pytest.approx(3.4e-6, rel=1e-6)
    else:
        assert observed[0] is None


def test_nominal_geometry_width_mismatch_refuses():
    from rfx.model.thin_conductors import admit_dc_film

    nominal = np.array([.0005, .0005, .0003, .0007, .0003, .0007, .0005, .0005])

    def run(profile):
        sim = Simulation(12e9, (.004, .004, .004), dx=.0005,
                         dx_profile=profile, nominal_profiles={"x": nominal},
                         boundary="pec", cpml_layers=0)
        admit_dc_film(Box((.0013, .001, .002), (.003, .003, .002)),
                      sim._build_nonuniform_grid(), snap="declared")
        return profile.sum()

    changed = np.array([.0005, .0005, .0004, .0006, .0003, .0007, .0005, .0005])
    with pytest.raises(jax.errors.JaxRuntimeError, match="nominal_profiles.*realized cell widths"):
        jax.jit(run)(jnp.asarray(changed)).block_until_ready()


def test_preflight_nominal_geometry_width_mismatch_refuses():
    nominal = np.array([.0005, .0005, .0003, .0007, .0003, .0007, .0005, .0005])

    def run(profile):
        sim = Simulation(12e9, (.004, .004, .004), dx=.0005,
                         dx_profile=profile, nominal_profiles={"x": nominal},
                         boundary="pec", cpml_layers=0)
        sim.add_material("metal", eps_r=1., sigma=1e10)
        sim.add(Box((.001, .001, .001), (.003, .003, .00125)), material="metal")
        sim.preflight(check_ntff=False, check_resolution=False)
        return profile.sum()

    changed = np.array([.0005, .0005, .0004, .0006, .0003, .0007, .0005, .0005])
    with pytest.raises(jax.errors.JaxRuntimeError, match="nominal_profiles.*realized cell widths"):
        jax.jit(run)(jnp.asarray(changed)).block_until_ready()


def test_traceable_host_read_is_not_judged_in_preflight():
    from rfx.preflight._common import PreflightReport
    from rfx.preflight._not_judged import judge_or_report, preflight_scope

    reports = []

    def run(value):
        sim = Simulation(12e9, (.004, .004, .004), dx=.0005, boundary="pec")
        report = PreflightReport()
        with preflight_scope(sim):
            judge_or_report("traceable check", lambda: host_read(
                (("Simulation.forward", "eps_override"),), value), report)
        reports.append(report)
        return value

    jax.jit(run)(1.)
    assert any(issue.code == "not_judged_traced" for issue in reports[0])


@pytest.mark.parametrize("transform", [jax.jit, jax.grad])
def test_distributed_traced_profile_refuses_before_steps(transform):
    from rfx._traced_refusal import TracedStructureRefusal

    devices = jax.devices("cpu")[:2]
    assert len(devices) == 2

    def run(profile):
        sim = Simulation(12e9, (.004, .004, .004), dx=.0005,
                         dz_profile=profile, boundary="pec", cpml_layers=0)
        return sim.forward(n_steps=1, distributed=True, devices=devices,
                           skip_preflight=True, checkpoint=False).time_series.sum()

    with pytest.raises(TracedStructureRefusal, match="graded multi-device solve with traced mesh"):
        transform(run)(jnp.full(8, .0005))


@pytest.mark.parametrize("transform", [jax.jit, jax.grad])
def test_flux_on_traced_axis_refuses_before_steps(transform):
    from rfx._traced_refusal import TracedStructureRefusal
    from rfx.measurement.flux_weights import grid_flux_monitor

    def run(profile):
        sim = Simulation(12e9, (.004, .004, .004), dx=.0005,
                         dz_profile=profile, boundary="pec", cpml_layers=0)
        grid_flux_monitor(sim._build_nonuniform_grid(), axis=0, index=2, freqs=np.array([1e9]))
        return profile.sum()

    with pytest.raises(TracedStructureRefusal, match="flux monitor on a mesh with traced cell widths"):
        transform(run)(jnp.full(8, .0005))


@pytest.mark.parametrize("declared", [False, True])
def test_preflight_pec_uses_declared_graded_mesh(declared):
    nominal = np.array([.0005, .0005, .0003, .0007, .0003, .0007, .0005, .0005])
    reports, nodes = [], []

    def run(profile):
        options = {"nominal_profiles": {"x": nominal}} if declared else {}
        sim = Simulation(12e9, (.004, .004, .004), dx=.0005,
                         dx_profile=profile, boundary="pec", cpml_layers=0, **options)
        sim.add_material("metal", eps_r=1., sigma=1e10)
        sim.add(Box((.001, .001, .001), (.003, .003, .00125)), material="metal")
        report = sim.preflight(check_ntff=False, check_resolution=False)
        reports.append(report)
        ctx = sim._campaign_ctx()
        nodes.append(None if ctx.nodes is None else ctx.nodes[0])
        return profile.sum()

    jax.block_until_ready(jax.jit(run)(jnp.asarray(nominal)))
    codes = [issue.code for issue in reports[0]]
    if declared:
        assert "campaign_statics_traced_mesh" not in codes
        np.testing.assert_allclose(nodes[0][:5], [0., .0005, .001, .0013, .002],
                                   rtol=1e-6, atol=1e-12)
    else:
        assert "campaign_statics_traced_mesh" in codes
        assert nodes[0] is None


@pytest.mark.parametrize("transform", [jax.jit, jax.grad])
def test_conformal_admission_uses_supplied_grid_with_traced_material(transform):
    from rfx.runners._admission import admit_conformal_floor

    concrete = Simulation(5e9, (.024, .009, .009), dx=.001, boundary="pec")
    grid = concrete._build_grid()

    def run(eps):
        sim = Simulation(5e9, (.024, .009, .009), boundary="pec")
        sim.add_material("dut", eps_r=eps)
        sim.add(Box((.010, 0., 0.), (.016, .009, .009)), material="dut")
        admit_conformal_floor(sim, "material_fit", grid=grid)
        return eps * eps

    expected = 4. if transform is jax.jit else 4.
    np.testing.assert_allclose(transform(run)(2.), expected)


@pytest.mark.parametrize("site", ["preflight", "film"])
@pytest.mark.parametrize("transform", [jax.jit, jax.grad])
def test_width_callback_reaches_host_at_member_site(monkeypatch, site, transform):
    seen = []

    def check(widths):
        seen.append(np.asarray(widths))

    if site == "preflight":
        from rfx.preflight.realization import _CampaignStaticsContext

        original = _CampaignStaticsContext._build

        def wrapped(context):
            traced_check("nominal mesh", "widths", check, context.sim._dz_profile)
            return original(context)

        monkeypatch.setattr(_CampaignStaticsContext, "_build", wrapped)
    else:
        from rfx.model import thin_conductors

        original = thin_conductors.dc_cell_mask

        def wrapped(shape, grid):
            traced_check("nominal mesh", "widths", check, grid.dz)
            return original(shape, grid)

        monkeypatch.setattr(thin_conductors, "dc_cell_mask", wrapped)

    def run(profile):
        sim = Simulation(12e9, (.004, .004, .004), dx=.0005,
                         dz_profile=profile, nominal_profiles={"z": np.full(8, .0005)},
                         boundary="pec", cpml_layers=0)
        if site == "preflight":
            with jax.ensure_compile_time_eval():
                _CampaignStaticsContext(sim)
        else:
            thin_conductors.admit_dc_film(
                Box((.001, .001, .002), (.003, .003, .002)), sim._build_nonuniform_grid())
        return profile.sum()

    result = transform(run)(jnp.full(8, .0005))
    jax.block_until_ready(result)
    assert seen
    np.testing.assert_allclose(seen[0][:8], np.full(8, .0005), rtol=1e-6)
