"""Face-centre admission and the retained legacy-node sampling contract."""
import jax
import jax.numpy as jnp
import numpy as np
import pytest

from rfx import Box, Simulation
from rfx._traced_refusal import TracedStructureRefusal
from rfx.core.jax_utils import is_tracer
from rfx.core.yee import FDTDState
from rfx.farfield import make_ntff_box
from rfx.measurement.farfield import NTFFBox, accumulate_ntff, init_ntff_data
from rfx.nonuniform import make_nonuniform_grid

NOMINAL = np.full(16, .001)
NOMINAL[7:9] = (.0011, .0009)


def _scene(profile, axis):
    sim = Simulation(
        freq_max=20e9, domain=(.016,) * 3, dx=.001,
        **{f"d{axis}_profile": profile}, nominal_profiles={axis: NOMINAL} if is_tracer(profile) else None,
        boundary="cpml", cpml_layers=3, dt=1e-12, dt_min_cell=.0008)
    sim.add(Box((.007,) * 3, (.009,) * 3), material="pec")
    sim.add_port((.005, .005, .005), component="ez", extent=.002)
    sim.add_ntff_box((.003,) * 3, (.013,) * 3, freqs=np.array([10e9]))
    return sim


def _forward(profile, axis):
    return _scene(profile, axis).forward(
        n_steps=2, checkpoint=False, skip_preflight=True)


@pytest.mark.parametrize("axis", "xyz")
@pytest.mark.parametrize("route", ["jvp", "grad"])
def test_forward_admits_traced_face_centre_ntff(axis, route):
    def loss(delta):
        profile = jnp.asarray(NOMINAL).at[7].add(delta).at[8].add(-delta)
        result = _forward(profile, axis)
        return jnp.sum(jnp.abs(result.ntff_data.x_lo))

    if route == "jvp":
        _, derivative = jax.jvp(loss, (jnp.float32(0.),), (jnp.float32(1.),))
    else:
        derivative = jax.grad(loss)(jnp.float32(0.))
    assert np.isfinite(derivative)


def test_concrete_profile_returns_ntff_data():
    result = _forward(NOMINAL, "x")
    assert result.ntff_data is not None
    assert result.ntff_box.face_centre
    for face in ("x_lo", "x_hi", "y_lo", "y_hi", "z_lo", "z_hi"):
        data = np.asarray(getattr(result.ntff_data, face))
        assert data.size > 0
        assert np.isfinite(data).all()


@pytest.mark.parametrize("axis", "xyz")
def test_jit_box_construction_admits_traced_face_centre_ntff(axis):
    def build(delta):
        profile = jnp.asarray(NOMINAL).at[7].add(delta).at[8].add(-delta)
        sim = _scene(profile, axis)
        profiles = {f"d{axis}_profile": profile}
        profiles.setdefault("dz_profile", np.full(16, .001))
        grid = make_nonuniform_grid(
            (.016, .016), dx=.001, cpml_layers=3,
            nominal_profiles={axis: NOMINAL}, **profiles)
        box = make_ntff_box(grid, *sim._ntff)
        return box.w_x_lo

    assert np.isfinite(jax.jit(build)(jnp.float32(0.)))


def test_node_box_accumulation_on_traced_graded_grid_matches_concrete():
    def accumulate(profile):
        grid = make_nonuniform_grid(
            (.016, .016), dx=.001, cpml_layers=3,
            dx_profile=profile, dz_profile=np.full(16, .001),
            nominal_profiles={"x": NOMINAL} if is_tracer(profile) else None,
            dt=1e-12, dt_min_cell=.0008)
        box = NTFFBox.from_grid(
            grid, i_lo=5, i_hi=10, j_lo=5, j_hi=10, k_lo=5, k_hi=10,
            freqs=jnp.asarray([10e9]), collocation="node")
        fields = jnp.ones((grid.nx, grid.ny, grid.nz)) * (profile[7] / .001)
        state = FDTDState(
            ex=fields, ey=fields, ez=fields, hx=fields, hy=fields,
            hz=fields, step=jnp.asarray(0, dtype=jnp.int32))
        data = accumulate_ntff(init_ntff_data(box), state, box, grid.dt, 0)
        return jnp.sum(jnp.abs(data.x_lo))

    profile = jnp.asarray(NOMINAL)
    direction = jnp.zeros_like(profile).at[7].set(.001).at[8].set(-.001)
    concrete = accumulate(profile)
    primal, tangent = jax.jvp(accumulate, (profile,), (direction,))
    assert np.isfinite(primal)
    assert np.isfinite(tangent)
    np.testing.assert_allclose(primal, concrete, rtol=1e-6, atol=0)


@pytest.mark.parametrize("route", ["dispatch", "jax"])
def test_node_transform_still_refuses_a_traced_graded_axis(route):
    from rfx.measurement.farfield import compute_far_field, compute_far_field_jax
    transform = compute_far_field if route == "dispatch" else compute_far_field_jax
    def objective(delta):
        profile = jnp.asarray(NOMINAL).at[7].add(delta)
        grid = make_nonuniform_grid((.016,.016),dx=.001,cpml_layers=3,
                 dx_profile=profile,dz_profile=np.full(16,.001),
                 nominal_profiles={"x":NOMINAL},dt=1e-12,dt_min_cell=.0008)
        box = NTFFBox.from_grid(grid,i_lo=5,i_hi=10,j_lo=5,j_hi=10,k_lo=5,k_hi=10,
                                freqs=jnp.asarray([10e9]),collocation="node")
        return jnp.sum(jnp.abs(transform(init_ntff_data(box),box,grid,
                                        np.array([0.,np.pi]),np.array([0.])).E_theta))
    with pytest.raises(TracedStructureRefusal,match="ntff:traced-graded-axis"):
        jax.jvp(objective,(jnp.float32(0),),(jnp.float32(1),))


@pytest.mark.parametrize("route", ["devices", "subgridded"])
def test_unsupported_traced_ntff_lanes_remain_named(route):
    from rfx.runners._admission import _refuse_ntff_traced_lane
    def objective(delta):
        sim = _scene(jnp.asarray(NOMINAL).at[7].add(delta),"x")
        if route == "subgridded":
            sim._refinement = {"ratio":2}
        _refuse_ntff_traced_lane(sim,distributed=route=="devices")
        return delta
    with pytest.raises(TracedStructureRefusal,match="ntff:traced-graded-axis"):
        jax.jvp(objective,(jnp.float32(0),),(jnp.float32(1),))


def test_numpy_postprocessing_on_a_tracer_has_a_named_refusal():
    from rfx.measurement.farfield import FarFieldResult, radiation_pattern
    def objective(x):
        ff = FarFieldResult(x*jnp.ones((1,2,1),dtype=jnp.complex64),
                            jnp.zeros((1,2,1)),np.array([0.,np.pi]),np.array([0.]),np.array([1e9]))
        return jnp.sum(radiation_pattern(ff))
    with pytest.raises(TracedStructureRefusal,match="ntff:numpy-postprocessing"):
        jax.jvp(objective,(jnp.float32(1),),(jnp.float32(1),))


@pytest.mark.parametrize("operation", [
    "radiation_pattern", "axial_ratio", "axial_ratio_dB", "polarization_tilt",
    "polarization_sense", "antenna_gain", "antenna_gain_dB", "antenna_efficiency",
    "half_power_beamwidth", "front_to_back_ratio", "plot_antenna_summary",
])
def test_numpy_ntff_readers_refuse_traced_fields(operation):
    from rfx import antenna
    from rfx.measurement import farfield

    function = getattr(farfield, operation, None) or getattr(antenna, operation)

    def objective(value):
        ff = farfield.FarFieldResult(
            value * jnp.ones((1, 3, 1), dtype=jnp.complex64),
            jnp.zeros((1, 3, 1)), np.array([0., np.pi/2, np.pi]),
            np.array([0.]), np.array([1e9]))
        kwargs = {"input_power": 1.} if operation == "antenna_efficiency" else {}
        return function(ff, **kwargs)

    with pytest.raises(TracedStructureRefusal, match="ntff:numpy-postprocessing"):
        jax.jvp(objective, (jnp.float32(1),), (jnp.float32(1),))


@pytest.mark.parametrize("operation", ["antenna_gain", "antenna_gain_dB", "antenna_efficiency"])
def test_numpy_antenna_readers_refuse_traced_input_power(operation):
    from rfx import antenna
    from rfx.measurement.farfield import FarFieldResult

    ff = FarFieldResult(np.ones((1, 3, 1), dtype=complex), np.zeros((1, 3, 1)),
                        np.array([0., np.pi/2, np.pi]), np.array([0.]), np.array([1e9]))
    with pytest.raises(TracedStructureRefusal, match="ntff:numpy-postprocessing"):
        jax.jvp(lambda value: getattr(antenna, operation)(ff, input_power=value),
                (jnp.float32(1),), (jnp.float32(1),))


def test_compute_rcs_refuses_traced_far_field_before_numpy(monkeypatch):
    from types import SimpleNamespace

    from rfx.core.yee import MaterialArrays
    from rfx.grid import Grid
    from rfx.measurement import rcs
    from rfx.measurement.farfield import FarFieldResult

    grid = Grid(freq_max=6e9, domain=(.05,)*3, dx=.0025, cpml_layers=8)
    ones = jnp.ones(grid.shape)
    materials = MaterialArrays(ones, jnp.zeros_like(ones), ones)
    monkeypatch.setattr(rcs, "run", lambda *args, **kwargs: SimpleNamespace(ntff_data=None))
    monkeypatch.setattr(rcs, "measure_normal_incident_spectrum", lambda *args, **kwargs: np.ones(1))

    def objective(value):
        monkeypatch.setattr(rcs, "compute_far_field", lambda *args, **kwargs: FarFieldResult(
            value*jnp.ones((1, 2, 1), dtype=jnp.complex64), jnp.zeros((1, 2, 1)),
            np.array([0., np.pi]), np.array([0.]), np.array([6e9])))
        return rcs.compute_rcs(grid, materials, 1, f0=6e9)

    with pytest.raises(TracedStructureRefusal, match="ntff:numpy-postprocessing: compute_rcs"):
        jax.jvp(objective, (jnp.float32(1),), (jnp.float32(1),))
    with pytest.raises(TracedStructureRefusal, match="compute_rcs requires concrete materials"):
        jax.jvp(lambda value: rcs.compute_rcs(grid, materials._replace(eps_r=value * ones), 1, f0=6e9),
                (jnp.float32(1),), (jnp.float32(1),))


@pytest.mark.parametrize("route", ["export", "constructor"])
def test_surface_host_readers_refuse_traced_face_data(route):
    from rfx.grid import Grid
    from rfx.measurement.ntff_surface import export_ntff_surface

    grid = Grid(freq_max=6e9, domain=(.02,)*3, dx=.002, cpml_layers=3)
    box = NTFFBox.from_grid(grid, i_lo=5, i_hi=10, j_lo=5, j_hi=10,
                            k_lo=5, k_hi=10, freqs=np.array([6e9]))
    data = init_ntff_data(box)
    concrete = export_ntff_surface(data, box, grid, dt=grid.dt, n_steps=1)

    def objective(value):
        if route == "export":
            return export_ntff_surface(data._replace(x_lo=data.x_lo*value), box, grid,
                                       dt=grid.dt, n_steps=1)
        from dataclasses import replace
        return replace(concrete, E_t=concrete.E_t*value)

    with pytest.raises(TracedStructureRefusal, match="numpy-postprocessing"):
        jax.jvp(objective, (jnp.float32(1),), (jnp.float32(1),))
