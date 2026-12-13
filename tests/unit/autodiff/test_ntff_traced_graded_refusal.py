"""NTFF geometry refuses a traced interior window before time stepping."""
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
def test_forward_refuses_traced_ntff(axis, route):
    def loss(delta):
        profile = jnp.asarray(NOMINAL).at[7].add(delta).at[8].add(-delta)
        result = _forward(profile, axis)
        return jnp.sum(jnp.abs(result.ntff_data.x_lo))

    with pytest.raises(TracedStructureRefusal, match="ntff:traced-graded-axis"):
        if route == "jvp":
            jax.jvp(loss, (jnp.float32(0.),), (jnp.float32(1.),))
        else:
            jax.grad(loss)(jnp.float32(0.))


def test_concrete_profile_returns_ntff_data():
    result = _forward(NOMINAL, "x")
    assert result.ntff_data is not None
    assert result.ntff_box.face_centre
    for face in ("x_lo", "x_hi", "y_lo", "y_hi", "z_lo", "z_hi"):
        data = np.asarray(getattr(result.ntff_data, face))
        assert data.size > 0
        assert np.isfinite(data).all()


@pytest.mark.parametrize("axis", "xyz")
def test_jit_box_construction_refuses_traced_ntff(axis):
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

    with pytest.raises(TracedStructureRefusal, match="ntff:traced-graded-axis"):
        jax.jit(build)(jnp.float32(0.))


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
