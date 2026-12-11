"""NTFF geometry refuses a traced interior window before time stepping."""
import jax
import jax.numpy as jnp
import numpy as np
import pytest

from rfx import Box, Simulation
from rfx._traced_refusal import TracedStructureRefusal
from rfx.core.jax_utils import is_tracer
from rfx.farfield import make_ntff_box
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
