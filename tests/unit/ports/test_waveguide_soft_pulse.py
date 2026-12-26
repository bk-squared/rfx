"""A short incident table uses the Gaussian at the nominal aperture."""

import jax
import jax.numpy as jnp
import numpy as np
import pytest

import rfx
from rfx.core.yee import init_state


def _pulse(cfg, step, dt):
    delay = np.float32(cfg.src_t0)
    delta = np.float32(step) * np.float32(dt) - delay
    if abs(delta) > delay:
        return np.float32(0)
    phase = np.float32(2 * np.pi * cfg.src_fcen) * delta
    inverse_width = np.float32(1) / np.float32(cfg.src_tau)
    scaled = delta * inverse_width
    return np.cos(phase) * np.exp(-scaled * scaled)


@pytest.mark.parametrize("x64", [False, True])
@pytest.mark.parametrize("dtype", [jnp.float16, jnp.float32])
@pytest.mark.parametrize("direction,plane,x", [("+x", 24, .02032), ("-x", 96, .10160)])
def test_short_table_field_and_amplitude_tangent(x64, dtype, direction, plane, x):
    with jax.enable_x64(x64):
        grid = rfx.Simulation(
            freq_max=11e9, domain=(.12192, .02286, .01016), dx=.00127,
            boundary=dict(x="cpml", y="pec", z="pec"), cpml_layers=8,
            dx_profile=np.repeat([.00127, .001016, .00127], [32, 40, 32]),
        )._build_nonuniform_grid()
        port = rfx.WaveguidePort(
            plane, None, None, .02286, .01016, direction=direction,
            x_position=x, u_slice=(0, 18), v_slice=(0, 8),
        )
        cfg = rfx.init_waveguide_port(
            port, grid, jnp.asarray([9e9, 10e9, 11e9], jnp.float32),
            f0=10e9, bandwidth=.2, probe_offset=3, ref_offset=2,
            dft_total_steps=1, dt=float(grid.dt), field_dtype=dtype,
        )
        assert cfg.h_inc_table.shape == (1,)
        assert cfg.ez_profile.dtype == dtype
        state = init_state((grid.nx, grid.ny, grid.nz), field_dtype=dtype)
        state = state._replace(ez=jnp.full_like(state.ez, 2.0**-12))

        @jax.jit
        def apply(fields, step, amplitude):
            def electric(a):
                out = rfx.apply_waveguide_port_e(
                    fields, cfg._replace(src_amp=a), step, grid.dt, .00127,
                )
                return out.ey, out.ez
            return jax.jvp(electric, (amplitude,), (1.,))

        centre = round(cfg.src_t0 / grid.dt)
        for step in (0, centre, 3 * centre):
            fields, tangents = apply(state, jnp.int32(step), 1.)
            pulse = _pulse(cfg, step, grid.dt)
            for i, (initial, profile) in enumerate(((state.ey, cfg.ey_profile),
                                                    (state.ez, cfg.ez_profile))):
                change = np.zeros(initial.shape, np.float32)
                change[plane, :18, :8] = pulse * np.asarray(profile, np.float32)
                expected = np.asarray(initial, np.float32) + change
                for actual, target in ((fields[i], expected), (tangents[i], change)):
                    assert actual.dtype == dtype
                    rounded = target.astype(dtype).astype(np.float32)
                    tol = 9 * np.spacing(np.max(np.abs(rounded)))
                    np.testing.assert_allclose(actual, rounded, rtol=0, atol=tol)
                    np.testing.assert_array_equal(np.asarray(actual)[change == 0],
                                                  rounded[change == 0])
            assert np.count_nonzero(tangents[1]) == (17 * 8 if step != 3 * centre else 0)
