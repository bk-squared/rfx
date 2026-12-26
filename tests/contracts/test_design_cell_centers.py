"""Filter and transfer designs on the material volumes of each realized mesh."""

import jax
import jax.numpy as jnp
import numpy as np
import pytest

import rfx


@pytest.mark.parametrize("axis", range(3))
def test_filtered_update_reflects_across_pec_cavity(axis):
    def rotate(point):
        return point[-axis:] + point[:-axis]

    def loss(result):
        a, b, c, d = result.time_series[0]
        return (a - .8)**2 + b**2 + (c - .8)**2 + d**2

    with jax.enable_x64():
        sim = rfx.Simulation(domain=rotate((.012, .006, .004)), dx=.001,
                             boundary="pec", freq_max=16e9, precision="float64")
        sim.add_material("fill", eps_r=4.)
        amplitude = 8.8541878128e-21 / sim.freeze_mesh().dt
        impulse = rfx.CustomWaveform(lambda t: jnp.where(t == 0., amplitude, 0.))
        component = ("ez", "ex", "ey")[axis]
        for x in (.001, .002, .011, .010):
            point = rotate((x, .003, .001))
            sim.add_source(point, component, waveform=impulse, amplitude_kind="current")
            sim.add_probe(point, component)
        region = rfx.TopologyDesignRegion(
            rotate((0., .002, .001)), rotate((.012, .003, .001)),
            material_bg="vacuum", material_fg="fill", filter_radius=.0025,
        )
        fit = rfx.topology_optimize(sim, region, loss, n_iterations=1, learning_rate=.4,
                                    jit=False, verbose=False)
        np.testing.assert_allclose(fit.history, [.64], rtol=0, atol=1e-12)
        for field in (fit.density, fit.density_projected, fit.eps_design):
            assert field.shape == rotate((12, 2, 1))
            assert np.ptp(np.asarray(field)) > .01
            np.testing.assert_allclose(field, np.flip(field, axis), rtol=0, atol=1e-12)


def test_filter_diameter_distinguishes_periodic_wall_and_padded_faces():
    sim = rfx.Simulation(domain=(.006,) * 3, dx=.001, freq_max=10e9,
                         boundary=dict(x="periodic", y="pec", z="cpml"), cpml_layers=2)

    def start(y, density=None):
        region = rfx.TopologyDesignRegion((0., y, 0.), (.006,) * 3, min_feature_size=.003)
        return rfx.topology_optimize(sim, region, lambda result: 0., init_density=density,
                                     n_iterations=0, skip_preflight=True, verbose=False)

    shape = (6, 6, 7)
    fit = start(0., jnp.full(shape, .4, dtype=jnp.float32))
    assert fit.pec_occupancy_design.shape == shape
    with pytest.raises(ValueError, match="init_density must match"):
        start(0., jnp.full((6, 7, 7), .4))
    with pytest.raises(ValueError, match="no material cell along y"):
        start(.006)


def test_progressive_pec_guide_transfers_cell_centers_without_wall_storage():
    def guide(h):
        sim = rfx.Simulation(domain=(.012, h, h), dx=h, freq_max=15e9, precision="float64",
                             boundary=dict(x="pec", y="periodic", z="periodic"))
        impulse = rfx.CustomWaveform(lambda t: jnp.where(t == 0., 1., 0.))
        for x in (.001, .011):
            sim.add_source((x, 0., 0.), "ez", amplitude_kind="field", waveform=impulse)
            sim.add_probe((x, 0., 0.), "ez")
        return sim

    def loss(result):
        return jnp.sum((result.time_series[1] - .95)**2)

    with jax.enable_x64():
        region = rfx.DesignRegion((0.,) * 3, (.012, 0., 0.), eps_range=(1., 7.))
        stages = [rfx.ProgressiveStage(dx=h, n_iters=1, n_steps=2, lr=.4)
                  for h in (.001, .0005)]
        initial = jnp.zeros((13, 1, 1), dtype=jnp.float32).at[-1].set(6.)
        result = rfx.progressive_optimize(guide, region, loss, stages, init_latent=initial,
                                          verbose=False)
        coarse, fine = result.stages
        assert coarse.latent.shape == (13, 1, 1)
        assert fine.latent.shape == (25, 1, 1)
        curl = 2 * .99**2 / 3
        grad = (1 - curl / 4 - .95) * curl * 1.5 / 4**2
        step = -.4 * grad / (abs(grad) + 1e-8)
        np.testing.assert_allclose(np.asarray(fine.latent)[[3, 4, -1], 0, 0],
                                   step * np.array([.75, .25, 1.]),
                                   rtol=0, atol=9 * np.spacing(np.float32(step)))
        eps = np.asarray(fine.eps_design[:-1, 0, 0])
        np.testing.assert_allclose(eps, eps[::-1], rtol=0, atol=9 * np.spacing(eps.max()))
        replay = guide(.0005).forward(eps_override=fine.eps_design, n_steps=60)
        left, right = np.asarray(replay.time_series).T
        assert left[0] == 1.
        np.testing.assert_allclose(left, right, rtol=0, atol=1e-4 * np.max(np.abs(left)))


def test_equal_shape_can_gain_material_cells_on_all_three_axes():
    def cube(h):
        return rfx.Simulation(domain=(.012,) * 3, dx=h, boundary="pec", freq_max=10e9)

    region = rfx.DesignRegion((.0104,) * 3, (.0116,) * 3)
    stages = [rfx.ProgressiveStage(dx=h, n_iters=0) for h in (.001, .0005)]
    initial = jnp.full((3,) * 3, 6., dtype=jnp.float32)
    initial = initial.at[:2, :2, :2].set(jnp.arange(8, dtype=jnp.float32).reshape((2,) * 3))
    result = rfx.progressive_optimize(cube, region, lambda r: 0., stages, init_latent=initial,
                                      skip_preflight=True, verbose=False)
    i, j, k = np.indices((3,) * 3)
    fraction = np.array([.25, .75, 1.])
    expected = 4 * fraction[i] + 2 * fraction[j] + fraction[k]
    np.testing.assert_allclose(result.final_latent, expected, rtol=0, atol=1e-6)


@pytest.mark.parametrize("method", ["linear", "nearest", "cubic"])
def test_interior_step_stays_at_eight_mm(method):
    def box(h):
        return rfx.Simulation(domain=(.014, .006, .005), dx=h, boundary="pec", freq_max=10e9)

    region = rfx.DesignRegion((.004, .003, .002), (.010, .003, .002))
    stages = [rfx.ProgressiveStage(dx=h, n_iters=0) for h in (.001, .0005)]
    initial = jnp.array([-1.] * 4 + [1.] * 3, dtype=jnp.float32)[:, None, None]
    result = rfx.progressive_optimize(
        box, region, lambda r: 0., stages, init_latent=initial, interp_method=method,
        skip_preflight=True, verbose=False,
    )
    assert result.stages[0].latent.shape == (7, 1, 1)
    assert result.final_latent.shape == (13, 1, 1)
    line = np.asarray(result.final_latent[:, 0, 0])
    left, = np.flatnonzero((line[:-1] < 0) & (line[1:] >= 0))
    fraction = -line[left] / (line[left + 1] - line[left])
    crossing_mm = 4.25 + .5 * (left + fraction)
    assert crossing_mm == pytest.approx(8., abs=.01)
    np.testing.assert_array_equal(line[[0, -1]], [-1., 1.])


def test_equal_length_graded_transfer_uses_both_width_profiles():
    old, new = np.ones(12), np.ones(12)
    old[4:6] = [1.2, .8]
    new[2:4] = [.8, 1.2]
    new[9:11] = [1.2, .8]

    def box(h):
        widths = old if h == .001 else new
        return rfx.Simulation(domain=(.012,) * 3, dx=h, boundary="pec", freq_max=10e9,
                              dz_profile=.001 * widths)

    region = rfx.DesignRegion((.004, .004, .002), (.004, .004, .009))
    stages = [rfx.ProgressiveStage(dx=h, n_iters=0) for h in (.001, .0005)]
    initial = jnp.arange(8, dtype=jnp.float32)[None, None, :]
    result = rfx.progressive_optimize(box, region, lambda r: 0., stages, init_latent=initial,
                                      skip_preflight=True, verbose=False)
    coarse_mm = (np.cumsum(old) - .5 * old)[2:10]
    fine_mm = (np.cumsum(new) - .5 * new)[2:10]
    expected = np.interp(fine_mm, coarse_mm, np.arange(8))
    assert result.final_latent.shape == (1, 1, 8)
    np.testing.assert_allclose(result.final_latent[0, 0], expected, rtol=0, atol=1e-6)


def test_periodic_full_width_keeps_last_material_cell():
    def box(h):
        return rfx.Simulation(domain=(.008,) * 3, dx=h, freq_max=10e9,
                              boundary=dict(x="periodic", y="pec", z="pec"))

    region = rfx.DesignRegion((0., .004, .004), (.008, .004, .004))
    stages = [rfx.ProgressiveStage(dx=h, n_iters=0) for h in (.001, .0005)]
    initial = jnp.arange(8, dtype=jnp.float32)[:, None, None]
    result = rfx.progressive_optimize(box, region, lambda r: 0., stages, init_latent=initial,
                                      skip_preflight=True, verbose=False)
    expected = np.clip(.5 * np.arange(16) - .25, 0., 7.)
    np.testing.assert_allclose(result.final_latent[:, 0, 0], expected, rtol=0, atol=1e-6)
