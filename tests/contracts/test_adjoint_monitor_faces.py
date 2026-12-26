"""Each face limits the samples read by the reciprocity adjoint."""
from types import SimpleNamespace

import jax
import jax.numpy as jnp
import numpy as np
import pytest

from rfx import Box, ModulatedGaussian, Simulation
from rfx.boundaries.spec import Boundary, BoundarySpec
from rfx.measurement.farfield import NTFFBox
from rfx.measurement.plan import field_channel
from rfx.stepping.adjoint_monitors import monitor_frequencies
from tests._x64_compat import enable_x64


def _plane(grid, axis, index, region, component="ez"):
    meta = (field_channel(component), axis, index, np.array([11e9]), region)
    ctx = SimpleNamespace(grid=grid, dt=grid.dt, dft_meta=(meta,),
                          use_cpml=True, use_ntff=False)
    return monitor_frequencies(ctx)


@pytest.mark.parametrize("axis", range(3))
@pytest.mark.parametrize("dx", [.0015, .001, .00075])
def test_rotated_guide_accepts_interior_e_and_h_crops(axis, dx):
    boundary = dict.fromkeys("xyz", "pec")
    boundary["xyz"[axis]] = "cpml"
    domain = tuple(np.roll((.060, .018, .012), axis))
    sim = Simulation(domain=domain, dx=dx, freq_max=14e9, boundary=boundary, cpml_layers=8)
    grid = sim._build_realized_grid()
    indices = grid.position_to_index(tuple(np.roll((.048, .009, .006), axis)))
    a, b = [idx for d, idx in enumerate(indices) if d != axis]
    for component in ("e" + "zxy"[axis], "h" + "yzx"[axis]):
        frequencies = _plane(grid, axis, indices[axis], (a, a + 1, b, b + 1), component)
        np.testing.assert_array_equal(frequencies, [11e9])


@pytest.fixture
def asymmetric_grid():
    boundary = BoundarySpec(
        x=Boundary("cpml", "cpml", lo_thickness=4, hi_thickness=7),
        y=Boundary("pec", "cpml", hi_thickness=6),
        z=Boundary("cpml", "pec", lo_thickness=5))
    sim = Simulation(domain=(.030,) * 3, dx=.0015, freq_max=14e9,
                     boundary=boundary, cpml_layers=10)
    grid = sim._build_realized_grid()
    assert grid.face_pads == (4, 7, 0, 6, 5, 0)
    assert grid.shape == (32, 27, 26)
    return grid


@pytest.mark.parametrize("axis", range(3))
def test_last_legal_plane_and_first_refused_sample_on_each_face(asymmetric_grid, axis):
    limits = [(5, 24), (2, 20), (6, 24)]
    start, stop = limits.pop(axis)
    (a, b), (c, d) = limits
    for index in (start, stop - 1):
        np.testing.assert_array_equal(_plane(asymmetric_grid, axis, index, (a, b, c, d)), [11e9])
    for index in (start - 2, start - 1, stop, stop + 1):
        with pytest.raises(NotImplementedError, match="interior monitor"):
            _plane(asymmetric_grid, axis, index, (a, b, c, d))
    for crop in (None, (a - 1, b, c, d), (a, b + 1, c, d),
                 (a, b, c - 1, d), (a, b, c, d + 1)):
        with pytest.raises(NotImplementedError, match="interior monitor"):
            _plane(asymmetric_grid, axis, start, crop)


def test_ntff_checks_all_face_reads_including_backward_halo(asymmetric_grid):
    grid = asymmetric_grid
    box = NTFFBox(6, 23, 3, 19, 7, 23, np.array([11e9]), face_centre=True)

    def admit(surface):
        return monitor_frequencies(SimpleNamespace(grid=grid, dt=grid.dt, dft_meta=(),
                                                  use_cpml=True, use_ntff=True, ntff=surface))

    np.testing.assert_array_equal(admit(box), [11e9])
    for axis in "ijk":
        low, high = f"{axis}_lo", f"{axis}_hi"
        edge = box._replace(**{low: getattr(box, low) - 1})
        np.testing.assert_array_equal(admit(edge._replace(face_centre=False)), [11e9])
        with pytest.raises(NotImplementedError, match="interior monitor"):
            admit(edge)
        for centred in (False, True):
            with pytest.raises(NotImplementedError, match="interior monitor"):
                admit(box._replace(face_centre=centred, **{high: getattr(box, high) + 1}))


def _lossy_guide(capacity, axis=0):
    def rotate(x, transverse):
        return tuple(np.roll((x, transverse, transverse), axis))

    normal = "xyz"[axis]
    component = "e" + "zxy"[axis]
    domain = rotate(.060, .030)
    ends = Boundary("cpml", "cpml", lo_thickness=8, hi_thickness=8)
    boundary = dict.fromkeys("xyz", "pec")
    boundary[normal] = ends
    sim = Simulation(domain=domain, dx=.0015, freq_max=14e9, precision="float64",
                     boundary=BoundarySpec(**boundary), cpml_layers=capacity)
    sim.add_material("bulk", eps_r=1.6, sigma=.16)
    sim.add(Box((0.,) * 3, domain), material="bulk")
    sim.add_source(rotate(.012, .015), component, amplitude_kind="field",
                   waveform=ModulatedGaussian(f0=11e9, bandwidth=.38))
    sim.add_probe(rotate(.048, .015), component)
    sim.add_dft_plane_probe(axis=normal, coordinate=.048, component=component, name="read",
                            region=(10, 11, 10, 11), freqs=jnp.array([11e9]))
    grid = sim._build_realized_grid()
    assert grid.shape == rotate(57, 21)
    assert grid.face_pads == tuple(np.roll((8, 8, 0, 0, 0, 0), 2 * axis))
    sim.preflight()
    bounds = (rotate(.0285, .0135), rotate(.0315, .0165))

    def response(p, steps, mode):
        return sim.forward(design_box=bounds,
                           design_eps_override=jnp.full((3, 3, 3), p), n_steps=steps,
                           checkpoint_segments=12, gradient=mode, skip_preflight=True)

    return response


def test_rotation_and_unused_cpml_capacity_preserve_settled_power_gradient():
    with enable_x64():
        original = _lossy_guide(8)

        @jax.jit
        def trace(p):
            result = original(p, 1440, "autodiff")
            return result.time_series[:, 0], result.dt

        def direct_power(p):
            ez, dt = trace(p)
            t = (np.arange(len(ez)) + 1) * float(dt)
            return abs(np.dot(np.asarray(ez), np.exp(-2j * np.pi * 11e9 * t))) ** 2

        def evaluate(response, steps, mode):
            def power(p):
                result = response(p, steps, mode)
                return abs(result.dft_planes["read"].accumulator[0, 0, 0] / result.dt) ** 2
            return jax.jit(jax.value_and_grad(power))(2.4)

        h = .0002
        fd = (direct_power(2.4 + h) - direct_power(2.4 - h)) / (2 * h)
        assert fd > 0
        value, reverse = evaluate(original, 1440, "autodiff")
        np.testing.assert_allclose(reverse, fd, rtol=1e-5)
        baseline = evaluate(original, 1440, "adjoint")
        np.testing.assert_allclose(baseline, (value, reverse), rtol=1e-5)
        for axis in range(3):
            spare = _lossy_guide(10, axis)
            measured = evaluate(spare, 1440, "adjoint")
            np.testing.assert_allclose(measured, baseline, rtol=1e-10)
            _, longer = evaluate(spare, 2280, "adjoint")
            np.testing.assert_allclose(longer, measured[1], rtol=.01)
            np.testing.assert_allclose(longer, fd, rtol=1e-5)
        _, intermediate = evaluate(original, 2160, "adjoint")
        np.testing.assert_allclose(intermediate, baseline[1], rtol=.01)
        np.testing.assert_allclose(intermediate, fd, rtol=1e-5)
