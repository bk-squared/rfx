"""A traced conductivity never crosses into metal: beside a metal, on both meshes and with cut walls."""

import jax
import jax.numpy as jnp
import numpy as np
import pytest

from rfx import Box, GaussianPulse, Simulation
from rfx._traced_inputs import TracedStaticInput
from rfx.boundaries.spec import Boundary, BoundarySpec
from rfx.core.yee import EPS_0
from rfx.geometry.csg import PolylineWire
from rfx.measurement.energy_windows import _validate_label
from rfx.model.materials import assemble_cells, with_components
from tests._x64_compat import enable_x64

MM = 1e-3
LIMIT = 1e6
BELOW = 999999.9375
AT_OR_ABOVE = [1000000., 1000000.0625, 58000000.]
DZ = np.array([1.] * 4 + [.8] * 5 + [1.] * 4) * MM
BODY = Box((2 * MM,) * 3, (9 * MM,) * 3)
METAL = Box((7 * MM, 2 * MM, 2 * MM), (10 * MM, 5 * MM, 5 * MM))
REFUSED = r"add_material\(sigma=\.\.\.\) for 'body'"
SCENES = [(kind, order) for kind in ("uniform", "graded", "fitted_wall", "cut_cells")
          for order in ("body_first", "metal_first")]
scenes = pytest.mark.parametrize("kind,order", SCENES, ids=["-".join(s) for s in SCENES])


def empty(kind, precision="float32"):
    walls = BoundarySpec(x=Boundary("pec", "pec", conformal=True), y="pec", z="pec")
    fitted = kind == "fitted_wall"
    sim = Simulation(freq_max=20e9, domain=((12.3 if fitted else 12) * MM, 12 * MM, 12 * MM), dx=MM,
                     snap="declared", precision=precision, boundary=walls if fitted else "pec",
                     **({"dz_profile": DZ} if kind == "graded" else {}))
    sim.add_source((3 * MM, 4 * MM, 11 * MM), "ez", waveform=GaussianPulse(f0=10e9, bandwidth=.8),
                   amplitude_kind="current")
    sim.add_probe((11 * MM, 6 * MM, 6 * MM), "ez")
    sim.add_probe((4 * MM, 7 * MM, 9 * MM), "ex")
    return sim


def model(kind, order, sigma, precision="float32"):
    sim = empty(kind, precision)
    sim.add_material("body", eps_r=2., sigma=sigma)
    sim.add_material("metal", sigma=5.8e7)
    parts = [(BODY, "body"), (METAL, "metal")]
    for shape, name in parts if order == "body_first" else parts[::-1]:
        sim.add(shape, material=name)
    return sim


def solve(sim, kind, steps, **inputs):
    if kind == "cut_cells":
        return sim.run(n_steps=steps, skip_preflight=True, compute_s_params=False, conformal_pec=True).time_series
    return sim.forward(n_steps=steps, skip_preflight=True, **inputs).time_series


def record(kind, order, steps=20, precision="float32"):
    return lambda sigma: solve(model(kind, order, sigma, precision), kind, steps)


def realized(kind, order):
    def read(sigma):
        sim = model(kind, order, sigma)
        grid = sim._build_realized_grid()
        cells, _, _, metal, *_ = assemble_cells(sim, grid, pec_sheets=[], pec_wires=[])
        parts = with_components(cells, grid, periodic=(False,) * 3).components
        update = []
        for eps, loss in zip(parts.eps_update, parts.sigma_update):
            half = loss * grid.dt / (2 * eps * EPS_0)
            update += [(1 - half) / (1 + half), grid.dt / (eps * EPS_0) / (1 + half)]
        return (cells.eps_r, cells.sigma, update), metal
    return read


def in_double(kind, order, sigma, steps=20):
    """The plain, forward and reverse records of one model in float64, which hold the same numbers."""
    with enable_x64():
        call, at = record(kind, order, steps, "float64"), jnp.asarray(sigma)
        plain = np.asarray(call(sigma))
        assert plain.dtype == np.float64
        forward = jax.jvp(call, (at,), (jnp.ones_like(at),))[0]
        _, reverse = jax.grad(lambda x: (lambda y: (jnp.sum(y ** 2), y))(call(x)), has_aux=True)(at)
        for followed in (forward, reverse):
            assert np.all(np.max(np.abs(followed - plain), axis=0) <= 1e-12 * np.max(np.abs(plain), axis=0))
    return plain


def within_rounding(actual, exact):
    """A float32 record against its float64 one, per probe.

    What a source adds to a probe passes one H and one E update a step. An H update rounds it at most 10 times: the
    difference, its division by the width, the curl, the product and the sum, and five roundings in dt, the width and
    dt/mu. An E update rounds it at most 15 times: the same five operations and ten roundings in its coefficients.
    Each is at most 2**-24 of the value. The sum bounds a record whose contributions do not cancel.
    """
    actual, exact = np.asarray(actual), np.asarray(exact)
    assert actual.dtype == np.float32 and actual.shape == exact.shape
    peak = np.max(np.abs(exact), axis=0)
    assert np.all(peak > 0)
    assert np.all(np.max(np.abs(actual - exact), axis=0) <= len(exact) * (10 + 15) * 2. ** -24 * peak)


def within_nine_spacings(actual, expected):
    actual, expected = np.asarray(actual), np.asarray(expected)
    peak = np.max(np.abs(expected))
    assert peak > 0
    np.testing.assert_allclose(actual, expected, rtol=0, atol=9 * np.spacing(np.float32(peak)))


@scenes
def test_one_compiled_or_batched_call_is_refused_at_every_value(kind, order):
    call = record(kind, order, steps=1)
    jax.jvp(call, (jnp.float32(.02),), (jnp.float32(1.),))
    compiled, batched = jax.jit(call), jax.vmap(call)
    for sigma in (.02, LIMIT, .02):
        with pytest.raises(TracedStaticInput, match=REFUSED):
            compiled(jnp.float32(sigma))
    for lanes in ([.02, LIMIT], [LIMIT, .02], [.02, .04]):
        with pytest.raises(TracedStaticInput, match=REFUSED):
            batched(jnp.array(lanes, jnp.float32))


@scenes
def test_the_metal_limit_in_float32(kind, order):
    read, call = realized(kind, order), record(kind, order, steps=1)
    (_, loss, _), beside = read(BELOW)
    assert np.max(loss) == np.float32(BELOW)
    tangent = jax.jvp(read, (jnp.float32(BELOW),), (jnp.float32(1.),), has_aux=True)[1]
    assert np.max(tangent[1]) == 1.
    for sigma in AT_OR_ABOVE:
        (_, loss, _), metal = read(sigma)
        assert np.max(loss) == 0.
        assert np.sum(metal) > np.sum(beside)
        with pytest.raises(TracedStaticInput, match=f"{REFUSED} is traced at or above"):
            jax.jvp(call, (jnp.float32(sigma),), (jnp.float32(1.),))
        with pytest.raises(TracedStaticInput, match=f"{REFUSED} is traced at or above"):
            jax.grad(lambda x: jnp.sum(call(x)))(jnp.float32(sigma))


@pytest.mark.parametrize("sigma", [.02, .04])
@scenes
def test_a_lossy_body_beside_metal_is_the_concrete_model(kind, order, sigma):
    read, call = realized(kind, order), record(kind, order)
    arrays, metal = read(sigma)
    traced, slopes, traced_metal = jax.jvp(read, (jnp.float32(sigma),), (jnp.float32(1.),), has_aux=True)
    np.testing.assert_array_equal(traced_metal, metal)
    jax.tree.map(within_nine_spacings, traced, arrays)
    assert all(np.any(slope) for slope in slopes[2])

    reference = np.asarray(call(sigma))
    primal, tangent = jax.jvp(call, (jnp.float32(sigma),), (jnp.float32(1.),))

    def energy(x):
        y = call(x)
        return jnp.sum((y / np.max(np.abs(reference))) ** 2), y

    slope, reverse = jax.grad(energy, has_aux=True)(jnp.float32(sigma))
    exact = in_double(kind, order, sigma)
    for followed in (reference, primal, reverse):
        within_rounding(followed, exact)
    scale = np.max(np.abs(reference)) ** 2
    pushed = 2 * np.sum(np.asarray(primal, float) * np.asarray(tangent, float)) / scale
    assert np.isfinite(pushed) and pushed != 0
    assert float(slope) == pytest.approx(pushed, rel=1e-4)
    np.testing.assert_array_equal(call(sigma), reference)


@pytest.mark.parametrize("kind", ["graded", "fitted_wall", "cut_cells"])
def test_the_slope_beside_metal_meets_the_difference(kind):
    with enable_x64():
        call = record(kind, "body_first", 60, "float64")
        sigma = .02
        value, tangent = jax.jvp(call, (jnp.asarray(sigma),), (jnp.asarray(1.),))
        plain = call(sigma)
        assert np.max(np.abs(value - plain)) <= 1e-12 * np.max(np.abs(plain))
        slope = (call(sigma * 1.0001) - call(sigma * .9999)) / (.0002 * sigma)
        assert np.max(np.abs(slope)) * sigma > 1e-6 * np.max(np.abs(plain))
        assert np.max(np.abs(tangent - slope)) <= 1e-4 * np.max(np.abs(slope))


@pytest.mark.parametrize("sigma", AT_OR_ABOVE)
@pytest.mark.parametrize("shape", [
    PolylineWire(((3 * MM, 6 * MM, 6 * MM), (8 * MM, 6 * MM, 6 * MM)), radius=0.),
    Box((3 * MM, 3 * MM, 6 * MM), (8 * MM, 8 * MM, 6 * MM)),
], ids=["wire", "flat_box"])
def test_a_shape_only_metal_can_have_refuses_a_traced_conductivity(shape, sigma):
    def call(value):
        sim = empty("uniform")
        sim.add_material("body", sigma=value)
        sim.add(shape, material="body")
        return solve(sim, "uniform", 1)

    assert np.all(np.isfinite(call(sigma)))
    with pytest.raises(TracedStaticInput, match=f"{REFUSED} is traced at or above"):
        jax.jvp(call, (jnp.float32(sigma),), (jnp.float32(1.),))


@pytest.mark.parametrize("kind", ["uniform", "graded"])
def test_one_compiled_override_crosses_the_limit_without_becoming_metal(kind):
    def call(sigma):
        sim = model(kind, "body_first", .5, "float64")
        whole = jnp.zeros(sim._build_realized_grid().shape).at[4:7, 4:7, 4:7].set(sigma)
        return solve(sim, kind, 60, sigma_override=whole)

    with enable_x64():
        values = (.02, LIMIT)
        plain = [np.asarray(call(value)) for value in values]
        assert np.max(np.abs(plain[0] - plain[1])) > 1e-6 * np.max(np.abs(plain[0]))
        compiled, batched = jax.jit(call), jax.vmap(call)
        results = [[compiled(jnp.asarray(value)) for value in values], batched(jnp.array(values)),
                   batched(jnp.array(values[::-1]))[::-1]]
        for rows in results:
            for row, expected in zip(rows, plain, strict=True):
                assert np.max(np.abs(row - expected)) <= 1e-12 * np.max(np.abs(expected))


@pytest.mark.parametrize("order", ["body_first", "metal_first"])
@pytest.mark.parametrize("kind", ["uniform", "graded"])
def test_the_override_is_the_model_declared_with_that_conductivity(kind, order):
    values = (.02, .04, BELOW)

    def override(steps, precision):
        sim = model(kind, order, .02, precision)
        loss = sim._assemble_materials(sim._build_realized_grid())[0].sigma
        body = (loss == jnp.asarray(.02, loss.dtype)).astype(loss.dtype)
        assert np.any(body)
        return lambda sigma: solve(sim, kind, steps, sigma_override=sigma * body)

    call, compiled = record(kind, order), jax.jit(override(20, "float32"))
    for sigma in values:
        declared = np.asarray(call(sigma))
        followed = jax.jvp(call, (jnp.float32(sigma),), (jnp.float32(1.),))[0]
        exact = in_double(kind, order, sigma)
        for single in (declared, compiled(jnp.float32(sigma)), followed):
            within_rounding(single, exact)
    with enable_x64():
        lanes = jax.vmap(override(60, "float64"))(jnp.array(values))
        for sigma, lane in zip(values, lanes, strict=True):
            declared = np.asarray(record(kind, order, 60, "float64")(sigma))
            assert declared.dtype == np.float64
            assert np.max(np.abs(lane - declared)) <= 1e-12 * np.max(np.abs(declared))


def test_an_energy_label_takes_a_live_loss_and_refuses_zero_and_metal():
    def label(sigma):
        _validate_label(model("uniform", "body_first", sigma), "body")
        return sigma

    def follow(sigma):
        return jax.jvp(label, (jnp.float32(sigma),), (jnp.float32(1.),))

    assert follow(.02)[1] == 1.
    with pytest.raises(ValueError, match="zero conductivity"):
        follow(0.)
    with pytest.raises(TracedStaticInput, match=f"{REFUSED} is traced at or above"):
        follow(LIMIT)
