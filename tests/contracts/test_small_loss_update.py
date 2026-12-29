"""Working-precision loss coefficients and public electric-update contracts."""


import jax
import jax.numpy as jnp
import numpy as np
import pytest

from rfx import Box, CustomWaveform, GaussianPulse, Simulation, SnapshotSpec
from rfx.core.yee import EPS_0

FIELDS = ('ex', 'ey', 'ez', 'hx', 'hy', 'hz')


PROBE_POINTS = (('lossy', (.002, .004, .002)),
                ('lossless', (.006, .004, .002)),
                ('interface_left', (.0035, .004, .002)),
                ('interface_right', (.0045, .004, .002)))


def _box(graded, sigma):
    options = dict(dz_profile=np.array([.0008, .0011, .0011, .001])) if graded else {}
    sim = Simulation(freq_max=10e9, domain=(.008, .008, .004), dx=.001,
                     boundary='pec', precision='float32', **options)
    sim.add_material('dielectric', eps_r=4., sigma=0.)
    sim.add(Box((0., 0., 0.), (.008, .008, .004)), material='dielectric')
    sim.add_material('lossy', eps_r=4., sigma=sigma)
    sim.add(Box((0., 0., 0.), (.004, .008, .004)), material='lossy')
    sim.add_source((.003, .004, .002), 'ez', amplitude_kind='field',
                   waveform=GaussianPulse(f0=5e9, bandwidth=.8))
    for _, point in PROBE_POINTS:
        sim.add_vector_probe(point)
    return sim


def _solve(graded, sigma, entry):
    with jax.enable_x64(False):
        sim = _box(graded, sigma)
        result = (sim.run(n_steps=24, compute_s_params=False, skip_preflight=True)
                  if entry == 'run' else sim.forward(n_steps=24, checkpoint=False,
                                                   skip_preflight=True))
        series = np.asarray(result.time_series)
        assert series.shape == (24, len(PROBE_POINTS) * len(FIELDS))
        return {f'{region}.{component}': series[:, i * len(FIELDS) + j]
                for i, (region, _) in enumerate(PROBE_POINTS)
                for j, component in enumerate(FIELDS)}


def _assert_bytes(actual, expected):
    assert sorted(actual) == sorted(expected)
    for key in sorted(actual):
        a, b = np.asarray(actual[key]), np.asarray(expected[key])
        assert a.dtype == b.dtype, key
        assert a.shape == b.shape, key
        assert a.tobytes() == b.tobytes(), key


@pytest.mark.parametrize('kind', ['uniform', 'graded', 'full_tensor'])
def test_small_loss_decays_at_the_declared_rate(kind):
    """Equal loss on every edge: each mode decays by (log(1+x) - log(1-x))/2 per step on any mesh."""
    x, h, steps = 1e-6, 1e-3, 20_000
    cells = np.array([.8, 1., 1.2]) * h if kind == 'graded' else np.full(3, h)
    options = dict(dz_profile=cells) if kind == 'graded' else {}
    size = (8 * h, 8 * h, float(cells.sum()))

    def cavity(sigma):
        sim = Simulation(freq_max=30e9, domain=size, dx=h, boundary='pec', precision='float32', **options)
        sim.add_material('fill', eps_r=4., sigma=sigma)
        sim.add(Box((0., 0., 0.), size), material='fill')
        return sim

    with jax.enable_x64(False):
        dt = float(cavity(0.).freeze_mesh().dt)
        sim = cavity(8. * EPS_0 * x / dt)
        heights = np.cumsum(cells) - cells / 2
        for i, j in np.ndindex(7, 7):
            value = float(np.sin(np.pi * (i + 1) / 8) * np.sin(np.pi * (j + 1) / 8))
            for z in heights:
                sim.add_source(((i + 1) * h, (j + 1) * h, float(z)), 'ez', amplitude_kind='field',
                               waveform=CustomWaveform(lambda t, value=value: jnp.where(t < 1.5 * dt, value, 0.)))
        sim.add_probe((4 * h, 4 * h, float(heights[1])), 'ez')
        smoothing = dict(subpixel_smoothing='full_tensor') if kind == 'full_tensor' else {}
        y = np.asarray(sim.run(n_steps=steps, compute_s_params=False, skip_preflight=True,
                               **smoothing).time_series[10:, 0], float)
    level = np.array([b.mean() for b in np.array_split(y[1:-1] ** 2 - y[2:] * y[:-2], 40)])
    rate = -np.polyfit(np.arange(40) * (len(y) - 2) / 40, np.log(level), 1)[0] / 2
    np.testing.assert_allclose(rate, (np.log1p(x) - np.log1p(-x)) / 2, rtol=5e-3)


@pytest.mark.parametrize('graded', [False, True], ids=['uniform', 'graded'])
def test_lossy_run_forward_probe_series(graded):
    actual = _solve(graded, .002, 'run')
    assert any(np.any(values != 0) for name, values in actual.items() if name.split('.')[1] in FIELDS[:3])
    assert any(np.any(values != 0) for name, values in actual.items() if name.split('.')[1] in FIELDS[3:])
    _assert_bytes(actual, _solve(graded, .002, 'forward'))


@pytest.mark.parametrize('graded', [False, True], ids=['uniform', 'graded'])
def test_lossy_run_forward_last_snapshot(graded):
    frames = []
    with jax.enable_x64(False):
        for entry in ('run', 'forward'):
            sim = _box(graded, .002)
            spec = SnapshotSpec(interval=24, components=FIELDS, slice_axis=2,
                                slice_index=2)
            kwargs = dict(n_steps=24, snapshot=spec, skip_preflight=True)
            if entry == 'run':
                kwargs['compute_s_params'] = False
            else:
                kwargs['checkpoint'] = False
            result = getattr(sim, entry)(**kwargs)
            assert set(result.snapshots) == set(FIELDS)
            assert all(np.shape(result.snapshots[name])[0] == 1 for name in FIELDS)
            frames.append({name: np.asarray(result.snapshots[name][-1]) for name in FIELDS})
    _assert_bytes(*frames)


@pytest.mark.parametrize('dtype', [np.float32, np.float64])
@pytest.mark.parametrize('x', [-0., 0., 1e-7, 1e-6, 1e-3, 1.])
@pytest.mark.parametrize('inverse', [False, True])
def test_coefficients_and_algebraic_jvp(dtype, x, inverse):
    from rfx.core.small_loss import _electric_loss_coeffs, _inverse_electric_loss_coeffs
    from rfx.core.yee import EPS_0, _e_update_coeffs_inv_si, e_update_coeffs
    builder = _inverse_electric_loss_coeffs if inverse else _electric_loss_coeffs
    with jax.enable_x64(dtype == np.float64):
        dt, eps = 1e-12, 2.
        k = dt / (2 * EPS_0)
        sigma = jnp.asarray(x * eps / k, dtype)
        operand = jnp.asarray(1 / eps if inverse else eps, dtype)
        (a, cb), da = jax.jvp(lambda e, s: builder(e, s, dt),
                              (operand, sigma), (jnp.ones_like(operand), jnp.zeros_like(sigma)))
        _, ds = jax.jvp(lambda e, s: builder(e, s, dt),
                        (operand, sigma), (jnp.zeros_like(operand), jnp.ones_like(sigma)))
        realized_x = float(sigma) * k * float(operand) if inverse else float(sigma) * k / float(operand)
        factor = 2 / (1 + realized_x)**2
        de_ref = factor * (float(sigma) * k if inverse else -realized_x / float(operand))
        ds_ref = factor * (k * float(operand) if inverse else k / float(operand))
        tolerance = 9 * np.finfo(dtype).eps
        np.testing.assert_allclose(da[0], de_ref, rtol=tolerance, atol=0)
        np.testing.assert_allclose(ds[0], ds_ref, rtol=tolerance, atol=0)
        assert np.isfinite(np.asarray(da)).all() and np.isfinite(np.asarray(ds)).all()
        independent_x = (dtype(.5) * dtype(sigma) * dtype(dt) * dtype(operand) * dtype(1 / EPS_0)
                         if inverse else dtype(sigma) * dtype(dt) / (dtype(2) * (dtype(operand) * dtype(EPS_0))))
        expected_a = dtype(2) * independent_x / (dtype(1) + independent_x)
        np.testing.assert_array_max_ulp(np.asarray(a), np.asarray(expected_a), maxulp=1)
        parent_builder = _e_update_coeffs_inv_si if inverse else e_update_coeffs
        expected_cb = np.asarray(parent_builder(operand, sigma, dt)[1])
        if x == 0:
            assert np.asarray(cb).tobytes() == expected_cb.tobytes()
            assert float(ds[0]) > 0
        else:
            np.testing.assert_array_max_ulp(np.asarray(cb), expected_cb, maxulp=1)
        cb_de = ((dt / EPS_0) / (1 + realized_x)**2 if inverse else
                 -(dt / EPS_0) / (float(operand) + float(sigma) * k)**2)
        cb_ds = (-(dt / EPS_0) * k * float(operand)**2 / (1 + realized_x)**2 if inverse else
                 -(dt / EPS_0) * k / (float(operand) + float(sigma) * k)**2)
        np.testing.assert_allclose(da[1], cb_de, rtol=tolerance, atol=0)
        np.testing.assert_allclose(ds[1], cb_ds, rtol=tolerance, atol=0)


def test_inverse_pec_and_traced_zero():
    from rfx.core.small_loss import _inverse_electric_loss_coeffs
    with jax.enable_x64(False):
        inv = jnp.array([0., .5], jnp.float32)
        sigma = jnp.zeros_like(inv)
        value, tangent = jax.jvp(lambda s: _inverse_electric_loss_coeffs(inv, s, 1e-12),
                                 (sigma,), (jnp.ones_like(sigma),))
        assert value[0][0] == value[1][0] == tangent[0][0] == tangent[1][0] == 0
        assert tangent[0][1] > 0


def _subtraction_trees(closed):
    """Find the exact primitive tree through casts and nested jit/custom-JVP calls."""
    found = []
    definitions = {}

    def strip(var):
        equation = definitions.get(id(var))
        if equation is not None and equation.primitive.name == 'convert_element_type':
            return strip(equation.invars[0])
        return var

    def operation(var):
        return definitions.get(id(strip(var)))

    def component_product(var, part):
        product = definitions.get(id(var))
        if product is None or product.primitive.name != 'mul':
            return None
        a, b = product.invars
        pairs = []
        for scale, component in ((a, b), (b, a)):
            projection = definitions.get(id(component))
            if projection is not None and projection.primitive.name == part:
                pairs.append((scale, projection.invars[0]))
        return pairs[0] if len(pairs) == 1 else None

    def factors(var):
        """JAX can multiply a real scale by each part of a complex field separately."""
        equation = operation(var)
        if equation is None:
            return None
        if equation.primitive.name == 'mul':
            return tuple(strip(v) for v in equation.invars)
        if equation.primitive.name == 'complex':
            real = component_product(equation.invars[0], 'real')
            imag = component_product(equation.invars[1], 'imag')
            if real is not None and imag is not None and real[0] is imag[0] and real[1] is imag[1]:
                return real[0], strip(real[1])
        return None

    for eq in closed.jaxpr.eqns:
        for v in eq.outvars:
            definitions[id(v)] = eq
        if eq.primitive.name == 'sub':
            inner = operation(eq.invars[1])
            if inner is not None and inner.primitive.name == 'sub':
                left, right = (factors(v) for v in inner.invars)
                if left is not None and right is not None:
                    assert inner.invars[0] != inner.invars[1]
                    assert strip(eq.invars[0]) in left
                    found.append(eq)
        for value in eq.params.values():
            if hasattr(value, 'jaxpr'):
                found.extend(_subtraction_trees(value))
    return found


@pytest.mark.parametrize('kind', ['uniform', 'graded', 'legacy', 'aniso', 'inverse', 'graded-aniso', 'box', 'bloch', 'fourth', 'float64'])
def test_traced_electric_grouping(kind):
    from rfx.core.yee import init_materials, init_state
    from rfx.stepping import yee
    from rfx.stepping.slab_update import _update_e_local_nu_small_loss
    dtype = jnp.float64 if kind == 'float64' else jnp.complex64 if kind == 'bloch' else jnp.float32
    with jax.enable_x64(kind == 'float64'):
        state = init_state((4, 4, 4), field_dtype=dtype)
        mat = init_materials((4, 4, 4))
        eps = jnp.full((4, 4, 4), 2., dtype=jnp.float64 if kind == 'float64' else jnp.float32)
        mat = mat._replace(eps_r=eps, sigma=jnp.ones_like(eps) * .002)
        inverse_duals = (jnp.ones(4) * 1e3,) * 3
        walls = dict(high_wall=(False,) * 3 if kind == 'bloch' else (True,) * 3)
        def step(st):
            if kind == 'graded':
                return yee.update_e_nu(st, mat, 1e-12, *inverse_duals, cell_sizes=(None,) * 3, **walls)
            if kind == 'graded-aniso':
                return yee.update_e_nu_aniso(st, mat, eps, eps, eps, 1e-12, *inverse_duals, cell_sizes=(None,) * 3, **walls)
            if kind == 'aniso':
                return yee.update_e_aniso(st, mat, eps, eps, eps, 1e-12, .001, **walls)
            if kind == 'inverse':
                return yee.update_e_aniso_inv(st, mat, 1/eps, 1/eps, 1/eps, 1e-12, .001, **walls)
            if kind == 'legacy':
                return _update_e_local_nu_small_loss(st, ((eps,) * 3, (eps,) * 3), *inverse_duals)
            if kind == 'box':
                return yee._update_e_box_small_loss(st, st, (0, 4, 0, 4, 0, 4), eps, eps, .001)
            return yee.update_e(st, mat, 1e-12, .001, stencil_order=4 if kind == 'fourth' else 2,
                                periodic=(True,) * 3 if kind == 'bloch' else (False,) * 3,
                                bloch=(1j, 1j, 1j) if kind == 'bloch' else None, **walls)
        assert len(_subtraction_trees(jax.make_jaxpr(step)(state))) == 3


@pytest.mark.parametrize('carrier', ['background', 'edge', 'film', 'lumped'])
def test_private_box_traced_zero_conductivity(carrier):
    from rfx.core.yee import MaterialArrays
    from rfx.model.materials import _design_box_small_loss_coeffs
    zero = jnp.zeros((7, 7, 7), jnp.float32)
    mats = MaterialArrays(jnp.ones_like(zero), zero, jnp.ones_like(zero))
    eps = jnp.full((3, 3, 3), 2., jnp.float32)
    bounds = (2, 5, 2, 5, 2, 5)

    def a_sum(sigma):
        background, edge = mats, None
        if carrier == 'background':
            background = mats._replace(sigma=sigma)
        elif carrier == 'edge':
            edge = (eps * 0, eps * 0, sigma[2:5, 2:5, 2:5])
        elif carrier == 'film':
            background = mats._replace(sigma_film=(None, None, sigma))
        else:
            background = mats._replace(sigma_lumped=(None, None, sigma))
        _, a, _ = _design_box_small_loss_coeffs(bounds, eps, edge, background, 1e-12, zero.shape)
        return jnp.sum(a[2])

    value, tangent = jax.jvp(jax.jit(a_sum), (zero,), (jnp.ones_like(zero),))
    assert value == 0 and np.isfinite(tangent) and tangent > 0


def test_private_box_held_edge_background_and_public_ca():
    from rfx.core.yee import MaterialArrays, e_update_coeffs, component_e_materials
    from rfx.model.materials import _design_box_small_loss_coeffs, _design_box_edge_coeffs
    from rfx.core.yee import EPS_0
    shape = (7, 7, 7)
    mats = MaterialArrays(jnp.full(shape, 3., jnp.float32),
                          jnp.full(shape, .03, jnp.float32), jnp.ones(shape, jnp.float32))
    bounds = (2, 5, 2, 5, 2, 5)
    held = ((2, 3, 3, 3),)
    eps = jnp.full((3, 3, 3), 5., jnp.float32)
    sigma = jnp.full_like(eps, .1)
    write, a, cb = _design_box_small_loss_coeffs(bounds, eps, sigma, mats, 1e-12, shape, held)
    public_write, ca, public_cb = _design_box_edge_coeffs(bounds, eps, sigma, mats, 1e-12, shape, held)
    assert write == public_write
    for actual, expected in zip(cb, public_cb):
        assert np.asarray(actual).tobytes() == np.asarray(expected).tobytes()
    bg_eps, bg_sigma = component_e_materials(mats, high_wall=(True,) * 3)
    bg_ca, bg_cb = e_update_coeffs(bg_eps[2], bg_sigma[2], 1e-12)
    def independent_a(e, s):
        x = np.float32(s) * np.float32(1e-12) / (np.float32(2) * (np.float32(e) * np.float32(EPS_0)))
        return np.float32(2) * x / (np.float32(1) + x)
    np.testing.assert_array_max_ulp(np.asarray(a[2][1, 1, 1]), independent_a(3., .03), maxulp=1)
    np.testing.assert_array_max_ulp(np.asarray(a[0][1, 1, 1]), independent_a(5., .1), maxulp=1)
    assert cb[2][1, 1, 1] == bg_cb[3, 3, 3]
    assert ca[2][1, 1, 1] == bg_ca[3, 3, 3]
    assert not np.array_equal(np.asarray(a[2]), np.asarray(ca[2]))

    def held_value(e):
        _, diagonal, curl = _design_box_small_loss_coeffs(bounds, e, sigma, mats, 1e-12, shape, held)
        return diagonal[2][1, 1, 1] + curl[2][1, 1, 1]
    assert np.count_nonzero(np.asarray(jax.grad(held_value)(eps))) == 0


@pytest.mark.parametrize('value', [-0., 0., 1e-7])
def test_private_a_storage_never_reads_zero_sign(value, monkeypatch):
    from rfx.core.jax_utils import split_loop_invariants
    from rfx.model.design_box import _SmallLossBoxCoeffs
    a = tuple(jnp.full((3, 3, 3), value, jnp.float32) for _ in range(3))
    cb = tuple(jnp.ones((3, 3, 3), jnp.float32) for _ in range(3))
    box = _SmallLossBoxCoeffs((0, 3, 0, 3, 0, 3), a, cb)
    signbit = jnp.signbit

    def guard(operand):
        assert not any(operand is leaf for leaf in a), 'a reached the sign reader'
        return signbit(operand)

    monkeypatch.setattr(jnp, 'signbit', guard)
    operands, rebuild = split_loop_invariants(
        {'design_box_coeffs': box}, (3, 3, 3), array_operands=box.a)
    assert len(operands) == 3
    actual = rebuild(operands)['design_box_coeffs']
    for got, expected in zip(actual.a, a):
        assert np.asarray(got).tobytes() == np.asarray(expected).tobytes()
    for got, expected in zip(actual.cb, cb):
        assert np.asarray(got).tobytes() == np.asarray(expected).tobytes()


@pytest.mark.parametrize('x', [0., 1e-7, 1e-6, 1e-3, 1.])
def test_component_and_material_builders_use_realized_operands(x):
    from rfx.core.small_loss import _component_loss_coeffs, _material_loss_coeffs
    from rfx.core.yee import EPS_0, MaterialArrays, component_e_materials, e_component_coeffs
    with jax.enable_x64(False):
        dt = 1e-12
        eps = jnp.full((4, 4, 4), 3., jnp.float32)
        sigma = jnp.full_like(eps, x * 2 * (3 * EPS_0) / dt)
        mats = MaterialArrays(eps, sigma, jnp.ones_like(eps))
        realized = component_e_materials(mats, high_wall=(True,) * 3)
        reference_cb = e_component_coeffs(mats, dt, high_wall=(True,) * 3)[1]
        pairs = [_component_loss_coeffs(realized, dt),
                 _material_loss_coeffs(mats, dt, high_wall=(True,) * 3)]
        for a, cb in pairs:
            for got_a, got_cb, e, s, expected_cb in zip(a, cb, *realized, reference_cb):
                independent_x = np.asarray(s) * np.float32(dt) / (np.float32(2) * (np.asarray(e) * np.float32(EPS_0)))
                expected_a = np.float32(2) * independent_x / (np.float32(1) + independent_x)
                np.testing.assert_array_max_ulp(np.asarray(got_a), expected_a, maxulp=1)
                if x == 0:
                    assert np.asarray(got_cb).tobytes() == np.asarray(expected_cb).tobytes()
                else:
                    np.testing.assert_array_max_ulp(np.asarray(got_cb), np.asarray(expected_cb), maxulp=1)


def test_graded_stop_build_passes_a_without_sign_inspection(monkeypatch):
    from rfx.core import jax_utils
    from rfx.core.yee import init_materials
    from rfx._internal._uniform_specs import DesignBoxSpec
    from rfx.stepping.graded_loop import run_nonuniform_until_decay

    class Built(Exception):
        pass

    original = jax_utils.split_loop_invariants
    signbit = jnp.signbit

    def stop_at_split(tree, shape, **options):
        box = tree['design_box_coeffs']
        assert options['array_operands'] is box.a

        def guard(operand):
            assert not any(operand is leaf for leaf in box.a), 'a reached the sign reader'
            return signbit(operand)

        monkeypatch.setattr(jnp, 'signbit', guard)
        operands, _ = original(tree, shape, **options)
        assert all(any(leaf is operand for operand in operands) for leaf in box.a)
        raise Built

    monkeypatch.setattr(jax_utils, 'split_loop_invariants', stop_at_split)
    with jax.enable_x64(False):
        grid = _box(True, 0.).freeze_mesh()
        spec = DesignBoxSpec((2, 5, 2, 5, 1, 3), jnp.full((3, 3, 2), 2., jnp.float32))
        with pytest.raises(Built):
            run_nonuniform_until_decay(grid, init_materials(grid.shape),
                                       min_steps=2, max_steps=2, check_interval=1,
                                       n_end=1, design_box=spec)
