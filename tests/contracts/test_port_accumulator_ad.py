"""G: canonical nonlinear extraction with independent Decimal differentials."""
from types import SimpleNamespace
import sys
import warnings

import jax
import jax.numpy as jnp
import numpy as np
import pytest

from rfx.measurement import coax_port, coax_records, dft, port_sampler as sampler, probes
from tests.contracts import port_accumulator_assertions as judge
from tests.contracts.port_accumulator_decimal import (
    V, J, W, coax_oracle, reference_plane_oracle, wire_lumped_oracle,
)


def _types():
    return (jnp.float64, jnp.complex128, 1e-12) if jax.config.x64_enabled else (jnp.float32, jnp.complex64, 1e-4)


def _gradient(actual, expected, tolerance):
    got, ref = np.asarray(actual), np.asarray(expected)
    assert got.shape == ref.shape
    assert np.isfinite(got).all()
    peak = np.max(np.abs(ref))
    assert peak > 0
    assert np.max(np.abs(got-ref)) <= tolerance*peak, (got, ref)


def check_wire_lumped(kind):
    real, complex_dtype, tolerance = _types()
    assert 80 * (2**-53 if jax.config.x64_enabled else 2**-24) < tolerance/10
    voltage = jnp.asarray(V, complex_dtype)[..., None]
    current = jnp.asarray(J, complex_dtype)[..., None]/64
    fixed_ref = voltage/4
    terms = jnp.stack((voltage, current), axis=0)/4
    leaves = tuple(jnp.broadcast_to(part, (4, *part.shape)).astype(real)
                   for part in (terms[0].real, terms[0].imag, terms[1].real, terms[1].imag))
    zero = jnp.zeros_like(voltage)
    def extract(x):
        complex_terms = jnp.stack((x[0]+1j*x[1], x[2]+1j*x[3]), axis=1)
        if kind == 'wire':
            initial = ((zero, zero, jnp.full_like(zero, 3+4j), zero), (zero,)*4)
            def body(pair, item):
                v_term, i_term = item
                pair = sampler._wire_dft_update_compensated(
                    *pair, (voltage/8, i_term, v_term), jnp.int32(0),
                    np.asarray([0.]), 1., jnp.ones(1, complex_dtype))
                return pair, None
            (totals, _), _ = jax.lax.scan(body, initial, complex_terms)
            return probes.decompose_wire_s_matrix(
                totals[0], totals[1], (64., 64.), (2, 2), v_port=totals[3], v_ref=fixed_ref)
        def body(pair, item):
            pair = sampler._lumped_dft_update_compensated(
                *pair, tuple(item), jnp.int32(0), np.asarray([0.]), 1., jnp.ones(1, complex_dtype))
            return pair, None
        (totals, _), _ = jax.lax.scan(body, ((zero, zero), (zero, zero)), complex_terms)
        return probes.decompose_lumped_s_matrix(*totals, (64., 64.), v_ref=fixed_ref)
    def loss(x):
        s = extract(x)[..., 0]
        return jnp.sum(jnp.asarray(W, real)*(s.real+s.imag))
    actual = jax.jit(jax.grad(loss))(leaves)
    oracle = np.asarray(wire_lumped_oracle())
    for leaf, (channel, component) in zip(actual, ((0, 0), (0, 1), (1, 0), (1, 1)), strict=True):
        expected = np.broadcast_to(oracle[channel, ..., component][None, ..., None], leaf.shape)
        _gradient(leaf, expected, tolerance)


@pytest.mark.parametrize('kind', ['wire', 'lumped'])
def test_nonlinear_wire_lumped(kind):
    check_wire_lumped(kind)


def _coax_extract(leaves):
    _, dtype, _ = _types()
    terms = leaves[0]+1j*leaves[1]
    zero = jnp.zeros((3, 1), dtype)
    initial = dict(coax_sparam_accs=zero, _coax_sparam_comp=zero,
                   coax_time_records=jnp.zeros((4, 3), terms.dtype))
    def body(carry, item):
        n, volts = item
        return coax_port.update_coax(carry, volts, n, 1., None, np.asarray([0.])), None
    final, _ = jax.lax.scan(body, initial, (jnp.arange(4), terms))
    owner = SimpleNamespace(reference_planes=tuple(
        SimpleNamespace(name=f'probe:{k}', coordinate_m=z) for k, z in enumerate((0., .001, .002)))
        + (SimpleNamespace(name='deembedding', coordinate_m=0.),))
    return coax_port.coax_port_s11(final['coax_sparam_accs'], owner=owner,
                                  z_tem_ohm=75., impedance=50.)[0][0, 0, 0]


def check_coax():
    from rfx.measurement import projector
    real, dtype, tolerance = _types()
    assert 160 * (2**-53 if jax.config.x64_enabled else 2**-24) < tolerance/10
    totals = jnp.asarray((-11.5j, 17, -14j), dtype)
    leaves = tuple(jnp.broadcast_to(part/4, (4, 3)).astype(real)
                   for part in (totals.real, totals.imag))
    with pytest.MonkeyPatch.context() as patch:
        patch.setattr(projector, 'project', lambda volts, table: volts)
        def loss(x):
            s = _coax_extract(x)
            return s.real+s.imag, s
        (_, s), actual = jax.jit(jax.value_and_grad(loss, has_aux=True))(leaves)
    assert abs(complex(s)-1/5) <= tolerance
    oracle = np.asarray(coax_oracle())
    for component, leaf in enumerate(actual):
        expected = np.broadcast_to(oracle[:, component], leaf.shape)
        _gradient(leaf, expected, tolerance)


def test_nonlinear_coax():
    complex_warning = getattr(getattr(np, 'exceptions', None), 'ComplexWarning',
                              getattr(np, 'ComplexWarning', Warning))
    with warnings.catch_warnings():
        warnings.simplefilter('error', complex_warning)
        warnings.simplefilter('error', FutureWarning)
        check_coax()


def test_separate_x64_nonlinear():
    judge.precision_process(__name__, 'check_nonlinear_x64')


def check_nonlinear_x64():
    assert jax.config.x64_enabled
    for kind in ('wire', 'lumped'):
        check_wire_lumped(kind)
    check_coax()
    check_reference_planes()
    for kind in ('wire', 'lumped', 'coax'):
        for detach in ('term', 'total'):
            with pytest.MonkeyPatch.context() as patch:
                test_nonlinear_detachment_mutations(patch, kind, detach)
    with pytest.MonkeyPatch.context() as patch:
        test_active_conjugation_branch_removal(patch)


def check_reference_planes():
    from rfx.probes.refplane import decompose_wire_s_matrix_with_reference_planes
    _, dtype, _ = _types()
    o = np.asarray(((1, 1/8), (1/4, 1)), complex)
    b = np.asarray(((1/4, 1/8), (1/8, 1/4)), complex)
    out = np.stack((-1j*o, -o), axis=2).transpose(1, 0, 2)[..., None]
    incoming = np.stack((1j*b, -b), axis=2).transpose(1, 0, 2)[..., None]
    def accumulate(x):
        terms = jnp.broadcast_to(jnp.asarray(x, dtype)/4, (4, *x.shape))
        zero = jnp.zeros(x.shape, dtype)
        def step(pair, term):
            return dft.compensated_add(*pair, term), None
        return jax.lax.scan(step, (zero, zero), terms)[0][0]
    v, i = accumulate(out+incoming), accumulate((out-incoming)/64)
    legacy_v = np.asarray(V)[..., None]/2
    legacy_i = np.asarray(J)[..., None]/64
    s = decompose_wire_s_matrix_with_reference_planes(
        legacy_v, legacy_i, (64., 64.), (2, 2),
        plane_v=v, plane_im=i, plane_ip=i, plane_enabled=np.asarray((True, True)),
        plane_offsets=np.asarray((1, 1)), outboard_signs=np.asarray((1, 1)),
        freqs=np.asarray([1e9]), dt=1e-12, dx=.001)
    ref = np.asarray(reference_plane_oracle())[..., None]
    error = np.max(np.abs(np.asarray(s)-ref))
    print(f'reference-plane primal dtype={np.asarray(s).dtype} max_abs_error={error}', file=sys.stderr)
    assert error < 1e-6, (np.asarray(s).dtype, s, ref)


def test_reference_plane_primal():
    check_reference_planes()


@pytest.mark.parametrize('lane', ['graded', 'distributed', 'distributed_graded'])
def test_reference_plane_ad_is_asserted_refusal(monkeypatch, lane):
    from tests.locks.test_refplane_port_waves import _build_thru, _DOMAIN, _DX, _FREQS
    from rfx.stepping import prepared
    sim = _build_thru(reference_plane_cells=3)
    if 'graded' in lane:
        sim._dz_profile = np.full(round(_DOMAIN[2]/_DX), _DX)
    def forbidden(*args, **kwargs):
        pytest.fail('reference-plane AD reached dispatch')
    monkeypatch.setattr(sim, '_dispatch_plan', forbidden)
    monkeypatch.setattr(prepared, 'advance', forbidden)
    options = {}
    if 'distributed' in lane:
        devices = jax.devices('cpu')[:2]
        assert len(devices) == 2, 'UNAVAILABLE: configure two CPU devices'
        options.update(distributed=True, devices=devices)
    with pytest.raises(ValueError) as error:
        sim.forward(n_steps=1, skip_preflight=True, port_s11_freqs=_FREQS, **options)
    assert str(error.value) == (
        'forward() does not form reference-plane S-parameters with '
        f"{'several devices' if 'distributed' in lane else 'a graded mesh'}: "
        'add_port(reference_plane_cells=...) is set on port 0; use a uniform mesh, one device, '
        'wire ports only and no ringdown=, or remove the option')


@pytest.mark.parametrize('kind', ['wire', 'lumped', 'coax'])
@pytest.mark.parametrize('detach', ['term', 'total'])
def test_nonlinear_detachment_mutations(monkeypatch, kind, detach):
    original = dft.compensated_add
    def changed(total, comp, term):
        total = jax.lax.stop_gradient(total) if detach == 'total' else total
        term = jax.lax.stop_gradient(term) if detach == 'term' else term
        return original(total, comp, term)
    for module in (dft, sampler, coax_port):
        monkeypatch.setattr(module, 'compensated_add', changed)
    judge.rejects(check_coax if kind == 'coax' else lambda: check_wire_lumped(kind))


def test_active_conjugation_branch_removal(monkeypatch):
    import ast
    import inspect
    function = coax_records._coaxial_line_reflection_jnp
    tree = ast.parse(inspect.getsource(function))
    assignments = [n for n in tree.body[0].body if isinstance(n, ast.Assign)
                   and isinstance(n.value, ast.Call) and isinstance(n.value.func, ast.Attribute)
                   and n.value.func.attr == 'where' and isinstance(n.targets[0], ast.Name)
                   and n.targets[0].id == 'gamma']
    assert len(assignments) == 1
    tree.body[0].body.remove(assignments[0])
    env = dict(function.__globals__)
    exec(compile(ast.fix_missing_locations(tree), '<conjugation mutant>', 'exec'), env)
    monkeypatch.setattr(coax_records, function.__name__, env[function.__name__])
    from rfx.measurement import projector
    monkeypatch.setattr(projector, 'project', lambda volts, table: volts)
    real, dtype, tolerance = _types()
    t = jnp.asarray((-11.5j, 17, -14j), dtype)
    leaves = tuple(jnp.broadcast_to(part/4, (4, 3)).astype(real) for part in (t.real, t.imag))
    actual = jax.jit(_coax_extract)(leaves)
    assert abs(complex(actual)+151/13) <= tolerance*abs(151/13)
    judge.rejects(check_coax)


@pytest.mark.parametrize('kind', ['wire', 'lumped', 'coax'])
def test_nonlinear_assertion_disabled_meta_check(monkeypatch, kind):
    original = dft.compensated_add
    def detached(total, comp, term):
        return original(total, comp, jax.lax.stop_gradient(term))
    for module in (dft, sampler, coax_port):
        monkeypatch.setattr(module, 'compensated_add', detached)
    check = check_coax if kind == 'coax' else lambda: check_wire_lumped(kind)
    judge.rejects(check)
    monkeypatch.setattr(__import__(__name__, fromlist=['_gradient']), '_gradient', lambda *a: None)
    with pytest.raises(pytest.fail.Exception):
        judge.rejects(check)
