"""B: preserved term bytes, E/H oracle reachability and public metadata."""
import ast
import copy
import inspect
from types import SimpleNamespace

import jax
import jax.numpy as jnp
import numpy as np
import pytest

from rfx.core.dft_utils import port_dft_phase
from rfx.measurement import coax_port, port_sampler as sampler, subgrid_lumped_dft
from tests.contracts import measurement_oracles as oracle
from tests.contracts import port_accumulator_assertions as judge


@pytest.mark.parametrize('step', [0, 1, 3, 1048575])
def test_preserved_terms_and_phases(step):
    dtype = jnp.complex128 if jax.config.x64_enabled else jnp.complex64
    freqs, dt = np.asarray([1e9, 1.5e9], np.float32), np.float32(1.25e-12)
    n = jnp.int32(step)
    zero = jnp.zeros(2, dtype)
    values = jnp.asarray([1.25, -2.5, .75], zero.real.dtype)
    phase = port_dft_phase(n, freqs, dt, dtype=zero.dtype)
    i_phase = port_dft_phase(n, freqs, dt, 'H', dtype=zero.dtype)
    judge.exact(sampler._ref_dft_term(values[0], phase), values[0]*phase)
    for actual, expected in zip(sampler._wire_dft_terms(values, phase, i_phase),
            (values[0]*phase, values[1]*i_phase, values[2]*phase), strict=True):
        judge.exact(actual, expected)
    for actual, expected in zip(sampler._lumped_dft_terms(values[:2], phase, i_phase),
            (values[0]*phase, values[1]*i_phase), strict=True):
        judge.exact(actual, expected)
    for actual, expected in zip(sampler._refplane_dft_terms(values, phase, i_phase),
            (values[0]*phase, values[1]*i_phase, values[2]*i_phase), strict=True):
        judge.exact(actual, expected)
    judge.exact(coax_port._coax_dft_term(values, phase), values[:, None]*phase[None, :])
    sub_phase = jnp.exp(-1j*2.*jnp.pi*jnp.asarray(freqs)*(n.astype(jnp.float32)*dt))
    for actual, expected in zip(subgrid_lumped_dft._subgrid_lumped_terms(*values[:2], sub_phase, dt),
            (values[0]*sub_phase*dt, values[1]*sub_phase*dt), strict=True):
        judge.exact(actual, expected)
    ref, comp, ref_phase = sampler._ref_dft_update_compensated(zero, zero, values[0], n, freqs, dt)
    legacy_ref, legacy_phase = sampler.ref_dft_update(zero, values[0], n, freqs, dt)
    judge.exact(ref, legacy_ref)
    judge.exact(ref_phase, legacy_phase)
    judge.exact(comp, zero)
    for function, legacy, count, vals in (
            (sampler._wire_dft_update_compensated, sampler.wire_dft_update, 4, values),
            (sampler._lumped_dft_update_compensated, sampler.lumped_dft_update, 2, values[:2])):
        totals, comps = function((zero,)*count, (zero,)*count, vals, n, freqs, dt, phase)
        expected = legacy((zero,)*count, vals, n, freqs, dt, phase)
        assert isinstance(totals, tuple) and isinstance(comps, tuple)
        assert len(totals) == len(comps) == count
        for a, b in zip(totals, expected, strict=True):
            judge.exact(a, b)
    plane_totals, plane_comps = sampler._refplane_dft_update_compensated(
        (zero,)*3, (zero,)*3, values, n, freqs, dt)
    for got, expected in zip(plane_totals,
            (values[0]*phase, values[1]*i_phase, values[2]*i_phase), strict=True):
        judge.exact(got, expected)
    for comp in plane_comps:
        judge.exact(comp, zero)
    from rfx.measurement import projector
    coax_zero = jnp.zeros((3, 2), dtype)
    carry = dict(coax_sparam_accs=coax_zero, _coax_sparam_comp=coax_zero,
                 coax_time_records=jnp.zeros((4, 3), values.dtype))
    with pytest.MonkeyPatch.context() as patch:
        patch.setattr(projector, 'project', lambda *args: values)
        coax = coax_port.update_coax(carry, None, n, dt, None, freqs)
    assert set(coax) == {'coax_sparam_accs', '_coax_sparam_comp', 'coax_time_records'}
    judge.exact(coax['coax_sparam_accs'], values[:, None]*phase[None, :])
    judge.exact(coax['_coax_sparam_comp'], coax_zero)
    if step < 4:
        record = np.zeros((4, 3), np.asarray(values).dtype)
        record[step] = np.asarray(values)
        judge.exact(coax['coax_time_records'], record)
    env = dict(port_dft_phase=port_dft_phase, step_idx=n, freqs=freqs, dt=dt,
               acc=SimpleNamespace(dtype=zero.dtype), i_dft=SimpleNamespace(dtype=zero.dtype))
    judge.exact(eval(oracle.assignment('rfx/measurement/port_sampler.py', 'phase'), env), phase)
    judge.exact(eval(oracle.assignment('rfx/measurement/port_sampler.py', 'i_phase'), env), i_phase)


@pytest.mark.source_scan
def test_n1_reaches_every_compensated_adapter():
    tree = oracle.tree('rfx/measurement/port_sampler.py')
    required = {
        '_ref_dft_update_compensated': ('phase',),
        '_wire_dft_update_compensated': ('i_phase',),
        '_lumped_dft_update_compensated': ('i_phase',),
        '_refplane_dft_update_compensated': ('phase', 'i_phase'),
    }
    functions = {f.name: f for f in tree.body if isinstance(f, ast.FunctionDef)}
    for name, phases in required.items():
        assignments = {t.id for n in ast.walk(functions[name]) if isinstance(n, ast.Assign)
                       for t in n.targets if isinstance(t, ast.Name)}
        assert set(phases) <= assignments
    for phase in ('phase', 'i_phase'):
        oracle.assignment('rfx/measurement/port_sampler.py', phase)


@pytest.mark.source_scan
@pytest.mark.parametrize('function,phase', [('_ref_dft_update_compensated', 'phase'),
                                          ('_wire_dft_update_compensated', 'i_phase')])
def test_live_adapter_phase_mutation_turns_n1_red(monkeypatch, function, phase):
    path = 'rfx/measurement/port_sampler.py'
    original = oracle.tree
    tree = copy.deepcopy(original(path))
    target = next(f for f in tree.body if isinstance(f, ast.FunctionDef) and f.name == function)
    statement, = [n for n in ast.walk(target) if isinstance(n, ast.Assign)
                  and any(isinstance(t, ast.Name) and t.id == phase for t in n.targets)]
    statement.value = ast.BinOp(left=statement.value, op=ast.Mult(), right=ast.Constant(1j))
    monkeypatch.setattr(oracle, 'tree', lambda name: tree if name == path else original(name))
    with pytest.raises(AssertionError):
        oracle.assignment(path, phase)


def test_public_signatures_and_incident_slot():
    assert tuple(inspect.signature(sampler.ref_dft_update).parameters) == ('acc', 'sample', 'step_idx', 'freqs', 'dt')
    assert tuple(inspect.signature(sampler.wire_dft_update).parameters) == ('accs', 'values', 'step_idx', 'freqs', 'dt', 'phase')
    assert tuple(inspect.signature(sampler.lumped_dft_update).parameters) == ('accs', 'values', 'step_idx', 'freqs', 'dt', 'phase')
    assert tuple(inspect.signature(coax_port.init_coax_records).parameters) == ('carry', 'plan', 'n_steps')
    assert tuple(inspect.signature(coax_port.update_coax).parameters) == ('carry', 'state', 'step', 'dt', 'table', 'freqs')
    from rfx._internal._uniform_specs import WirePortSParamSpec, LumpedPortSParamSpec, SimResult
    assert WirePortSParamSpec._fields == ('mid_i', 'mid_j', 'mid_k', 'component', 'freqs', 'impedance', 'live_cells', 'excite', 'source')
    assert LumpedPortSParamSpec._fields == ('i', 'j', 'k', 'component', 'freqs', 'impedance', 'excite', 'source')
    assert {'wire_port_sparams', 'lumped_port_sparams', 'wire_refplane_sparams', 'sparam_time_records', 'coax_sparam_accs'} <= set(SimResult._fields)
    assert not any('comp' in field and 'sparam' in field for field in SimResult._fields)
    zeros = jnp.zeros(2, jnp.complex64)
    incident, companion = jnp.full_like(zeros, 3+4j), jnp.full_like(zeros, -2+1j)
    totals, comps = sampler._wire_dft_update_compensated(
        (zeros, zeros, incident, zeros), (zeros, zeros, companion, zeros),
        (1., 2., 3.), jnp.int32(0), np.asarray([0., 0.]), 1., jnp.ones_like(zeros))
    judge.exact(totals[2], incident)
    judge.exact(comps[2], companion)


def test_coax_disabled_and_explicit_companion(monkeypatch):
    from rfx.measurement import projector
    disabled = {'fdtd': SimpleNamespace(ex=jnp.zeros((1,), jnp.float32))}
    coax_port.init_coax_records(disabled, None, 4)
    assert set(disabled) == {'fdtd'}
    owner = SimpleNamespace(kind='coax', channels=(1, 2, 3), frequencies=(1e9,))
    enabled = dict(disabled)
    coax_port.init_coax_records(enabled, SimpleNamespace(owners=(owner,)), 4)
    judge.exact(enabled['_coax_sparam_comp'], jnp.zeros_like(enabled['coax_sparam_accs']))
    monkeypatch.setattr(projector, 'project', lambda *args: jnp.ones(3))
    del enabled['_coax_sparam_comp']
    with pytest.raises(KeyError, match='_coax_sparam_comp'):
        coax_port.update_coax(enabled, None, jnp.int32(0), 1., None, np.asarray([0.]))


def test_separate_x64_terms():
    judge.precision_process(__name__, 'check_x64_terms')


def check_x64_terms():
    assert jax.config.x64_enabled
    for step in (0, 1, 3, 1048575):
        test_preserved_terms_and_phases(step)
    test_public_signatures_and_incident_slot()


def test_subgrid_indexed_update_preserves_unselected_row(monkeypatch):
    dtype = jnp.complex64
    voltage = jnp.asarray([[1+2j], [3+4j], [5+6j]], dtype)
    current = jnp.asarray([[2+3j], [4+5j], [6+7j]], dtype)
    vc = jnp.asarray([[1/8-1j/4], [1/8-1j/4], [7/8+3j/8]], dtype)
    ic = jnp.asarray([[1/4+1j/8], [1/4+1j/8], [1/2+1j/4]], dtype)
    carry = dict(lumped_sparam_v=voltage, lumped_sparam_i=current,
                 _lumped_sparam_v_comp=vc, _lumped_sparam_i_comp=ic)
    fields = jnp.full((5, 5, 5), 2., jnp.float32)
    monkeypatch.setattr(subgrid_lumped_dft, '_ampere_loop', lambda *a: jnp.float32(3))
    actual = subgrid_lumped_dft.accumulate_lumped_sparam_dft(
        carry=carry, dt=1., dx_f=1., ex_f_new=fields, ey_f_new=fields, ez_f_new=fields,
        lumped_sparam_freqs_arr=jnp.asarray([0.]),
        lumped_sparam_meta=((1, 1, 1, 'ez', 50.), (2, 2, 2, 'ex', 75.)),
        st_f=None, step_idx=jnp.int32(0))
    expected = (
        [[-9/8+9j/4], [7/8+17j/4], [5+6j]],
        [[19/4+23j/8], [27/4+39j/8], [6+7j]],
        [[0j], [0j], [7/8+3j/8]],
        [[0j], [0j], [1/2+1j/4]],
    )
    for a, b in zip(actual, expected, strict=True):
        judge.exact(a, np.asarray(b, np.complex64))
