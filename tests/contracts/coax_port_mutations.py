"""Execute S1's requested check-off and restored-defect mutations in isolation."""
import os
import subprocess
import sys

import pytest


@pytest.mark.parametrize('mutation,expected', [('a', 0), ('b', 1), ('bprime', 1)])
def test_s1_mutation(mutation, expected):
    common = '''
import pytest
import tests.contracts.test_coax_port_model_and_drive as contract
'''
    changes = {
        'a': '''
contract.check_bore = lambda *args: None
selection = 'test_bore_clears_plate'
''',
        'b': '''
from dataclasses import replace
import rfx.model.coax_port as builder
original = builder.clear_coax_bore
def skip_clearing(root, *args, **kwargs):
    report = original(root, *args, **kwargs)
    return replace(report, pec_cells=root.pec_cells, pec_edges=root.pec_edges)
builder.clear_coax_bore = skip_clearing
selection = 'test_bore_clears_plate'
''',
        'bprime': '''
from unittest.mock import patch
from rfx import Simulation
import rfx.simulation as simulation
original = Simulation._forward_from_materials
def drop_magnetic(self, *args, **kwargs):
    runner = simulation.run
    def without_magnetic(*args, **kwargs):
        kwargs['mag_sources'] = []
        return runner(*args, **kwargs)
    with patch.object(simulation, 'run', without_magnetic):
        return original(self, *args, **kwargs)
Simulation._forward_from_materials = drop_magnetic
selection = 'test_forward_against_run'
''',
    }
    command = common + changes[mutation] + '''
raise SystemExit(pytest.main(['tests/contracts/test_coax_port_model_and_drive.py',
                             '-q', '-o', 'addopts=', '-s', '-k', selection]))
'''
    result = subprocess.run([sys.executable, '-c', command], capture_output=True, text=True,
                            env=dict(os.environ, PYTEST_ADDOPTS=''))
    print(f'S1 mutation {mutation}: exit={result.returncode}\n{result.stdout}\n{result.stderr}',
          file=sys.stderr)
    assert result.returncode == expected
    if expected:
        assert ('AssertionError' in result.stdout
                or (mutation == 'b' and 'coax voltage ray has no realized outer conductor' in result.stdout))
        assert ('test_forward_against_run' if mutation == 'bprime' else 'test_bore_clears_plate') in result.stdout


@pytest.mark.parametrize('mutation,expected', [('a', 0), ('b', 1)])
def test_admission_mutation(mutation, expected):
    common = '''
import pytest
import tests.contracts.test_coax_port_refused_by_admission as contract
'''
    changes = {
        'a': '''
contract.check_refusal = lambda *args: None
''',
        'b': '''
from rfx.runners._admission import LANE_GATES
for lane in ('run_uniform', 'fwd_uniform'):
    LANE_GATES[lane][('_coaxial_ports', 'coax_port')].pop("precision='float32'")
''',
    }
    command = common + changes[mutation] + '''
raise SystemExit(pytest.main(['tests/contracts/test_coax_port_refused_by_admission.py',
                             '-q', '-o', 'addopts=']))
'''
    result = subprocess.run([sys.executable, '-c', command], capture_output=True, text=True,
                            env=dict(os.environ, PYTEST_ADDOPTS=''))
    print(f'admission mutation {mutation}: exit={result.returncode}\n{result.stdout}\n{result.stderr}',
          file=sys.stderr)
    assert result.returncode == expected
    if expected:
        assert 'DID NOT RAISE' in result.stdout
        assert 'precision-float32-run' in result.stdout
        assert 'precision-float32-forward' in result.stdout


@pytest.mark.parametrize('mutation,expected', [('a', 0), ('b', 1), ('bprime', 1),
                                             ('wave_a', 0), ('wave_b', 1)])
def test_measurement_mutation(mutation, expected):
    common = '''
import pytest
import tests.contracts.test_coax_port_s as contract
'''
    changes = {
        'a': '''
contract.check_native = lambda *args: None
selection = 'test_open_native_and_renormalization'
''',
        'b': '''
import rfx.measurement.coax_port as measurement
from rfx.measurement.plan import Owner
measurement.port_owner = lambda *args: Owner('coax_port:0:mode:0', 'coax', ())
selection = 'test_open_native_and_renormalization'
''',
        'bprime': '''
import jax.numpy as jnp
import rfx.measurement.coax_port as measurement
original = measurement.port_result
def from_stopped_records(sim, product, result, **kwargs):
    owner, = (o for o in product._prepared_solve.measurement.owners if o.kind == 'coax')
    samples = next(r.samples for r in result.sparam_time_records if r.kind == 'coax')
    times = jnp.arange(samples.shape[0]) * result.dt
    phases = jnp.exp(-2j * jnp.pi * times[:, None] * jnp.asarray(owner.frequencies)[None, :])
    result = result._replace(coax_sparam_accs=samples.T @ phases)
    return original(sim, product, result, **kwargs)
measurement.port_result = from_stopped_records
selection = 'test_occupancy_gradient'
''',
    }
    if mutation.startswith('wave_'):
        changes[mutation] = '''
import rfx.measurement.coax_port as measurement
original = measurement.port_result
def raw_voltage(*args, **kwargs):
    s11, frequencies, metadata = original(*args, **kwargs)
    for data in metadata.values():
        data['forward_voltage'] = data['plane_voltages'][0]
    return s11, frequencies, metadata
measurement.port_result = raw_voltage
selection = 'test_wave_metadata'
'''
        if mutation == 'wave_a':
            changes[mutation] += '''
original_assert = contract.np.testing.assert_allclose
def check_off(actual, desired, **kwargs):
    if contract.np.shape(actual) != (2, 3):
        original_assert(actual, desired, **kwargs)
contract.np.testing.assert_allclose = check_off
'''
    script = common + changes[mutation] + '''
raise SystemExit(pytest.main(['tests/contracts/test_coax_port_s.py', '-q', '-o', 'addopts=', '-s', '-k', selection]))
'''
    result = subprocess.run([sys.executable, '-c', script], capture_output=True, text=True,
                            env=dict(os.environ, PYTEST_ADDOPTS=''))
    print(f'measurement mutation {mutation}: exit={result.returncode}', file=sys.stderr)
    print(result.stdout + result.stderr, file=sys.stderr)
    assert result.returncode == expected
    if expected:
        assert ('AssertionError' if mutation in ('bprime', 'wave_b') else 'NoneType') in result.stdout


METAL_CASES = {
    'M-a': ('check_isolation', 'test_staging_preserves_prepared_input', '''
from rfx.model.realization_report import preview_coax_port
import rfx.model.coax_metal as metal
original = metal.coax_port_metal
def preview_then_genuine(sim, root):
    preview_coax_port(sim, root, 'run_uniform')
    return original(sim, root)
metal.coax_port_metal = preview_then_genuine
'''),
    'M-b': ('check_seam', 'test_metal_matches_run_seam', '''
context._CampaignStaticsContext.metal = lambda self: self.realized()
'''),
    'M-e': ('check_cached', 'test_metal_cached_and_preflight_idempotent', '''
rewrite(context._CampaignStaticsContext, 'metal', "if getattr(self, '_metal_built', False):", 'if False:')
'''),
    'M-f': ('check_product_identity', 'test_no_coax_returns_product', '''
from rfx.model.coax_metal import CoaxMetal
original = context._CampaignStaticsContext.metal
def build_every_model(self):
    if self.sim._coaxial_ports:
        return original(self)
    root = self.realized()
    return CoaxMetal(root.lane, root.grid, root.periodic, root.edges, root.pec_mask, (), ())
context._CampaignStaticsContext.metal = build_every_model
'''),
    'M-j': ('check_refusal_fallback', 'test_base_refusal_returns_product', '''
rewrite(context._CampaignStaticsContext, 'metal', 'RfxRefusal', 'RfxUnsupported')
'''),
}


METAL_CASES.update({
    'M-b-bore': ('check_bore_report', 'test_bore_probe_is_live', METAL_CASES['M-b'][2]),
    'M-b-tip': ('check_tip_report', 'test_tip_probe_names_stamp', METAL_CASES['M-b'][2]),
    'M-c': ('check_tip_report', 'test_tip_probe_names_stamp', """
import rfx.preflight.ports as ports
rewrite(ports, '_validate_cfg_port_inside_pec',
        'names.extend(owner for owner in realized.owners(component, idx) if owner not in names)', 'pass')
from rfx import Simulation
Simulation._validate_cfg_port_inside_pec = ports._validate_cfg_port_inside_pec
"""),
    'M-d': ('check_short_report', 'test_declared_short_is_info', """
import rfx.preflight.ports as ports
from rfx import Simulation
rewrite(ports, '_check_coax_declared_short', 'severity="info"', 'severity="warning"')
Simulation._check_coax_declared_short = ports._check_coax_declared_short
"""),
    'M-g': ('check_lumped_report', 'test_lumped_preflight_keeps_product', """
import rfx.realized_geometry as geometry
import importlib
geometry = importlib.import_module('rfx.realized_geometry')
rewrite(geometry, 'realized_geometry', 'assembled = preview_port_stages(sim, assembled)',
        'assembled = preview_port_stages(sim, __import__("dataclasses").replace(assembled, pec_edges=ctx.metal().edges))')
import rfx.api as api
api._realized_geometry_fn = geometry.realized_geometry
"""),
    'M-h': ('check_pin_contact_report', 'test_named_pin_contact_is_not_short', """
import rfx.model.coax_metal as metal
rewrite(metal, 'coax_port_metal',
        'and any(np.any(e & s) for e, s in zip(owned, shell_edges))', '')
"""),
    'M-i': ('check_tip_report', 'test_tip_probe_names_stamp', """
import rfx.preflight.ports as ports
rewrite(ports, '_validate_cfg_port_inside_pec', 'return (*owned, *stamped)', 'return owned')
from rfx import Simulation
Simulation._validate_cfg_port_inside_pec = ports._validate_cfg_port_inside_pec
"""),
    'M-k': ('check_isolation', 'test_staging_preserves_prepared_input', """
import rfx.model.coax_metal as metal
from rfx.model.conductors import release_declaration_caches
original = metal.coax_port_metal
def release_then_build(sim, root):
    release_declaration_caches(sim)
    return original(sim, root)
metal.coax_port_metal = release_then_build
"""),
    'M-l': ('check_isolation', 'test_staging_preserves_prepared_input', """
import rfx.model.coax_metal as metal
original = metal.coax_port_metal
def clear_then_build(sim, root):
    sim._materials.clear()
    return original(sim, root)
metal.coax_port_metal = clear_then_build
"""),
})


CHECK_WITNESS = """
class Witness:
    def pytest_runtest_makereport(self, item, call):
        if call.when != 'call' or call.excinfo is None:
            return
        frames = []
        terminal = None
        traceback = call.excinfo.value.__traceback__
        while traceback is not None:
            frames.append(traceback.tb_frame.f_code)
            terminal = traceback
            traceback = traceback.tb_next
        code = getattr(contract, expected_check).__code__
        if expect_refusal:
            from rfx.errors import RfxRefusal
            matched = isinstance(call.excinfo.value, RfxRefusal) and code in frames
            marker = 'REFUSAL_IN_CHECK '
        else:
            matched = isinstance(call.excinfo.value, AssertionError) and frames[-1] is code
            rule = globals().get('witness_rule')
            if matched and rule is not None:
                import linecache
                line = linecache.getline(terminal.tb_frame.f_code.co_filename, terminal.tb_lineno).strip()
                if rule == 'table':
                    matched = line in ('assert actual.lane == lane', 'assert actual.rows == rows')
                elif rule == 'materials':
                    matched = (line == 'assert getattr(sim, name) == expected, name'
                               and terminal.tb_frame.f_locals.get('name') == '_materials')
            marker = 'ASSERTION_IN_CHECK '
        if matched:
            print(marker + expected_check + ' ' + item.nodeid, file=__import__('sys').stderr)
            if globals().get('witness_rule') is not None:
                print('ASSERTION_SITE ' + expected_check + ':' + str(terminal.tb_lineno)
                      + ' ' + line + ' label=' + str(terminal.tb_frame.f_locals.get('name')),
                      file=__import__('sys').stderr)
"""


def run_metal_mutation(case, mode):
    check, selection, defect = METAL_CASES[case]
    script = '''
import inspect
import textwrap
import pytest
import rfx.preflight.realization as context
import tests.contracts.test_coax_preflight_bore as contract
def rewrite(owner, name, old, new):
    fn = getattr(owner, name)
    source = textwrap.dedent(inspect.getsource(fn))
    assert old in source, (name, old)
    scope = dict(fn.__globals__)
    exec(compile(source.replace(old, new), inspect.getsourcefile(fn), 'exec'), scope)
    setattr(owner, name, scope[name])
'''
    rule = {'M-a': 'table', 'M-l': 'materials'}.get(case)
    script += f'expected_check = {check!r}\nexpect_refusal = {case == "M-j"!r}\nwitness_rule = {rule!r}\n' + CHECK_WITNESS
    script += f'contract.{check} = lambda *args: None\n' if mode == 'check_off' else defect
    script += f"\nraise SystemExit(pytest.main(['tests/contracts/test_coax_preflight_bore.py', '-q', '-o', 'addopts=', '--tb=short', '-k', {selection!r}], plugins=[Witness()]))\n"
    result = subprocess.run([sys.executable, '-c', script], capture_output=True, text=True,
                            env=dict(os.environ, PYTEST_ADDOPTS=''))
    print(f'{case} {mode}: exit={result.returncode}\n{result.stdout}\n{result.stderr}',
          file=sys.stderr)
    expected = 0 if mode == 'check_off' else 1
    assert result.returncode == expected
    assert ('passed' if expected == 0 else selection) in result.stdout
    if expected:
        marker = ('REFUSAL_IN_CHECK ' if case == 'M-j' else 'ASSERTION_IN_CHECK ') + check + ' '
        target = marker + 'tests/contracts/test_coax_preflight_bore.py::' + selection
        assert target in result.stderr
        if case == 'M-b':
            for route in ('standalone', 'lent'):
                for builder in ('a1', 'short_scene'):
                    assert target + '[' + route + '-' + builder + ']' in result.stderr
        if case in ('M-b-bore', 'M-b-tip', 'M-c', 'M-i'):
            for route in ('standalone', 'lent'):
                assert target + '[' + route + ']' in result.stderr


@pytest.mark.parametrize('case', METAL_CASES)
@pytest.mark.parametrize('mode', ['check_off', 'defect_restored'])
def test_metal_mutation(case, mode, capsys):
    if case in ('M-a', 'M-l', 'M-b', 'M-b-bore'):
        with capsys.disabled():
            run_metal_mutation(case, mode)
    else:
        run_metal_mutation(case, mode)


@pytest.mark.parametrize('selection', ['test_coax_gate_keeps_runner_realization_table',
    'test_finding_delivery_order_table and rg-rg and strict',
    'test_finding_delivery_order_table'])
def test_m_a_regression_rows(selection, capsys):
    """Run a regression pin and print its child outcome, green or red.

    Either child exit 0 or 1 passes; this pin is not mutation-backed.
    """
    script = "import pytest\n" + METAL_CASES['M-a'][2]
    script += f"raise SystemExit(pytest.main(['tests/contracts/test_coax_preflight_bore.py', '-q', '-o', 'addopts=', '--tb=short', '-k', {selection!r}]))"
    result = subprocess.run([sys.executable, '-c', script], capture_output=True, text=True,
                            env=dict(os.environ, PYTEST_ADDOPTS=''))
    with capsys.disabled():
        print(f'M-a regression {selection}: exit={result.returncode}\n{result.stdout}\n{result.stderr}', file=sys.stderr)
    assert result.returncode in (0, 1)


FALLBACK_CLAUSES = {
    'no-coax': ('self.sim._coaxial_ports and ', 'test_no_coax_returns_product', 'check_product_identity'),
    'nonuniform': ('self.lane == "uniform" and ', 'test_other_product_fallbacks[nonuniform]', 'check_fallback'),
    'none': (' and root is not None', 'test_other_product_fallbacks[none]', 'check_fallback'),
    'stamped': ("and not any(stage.stage == 'coax stamp' for stage in root.provenance)",
                'test_other_product_fallbacks[stamped]', 'check_fallback'),
    'traced': ("and not any(is_tracer(array) for array in\n                        jax.tree_util.tree_leaves((root.pec_cells, root.pec_edges)))",
               'test_traced_arrays_return_product[grad-cell]', 'check_fallback'),
    'refusal': ('except RfxRefusal:', 'test_base_refusal_returns_product', 'check_refusal_fallback'),
}


@pytest.mark.parametrize('clause', FALLBACK_CLAUSES)
def test_fallback_clause_mutation(clause):
    import inspect
    import textwrap
    from rfx.preflight.realization import _CampaignStaticsContext
    old, selection, check = FALLBACK_CLAUSES[clause]
    source = textwrap.dedent(inspect.getsource(_CampaignStaticsContext.metal))
    assert old in source
    new = 'except ():' if clause == 'refusal' else ''
    script = f"""
import pytest
import rfx.preflight.realization as context
import tests.contracts.test_coax_preflight_bore as contract
expected_check = {check!r}
expect_refusal = {clause == 'refusal'!r}
{CHECK_WITNESS}
scope = dict(context._CampaignStaticsContext.metal.__globals__)
exec({source.replace(old, new)!r}, scope)
context._CampaignStaticsContext.metal = scope['metal']
raise SystemExit(pytest.main(['tests/contracts/test_coax_preflight_bore.py::{selection}', '-q', '-o', 'addopts=', '--tb=short'], plugins=[Witness()]))
"""
    result = subprocess.run([sys.executable, '-c', script], capture_output=True, text=True,
                            env=dict(os.environ, PYTEST_ADDOPTS=''))
    print(f'fallback {clause}: exit={result.returncode}\n{result.stdout}\n{result.stderr}', file=sys.stderr)
    assert result.returncode == 1
    assert selection in result.stdout
    marker = ('REFUSAL_IN_CHECK ' if clause == 'refusal' else 'ASSERTION_IN_CHECK ') + check + ' '
    assert marker + 'tests/contracts/test_coax_preflight_bore.py::' + selection in result.stderr


if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__, "-q", "-s", "-o", "addopts="]))
