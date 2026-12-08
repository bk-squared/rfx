"""Opt-in pytest record-end census: host values, statuses and warning counts.

Load with PYTEST_PLUGINS=scripts.diagnostics.record_end_census and set
C08_CENSUS_OUT to a JSONL path. Arrays are hashed with dtype and shape; no
numerical tolerance or rounding hides a changed returned bit. Traced values
are unavailable, never materialized. The profiler does not replace callables.
"""
import hashlib
import json
import os
from pathlib import Path
import sys
import numpy as np
import pytest

_OUTPUT = None
_NODE = ''
_COUNTS = {}
_PRIOR = None
_ARRAY_FIELDS = ('s_params', 's_matrix', 's11', 's21', 's12', 's22', 'freqs',
                 'time_series', 'state', 'ntff_data', 'ntff_reference_data',
                 'flux_monitors', 'dft_planes', 'grad', 'grad_long', 'ad_grad',
                 'fd_grad', 'eps_design', 'loss_history', 'ex', 'ey', 'ez',
                 'hx', 'hy', 'hz', 'E', 'H', 'data', 'acc', 'accum', 'spectrum')

def _values(value, path='', depth=0):
    """Fingerprint delivered values while leaving diagnostic arrays out."""
    from rfx.core.jax_utils import is_tracer
    if depth > 7 or is_tracer(value):
        return {}
    if isinstance(value, np.ndarray) or type(value).__module__.startswith(('jax', 'jaxlib')) and hasattr(value, 'shape'):
        array = np.asarray(value)
        if array.dtype.hasobject:
            return {}
        return {path: [array.dtype.str, list(array.shape), hashlib.sha256(array.tobytes()).hexdigest()]}
    if isinstance(value, dict):
        items = value.items()
    elif hasattr(value, '_fields'):
        items = ((name, getattr(value, name)) for name in value._fields)
    elif isinstance(value, (tuple, list)):
        items = enumerate(value)
    else:
        items = ((name, getattr(value, name)) for name in _ARRAY_FIELDS if hasattr(value, name))
    return {key: row for name, child in items
            if not any(word in str(name) for word in ('settling', 'witness', 'record_end'))
            for key, row in _values(child, f'{path}/{name}', depth + 1).items()}
def _write(row):
    if _OUTPUT is not None:
        _OUTPUT.write(json.dumps({'node': _NODE, **row}, sort_keys=True) + '\n')
        _OUTPUT.flush()

def _profile(frame, event, result):
    """Inspect only returned public products and test-local value arrays."""
    if not _NODE:
        return
    if event == 'call' and frame.f_globals.get('__name__') == 'warnings' and frame.f_code.co_name == '_showwarnmsg':
        msg = frame.f_locals['msg']
        _write({'kind': 'warning', 'category': msg.category.__name__, 'message': str(msg.message)})
    if event != 'return':
        return
    filename, name = frame.f_code.co_filename, frame.f_code.co_name
    public = '/rfx/' in filename and (name in ('run', 'forward', 'optimize', 'compute_rcs', 'gradient_record_length_witness') or name.startswith('compute_') and 's_matrix' in name)
    test = '/tests/' in filename and name.startswith('test_')
    if not public and not test:
        return
    role = ('tests/' + filename.split('/tests/')[-1] if test else 'rfx/' + filename.split('/rfx/')[-1]) + ':' + name
    index = _COUNTS.get(role, 0)
    _COUNTS[role] = index + 1
    try:
        values = _values(frame.f_locals if test else result)
    except Exception as exc:
        _write({'kind': 'unobserved', 'role': role, 'reason': type(exc).__name__})
        return
    witness = (getattr(result, 'settling_witness', None) if public and
               'settling_witness' in getattr(result, '_fields', ()) else None)
    status = witness.get('status') if isinstance(witness, dict) else None
    diagnostics = getattr(result, 'diagnostics', ()) if public else ()
    stops = [d.values.get('stop_step') for d in diagnostics if d.code == 'until_decay.stop']
    _write({'kind': 'values', 'role': role, 'index': index, 'arrays': values, 'status': status, 'stop_step': stops})
def pytest_configure(config):
    global _OUTPUT, _PRIOR
    output = os.environ.get('C08_CENSUS_OUT')
    if output:
        _OUTPUT = Path(output).open('w')
        _PRIOR = sys.getprofile()
        sys.setprofile(_profile)

@pytest.hookimpl(hookwrapper=True)
def pytest_runtest_protocol(item, nextitem):
    global _NODE
    _NODE = item.nodeid
    _COUNTS.clear()
    yield
    _NODE = ''
def pytest_warning_recorded(warning_message, when, nodeid, location):
    _write({'kind': 'warning', 'node': nodeid, 'category': warning_message.category.__name__, 'message': str(warning_message.message)})
def pytest_runtest_logreport(report):
    _write({'kind': 'outcome', 'node': report.nodeid, 'when': report.when, 'outcome': report.outcome})

def pytest_unconfigure(config):
    sys.setprofile(_PRIOR)
    if _OUTPUT is not None:
        _OUTPUT.close()
