"""Stdlib-only V3 startup and append transport.

Install only in an ephemeral job venv with --install VENV; --remove VENV
removes only this bootstrap. Startup never imports numerical packages. Launch
coverage is conservative: a launch without a matching start is unobserved.
Counters follow launch order within a node/context, not OS process identity.
"""
import atexit
import importlib.util
import inspect
import json
import os
from pathlib import Path
import subprocess
import sys
import threading

_PLUGIN = 'scripts.diagnostics.record_end_census'
_PREFIX = '_C08_CENSUS_'
_STATE = None
_LOCK = threading.RLock()


def emit(row):
    """One O_APPEND write per row; short writes fail rather than split rows."""
    state = _STATE
    if state is None:
        return
    if state['child'] and 'node' in row:
        row = {**row, 'child_node': row['node'], 'node': state['node']}
    data = (json.dumps({'node': state['node'], 'context': state['context'], **row},
                       sort_keys=True) + '\n').encode()
    if os.write(state['fd'], data) != len(data):
        raise OSError('short census append')
    if row.get('kind') == 'values':
        state['values'] += 1
        if not row['arrays']:
            emit({'kind': 'unobserved', 'role': row['role'], 'index': row['index'],
                  'reason': 'no_host_arrays_or_traced_values'})


def set_node(node):
    """Root test attribution; child node remains the launching parent test."""
    if _STATE is not None and not _STATE['child']:
        _STATE['node'] = node


def reserve(kind):
    with _LOCK:
        state = _STATE
        key = (state['node'], kind)
        index = state['launches'].get(key, 0)
        state['launches'][key] = index + 1
        context = f"{state['context']}/{kind}:{index}"
        emit({'kind': 'child_launch', 'child_context': context, 'method': kind})
        return state['node'], context


def next_index(role):
    with _LOCK:
        key = (_STATE['node'], role)
        index = _STATE['indices'].get(key, 0)
        _STATE['indices'][key] = index + 1
        return index


def metadata(node, context):
    return {'C08_CENSUS_SUBPROCESSES': '1', 'C08_CENSUS_OUT': _STATE['output'],
            _PREFIX + 'NODE': node, _PREFIX + 'CONTEXT': context}


def _load_observer():
    state = _STATE
    if state['observer'] is None:
        module = sys.modules.get(_PLUGIN)
        if module is None:
            spec = importlib.util.spec_from_file_location(
                _PLUGIN, Path(__file__).with_name('record_end_census.py'))
            module = importlib.util.module_from_spec(spec)
            sys.modules[_PLUGIN] = module
            spec.loader.exec_module(module)
        module._NODE = state['node']
        module._COUNTS = state['counts']
        state['observer'] = module
    return state['observer']


def _profile(frame, event, result):
    state = _STATE
    if event == 'call' and frame.f_globals.get('__name__') == 'multiprocessing.util' and frame.f_code.co_name == 'spawnv_passfds':
        node, context = reserve('spawn')
        emit({'kind': 'unobserved', 'child_context': context,
              'reason': 'multiprocessing_spawn_or_forkserver_bypasses_popen_metadata'})
    if event == 'call' and frame.f_globals.get('__name__') == 'warnings' and frame.f_code.co_name == '_showwarnmsg':
        msg = frame.f_locals['msg']
        caller = frame.f_back
        emitter = None
        while caller is not None:
            if '/rfx/' in caller.f_code.co_filename:
                emitter = 'rfx/' + caller.f_code.co_filename.split('/rfx/')[-1] + ':' + caller.f_code.co_name
                break
            caller = caller.f_back
        emit({'kind': 'warning', 'category': msg.category.__name__, 'message': str(msg.message),
              'emitter': emitter, 'source': 'rfx' if emitter else 'other'})
    elif event == 'return' and state['node']:
        filename, name = frame.f_code.co_filename, frame.f_code.co_name
        if ('/rfx/' in filename and (name in ('run', 'forward', 'optimize', 'compute_rcs', 'gradient_record_length_witness') or name.startswith('compute_') and 's_matrix' in name)
                or '/tests/' in filename and name.startswith('test_') and (not state['child'] or 'rfx' in sys.modules)):
            try:
                _load_observer()._profile(frame, event, result)
            except Exception as exc:
                emit({'kind': 'unobserved', 'reason': type(exc).__name__})
    prior = state['prior']
    if prior is not None and prior is not _profile:
        prior(frame, event, result)


def _end():
    if _STATE is not None:
        emit({'kind': 'child_end' if _STATE['child'] else 'root_end',
              'value_records': _STATE['values'],
              'profiler_active': sys.getprofile() is _profile})


def install(child=False):
    """Instrument process creation only; numerical env and callables are untouched."""
    global _STATE
    if _STATE is not None:
        return
    output = str(Path(os.environ['C08_CENSUS_OUT']).resolve())
    _STATE = dict(output=output, fd=os.open(output, os.O_WRONLY | os.O_CREAT | os.O_APPEND, 0o600),
                  node=os.environ.get(_PREFIX + 'NODE', '') if child else '',
                  context=os.environ.get(_PREFIX + 'CONTEXT', 'root') if child else 'root',
                  child=child, launches={}, counts={}, indices={}, observer=None, values=0,
                  prior=sys.getprofile())
    original = subprocess.Popen.__init__
    signature = inspect.signature(original)

    def launch(self, *args, **kwargs):
        bound = signature.bind(self, *args, **kwargs)
        node, context = reserve('popen')
        env = dict(bound.arguments.get('env') if bound.arguments.get('env') is not None else os.environ)
        env.update(metadata(node, context))
        bound.arguments['env'] = env
        try:
            result = original(*bound.args, **bound.kwargs)
        except BaseException as exc:
            emit({'kind': 'child_launch_failed', 'child_context': context, 'reason': type(exc).__name__})
            raise
        emit({'kind': 'child_created', 'child_context': context})
        return result

    subprocess.Popen.__init__ = launch
    if hasattr(os, 'register_at_fork'):
        pending = threading.local()

        def before():
            pending.context = reserve('fork')

        def parent():
            del pending.context

        def forked():
            global _LOCK
            node, context = pending.context
            del pending.context
            _LOCK = threading.RLock()
            _STATE.update(node=node, context=context, child=True, launches={}, counts={}, indices={},
                          observer=None, values=0)
            sys.setprofile(_profile)
            emit({'kind': 'child_start', 'method': 'fork', 'end_guaranteed': False})

        os.register_at_fork(before=before, after_in_parent=parent, after_in_child=forked)

    def audit(event, args):
        if event in ('os.posix_spawn', 'os.exec', 'subprocess.Popen'):
            emit({'kind': 'coverage', 'method': event,
                  'reason': 'requires_matching_child_start; native_launch_or_site_disabled_may_be_unobserved'})

    sys.addaudithook(audit)
    sys.setprofile(_profile)
    threading.setprofile(_profile)
    atexit.register(_end)
    emit({'kind': 'child_start' if child else 'root_start',
          'method': 'site' if child else 'pytest',
          'coverage': 'python_site_children_and_fork; spawn_bypass_requires_matching_start'})


def bootstrap():
    """Called by the job-local .pth, including python -c with another cwd."""
    if os.environ.get('C08_CENSUS_SUBPROCESSES') != '1' or not os.environ.get(_PREFIX + 'CONTEXT'):
        return
    plugins = os.environ.get('PYTEST_PLUGINS')
    if plugins is not None:
        os.environ['PYTEST_PLUGINS'] = ','.join(p for p in plugins.split(',') if p.strip() != _PLUGIN)
    install(child=True)
    os.environ.pop(_PREFIX + 'CONTEXT', None)
    os.environ.pop(_PREFIX + 'NODE', None)


def main():
    """Manage a single owned .pth file; never select global site-packages."""
    import argparse
    parser = argparse.ArgumentParser(description=__doc__)
    actions = parser.add_mutually_exclusive_group(required=True)
    actions.add_argument('--install', action='store_true')
    actions.add_argument('--remove', action='store_true')
    parser.add_argument('venv', type=Path)
    args = parser.parse_args()
    try:
        manage_bootstrap(args.venv, remove=args.remove)
    except ValueError as exc:
        parser.error(str(exc))


def manage_bootstrap(venv, *, remove=False):
    """Manage only the owned bootstrap inside an ephemeral job venv."""
    venv = Path(venv).resolve()
    if not (venv / 'pyvenv.cfg').is_file() or venv == Path(sys.base_prefix).resolve():
        raise ValueError('an ephemeral job venv with pyvenv.cfg is required')
    sites = list(venv.glob('lib/python*/site-packages'))
    if len(sites) != 1:
        raise ValueError('expected one venv site-packages directory')
    if not sites[0].resolve().is_relative_to(venv):
        raise ValueError('site-packages must be inside the ephemeral venv')
    target = sites[0] / '_c08_record_end_census.pth'
    if target.is_symlink():
        raise ValueError('refusing a symlink bootstrap')
    directory = str(Path(__file__).resolve().parent)
    active = "os.environ.get('C08_CENSUS_SUBPROCESSES') == '1' and os.environ.get('_C08_CENSUS_CONTEXT')"
    content = (f'import os, sys, importlib; _c08_active = {active}; '
               f'sys.path.insert(0, {directory!r}) if _c08_active else None; '
               "importlib.import_module('record_end_census_child').bootstrap() if _c08_active else None\n")
    if not remove:
        if target.exists() and target.read_text() != content:
            raise ValueError('refusing to replace a different bootstrap')
        target.write_text(content)
    elif target.exists():
        if target.read_text() != content:
            raise ValueError('refusing to remove a different bootstrap')
        target.unlink()


if __name__ == '__main__':
    main()
