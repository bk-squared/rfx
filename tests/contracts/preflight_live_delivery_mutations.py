"""Require the live-delivery contract's named checks to reject each policy mutation."""

import inspect
import sys

import pytest

from tests.contracts.test_preflight_live_delivery import (
    WAVEGUIDE_ROWS, capture_gate, capture_waveguide, check_site,
)


def restore_module_sinks(monkeypatch):
    """Restore both old handoffs while retaining the real calculator and audits."""
    from rfx import Simulation
    from rfx.sparams import waveguide

    original = inspect.unwrap(waveguide.compute_waveguide_s_matrix)
    source = inspect.getsource(original)
    for alias in ('_wg_warnings_nu', '_wg_warnings'):
        old = f'from rfx.preflight import _live as {alias}\n'
        assert source.count(old) == 1
        source = source.replace(old, f'import warnings as {alias}\n')
    namespace = dict(original.__globals__)
    exec(compile(source, original.__code__.co_filename, 'exec'), namespace)
    changed = namespace[original.__name__]
    monkeypatch.setattr(waveguide, 'compute_waveguide_s_matrix', changed)
    monkeypatch.setattr(Simulation, 'compute_waveguide_s_matrix', changed)


@pytest.mark.parametrize('name', WAVEGUIDE_ROWS)
@pytest.mark.parametrize('scene', ('mirror', 'near_cutoff'))
def test_m1_module_sinks(monkeypatch, name, scene):
    restore_module_sinks(monkeypatch)
    captured = capture_waveguide(name, scene, monkeypatch)
    with pytest.raises(AssertionError, match='C3: info'):
        check_site(name, captured, scene)
    print(f'MUTATION m1 row={name} scene={scene} check_site C3 red', file=sys.stderr)


@pytest.mark.parametrize('name', (*WAVEGUIDE_ROWS, 'gate'))
def test_m2_predicate_counts_info(monkeypatch, name):
    from rfx.preflight import _common

    monkeypatch.setattr(_common, 'is_preflight_warning',
                        lambda item: getattr(item, 'severity', 'warning') != 'error')
    captured = (capture_gate(monkeypatch) if name == 'gate'
                else capture_waveguide(name, 'near_cutoff', monkeypatch))
    with pytest.raises(AssertionError, match='C3: info'):
        check_site(name, captured, 'near_cutoff')
    print(f'MUTATION m2 row={name} check_site C3 red', file=sys.stderr)
