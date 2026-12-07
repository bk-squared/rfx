"""Ringdown forward primals obey the cross-trace bars against a fresh eager call."""

from collections import defaultdict
import json

import jax
import jax.numpy as jnp
import numpy as np
import pytest

from rfx.ringdown import RingdownSpec
from rfx.ringdown import _jax as rj
from tests.contracts.test_forward_result_transforms import (
    FREQS, _arrays, _box_scene, _compare, _make_forward, _transform,
)


BAR_TABLE = {
    'time_series': 'per-step',
    'settling_echo_bound': 'per-step',
    "settling_echo_bound['n_max']": 'exact',
    's_params': 'summed',
    'ringdown._channels': 'per-step',
    'ringdown.s_params': 'summed',
    'ringdown.s_params_long': 'summed',
    'ringdown._accs': 'summed',
    'ringdown._s_plain': 'summed',
    'ringdown.probe_spectra': 'summed',
    'ringdown.probe_spectra_long': 'summed',
    'ringdown._status': 'integer',
    'ringdown._pole_counts': 'integer',
    'ringdown._pole_budgets': 'integer',
    'ringdown.pole_mask': 'integer',
    'ringdown.pole_mask_long': 'integer',
    'ringdown.poles': 'reported',
    'ringdown.poles_long': 'reported',
    'ringdown._consistency': 'reported',
    'ringdown.freqs': 'bytes',
    'ringdown._cells': 'per-step',
    'ringdown._echo_index': 'per-step',
    "ringdown._echo_index['n_max']": 'exact',
}
TRANSFORMS = ('jit', 'grad', 'value_and_grad', 'vjp', 'jvp', 'jacfwd')
RINGDOWN_FIELDS = (
    's_params', 's_params_long', 'freqs', '_channels', '_accs', '_s_plain',
    '_status', '_consistency', '_pole_counts', '_pole_budgets', 'poles',
    'poles_long', 'pole_mask', 'pole_mask_long', 'probe_spectra',
    'probe_spectra_long', '_cells', '_echo_index',
)


def _uniform_forward():
    """Use the uniform box with the graded rule evaluated at its own timestep."""
    sim = _box_scene()
    grid = sim._build_grid()
    eps = jnp.full(grid.shape, 2.2)
    required = (2.05 * 2 * np.linalg.norm([.012, .011, .005]) * np.sqrt(2.2)
                / 299792458.0 / float(grid.dt))
    upper = 2 * int(np.ceil(required))
    steps = next(n for n in range(upper - 2, upper + 2)
                 if n - round(n / 2) >= required)
    return lambda scale: sim.forward(
        n_steps=steps, skip_preflight=True, eps_override=eps * scale,
        port_s11_freqs=FREQS, ringdown=RingdownSpec())


def _capture(monkeypatch):
    """Record owned numpy windows at identify_window, then delegate unchanged."""
    captures = []
    original = rj.host_poles

    def host(identify_window, window, k_max, dt, freqs):
        def identify(w):
            captures.append(np.array(w, copy=True))
            return identify_window(w)

        return original(identify, window, k_max, dt, freqs)

    monkeypatch.setattr(rj, 'host_poles', host)
    return captures


def _result_arrays(result, failures):
    """Enumerate canonical forward arrays and every ringdown child without omissions."""
    rows = {name: value for name, value, _ in _arrays(result, children_only=False)}
    children, _ = result.ringdown.tree_flatten()
    if len(children) != len(RINGDOWN_FIELDS):
        failures.append('unclassified ringdown child count')
    for field, value in zip(RINGDOWN_FIELDS, children):
        for path, leaf in jax.tree_util.tree_flatten_with_path(value)[0]:
            if isinstance(leaf, (jax.Array, np.ndarray, np.generic)):
                rows['ringdown.' + field + jax.tree_util.keystr(path)] = leaf
    return rows


def _classification(name):
    """Only descendants of declared containers inherit their table entry."""
    if name in BAR_TABLE:
        return BAR_TABLE[name]
    root = name.split('[', 1)[0]
    return BAR_TABLE.get(root)


def _measure(label, name, got, want, kind, failures):
    """Print a single leaf measurement and defer every failure to the caller."""
    got, want = np.asarray(got), np.asarray(want)
    metadata = got.shape == want.shape and got.dtype == want.dtype
    peak = float(np.max(np.abs(want))) if want.size else 0.
    difference = (float(np.max(np.abs(got.astype(np.complex128)
                                            - want.astype(np.complex128))))
                  if metadata and want.size else 0. if metadata else float('inf'))
    differing = int(np.count_nonzero(got != want)) if metadata else None
    bar = (9 * float(np.spacing(np.float32(peak))) if kind == 'per-step'
           else 1e-4 * peak if kind == 'summed'
           else None if kind == 'reported' else 0.)
    ratio = (difference / bar if bar else 0. if difference == 0 else float('inf'))
    if kind == 'reported':
        ratio = None
    byte_equal = metadata and got.tobytes() == want.tobytes()
    print(json.dumps(dict(label=label, leaf=name, difference=difference, peak=peak,
                          bar=bar, ratio=ratio, differing_elements=differing,
                          shape=list(got.shape), reference_shape=list(want.shape),
                          dtype=got.dtype.str, reference_dtype=want.dtype.str,
                          byte_equal=byte_equal), sort_keys=True), flush=True)
    if kind is None:
        failures.append((label, name, 'unclassified'))
    elif kind != 'reported' and (not metadata or
            (not byte_equal if kind == 'bytes' else
             not (np.isfinite(difference) and difference <= bar))):
        failures.append((label, name, difference, bar, ratio))


def _windows(label, actual, expected, failures):
    """Match by shape and preserve multiplicity; order equal-shape captures by bytes."""
    groups = []
    for captures in (actual, expected):
        grouped = defaultdict(list)
        for value in captures:
            grouped[value.shape].append(value)
        groups.append(grouped)
    if not actual or not expected:
        failures.append((label, 'empty host capture'))
    left, right = groups
    for shape in sorted(set(left) | set(right)):
        got = sorted(left[shape], key=lambda a: (a.dtype.str, a.tobytes()))
        want = sorted(right[shape], key=lambda a: (a.dtype.str, a.tobytes()))
        _measure(label, f'host_window{shape}/multiplicity', np.asarray(len(got)),
                 np.asarray(len(want)), 'exact', failures)
        for index, (a, b) in enumerate(zip(got, want)):
            _measure(label, f'host_window{shape}/{index}', a, b, 'per-step', failures)


@pytest.mark.slow
@pytest.mark.parametrize('scene', ('R', 'UR'))
@pytest.mark.parametrize('kind', TRANSFORMS)
def test_ringdown_forward_primal(scene, kind, monkeypatch):
    """Measure all leaves and windows; report _cells presence, compare when shared."""
    failures = []
    captures = _capture(monkeypatch)
    jax.clear_caches()
    try:
        forward = _make_forward('R') if scene == 'R' else _uniform_forward()
        try:
            expected = jax.block_until_ready(forward(jnp.float32(1.0)))
        except (ValueError, NotImplementedError) as error:
            if scene != 'UR':
                raise
            print(json.dumps(dict(label='UR/plain', refusal=str(error))), flush=True)
            pytest.skip('UR forward refused: ' + str(error))
        plain_windows = list(captures)
        captures.clear()
        actual, _ = _transform(forward, scene, kind)
        jax.block_until_ready(actual)
        label = f'{scene}/{kind}'
        left = _result_arrays(actual, failures)
        right = _result_arrays(expected, failures)
        missing = left.keys() ^ right.keys()
        if any(name.split('[', 1)[0] != 'ringdown._cells' for name in missing):
            failures.append((label, 'array keys', sorted(left), sorted(right)))
        for name in sorted(left.keys() | right.keys()):
            if name not in left or name not in right:
                print(json.dumps(dict(label=label, leaf=name, missing=True)), flush=True)
                continue
            _measure(label, name, left[name], right[name], _classification(name), failures)
        _windows(label, captures, plain_windows, failures)
        assert not failures, failures
        _compare(actual, expected, label)
    finally:
        jax.clear_caches()
