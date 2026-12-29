"""Independent formed-Hankel oracles for adaptive partial identification."""

from dataclasses import replace
import pickle
import sys

import numpy as np
import pytest
from scipy.optimize import linear_sum_assignment

from rfx import ringdown as rd
from rfx.measurement import _hankel_svd as hs
from rfx.measurement.matrix_pencil import _channel_divisors as channel_divisors
from rfx.measurement.matrix_pencil import _pencil as core_pencil
from rfx.sparams import _tail_witness as tw
from rfx.sparams._settling_warning import _memory_only_reason


def formed(y, columns, shift=0):
    rows = len(y) - columns
    indices = np.arange(rows)[:, None] + np.arange(columns)[None, :] + shift
    return np.concatenate([y[indices, ch] for ch in range(y.shape[1])], axis=1)


def rounding(y):
    n = 1 << (len(y) - 1).bit_length()
    u = np.finfo(np.float64).eps / 2
    eta = 2*u + 4*u/(1 - 4*u)*(np.sqrt(2) + 2*u)
    g = np.log2(n)*eta/(1 - np.log2(n)*eta)
    beta = 2*g + np.sqrt(2)*2*u/(1 - 2*u) + (y.shape[1] - 1)*u
    phi = np.linalg.norm(np.max(np.abs(np.fft.fft(y, n=n, axis=0)), axis=0))
    return beta*phi


def periodic(amplitudes):
    columns = len(amplitudes)
    phase = np.exp(2j*np.pi*np.arange(columns)/columns)
    return (phase[None, :]**np.arange(3*columns)[:, None] @ amplitudes)[:, None]


def gap_window():
    amplitudes = np.concatenate((np.geomspace(1, 2e-6, 17),
                                 [1.045e-6, .95e-6], np.linspace(.8e-6, 1e-7, 237)))
    return periodic(amplitudes)


def noise_window(wide=False):
    rng = np.random.default_rng(4)
    shape = (2048, 64) if wide else (780, 1)
    t = np.arange(shape[0])
    return (np.exp((-.001 + .4j)*t)[:, None]
            + 1e-4*(rng.standard_normal(shape) + 1j*rng.standard_normal(shape)))


def report(label, result):
    print(f"{label}: q={result.q}, b={result.b}, cause={result.cause or 'certified'}, "
          f"counter/F_full={result.counter/result.full_cost:.17g}", file=sys.stderr)


@pytest.mark.parametrize('channels', [1, 3])
@pytest.mark.parametrize('nd', [63, 64])
@pytest.mark.parametrize('complex_window', [False, True])
@pytest.mark.parametrize('shift', [0, 1])
def test_T1_products(channels, nd, complex_window, shift):
    rng = np.random.default_rng(8)
    y = rng.standard_normal((nd, channels)).astype(np.complex128)
    if complex_window:
        y += 1j*rng.standard_normal(y.shape)
    columns = nd//3
    op = hs._Hankel(y, columns)
    matrix = formed(y, columns, shift)
    bound = rounding(y)
    for adjoint, expected in ((False, matrix), (True, matrix.conj().T)):
        x = rng.standard_normal((expected.shape[1], 3)) + 1j*rng.standard_normal((expected.shape[1], 3))
        actual = op.product(x, adjoint=adjoint, shift=shift)
        errors = np.linalg.norm(actual - expected @ x, axis=0)
        assert np.all(errors <= bound*np.linalg.norm(x, axis=0))


def test_T2_two_sided_residual_and_rank():
    y = gap_window()
    matrix = formed(y, 256)
    full = np.linalg.svd(matrix, compute_uv=False)
    rank = int(np.count_nonzero(full > 1e-6*full[0]))
    assert full[rank - 1]/full[rank] == pytest.approx(1.10)
    result = hs._partial_svd(y, 256, 1e-6, lambda b: True)
    report('T2 gap', result)
    assert not result.cause
    assert result.q > 3
    assert np.count_nonzero(result.s > 1e-6*result.s[0]) == rank
    j = rank + 1
    v = result.vh[:j].conj().T
    left = matrix @ v - result.u[:, :j]*result.s[:j]
    right = matrix.conj().T @ result.u[:, :j] - v*result.s[:j]
    rho = np.sqrt(np.sum(np.abs(left)**2, axis=0) + np.sum(np.abs(right)**2, axis=0))
    assert np.max(rho) <= 2*np.sqrt(2)*rounding(y)


def test_T2_reorthonormalization_on_floor():
    y = periodic(np.concatenate((np.geomspace(1, 2e-6, 18), np.full(238, 1e-7))))
    matrix = formed(y, 256)
    full = np.linalg.svd(matrix, compute_uv=False)
    result = hs._partial_svd(y, 256, 1e-6, lambda b: True)
    report('T2 floor', result)
    assert not result.cause
    assert np.count_nonzero(result.s > 1e-6*result.s[0]) == np.count_nonzero(full > 1e-6*full[0])


def test_T3_block_doubles():
    y = periodic(np.concatenate((np.ones(40), np.zeros(216))))
    full = np.linalg.svd(formed(y, 256), compute_uv=False)
    result = hs._partial_svd(y, 256, 1e-6, lambda b: True)
    assert not result.cause
    assert result.b == 64
    assert np.count_nonzero(result.s > 1e-6*result.s[0]) == np.count_nonzero(full > 1e-6*full[0]) == 40


@pytest.mark.parametrize('noise', [1e-8, 1e-6, 1e-4])
def test_an_attempt_that_cannot_win_ends_early(noise):
    """A noise floor costs a small share of the full SVD's work, and the full SVD then gives its own result.

    Above the rank cut the noise fills every block. Below it the certificate converges slowly: without
    the smaller budget the attempt counts a fifth to all of the full SVD's operations, each 8 to 28 times slower.
    """
    rng = np.random.default_rng(1)
    t = np.arange(400)[:, None]
    y = sum(rng.standard_normal(4)*np.exp((-a + 1j*w)*t) for a, w in zip(np.geomspace(1e-4, 2e-2, 12), np.linspace(.03, 2.9, 12)))
    y = y + noise*np.max(np.abs(y))*rng.standard_normal(y.shape)
    columns = int(len(y)*rd.PENCIL_PARAMETER)
    y = y/np.sqrt(np.mean(np.abs(y)**2, axis=0))
    free, bounded = (hs._partial_svd(y, columns, 1e-6, lambda b: True, full_fits=f) for f in (False, True))
    assert free.counter > .2*free.full_cost
    assert bounded.cause == 'count' and bounded.counter < bounded.full_cost/hs.FULL_SVD_SPEED
    actual = rd._pencil(y, 1e-6, 1e-6, svd='partial', n_win=len(y))
    for a, e in zip(actual, core_pencil(y, 1e-6, 1e-6, pencil_parameter=rd.PENCIL_PARAMETER)):
        np.testing.assert_array_equal(a, e)


def test_a_sketch_that_misses_the_strongest_mode_does_not_call_the_block_full():
    """Channel phases hide a constant mode from the fixed first sketch; 32 modes of 1e-8 to 1e-6 of it stay visible."""
    n, columns, channels, b = 500, 165, 96, 32
    rng = np.random.default_rng(0)
    omega = (rng.standard_normal((channels*columns, b)) + 1j*rng.standard_normal((channels*columns, b)))/np.sqrt(2)
    seen = np.linalg.qr(omega.reshape(channels, columns, b).sum(axis=1).conj())[0]
    phases = np.ones(channels, complex)
    for _ in range(5000):
        phases -= seen @ (seen.conj().T @ phases)
        phases /= np.abs(phases)
    t = np.arange(n)[:, None]
    y = (1 + np.exp(2j*np.pi*t*np.arange(4, 129, 4)/(n-columns)) @ np.r_[8e-7, np.full(31, 4e-8)])[:, None]*phases
    y = y/np.sqrt(np.mean(np.abs(y)**2, axis=0))
    first = np.linalg.svd(formed(y, columns).conj().T @ np.linalg.qr(formed(y, columns) @ omega)[0], compute_uv=False)
    result = hs._partial_svd(y, columns, 1e-6, lambda b: True, full_fits=True)
    assert first[0] < 1e-3*np.linalg.norm(formed(y, columns), 2)
    assert (result.b, result.cause) == (32, '')


@pytest.mark.parametrize('wide', [False, True])
def test_T4_cost_stop_and_bit_exact_fallback(monkeypatch, wide):
    y = noise_window(wide)
    if wide:
        monkeypatch.setattr(rd, 'PENCIL_PARAMETER', 2016/2048)
    columns = int(len(y)*rd.PENCIL_PARAMETER)
    normalized = y/np.sqrt(np.mean(np.abs(y)**2, axis=0))
    result = hs._partial_svd(normalized, columns, 1e-6, lambda b: True)
    report('T4 noise', result)
    rows, width = len(y) - columns, columns*y.shape[1]
    k = min(rows, width)
    full_cost = 4*(6*max(rows, width)*k*k + 20*k**3)
    assert result.cause == 'count'
    assert result.full_cost == full_cost
    assert result.counter <= full_cost
    assert result.b <= k
    monkeypatch.setattr(rd, 'IDENTIFY_MEMORY_BOUND_BYTES', np.inf)
    actual = rd._pencil(y, 1e-6, 1e-6, svd='partial', n_win=len(y))
    weighted = y/channel_divisors(y, np.sqrt(np.mean(np.abs(y)**2, axis=0)), columns, 1e-6)
    matrix = formed(weighted, columns)
    shifted = formed(weighted, columns, 1)
    u, s, vh = np.linalg.svd(matrix, full_matrices=False)
    rank = max(int(np.count_nonzero(s > 1e-6*s[0])), 1)
    lam = np.linalg.eigvals((u[:, :rank].conj().T @ shifted @ vh[:rank].conj().T)/s[:rank, None])
    valid = np.isfinite(lam) & (np.abs(lam) > 0)
    n_invalid = int(np.sum(~valid))
    lam = lam[valid]
    growing = np.abs(lam) > 1 + 1e-6
    expected = (lam[~growing], rank, lam[growing], n_invalid, s)
    for a, e in zip(actual, expected):
        np.testing.assert_array_equal(a, e)


@pytest.mark.parametrize('cause', ['count', 'block', 'linalg'])
def test_T5_unresolved_refusal_and_pickle(monkeypatch, cause):
    y = noise_window(wide=cause == 'count')
    if cause == 'count':
        monkeypatch.setattr(rd, 'PENCIL_PARAMETER', 2016/2048)
    columns = int(len(y)*rd.PENCIL_PARAMETER)
    rows, width = len(y) - columns, columns*y.shape[1]
    k = min(rows, width)
    needed = 1.87*16*(3*rows*width + rows*k + 2*k*width + 4*k*k)
    if cause == 'linalg':
        expected = core_pencil(y, 1e-6, 1e-6, pencil_parameter=rd.PENCIL_PARAMETER)
        original_svd = np.linalg.svd
        calls = 0

        def fail_once(*args, **kwargs):
            nonlocal calls
            calls += 1
            if calls == 1:
                raise np.linalg.LinAlgError('small SVD failed')
            return original_svd(*args, **kwargs)

        monkeypatch.setattr(np.linalg, 'svd', fail_once)
    monkeypatch.setattr(rd, 'IDENTIFY_MEMORY_BOUND_BYTES', needed - 1)
    with pytest.raises(rd.IdentificationMemoryRefused) as caught:
        rd._pencil(y, 1e-6, 1e-6, svd='partial', n_win=len(y))
    exc = caught.value
    assert exc.unresolved and exc.stage == 1
    assert exc.needed_bytes == needed
    assert exc.cause == cause
    clause = ("the partial SVD stopped on a LAPACK error" if cause == 'linalg' else
              "the partial SVD reached the full SVD's operation count" if cause == 'count'
              else f"a partial-SVD block of b={exc.block} exceeded the bound")
    assert clause in str(exc)
    assert _memory_only_reason(str(exc))
    restored = pickle.loads(pickle.dumps(exc))
    assert str(restored) == str(exc)
    assert restored.unresolved == exc.unresolved
    assert restored.cause == exc.cause and restored.block == exc.block
    if cause == 'linalg':
        calls = 0
        monkeypatch.setattr(rd, 'IDENTIFY_MEMORY_BOUND_BYTES', needed + 1)
        actual = rd._pencil(y, 1e-6, 1e-6, svd='partial', n_win=len(y))
        assert calls == 2
        for a, e in zip(actual, expected):
            np.testing.assert_array_equal(a, e)


def test_T6_deterministic_identification_and_settling(monkeypatch):
    y = periodic(np.concatenate((np.ones(40), np.zeros(472))))
    kw = dict(freq_max=.49, guard=None, svd='partial')
    models = [rd._identify(y, 1., 0, len(y), **kw) for _ in range(2)]
    np.testing.assert_array_equal(models[0].s, models[1].s)
    np.testing.assert_array_equal(models[0].c, models[1].c)
    captured: list = []
    identify = tw._IDENTIFICATION.identify

    def capture(*args, **kwargs):
        model = identify(*args, **kwargs)
        captured.append(model)
        return model

    monkeypatch.setattr(tw, '_IDENTIFICATION', replace(tw._IDENTIFICATION, identify=capture))
    for _ in range(2):
        tw.tail_share_witness([('mode', y)], 1., 0, [.1], freq_max=.49)
    assert len(captured) == 4
    for first, second in zip(captured[:2], captured[2:]):
        np.testing.assert_array_equal(first.s, second.s)
        np.testing.assert_array_equal(first.c, second.c)


def test_public_core_stays_full():
    y = noise_window()
    explicit = core_pencil(y, 1e-6, 1e-6, pencil_parameter=rd.PENCIL_PARAMETER, svd='full')
    default = core_pencil(y, 1e-6, 1e-6, pencil_parameter=rd.PENCIL_PARAMETER)
    for a, e in zip(default, explicit):
        np.testing.assert_array_equal(a, e)


def test_T7_settling_uses_partial_below_full_memory_bound(monkeypatch):
    """Both settling windows fit the partial charge; public identification refuses."""
    n_record, channels, b = 2048, 3, 32
    t = np.arange(n_record)[:, None]
    y = np.exp(t * (-np.array([.001, .002, .003])
                    + 2j*np.pi*np.array([.1, .2, .3])))
    windows = (n_record // 2, 3*n_record // 4)
    full_charges: list[float] = []
    partial_charges: list[int] = []
    for nd in windows:
        columns = int(rd.PENCIL_PARAMETER * nd)
        rows, width = nd - columns, channels * columns
        k = min(rows, width)
        n_fft = 1 << (nd - 1).bit_length()
        full_charges.append(1.87*16*(3*rows*width + rows*k + 2*k*width + 4*k*k))
        partial_charges.append(3*16*(channels*n_fft + 2*b*n_fft
                                    + 3*(rows + width)*b + 4*b*b))
    bound = (max(partial_charges) + min(full_charges)) / 2
    for partial_charge, full_charge in zip(partial_charges, full_charges):
        assert partial_charge < bound < full_charge
    monkeypatch.setattr(rd, 'IDENTIFY_MEMORY_BOUND_BYTES', bound)
    result = tw.tail_share_witness([('mode', y)], 1., 0, [.1], freq_max=.49)
    assert result.status in ('pass', 'fail')
    assert 'identification would need ' not in result.reason
    with pytest.raises(rd.IdentificationMemoryRefused) as caught:
        rd.identify(y, 1., n_record // 2, n_record, freq_max=.49)
    assert caught.value.stage == 1
    assert caught.value.needed_bytes == full_charges[0]
    assert not caught.value.unresolved


def test_T8_certified_partial_poles():
    """Certified multi-channel poles meet B2 against independently perturbed full runs.

    A successful core tuple denotes certified; unresolved cores return a cause.
    This window needs no decimation, so recorded and decimated samples coincide.
    """
    rng = np.random.default_rng(0)
    t = np.arange(768)[:, None]
    poles = -np.array([.001, .002, .003, .004, .005, .006]) + 2j*np.pi*np.array(
        [.05, .1, .15, .2, .25, .3])
    coefficients = rng.standard_normal((6, 3)) + 1j*rng.standard_normal((6, 3))
    y = np.exp(t*poles) @ coefficients
    y += 1e-9*np.max(np.abs(y))*(rng.standard_normal(y.shape) + 1j*rng.standard_normal(y.shape))
    kw = dict(freq_max=.49, guard=None)
    partial = rd._identify(y, 1., 0, len(y), svd='partial', **kw)
    full = rd._identify(y, 1., 0, len(y), svd='full', **kw)
    assert partial.D == full.D == 1
    partial_core = core_pencil(y, 1e-6, 1e-6, pencil_parameter=rd.PENCIL_PARAMETER,
                               svd='partial', fits=lambda b: True)
    cause = partial_core.cause if isinstance(partial_core, hs._PartialSVD) else 'certified'
    assert cause == 'certified'
    full_core = core_pencil(y, 1e-6, 1e-6, pencil_parameter=rd.PENCIL_PARAMETER)
    assert partial_core[1] == full_core[1] == 6
    lam_full, lam_partial = np.exp(full.s), np.exp(partial.s)
    assert len(lam_partial) == len(lam_full) == 6
    sigma = np.zeros(len(lam_full))
    for seed in range(1, 6):
        perturbation = np.random.default_rng(seed)
        g = perturbation.standard_normal(y.shape) + 1j*perturbation.standard_normal(y.shape)
        perturbed = rd._identify(y + 2.**-52*g, 1., 0, len(y), svd='full', **kw)
        lam_perturbed = np.exp(perturbed.s)
        assert len(lam_perturbed) == len(lam_full)
        rows, cols = linear_sum_assignment(np.abs(lam_full[:, None] - lam_perturbed))
        sigma[rows] = np.maximum(sigma[rows], np.abs(lam_full[rows] - lam_perturbed[cols]))
    normalized = y/np.sqrt(np.mean(np.abs(y)**2, axis=0))
    eps = np.finfo(np.float64).eps
    c = 2*np.sqrt(2)*rounding(normalized)/(eps*partial.singular_values[0])
    rows, cols = linear_sum_assignment(np.abs(lam_full[:, None] - lam_partial))
    delta = np.abs(lam_full[rows] - lam_partial[cols])
    bars = 2*c*np.maximum(sigma[rows], eps*np.abs(lam_full[rows]))
    for index, difference, bar in zip(rows, delta, bars):
        print(f'T8 pair {index}: delta={difference:.17g}, bar={bar:.17g}', file=sys.stderr)
    assert np.all(delta <= bars)
