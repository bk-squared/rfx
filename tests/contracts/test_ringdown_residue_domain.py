"""Independent host filtered-domain, reference, rank and memory contracts.

The true-pole allowance uses C1(a), C2 and C3's conventional constants:
Higham's first-order gamma/QR analysis (sections 2/4), and the LAPACK
least-squares perturbation form. It is not a rigorous libm enclosure.
Expected taps, gains, scalar sums and tails below never call production
filter, gain or fitting helpers. Only actual values use the injected QR.
"""

from dataclasses import fields, replace
from types import SimpleNamespace
from unittest.mock import Mock

import numpy as np
import pytest

from rfx import ringdown as rd
from rfx.measurement import matrix_pencil as raw
from rfx.measurement import residue_domain as domain
from rfx.measurement.record_end import IdentificationOps, _pole_contributions
from rfx.measurement.ringdown_resolution import completion_poles
from rfx.measurement.ringdown_tail import completion_tail


DT = .001
PRIMARY = np.array([-.15 + 2j*np.pi*4, -.30 + 2j*np.pi*7])
RESIDUES = np.array([1., .4+.3j])
BINS = 3 + np.arange(25)/4
U = 2.**-53
CASES = [(n, decay, 137.3, amplitude)
         for n in (8192, 12288, 16384)
         for decay in (0., -.01)
         for amplitude in (0., 1., 10., 100., 1000.)]
CASES += [(12288, -.01, frequency, amplitude)
          for frequency in (19., 139.) for amplitude in (1., 1000.)]
CASES += [(12288, -.0001, 8.5, amplitude) for amplitude in (1e-8, 1e-7)]


def _taps(q):
    """Literal normalized ideal low-pass sinc times a symmetric Hamming window."""
    j = np.arange(20*q+1, dtype=np.float64)
    taps = np.sinc((j-10*q)/q)/q * (.54-.46*np.cos(2*np.pi*j/(20*q)))
    return taps / np.sum(taps)


def _lattice(length, factors):
    delta, stride = 0, 1
    for q in factors:
        delta += 10*q*stride
        stride *= q
        length = (length+q-1)//q - 20
    return delta, stride, length


def _gains(s, factors, dt):
    gain = np.ones(len(s), dtype=np.complex128)
    stride = 1
    for q in factors:
        j = np.arange(20*q+1)
        gain *= np.array([np.sum(_taps(q)*np.exp(pole*(10*q-j)*stride*dt))
                          for pole in s])
        stride *= q
    return gain


def _filter(y, factors):
    """Direct linear convolution, independent of scipy's polyphase code."""
    result = np.asarray(y)
    for q in factors:
        taps = _taps(q)
        centre = 10*q
        result = np.column_stack([
            np.convolve(result[:, ch], taps, mode='full')[centre:centre+len(result):q][10:-10]
            for ch in range(result.shape[1])])
    return result


def _sum_exp(z, count):
    return complex(count) if z == 0 else np.expm1(count*z)/np.expm1(z)


def _kernel(s, frequencies, n, n0, dt):
    """C1(a): cancellation-free original-reference tail, never a polar power."""
    a = (s[None, :] - 2j*np.pi*np.asarray(frequencies)[:, None])*dt
    return dt*np.exp(n*a)*np.exp(-s[None, :]*n0*dt)/(-np.expm1(a))


def _finite_dft(s, c, n, frequencies, dt):
    return dt*np.array([sum(value*_sum_exp((pole-2j*np.pi*f)*dt, n)
                            for pole, value in zip(s, c)) for f in frequencies])


def _case(case):
    n, decay, frequency, amplitude = case
    s = np.r_[PRIMARY, decay+2j*np.pi*frequency]
    c = np.r_[RESIDUES, amplitude]
    y = np.exp(np.arange(n)[:, None]*DT*s[None, :]) @ c
    return y[:, None], s, c


def _projection(case, factors):
    """Closed scalar geometric Gram/RHS in original-window coordinates."""
    n = case[0]
    n0 = n//2
    y, source_s, source_c = _case(case)
    delta, stride, m = _lattice(n-n0, factors)
    gain = _gains(PRIMARY, factors, DT)
    source_gain = _gains(source_s, factors, DT)
    g = gain*np.exp(PRIMARY*delta*DT)
    h = source_c*source_gain*np.exp(source_s*(n0+delta)*DT)
    gram = np.array([[np.conj(g[j])*g[k]*_sum_exp(
        (np.conj(PRIMARY[j])+PRIMARY[k])*stride*DT, m)
        for k in range(2)] for j in range(2)])
    rhs = np.array([sum(np.conj(g[j])*h[k]*_sum_exp(
        (np.conj(PRIMARY[j])+source_s[k])*stride*DT, m)
        for k in range(len(source_s))) for j in range(2)])
    cstar = np.linalg.solve(gram, rhs)
    time = np.arange(m)*stride*DT
    basis = np.exp(time[:, None]*PRIMARY[None, :])*g[None, :]
    b = np.exp(time[:, None]*source_s[None, :]) @ h
    denominator = np.abs(_finite_dft(PRIMARY, RESIDUES, n, BINS, DT))
    return y[n0:], basis, b, cstar, denominator


def _allowance(case, factors, window, basis, b, cstar, denominator):
    """C2 keeps RHS error explicit; C3 budgets retained exponential columns."""
    n = case[0]
    n0 = n//2
    length = n-n0
    m, k = basis.shape
    gamma = lambda p: p*U/(1-p*U)
    taps = [_taps(q) for q in factors]
    total_taps = sum(len(h) for h in taps)
    tap_norm = np.prod([np.sum(np.abs(h)) for h in taps])
    singular = np.linalg.svd(basis, compute_uv=False)
    norm_b, sigma = singular[0], singular[-1]
    kappa = norm_b/sigma
    residual = b-basis@cstar
    theta = np.max(np.abs(PRIMARY))*length*DT
    delta_data = gamma(total_taps)*tap_norm*np.linalg.norm(window)
    delta_basis = (theta+4)*U*np.linalg.norm(basis, 'fro')
    d_f = delta_data/sigma + delta_basis*(np.linalg.norm(cstar)/sigma
                                         + np.linalg.norm(residual)/sigma**2)
    d_ls = gamma(m*k)*(kappa*np.linalg.norm(cstar)+np.linalg.norm(b)/sigma
                       + kappa**2*np.linalg.norm(residual)/norm_b)
    kernel = _kernel(PRIMARY, BINS, n, n0, DT)
    omega = 2*np.pi*BINS[:, None]
    a = (PRIMARY[None, :]-1j*omega)*DT
    q = DT*(np.abs(PRIMARY)[None, :]+np.abs(omega)+np.abs(PRIMARY[None, :]-1j*omega))
    c_ref = (n*(q+np.abs(a))+2*n0*DT*np.abs(PRIMARY)[None, :]
             + q*np.abs(np.exp(a)/np.expm1(a))+8)
    w = np.linalg.norm(kernel, axis=1)/denominator
    terms = np.abs(cstar[None, :]*kernel)
    return np.array([2*d_f*w, 2*d_ls*w,
                     gamma(n+k)*np.sum(terms, axis=1)/denominator,
                     U*np.sum(c_ref*terms, axis=1)/denominator])


def _real_spy(monkeypatch):
    calls = []

    def observed(y, s, dt, *, column_reference=False):
        calls.append((y.shape, np.array(s), dt, column_reference))
        return raw._fit_residues(y, s, dt, column_reference=column_reference)

    monkeypatch.setattr(rd, '_fit_residues', observed)
    return calls


@pytest.mark.parametrize('case', CASES)
def test_true_pole_real_blocked_qr_allowance(monkeypatch, case):
    n = case[0]
    factors = (5,) if n == 8192 else (5, 5)
    window, basis, b, cstar, denominator = _projection(case, factors)
    calls = _real_spy(monkeypatch)
    actual = rd._fit_host_residue_domain(window, PRIMARY, DT, factors=factors, n_ref=n//2)
    _, stride, m = _lattice(len(window), factors)
    assert len(calls) == 1 and calls[0][0] == (m, 1)
    assert calls[0][2:] == (stride*DT, True)
    assert np.array_equal(calls[0][1], PRIMARY)
    kernel = _kernel(PRIMARY, BINS, n, n//2, DT)
    difference = np.abs(kernel@(actual.coefficients[:, 0]-cstar))/denominator
    pieces = _allowance(case, factors, window, basis, b, cstar, denominator)
    for j, frequency in enumerate(BINS):
        assert difference[j] <= np.sum(pieces[:, j]), (
            'blocked-QR projection allowance', case, frequency, difference[j],
            tuple(pieces[:, j]), 'rfx.measurement.matrix_pencil._fit_residues', calls[0][0])


def _mask(model, n):
    edge = np.log1p(1e-6)/model.D
    resolved = np.abs(model.s.real*model.dt) >= edge
    static = ((np.abs(model.s.imag/(2*np.pi)) < 1/(n*model.dt))
              & (np.abs(np.abs(np.exp(model.s*model.dt))-1) < 1e-6))
    return resolved | static


@pytest.mark.parametrize('n', [8192, 12288, 16384])
@pytest.mark.parametrize('amplitude', [1., 10., 100., 1000.])
def test_identified_poles_restore_raw_objective_visibility(monkeypatch, n, amplitude):
    y, _, _ = _case((n, 0., 137.3, amplitude))
    calls = _real_spy(monkeypatch)
    model = rd.identify(y, DT, n//2, n, freq_max=10.)
    assert calls and calls[0][0] == (model.n_decimated, 1)
    assert calls[0][2:] == (model.D*DT, True)
    selected = _mask(model, n)
    assert np.array_equal(completion_poles(model, n)[1], selected)
    basis = np.exp(np.arange(n//2)[:, None]*DT*model.s[None, :])
    norms = np.linalg.norm(basis, axis=0)
    restored = np.linalg.lstsq(basis/norms, y[n//2:],
                              rcond=np.finfo(np.float64).eps*max(len(basis), len(model.s)))[0]/norms[:, None]
    kernel = _kernel(model.s[selected], BINS, n, n//2, DT)
    truth = _kernel(PRIMARY, BINS, n, 0, DT) @ RESIDUES
    denominator = np.abs(_finite_dft(PRIMARY, RESIDUES, n, BINS, DT))
    corrected_tail = completion_tail(model, n-1, BINS)[:, 0]
    restored_tail = kernel @ restored[selected, 0]
    e_corrected = np.max(np.abs(corrected_tail-truth)/denominator)
    e_restored = np.max(np.abs(restored_tail-truth)/denominator)
    assert e_restored >= 1000*e_corrected, ('raw-objective visibility', n, amplitude,
                                           e_restored, e_corrected)


@pytest.mark.parametrize('n', [8192, 12288, 16384])
def test_clean_identified_tail_uses_the_clean_oracle(n):
    """Keep the existing clean completion oracle's 1e-9 relative-max bar."""
    y, _, _ = _case((n, 0., 137.3, 0.))
    model = rd.identify(y, DT, n//2, n, freq_max=10.)
    infinite = DT*np.sum(RESIDUES[None, :]/(-np.expm1(
        (PRIMARY[None, :]-2j*np.pi*BINS[:, None])*DT)), axis=1)
    completed = (_finite_dft(PRIMARY, RESIDUES, n, BINS, DT)
                 + completion_tail(model, n-1, BINS)[:, 0])
    assert np.max(np.abs(completed-infinite))/np.max(np.abs(infinite)) < 1e-9


@pytest.mark.parametrize('factors', [(5,), (5, 5)])
@pytest.mark.parametrize('real', [False, True])
def test_independent_filter_projection_multichannel(factors, real):
    length, n0 = 4096, 123
    s = np.r_[PRIMARY, PRIMARY.conjugate()] if real else PRIMARY
    c = np.array([[1., .1+.3j], [.4+.3j, 3.-2j]])
    c = np.r_[c, c.conjugate()] if real else c
    y = np.exp(np.arange(length)[:, None]*DT*s) @ c
    y = y.real if real else y
    retained = _filter(y, factors)
    delta, stride, m = _lattice(length, factors)
    original_rows = delta+stride*np.arange(m)
    basis = np.exp(original_rows[:, None]*DT*s)*_gains(s, factors, DT)
    expected = np.linalg.lstsq(basis, retained, rcond=None)[0]
    actual = rd._fit_host_residue_domain(y, s, DT, factors=factors, n_ref=n0)
    np.testing.assert_allclose(actual.coefficients, expected, rtol=1e-10, atol=1e-12)
    np.testing.assert_allclose(actual.coefficients, c, rtol=1e-10, atol=1e-12)
    assert actual.diagnostics is not None


@pytest.mark.parametrize('column_reference', [False, True])
def test_d1_is_the_exact_injected_raw_operation(column_reference):
    s = np.array([-.02+.2j, .002+.3j, -.02+.2j])
    y = np.exp(np.arange(100)[:, None]*s) @ np.array([[1., 2.], [.4, .2], [0., 0.]])
    expected = raw._fit_residues(y, s, 1., column_reference=column_reference)
    fit = Mock(wraps=raw._fit_residues)
    actual = domain._ResidueDomain(y, y, (), 1., 37).fit(s, fit, column_reference=column_reference)
    assert actual.coefficients.tobytes() == expected.tobytes()
    assert actual.diagnostics is None
    assert fit.call_count == 1
    assert fit.call_args.args[0] is y and fit.call_args.args[1] is s
    assert fit.call_args.args[2] == 1.
    assert fit.call_args.kwargs == ({'column_reference': True} if column_reference else {})


@pytest.mark.parametrize('growth', [1., 200.])
def test_joint_original_end_reference_and_record_end(monkeypatch, growth):
    length, n0, factors = 4096, 211, (5,)
    s = np.array([PRIMARY[0], growth+2j*np.pi*3])
    t = np.arange(length)*DT
    expected = np.array([[.8+.1j], [.4-.2j]])
    y = np.exp(t[:, None]*s[None, :]) if growth == 1. else np.empty((length, 2), complex)
    y[:, 0] = np.exp(t*s[0])
    y[:, 1] = np.exp((t-t[-1])*s[1])
    window = y@expected
    calls = _real_spy(monkeypatch)
    result = rd._fit_host_residue_domain(window, s, DT, factors=factors, n_ref=n0,
                                         column_reference=True)
    np.testing.assert_allclose(result.coefficients, expected, rtol=1e-9, atol=1e-11)
    assert calls[-1][3] is True and calls[-1][0][0] == 800
    original_start = rd._fit_host_residue_domain(window, s, DT, factors=factors, n_ref=n0)
    start_expected = expected.copy()
    start_expected[1] *= np.exp(-s[1]*t[-1])
    np.testing.assert_allclose(original_start.coefficients, start_expected, rtol=1e-9, atol=1e-11)
    model = rd.RingdownModel(s[:1], expected[:1], n0, DT, 10., .9, factors, 5, 2,
                            length, 800, 1, 0, 0, np.ones(2), s_growing=s[1:])
    series = np.r_[np.zeros((n0, 1)), window]
    observed = Mock(wraps=rd._fit_host_residue_domain)
    operations = IdentificationOps(rd.identify, rd.judge_growing_poles, rd._static_pole,
                                    rd._fit_residues, rd.RingdownPole, observed)
    bins = np.array([3., 4.])
    denominator = np.ones((2, 1))
    detail = _pole_contributions(model, series, bins, denominator, (n0+length)*DT,
                                 identification=operations,
                                 growth=SimpleNamespace(growing_share_per_bin=np.zeros(2)))
    expected_dft = DT*np.exp(-2j*np.pi*bins[:, None]*(n0+np.arange(length))*DT) @ (
        np.exp((t-t[-1])*s[1])[:, None]*expected[1])
    np.testing.assert_allclose(detail['discarded growing'], np.abs(expected_dft[:, 0]),
                               rtol=1e-9, atol=1e-11)
    assert observed.call_count == 1
    assert observed.call_args.kwargs['factors'] == factors
    assert observed.call_args.kwargs['n_ref'] == n0
    assert observed.call_args.kwargs['fit'] is rd._fit_residues


@pytest.mark.parametrize('svd', ['full', 'partial'])
def test_identify_kept_and_discarded_joint_use_one_domain(monkeypatch, svd):
    length, n0, factors = 4096, 43, (5,)
    s = np.array([PRIMARY[0], 1.+2j*np.pi*3])
    t = np.arange(length)*DT
    window = (np.exp(t*s[0]) + .4*np.exp((t-t[-1])*s[1]))[:, None]
    expected_end = .4
    monkeypatch.setattr(rd, '_identification_plan', lambda *args: (factors, 800))
    pencil = Mock(return_value=(np.exp(s[:1]*5*DT), 2, np.exp(s[1:]*5*DT), 0, np.ones(2)))
    monkeypatch.setattr(rd, '_pencil', pencil)
    calls = _real_spy(monkeypatch)
    model = rd._identify(np.r_[np.zeros((n0, 1)), window], DT, n0, n0+length,
                         freq_max=10., svd=svd)
    assert len(calls) == 2 and [len(call[1]) for call in calls] == [1, 2]
    assert all(call[0] == (800, 1) and call[2:] == (5*DT, True) for call in calls)
    expected_retained = _filter(window, factors)
    expected_basis = np.exp((50+5*np.arange(800))[:, None]*DT*s[:1])*_gains(s[:1], factors, DT)
    kept = np.linalg.lstsq(expected_basis, expected_retained, rcond=None)[0]
    np.testing.assert_allclose(model.c, kept, rtol=1e-9, atol=1e-11)
    rms = np.sqrt(np.mean(np.abs(window)**2, axis=0))
    np.testing.assert_allclose(model.growing_amplitude, [expected_end/rms[0]], rtol=1e-9)
    assert model.window_rms.tobytes() == rms.tobytes()
    assert model.n_ref == n0 and model.n_window == length


def test_rank_rejects_duplicate_retained_columns_before_real_fit():
    window = np.ones((1000, 1), complex)
    retained = _filter(window, (5,))
    fit = Mock(wraps=raw._fit_residues)
    s = np.array([PRIMARY[0], PRIMARY[0]])
    with pytest.raises(ValueError, match='retained-basis rank.*required K=2'):
        domain._ResidueDomain(window, retained, (5,), DT, 0).fit(s, fit)
    fit.assert_not_called()


def test_rank_normalization_does_not_square_small_finite_gains():
    s = PRIMARY
    window = np.ones((1000, 1), complex)
    operation = domain._ResidueDomain(window, _filter(window, (5,)), (5,), DT, 0)
    operation._check_rank(s, np.array([1e-300+1e-300j, 1e-310j]), 5)
    with pytest.raises(ValueError, match='required K=2'):
        operation._check_rank(np.repeat(s[:1], 2), np.array([1e-300, 1e-310]), 5)


@pytest.mark.parametrize('kind', ['data', 'retained', 'pole', 'coefficients', 'zero_gain', 'overflow'])
def test_numerical_failure_reasons(kind, monkeypatch):
    window = np.ones((1000, 1), complex)
    retained = _filter(window, (5,))
    s = PRIMARY.copy()
    fit = raw._fit_residues
    if kind == 'data':
        window[0] = np.nan
    elif kind == 'retained':
        retained[0] = np.inf
    elif kind == 'pole':
        s[0] = np.nan
    elif kind == 'coefficients':
        fit = lambda *args, **kwargs: np.full((2, 1), np.inf)
    elif kind == 'zero_gain':
        monkeypatch.setattr(domain, 'firwin', lambda *args, **kwargs: np.zeros(101))
    else:
        monkeypatch.setattr(domain._ResidueDomain, '_gain',
                            lambda self, poles: (np.full(2, 1e-300+0j), 5, 1.))
        fit = lambda *args, **kwargs: np.full((2, 1), 1e100+0j)
    with pytest.raises(ValueError, match='retained-basis (numerical failure|rank.*required K=2)'):
        domain._ResidueDomain(window, retained, (5,), DT, 11).fit(s, fit)


@pytest.mark.parametrize('silent', [False, True])
def test_private_diagnostics_independent_pooled_definitions(silent):
    n, factors = 4096, (5,)
    t = np.arange(n)*DT
    column = np.exp(PRIMARY[0]*t)+7*np.exp(2j*np.pi*137.3*t)
    y = np.column_stack([column, 30*column+.3*np.exp(PRIMARY[1]*t), np.zeros(n)])
    if silent:
        y[:] = 0
    retained = _filter(y, factors)
    result = rd._fit_host_residue_domain(y, PRIMARY, DT, factors=factors, n_ref=57)
    delta, stride, m = _lattice(n, factors)
    basis = np.exp((delta+stride*np.arange(m))[:, None]*DT*PRIMARY)*_gains(PRIMARY, factors, DT)
    residual = basis@result.coefficients-retained
    rho_energy = np.sum(np.abs(residual)**2, axis=0)
    filtered_energy = np.sum(np.abs(retained)**2, axis=0)
    energy = np.sum(np.abs(y)**2, axis=0)
    pass_gain = np.prod([np.sum(_taps(q)) for q in factors])
    with np.errstate(divide='ignore', invalid='ignore'):
        rho = np.sqrt(rho_energy/filtered_energy)
        pooled_rho = np.sqrt(np.sum(rho_energy)/np.sum(filtered_energy))
        eta = 1-stride*filtered_energy/(abs(pass_gain)**2*energy)
        pooled_eta = 1-stride*np.sum(filtered_energy)/(abs(pass_gain)**2*np.sum(energy))
    detail = result.diagnostics
    assert detail is not None
    np.testing.assert_allclose(detail.residual_ratio_by_channel, rho, rtol=1e-9, atol=1e-12, equal_nan=True)
    np.testing.assert_allclose(detail.residual_ratio, pooled_rho, rtol=1e-9, atol=1e-12, equal_nan=True)
    np.testing.assert_allclose(detail.above_nyquist_energy_fraction_by_channel, eta,
                               rtol=1e-10, atol=1e-12, equal_nan=True)
    np.testing.assert_allclose(detail.above_nyquist_energy_fraction, pooled_eta,
                               rtol=1e-10, atol=1e-12, equal_nan=True)
    assert np.isnan(detail.residual_ratio_by_channel[-1])
    assert np.isnan(detail.above_nyquist_energy_fraction_by_channel[-1])


def test_d1_diagnostic_definition_and_optional_absence(monkeypatch):
    y = np.column_stack([np.arange(20.), np.zeros(20)])
    detail = domain._diagnostics(y, y, np.zeros(2), 1, 1.)
    assert detail.above_nyquist_energy_fraction_by_channel[0] == 0
    assert np.isnan(detail.above_nyquist_energy_fraction_by_channel[1])
    assert detail.above_nyquist_energy_fraction == 0
    n, factors = 4096, (5,)
    y = np.exp(np.arange(n)[:, None]*DT*PRIMARY) @ RESIDUES[:, None]
    from rfx.ringdown._pencil import _check_identification_memory

    needed = _check_identification_memory(n, (800, 1), r=2, bound=np.inf,
                                          pencil_parameter=.33, factors=factors, itemsize=16)
    monkeypatch.setattr(rd, 'IDENTIFY_MEMORY_BOUND_BYTES', needed)
    absent = rd._fit_host_residue_domain(y, PRIMARY, DT, factors=factors, n_ref=0)
    assert absent.diagnostics is None
    np.testing.assert_allclose(absent.coefficients[:, 0], RESIDUES, rtol=1e-10)
    monkeypatch.setattr(rd, 'IDENTIFY_MEMORY_BOUND_BYTES', np.inf)
    monkeypatch.setattr(domain, '_diagnostics', Mock(side_effect=MemoryError('optional only')))
    absent = rd._fit_host_residue_domain(y, PRIMARY, DT, factors=factors, n_ref=0)
    assert absent.diagnostics is None and np.isfinite(absent.coefficients).all()


def test_masks_and_backward_public_constructors():
    n = 4096
    edge = np.log1p(1e-6)/5
    s = np.array([0., -.1+2j*np.pi*4, -.1*edge/DT+2j*np.pi*7, .1*edge/DT+2j*np.pi*8])
    model = rd.RingdownModel(s, np.ones((4, 1)), 31, DT, 10., .9, (5,), 5,
                            4, n, 800, 0, 0, 0, np.ones(4))
    assert np.array_equal(completion_poles(model, n)[1], [True, True, False, False])
    forbidden = set(field.name for field in fields(domain._ResidueFitDiagnostics)) | {'diagnostics'}
    assert not forbidden.intersection(field.name for field in fields(rd.RingdownModel))
    assert not forbidden.intersection(field.name for field in fields(rd.RingdownReport))
    operations = IdentificationOps(rd.identify, rd.judge_growing_poles, rd._static_pole,
                                    rd._fit_residues, rd.RingdownPole)
    assert operations._fit_residue_domain is None
    assert replace(model).c.tobytes() == model.c.tobytes()


@pytest.mark.parametrize('n_win', [60, 120, 180])
def test_adopted_stage2_fixture_really_has_capacity_rank(n_win):
    k = int(.33*n_win)
    y = np.sum(np.exp(2j*np.pi*(np.arange(k)+.5)[None, :]
                      * np.arange(2*n_win)[:, None]/k), axis=1)
    model = rd.identify(y-y[n_win:].mean(), 1., n_win, 2*n_win, freq_max=.5)
    assert model.factors == () and model.D == 1 and model.n_decimated == n_win
    assert model.rank == k


def test_host_memory_sum_and_preallocation_order(monkeypatch):
    n, nd, k, channels, factors = 4096, 800, 2, 1, (5,)
    width = k+channels
    target = 2**20//(16*width)
    count = min((nd+target-1)//target, max(1, nd//width))
    block = (nd+count-1)//count
    primitive = 1.71*16*5*(block*width+width**2)
    expected = {
        'original_complex_reservation': 16*n*channels, 'live_real_window': 0,
        'retained_stack': nd*channels*16, 'primitive': primitive,
        'pencil_outputs': (8+16)*264+2*16*k+8*(2*channels+3*k),
        'evidence_masks': n*channels+nd*channels+k+k*channels,
        'norms_and_sums': 3*8*k, 'gain_phase_reference': 9*16*k+4*8*k+5*k,
        'gain_stage_vectors': (3*8+3*16)*101,
        'coefficients': 4*16*k*channels,
        'rank_rows': 3*16*block*k+2*8*block*k+3*8*block,
        'rank_qr': 16*((block+k)*k+2*k**2)+8*k,
        'diagnostic_rows': 3*16*block*k+3*16*block*channels+2*8*block*channels+3*8*block,
        'filter_inputs_outputs': 16*(n+(n+21*5-1)//5+1),
        'filter_taps_and_copies': 8*101+16*(101*2+106*3)}
    assert domain._host_memory_components(n, (nd, channels), k, factors, 16) == expected
    y = np.exp(np.arange(n)[:, None]*DT*PRIMARY) @ RESIDUES[:, None]
    original_decimate = rd._decimate
    decimate = Mock(wraps=original_decimate)
    calls = _real_spy(monkeypatch)
    monkeypatch.setattr(rd, '_decimate', decimate)
    needed = primitive
    monkeypatch.setattr(rd, 'IDENTIFY_MEMORY_BOUND_BYTES', needed-1)
    with pytest.raises(rd.IdentificationMemoryRefused) as caught:
        rd._fit_host_residue_domain(y, PRIMARY, DT, factors=factors, n_ref=9)
    assert caught.value.stage == 2 and caught.value.needed_bytes == needed
    assert not calls
    decimate.assert_not_called()
    monkeypatch.setattr(rd, 'IDENTIFY_MEMORY_BOUND_BYTES', np.inf)
    rd._fit_host_residue_domain(y, PRIMARY, DT, factors=factors, n_ref=9)
    assert len(calls) == 1 and calls[0][0] == (nd, channels)
    assert calls[0][2:] == (5*DT, True)
    assert decimate.call_count == 1


@pytest.mark.parametrize('svd,partial_fits,checks', [
    ('full', True, 1), ('partial', False, 2), ('partial', True, 0),
])
@pytest.mark.parametrize('factors,nd', [((), 4096), ((5,), 800), ((5, 5), 140)])
def test_base_pre_pencil_check_order(monkeypatch, svd, partial_fits, checks, factors, nd):
    """Normalization, planning, filtering and full-SVD checks keep base order."""
    from importlib import import_module

    n = 4096
    y = np.exp(np.arange(n)[:, None]*DT*PRIMARY) @ RESIDUES[:, None]
    events = []
    original_check = rd._check_identification_memory
    pencil_module = import_module(rd._pencil.__module__)
    monkeypatch.setattr(pencil_module, '_partial_fits', lambda *args: partial_fits)

    def planner(*args):
        events.append('plan')
        return factors, nd

    def decimate(window, actual_factors):
        assert window.dtype == np.complex128 and actual_factors == factors
        events.append('filter')
        return np.zeros((nd, 1), complex)

    def check(n_win, shape, **kwargs):
        events.append(('check', kwargs.get('r')))
        assert n_win == n and shape == (nd, 1)
        assert not kwargs.get('factors')
        return original_check(n_win, shape, **kwargs)

    def pencil(window, *args, **kwargs):
        events.append('pencil')
        assert kwargs == ({} if svd == 'full' or not partial_fits
                          else {'svd': 'partial', 'n_win': n})
        return np.exp(PRIMARY*DT*(np.prod(factors) if factors else 1)), 2, [], 0, np.ones(2)

    monkeypatch.setattr(rd, '_identification_plan', planner)
    monkeypatch.setattr(rd, '_decimate', decimate)
    monkeypatch.setattr(rd, '_check_identification_memory', check)
    monkeypatch.setattr(rd, '_pencil', pencil)
    rd._extract_identification(y, DT, 0, n, freq_max=10., guard=.9,
                               sv_rel=1e-6, unit_tol=1e-6, svd=svd)
    assert events == ['plan'] + (['filter'] if factors else []) + [('check', None)]*checks + ['pencil']


@pytest.mark.parametrize('frequency,decay,amplitude', [(137.3, -.01, 1000.), (19., -.01, 1.),
                                                       (8.5, -.0001, 1e-8)])
def test_omitted_content_keeps_its_full_convergent_truth(frequency, decay, amplitude):
    n = 12288
    y, s, c = _case((n, decay, frequency, amplitude))
    full_truth = _kernel(s, BINS, n, 0, DT) @ c
    primary_truth = _kernel(PRIMARY, BINS, n, 0, DT) @ RESIDUES
    extra_truth = _kernel(s[-1:], BINS, n, 0, DT)[:, 0]*c[-1]
    np.testing.assert_allclose(full_truth, primary_truth+extra_truth, rtol=1e-13, atol=1e-15)
    model = rd.identify(y, DT, n//2, n, freq_max=10.)
    assert np.isfinite(completion_tail(model, n-1, BINS)).all()
    assert np.array_equal(completion_poles(model, n)[1], _mask(model, n))
    assert not hasattr(model, 'missing_content_bound')


def test_rank_refusal_keeps_record_end_undetermined_outcome(monkeypatch):
    from rfx.sparams._tail_witness import tail_share_witness

    n = 8192
    y, _, _ = _case((n, 0., 137.3, 1.))
    monkeypatch.setattr(rd, '_identification_plan',
                        lambda length, *args: ((5,), (length+4)//5-20))
    duplicate = np.repeat(np.exp(PRIMARY[:1]*5*DT), 2)
    monkeypatch.setattr(rd, '_pencil', Mock(return_value=(duplicate, 2, np.empty(0), 0, np.ones(2))))
    calls = _real_spy(monkeypatch)
    with pytest.raises(ValueError, match='retained-basis rank.*required K=2'):
        rd.identify(y, DT, n//2, n, freq_max=10.)
    result = tail_share_witness([('mode', y)], DT, 0, BINS, freq_max=10.)
    assert result.status == 'undetermined'
    assert 'retained-basis rank' in result.reason and 'required K=2' in result.reason
    assert not calls


def test_small_finite_gain_keeps_a_representable_real_qr_fit(monkeypatch):
    gains = np.array([1e-200+1e-200j, 2e-200-1e-200j])
    expected = RESIDUES[:, None]
    retained = np.exp(np.arange(180)[:, None]*(5*DT)*PRIMARY) @ (gains[:, None]*expected)
    window = np.zeros((1000, 1), complex)
    monkeypatch.setattr(domain._ResidueDomain, '_gain', lambda self, s: (gains, 5, 1.))
    observed = Mock(wraps=raw._fit_residues)
    result = domain._ResidueDomain(window, retained, (5,), DT, 19).fit(
        PRIMARY, observed, diagnostics=False)
    np.testing.assert_allclose(result.coefficients, expected, rtol=1e-10, atol=1e-12)
    assert observed.call_count == 1 and observed.call_args.args[0] is retained
    assert observed.call_args.args[2] == 5*DT


def _independent_memory_block(length, width):
    """Count balanced rows directly, without the production block planner."""
    target_rows = max(1, 2**20//(16*width))
    blocks = min((length+target_rows-1)//target_rows, max(1, length//width))
    return (length+blocks-1)//blocks


def _independent_retained_fit_storage(n, nd, channels, rank, capacity, factors, itemsize):
    """Report visible storage separately from the retained-QR refusal law."""
    block = _independent_memory_block(nd, rank+channels)
    primitive = 1.71*16*5*(block*(rank+channels)+(rank+channels)**2)
    parts = dict(
        original=16*n*channels,
        real=n*channels*itemsize if itemsize < 16 else 0,
        retained=nd*channels*itemsize,
        pencil=(8+16)*capacity+2*16*rank+8*(2*channels+3*rank),
        primitive=primitive,
        masks=n*channels+nd*channels+rank+rank*channels,
        norms=3*8*rank,
        gain=9*16*rank+4*8*rank+5*rank,
        gain_stages=sum((3*8+3*16)*(20*q+1) for q in factors),
        coefficients=4*16*rank*channels,
        rank_rows=3*16*block*rank+2*8*block*rank+3*8*block,
        rank_qr=16*((block+rank)*rank+2*rank**2)+8*rank,
        filter_arrays=0, filter_taps=0)
    length = n
    for q in factors:
        full_output = (length+21*q-1)//q+1
        parts['filter_arrays'] += channels*itemsize*(length+full_output)
        parts['filter_taps'] += 8*(20*q+1)+itemsize*(2*(20*q+1)+3*(21*q+1))
        length = (length+q-1)//q-20
    assert length == nd
    return parts


@pytest.mark.parametrize('n,factors', [
    (300, ()), (1750, (10,)), (3000, (6,)), (4096, (5,)),
    (6144, (5, 5)), (57200, (2,)), (60000, (6,)), (74650, (10,)),
])
@pytest.mark.parametrize('channels', [1, 2, 8, 72])
@pytest.mark.parametrize('itemsize', [8, 16])
def test_base_stage1_and_actual_rank_retained_stage2_bytes(monkeypatch, n, factors, channels, itemsize):
    """Pin base stage1 bytes and actual-rank QR bytes independently.

    Balanced blocks can make retained stage2 exceed the old pre-run bound.
    No inequality between that bound and actual-rank stage2 is required.
    """
    from rfx.ringdown import _pencil as pencil_function
    from importlib import import_module

    pencil_module = import_module(pencil_function.__module__)
    _, _, nd = _lattice(n, factors)
    columns = max(4, min(int(nd*.33), nd-2))
    rows = nd-columns
    capacity = min(rows, columns*channels)
    stage1 = 1.87*16*(3*rows*columns*channels+rows*capacity
                       +2*capacity*columns*channels+4*capacity**2)
    original_block = _independent_memory_block(n, capacity+channels)
    old_fit = 1.71*16*5*(original_block*(capacity+channels)+(capacity+channels)**2)
    admitted = max(stage1, old_fit)
    monkeypatch.setattr(rd, 'IDENTIFY_MEMORY_BOUND_BYTES', admitted)
    planner = lambda *args: (factors, nd)
    monkeypatch.setattr(pencil_module, '_identification_plan', planner)
    monkeypatch.setattr(rd, '_identification_plan', planner)
    plan = SimpleNamespace(probe_mode=False, lane='uniform', bins=np.array([.1]), n_steps=2*n,
                           n_start=n, dt=1., freq_max=.1, wire_entries=(),
                           identification_keys=tuple(range(channels)))
    pencil_module._check_run_identification_memory(plan)
    check = pencil_module._check_identification_memory
    stage1_actual = check(n, (nd, channels), bound=admitted, pencil_parameter=.33,
                          factors=factors, itemsize=itemsize)
    assert stage1_actual == (stage1 if factors else None)
    with pytest.raises(rd.IdentificationMemoryRefused) as caught:
        check(n, (nd, channels), bound=stage1-1, pencil_parameter=.33,
              factors=factors, itemsize=itemsize)
    assert caught.value.stage == 1 and caught.value.needed_bytes == stage1
    assert (caught.value.n_win, caught.value.Nd, caught.value.C,
            caught.value.L, caught.value.M, caught.value.k, caught.value.r) == (
                n, nd, channels, columns, rows, capacity, None)
    check(n, (nd, channels), bound=stage1, pencil_parameter=.33,
          factors=factors, itemsize=itemsize)
    for rank in sorted({1, 2, max(1, capacity//2), capacity}):
        if factors:
            parts = _independent_retained_fit_storage(
                n, nd, channels, rank, capacity, factors, itemsize)
            expected = parts['primitive']
        else:
            block = _independent_memory_block(n, rank+channels)
            expected = 1.71*16*5*(block*(rank+channels)+(rank+channels)**2)
            parts = {'primitive': expected}
        actual = check(n, (nd, channels), r=rank, bound=np.inf,
                       pencil_parameter=.33, factors=factors, itemsize=itemsize)
        assert actual == (expected if factors else None)
        with pytest.raises(rd.IdentificationMemoryRefused) as caught:
            check(n, (nd, channels), r=rank, bound=expected-1,
                  pencil_parameter=.33, factors=factors, itemsize=itemsize)
        assert caught.value.stage == 2 and caught.value.needed_bytes == expected
        assert caught.value.r == rank
        check(n, (nd, channels), r=rank, bound=expected, pencil_parameter=.33,
              factors=factors, itemsize=itemsize)


@pytest.mark.parametrize('n,freq_max,factors', [
    (600, 200., ()), (8192, 10., (5,)), (12288, 10., (5, 5)),
])
@pytest.mark.parametrize('real', [False, True])
def test_callback_poles_and_masks_are_identify_bits(n, freq_max, factors, real):
    """The residue-free operation agrees byte for byte on a successful fit."""
    y = np.exp(np.arange(n)[:, None]*DT*PRIMARY) @ RESIDUES[:, None]
    y = y.real if real else y
    model = rd.identify(y, DT, n//2, n, freq_max=freq_max)
    poles, mask = rd._identify_completion_poles(
        y, DT, n//2, n, n_record=n, freq_max=freq_max)
    expected_poles, expected_mask = completion_poles(model, n)
    assert model.factors == factors
    assert poles.dtype == expected_poles.dtype and poles.shape == expected_poles.shape
    assert poles.tobytes() == expected_poles.tobytes()
    assert mask.dtype == expected_mask.dtype and mask.shape == expected_mask.shape
    assert mask.tobytes() == expected_mask.tobytes()
    assert np.array_equal(mask, _mask(model, n))


def test_callback_static_unresolved_and_guard_masks_are_identify_bits(monkeypatch):
    """Mask decisions depend on poles, never their amplitude or residues."""
    n, stride = 8192, 5
    edge = np.log1p(1e-6)/stride
    s = np.array([0., -.1+2j*np.pi*4, -.1*edge/DT+2j*np.pi*7,
                  .1*edge/DT+2j*np.pi*8, -.1+.95j*np.pi/(stride*DT)])
    y = np.exp(np.arange(n)[:, None]*DT*s) @ np.ones((len(s), 1))
    monkeypatch.setattr(rd, '_pencil', Mock(return_value=(
        np.exp(s*stride*DT), len(s), np.empty(0), 0, np.ones(len(s)))))
    model = rd.identify(y, DT, n//2, n, freq_max=10.)
    poles, mask = rd._identify_completion_poles(
        y, DT, n//2, n, n_record=n, freq_max=10.)
    assert model.n_guard_dropped == 1
    assert poles.tobytes() == model.s.tobytes()
    assert mask.tobytes() == completion_poles(model, n)[1].tobytes()
    assert np.array_equal(mask, [True, True, False, False])
    assert np.array_equal(mask, _mask(model, n))


def _product_identify_callback(kind, n_record, n_window):
    """Bind the actual nested callback body to synthetic channel adapters.

    The port adapter supplies no port columns and one identification column;
    the probe callback keeps its real require_field check. Neither adapter
    replaces pole extraction, memory checks, masks or residue fitting.
    """
    from types import CodeType, FunctionType
    from rfx.ringdown import _probe_channels

    owner = (rd.RingdownForward._traced if kind == 'port'
             else _probe_channels.traced_probe_completion)
    code, = [value for value in owner.__code__.co_consts
             if isinstance(value, CodeType) and value.co_name == 'identify_window']
    spec = SimpleNamespace(guard=.9, sv_rel=1e-6, unit_tol=1e-6,
                           identification_probes=(((0., 0., 0.), 'Ez'),))
    bindings = dict(dt=DT, n=n_record, spec=spec, ref_hz=10.,
                    plan=SimpleNamespace(spec=spec), lane='uniform', host_pms=(),
                    local=(), identification_cols=[0])
    namespace = dict(owner.__globals__)
    if kind == 'port':
        namespace['_rebuild_channels'] = lambda *args: np.empty((n_window, 0))

    def cell(value):
        return (lambda: value).__closure__[0]

    return FunctionType(code, namespace, closure=tuple(cell(bindings[name]) for name in code.co_freevars))


@pytest.mark.parametrize('kind', ['port', 'probe'])
@pytest.mark.parametrize('failure', ['rank', 'nonfinite', 'memory'])
def test_host_residue_refusal_does_not_fail_callback(monkeypatch, failure, kind):
    """A real traced host callback keeps poles when the host fit refuses."""
    import jax.numpy as jnp
    from rfx.ringdown import _jax as rj
    from tests._x64_compat import enable_x64

    n = 8192
    y, _, _ = _case((n, 0., 137.3, 1.))
    y = y.real
    model = rd.identify(y, DT, n//2, n, freq_max=10.)
    expected_mask = _mask(model, n)
    identify_window = _product_identify_callback(kind, n, n//2)
    poles, mask = identify_window(y[n//2:])
    assert poles.tobytes() == model.s.tobytes()
    assert mask.tobytes() == completion_poles(model, n)[1].tobytes()
    if failure == 'memory':
        error = rd.IdentificationMemoryRefused(
            2, 2., 1., n_win=n//2, Nd=800, C=1, L=264, M=536, k=264, r=model.rank)
    else:
        error = ValueError('retained-basis rank: required K=2' if failure == 'rank'
                           else 'retained-basis numerical failure: non-finite coefficients')
    fit = Mock(side_effect=error)
    monkeypatch.setattr(rd, '_fit_host_residue_domain', fit)
    with pytest.raises(type(error), match='retained-basis|identification would need'):
        rd.identify(y, DT, n//2, n, freq_max=10.)
    fit.assert_called_once()

    with enable_x64():
        poles, masks, status, _arg, count = rj.host_poles(
            identify_window, jnp.asarray(y[n//2:]), len(model.s)+2, DT, BINS)
        poles, masks, status, count = map(np.asarray, (poles, masks, status, count))
    assert int(status) == rj.STATUS_OK and int(count) == len(model.s)
    assert poles[:len(model.s)].tobytes() == model.s.tobytes()
    assert np.array_equal(masks[:len(model.s)], np.where(expected_mask, 1, 2))
    assert np.array_equal(masks[len(model.s):], np.zeros(2, np.int32))
    fit.assert_called_once()


def test_callback_preserves_pole_failure_and_base_memory_refusal(monkeypatch):
    """Only host residue refusals are isolated; pole and base checks remain."""
    import jax.numpy as jnp
    from rfx.ringdown import _jax as rj
    from tests._x64_compat import enable_x64

    y = np.ones((4096, 1), complex)
    monkeypatch.setattr(rd, '_pencil', Mock(side_effect=ValueError('pole extraction failed')))

    def identify_window(window):
        return rd._identify_completion_poles(
            window, DT, 0, len(window), n_record=len(window), freq_max=10.)

    with pytest.raises(ValueError, match='pole extraction failed'):
        identify_window(y)
    with enable_x64():
        _poles, masks, status, _arg, count = rj.host_poles(
            identify_window, jnp.asarray(y), 4, DT, BINS)
        masks, status, count = map(np.asarray, (masks, status, count))
    assert int(status) == rj.STATUS_FAILED and int(count) == -1
    assert np.array_equal(masks, np.zeros(4, np.int32))
    error = rd.IdentificationMemoryRefused(
        1, 2., 1., n_win=4096, Nd=800, C=1, L=264, M=536, k=264, r=None)
    monkeypatch.setattr(rd, '_check_identification_memory', Mock(side_effect=error))
    with pytest.raises(rd.IdentificationMemoryRefused) as caught:
        identify_window(y)
    assert caught.value is error
    stage2_error = rd.IdentificationMemoryRefused(
        2, 2., 1., n_win=4096, Nd=800, C=1, L=264, M=536, k=264, r=2)
    monkeypatch.setattr(rd, '_pencil', Mock(return_value=(
        np.exp(PRIMARY*5*DT), 2, np.empty(0), 0, np.ones(2))))

    def check(n_win, shape, **kwargs):
        if kwargs.get('r') is not None:
            assert not kwargs.get('factors') and kwargs['r'] == 2
            raise stage2_error

    monkeypatch.setattr(rd, '_check_identification_memory', check)
    with pytest.raises(rd.IdentificationMemoryRefused) as caught:
        identify_window(y)
    assert caught.value is stage2_error
