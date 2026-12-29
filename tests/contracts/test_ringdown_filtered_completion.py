"""Independent finite contracts for the common filtered traced estimator.

All oracles below are literal modes, scalar FIR sums, geometric series or
independently assembled dense equations. Production helpers appear only on
the actual side. No measured output supplies a fixture or a bound.
The *_CONTROLS tables declare prospective source mutations only. Each
anchor occurs once in its named production file. Predicate/rank controls
replace the complete assignment RHS, retaining indentation. Finite controls
target their matching group of test_filtered_nonfinite_status and its
isolated status7 assertion. Completion's predicate is in _jax.py; the other
predicates and ranks are in ringdown_blocked.py. Downstream literals remain
identical in baseline and mutant; each control has its own later source tree.

The r22 control restores the old compressed inverse projection and weighted
shared pole step. R_A times that zero-primal step feeds the unchanged outer
step, whose tangent applies R_A inverse. No expected derivative comes from
that control. Its m=3 node must reach the named finite derivative or ds_dot
assertion. The raw control must also fail the unchanged production node
tests/unit/sparams/test_ringdown_incident_normalization.py::
test_run_and_forward_return_the_same_normalized_spectra at its 1e-4 assertion.
F/gain invocation assertions stay active before visibility. Every intended
red is prospective until separately authorized execution; setup/import
failure does not count as detection.
"""

from contextlib import nullcontext
from collections import namedtuple
from fractions import Fraction
from types import SimpleNamespace
import math
import sys

import jax
import jax.numpy as jnp
import numpy as np
import pytest

from rfx import ringdown as rd
from rfx.measurement import ringdown_blocked as blocked
from rfx.ringdown import _jax as rj
from tests._x64_compat import enable_x64

DT = 1.2148552052451076e-12
N, START, FMAX = 8000, 4000, 4e9
BINS = 1.5e9+1e7*np.arange(201)
MODES = (
    (2.03e9, 60., .4, .50*np.exp(.3j), .15*np.exp(-1.1j), .3, -.2),
    (2.51e9, 100., -.3, .40*np.exp(-.7j), .50*np.exp(2j), -.5, .4),
    (2.95e9, 80., .2, .20*np.exp(1.9j), .25*np.exp(.4j), .2, .1),
    (3.40e9, 40., -.5, .25*np.exp(-2.5j), .10*np.exp(1.2j), -.1, .6),
)
REASONS = {
    5: 'the traced filtered residue basis is numerically rank deficient at the working precision',
    6: 'the traced filtered pole-derivative system is numerically rank deficient at the working precision',
    7: 'the traced filtered residue fit produced non-finite evidence or overflow at the working precision',
}
PREDICATE_CONTROLS = (
    ('input', 'input_finite =', 'input_finite = jnp.asarray(True)'),
    ('filtered', 'filtered_finite =', 'filtered_finite = jnp.asarray(True)'),
    ('gain', 'gain_finite =', 'gain_finite = jnp.asarray(True)'),
    ('normalization', 'normalization_finite =', 'normalization_finite = jnp.asarray(True)'),
    ('factor', 'factor_finite =', 'factor_finite = jnp.asarray(True)'),
    ('coefficient', 'coefficient_finite =', 'coefficient_finite = jnp.asarray(True)'),
    ('stacked', 'stacked_finite =', 'stacked_finite = jnp.asarray(True)'),
    ('compression', 'compression_finite =', 'compression_finite = jnp.asarray(True)'),
    ('transport', 'transport_finite =', 'transport_finite = jnp.asarray(True)'),
    ('completion', 'completion_finite =', 'completion_finite = jnp.asarray(True)'),
)
RANK_CONTROLS = (
    ('basis_ok =', 'basis_ok = jnp.asarray(True)', 'test_filtered_basis_rank_status',
     'working-precision basis status / zero/duplicate actual retained basis is status5'),
    ('stacked_ok =', 'stacked_ok = jnp.asarray(True)', 'test_filtered_stacked_rank_m40_status',
     'nonzero dependent active stacked columns are status6, not7'),
)
MERGE_CONTROLS = tuple(
    (path, "st = jnp.where(st == rj.STATUS_OK, aux.get('fit_status', rj.STATUS_OK), st)",
     'st = st', 'test_filtered_status_reaches_reports', 'merged traced status')
    for path in ('rfx/ringdown/__init__.py', 'rfx/ringdown/_probe_channels.py')
)
REASON_CONTROLS = tuple(
    ('rfx/ringdown/__init__.py', f'return "{reason}"',
     'return "the host identification failed"', 'test_filtered_status_reaches_reports',
     'exact traced reason survives successful host report / exact early failure note')
    for reason in REASONS.values()
)
DEFECT_CONTROLS = (
    ('gain_derivative', 'rfx/measurement/ringdown_blocked.py',
     'value*(derivative+(time+original_reference)*gain)',
     'value*((time+original_reference)*gain)',
     'test_filtered_gain_jvp', 'analytic gain/displacement JVP'),
    ('r22_inverse', 'rfx/measurement/ringdown_blocked.py',
     '    return _tri(ra, h[:, None], adjoint=True)',
     '''    from rfx.ringdown._jax import _pole_step
    q2 = _tri(_r22, th-jnp.matmul(jnp.conj(r12).T, q1, precision=HIGHEST), adjoint=True)
    ghat = (_r22[:, None, :]*(c0.T*weights[:, None]*nt[None, :])[None, :, :]).reshape(-1, len(mask))
    old_step = _pole_step(q2, ghat, weights, mask)
    return jnp.matmul(ra, old_step[:, None], precision=HIGHEST)''',
     'test_filtered_short_window_derivative', 'short-window finite derivative / ds_dot'),
    ('raw_fit', 'rfx/measurement/ringdown_blocked.py',
     '        return _filtered_fit(y, s0, dt, mask, factors, pole_step, constant_poles,\n'
     '                             return_bounded=return_bounded, guard=guard)',
     '''        _filtered_data(y, factors)
        _filtered_geometry(s0, dt, len(y), factors)
        raw = fit_window(y, s0, dt, mask, pole_step=pole_step, constant_poles=constant_poles)
        result = (*raw, jnp.asarray(0, jnp.int32))
        if return_bounded:
            result = (*result, raw[1])
        return result if guard is None else (result, jnp.int32(0))''',
     'test_filtered_common_objective_visibility', '1000-fold common-objective visibility'),
)

GROWING_CONTROLS = (
    ('growing_refit_transport', 'rfx/measurement/ringdown_blocked.py',
     '    dc += (geometry[5]*ds)[:, None]*c0\n', '',
     'test_filtered_growing_pole_derivative', 'growing moving-basis dc'),
    ('growing_original_reference', 'rfx/measurement/ringdown_blocked.py',
     'value*(derivative+(time+original_reference)*gain)',
     'value*(derivative+(time)*gain)',
     'test_filtered_growing_pole_derivative', 'growing moving-basis dc'),
)


def _modes(p=0.):
    """The independently transcribed frequency, Q and amplitude identities."""
    poles, residues, dpoles, dresidues = [], [], [], []
    for f0, q0, qs, r0, r1, a0, a1 in MODES:
        w = 2*np.pi*f0*np.exp(-p/2)
        q = q0*(1+qs*p)
        alpha = w/(2*q)
        dw, dq = -w/2, q0*qs
        dalpha = dw/(2*q)-w*dq/(2*q*q)
        slope = np.array([a0, a1])
        for sign in (1, -1):
            base = np.array([r0, r1]) if sign > 0 else np.conj([r0, r1])
            poles.append(-alpha+sign*1j*w)
            dpoles.append(-dalpha+sign*1j*dw)
            residues.append(base*(1+slope*p))
            dresidues.append(base*slope)
    return tuple(np.asarray(a) for a in (poles, residues, dpoles, dresidues))


def _series():
    s, c, ds, dc = _modes()
    t = np.arange(N)*DT
    e = np.exp(t[:, None]*s)
    return (e@c).real, (e@dc+(t[:, None]*e*ds)@c).real


def _infinite():
    s, c, ds, dc = _modes()
    lam = np.exp(s*DT)
    z = np.exp(-2j*np.pi*BINS*DT)
    den = 1-lam[None, :]*z[:, None]
    return (DT*(1/den)@c,
            DT*((1/den)@dc+((z[:, None]/den**2)*(lam*ds*DT)[None, :])@c))


def _taps(q):
    """Normalized ideal sinc times the literal symmetric Hamming window."""
    l = np.arange(20*q+1)
    h = np.sinc((l-10*q)/q)/q*(.54-.46*np.cos(2*np.pi*l/(20*q)))
    return h/np.sum(h)


def _filter(a, factors):
    """Independent scalar-tap sums at the declared original support indices."""
    a = np.asarray(a)
    for q in factors:
        m = (len(a)+q-1)//q-20
        out = np.zeros((m, *a.shape[1:]), dtype=np.result_type(a, np.float64))
        for l, h in enumerate(_taps(q)):
            out += h*a[20*q-l:20*q-l+m*q:q]
        a = out
    return a


def _rel(a, b):
    peak = np.max(np.abs(b))
    assert peak > 0
    return np.max(np.abs(np.asarray(a)-b))/peak


def _complete(y, s, dt, bins, start, factors, mask=None, mutation=None):
    if mask is None:
        mask = np.ones(len(s), np.int32)
    arg = np.asarray(s)[None, :]*dt-2j*np.pi*np.asarray(bins)[:, None]*dt
    return rj.completion(y, dt, bins, start, jnp.asarray(s), jnp.asarray(mask),
                         jnp.asarray(arg), factors=factors, mutation=mutation, return_aux=True)


@pytest.mark.parametrize('x64', [False, True], ids=['float32', 'x64'])
@pytest.mark.parametrize('factors', [(2,), (3, 2), (11,), (10,)])
def test_filtered_gain_jvp(x64, factors):
    """Original-clock value, F(dy), F(tV), gain derivative and transpose."""
    y, dy = _series()
    s, c, ds, dc = _modes()
    truth, tangent = _infinite()
    e = np.exp(np.arange(N-START)[:, None]*DT*s)
    expected_b, expected_e = _filter(e, factors), _filter(np.arange(N-START)[:, None]*DT*e, factors)
    with enable_x64() if x64 else nullcontext():
        rdt, cdt = rj.working_dtypes()
        sj = jnp.asarray(s, cdt)
        geometry = blocked._filtered_geometry(sj, DT, N-START, factors)
        actual_b, actual_e = blocked._filtered_rows(sj, DT, jnp.ones(len(s)), geometry, 0, len(expected_b), len(expected_b))
        actual_dy = blocked._filtered_data(jnp.asarray(dy[START:], rdt), factors)
        complete = lambda a: _complete(a, sj, DT, BINS, START, factors)[0]
        value, derivative = jax.jit(lambda a, v: jax.jvp(complete, (a,), (v,)))(jnp.asarray(y, rdt), jnp.asarray(dy, rdt))
        assert _rel(value, truth) < (1e-9 if x64 else 2e-5)
        assert _rel(derivative, tangent) < (1e-6 if x64 else 5e-5), 'analytic gain/displacement JVP'
        assert _rel(actual_b, expected_b) < (1e-9 if x64 else 2e-5)
        assert _rel(actual_e, expected_e) < (1e-6 if x64 else 5e-5)
        assert _rel(actual_dy, _filter(dy[START:], factors)) < (1e-9 if x64 else 2e-5)
        gradient = jax.jit(jax.grad(lambda a: jnp.real(jnp.sum(complete(a)))))(jnp.asarray(y, rdt))
        reverse = np.sum(np.asarray(gradient)*dy)
        forward = np.real(np.sum(np.asarray(derivative)))
        assert abs(reverse-forward) <= (1e-10 if x64 else 1e-4)*max(abs(forward), np.max(abs(derivative)))
    jax.clear_caches()


def _record(length):
    """Independent copy of the original blocked dense-oracle literal record."""
    dt = .01
    s = np.array([-.11+2j*np.pi, -.11-2j*np.pi, -.23+5.4j*np.pi, -.23-5.4j*np.pi])
    c = np.array([[.4+.2j, .2-.1j], [.4-.2j, .2+.1j], [.1-.3j, .3+.2j], [.1+.3j, .3-.2j]])
    ds = np.array([.03+.8j, .03-.8j, -.02-.3j, -.02+.3j])
    t = np.arange(length)*dt
    b = np.exp(t[:, None]*s)
    y = (b@c).real+.002*np.sin(2*np.pi*4.3*t[:, None]+np.array([.2, .7]))
    dy = (b@(.2*c)+(t[:, None]*b*ds)@c).real
    dy += .04*np.cos(2*np.pi*3.9*t[:, None]+np.array([.1, .8]))
    y[-1] += np.array([.2, -.3])
    dy[-1] += np.array([.7, -.4])
    return y, dy, s


def _dense(y, dy, s, factors, dt=.01, bins=None):
    """Independent dense projected objective and full residual variation."""
    bins = np.linspace(.7, 3.1, 13) if bins is None else bins
    t = np.arange(len(y))*dt
    v = np.exp(t[:, None]*s)
    b, e = _filter(v, factors), _filter(t[:, None]*v, factors)
    data, direction = _filter(y, factors), _filter(dy, factors)
    q, r = np.linalg.qr(b)
    c = np.linalg.solve(r, q.conj().T@data)
    w = 1/np.sqrt(np.mean(abs(data)**2, axis=0))
    d = e[:, None, :]*(c.T*w[:, None])[None, :, :]
    pd = d-np.einsum('mk,kcj->mcj', q, np.einsum('mk,mcj->kcj', q.conj(), d))
    ds = np.linalg.lstsq(pd.reshape(-1, len(s)), (direction*w).reshape(-1), rcond=None)[0]
    db = e*ds
    residual = data-b@c
    rhs = b.conj().T@(direction-db@c)+db.conj().T@residual
    dc = np.linalg.solve(b.conj().T@b, rhs)
    arg = s[None, :]*dt-2j*np.pi*bins[:, None]*dt
    den, n = -np.expm1(arg), len(y)
    phase = np.exp(n*arg)
    tail = dt*(phase/den)@c
    dtail = dt*((phase/den)@dc+(phase*ds[None, :]*dt*(n/den+np.exp(arg)/den**2))@c)
    transform = dt*np.exp(-2j*np.pi*bins[:, None]*t)
    return transform@y+tail, s, c, transform@dy+dtail, ds, dc


def _assert_bound(actual, reference, baseline=None):
    """Unchanged arithmetic of the existing blocked dense-oracle criterion."""
    names = ('spectra', 'poles', 'residues', 'spectra_jvp', 'ds_dot', 'dc')
    for i, (name, got, ref) in enumerate(zip(names, actual, reference)):
        got = got[:len(ref)] if name in ('poles', 'residues', 'ds_dot', 'dc') else got
        peak = np.max(np.abs(ref))
        assert peak > 0, ('no predeclared relative bound for zero reference', name)
        error = np.max(np.abs(got-ref))
        old_error = 0 if baseline is None else np.max(np.abs(baseline[i]-ref))
        bound = max(1e-4*peak, 1.1*old_error)
        print(f'{name}: peak={peak:.12g} error={error:.12g} one_block_error={old_error:.12g} bound={bound:.12g}', file=sys.stderr)
        assert error <= bound, (name, error, bound)


def _call(y, dy, s, factors, slots=None):
    slots = len(s) if slots is None else slots
    padded = np.full(slots, np.log(.5)/.01, complex)
    padded[:len(s)] = s
    mask = (np.arange(slots) < len(s)).astype(np.int32)
    bins = np.linspace(.7, 3.1, 13)

    def complete(a):
        value, aux = _complete(a, padded, .01, bins, 0, factors, mask)
        return value, aux['s'], aux['c'], aux['delta_s']

    value, derivative = jax.jit(lambda a, v: jax.jvp(complete, (a,), (v,)))(jnp.asarray(y), jnp.asarray(dy))
    value, derivative = jax.tree_util.tree_map(np.asarray, (value, derivative))
    assert all(np.isfinite(a).all() for a in (*value, *derivative))
    assert np.all(value[3] == 0)
    gradient = np.asarray(jax.grad(lambda a: jnp.real(jnp.sum(complete(a)[0])))(jnp.asarray(y)))
    forward, reverse = np.real(np.sum(derivative[0])), np.sum(gradient*dy)
    bar = 1e-10 if jax.config.read('jax_enable_x64') else 1e-4
    assert abs(reverse-forward) <= bar*max(abs(forward), np.max(abs(derivative[0])))
    return value[0], value[1], value[2], derivative[0], derivative[1], derivative[2]


@pytest.mark.parametrize('x64', [False, True], ids=['float32', 'x64'])
@pytest.mark.parametrize('factors', [(2,), (3, 2)])
def test_filtered_nonzero_residual_refit(monkeypatch, x64, factors):
    y, dy, s = _record(1199)
    expected = _dense(y, dy, s, factors)
    m = len(_filter(y, factors))
    with enable_x64() if x64 else nullcontext():
        if not x64:
            y, dy = y.astype(np.float32), dy.astype(np.float32)
        itemsize, width = (16 if x64 else 8), 2*len(s)+y.shape[1]
        monkeypatch.setattr(blocked, '_BLOCK_TARGET_BYTES', m*width*itemsize)
        baseline = _call(y, dy, s, factors)
        monkeypatch.setattr(blocked, '_BLOCK_TARGET_BYTES', 40*width*itemsize)
        actual = _call(y, dy, s, factors, slots=7)
    _assert_bound(actual, expected, None if x64 else baseline)
    assert np.all(actual[2][4:] == 0) and np.all(actual[4][4:] == 0) and np.all(actual[5][4:] == 0)
    jax.clear_caches()


@pytest.mark.parametrize('factors', [(2,), (3, 2)])
@pytest.mark.parametrize('slots', [4, 7])
def test_filtered_growing_pole_derivative(factors, slots):
    """Dense original-clock value and derivative, including growing members.

    The literal model tangent is V dc+(tV ds)c. The independent _dense
    oracle filters V and tV, projects the weighted pole equations and refits
    the moving basis, including its residual term. No x64 self-baseline is
    used. Both added deletions must fail the named dc assertion first, using
    the identical _assert_bound law with zero baseline error:
    with tau=(n-1)dt they remove or add tau*ds*c on the growing members.
    """
    n, dt = 1200, .01
    s = np.array([-.11+2j*np.pi, -.11-2j*np.pi, .03+1.3j*np.pi, .03-1.3j*np.pi])
    c = np.array([[.4+.2j, .2-.1j], [.4-.2j, .2+.1j],
                  [.1-.3j, .3+.2j], [.1+.3j, .3-.2j]])
    ds = np.array([.03+.8j, .03-.8j, -.02-.3j, -.02+.3j])
    dc = .2*c
    t = np.arange(n)*dt
    v = np.exp(t[:, None]*s)
    y = (v@c).real
    dy = (v@dc+(t[:, None]*v*ds)@c).real
    expected = _dense(y, dy, s, factors)
    with enable_x64():
        actual = _call(y, dy, s, factors, slots=slots)
    dc_peak = np.max(np.abs(expected[5]))
    assert dc_peak > 0
    assert np.max(np.abs(actual[5][:4]-expected[5])) <= max(1e-4*dc_peak, 1.1*0), 'growing moving-basis dc'
    _assert_bound(actual, expected)
    assert np.all(actual[2][4:] == 0) and np.all(actual[4][4:] == 0) and np.all(actual[5][4:] == 0)
    jax.clear_caches()


def _hand(m, slots=2, gain=1.):
    """Literal primitive coordinates, with no pencil or physical tail claim."""
    s = np.zeros(slots, complex)
    s[1] = math.log(2)
    b = np.column_stack((np.ones(m), 2.**np.arange(m)))
    data = b@np.eye(2)
    mask = np.arange(slots) < 2
    geometry = (jnp.full(slots, gain, jnp.complex128), jnp.zeros(slots, jnp.complex128),
                1, m, jnp.zeros(slots), jnp.zeros(slots))
    return s, data, mask, geometry


@pytest.mark.parametrize('m', [3, 4, 5])
@pytest.mark.parametrize('companion', [False, True])
def test_filtered_short_window_derivative(m, companion):
    """Independent rational hand case; x64 only, with a nonzero dc companion."""
    gram = {3: ((3, 7, 21), 14, (Fraction(1, 14), Fraction(2, 49))),
            4: ((4, 15, 85), 115, (Fraction(2, 5), Fraction(1696, 9775))),
            5: ((5, 31, 341), 744, (Fraction(40, 31), Fraction(8845, 21142)))}
    (a, b, d), det, diagonal = gram[m]
    assert a*d-b*b == det
    assert (a, b, d) == (m, sum(2**j for j in range(m)), sum(4**j for j in range(m)))
    projected = []
    for k in (0, 1):
        v = [Fraction(j*2**(j*k)) for j in range(m)]
        u0, u1 = sum(v), sum(Fraction(2**j)*v[j] for j in range(m))
        norm2 = sum(x*x for x in v)-Fraction(d*u0*u0-2*b*u0*u1+a*u1*u1, det)
        projected.append(norm2*Fraction(m, a if k == 0 else d))
    assert tuple(projected) == diagonal and all(v > 0 for v in diagonal)
    with enable_x64():
        s, data, mask, geometry = _hand(m)
        t = np.arange(m)[:, None]
        direction = t*data*np.array([1., 2.])
        if companion:
            direction += data
        solve = lambda v: blocked._filtered_solve(v, jnp.asarray(s), 1., jnp.asarray(mask, float), geometry, rj._pole_step)
        value, tangent = jax.jvp(solve, (jnp.asarray(data, complex),), (jnp.asarray(direction, complex),))
        assert int(value[4]) == 0
        assert np.array_equal(np.asarray(value[0]), s) and np.all(np.asarray(value[3]) == 0)
        assert all(np.isfinite(np.asarray(a)).all() for a in tangent[:4]), 'short-window finite derivative'
        _assert_bound((tangent[3],), (np.array([1., 2.]),))
        if companion:
            _assert_bound((tangent[1],), (np.eye(2),))
        _assert_bound((value[1],), (np.eye(2),))
    jax.clear_caches()


def _capture_filtered_stack(monkeypatch):
    """Delegate unchanged actual stack construction and retain its evidence."""
    original = blocked._filtered_stack
    captured = []

    def stack(*args):
        result = original(*args)
        captured.append(result)
        return result

    monkeypatch.setattr(blocked, '_filtered_stack', stack)
    return captured


def _print_stacked_rank(label, stack, mask, physical_rows, status):
    """Actual-side SVD of the exact normalized triangle passed to rank."""
    normalized = stack[2]
    active = jnp.asarray(mask > 0, normalized.real.dtype)
    singular = np.asarray(jnp.linalg.svd(normalized*active[None, :], compute_uv=False))
    epsilon = np.finfo(np.asarray(normalized).real.dtype).eps
    cutoff = epsilon*max(physical_rows, int(np.sum(mask > 0)))
    values = np.array2string(singular, precision=17, floatmode='unique', max_line_width=240)
    ratios = np.array2string(singular/singular[0], precision=17, floatmode='unique', max_line_width=240)
    print(f'{label}: normalized_stacked_singular_values={values} ratios={ratios} '
          f'epsilon={epsilon:.17g} physical_rows={physical_rows} activeK={int(np.sum(mask > 0))} '
          f'cutoff={cutoff:.17g} status={int(status)}', file=sys.stderr)


def test_filtered_stacked_m3_diagnostic(monkeypatch):
    """One channel: B c=(2,3,5), c=(1,1), and rank(P_B^perp E)=1.

    The vector u=(2,-3,1) spans B's orthogonal complement, and u^T E=(-1,2).
    Thus both projected columns are nonzero and dependent, including padding.
    Exact dependence can round around the working cutoff 3 eps; this single
    diagnostic reports the actual evidence without a status expectation.
    """
    captured = _capture_filtered_stack(monkeypatch)
    with enable_x64():
        for slots in (2, 7):
            s, _data, mask, geometry = _hand(3, slots=slots)
            data = np.array([[2.], [3.], [5.]])
            actual = blocked._filtered_solve(jnp.asarray(data, complex), jnp.asarray(s), 1., jnp.asarray(mask, float), geometry, rj._pole_step)
            _print_stacked_rank(f'm3 slots={slots}', captured[-1], mask, 3, actual[4])


@pytest.mark.parametrize('slots', [30, 37])
def test_filtered_stacked_rank_m40_status(monkeypatch, slots):
    """Full-rank Fourier B, one channel and thirty nonzero residues in 40 rows.

    B[j,k]=exp(2 pi i j k/40), k=0,...,29, so B^H B=40 I and
    every declared residue is one. E=diag(j)B. The orthogonal complement
    of B has dimension ten, so rank(P_B^perp E diag(c))<=10<30.
    These are retained-space primitive inputs, with no physical tail claim.
    Factor, stack and solve are real production calls; the wrapper only
    records their normalized stack. Padding never changes cutoff 40 eps.
    """
    captured = _capture_filtered_stack(monkeypatch)
    with enable_x64():
        s = np.zeros(slots, complex)
        s[:30] = 2j*np.pi*np.arange(30)/40
        mask = np.arange(slots) < 30
        coefficients = np.ones((30, 1), complex)
        data = np.exp(np.arange(40)[:, None]*s[:30])@coefficients
        geometry = (jnp.ones(slots, jnp.complex128), jnp.zeros(slots, jnp.complex128),
                    1, 40, jnp.zeros(slots), jnp.zeros(slots))
        actual = blocked._filtered_solve(jnp.asarray(data), jnp.asarray(s), 1., jnp.asarray(mask, float), geometry, rj._pole_step)
        _print_stacked_rank(f'm40 slots={slots}', captured[-1], mask, 40, actual[4])
        assert int(actual[4]) == 6, 'nonzero dependent active stacked columns are status6, not7'


@pytest.mark.parametrize('x64', [False, True], ids=['float32', 'x64'])
@pytest.mark.parametrize('slots', [2, 7])
@pytest.mark.parametrize('case', ['basis', 'stacked', 'both'])
def test_filtered_literal_rank_triangle(monkeypatch, x64, slots, case):
    """Exact literal rank loss and real solve precedence, with finite evidence.

    The active triangle [[1,1],[0,0]] has two equal nonzero columns and
    rank one; inactive capacity has unit pivots. Only factor/stack boundary
    outputs are controlled. The real rank, coefficients, compression and
    solve status logic remain active. Basis loss wins over stacked loss.
    """
    with enable_x64() if x64 else nullcontext():
        rdt, cdt = rj.working_dtypes()
        mask = np.arange(slots) < 2
        triangle = np.eye(slots, dtype=complex)
        triangle[:2, :2] = np.array([[1., 1.], [0., 0.]])
        bad, good = jnp.asarray(triangle, cdt), jnp.eye(slots, dtype=cdt)
        assert not bool(blocked._filtered_rank(bad, jnp.asarray(mask), 3))
        assert bool(blocked._filtered_rank(good, jnp.asarray(mask), 3))

        def factor(*args):
            blocks = (bad if case in ('basis', 'both') else good,
                      jnp.zeros_like(good), jnp.ones((slots, 1), cdt), good,
                      jnp.zeros((slots, 1), cdt), jnp.ones(slots, rdt), jnp.ones(slots, rdt))
            return blocks, jnp.ones(slots, rdt), jnp.ones(slots, rdt), jnp.asarray(True)

        def stack(*args):
            normalized = bad if case in ('stacked', 'both') else good
            return normalized, jnp.ones(slots, rdt), normalized, normalized

        monkeypatch.setattr(blocked, '_filtered_factor', factor)
        monkeypatch.setattr(blocked, '_filtered_stack', stack)
        geometry = (jnp.ones(slots, cdt), jnp.zeros(slots, cdt),
                    1, 3, jnp.zeros(slots), jnp.zeros(slots))
        actual = blocked._filtered_solve(jnp.ones((3, 1), cdt), jnp.zeros(slots, cdt),
                                         1., jnp.asarray(mask, rdt), geometry, rj._pole_step)
        assert all(np.isfinite(np.asarray(a)).all() for a in actual[:4])
        assert int(actual[4]) == (6 if case == 'stacked' else 5), 'literal rank status precedence'


@pytest.mark.parametrize('slots', [2, 7])
def test_filtered_stack_exact_zero_column(slots):
    """An exactly zero coefficient builds a zero column without fitted noise."""
    with enable_x64():
        coefficients = np.zeros((slots, 1), complex)
        coefficients[0, 0] = 1.
        ahat, norms, normalized, ra = blocked._filtered_stack(
            jnp.eye(slots, dtype=jnp.complex128), jnp.ones(slots),
            jnp.asarray(coefficients), jnp.ones(1), jnp.asarray(np.arange(slots) < 2, float))
        expected = np.zeros((slots, slots), complex)
        expected[0, 0] = 1.
        assert np.array_equal(np.asarray(ahat), expected)
        assert np.array_equal(np.asarray(norms), np.array([1.]+[0.]*(slots-1)))
        assert np.isfinite(np.asarray(normalized)).all() and np.isfinite(np.asarray(ra)).all()


@pytest.mark.parametrize('x64', [False, True], ids=['float32', 'x64'])
@pytest.mark.parametrize('case', ['precision', 'padding', 'duplicate', 'zero'])
def test_filtered_basis_rank_status(monkeypatch, x64, case):
    with enable_x64() if x64 else nullcontext():
        rdt, cdt = rj.working_dtypes()
        if case in ('precision', 'padding'):
            tiny = 2.**-25
            trace = 2.
            determinant = tiny*tiny/(1+tiny*tiny)
            large = (trace+math.sqrt(trace*trace-4*determinant))/2
            ratio = math.sqrt(determinant)/large
            assert 3*np.finfo(np.float64).eps < ratio < 3*np.finfo(np.float32).eps
            matrix = np.array([[1., 1.], [0., tiny], [0., 0.]])
            matrix /= np.linalg.norm(matrix, axis=0)
            if case == 'padding':
                matrix = np.pad(matrix, ((0, 0), (0, 5)))
            mask = np.arange(matrix.shape[1]) < 2
            triangle = np.linalg.qr(matrix, mode='r')
            assert bool(blocked._filtered_rank(jnp.asarray(triangle, cdt), jnp.asarray(mask), 3)) is x64
            slots = matrix.shape[1]
            square = np.zeros((slots, slots), complex)
            square[:triangle.shape[0]] = triangle
            square[2:, 2:] = np.eye(slots-2)
            def factor(*args):
                eye = jnp.eye(slots, dtype=cdt)
                blocks = (jnp.asarray(square, cdt), jnp.zeros_like(eye), eye[:, :2], eye,
                          jnp.zeros((slots, 2), cdt), jnp.ones(slots, rdt), jnp.ones(slots, rdt))
                return blocks, jnp.ones(slots, rdt), jnp.ones(slots, rdt), jnp.asarray(True)
            monkeypatch.setattr(blocked, '_filtered_factor', factor)
            monkeypatch.setattr(blocked, '_filtered_stack', lambda *args: (
                jnp.tile(jnp.eye(slots, dtype=cdt), (2, 1)), jnp.ones(slots, rdt),
                jnp.eye(slots, dtype=cdt), jnp.eye(slots, dtype=cdt)))
            monkeypatch.setattr(blocked, '_filtered_compress', lambda *args: jnp.zeros((slots, 1), cdt))
            geometry = (jnp.ones(slots, cdt), jnp.zeros(slots, cdt), 1, 3, jnp.zeros(slots), jnp.zeros(slots))
            actual = blocked._filtered_solve(jnp.ones((3, 2), cdt), jnp.zeros(slots, cdt), 1., jnp.asarray(mask, rdt), geometry, rj._pole_step)
            assert int(actual[4]) == (0 if x64 else 5), 'working-precision basis status'
        else:
            s = np.array([-.1+1j, -.1+1j])
            time = np.arange(123)*.01
            y = (2*np.exp(time*s[0]).real)[:, None]
            if case == 'zero':
                def zero_gain(s, dt, length, factors):
                    return jnp.zeros_like(s), jnp.zeros_like(s), 2, 42, jnp.zeros_like(s.real), jnp.zeros_like(s.real)
                monkeypatch.setattr(blocked, '_filtered_geometry', zero_gain)
            value, aux = _complete(jnp.asarray(y, rdt), jnp.asarray(s, cdt), .01, np.array([.2]), 0, (2,))
            assert int(aux['fit_status']) == 5, 'zero/duplicate actual retained basis is status5'
            assert np.isnan(np.asarray(value)).all()
            assert np.array_equal(np.asarray(aux['s_pencil']), np.asarray(s, dtype=np.dtype(cdt)))
            assert np.array_equal(np.asarray(aux['mask']), np.ones(2))


def _literal_blocks():
    """Finite downstream constants for predicate isolation, never fitted values."""
    eye = jnp.eye(2, dtype=jnp.complex128)
    return eye, jnp.zeros((2, 2), complex), eye, eye, jnp.zeros((2, 2), complex), jnp.ones(2), jnp.ones(2)


def _literal_stack(*args):
    eye = jnp.eye(2, dtype=jnp.complex128)
    return jnp.concatenate((eye, eye)), jnp.ones(2), eye, eye


def _literal_solve(b, s, *args):
    return s, jnp.eye(2, dtype=s.dtype), jnp.eye(2, dtype=s.dtype), jnp.zeros_like(s), jnp.int32(0)


@pytest.mark.parametrize('group', [row[0] for row in PREDICATE_CONTROLS])
def test_filtered_nonfinite_status(monkeypatch, group):
    """Each predicate sees its own NaN; downstream finite literals isolate it.

    Baseline and disabled-check mutant use identical stubs. Intrinsic safe
    arithmetic stays active. No downstream finite predicate is disabled.
    """
    with enable_x64():
        s, data, mask, geometry = _hand(3)
        if group in ('input', 'filtered', 'gain', 'transport'):
            raw = jnp.asarray(data, complex)
            monkeypatch.setattr(blocked, '_filtered_data', lambda *a: raw.at[0, 0].set(jnp.nan) if group == 'filtered' else raw)
            monkeypatch.setattr(blocked, '_filtered_geometry', lambda *a: (geometry[0].at[0].set(jnp.nan), *geometry[1:]) if group == 'gain' else geometry)
            def downstream(*args):
                out = _literal_solve(*args)
                return (out[0], out[1].at[0, 0].set(jnp.nan), *out[2:]) if group == 'transport' else out
            monkeypatch.setattr(blocked, '_filtered_solve', downstream)
            y = raw.at[0, 0].set(jnp.nan) if group == 'input' else raw
            actual = blocked._filtered_fit(y, jnp.asarray(s), 1., jnp.asarray(mask, float), (2,), rj._pole_step, False)
            status = actual[4]
        elif group == 'completion':
            from rfx.measurement import ringdown_tail_jax as tail
            monkeypatch.setattr(blocked, 'fit_window', lambda y, s, *a, **kw: _literal_solve(y, s))
            monkeypatch.setattr(tail, 'tail_dft', lambda *a, **kw: jnp.full((1, 2), jnp.nan, complex))
            _, aux = _complete(jnp.asarray(data), s, 1., np.array([.3]), 0, (2,))
            status = aux['fit_status']
        else:
            def factor(*args):
                blocks = _literal_blocks()
                if group == 'factor':
                    blocks = (*blocks[:2], blocks[2].at[0, 0].set(jnp.nan), *blocks[3:])
                nb = jnp.array([jnp.nan, 1.]) if group == 'normalization' else jnp.ones(2)
                return blocks, nb, jnp.ones(2), jnp.asarray(True)
            monkeypatch.setattr(blocked, '_filtered_factor', factor)
            monkeypatch.setattr(blocked, '_filtered_coefficients', lambda *a: jnp.full((2, 2), jnp.nan, complex) if group == 'coefficient' else jnp.eye(2, dtype=complex))
            def stack(*args):
                out = _literal_stack()
                return (out[0].at[0, 0].set(jnp.nan), *out[1:]) if group == 'stacked' else out
            monkeypatch.setattr(blocked, '_filtered_stack', stack)
            monkeypatch.setattr(blocked, '_filtered_compress', lambda *a: jnp.full((2, 1), jnp.nan if group == 'compression' else 0., complex))
            actual = blocked._filtered_solve(jnp.asarray(data, complex), jnp.asarray(s), 1., jnp.asarray(mask, float), geometry, rj._pole_step)
            status = actual[4]
        assert int(status) == 7, ('isolated nonfinite predicate', group)


@pytest.mark.parametrize('factors', [(), (2,)])
def test_filtered_single_bad_bin_scope(monkeypatch, factors):
    """Literal completion plumbing only, with no producer or physics claim.

    One bad tail bin plus plain=(1,1,1) leaves exactly (3,NaN,5) in D1;
    D>1 refuses the entire window with status7. The existing completion
    finite-predicate control must fail this added D>1 status assertion too.
    """
    from rfx.measurement import ringdown_tail_jax as tail

    with enable_x64():
        def fit(y, s, *args, **kwargs):
            result = (s, jnp.ones((1, 1), complex), jnp.ones((1, 1), complex), jnp.zeros_like(s))
            return (*result, jnp.int32(0)) if kwargs['factors'] else (result, jnp.zeros_like(s), jnp.int32(0))

        monkeypatch.setattr(blocked, 'fit_window', fit)
        monkeypatch.setattr(tail, 'tail_dft', lambda *a, **kw: jnp.array([[2.], [jnp.nan], [4.]], complex))
        value, aux = rj.completion(jnp.zeros((123, 1)), .01, np.array([.1, .2, .3]), 0,
                                   jnp.array([-.1+1j]), jnp.ones(1, jnp.int32),
                                   jnp.zeros((3, 1), complex), plain=jnp.ones((3, 1), complex),
                                   factors=factors, return_aux=True)
        if factors:
            assert int(aux['fit_status']) == 7, 'one bad bin refuses filtered completion'
            assert np.isnan(np.asarray(value)).all()
            assert all(np.isnan(np.asarray(aux[key])).all() for key in ('s', 'c', 'c0', 'delta_s'))
        else:
            assert int(aux['fit_status']) == 0
            assert np.array_equal(np.isnan(np.asarray(value)), np.array([[False], [True], [False]]))
            assert np.array_equal(np.asarray(value)[[0, 2]], np.array([[3.], [5.]]))
            assert all(np.isfinite(np.asarray(aux[key])).all() for key in ('s', 'c', 'c0', 'delta_s'))


def test_filtered_nonfinite_unstubbed_and_small_gain():
    """Real invalid input refuses; a finite representable small gain survives."""
    with enable_x64():
        s, data, mask, geometry = _hand(5, gain=1e-20)
        actual = blocked._filtered_solve(jnp.asarray(data, complex), jnp.asarray(s), 1., jnp.asarray(mask, float), geometry, rj._pole_step)
        assert int(actual[4]) == 0
        assert np.isfinite(np.asarray(actual[1])).all()
        _assert_bound((actual[1],), (np.eye(2)*1e20,))
        s, data, mask, geometry = _hand(5, gain=1e-308)
        zero_column = blocked._filtered_solve(jnp.asarray(1000*data, complex), jnp.asarray(s), 1., jnp.asarray(mask, float), geometry, rj._pole_step)
        assert int(zero_column[4]) == 5, 'subnormal gain zero-column status5'
        s, data, mask, geometry = _hand(5, gain=1e-306)
        overflow = blocked._filtered_solve(jnp.asarray(1e5*data, complex), jnp.asarray(s), 1., jnp.asarray(mask, float), geometry, rj._pole_step)
        assert int(overflow[4]) == 7, 'unrepresentable coefficient'
        y, _dy, poles = _record(123)
        for location in (0, -1):
            bad = y.copy()
            bad[location, 0] = np.nan
            value, aux = _complete(jnp.asarray(bad), poles, .01, np.array([.7]), 0, (2,))
            assert int(aux['fit_status']) == 7
            assert all(np.isnan(np.asarray(aux[key])).all() for key in ('s', 'c', 'c0', 'delta_s'))
            assert np.isnan(np.asarray(value)).all()


@pytest.mark.parametrize('probe', [False, True], ids=['port', 'probe'])
@pytest.mark.parametrize('window', [0, 1], ids=['main', 'early'])
@pytest.mark.parametrize('code', [5, 6, 7])
def test_filtered_status_reaches_reports(monkeypatch, probe, window, code):
    """MAIN comparison failure and the existing failed-early-WE analogue.

    The early host fixture independently injects an early identification
    exception through the real port/probe _error_witnesses paths. This mirrors
    test_identification_memory_bound's test_we_refusal_preserves_synthetic_completion
    and test_we_refusal_keeps_cavity_main_s, without claiming a traced-only
    refusal forces a host failure. The host MAIN succeeds with nc=None in
    both arms. Expected WE flags/notes below are literal independent contracts.
    At f=0, dt-weighted sums give V=120*.01*1=1.2 and I=120*.01*.5=0.6.
    """
    from rfx.ringdown import _forward_context as fc
    from rfx.ringdown import _probe_channels as pc
    from rfx.measurement import port_s

    n, dt, bins = 120, .01, np.array([0.])
    grid = SimpleNamespace(dt=dt)
    Meta = namedtuple('Meta', 'freqs accs impedance excite source', defaults=(50., True, None))
    meta = Meta(bins, None)
    spec = SimpleNamespace(guard=.9, sv_rel=1e-7, unit_tol=1e-8, witness_tol=1e-4,
                           window_start=.5, split=.75, source_off_tol=1e-4,
                           identification_probes=(), probe_normalization=None)
    plan = SimpleNamespace(
        probe_mode=probe, bins=bins, freq_max=1., n_steps=n, n_start=60, n_long=30, n_long_stop=90,
        spec=spec, lane='uniform', probe_keys=(('ey', (0, 0, 0)),),
        identification_keys=(('ey', (0, 0, 0)),),
        _check_solver_step=lambda result: None,
        _read_metas_checked=lambda result, grid: [meta],
        _layouts_checked=lambda pms, positions: [([0], [])],
        _identification_columns=lambda: (0,) if probe else (), source_ratio_long=0.)

    def early_failure(*args, **kwargs):
        raise ValueError(rd._status_reason(code, kept_count=1, pole_budget=1))

    def host_report(*args):
        witnesses = ()
        if window == 1:
            w2 = SimpleNamespace(value=0., spectra=np.ones((1, 1), complex),
                                 spectra_short=np.ones((1, 1), complex))
            data = np.ones((n, 1))
            if probe:
                witnesses = pc._error_witnesses(plan, data, dt, 1., w2.spectra, w2, {})
            else:
                witnesses = rd.RingdownRun._error_witnesses(
                    plan, data, dt, bins, 1., lambda value: value, w2.spectra, w2, {})
        report = rd.RingdownReport(n, dt, (60, n), (.6, 1.2), (60, 90), 1., tuple(witnesses))
        assert report.completed
        assert report.ok is (window == 0)
        return np.ones((1, 1), complex), report, None

    plan._host_report = host_report
    monkeypatch.setattr(rd, 'early_start_witness', early_failure)
    ctx = fc._ForwardReportContext(plan, (meta,), grid, bins, dt)
    monkeypatch.setattr(rd, 'report_context', lambda *args: ctx)
    monkeypatch.setattr(fc, 'report_context', lambda *args: ctx)
    monkeypatch.setattr(rd, '_port_vi', lambda lane, pm, unused, e, *h: (e[0], e[0], .5*e[0]))
    monkeypatch.setattr(rd, '_assemble_core', lambda lane, pms, vp, freqs, step: vp[0])
    monkeypatch.setattr(port_s, 'observed_port_s', lambda value, pairs: value)
    seen = []

    def poles(identify, raw, k, step, freqs, *, guard=False):
        s = jnp.full(k, -.1+1j)
        mask = jnp.ones(k, jnp.int32)
        out = s, mask, jnp.int32(0), jnp.zeros((1, k), complex), jnp.int32(k)
        return (*out, jnp.full_like(out[0], np.log(.5)/step), jnp.zeros_like(out[1]),
                jnp.int32(0), jnp.bool_(False)) if guard else out

    def completed(y, step, freqs, start, s, mask, arg, **kwargs):
        seen.append((start, kwargs['factors'], y.shape[1]))
        expected = rd._identification_plan(n-start, step, 1., y.shape[1])[0]
        assert kwargs['factors'] == expected
        status = code if start == (60, 30)[window] else 0
        value = jnp.full((1, y.shape[1]), jnp.nan if status else 1., complex)
        return value, {'s': s, 'fit_status': jnp.int32(status)}

    monkeypatch.setattr(rj, 'host_poles', poles)
    monkeypatch.setattr(rj, 'completion', completed)
    result = SimpleNamespace(grid=grid, freqs=bins, dt=dt,
                             wire_port_sparams=((meta, (0., jnp.array([0.6]), 0., jnp.array([1.2]))),),
                             s_params=jnp.ones((1, 1, 1), complex), settling_echo_bound={'tau_max': 0.})
    actual = rd.RingdownForward._traced(plan, result, jnp.ones((n, 1)))
    expected_status = np.zeros(2, np.int32)
    expected_status[window] = code
    assert np.array_equal(np.asarray(actual._status), expected_status), 'merged traced status'
    assert [row[0] for row in seen] == [60, 30]
    report = actual.report
    traced = report.witness('traced')
    assert report.ok is False
    assert traced.judged is True
    if window == 0:
        assert traced.ok is False
        assert REASONS[code] in traced.note, 'exact traced reason survives successful host report'
    else:
        main = actual.probe_spectra if probe else actual.s_params
        early = actual.probe_spectra_long if probe else actual.s_params_long
        assert np.array_equal(np.asarray(main), np.ones_like(np.asarray(main))), 'finite main preserved'
        assert np.isnan(np.asarray(early)).all()
        assert traced.ok is True and traced.value == 0.
        we, w2 = report.witness('WE'), report.witness('W2')
        assert np.isnan(we.value) and we.judged is True and we.ok is False
        prefix = ('the identification on the early window failed: ' if probe
                  else 'the identification on [0.25 T, T] failed: ')
        assert we.note == prefix+REASONS[code]+'; a WE that cannot be read fails', 'exact early failure note'
        assert w2.judged is False and w2.ok is True and w2.value == 0.
        assert w2.note == 'information (WE is the judged error witness)'


@pytest.mark.parametrize('probe', [False, True], ids=['port', 'probe'])
@pytest.mark.parametrize('code', [5, 6, 7])
def test_filtered_early_only_user_path(monkeypatch, probe, code):
    """Host EARLY succeeds while traced EARLY fails and MAIN remains supported.

    Inject only the traced fit status; the real report and gradient_witness
    readers consume the returned forward result. The independent successful
    host EARLY fixture passes through the real port/probe _error_witnesses.
    report.ok does not cover the traced EARLY completion.
    At f=0, dt-weighted sums give V=120*.01*1=1.2 and I=120*.01*.5=0.6.
    """
    from rfx.ringdown import _forward_context as fc
    from rfx.ringdown import _probe_channels as pc
    from rfx.measurement import port_s

    n, dt, bins = 120, .01, np.array([0.])
    grid = SimpleNamespace(dt=dt)
    Meta = namedtuple('Meta', 'freqs accs impedance excite source', defaults=(50., True, None))
    meta = Meta(bins, None)
    spec = SimpleNamespace(guard=.9, sv_rel=1e-7, unit_tol=1e-8, witness_tol=1e-4,
                           window_start=.5, split=.75, source_off_tol=1e-4,
                           identification_probes=(), probe_normalization=None)
    plan = SimpleNamespace(
        probe_mode=probe, bins=bins, freq_max=1., n_steps=n, n_start=60, n_long=30, n_long_stop=90,
        spec=spec, lane='uniform', probe_keys=(('ey', (0, 0, 0)),),
        identification_keys=(('ey', (0, 0, 0)),),
        _check_solver_step=lambda result: None,
        _read_metas_checked=lambda result, grid: [meta],
        _layouts_checked=lambda pms, positions: [([0], [])],
        _identification_columns=lambda: (0,) if probe else (), source_ratio_long=0.)
    host_early_calls = []

    def early_success(*args, **kwargs):
        host_early_calls.append(True)
        return SimpleNamespace(value=0., spectra_long=np.ones((1, 1), complex),
                               model_long=SimpleNamespace(rank=1, s=np.array([-.1+1j])))

    def host_report(*args):
        w2 = SimpleNamespace(value=0., spectra=np.ones((1, 1), complex),
                             spectra_short=np.ones((1, 1), complex))
        data = np.ones((n, 1))
        state = {}
        if probe:
            witnesses = pc._error_witnesses(plan, data, dt, 1., w2.spectra, w2, state)
        else:
            witnesses = rd.RingdownRun._error_witnesses(
                plan, data, dt, bins, 1., lambda value: value, w2.spectra, w2, state)
        assert state == {'long_rank': 1, 'long_n_kept': 1}
        report = rd.RingdownReport(n, dt, (60, n), (.6, 1.2), (60, 90), 1., tuple(witnesses))
        assert report.completed and report.ok
        return np.ones((1, 1), complex), report, None

    plan._host_report = host_report
    monkeypatch.setattr(rd, 'early_start_witness', early_success)
    ctx = fc._ForwardReportContext(plan, (meta,), grid, bins, dt)
    monkeypatch.setattr(rd, 'report_context', lambda *args: ctx)
    monkeypatch.setattr(fc, 'report_context', lambda *args: ctx)
    monkeypatch.setattr(rd, '_port_vi', lambda lane, pm, unused, e, *h: (e[0], e[0], .5*e[0]))
    monkeypatch.setattr(rd, '_assemble_core', lambda lane, pms, vp, freqs, step: vp[0])
    monkeypatch.setattr(port_s, 'observed_port_s', lambda value, pairs: value)

    def poles(identify, raw, k, step, freqs, *, guard=False):
        out = (jnp.full(k, -.1+1j), jnp.ones(k, jnp.int32), jnp.int32(0),
                jnp.zeros((1, k), complex), jnp.int32(k))
        return (*out, jnp.full_like(out[0], np.log(.5)/step), jnp.zeros_like(out[1]),
                jnp.int32(0), jnp.bool_(False)) if guard else out

    def completed(y, step, freqs, start, s, mask, arg, **kwargs):
        status = code if start == 30 else 0
        value = jnp.full((1, y.shape[1]), jnp.nan if status else 1., complex)
        return value, {'s': s, 'fit_status': jnp.int32(status)}

    monkeypatch.setattr(rj, 'host_poles', poles)
    monkeypatch.setattr(rj, 'completion', completed)
    result = SimpleNamespace(grid=grid, freqs=bins, dt=dt,
                             wire_port_sparams=((meta, (0., jnp.array([0.6]), 0., jnp.array([1.2]))),),
                             s_params=jnp.ones((1, 1, 1), complex), settling_echo_bound={'tau_max': 0.})
    actual = rd.RingdownForward._traced(plan, result, jnp.ones((n, 1)))
    expected_status = {5: [0, 5], 6: [0, 6], 7: [0, 7]}[code]
    assert np.array_equal(np.asarray(actual._status), np.array(expected_status, np.int32)), 'early-only merged traced status'
    main = actual.probe_spectra if probe else actual.s_params
    early = actual.probe_spectra_long if probe else actual.s_params_long
    assert np.array_equal(np.asarray(main), np.ones_like(np.asarray(main))), 'finite main preserved'
    assert np.isnan(np.asarray(early)).all(), 'named early-only failure poisons long completion'
    report = actual.report
    assert host_early_calls == [True]
    assert report.completed and report.ok is True
    traced = report.witness('traced')
    assert traced.judged is True and traced.ok is True and traced.value == 0.
    we = report.witness('WE')
    assert we.judged is True and we.ok is True and we.value == 0. and we.note == ''
    witness = rd.gradient_witness(np.array([1.]), np.array([np.nan]), ringdown=actual)
    assert witness.judged is False and witness.ok is False and np.isnan(witness.value)
    assert witness.note == (
        'not formed: the completion is NaN on [window_start/2 T, (1 - window_start/2) T] '
        '([window_start/2 T, (1 - window_start/2) T]: '+REASONS[code]+'). '
        'The witness of this gradient is the same gradient from a record '
        "1.5-2x longer: gradient_witness(g, g_longer, against='longer_record')"), 'exact early-only gradient reason'


def _visibility_truth(n, dt, bins):
    """Primary four-conjugate finite sum and post-record tail, independently."""
    p = np.array([-.15+2j*np.pi*4, -.30+2j*np.pi*7])
    a = np.array([1., .4+.3j])
    poles = np.array([p[0], p[0].conjugate(), p[1], p[1].conjugate()])
    residues = np.array([a[0], a[0].conjugate(), a[1], a[1].conjugate()])
    arg = (poles[None, :]-2j*np.pi*bins[:, None])*dt
    denominator = -np.expm1(arg)
    tail = dt*(np.exp(n*arg)/denominator)@residues
    clean = dt*(-np.expm1(n*arg)/denominator)@residues
    return p, a, clean, tail


def _raw_comparator(y, s, mask, dt, bins, start, recorded):
    """Independent old raw-window objective, using the SAME actual poles/masks."""
    active = np.flatnonzero(mask > 0)
    poles = s[active]
    reference = np.where(poles.real > 0, (len(y)-start-1)*dt, 0.)
    time = np.arange(len(y)-start)*dt
    basis = np.exp((time[:, None]-reference)*poles)
    q, r = np.linalg.qr(basis)
    residues = np.linalg.solve(r, q.conj().T@y[start:])*np.exp(-reference*poles)[:, None]
    complete = mask[active] == 1
    arg = (poles[complete][None, :]-2j*np.pi*bins[:, None])*dt
    tail = dt*(np.exp((len(y)-start)*arg-2j*np.pi*bins[:, None]*start*dt)/(-np.expm1(arg)))@residues[complete]
    return recorded+tail


def test_filtered_common_objective_visibility(monkeypatch):
    """All declared levels/lengths, actual private callback, one denominator."""
    from rfx.measurement.ringdown_tail_jax import plain_dft

    dt, bins = .001, 3.+.25*np.arange(25)
    original_data, original_geometry = blocked._filtered_data, blocked._filtered_geometry
    calls = []

    def data(y, factors):
        actual = original_data(y, factors)
        calls.append(('F', tuple(y.shape), factors, tuple(actual.shape)))
        return actual

    def geometry(s, step, length, factors):
        actual = original_geometry(s, step, length, factors)
        calls.append(('gain', length, factors, actual[3], tuple(s.shape)))
        return actual

    monkeypatch.setattr(blocked, '_filtered_data', data)
    monkeypatch.setattr(blocked, '_filtered_geometry', geometry)
    ratios = []
    with enable_x64():
        for n in (8192, 12288, 16384):
            start = n//2
            p, a, clean, true_tail = _visibility_truth(n, dt, bins)
            assert np.all(np.abs(clean) > 0), 'nonzero common denominator at every bin'
            time = np.arange(n)*dt
            for level in (0, 1, 10, 100, 1000):
                y = (2*np.real(np.exp(time[:, None]*p)@a+level*np.exp(2j*np.pi*137.3*time)))[:, None]
                factors, m = rd._identification_plan(n-start, dt, 10., 1)
                assert factors
                observed = []

                def identify(window):
                    assert np.array_equal(window, y[start:]), 'callback sees this exact real record'
                    observed.append(window.shape)
                    return rd._identify_completion_poles(window, dt, 0, len(window),
                        n_record=n, freq_max=10., guard=.9, sv_rel=1e-7, unit_tol=1e-8)

                k = min(rd.static_pole_bound(n-start, 1, dt, 10.), rd.TRACED_POLE_BUDGET)
                s, mask, status, arg, count = rj.host_poles(identify, jnp.asarray(y[start:]), k, dt, bins)
                assert int(status) == 0 and int(count) > 0
                assert observed == [(n-start, 1)]
                s_np, mask_np = np.asarray(s), np.asarray(mask)
                recorded = plain_dft(jnp.asarray(y), dt, bins)
                calls.clear()
                actual, aux = rj.completion(jnp.asarray(y), dt, bins, start, s, mask, arg,
                    factors=factors, plain=recorded, return_aux=True)
                assert int(aux['fit_status']) == 0
                assert np.array_equal(np.asarray(aux['s_pencil']), s_np)
                assert np.array_equal(np.asarray(aux['mask']), mask_np > 0)
                assert ('F', (n-start, 1), factors, (m, 1)) in calls, 'common F invoked even in raw-restored control'
                assert ('gain', n-start, factors, m, (k,)) in calls, 'common gain invoked even in raw-restored control'
                actual, recorded = np.asarray(actual), np.asarray(recorded)
                if level == 0:
                    assert _rel(actual[:, 0], clean+true_tail) < 1e-9, 'clean analytic value'
                    continue
                raw = _raw_comparator(y, s_np, mask_np, dt, bins, start, recorded)
                common_error = np.abs(actual[:, 0]-recorded[:, 0]-true_tail)/np.abs(clean)
                raw_error = np.abs(raw[:, 0]-recorded[:, 0]-true_tail)/np.abs(clean)
                ec, er = np.max(common_error), np.max(raw_error)
                ratio = math.inf if ec == 0 else er/ec
                row = (ratio, n, level, int(np.argmax(common_error)), int(np.argmax(raw_error)))
                ratios.append(row)
                print(f'visibility N={n} L={level} common={ec:.17g} raw={er:.17g} ratio={ratio:.17g} common_bin={bins[row[3]]} raw_bin={bins[row[4]]}', file=sys.stderr)
                assert er >= 1000*ec, ('1000-fold common-objective visibility', row, ec, er)
            jax.clear_caches()
    assert len(ratios) == 12
    print(f'visibility actual_minimum={min(ratios)}', file=sys.stderr)


@pytest.mark.parametrize('x64', [False, True], ids=['float32', 'x64'])
def test_filtered_ad_forms(x64):
    """Scalar parameter forms share the literal analytic first derivative."""
    y, dy = _series()
    s = _modes()[0]
    truth, derivative = _infinite()
    with enable_x64() if x64 else nullcontext():
        rdt, _cdt = rj.working_dtypes()
        yj, dyj = jnp.asarray(y, rdt), jnp.asarray(dy, rdt)
        factors = rd._identification_plan(N-START, DT, FMAX, 2)[0]
        assert factors == (10,)
        def spectrum(p):
            return _complete(yj+p*dyj, s, DT, BINS, START, factors)[0]
        def objective(p):
            return jnp.real(jnp.sum(spectrum(p)))
        zero = jnp.asarray(0., rdt)
        for actual in (spectrum(zero), jax.jit(spectrum)(zero), jax.checkpoint(spectrum)(zero),
                       *jax.vmap(spectrum)(jnp.zeros(2, rdt))):
            assert _rel(actual, truth) < (1e-9 if x64 else 2e-5)
        expected = np.real(np.sum(derivative))
        for transform in (jax.jacfwd, jax.jacrev, jax.grad):
            actual = transform(objective)(zero)
            assert _rel(actual, expected) < (1e-6 if x64 else 5e-5)
    jax.clear_caches()


@pytest.mark.parametrize('slots', [4, 7])
def test_filtered_identity_context(monkeypatch, slots):
    """D1 remains on its old branch, with identical default/explicit context."""
    y, dy, s = _record(1199)
    with enable_x64():
        def forbidden(*args, **kwargs):
            pytest.fail('D1 entered the filtered branch')
        monkeypatch.setattr(blocked, '_filtered_fit', forbidden)
        actual = _call(y, dy, s, (), slots)
        _assert_bound(actual, _dense(y, dy, s, ()))
        padded = np.pad(s, (0, slots-len(s)), constant_values=np.log(.5)/.01)
        mask = np.arange(slots) < len(s)
        def call(a, explicit):
            kwargs = {'factors': ()} if explicit else {}
            arg = (padded[None, :]-2j*np.pi*np.array([.7])[:, None])*.01
            return rj.completion(a, .01, np.array([.7]), 0, jnp.asarray(padded), jnp.asarray(mask), jnp.asarray(arg), **kwargs)
        for transform in (lambda f: f, lambda f: jax.jvp(f, (jnp.asarray(y),), (jnp.asarray(dy),))[1],
                          lambda f: jax.grad(lambda a: jnp.real(jnp.sum(f(a))))(jnp.asarray(y))):
            a, b = (transform(lambda v: call(v, explicit)) for explicit in (False, True))
            if callable(a):
                a, b = a(jnp.asarray(y)), b(jnp.asarray(y))
            assert np.array_equal(np.asarray(a), np.asarray(b)), 'D1 context bit identity'
    jax.clear_caches()


@pytest.mark.parametrize('start', [200, 400], ids=['early', 'main'])
def test_filtered_original_reference_and_fit_only(start):
    """Growing fit-only members and padding preserve original-rate clocks."""
    n, dt, factors = 1200, .01, (3, 2)
    s = np.array([-.11+2j*np.pi, -.11-2j*np.pi, .03+1.3j*np.pi, .03-1.3j*np.pi])
    c = np.array([.4+.2j, .4-.2j, .1-.3j, .1+.3j])
    time = np.arange(n)*dt
    y = (np.exp(time[:, None]*s)@c).real[:, None]
    bins = np.linspace(.7, 3.1, 13)
    mask = np.array([1, 1, 2, 2, 0, 0, 0], np.int32)
    padded = np.pad(s, (0, 3), constant_values=np.log(.5)/dt)
    arg = (s[:2][None, :]-2j*np.pi*bins[:, None])*dt
    recorded = dt*np.exp(-2j*np.pi*bins[:, None]*time)@y
    expected_tail = dt*(np.exp(n*arg)/(-np.expm1(arg)))@c[:2, None]
    with enable_x64():
        value, aux = _complete(jnp.asarray(y), padded, dt, bins, start, factors, mask)
        assert int(aux['fit_status']) == 0
        assert _rel(value, recorded+expected_tail) < 1e-9
        assert _rel(aux['c'][:4, 0], c*np.exp(s*start*dt)) < 1e-9
        assert np.array_equal(np.asarray(aux['s_pencil']), padded)
        assert np.array_equal(np.asarray(aux['mask']), mask > 0)
        assert np.all(np.asarray(aux['c'])[4:] == 0)
