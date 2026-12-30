"""Conditional Revision 15 bounds for the identified NTFF in-band model."""
from dataclasses import replace
import math

import numpy as np

from rfx.measurement import matrix_pencil as mp
from rfx.measurement.ringdown_model import RingdownModel

TAU_FIT = 1e-2


def _fir(x, q, **kwargs):
    t = np.arange(-10*q, 10*q+1)
    h = np.sinc(t/q) / q * np.hamming(len(t))
    h /= h.sum()
    return np.convolve(x, h, 'full')[10*q:10*q+len(x):q]


def _identify(y, dt, lo, hi, freq_max, *, identify_memory_bound_bytes, pencil_parameter):
    from rfx.ringdown._pencil import _check_identification_memory

    mean = y[lo:hi].mean(axis=0)
    scale = np.max(np.maximum(abs(y.real), abs(y.imag)), axis=0)
    scale = np.where(scale > 0, scale, 1.)
    x = (y[lo:hi]-mean)/scale
    factors, _ = mp._decimation_plan(len(x), dt, freq_max, 'auto', pencil_parameter=pencil_parameter)
    yd = mp._decimate(x, factors, decimate_fn=_fir) if factors else x
    _check_identification_memory(len(x), yd.shape,
        bound=identify_memory_bound_bytes, pencil_parameter=pencil_parameter)
    lam, rank, grow, invalid, sv = mp._pencil(yd, 1e-6, 1e-6, pencil_parameter=pencil_parameter)
    D = math.prod(factors)
    s, dropped, _ = mp._to_original_rate(np.concatenate((lam, grow)), D, dt, .9)
    edge = .9/(2*D*dt)
    s = s[abs(s.imag/(2*np.pi)) <= edge]
    _check_identification_memory(len(x), yd.shape, r=len(s),
        bound=identify_memory_bound_bytes, pencil_parameter=pencil_parameter)
    c = mp._fit_residues(x, s, dt)*scale
    model = RingdownModel(s, c, lo, dt, freq_max, .9, tuple(factors), D,
                          len(s), len(x), len(yd), 0, invalid, dropped, sv)
    return model, mean, scale, edge


class _ClampTrials:
    """Fits of one record with any of its growing poles held at zero growth.

    One factorization that holds every growing pole twice serves all trials. Where it would need more than
    ``memory_bound`` bytes, each trial is factorized by itself, in the memory of the plain fit.
    """

    def __init__(self, target, s, dt, scale, *, memory_bound=np.inf):
        growing = np.flatnonzero(s.real > 0)
        self.count, self.length = len(s), len(target)
        self.record, self.s, self.dt = target/scale, s, dt
        self.shared = mp._residue_memory_bytes(len(target), len(s)+len(growing), target.shape[1]) <= memory_bound
        self.twin = {int(k): len(s)+i for i, k in enumerate(growing)}
        columns = np.concatenate((s, 1j*s[growing].imag)) if self.shared else s
        self.triangle, _ = mp._residue_triangle(self.record, columns, dt)
        self.data = self.triangle[:, len(columns):]
        self.last: tuple[tuple[int, ...], np.ndarray, np.ndarray] = ((), self.triangle[:, :self.count], self.data)

    def _trial(self, clamped):
        key = tuple(int(k) for k in clamped)
        if self.shared:
            return self.triangle[:, [self.twin[k] if k in key else k for k in range(self.count)]], self.data
        if key != self.last[0]:
            held = self.s.copy()
            held[list(key)] = 1j*held[list(key)].imag
            triangle, _ = mp._residue_triangle(self.record, held, self.dt)
            self.last = (key, triangle[:, :self.count], triangle[:, self.count:])
        return self.last[1:]

    def full_rank(self, clamped=()):
        if not self.count:
            return True
        if self.length < self.count:
            return False
        sv = np.linalg.svd(self._trial(clamped)[0], compute_uv=False)
        return np.count_nonzero(sv > 1e-6*sv[0]) == self.count

    def error(self, clamped=()):
        columns, data = self._trial(clamped)
        residual = data
        if self.count:
            cutoff = np.finfo(float).eps*max(self.length, self.count)
            residual = columns@np.linalg.lstsq(columns, data, rcond=cutoff)[0]-data
        residual, norm = np.linalg.norm(residual, axis=0), np.linalg.norm(data, axis=0)
        return np.divide(residual, norm, out=np.where(residual == 0, 0., np.inf), where=norm > 0)


def _window(model, mean, scale, y, hi, frequency, denominator, *, memory_bound=np.inf):
    from rfx.ringdown._growth_judge import judge_growing_poles
    N, dt, s = len(y), model.dt, model.s
    target = y[model.n_ref:hi]-mean
    reasons = []
    trials = _ClampTrials(target, s, dt, scale, memory_bound=memory_bound)
    if not trials.full_rank():
        reasons.append('edge content not separable')
    free = trials.error()
    residues = model.c.copy()
    current = judge_growing_poles(model, N, [frequency], denominator[None, :])
    tested = []
    clamp_tests = []
    while current.status == 'refused' and current.worst is not None:
        k = int(np.argmin(abs(s.imag/(2*np.pi)-current.worst[0])))
        if s[k].real <= 0 or k in tested:
            break
        tested.append(k)
        clamped_error = trials.error((k,))
        clamp_tests.append(dict(index=k, e_clamped=clamped_error, difference=clamped_error-free))
        if np.max(clamped_error-free) > TAU_FIT:
            reasons.append('growth required by fit')
            break
        residues[k] = 0
        current = judge_growing_poles(replace(model, c=residues), N, [frequency], denominator[None, :])
    if not current.ok:
        reasons.append(current.reason)
    clamped = np.flatnonzero(s.real > 0)
    if not trials.full_rank(clamped):
        reasons.append('edge content not separable')
    joint_error = trials.error(clamped)
    if np.max(joint_error-free) > TAU_FIT:
        reasons.append('growth required by fit')
    x = frequency*dt
    exact = abs(x-round(x)) <= 8*np.finfo(float).eps*max(1, abs(x))
    b = np.full(len(mean), np.inf) if exact else dt*abs(mean)/abs(np.sin(np.pi*x))
    for k, pole in enumerate(s):
        rate = pole.real*dt
        x = (frequency-pole.imag/(2*np.pi))*dt
        exact = abs(x-round(x)) <= 8*np.finfo(float).eps*max(1, abs(x))
        abel = np.inf if exact else 1/abs(np.sin(np.pi*x))
        direct = -1/np.expm1(rate) if rate < 0 else np.inf
        factor = min(abel, direct)
        with np.errstate(over='ignore', divide='ignore', invalid='ignore'):
            term = np.exp(np.log(abs(model.c[k]))+(N-model.n_ref)*rate+np.log(dt)+np.log(factor))
        if not np.isfinite(factor):
            term = np.full(len(mean), np.inf)
        b = b+term
    if not np.isfinite(b).all():
        reasons.append('ntff:witness-nonfinite-tail')
    return dict(bound=b, reasons=list(dict.fromkeys(reasons)), n_clamped=len(clamped),
                window=[model.n_ref, hi], e_free=free, e_joint=joint_error, clamp_tests=clamp_tests)


def model_tail(y, dt, source_end, frequency, *, freq_max, denominator,
               identify_memory_bound_bytes, pencil_parameter):
    """Keep both window bounds and every refusal; never certify unmodelled content."""
    from rfx.measurement.record_end import window_starts
    from rfx.ringdown._pencil import IdentificationMemoryRefused

    y = np.asarray(y, dtype=np.complex128)
    denominator = np.where(np.any(y != 0, axis=0), denominator, np.inf)
    N = len(y)
    start, other = window_starts(N, source_end)
    stop = N if other != start else start+round(.9*(N-start))
    windows = []
    for lo, hi in ((start, N), (other, stop)):
        try:
            if hi-lo < 10:
                raise ValueError('insufficient post-source identification samples')
            model, mean, scale, edge = _identify(y, dt, lo, hi, freq_max,
                identify_memory_bound_bytes=identify_memory_bound_bytes,
                pencil_parameter=pencil_parameter)
            row = _window(model, mean, scale, y, hi, frequency, np.asarray(denominator),
                memory_bound=identify_memory_bound_bytes)
            row.update(edge_hz=edge, factors=model.factors)
            spectrum = np.fft.fft(y[lo:hi], axis=0)
            row['above_edge_energy'] = dt*np.sum(abs(spectrum[abs(np.fft.fftfreq(hi-lo, dt)) > edge])**2, axis=0)/(hi-lo)
            with np.errstate(divide='ignore', invalid='ignore'):
                row['above_edge_energy_over_abs_E_squared'] = row['above_edge_energy']/denominator**2
                row['above_edge_sqrt_energy_over_abs_E'] = np.sqrt(row['above_edge_energy'])/denominator
            windows.append(row)
        except (ValueError, np.linalg.LinAlgError, IdentificationMemoryRefused) as exc:
            windows.append(dict(bound=np.full(y.shape[1], np.inf), reasons=[str(exc)],
                                n_clamped=0, edge_hz=float('nan'), window=[lo, hi]))
    return dict(bound=np.maximum(*[w['bound'] for w in windows]), windows=windows,
                reasons=list(dict.fromkeys(r for w in windows for r in w['reasons'])),
                n_clamped=sum(w['n_clamped'] for w in windows),
                edge_hz=min(w['edge_hz'] for w in windows),
                filter='normalized Hamming sinc FIR cascade (identity when D = 1)',
                window_starts={str(N): [start, other]})


def verdict(bound, amplitude, detail, reason=''):
    if reason:
        return f'cannot judge: {reason}'
    return (f'witnessed (model tail): bound {bound:.3g} ({bound/amplitude:.2g} of |value|) '
            f'on the tail of the identified in-band model below f_e = {detail["edge_hz"]:.4g} Hz '
            f'({detail["filter"]}), assuming the structure is passive once the source is off '
            f'({detail["n_clamped"]} growing poles clamped, none needed by the record within '
            'tau_fit = 1e-2); content not identified, including above f_e, may change this bin; '
            'full-bin convergence is not certified')
