"""Private host fits on the realized identification lattice."""

from dataclasses import dataclass

import numpy as np

from rfx.measurement.matrix_pencil import _pencil_columns, _residue_block_plan, _residue_memory_bytes


def _host_memory_components(n_win, shape, width, factors, itemsize, *, pencil_parameter=.33):
    """Source-visible host reservations, with opaque library scratch unmeasured.

    Filter reservations include every stage's input and full polyphase output,
    including the backing storage retained by trimmed views, for all channels.
    No lifetime credit is taken between filtering and fitting. Rank-only local
    arrays die on return before the raw primitive starts; their reservation is
    nevertheless additive. QR/SVD's existing conventional estimate is retained.
    Library-internal allocation beyond these visible arrays is UNMEASURED and
    belongs to the separately authorized validation, not an invented multiplier.
    """
    nd, channels = shape
    columns = _pencil_columns(nd, pencil_parameter)
    capacity = min(nd-columns, columns*channels)
    plan = _residue_block_plan(nd, width, channels)
    block = max(stop - start for start, stop in plan)
    parts = {'original_complex_reservation': 16*n_win*channels,
             'live_real_window': n_win*channels*itemsize if itemsize < 16 else 0,
             'retained_stack': nd*channels*itemsize,
             'pencil_outputs': (8+16)*capacity + 2*16*width + 8*(2*channels+3*width),
             'primitive': _residue_memory_bytes(nd, width, channels),
             'evidence_masks': n_win*channels + nd*channels + width + width*channels,
             'norms_and_sums': 3*8*width,
             'gain_phase_reference': 9*16*width + 4*8*width + 5*width,
             'gain_stage_vectors': sum((3*8+3*16)*(20*q+1) for q in factors),
             'coefficients': 4*16*width*channels,
             'rank_rows': 3*16*block*width + 2*8*block*width + 3*8*block,
             'rank_qr': 16*((block+width)*width + 2*width**2) + 8*width,
             'diagnostic_rows': 3*16*block*width + 3*16*block*channels + 2*8*block*channels + 3*8*block,
             'filter_inputs_outputs': 0, 'filter_taps_and_copies': 0}
    length = n_win
    for q in factors:
        output = (length + q - 1)//q
        full_output = (length + 21*q - 1)//q + 1
        parts['filter_inputs_outputs'] += channels*itemsize*(length + full_output)
        parts['filter_taps_and_copies'] += (
            8*(20*q+1) + itemsize*((20*q+1)*2 + (21*q+1)*3))
        length = output - 20
    if length != nd:
        raise ValueError('retained-basis numerical failure: memory lattice length')
    return parts


def _diagnostic_memory_bytes(channels):
    """Three energies, rho, eta and seven arithmetic outputs; no FFT buffer.

    Residual accumulation, retained energy and original energy persist.
    Charge each ufunc's channel-sized result without taking reuse credit:
    eta's multiply, denominator, quotient and subtraction; rho's quotient
    and square root; and the residual reduction added to its accumulator.
    The two returned vectors are among these seven results.
    """
    return 8*channels*(3+7)


@dataclass(frozen=True)
class _ResidueFitDiagnostics:
    """Informational fit-space residual and original-window spectral energy."""

    residual_ratio_by_channel: np.ndarray
    residual_ratio: float
    above_nyquist_energy_fraction_by_channel: np.ndarray
    above_nyquist_energy_fraction: float


@dataclass(frozen=True)
class _ResidueDomainFit:
    """Original-window referenced coefficients and private diagnostics."""

    coefficients: np.ndarray
    diagnostics: _ResidueFitDiagnostics | None


@dataclass(frozen=True)
class _ResidueDomain:
    """Actual filtered data, factors, original clock and window reference.

    The caller supplies the already realized retained samples. Reconstruction
    callers apply their injected decimator once with the model's factors.
    No plan is inferred from poles, and no public model stores this context.
    """

    window: np.ndarray
    retained: np.ndarray
    factors: tuple
    dt: float
    n_ref: int

    def fit(self, s, fit, *, column_reference=False, diagnostics=True):
        """Wrap the injected coefficient-only primitive without changing it.

        D1 calls it exactly as before and allocates no diagnostic workspace.
        For D>1 both signs use bounded retained columns. The diagonal map is
        the FIR gain times the displacement between the original and retained
        references. Growing columns use end references throughout FIR support.
        """
        if not self.factors:
            coefficients = (fit(self.window, s, self.dt, column_reference=True)
                            if column_reference else fit(self.window, s, self.dt))
            return _ResidueDomainFit(coefficients, None)
        s = np.asarray(s, dtype=np.complex128)
        try:
            with np.errstate(over='raise', invalid='raise', divide='raise'):
                if not (np.isfinite(s).all() and np.isfinite(self.window).all()
                        and np.isfinite(self.retained).all()):
                    raise ValueError('retained-basis numerical failure: non-finite evidence')
                gain, stride, pass_gain = self._gain(s)
                self._check_rank(s, gain, stride)
                internal = fit(self.retained, s, stride * self.dt, column_reference=True)
                if not np.isfinite(internal).all():
                    raise ValueError('retained-basis numerical failure: non-finite coefficients')
                coefficients = internal / gain[:, None]
                if not column_reference:
                    growing = s.real > 0
                    coefficients[growing] *= np.exp(
                        -(len(self.window) - 1) * self.dt * s[growing])[:, None]
                if not np.isfinite(coefficients).all():
                    raise ValueError('retained-basis numerical failure: coefficient transport')
        except (FloatingPointError, OverflowError, np.linalg.LinAlgError) as exc:
            raise ValueError(f'retained-basis numerical failure: {exc}') from exc
        detail = None
        if diagnostics:
            try:
                with np.errstate(over='raise', invalid='raise', divide='raise'):
                    residual = self._residual(s, internal, stride)
                    detail = _diagnostics(self.window, self.retained, residual, stride, pass_gain)
            except (MemoryError, FloatingPointError, OverflowError):
                pass
        return _ResidueDomainFit(coefficients, detail)

    def _gain(self, s):
        """Evaluate FIR gains without a growing exponential on its support.

        delta = R = sum(10*q*previous_D). For decaying columns use
        H = exp(-s*R*dt) product sum h[j] exp(s*(20*q-j)*dt_stage).
        For growing columns use
        H = exp(s*R*dt) product sum h[j] exp(-s*j*dt_stage).
        Combining the displacement before exp keeps every real argument
        nonpositive, including the retained-to-original END displacement.
        """
        from scipy.signal import firwin
        gain = np.ones(s.size, dtype=np.complex128)
        growing = s.real > 0
        stride, delta, radius, pass_gain = 1, 0, 0, 1.
        length = len(self.window)
        for q in self.factors:
            taps = firwin(20*q + 1, 1. / q, window='hamming')
            pass_gain *= float(np.sum(taps))
            for k, pole in enumerate(s):
                lag = (-np.arange(20*q + 1, dtype=np.float64) if growing[k]
                       else 20*q - np.arange(20*q + 1, dtype=np.float64))
                gain[k] *= np.sum(taps * np.exp(pole * (lag * (stride * self.dt))))
            delta += 10*q*stride
            radius += 10*q*stride
            stride *= q
            length = (length + q - 1)//q - 20
        if length != len(self.retained):
            raise ValueError('retained-basis numerical failure: realized lattice length')
        displacement = np.full(s.size, delta - radius, dtype=np.float64)
        displacement[growing] = delta + (length - 1)*stride - (len(self.window) - 1) + radius
        gain *= np.exp(s * (displacement * self.dt))
        if not np.isfinite(gain).all() or np.any(gain == 0):
            raise ValueError(f'retained-basis rank: invalid or zero FIR column; required K={s.size}')
        return gain, stride, pass_gain

    def _rows(self, s, stride, start, stop):
        """Use the raw primitive's bounded retained-start/end column law."""
        t = np.arange(start, stop, dtype=np.float64) * (stride * self.dt)
        growing = s.real > 0
        exponents = t[:, None] * s[None, :]
        exponents[:, growing] = (t - (len(self.retained) - 1)*stride*self.dt)[:, None] * s[None, growing]
        return np.exp(exponents)

    def _check_rank(self, s, gain, stride):
        """Recompute rank of normalized actual columns with bounded QR.

        A nonzero diagonal gain cancels in each column's norm except for
        its unit phase. Evaluate that identity before squaring, so a finite
        subnormal gain is not mistaken for a zero column. No gain floor or
        alternative rank cutoff is introduced.
        """
        k = s.size
        if not k:
            return
        m, channels = self.retained.shape
        plan = _residue_block_plan(m, k, channels)
        sums = np.zeros(k)
        for start, stop in plan:
            rows = self._rows(s, stride, start, stop)
            sums += np.sum(np.abs(rows)**2, axis=0)
        if not np.isfinite(sums).all() or np.any(sums <= 0):
            raise ValueError(f'retained-basis rank: zero or invalid column norm; required K={k}')
        norms = np.sqrt(sums)
        phase = np.exp(1j * np.angle(gain))
        triangle = np.zeros((k, k), dtype=np.complex128)
        for start, stop in plan:
            rows = self._rows(s, stride, start, stop) / norms[None, :] * phase[None, :]
            triangle = np.linalg.qr(np.concatenate((triangle, rows)), mode='r')
        singular = np.linalg.svd(triangle, compute_uv=False)
        cutoff = np.finfo(np.float64).eps * max(m, k)
        rank = int(np.sum(singular > cutoff * singular[0]))
        if rank < k:
            raise ValueError(f'retained-basis rank {rank}; required K={k}')

    def _residual(self, s, internal, stride):
        """Accumulate fit-space squared residuals in the raw block plan."""
        squared = np.zeros(self.retained.shape[1])
        for start, stop in _residue_block_plan(len(self.retained), s.size, self.retained.shape[1]):
            residual = self._rows(s, stride, start, stop) @ internal - self.retained[start:stop]
            squared += np.sum(np.abs(residual)**2, axis=0)
        return squared


def _channel_energy(values):
    """Accumulate rectangular-window energy without a window-sized copy."""
    energy = np.empty(values.shape[1], dtype=np.float64)
    for ch in range(values.shape[1]):
        column = values[:, ch]
        energy[ch] = np.dot(column.real, column.real)
        if np.iscomplexobj(column):
            energy[ch] += np.dot(column.imag, column.imag)
    return energy


def _diagnostics(window, retained, residual_squared, stride, pass_gain):
    """Pool squared energies, retaining NaN for each zero denominator.

    eta uses retained-window energy times D, divided by the same cascade's
    squared DC passband gain and the supplied window energy. The caller's
    centring is preserved. It approximates rejected energy to the accuracy
    of the FIR transition band; finite negative values are not clipped.
    This optional private diagnostic never changes the fit's outcome.
    """
    energy = _channel_energy(retained)
    total = _channel_energy(window)
    with np.errstate(divide='ignore', invalid='ignore'):
        eta = 1 - stride * energy / (abs(pass_gain)**2 * total)
        pooled_eta = 1 - stride * np.sum(energy) / (abs(pass_gain)**2 * np.sum(total))
        if stride == 1:
            eta = np.where(total > 0, 0., np.nan)
            pooled_eta = 0. if np.sum(total) > 0 else np.nan
        return _ResidueFitDiagnostics(
            np.sqrt(residual_squared / energy), float(np.sqrt(np.sum(residual_squared) / np.sum(energy))),
            eta, float(pooled_eta))
