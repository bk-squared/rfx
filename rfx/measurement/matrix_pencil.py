"""Shared host matrix-pencil extraction and original-rate residue fit."""

from __future__ import annotations

import functools

import numpy as np

from rfx.measurement._block_plan import block_plan


DECIMATION_GUARD = 8
_MAX_DECIMATION_STAGE = 13
_FIR_HALF_OUTPUT_SAMPLES = 10
_MIN_PENCIL_SAMPLES = 10
_BAND_STOP_DB = 110.0
_BAND_LEAK = 1e-5


def _pencil_columns(n_samples: int, pencil_parameter: float) -> int:
    """The same clamped pencil shape for planning and the actual solve."""
    return max(4, min(int(n_samples * pencil_parameter), n_samples - 2))


def _pencil_capacity(n_samples, pencil_parameter, *, project_dc=False):
    """Projecting along the longer side only costs rank for a square pencil."""
    columns = _pencil_columns(n_samples, pencil_parameter)
    rows = n_samples - columns
    return min(rows, columns) - int(project_dc and rows == columns)


def _decimation_plan(n_samples: int, dt: float, f_max: float,
                     decimate: str | bool, *, pencil_parameter: float = 0.33,
                     max_modes: int = 50, project_dc=False) -> tuple[tuple[int, ...], int]:
    """Preserve requested pencil capacity as well as finite FIR support.

    A K-pole pencil needs at least K rows and columns. Leave one additional
    singular direction for the relative rank cut, up to max_modes poles.
    If the original record/shape cannot provide that capacity, preserve what
    it already has; preprocessing cannot supply missing information. This
    also respects the core's historical clamp for extreme pencil fractions.
    """
    if decimate not in ("auto", False):
        raise ValueError("decimate must be 'auto' or False")
    if n_samples < _MIN_PENCIL_SAMPLES:
        return (), n_samples
    capacity = min(max_modes + 1, _pencil_capacity(
        n_samples, pencil_parameter, project_dc=project_dc))
    factors = []
    if decimate == "auto" and 1.0 / dt > DECIMATION_GUARD * f_max:
        target = int(1.0 / dt / (4.0 * f_max))
        for factor in _decimation_factors(target):
            kept = (n_samples + factor - 1) // factor - 2 * _FIR_HALF_OUTPUT_SAMPLES
            if (kept < _MIN_PENCIL_SAMPLES
                    or _pencil_capacity(kept, pencil_parameter, project_dc=project_dc) < capacity):
                break
            factors.append(factor)
            n_samples = kept
    return tuple(factors), n_samples


def _decimation_factors(target: int) -> list[int]:
    """Return the largest <= target factor composed of stages no larger than 13."""
    for effective_factor in range(target, 1, -1):
        remainder = effective_factor
        factors = []
        for factor in range(_MAX_DECIMATION_STAGE, 1, -1):
            while remainder % factor == 0:
                factors.append(factor)
                remainder //= factor
        if remainder == 1:
            return factors
    return []


def _decimate(Y: np.ndarray, factors, *, decimate_fn) -> np.ndarray:
    """harminv's FIR stage, per channel and per factor. ``Y (n, C)`` -> ``(Nd, C)``."""
    half = int(_FIR_HALF_OUTPUT_SAMPLES)
    cols = []
    for ch in range(Y.shape[1]):
        y = Y[:, ch]
        for q in factors:
            y = decimate_fn(y, q, n=2 * half * q, ftype="fir",
                                        zero_phase=True)[half:-half]
        cols.append(y)
    return np.stack(cols, axis=1)


@functools.lru_cache(maxsize=16)
def _band_taps(factor: int) -> np.ndarray:
    """Low-pass of one stage: flat to 0.32 of the output rate, 110 dB down beyond 0.68 of it.

    The plan keeps the output rate at four times the upper band edge or more,
    so whatever folds into a reported band (up to 0.275 of the rate) comes
    from beyond 0.725 of it. The length is that of the Hamming design it replaces.
    """
    from scipy.signal import firwin, kaiser_beta

    return firwin(2 * _FIR_HALF_OUTPUT_SAMPLES * factor + 1, 1.0 / factor,
                  window=("kaiser", kaiser_beta(_BAND_STOP_DB)))


def _band_decimate(signal: np.ndarray, factor: int, **_unused) -> np.ndarray:
    """One zero-phase stage for a band whose upper edge the output rate exceeds fourfold."""
    from scipy.signal import resample_poly

    return resample_poly(signal, 1, factor, window=_band_taps(factor))


@functools.lru_cache(maxsize=16)
def _fold_taps(factor: int) -> np.ndarray:
    """Low-pass that holds everything below 0.53 of the output rate and nothing above 0.71 of it, to 60 dB."""
    from scipy.signal import firwin, kaiser_beta

    return firwin(2 * _FIR_HALF_OUTPUT_SAMPLES * factor + 1, 1.24 / factor,
                  window=("kaiser", kaiser_beta(60.0)))


def _folding_power(y: np.ndarray, factor: int) -> np.ndarray:
    """Mean power, per output sample, of the content one stage would fold into the band.

    Within the filter's reach of either end it is continued with the growth
    seen between the two halves of the record, at most the total power there.
    """
    from scipy.signal import oaconvolve

    half = _FIR_HALF_OUTPUT_SAMPLES
    starts = np.arange(0, len(y), factor)
    counts = np.minimum(len(y) - starts, factor)
    mean = lambda x: np.add.reduceat(np.abs(x) ** 2, starts) / counts
    total = mean(y)
    if len(total) < 2 * half + 4:
        return total
    power = mean(y - oaconvolve(y, _fold_taps(factor), mode="same"))
    inner = power[half:len(total) - half - 1]
    middle = len(inner) // 2
    early, late = float(inner[:middle].max()), float(inner[middle:].max())
    if early > 0:
        early *= max(early / max(late, 1e-300), 1.0) ** min(half / middle, 2.0)
    power[:half] = np.minimum(total[:half], early)
    power[len(total) - half - 1:] = np.minimum(total[len(total) - half - 1:], late)
    return power


def _band_leak(y: np.ndarray, factors, pencil_parameter: float) -> float:
    """Bound on the pencil's Frobenius norm of what the stages fold into the band.

    Each stage passes at most its stopband gain times the largest amplitude,
    within the filter's reach, of the content that folds. Content the stage
    keeps below the output's Nyquist rate stays a mode of its own and sets no bound.
    """
    from scipy.ndimage import maximum_filter1d

    if not factors:
        return 0.0
    half = _FIR_HALF_OUTPUT_SAMPLES
    leak = np.zeros(len(y))
    for q in factors:
        starts = np.arange(0, len(y), q)
        passed = np.sqrt(np.add.reduceat(leak ** 2, starts) / np.minimum(len(y) - starts, q))
        leak = maximum_filter1d(passed + _BAND_LEAK * np.sqrt(_folding_power(y, q)), 2 * half + 1)[half:-half]
        y = _band_decimate(y, q)[half:-half]
    columns = _pencil_columns(len(leak), pencil_parameter)
    rows = np.convolve(leak ** 2, np.ones(columns), "valid")[:len(leak) - columns]
    return float(np.sqrt(rows.sum()))


NOISE_BLOCK_SAMPLES = 2048
NOISE_RAMP = 4.0
_TOP_ITERATIONS = 50
_TOP_RTOL = 1e-3


@functools.lru_cache(maxsize=64)
def _white_statistics(n_samples: int, columns: int, is_complex: bool,
                      block: int) -> tuple[float, float]:
    """Bottom-decile median on the block and top singular value on the full shape.

    Both are for a unit-variance white sequence, so a channel's own values,
    divided by these, read as its noise level relative to its RMS.
    """
    rng = np.random.default_rng(0)
    g = rng.standard_normal(n_samples)
    if is_complex:
        g = (g + 1j*rng.standard_normal(n_samples)) / np.sqrt(2.0)
    median, top = _block_statistics(g, block, columns)
    if block < n_samples:
        top = _top_singular_value(g, columns)
    return median, top


def _block_statistics(y: np.ndarray, block: int, columns: int) -> tuple[float, float]:
    """Bottom-decile median and top singular value of the trailing block's Hankel.

    The smallest tenth of the singular values stays a noise reading until a
    channel's own modes fill nine tenths of them; a Hankel with more columns
    than rows has as many singular values as rows.
    """
    from numpy.lib.stride_tricks import sliding_window_view

    tail = y[y.shape[0] - block:]
    width = columns if block == y.shape[0] else _block_columns(block, columns, y.shape[0])
    sv = np.linalg.svd(sliding_window_view(tail, width)[:block - width],
                       compute_uv=False)
    return float(np.median(sv[sv.size - max(1, sv.size // 10):])), float(sv[0])


def _block_columns(block: int, columns: int, n_samples: int) -> int:
    """The pencil's column fraction, applied to the trailing block."""
    return max(4, min(int(block * columns / n_samples), block - 2))


def _top_singular_value(y: np.ndarray, columns: int) -> float:
    """Power iteration on the FFT Hankel products of one channel."""
    from rfx.measurement._hankel_svd import _Hankel

    op = _Hankel(np.asarray(y, dtype=np.complex128)[:, None], columns)
    x = np.random.default_rng(1).standard_normal((columns, 1)) + 0j
    x /= np.linalg.norm(x)
    top = 0.0
    for _ in range(_TOP_ITERATIONS):
        u = op.product(x)
        x = op.product(u / np.linalg.norm(u), adjoint=True)
        value = float(np.linalg.norm(x))
        x /= value
        if abs(value - top) <= _TOP_RTOL * value:
            return value
        top = value
    return top


def _divisors_from_noise(nu: np.ndarray, x_cut: float, rms: np.ndarray) -> np.ndarray:
    """Divisors from each channel's noise ``nu``, relative to its RMS, and the cut ``x_cut``.

    A channel at or below the cut keeps its RMS. Above it, a log ramp over
    [x_cut, NOISE_RAMP x_cut] scales the channel toward the reference noise,
    the largest ``nu**(1 - ramp) * m**ramp`` over the channels, with ``m`` the
    smallest ``nu``: the noise of the channels at unit RMS, falling
    geometrically to ``m`` as a channel ramps. Every log-divisor is then
    Lipschitz in the log-noise readings, so no divisor jumps when any
    channel's noise crosses the cut or the end of its ramp.
    """
    ramp = np.clip(np.log(np.maximum(nu, x_cut) / x_cut) / np.log(NOISE_RAMP), 0.0, 1.0)
    floor = max(float(np.min(nu)), 2.0 ** -52)
    log_nu = np.log(np.maximum(nu, floor))
    log_reference = float(np.max((1.0 - ramp) * log_nu + ramp * np.log(floor)))
    kappa = np.exp(ramp * np.minimum(log_reference - log_nu, 0.0))
    return np.where(kappa < 1.0, rms / kappa, rms)


def _channel_divisors(Yd: np.ndarray, rms: np.ndarray, columns: int,
                      sv_rel: float) -> np.ndarray:
    """Per-channel divisors of the stacked pencil.

    Unit RMS makes the poles independent of each channel's unit. A channel
    whose own noise would reach the rank cut at unit RMS (a weak channel
    carrying another channel's rounding) is scaled down toward the noise of
    the channels kept at unit RMS (:func:`_divisors_from_noise`). Its own
    modes stay in the pencil while they stand clear of its noise by more
    than the cut's ratio. A record where no channel's noise reaches the cut
    keeps exactly ``rms``. Complex records with a zero imaginary part are
    read against the real white-noise reference.
    """
    Nd, C = Yd.shape
    if C == 1 or not sv_rel > 0:
        return rms
    block = min(Nd, NOISE_BLOCK_SAMPLES)
    is_complex = bool(np.iscomplexobj(Yd) and np.any(np.imag(Yd)))
    white_median, white_top = _white_statistics(Nd, columns, is_complex, block)
    nu = np.empty(C)
    top = np.empty(C)
    for ch in range(C):
        y = Yd[:, ch] / rms[ch]
        median, block_top = _block_statistics(y, block, columns)
        nu[ch] = median / white_median
        top[ch] = block_top if block == Nd else _top_singular_value(y, columns)
    x_cut = sv_rel * float(np.max(top)) / white_top
    if not np.any(nu > x_cut):
        return rms
    return _divisors_from_noise(nu, x_cut, rms)


def _pencil(Yd: np.ndarray, sv_rel: float, unit_tol: float, *,
            pencil_parameter: float, max_rank=None, svd="full", fits=None, full_fits=False,
            leak: float = 0.0, project_dc=False):
    """Side-by-side stacked matrix pencil on ``Yd (Nd, C)``.

    ``leak`` is the norm below which a singular value cannot be told from
    content folded into the band; with nothing above it no pole is returned.
    For a probe, project the constant vector out of the longer factor
    of both Hankel blocks. Each oscillatory outer product still differs
    between blocks by exactly its pole, even on a fractional cycle. The
    projection cannot raise a norm, so ``leak`` still bounds the folded part.
    """
    from numpy.lib.stride_tricks import sliding_window_view

    Nd, C = Yd.shape
    if project_dc and (C != 1 or svd != "full"):
        raise ValueError("DC projection requires a single channel and full SVD")
    L = int(_pencil_columns(Nd, pencil_parameter))
    M = Nd - L
    if M < 1 or L < 1:
        raise ValueError(
            f"a window of {Nd} decimated samples is too short for a matrix "
            "pencil; use a longer record or an earlier window_start")
    rms = np.sqrt(np.mean(np.abs(Yd) ** 2, axis=0))
    if np.any(rms <= 0) or not np.all(np.isfinite(rms)):
        raise ValueError(
            f"a channel has zero or non-finite RMS over the window ({rms}); "
            "the identification channel saw no ringing to identify")
    divisors = _channel_divisors(Yd, rms, L, sv_rel)
    if svd == "partial":
        from rfx.measurement._hankel_svd import _partial_svd

        result = _partial_svd(Yd.astype(np.complex128) / divisors, L, sv_rel, fits, full_fits=full_fits)
        if result.cause:
            return result
        U, sv, Vh = result.u, result.s, result.vh
    else:
        b0: list[np.ndarray] = []
        b1: list[np.ndarray] = []
        for ch in range(C):
            y = Yd[:, ch].astype(np.complex128) / divisors[ch]
            b0.append(sliding_window_view(y, L)[:M])
            b1.append(sliding_window_view(y[1:], L)[:M])
        Y0 = np.concatenate(b0, axis=1)
        Y1 = np.concatenate(b1, axis=1)
        if project_dc:
            axis = 0 if M >= L else 1
            Y0 -= Y0.mean(axis=axis, keepdims=True)
            Y1 -= Y1.mean(axis=axis, keepdims=True)
        U, sv, Vh = np.linalg.svd(Y0, full_matrices=False)
    if not sv[0] > 0:
        raise ValueError("the stacked Hankel matrix of the window is zero")
    rank = int(np.sum(sv > max(sv_rel * sv[0], leak / float(np.min(divisors)))))
    if not rank and leak > 0:
        none = np.zeros(0, dtype=np.complex128)
        return none, 0, none, 0, sv
    rank = max(rank, 1)
    if project_dc:
        rank = min(rank, _pencil_capacity(Nd, pencil_parameter, project_dc=True))
    if max_rank is not None:
        rank = min(rank, max_rank)
    Ur, sr, Vr = U[:, :rank], sv[:rank], Vh[:rank].conj().T
    if svd == "partial":
        Z = (Ur.conj().T @ result.operator.product(Vr, shift=1)) / sr[:, None]
    else:
        Z = (Ur.conj().T @ Y1 @ Vr) / sr[:, None]
    lam = np.linalg.eigvals(Z)
    valid = np.isfinite(lam) & (np.abs(lam) > 0)
    n_invalid = int(np.sum(~valid))
    lam = lam[valid]
    growing = np.abs(lam) > 1.0 + unit_tol
    return lam[~growing], rank, lam[growing], n_invalid, sv


def _to_original_rate(lam_dec: np.ndarray, D: int, dt: float, guard):
    """Method step 4 and the map ``s = log(lambda_dec) / (D dt)``.

    Returns ``(s, n_dropped_by_guard, kept_decimated_eigenvalues)``. With ``D > 1`` the principal log's
    cut (``arg lambda_dec = +-pi``, the decimated Nyquist frequency) is where a
    pole's original-rate frequency jumps by ``1 / (D dt)``; the guard drops
    every pole within ``(1 - guard) pi`` of it. With ``D == 1`` the tail uses
    ``exp(s dt) = lambda`` itself, so the branch does not matter.
    """
    lam_dec = np.asarray(lam_dec, dtype=np.complex128)
    n_guard = 0
    if guard is not None and D > 1:
        keep = np.abs(np.angle(lam_dec)) <= float(guard) * np.pi
        n_guard = int(np.sum(~keep))
        lam_dec = lam_dec[keep]
    return np.log(lam_dec) / (int(D) * float(dt)), n_guard, lam_dec


def _residue_triangle(Y_win: np.ndarray, s: np.ndarray, dt: float):
    """Triangle of [normalized exponential columns, record] and the columns' norms."""
    length, channels = Y_win.shape
    rank = s.size
    plan = _residue_block_plan(length, rank, channels)
    end = (length - 1) * float(dt)
    growing = s.real > 0

    def rows(start, stop):
        """Growing columns retain the original window's end reference."""
        t = np.arange(start, stop, dtype=np.float64) * float(dt)
        exponents = t[:, None] * s[None, :]
        exponents[:, growing] = (t - end)[:, None] * s[None, growing]
        return np.exp(exponents)

    sums = np.zeros(rank)
    for start, stop in plan:
        sums += np.sum(np.abs(rows(start, stop))**2, axis=0)
    norms = np.where(sums > 0, np.sqrt(sums), 1.0)
    triangle = np.zeros((rank + channels, rank + channels), dtype=np.complex128)
    for start, stop in plan:
        block = np.concatenate((rows(start, stop) / norms,
                                Y_win[start:stop].astype(np.complex128)), axis=1)
        triangle = np.linalg.qr(np.concatenate((triangle, block)), mode="r")
    return triangle, norms


def _fit_residues(Y_win: np.ndarray, s: np.ndarray, dt: float, *,
                  column_reference: bool = False) -> np.ndarray:
    """Fit bounded exponential columns and return start- or column-referenced residues."""
    if s.size == 0:
        return np.zeros((0, Y_win.shape[1]), dtype=np.complex128)
    length, rank = len(Y_win), s.size
    triangle, norms = _residue_triangle(Y_win, s, dt)
    cutoff = np.finfo(np.float64).eps * max(length, rank)
    coef = np.linalg.lstsq(triangle[:rank, :rank], triangle[:rank, rank:], rcond=cutoff)[0]
    residues = coef / norms[:, None]
    if not column_reference:
        growing = s.real > 0
        residues[growing] *= np.exp(-((length - 1) * float(dt)) * s[growing])[:, None]
    return residues


def _residue_block_plan(length, rank, channels):
    """Balance the byte target's count, capped at length // (rank + channels).

    Every real block has at least rank + channels rows when length permits;
    sizes differ by at most one. Shorter windows form one block. The host QR
    and its refusal law read this plan and the same call-time byte target.
    """
    return block_plan(length, rank + channels, _RESIDUE_BLOCK_TARGET_BYTES, 16)


def _residue_memory_bytes(length, rank, channels):
    """Conservative complex128 live blocks and square QR/SVD workspace."""
    plan = _residue_block_plan(length, rank, channels)
    size = max(stop - start for start, stop in plan)
    width = rank + channels
    return 1.71 * 16 * 5 * (size * width + width**2)


_RESIDUE_BLOCK_TARGET_BYTES = 2**20
