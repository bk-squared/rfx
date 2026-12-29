"""One physical-leapfrog DFT for streaming samples and stored records.

Slot n holds E at (n+1) dt and H at (n+1/2) dt.

Concrete frequencies and dt: the phase is exact integer arithmetic. The
turns per step, f dt modulo one, and the stamp offset are prepared on the
host in float64 as 64-bit fixed-point numbers (two uint32 words per bin);
the scan forms n * turns + offset modulo one in wrapping uint32 arithmetic
and takes one cosine and sine of the result. Its error does not grow with
the step index (pre-declaration 6.2 / 7.3; measured <= 2e-7 rad in float32
at every step up to 2**31). Nothing is tabulated and nothing is cached, so
a compiled loop holds two words per bin and a sweep over dt or frequencies
accumulates neither memory nor compilations.

Traced frequencies or dt (a mesh or a bin list as a design variable): the
same fixed-point words are formed in the trace, so the phase is that of the
traced number itself and does not drift either. In single precision the
product f dt of the two 24-bit numbers is formed in integers without
rounding. The derivative is that of exp(-j 2 pi f (n + offset) dt).
"""
from functools import partial

import jax
import jax.numpy as jnp
import numpy as np

from .plan import Channel, TimeBase

_BLOCK = 256


def admit_window(window: str) -> str:
    """Return *window*; a name this module does not know is refused, an array stays with the caller."""
    if isinstance(window, str) and window not in ("rect", "hann", "tukey"):
        raise ValueError(f"dft_window must be 'rect', 'hann', or 'tukey', got {window!r}")
    return window


def windows_over_record(monitors, n_steps):
    """Monitors of a loop of *n_steps*: a window without a length gets the loop's, one with another length is refused."""
    if not monitors:
        return monitors
    out = []
    for monitor in monitors:
        if monitor.window != "rect" and monitor.total_steps != n_steps:
            if monitor.total_steps:
                raise ValueError(
                    f"run(n_steps={n_steps}) cannot weigh a monitor whose dft_window={monitor.window!r} was made for "
                    f"dft_total_steps={monitor.total_steps}. Leave dft_total_steps out, or give the run's own number.")
            monitor = monitor._replace(total_steps=int(n_steps))
        out.append(monitor)
    return out


def refuse_windows_of_open_length(*monitors):
    """A loop that stops by itself does not know the length that a window is made for."""
    windows = {monitor.window for group in monitors for monitor in group or ()} - {"rect"}
    if windows:
        raise ValueError(
            f"run_until_decay cannot weigh a flux monitor or DFT plane with window={sorted(windows)[0]!r}: the window "
            "needs the number of steps, which an early stop does not know. Use window='rect', or run() with a fixed "
            "number of steps.")


def dft_window_weight(step: int, total_steps: int, window: str, alpha: float) -> jnp.ndarray:
    """Streaming DFT window weight for a given timestep.

    Parameters
    ----------
    step : int
        Current timestep index.
    total_steps : int
        Total number of timesteps in the simulation.
    window : str
        Window type: ``"rect"``, ``"hann"``, or ``"tukey"``.
    alpha : float
        Shape parameter for the Tukey window (ignored for others).

    Returns
    -------
    jnp.ndarray
        Scalar weight in [0, 1].
    """
    if total_steps <= 1 or window == "rect":
        return jnp.asarray(1.0, dtype=jnp.float32)

    n = jnp.asarray(step, dtype=jnp.float32)
    N = jnp.asarray(total_steps - 1, dtype=jnp.float32)
    x = n / jnp.maximum(N, 1.0)

    if window == "hann":
        return 0.5 * (1.0 - jnp.cos(2.0 * jnp.pi * x))

    if window == "tukey":
        a = float(alpha)
        if a <= 0.0:
            return jnp.asarray(1.0, dtype=jnp.float32)
        if a >= 1.0:
            return 0.5 * (1.0 - jnp.cos(2.0 * jnp.pi * x))
        left = 0.5 * (1.0 + jnp.cos(jnp.pi * (2.0 * x / a - 1.0)))
        right = 0.5 * (1.0 + jnp.cos(jnp.pi * (2.0 * x / a - 2.0 / a + 1.0)))
        return jnp.where(
            x < a / 2.0,
            left,
            jnp.where(x <= 1.0 - a / 2.0, 1.0, right),
        )

    raise ValueError(f"dft_window must be 'rect', 'hann', or 'tukey', got {window!r}")


def _traced(*values):
    return any(isinstance(v, jax.core.Tracer) for v in values)


def _kind(kind):
    kind = kind.kind if isinstance(kind, Channel) else kind
    if kind not in ('E', 'H'):
        raise ValueError('DFT channel kind must be E or H')
    return kind


def _offset(kind, time_shift):
    clock = TimeBase(0.0, 0)
    return (clock.e_offset if kind == 'E' else clock.h_offset) + time_shift


def _fixed(turns):
    """Turns modulo one as 64-bit fixed point: (high, low) uint32 words."""
    scaled = np.mod(np.asarray(turns, np.float64), 1.0) * 2.0 ** 32
    high = np.floor(scaled)
    low = np.floor((scaled - high) * 2.0 ** 32)
    return np.stack([np.mod(high, 2.0 ** 32), low]).astype(np.uint32)


def _words(freqs, dt, offset):
    """Host constants of one channel: per-step turns and stamp offset, (4, nf) uint32."""
    turns = freqs * dt
    return np.concatenate([_fixed(turns), _fixed(turns * offset)])


def _high_product(a, b):
    """High 32 bits of the 64-bit product of two uint32 arrays."""
    a0, a1, b0, b1 = a & 0xFFFF, a >> 16, b & 0xFFFF, b >> 16
    low, cross1, cross2 = a0 * b0, a0 * b1, a1 * b0
    middle = (low >> 16) + (cross1 & 0xFFFF) + (cross2 & 0xFFFF)
    return a1 * b1 + (cross1 >> 16) + (cross2 >> 16) + (middle >> 16)


def _unit(step, words, dtype):
    """exp(-j 2 pi (step * turns + offset)), the phase in 64-bit fixed point."""
    n = jnp.asarray(step, dtype=jnp.int32)[..., None]
    step_high, step_low, offset_high, offset_low = (jnp.asarray(w, jnp.uint32) for w in words)
    negative = n < 0
    m = jnp.where(negative, -(n + 1), n).astype(jnp.uint32)
    low = m * step_low
    high = m * step_high + _high_product(m, step_low)
    low_n = low + step_low
    high_n = high + step_high + (low_n < low).astype(jnp.uint32)
    low_n, high_n = ~low_n + jnp.uint32(1), ~high_n + (low_n == 0).astype(jnp.uint32)
    low, high = jnp.where(negative, low_n, low), jnp.where(negative, high_n, high)
    total_low = low + offset_low
    total = high + offset_high + (total_low < low).astype(jnp.uint32)
    real = jnp.finfo(dtype).dtype
    if real == jnp.float64:
        angle = (2.0 * np.pi) * (total.astype(real) * 2.0 ** -32 + total_low.astype(real) * 2.0 ** -64)
        return (jnp.cos(angle) - 1j * jnp.sin(angle)).astype(dtype)
    quarter = total >> 30
    angle = (total & jnp.uint32(0x3FFFFFFF)).astype(real) * real.type(np.pi / 2 * 2.0 ** -30)
    c, s = jnp.cos(angle), jnp.sin(angle)
    cosine = jnp.select([quarter == 0, quarter == 1, quarter == 2], [c, -s, -c], s)
    sine = jnp.select([quarter == 0, quarter == 1, quarter == 2], [s, c, -s], -c)
    return (cosine - 1j * sine).astype(dtype)


def _bits(x, shift):
    """uint32 ``x * 2**shift``, zero where every bit leaves the word."""
    left = jnp.where(shift < 32, x << jnp.clip(shift, 0, 31).astype(jnp.uint32), jnp.uint32(0))
    right = jnp.where(shift > -32, x >> jnp.clip(-shift, 0, 31).astype(jnp.uint32), jnp.uint32(0))
    return jnp.where(shift >= 0, left, right)


def _product_turns(a, b):
    """``a * b`` modulo one in 64-bit fixed point, from two float32 arrays.

    Each factor is a 24-bit integer times a power of two, so the 48-bit
    product is exact; bits below 2**-64 are dropped.
    """
    (ma, ea), (mb, eb) = jnp.frexp(a), jnp.frexp(b)
    x, y = (jnp.abs(jnp.ldexp(m, 24)).astype(jnp.uint32) for m in (ma, mb))
    shift = ea + eb + 16
    low, high = x * y, _high_product(x, y)
    low, high = (_bits(low, shift) | _bits(high, shift + 32),
                 _bits(high, shift) | _bits(low, shift - 32))
    flip = (ma < 0) != (mb < 0)
    return (jnp.where(flip, ~high + (low == 0).astype(jnp.uint32), high),
            jnp.where(flip, ~low + jnp.uint32(1), low))


def _parts(value):
    """Keep a concrete operand's low word before JAX narrows its high word."""
    if jax.config.x64_enabled:
        return (jnp.asarray(value, jnp.float64),)
    if _traced(value):
        return (jnp.asarray(value, jnp.float32),)
    exact = np.asarray(value, np.float64)
    high = exact.astype(np.float32)
    return jnp.asarray(high), jnp.asarray(exact - high, jnp.float32)


def _traced_words(bins, times, offset):
    """Fixed point turns from the available words of both operands."""
    freqs, dt = bins[0], times[0]
    if jax.config.x64_enabled:
        turns = freqs.astype(jnp.float64) * jnp.asarray(dt, jnp.float64)

        def fixed(turns):
            scaled = jnp.mod(turns, 1.0) * 2.0 ** 32
            high = jnp.floor(scaled)
            return jnp.mod(high, 2.0 ** 32).astype(jnp.uint32), jnp.floor((scaled - high) * 2.0 ** 32).astype(jnp.uint32)

        return jnp.stack([*fixed(turns), *fixed(turns * offset)])

    def product(scale):
        products = (_product_turns(f, t * scale) for f in bins for t in times)
        high, low = next(products)
        for more_high, more_low in products:
            low = low + more_low
            high = high + more_high + (low < more_low).astype(jnp.uint32)
        return high, low

    return jnp.stack([*product(1.), *product(jnp.asarray(offset, jnp.float32))])


def _phase_inputs(freqs, dt, offset):
    """Prepare phase words before either the replay jit or a streaming step."""
    if not _traced(freqs, dt, offset):
        frequencies = np.asarray(freqs, dtype=np.float64).ravel()
        return jnp.asarray(_words(frequencies, float(dt), offset)), None
    bins = tuple(jnp.ravel(f) for f in _parts(freqs))
    times = _parts(dt)
    words = _traced_words(*jax.lax.stop_gradient((bins, times, offset)))
    return words, bins[0]


@partial(jax.custom_jvp, nondiff_argnums=(5,))
def _phase_of(step, freqs, dt, offset, words, dtype):
    unit = _unit(step, words, dtype)
    return jnp.where(jnp.isfinite(freqs * dt * offset), unit, jnp.nan)


@_phase_of.defjvp
def _phase_of_jvp(dtype, primals, tangents):
    step, freqs, dt, offset, words = primals
    _, dfreqs, ddt, doffset, _ = tangents
    unit = _phase_of(step, freqs, dt, offset, words, dtype)
    slot = step.astype(jnp.finfo(dtype).dtype) + offset
    turns = slot[..., None] * (dfreqs * dt + freqs * ddt) + freqs * dt * doffset
    return unit, (-2j * jnp.pi * turns * unit).astype(dtype)


def _traced_unit(step, words, freqs, dt, offset, dtype):
    if freqs is None:
        return _unit(step, words, dtype)
    real = jnp.finfo(dtype).dtype
    freqs, dt, offset = (jnp.asarray(v, dtype=real) for v in (freqs, dt, offset))
    return _phase_of(jnp.asarray(step, jnp.int32), freqs, dt, offset, words, dtype)


def host_stamp(freqs, dt, kinds):
    """Host float64 unit stamps (nf, C); phase() computes in float32 with x64 off."""
    frequencies = np.asarray(freqs, dtype=np.float64).ravel()
    offsets = np.asarray([_offset(_kind(k), 0.) for k in kinds], dtype=np.float64)
    return np.exp(-2j * np.pi * frequencies[:, None] * offsets[None, :] * np.float64(dt))


def phase(step, freqs, dt, kind='E', *, dtype=None, time_shift=0.):
    """DFT weight including dt, with a single kind-dependent time offset.

    ``time_shift`` is in steps; it supports explicitly staged channels and
    clock mutations. No caller applies an additional H half-step factor.
    The phase is in fixed point; its words come from the host, or from the
    trace where ``freqs`` or ``dt`` is traced (module docstring).
    """
    kind = _kind(kind)
    dtype = np.dtype(dtype or (np.complex128 if jax.config.x64_enabled else np.complex64))
    offset = _offset(kind, time_shift)
    real = jnp.finfo(dtype).dtype
    words, bins = _phase_inputs(freqs, dt, offset)
    return _traced_unit(step, words, bins, dt, offset, dtype) * jnp.asarray(dt, dtype=real)


def compensated_add(total, compensation, term):
    """Return the compensated total and rounding compensation; read the total.

    Complex components are compensated separately, in the input dtype.
    For output cotangents (T, C), total and term receive T and the input
    compensation receives -T, by cancellation of C. A scan's final
    compensation alone therefore has zero cotangent to every term.
    """
    y = term - compensation
    new_total = total + y
    new_compensation = (new_total - total) - y
    return new_total, new_compensation


def compensated_product(left, right):
    """``left.T @ right``, for terms much larger than their sum: the rounding of each addition is carried along."""
    def add(carry, rows):
        (total, lost), (a, b) = carry, rows
        return compensated_add(total, lost, a[:, None]*b), None

    zero = jnp.zeros((left.shape[1], right.shape[1]), jnp.result_type(left, right))
    return jax.lax.scan(add, (zero, zero), (left, right))[0][0]


def accumulate(acc, sample, step, freqs, dt, kind='E', *, total_steps=1,
               window='rect', alpha=.5, time_shift=0.):
    """Add one sampled channel; field dimensions follow the frequency axis."""
    if not isinstance(acc, tuple) or len(acc) != 2 or any(
            not hasattr(a, 'shape') or not hasattr(a, 'dtype') for a in acc):
        raise TypeError('accumulate requires a tuple of two arrays')
    total, compensation = acc
    weight = phase(step, freqs, dt, kind, dtype=total.dtype, time_shift=time_shift)
    weight *= dft_window_weight(step, total_steps, window, alpha)
    shape = weight.shape + (1,) * jnp.ndim(sample)
    term = (jnp.asarray(sample)[None, ...] * weight.reshape(shape)).astype(total.dtype)
    return compensated_add(total, compensation, term)


def transform(records, freqs, dt, kind='E', *, n_valid=None,
              window='rect', alpha=.5, time_shift=0.):
    """Replay stored records with the running kernel's stamps and weights.

    Row n of ``records`` is slot n. Samples, ``n_valid``, and (when traced)
    ``freqs`` and ``dt`` are array arguments of one compiled replay per
    record shape; nothing is specialised on their values.
    """
    records = jnp.asarray(records)
    offset = float(_offset(_kind(kind), time_shift))
    dtype = np.dtype(jnp.result_type(records.dtype, jnp.complex64))
    limit = len(records) if n_valid is None else n_valid
    words, bins = _phase_inputs(freqs, dt, offset)
    return _replay(records, (words, bins) if bins is not None else words,
                   jnp.asarray(dt, dtype=jnp.finfo(dtype).dtype), limit,
                   traced=bins is not None, offset=offset, window=window, alpha=alpha)


@partial(jax.jit, static_argnames=('traced', 'offset', 'window', 'alpha'))
def _replay(records, spectrum, dt, limit, *, traced, offset, window, alpha):
    """The spectrum holds fixed-point phase words. Bins supply the derivative.

    The record is summed in blocks of ``_BLOCK`` steps, one matrix product
    per block, blocks added in order. The weights are the streaming
    kernel's; the order of additions inside a block is the product's, so a
    channel read both ways agrees to the accumulated-quantity bar (J7-1,
    1e-4 of peak), not bit for bit.
    """
    dtype = jnp.result_type(records.dtype, jnp.complex64)
    real = jnp.finfo(dtype).dtype
    spectrum, bins = spectrum if traced else (spectrum, None)
    length = records.shape[0]
    blocks = -(-length // _BLOCK)
    flat = jnp.pad(records.reshape(length, -1), ((0, blocks * _BLOCK - length), (0, 0)))
    steps = jnp.arange(blocks * _BLOCK).reshape(blocks, _BLOCK)
    initial = jnp.zeros((spectrum.shape[-1], flat.shape[1]), dtype=dtype)

    def body(acc, item):
        n, block = item
        block = jnp.where(((n < limit) & (n < length))[:, None], block, 0)
        unit = _traced_unit(n, spectrum, bins, dt, offset, dtype)
        weight = unit * jnp.asarray(dt, dtype=real)
        weight *= jnp.broadcast_to(dft_window_weight(n, length, window, alpha), n.shape)[:, None]
        term = jnp.einsum('nf,nm->fm', weight, block.astype(dtype),
                          precision=jax.lax.Precision.HIGHEST)
        return compensated_add(*acc, term), None

    total, _ = jax.lax.scan(body, (initial, initial), (steps, flat.reshape(blocks, _BLOCK, -1)))[0]
    return total.reshape(spectrum.shape[-1], *records.shape[1:])


def half_step_current_phase(freqs: jnp.ndarray, dt: float) -> jnp.ndarray:
    """exp(+j pi f dt): turns an E-stamped current spectrum into an H-stamped one.

    For spectra supplied already stamped at E's time (legacy callers, the
    ring-down's slot-relative completion). Scan records never need it: the
    kernel stamps H itself.
    """
    return jnp.exp(1j * jnp.pi * jnp.asarray(freqs) * dt)


half_step_current_phase.__annotations__ = {
    "freqs": "jnp.ndarray", "dt": "float", "return": "jnp.ndarray",
}
