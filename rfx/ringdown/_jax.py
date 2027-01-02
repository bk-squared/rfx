"""Ring-down completion with a frozen first-order pole derivative.

Physics. After the pulse, every port voltage and current is a finite sum of the
same damped oscillations, ``y_n = sum_k r_k lambda_k**n``; the completion
(``rfx.ringdown``) identifies them on the last part of the record and adds the
unrecorded part of each spectrum in closed form. A gradient of an objective
built on that completed spectrum must be the derivative of the INFINITE-record
spectrum: when a design parameter moves a resonance, the frequency-shift term
``r n dt s' lambda**n`` is what a cut record lacks and the completion supplies.

The map, ``y (n, C) -> completed spectra (nf, C)``, is the research lane's E3':

* VALUE: the pencil poles ``s0`` from the host (``jax.pure_callback`` on
  ``stop_gradient`` data, identified by :func:`rfx.ringdown.identify`, the
  same rules ``run(ringdown=...)`` uses) and their least-squares residues at
  the common filtered data and basis for D>1 (the original window for D1);
  the original-reference closed-form tail; the plain DFT of the
  record. No pole step is taken, so the value is ``run()``'s completion.
* DERIVATIVE of the poles: the Gauss-Newton implicit derivative at ``s0`` with
  the Jacobian and the channel weights frozen at their primal values,
  ``s(y) = s0 + Dmat (y - stop_gradient(y))``, ``Dmat dy`` the least-squares
  solution of ``A ds = W^(1/2) P_B^perp F(dy)`` with
  ``A = W^(1/2) P_B^perp D`` (variable
  projection, Kaufman's Jacobian, ``D[:, ch, k] = F(t exp(s_k t)) c_k,ch``,
  ``W`` the squared inverse-RMS(F(y)) channel weights) held constant. For
  D>1 the optional guard data restore dropped eigenvalues to B, D and the
  frozen residue solve for this step only. Only the original joint poles
  move in the refit. This agrees with model tangents at zero residual
  in the augmented fit. D1 retains its original-window arithmetic for the
  value; its derivative also fits the growing poles the value leaves out.
  The original zero step supplies the value even if the guard derivative
  is refused, so ``s(y) == s0`` bit for bit.
* RESIDUES re-fitted differentiably at ``s(y)`` (QR of the traced basis).
* TAIL. ``1 - lambda z = -expm1(s dt + log z)``: near a resonance the two
  imaginary parts, each about ``omega dt``, cancel to about ``alpha dt``, so in
  complex64 the difference loses ``omega / alpha = 2 Q`` of its digits (a Q
  1e4 mode completed 1.9e-3 off, its derivative 3.8e-3). The host forms
  ``s0 dt + log z`` in float64 with the poles; the device adds only the
  zero-valued ``ds dt``, so the value keeps float32's relative precision at
  any Q and the derivative is unchanged.
* PHASE. In complex64 the product ``s t`` loses ``omega t 2**-24`` rad, which
  grows with the record. The host also sends each pole's turns per step as the
  DFT kernel's 64-bit fixed-point words; every basis row, filter gain,
  reference and the tail's ``lambda**n`` take their phase from the whole step
  number. Double precision keeps the direct product.

Static shapes. ``jax.jit`` needs a fixed pole count: the host returns ``k_max``
poles, the real ones first, padded with an inert pole (``lambda = 0.5`` per
step) and a mask. Every least-squares problem is solved on
``[A * mask; diag(1 - mask)]`` against ``[b; 0]``: a padded column is a unit
vector in its own extra row, so the real columns see exactly their unpadded
problem. Guard poles occupy spare slots only during the derivative solve.
For an accepted step the padded residues and pole derivatives are zero.

Transport. The window goes to the host as ``uint32`` words of its samples and
the poles come back as ``uint32`` words of their real and imaginary parts
(``lax.bitcast_convert_type``): JAX 0.4.33 canonicalises a callback's arguments
on the host-callback thread, where a scoped x64 context is not active, which
rounded float64 data to float32 and rejected a complex128 return (the lane's
run 369367264106). ``uint32`` is what it is under any x64 setting, and both
views are exact.

Precision. The map computes in float64/complex128 when the CALLER has enabled
JAX x64, otherwise in float32/complex64. This module never enables x64.
Constants (the DFT kernels, ``z``, ``z**(N+1)``) are built on the host in
float64 and cast.
"""

from __future__ import annotations

import inspect
from typing import NamedTuple
import warnings
from hashlib import sha256

import jax
import numpy as np

INERT_LAMBDA = 0.5
DFT_BLOCK = 1024
MUTATIONS = (None, "poles_constant", "hold_residues", "device_tail_arg")
STATUS_OK, STATUS_FAILED, STATUS_OVER_BUDGET = 0, 1, 2
STATUS_INCONSISTENT, STATUS_PRECONDITION = 3, 4
STATUS_TRACED_FIT_RANK = 5
STATUS_TRACED_POLE_STEP_RANK = 6
STATUS_TRACED_FIT_NONFINITE = 7
STATUS_JOINT_CAPACITY = 8
STATUS_JOINT_BASIS_RANK = 9
STATUS_GUARD_CAPACITY = 10
STATUS_GUARD_RANK = 11
STATUS_GUARD_NONFINITE = 12


@jax.tree_util.register_pytree_node_class
class _WindowRecords(tuple):
    """Main and long coefficient records with separate derivative status leaves."""

    derivative_status: object

    def __new__(cls, records, derivative_status):
        pair = super().__new__(cls, records)
        pair.derivative_status = derivative_status
        return pair

    def __getnewargs__(self):
        return tuple(self), self.derivative_status

    def tree_flatten(self):
        return (tuple(self), self.derivative_status), None

    @classmethod
    def tree_unflatten(cls, aux, children):
        return cls(*children)


class HostPhases(NamedTuple):
    """``tail_arg`` with the phase words ``(4, K)`` of the poles and of the guard poles."""

    tail_arg: jax.Array
    turns: jax.Array
    guard_turns: jax.Array | None = None


def working_dtypes():
    """``(real, complex)`` dtypes of the map: float64 only if the caller enabled x64."""
    import jax
    import jax.numpy as jnp
    if bool(jax.config.read("jax_enable_x64")):
        return jnp.float64, jnp.complex128
    return jnp.float32, jnp.complex64


def _callback_keywords():
    """JAX >= 0.4.34 takes ``vmap_method``; 0.4.33 knows only ``vectorized``
    and would pass an unknown keyword to the host function as an argument."""
    import jax
    if "vmap_method" in inspect.signature(jax.pure_callback).parameters:
        return {"vmap_method": "sequential"}
    return {"vectorized": False}


def _replicated_like(array):
    """Return the replica layout for a concrete multi-device identification window."""
    while hasattr(array, "primal"):
        array = array.primal
    if isinstance(array, jax.core.Tracer):
        return None
    sharding = getattr(array, "sharding", None)
    if sharding is None or len(sharding.device_set) == 1:
        return None
    if isinstance(sharding, jax.sharding.NamedSharding):
        return jax.sharding.NamedSharding(sharding.mesh, jax.sharding.PartitionSpec())
    return jax.sharding.NamedSharding(
        jax.sharding.Mesh(np.asarray(sharding._device_assignment), ("d",)),
        jax.sharding.PartitionSpec())


def _window_callback(window, host, shapes, *inputs):
    """Run once and replicate every output before decoding its words.

    Concrete arrays go to one device first. In compiled code, which a concrete
    window can enter too, :func:`rfx._host_once.host_once` keeps the other
    devices out of the exchange while the host works.
    """
    from rfx._host_once import host_once
    target = _replicated_like(window)
    if target is None or any(isinstance(value, jax.core.Tracer) for value in inputs):
        outputs = host_once(host, shapes, *inputs, **_callback_keywords())
    else:
        inputs = jax.device_put(inputs, target.mesh.devices.flat[0])
        outputs = jax.pure_callback(host, shapes, *inputs, **_callback_keywords())
    return outputs if target is None else jax.device_put(outputs, target)


def host_poles(identify_window, window, k_max, dt, freqs, *, guard=False):
    """``(s, mask, status, tail_arg, count)`` from the host, traced constants.

    ``identify_window(w)`` gets the window as a numpy array of the traced
    window's own dtype and shape, bit for bit, and returns the kept poles
    (complex, per second, at the original step), or (poles, completion mask).
    Mask value 2 retains an unresolved kept pole without a tail; value 3
    retains a discarded-growing joint column without a tail. ``window`` is
    ``stop_gradient``-ed here. Returns ``s (k_max,)`` in the working complex
    dtype (the real poles first, then inert ones, ``lambda = 0.5`` per step),
    ``mask (k_max,)`` in int32, ``status`` (int32):
    :data:`STATUS_OK`, :data:`STATUS_FAILED` (the identification raised) or
    :data:`STATUS_OVER_BUDGET` (more than ``k_max`` poles), on either failure
    with an all-zero mask; and ``tail_arg (nf, k_max)``, ``s dt + log z`` at
    ``freqs`` formed in float64 on the host and then cast (see the module
    docstring, TAIL). In single precision it comes as :class:`HostPhases`,
    with the phase words of the poles; :func:`completion` takes it as it is. ``count`` is the active joint count before padding or budget
    rejection, or -1 if identification raised; it survives an empty failure mask.
    With ``guard=True``, append the derivative-only poles and mask in unused
    slots starting at count, the full dropped count and a capacity flag.
    On overflow no partial guard basis is returned.

    On a concrete mesh, place the callback input on one device before
    broadcasting its outputs. Reinterpreting a maximal callback output
    as replicated can leave the other devices with empty pole masks.
    """
    return _host_poles_callback(identify_window, window, k_max, dt, freqs, with_digest=False, guard=guard)


_DEFAULT_HOST_POLES = host_poles


def _host_poles_with_digest(identify_window, window, k_max, dt, freqs, *, guard=False):
    if host_poles is not _DEFAULT_HOST_POLES:
        return (*host_poles(identify_window, window, k_max, dt, freqs, guard=guard), None)
    return _host_poles_callback(identify_window, window, k_max, dt, freqs, with_digest=True, guard=guard)


def _host_poles_callback(identify_window, window, k_max, dt, freqs, *, with_digest, guard=False):
    import jax
    import jax.numpy as jnp

    from rfx.measurement.dft import _words
    from rfx.ringdown import IdentificationMemoryRefused

    rdt, cdt = working_dtypes()
    K = int(k_max)
    part = np.dtype(rdt)
    n_words = part.itemsize // 4
    in_dtype = np.dtype(window.dtype)
    shape = tuple(int(d) for d in window.shape)
    dt = float(dt)
    inert = complex(np.log(INERT_LAMBDA)) / dt
    logz = -2j * np.pi * np.asarray(freqs, dtype=np.float64) * dt
    nf = int(logz.size)

    def turns(s):
        """Host phase words of the poles, none where the caller works in float64."""
        return () if n_words > 1 else (_words(-s.imag / (2.0 * np.pi), dt, 0.0),)

    def words(z):
        """Complex float64 values as uint32 words of their working-precision parts."""
        parts = np.ascontiguousarray(np.stack([z.real, z.imag], axis=-1).astype(part))
        return parts.view(np.uint32).reshape(z.shape + (2, n_words))

    def host(words_in):
        w = np.ascontiguousarray(np.asarray(words_in, dtype=np.uint32)).view(in_dtype)
        w = w.reshape(shape)
        digest = (
            (np.frombuffer(sha256(memoryview(w).cast("B")).digest(), dtype=np.uint32),)
            if with_digest else ()
        )
        s_out = np.full(K, inert, dtype=np.complex128)
        mask = np.zeros(K, dtype=np.int32)
        status = STATUS_OK
        identified = None
        try:
            identified = identify_window(w)
            if isinstance(identified, tuple) and len(identified) == 3:
                poles, complete, role = identified
            else:
                poles, complete = identified if isinstance(identified, tuple) else (identified, True)
                role = getattr(identified, "role", np.zeros(np.size(poles), np.int32))
            s = np.asarray(poles, dtype=np.complex128).ravel()
        except IdentificationMemoryRefused:
            raise
        except (TimeoutError,): raise
        except Exception:  # noqa: BLE001
            s, status = np.zeros(0, dtype=np.complex128), STATUS_FAILED
        count = -1 if status == STATUS_FAILED else s.size
        if s.size > K:
            joint = hasattr(identified, "role") or (isinstance(identified, tuple) and len(identified) == 3)
            s, status = np.zeros(0, dtype=np.complex128), STATUS_JOINT_CAPACITY if joint else STATUS_OVER_BUDGET
        s_out[:s.size] = s
        if s.size:
            mask[:s.size] = np.where(np.asarray(role) == 1, 3, np.where(complete, 1, 2))
        arg = s_out[None, :] * dt + logz[:, None]
        result = (words(s_out), mask, np.asarray(status, dtype=np.int32), words(arg),
                  np.asarray(count, dtype=np.int32), *turns(s_out))
        if not guard:
            return result + digest
        dropped = np.asarray(getattr(identified, "s_guard", ()), np.complex128).ravel()
        overflow = dropped.size > 0 and count + dropped.size > K
        s_guard = np.full(K, inert, dtype=np.complex128)
        guard_mask = np.zeros(K, dtype=np.int32)
        if status == STATUS_OK and not overflow:
            slots = slice(count, count + dropped.size)
            s_guard[slots] = dropped
            guard_mask[slots] = 1
        return (*result, words(s_guard), guard_mask, np.int32(dropped.size), np.bool_(overflow), *turns(s_guard)) + digest

    w_in = jax.lax.bitcast_convert_type(jax.lax.stop_gradient(window), jnp.uint32)
    shapes: tuple[jax.ShapeDtypeStruct, ...] = (
        jax.ShapeDtypeStruct((K, 2, n_words), jnp.uint32),
        jax.ShapeDtypeStruct((K,), jnp.int32),
        jax.ShapeDtypeStruct((), jnp.int32),
        jax.ShapeDtypeStruct((nf, K, 2, n_words), jnp.uint32),
        jax.ShapeDtypeStruct((), jnp.int32))
    phase_words = (jax.ShapeDtypeStruct((4, K), jnp.uint32),) if n_words == 1 else ()
    shapes += phase_words
    if guard:
        shapes += (shapes[0], shapes[1], shapes[4], jax.ShapeDtypeStruct((), jnp.bool_), *phase_words)
    if with_digest:
        shapes += (jax.ShapeDtypeStruct((8,), jnp.uint32),)
    s_words, mask_i, status, arg_words, count, *extra = _window_callback(
        window, host, shapes, w_in)

    def from_words(x):
        parts = jax.lax.bitcast_convert_type(x[..., 0] if n_words == 1 else x, rdt)
        return jax.lax.complex(parts[..., 0], parts[..., 1]).astype(cdt)

    tail_arg = from_words(arg_words)
    if phase_words:
        pole_turns, *extra = extra
        tail_arg = HostPhases(tail_arg, pole_turns, extra.pop(4) if guard else None)
    result = from_words(s_words), mask_i, status, tail_arg, count
    if guard:
        return (*result, from_words(extra[0]), *extra[1:])
    return (*result, *extra)





def _basis(s, M, dt):
    """``B[m, k] = exp(s_k m dt)``, ``m = 0..M-1`` (the window's first sample is m = 0)."""
    import jax.numpy as jnp
    rdt, _cdt = working_dtypes()
    t = jnp.arange(int(M), dtype=rdt) * float(dt)
    return jnp.exp(t[:, None] * s[None, :]), t


def _qr_masked(A, mask):
    """QR of ``[A_n * mask; diag(1 - mask)]``, ``A_n`` = ``A`` with unit-norm columns.

    Returns ``(Q, R, norms)``; ``norms`` are ``stop_gradient``-ed (a column
    scaling does not change a full-rank least-squares solution, so treating it
    as a constant leaves the derivative unchanged) and 1 on padded columns.
    """
    from functools import partial

    import jax
    import jax.numpy as jnp
    from rfx.core.jax_utils import one_matrix_per_call
    mask = jnp.real(mask)
    A = A * mask.astype(A.dtype)[None, :]
    norms = jnp.sqrt(jnp.sum(jnp.abs(A) ** 2, axis=0))
    norms = jax.lax.stop_gradient(jnp.where(mask > 0, norms, 1.0))
    aug = jnp.diag((1.0 - mask).astype(A.dtype))
    A_aug = jnp.concatenate([A / norms.astype(A.dtype)[None, :], aug], axis=0)
    with jax.default_matmul_precision("highest"):
        Q, R = one_matrix_per_call(partial(jnp.linalg.qr, mode="reduced"))(A_aug)
    return Q, R, norms


def _solve_qr(Q, R, norms, mask, b):
    """Least-squares solution for the factorised system against ``[b; 0]``, masked."""
    import jax.numpy as jnp
    from rfx._internal._precision import HIGHEST
    from rfx.core.jax_utils import complex_solve_triangular
    K = R.shape[0]
    b = b.astype(Q.dtype)
    b_aug = jnp.concatenate([b, jnp.zeros((K, b.shape[1]), dtype=b.dtype)], axis=0)
    x = complex_solve_triangular(R, jnp.matmul(jnp.conj(Q).T, b_aug, precision=HIGHEST),
                         lower=False)
    return (x / norms.astype(x.dtype)[:, None]) * jnp.real(mask).astype(x.dtype)[:, None]


def lstsq_masked(A, b, mask):
    Q, R, norms = _qr_masked(A, mask)
    return _solve_qr(Q, R, norms, mask, b)


@jax.custom_jvp
def _first_order_only(Yw, w):
    """``w``, unchanged; a second derivative through it is NaN, with a warning.

    The rule of :func:`_pole_step` passes the channel weights through here.
    Its JVP rule runs only when the record ``Yw`` carries a derivative inside
    that rule, that is, when a second differentiation reaches the
    identification window. It then emits
    :class:`rfx.errors.RingdownSecondDerivativeWarning` while tracing and
    returns a NaN tangent linear in the record's tangent, so the NaN survives
    transposition and reaches only what reads the pole step's derivative.
    """
    return w


@_first_order_only.defjvp
def _first_order_only_jvp(primals, tangents):
    import jax.numpy as jnp
    from rfx.errors import RingdownSecondDerivativeWarning
    _Yw, w = primals
    Yw_dot = tangents[0]
    warnings.warn(
        "a second derivative reached the ring-down completion of forward(ringdown=...): "
        "the completion moves its poles by a first-order step, so a second derivative of a "
        "completed output (ringdown.s_params, s_params_long, poles, probe_spectra) is NaN. "
        "First derivatives, and every derivative of an objective that reads no completed "
        "output, are exact.",
        RingdownSecondDerivativeWarning, stacklevel=2)
    return w, jnp.nan * jnp.sum(Yw_dot, axis=0)


@jax.custom_jvp
def _pole_step(Yw, A, w, mask_c):
    """The frozen Gauss-Newton pole step: zero in value, ``Dmat dYw`` in derivative.

    ``Yw (r, C)`` is the compressed window ``Q2^H Y``, ``A (r*C, K)``
    the frozen compressed weighted Jacobian ``Ghat`` and ``w (C,)`` the
    frozen channel weights. The projection is linear in the window with
    its poles, factors and column norms frozen. The value is the
    least-squares solution against ``(Yw - Yw) w``, which is zero unless the
    data are not finite. The first derivative is the least-squares solution
    against ``dYw w``; a second derivative is NaN (:func:`_first_order_only`).
    The rule computes its value by calling this function again, so the value
    keeps its first derivative under a second differentiation.
    """
    M, C = int(Yw.shape[0]), int(Yw.shape[1])
    return lstsq_masked(A, ((Yw - Yw) * w[None, :]).reshape(M * C, 1), mask_c)[:, 0]


@_pole_step.defjvp
def _pole_step_jvp(primals, tangents):
    Yw, A, w, mask_c = primals
    Yw_dot = tangents[0]
    M, C = int(Yw.shape[0]), int(Yw.shape[1])
    g = _first_order_only(Yw, w)
    ds = _pole_step(Yw, A, w, mask_c)
    ds_dot = lstsq_masked(A, (Yw_dot * g[None, :]).reshape(M * C, 1), mask_c)[:, 0]
    return ds, ds_dot



def completion(y, dt, freqs, n_start, s0, mask, tail_arg, *, plain=None,
               mutation=None, return_aux=False, factors=(), guard=None):
    """Completed spectra of the record ``y (n, C)`` (samples 0..n-1).

    ``s0, mask, tail_arg`` come from :func:`host_poles` for the window
    ``[n_start, n)`` and the bins ``freqs``; the tail starts after sample
    ``n - 1``. ``plain`` may carry :func:`plain_dft` of ``y`` at ``freqs`` when
    the caller already has it. See the module docstring for the value and the
    derivative. ``mutation`` exists only for the unit tests' revived-defect
    checks (:data:`MUTATIONS`).

    ``factors`` is the frozen realized identification cascade for this
    window, original dt/reference and selected channel count, including
    fallback. D>1 minimizes ||F(V)c-F(y)||. F(tV) includes the FIR gain
    and displacement derivative. The refit includes dB^H times the residual;
    the frozen Gauss-Newton rule agrees on model tangents, without claiming
    the derivative of a host pencil on arbitrary residual content.
    ``aux['fit_status']`` is private; callback poles and masks survive a
    residue refusal. D1 executes its existing numerical path without checks.

    Derivatives. For D>1, ``guard`` is the four extra outputs of
    ``host_poles(guard=True)``. If any eigenvalues were dropped, the frozen
    pole derivative jointly fits them with the original columns. On D=1
    nothing is dropped, but the value fits no discarded growing pole; the
    pole derivative jointly fits those with the kept ones
    (:mod:`rfx.ringdown._growing_step`). The
    residue refit and tail use only the original columns. Capacity, rank
    or finiteness failure of the augmented step gives a NaN derivative
    and a separate ``aux['derivative_status']``, preserving the value.
    With no drops the original step supplies the derivative. The poles move by a
    first-order step (:func:`_pole_step`), so an entry of a second-order form
    (``jax.hessian``, or ``jax.grad``, ``jax.jvp``, ``jax.jacfwd``,
    ``jax.jacrev`` nested) that needs the completed spectrum's second
    derivative is NaN. An entry of a joint second-order form that needs only
    its first derivative is exact or NaN, never another finite number.
    The warning :class:`rfx.errors.RingdownSecondDerivativeWarning` shows
    whenever a second differentiation reaches the identification window,
    also when the objective reads no completed output.
    """
    from rfx.measurement.ringdown_tail_jax import plain_dft, tail_dft
    import jax
    import jax.numpy as jnp

    rdt, cdt = working_dtypes()
    if mutation not in MUTATIONS:
        raise ValueError(f"mutation {mutation!r} not in {MUTATIONS}")
    n = int(y.shape[0])
    n_start = int(n_start)
    if not (0 <= n_start < n):
        raise ValueError(f"window [{n_start}, {n}) outside {n} samples")
    K = int(s0.shape[0])
    y = y.astype(rdt)
    yw = y[n_start:]
    Yw = yw.astype(cdt)
    tail_mask = mask == 1
    role = jnp.where(mask == 0, -1, jnp.where(mask == 3, 1, 0))
    joint_active = mask > 0
    mask = ((mask > 0) & ((role == 0) | bool(factors))).astype(rdt)
    mask_c = mask.astype(cdt)

    from rfx.measurement.ringdown_blocked import fit_window

    clock, turns = {}, None
    if isinstance(tail_arg, HostPhases):
        tail_arg, turns, guard_turns = tail_arg
        clock = {'turns': jnp.where(mask > 0, turns, 0), 'guard_turns': guard_turns}
    fit_poles = jnp.where(mask > 0, s0, jnp.log(INERT_LAMBDA)/dt)
    growing = None
    if not factors:
        from rfx.ringdown._growing_step import with_growing

        def growing(y, ds):
            return with_growing(y, ds, s0, dt, mask > 0, role == 1, turns)
    fitted = fit_window(Yw, fit_poles, dt, mask_c, pole_step=_pole_step,
                        constant_poles=mutation == "poles_constant", factors=factors,
                        return_bounded=bool(factors), guard=guard, growing=growing, **clock)
    if factors and guard is not None:
        fitted, derivative_status = fitted
    if factors:
        s, c, c0, ds, fit_status = fitted[:5]
    else:
        (s, c, c0, ds), others = fitted
        fit_status = jnp.asarray(STATUS_OK, jnp.int32)
        s = jnp.where(role == 1, s0 + others, s)
    from rfx.measurement.ringdown_joint import JointCoefficients
    reference = jax.lax.stop_gradient(jnp.where(s0.real > 0, (len(Yw)-1)*dt, 0.))
    filtered = fitted[5] if len(fitted) == 6 else c*jnp.exp(s*reference)[:, None]
    raw, raw_status = traced_raw(Yw, s, dt, joint_active.astype(cdt), turns)
    if not factors:
        filtered = raw
    if factors:
        fit_status = jnp.where(fit_status == 0, raw_status, fit_status)
    sigma, identified = traced_diagnostics(yw, s, dt, factors, filtered, joint_active) if factors else (
        jnp.zeros_like(filtered.real), jnp.ones(filtered.shape, bool))
    record = JointCoefficients(filtered, raw, sigma, identified, role, reference, joint_active, tail_mask,
                               n_start, dt, tuple(factors))
    if mutation == "hold_residues":
        c = jax.lax.stop_gradient(c)

    if plain is None:
        plain = plain_dft(y, dt, freqs)
    spectra = plain + tail_dft(s, c, n_start, n - 1, dt, freqs,
                               None if mutation == "device_tail_arg" else tail_arg, mask=tail_mask,
                               **({} if turns is None else {"turns": turns}))
    if factors:
        completion_finite = jnp.all(jnp.isfinite(plain)) & ((fit_status != STATUS_OK) | jnp.all(jnp.isfinite(spectra)))
        fit_status = jnp.where(~completion_finite,
                               STATUS_TRACED_FIT_NONFINITE, fit_status)
        spectra, s, c, c0, ds = tuple(jnp.where(fit_status == STATUS_OK, v, jnp.nan)
                                     for v in (spectra, s, c, c0, ds))
    if not return_aux:
        return spectra
    aux = {"s_pencil": s0, "mask": mask, "delta_s": ds, "s": s, "c": c, "c0": c0,
           "n_real": jnp.sum(mask), "k_max": K, "n_start": n_start, "n_record": n,
           "fit_status": fit_status, "coefficient_record": record}
    if factors and guard is not None:
        aux["derivative_status"] = derivative_status
    return spectra, aux


def traced_raw(y, s, dt, mask, turns=None):
    """Raw joint LS with both moving-basis terms and bounded references.

    The supplied pole tangent includes G's filtered implicit pencil step.
    The refit's reference term and final transport differentiate together.
    """
    import jax
    import jax.numpy as jnp

    from rfx.measurement import ringdown_blocked as b

    frozen = jax.lax.stop_gradient(s)
    geometry = b._filtered_geometry(frozen, dt, len(y), (), *(() if turns is None else (turns,)))
    plan = b._block_plan(len(y), 2*s.size+y.shape[1], s.dtype)
    blocks, norms, _, finite = b._filtered_factor(jax.lax.stop_gradient(y), frozen, dt, mask, geometry, plan)
    blocks = jax.tree_util.tree_map(jax.lax.stop_gradient, blocks)
    r, _, rhs, _, _, nb, _ = blocks
    rank = b._filtered_rank(r, mask, len(y)) & jnp.all((mask == 0) | (norms > 0))
    safe_r = jnp.where(rank & finite, r, jnp.eye(s.size, dtype=s.dtype))
    blocks = (safe_r, *blocks[1:])
    c0 = jax.lax.stop_gradient(b._filtered_coefficients(safe_r, rhs, nb, mask))
    c = b._filtered_refit(y, s, frozen, dt, mask, geometry, blocks, c0, plan)
    status = jnp.where(~finite | ~jnp.all(jnp.isfinite(c)), STATUS_TRACED_FIT_NONFINITE,
                       jnp.where(~rank, STATUS_JOINT_BASIS_RANK, 0))
    return c, status.astype(jnp.int32)


def traced_diagnostics(y, s, dt, factors, coefficients, active):
    """Frozen diagnostic covariance in double precision, outside the AD graph.

    Words preserve x64 across callback threads. No poles are extracted and
    no coefficient table is refitted by this diagnostic operation.
    """
    import jax
    import jax.numpy as jnp

    from rfx.measurement.ringdown_joint import conditional_diagnostics
    from rfx import ringdown as rd

    real = np.dtype(coefficients.real.dtype)
    complex_dtype = np.dtype(coefficients.dtype)
    shape = coefficients.shape
    words_per_real = real.itemsize//4

    def encode(value):
        return jax.lax.stop_gradient(value).view(jnp.uint32)

    def decode(value, dtype, target):
        return np.ascontiguousarray(value).view(dtype).reshape(target)

    def host(yw, sw, cw, mask):
        window = decode(yw, np.dtype(y.dtype), y.shape)
        poles = decode(sw, complex_dtype, s.shape)
        values = decode(cw, complex_dtype, shape)
        used = np.asarray(mask, bool)
        sigma = np.zeros(shape, real)
        identified = np.zeros(shape, bool)
        if np.any(used):
            sigma[used], identified[used] = conditional_diagnostics(
                window, poles[used], dt, factors, values[used],
                memory_bound=rd.IDENTIFY_MEMORY_BOUND_BYTES)
        result = np.ascontiguousarray(sigma).view(np.uint32)
        return result.reshape(shape+(() if words_per_real == 1 else (words_per_real,))), identified

    sizes = (jax.ShapeDtypeStruct(shape+(() if words_per_real == 1 else (words_per_real,)), jnp.uint32),
             jax.ShapeDtypeStruct(shape, jnp.bool_))
    words, identified = _window_callback(
        y, host, sizes, encode(y), encode(s), encode(coefficients), jax.lax.stop_gradient(active))
    return jax.lax.bitcast_convert_type(words, coefficients.real.dtype), identified
