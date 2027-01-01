"""Shared JAX utility helpers used across rfx sub-modules.

``jax.extend`` is loaded here, together with rfx, and not by the first
simulation that needs it. On JAX 0.12.2 loading it adds an entry to the key
under which JAX keeps compiled programs, so everything compiled before,
the user's simulation included, would be compiled a second time.
"""
import contextlib
import contextvars
import functools
import threading
import warnings

import jax
import jax.extend.core
import jax.numpy as jnp
import jax.scipy.linalg
import jaxlib
import numpy as np

from rfx._internal._precision import HIGHEST
from rfx._runtime_floor import _version_key
from rfx.backend import backend_class

def is_tracer(x: object) -> bool:
    """Return True if *x* is a JAX abstract tracer value.

    Use before any host-side coercion (float(), np.array(), etc.).
    """
    return isinstance(x, jax.core.Tracer)


@jax.custom_jvp
def rounded_value(x):
    """Round this intermediate at its own precision before the next operation; its derivative is that of ``x``."""
    return jnp.copysign(jnp.abs(x), x)


@rounded_value.defjvp
def _rounded_value_jvp(primals, tangents):
    return rounded_value(*primals), tangents[0]


def as_plain(x):
    """``x`` as a plain call holds it: a compiler may not merge this operation with the next or fold it into it."""
    return rounded_value(jax.lax.optimization_barrier(x)) if is_tracer(x) else x


def host_value(x):
    """A concrete value outside JAX, so that arithmetic on it is not staged in a compiled call; a traced one as it is."""
    if is_tracer(x):
        return x
    return float(x) if np.ndim(x) == 0 else np.asarray(x)


def holds_everywhere(x, value) -> bool:
    """Whether a concrete array is known to equal ``value`` in every entry; a traced or non-addressable one is not.

    NumPy reads a CPU array where it lies. A large array on another device is compared there.
    """
    if is_tracer(x) or not getattr(x, "is_fully_addressable", True):
        return False
    if isinstance(x, jax.Array) and x.size > 4096 and any(backend_class(d.platform).name != "cpu" for d in x.devices()):
        with jax.ensure_compile_time_eval():
            return bool(jnp.all(x == value))
    return bool(np.all(np.asarray(x) == value))


def setup_module(*values):
    """NumPy when ``values`` are concrete arrays of a CPU run and nothing records this code, else ``jax.numpy``.

    An eager ``jax.numpy`` call compiles one program per operation and array shape. Set-up runs each of them once, so
    the first run of a model waited for about a hundred compilations that NumPy does not need. Sums, products,
    comparisons, copies and quotients of arrays give the same bits in both. Two kinds of operation do not, so keep
    them out: ``exp``, ``sin`` and the like, and an array divided by one number, which XLA multiplies by the
    rounded reciprocal. Numbers with a dtype, arrays made without one,
    which take the dtype of what they meet, values a caller committed to a device and values on several devices stay
    with JAX.
    """
    arrays = [value for value in jax.tree.leaves(values) if hasattr(value, "dtype")]
    if any(map(is_tracer, arrays)) or backend_class().name != "cpu":
        return jnp
    if any(value.ndim == 0 and value.dtype != bool for value in arrays):
        return jnp
    if any(getattr(value, "weak_type", False) for value in arrays):
        return jnp
    if any(isinstance(value, jax.Array) and (value.committed or len(value.devices()) != 1) for value in arrays):
        return jnp
    return jnp if is_tracer(jnp.zeros(())) else np


def eager_setup(compute, *values):
    """``compute(xp, *values)`` with ``xp`` from :func:`setup_module`; the arrays it returns are JAX arrays.

    They are put on the device, because inside a trace ``jnp.asarray`` of a NumPy array compiles a program for each
    shape, also where the trace does not record it.
    """
    if setup_module(*values) is jnp:
        return compute(jnp, *values)
    given = {}

    def to_host(value):
        if isinstance(value, np.ndarray):
            return value.astype(jax.dtypes.canonicalize_dtype(value.dtype), copy=False)
        if not isinstance(value, jax.Array):
            return value
        host = np.asarray(value)
        given[id(host)] = host, value
        return host

    def to_jax(value):
        if not isinstance(value, (np.ndarray, np.generic)):
            return value
        return given[id(value)][1] if id(value) in given else jax.device_put(value)

    with np.errstate(all="ignore"):
        return jax.tree.map(to_jax, compute(np, *jax.tree.map(to_host, values)))


def setup_zeros(shape, dtype):
    """Zeros for the state a run starts from, without a program for each shape on a CPU."""
    return eager_setup(lambda xp: xp.zeros(shape, dtype=dtype))


def with_values(xp, array, where, value):
    """``array`` with ``value`` at ``where``, as a new array."""
    if xp is jnp:
        return array.at[where].set(value)
    array = array.copy()
    array[where] = value
    return array


def traced_or_nonzero(x) -> bool:
    """Whether a declared strength takes part in a model: a traced zero does, since its derivative is asked for."""
    return is_tracer(x) or bool(x != 0)




class _Region:
    """A ``declaration_setup()`` in progress.

    ``anchor`` is a tracer of the outer trace, made before the region was
    entered, when JAX's switch is missing (the fallback), else None.
    """

    __slots__ = ("anchor",)

    def __init__(self, anchor):
        self.anchor = anchor


_REGION = contextvars.ContextVar("rfx_declaration_setup", default=None)


@functools.lru_cache(maxsize=None)
def compile_time_switch():
    """JAX's switch behind ``jax.ensure_compile_time_eval``, or ``None``.

    On JAX 0.10.2, the only version rfx runs in required CI, the region is the
    configuration state ``eager_constant_folding`` set to True, and setting
    it back to False inside the region records operations again. That state
    is private API, so it is trusted by behaviour, not by version number,
    probed once: inside a ``jax.make_jaxpr`` trace a constant must be
    concrete in the region, with the state on, and a tracer once the state
    is turned off. A JAX that fails the probe in any way (the declared
    0.4.20 floor implements the region differently) gets ``None``, and
    :func:`recorded_scan` uses its fallback. Every plain ``run()`` reaches
    this probe, so probe failures warn and return None; timeout signals still escape.
    """
    try:
        from jax._src import config as _config
        switch = _config.eager_constant_folding
    except (ImportError, AttributeError):
        return None
    seen = []

    def probe():
        with jax.ensure_compile_time_eval():
            folded = not is_tracer(jnp.zeros(())) and bool(switch.value)
            with switch(False):
                staged = is_tracer(jnp.zeros(()))
        seen.append(folded and staged)
        return jnp.zeros(())

    try:
        jax.make_jaxpr(probe)()
    except (TimeoutError,): raise
    except Exception as exc:  # noqa: BLE001
        warnings.warn(f"compile_time_switch probe failed: {type(exc).__name__}: {exc}",
                      RuntimeWarning, stacklevel=2)
        return None
    return switch if seen == [True] else None


def _eager_trace_state(get_opaque_trace_state):
    """The trace state of a thread no transformation has entered (state is per thread)."""
    state = []
    thread = threading.Thread(target=lambda: state.append(get_opaque_trace_state()))
    thread.start()
    thread.join()
    return state[0]


def _under_external_jax_transform() -> bool:
    """Compare the caller's trace state with an untransformed thread's (jax 0.10 and 0.11)."""
    try:
        from jax.extend.core import get_opaque_trace_state
    except ImportError:
        try:
            from jax.core import get_opaque_trace_state
        except ImportError:
            from jax.core import trace_state_clean
            return not trace_state_clean()
    return get_opaque_trace_state() != _eager_trace_state(get_opaque_trace_state)


def is_plain_call() -> bool:
    """Whether no JAX transformation surrounds this call, one that :func:`declaration_setup` hides included."""
    return _REGION.get() is None and not _under_external_jax_transform()


def may_be_forward_mode() -> bool:
    """Whether ``jax.jvp`` surrounds this call, or the JAX in use does not say what does."""
    try:
        from jax.extend.core import get_opaque_trace_state
        trace = get_opaque_trace_state()._trace_ref()
    except (ImportError, AttributeError):
        return True
    while trace is not None:
        if type(trace).__name__ == "JVPTrace":
            return True
        trace = getattr(trace, "parent_trace", None)
    return False


@contextlib.contextmanager
def declaration_setup():
    """Evaluate what reads only the declaration now; the outer trace records the rest.

    Entered only while an outer trace stages constants. Operations that read
    a traced input are still recorded; everything built from the model
    alone (grid, realized PEC edge masks, port cells, NTFF frequencies) is
    computed at trace time and becomes a constant of the caller's program.
    The time stepping inside must go through :func:`recorded_scan`.
    """
    anchor = None
    if compile_time_switch() is None:
        anchor = jnp.ones((), jnp.float32)
    token = _REGION.set(_Region(anchor))
    try:
        with jax.ensure_compile_time_eval():
            yield
    finally:
        _REGION.reset(token)


def _is_cell_array(x, grid_shape) -> bool:
    """A concrete array with as many axes longer than one as the grid has.

    That is what scales with the grid: per-cell materials, masks and
    coefficients (``(nx, ny, nz)``, ``(n_poles, nx, ny, nz)``; ``(nx, ny, 1)``
    in 2-D mode) and box-shaped design coefficients. CPML profiles
    (``(layers,)`` or ``(layers, 1, 1)``), spacing vectors and port planes
    have fewer, and are not lifted.
    """
    import numpy as np
    if is_tracer(x) or not isinstance(x, (jax.Array, np.ndarray)):
        return False
    grid_axes = sum(1 for n in grid_shape if n > 1)
    return sum(1 for n in x.shape if n > 1) >= max(grid_axes, 2)


def _all_equal(x) -> bool:
    import numpy as np
    if isinstance(x, np.ndarray):
        return bool(np.all(x == x.reshape(-1)[0]))
    import jax.numpy as jnp
    return bool(jnp.all(x == x.reshape(-1)[0]))


def _one_bit_pattern(x):
    """The single element of an all-equal strong-typed ``jax.Array``, else None.

    ``==`` is not enough to rebuild an array from one element: +0.0 equals
    -0.0. So the signs must agree as well (NaN never compares equal, so an
    array holding one is not all-equal to begin with). A NumPy leaf and a
    weak-typed array are left as they are: the first stays a host constant
    its consumers may read while tracing, the second would come back
    strong-typed.
    """
    import numpy as np
    import jax.numpy as jnp
    if not isinstance(x, jax.Array) or getattr(x, "weak_type", False):
        return None
    first = x.reshape(-1)[0]
    if jnp.issubdtype(x.dtype, jnp.inexact):
        parts = (jnp.real, jnp.imag) if jnp.iscomplexobj(x) else (lambda v: v,)
        if not all(bool(jnp.all(jnp.signbit(p(x)) == jnp.signbit(p(first))))
                   for p in parts):
            return None
    return np.asarray(first)[()]


def _const(value):
    return lambda a: value


def split_loop_invariants(tree, grid_shape, *, array_operands=()):
    """Split the per-cell arrays out of a time-step closure's context.

    A concrete array that a jitted function closes over is compiled into the
    program as a literal. For a whole-grid array that literal is the size of
    the grid, and XLA holds copies of it while it compiles: on a large
    non-uniform board (~1e8 cells) the first chunk's compile took +27.8 GiB
    of host memory and 67.6 s with the materials, masks and coefficients
    closed over, against +0.16 GiB and 5.1 s with them as arguments (the
    same outputs, bit for bit).

    Returns ``(arrays, rebuild)``. ``arrays`` is the list of per-cell arrays in
    ``tree`` (see :func:`_is_cell_array`; ``grid_shape`` is the grid's
    ``(nx, ny, nz)``) whose elements are not all equal;
    pass it to the jitted function as an argument and call ``rebuild(arrays)``
    inside it to get ``tree`` back with those leaves replaced. Everything
    else stays as it was, including:

    * an all-equal per-cell array (a vacuum ``eps_r``, an all-false mask):
      it is lowered as one scalar broadcast, so it costs the compile
      nothing, and as a constant the compiler keeps simplifying arithmetic
      on it. As an argument it does not, which moved uniform-permittivity
      results by up to 7 float32 ULP. It stays a constant, but not
      a closed-over array: when it is a ``jax.Array`` with one bit pattern
      everywhere, ``rebuild`` forms it as ``jnp.full(shape, value)`` inside
      the traced function (see :func:`_one_bit_pattern`), so the function
      holds no grid-sized object.
    * CPML profiles and other small arrays, for the same reason (as
      arguments they moved results by float32 rounding).
    * Python scalars and tuples (slice bounds, flags), which must stay static.

    ``tree`` may nest dicts, tuples, lists, NamedTuples and dataclasses.
    ``array_operands`` names leaves by identity that always remain explicit
    operands. Their values, including the signs of zeros, are never inspected.
    """
    import dataclasses

    arrays: list = []

    def split(value):
        if any(value is operand for operand in array_operands):
            k = len(arrays)
            arrays.append(value)
            return lambda a: a[k]
        if _is_cell_array(value, grid_shape):
            if not _all_equal(value):
                k = len(arrays)
                arrays.append(value)
                return lambda a: a[k]
            one = _one_bit_pattern(value)
            if one is not None:
                import jax.numpy as jnp
                shape = tuple(value.shape)
                return lambda a: jnp.full(shape, one)
        if isinstance(value, dict):
            parts = {key: split(v) for key, v in value.items()}
            if not any(parts.values()):
                return None
            keep = {key: (p or _const(value[key])) for key, p in parts.items()}
            return lambda a: {key: p(a) for key, p in keep.items()}
        if isinstance(value, (tuple, list)):
            parts = [split(v) for v in value]
            if not any(parts):
                return None
            keep = [p or _const(v) for p, v in zip(parts, value)]
            cls = type(value)
            if hasattr(value, "_fields"):
                return lambda a: cls(*(p(a) for p in keep))
            return lambda a: cls(p(a) for p in keep)
        if dataclasses.is_dataclass(value) and not isinstance(value, type):
            names = [f.name for f in dataclasses.fields(value) if f.init]
            parts = {n: split(getattr(value, n)) for n in names}
            if not any(parts.values()):
                return None
            keep = {n: (p or _const(getattr(value, n))) for n, p in parts.items()}
            cls = type(value)
            return lambda a: cls(**{n: p(a) for n, p in keep.items()})
        return None

    rebuild = split(tree)
    if rebuild is None:
        return arrays, lambda a: tree
    return arrays, rebuild


def _is_complex(*arrays):
    return any(jnp.iscomplexobj(a) for a in arrays)


def _block_solve(a, b):
    """Solve complex matrix RHSs (or an unbatched vector) in the real dtype."""
    if not _is_complex(a, b):
        return jnp.linalg.solve(a, b)
    dtype = jnp.asarray(a).dtype if jnp.iscomplexobj(a) else jnp.result_type(a, b)
    a, b = jnp.asarray(a, dtype=dtype), jnp.asarray(b, dtype=dtype)
    vector = b.ndim == 1
    if vector:
        b = b[:, None]
    n = a.shape[-1]
    ar, ai = jnp.real(a), jnp.imag(a)
    matrix = jnp.concatenate([
        jnp.concatenate([ar, -ai], axis=-1),
        jnp.concatenate([ai, ar], axis=-1),
    ], axis=-2)
    rhs = jnp.concatenate([jnp.real(b), jnp.imag(b)], axis=-2)
    y = jnp.linalg.solve(matrix, rhs)
    x = (y[..., :n, :] + 1j * y[..., n:, :]).astype(dtype)
    return x[..., 0] if vector else x


def complex_solve(a, b):
    """Use the native solve except for complex operands on mps at trace time."""
    if backend_class().name == "mps" and _is_complex(a, b):
        return _block_solve(a, b)
    return jnp.linalg.solve(a, b)


def complex_inv(a):
    """Use a real block solve for a complex inverse on mps."""
    if backend_class().name == "mps" and _is_complex(a):
        return _block_solve(a, jnp.eye(a.shape[-1], dtype=a.dtype))
    return jnp.linalg.inv(a)


def _batched_solves_can_deadlock():
    """Before jaxlib 0.11.1 a CPU call for several matrices hands them to the threads that run it, and waits."""
    return backend_class().name == "cpu" and _version_key(jaxlib.__version__) < _version_key("0.11.1")


def one_matrix_per_call(solve):
    """``solve`` for one matrix, which ``jax.vmap`` then runs one after another where a batch could deadlock.

    Such calls that hold every thread of the pool wait forever for a free one. A call for one
    matrix hands nothing over. JAX cannot transpose the result, so a reverse derivative with respect
    to the inputs needs its own rule, as in :func:`complex_solve_triangular`.
    """
    return jax.custom_batching.sequential_vmap(solve) if _batched_solves_can_deadlock() else solve


def complex_solve_triangular(r, b, *, lower):
    """The real block form is general, even when the complex input is triangular."""
    if backend_class().name == "mps" and _is_complex(r, b):
        return _block_solve(jnp.tril(r) if lower else jnp.triu(r), b)
    if r.ndim != 2 or not _batched_solves_can_deadlock():
        return jax.scipy.linalg.solve_triangular(r, b, lower=lower)

    def solve(matrix, rhs, lower):
        return one_matrix_per_call(functools.partial(jax.scipy.linalg.solve_triangular, lower=lower))(matrix, rhs)

    triangle = jnp.tril(r) if lower else jnp.triu(r)
    return jax.lax.custom_linear_solve(
        lambda x: jnp.matmul(triangle, x, precision=HIGHEST), b,
        lambda _, rhs: solve(r, rhs, lower), lambda _, rhs: solve(r.T, rhs, not lower))


_LAZY_EXPORTS = {
    "recorded_scan": "rfx.stepping.scan",
    "_scan_with_opaque_operands": "rfx.stepping.scan",
    "_opaque": "rfx.stepping.scan",
    "_optimization_barrier": "rfx.stepping.scan",
}


def __getattr__(name):
    from rfx._moved_names import resolve_moved
    return resolve_moved(__name__, _LAZY_EXPORTS, name)


def own_profile(widths):
    """The model's own copy of declared cell widths, so that a caller may reuse the array for the next model."""
    return widths.copy() if isinstance(widths, (np.ndarray, list)) else widths
