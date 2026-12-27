"""Execution-local admission and alias-preserving host material ownership."""
from contextlib import contextmanager
from contextvars import ContextVar, copy_context
from copy import copy
from dataclasses import fields, is_dataclass
from functools import reduce, wraps
from inspect import signature
from typing import Any, Callable, TypeVar, cast

import jax
import numpy as np

from rfx.backend import host_cpu_device

_RestoreStack = list[tuple[Any, str, Any, Any]]
_Setup = TypeVar('_Setup', bound=Callable[..., Any])

_DECISION = ContextVar('rfx_host_assembly', default=None)
_RESTORE: ContextVar[_RestoreStack | None] = ContextVar('rfx_host_assembly_restore', default=None)
PRODUCT_FIELDS = ('materials', 'pec_cells', 'pec_edges', 'assembly', 'sheets',
                  'wires', 'sheet_impedance', 'geometry_masks')
EXCLUDED = {'grid', 'kernel_context', 'realization_table', '_realization_tables',
            '_realization_record'}


def assembly_device():
    """Return the admitted host device or None for the current context."""
    return _DECISION.get()


@contextmanager
def stepping_scope():
    """Hide host assembly admission during stepping and restore it on every exit.

    Enter only after assembly and measurement setup have consumed the decision,
    before tracing or executing time steps, including scan and shard_map.
    """
    token = _DECISION.set(None)
    try:
        yield
    finally:
        _DECISION.reset(token)


def coefficient_device():
    """Select the configured Device or first local Device, refusing platform strings."""
    device = jax.config.jax_default_device
    if isinstance(device, str):
        raise ValueError(
            "coefficient_device() requires a Device or None for jax_default_device; "
            f"got platform string {device!r}.")
    return device or jax.local_devices()[0]


@contextmanager
def execution_context():
    """Isolate execution state and restore only declarations still substituted."""
    context = copy_context()
    restore: _RestoreStack = []
    context.run(_RESTORE.set, restore)
    try:
        yield context
    finally:
        for sim, name, original, temporary in reversed(restore):
            if getattr(sim, name, None) is temporary:
                setattr(sim, name, original)


def entry_scope(function):
    """Restore the caller's assembly decision on every execution exit."""
    @wraps(function)
    def invoke(*args, **kwargs):
        with execution_context() as context:
            return context.run(function, *args, **kwargs)
    return invoke


def walk(value, array, memo=None):
    """Rebuild changed containers and registered pytrees, preserving their types."""
    if memo is None:
        memo = {}
    key = id(value)
    if key in memo:
        return memo[key]
    result = value
    memo[key] = value
    if isinstance(value, (jax.Array, jax.core.Tracer, np.ndarray)):
        result = array(value)
    elif is_dataclass(value) and not isinstance(value, type):
        changes = {}
        for field in fields(value):
            if field.name not in EXCLUDED and not field.name.startswith('_prepared_'):
                original = getattr(value, field.name)
                child = walk(original, array, memo)
                if child is not original:
                    changes[field.name] = child
        if changes:
            result = copy(value)
            for name, child in changes.items():
                object.__setattr__(result, name, child)
    elif (type(value) not in (tuple, list, dict)
          and not (isinstance(value, tuple) and hasattr(value, '_fields'))
          and (len((flat := jax.tree.flatten(value))[0]) != 1 or flat[0][0] is not value)):
        leaves, tree = flat
        children = [walk(leaf, array, memo) for leaf in leaves]
        if any(child is not leaf for child, leaf in zip(children, leaves)):
            result = tree.unflatten(children)
    elif isinstance(value, (tuple, list)):
        children = [walk(v, array, memo) for v in value]
        if any(child is not original for child, original in zip(children, value)):
            if isinstance(value, list):
                result = copy(value)
                list.__setitem__(result, slice(None), children)
            else:
                result = cast(Any, value)._replace(**dict(zip(value._fields, children))) if hasattr(value, '_fields') else type(value)(children)
    elif isinstance(value, dict):
        mapped = {k: walk(v, array, memo) for k, v in value.items()}
        if any(mapped[k] is not v for k, v in value.items()):
            result = copy(value)
            for name, child in mapped.items():
                dict.__setitem__(result, name, child)
    memo[key] = result
    return result


def material_host_device(devices, *inputs):
    """Share concreteness and backend admission without the graded warning policy."""
    from rfx.stepping.slab_setup import _custom_rules_evaluate_concretely
    leaves: list[Any] = []

    def collect(a):
        """Record each array and return the same object without substitution."""
        leaves.append(a)
        return a

    try:
        walk(inputs, collect)
    except (TypeError, ValueError):
        return None, 'unsupported container'
    if (any(d.process_index != jax.process_index() for d in devices)
            or any(isinstance(a, jax.Array) and not isinstance(a, jax.core.Tracer)
                   and not a.is_fully_addressable for a in leaves)):
        return None, 'multi-process'
    if any(isinstance(a, jax.core.Tracer) for a in leaves):
        return None, 'traced inputs'
    if not _custom_rules_evaluate_concretely():
        return None, 'batching transform'
    try:
        return host_cpu_device(), None
    except RuntimeError:
        return None, 'no CPU backend'


def admit(sim, devices, *, enabled=True, overrides=()):
    """Admit host operands and temporarily substitute only moved declarations."""
    from rfx.api._dispatch import _staged_by_an_outer_trace
    from rfx.core.jax_utils import _REGION
    from rfx.stepping.slab import forward_sharding, place
    _DECISION.set(None)
    devices = tuple(() if devices is None else devices)
    if (not enabled or len(devices) < 2 or sim._precision != 'float32'
            or isinstance(jax.config.jax_default_device, str)
            or _REGION.get() is not None
            or _staged_by_an_outer_trace()):
        return sim, overrides
    if any((sharding := forward_sharding(a)) is not None and tuple(sharding.spec)[:1] == ('x',) for a in overrides if a is not None):
        return sim, overrides
    host, reason = material_host_device(devices, vars(sim), overrides)
    if reason is not None:
        return sim, overrides
    try:
        grid = sim._build_nonuniform_grid() if sim._uses_nonuniform_mesh else sim._build_grid()
        minimum = int(grid.nx) * int(grid.ny) * int(grid.nz)
    except (ValueError, RuntimeError):
        return sim, overrides

    def move(a, override=False):
        if (isinstance(a, jax.Array)
                and (override or a.committed and a.size >= minimum)
                and a.sharding.device_set != {host}):
            if not a.is_fully_addressable or len(a.sharding.device_set) != 1:
                raise ValueError('whole-grid host placement is unavailable')
            return place(a, host)
        return a

    try:
        declaration = walk(vars(sim), move)
        moved = walk(overrides, lambda a: move(a, True))
    except (ValueError, RuntimeError):
        return sim, overrides
    changes = [(name, value) for name, value in declaration.items()
               if value is not vars(sim)[name]]
    restore = _RESTORE.get()
    if changes and restore is None:
        return sim, overrides
    for name, value in changes:
        cast(_RestoreStack, restore).append((sim, name, vars(sim)[name], value))
        setattr(sim, name, value)
    _DECISION.set(host)
    return sim, moved


@contextmanager
def solve_placement():
    """Confine the host default-device scope to the conductor solve."""
    host = _DECISION.get()
    if host is None:
        yield None
    else:
        with jax.default_device(host):
            yield host


def commit_product(root, host):
    """Commit whole-grid fields in place, preserving aliases and the table's root."""
    from rfx.stepping.slab import place
    if host is None:
        return root
    minimum = int(root.grid.nx) * int(root.grid.ny) * int(root.grid.nz)
    memo = {id(root): root}

    def commit(a):
        return place(a, host) if isinstance(a, jax.Array) and a.size >= minimum else a

    for name in PRODUCT_FIELDS:
        object.__setattr__(root, name, walk(getattr(root, name), commit, memo))
    return root


def single_committed_device(*inputs):
    """Resolve one concrete committed device, refusing distributed ownership."""
    committed = set()
    usable = True

    def collect(a):
        nonlocal usable
        if isinstance(a, jax.Array) and not isinstance(a, jax.core.Tracer) and a.committed:
            if not a.is_fully_addressable or len(a.sharding.device_set) != 1:
                usable = False
            else:
                committed.update(a.sharding.device_set)
        return a

    try:
        walk(inputs, collect)
    except (TypeError, ValueError):
        return None
    return next(iter(committed)) if usable and len(committed) == 1 else None


def commit_to_device(value, target):
    """Commit concrete single-device array leaves while passing tracers through."""
    if target is None:
        return value
    from rfx.stepping.slab import place

    def commit(a):
        if (isinstance(a, jax.Array) and not isinstance(a, jax.core.Tracer)
                and a.is_fully_addressable and len(a.sharding.device_set) == 1
                and not (a.committed and a.sharding.device_set == {target})):
            return place(a, target)
        return a

    return walk(value, commit)


def commit_like(value, *sources):
    """Commit value to the single committed device carried by sources."""
    return commit_to_device(value, single_committed_device(*sources))


@contextmanager
def target_device_scope(*inputs):
    """Run step setup under the single committed target device when host assembly is inactive."""
    target = None if assembly_device() is not None else single_committed_device(*inputs)
    if target is None:
        yield None
    else:
        with jax.default_device(target):
            yield target


def on_target_device(*names, commit=()) -> Callable[[_Setup], _Setup]:
    """Run a setup function on the one committed device its named arguments carry.

    The arguments in ``commit`` move there before the call. The product moves after it:
    whole, or through its own ``with_arrays_moved(move)`` when only some of its fields do.
    A name may reach into an argument, as in ``'ctx.materials'``.
    Without such a device, or during host assembly, the call is unchanged.
    """
    def wrap(function: _Setup) -> _Setup:
        parameters = signature(function)

        @wraps(function)
        def setup(*args, **kwargs):
            call = parameters.bind(*args, **kwargs)
            operands = [reduce(getattr, path, call.arguments.get(name))
                        for name, *path in (dotted.split('.') for dotted in names)]
            with target_device_scope(*operands) as target:
                if target is None:
                    return function(*args, **kwargs)

                def move(value):
                    return commit_to_device(value, target)

                call.arguments.update({name: move(call.arguments[name]) for name in commit})
                product = function(*call.args, **call.kwargs)
                partial_move = getattr(product, 'with_arrays_moved', None)
                return partial_move(move) if partial_move else move(product)
        return cast(_Setup, setup)
    return wrap


def commit_scan_rows(rows, carry):
    """Commit scan rows to the carry device outside host assembly."""
    return commit_like(rows, carry if assembly_device() is None else ())
