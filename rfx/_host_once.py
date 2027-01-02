"""One host computation for a program on several devices, with no device waiting in an exchange.

JAX runs a host callback of a compiled program on its first device and sends
the result to the others by a collective step. Two things end the process
there. The CPU backend ends it when a device waits in such a step for 60 s.
And ``jax.pure_callback`` first copies its arguments, which needs a worker
thread: with no more threads than devices, the waiting devices can hold them
all, and the copy never ends.

:func:`host_once` therefore calls the host from every device, with the arrays
as they are. One call computes, the others wait for it in Python, and each
device takes the result from the host itself.
"""
import itertools
import threading

import jax
import jax.numpy as jnp
from jax.extend.core import Primitive
from jax.interpreters import ad, batching, mlir
import numpy as np


class _Round:
    """One computation, which every device asks for."""

    def __init__(self, devices):
        self.arrivals = devices
        self.done = threading.Event()
        self.result = None
        self.error = None


class _Shared:
    """The host function of one traced call and the rounds of its runs.

    One traced call can run many times, at once too: a loop, or a compiled
    function applied to several records. The first device draws a number from
    the same inputs, and the number names the round. Both calls are pure, so
    XLA may join or move them as it does any callback. An equal number always
    means equal inputs. The finished rounds used last stay for a while, in
    case XLA moves only the drawing out of a loop, which it was not seen to do.
    """

    KEPT = 16

    def __init__(self, host):
        self.host = host
        self.lock = threading.Lock()
        self.numbers = itertools.count(1)
        self.rounds = {}

    def draw(self, devices, *_):
        return (np.int32(next(self.numbers) % 2**31),)

    def arrive(self, devices, number, *inputs):
        number = int(number)
        with self.lock:
            first = number not in self.rounds
            mine = self.rounds[number] = self.rounds.pop(number, None) or _Round(devices)
        if first:
            self._compute(mine, inputs)
        mine.done.wait()
        with self.lock:
            mine.arrivals -= 1
            finished = [key for key, one in self.rounds.items() if one.arrivals <= 0]
            for key in finished[:-self.KEPT]:
                del self.rounds[key]
            if mine.error is not None and mine.arrivals <= 0:
                self.rounds.pop(number, None)
        if mine.error is not None:
            raise mine.error
        return mine.result

    def _compute(self, mine, inputs):
        from rfx.backend import host_cpu_device
        try:
            with jax.default_device(host_cpu_device()):
                mine.result = tuple(np.array(part) for part in jax.tree.leaves(self.host(*inputs)))
        except BaseException as error:
            mine.error = error
        finally:
            mine.done.set()


_on_several = Primitive("pure_callback_on_several_devices")
_on_several.multiple_results = True


@_on_several.def_impl
def _impl(*inputs, **how):
    return jax.jit(lambda *values: _on_several.bind(*values, **how))(*inputs)


@_on_several.def_abstract_eval
def _shape(*inputs, shapes, **how):
    return [jax.core.ShapedArray(shape, dtype) for shape, dtype in shapes]


def _place(axis, results, everywhere):
    """The annotation that runs the call on every device, or on the first, for the partitioner in use."""
    from jax._src import callback
    if not everywhere:
        return callback._callback_op_sharding(axis, None, results)
    if jax.config.jax_use_shardy_partitioner:
        return callback._get_sdy_array_list_for_callbacks(results)
    from jax._src.lib import xla_client
    sharding = xla_client.OpSharding()
    sharding.type = xla_client.OpSharding.Type.REPLICATED
    return sharding


def _lowering(ctx, *inputs, call, alone, shapes, everywhere=False, by_hand=False):
    """``call`` on the host in a program partitioned over several devices, else ``alone``.

    ``call`` gets the number of devices and the inputs as NumPy arrays; no
    argument is copied by JAX on the way. ``by_hand`` covers a program split
    by hand too, where each device calls for itself.
    """
    axis = ctx.module_context.axis_context
    devices = axis.num_devices if isinstance(axis, mlir.ShardingContext) else 1
    if by_hand and isinstance(axis, mlir.SPMDAxisContext):
        devices = axis.mesh.size
    if devices == 1:
        return mlir.lower_fun(alone)(ctx, *inputs)
    results, _, _ = mlir.emit_python_callback(
        ctx, lambda *values: call(devices, *values), None, list(inputs), ctx.avals_in,
        ctx.avals_out, has_side_effect=False, returns_token=False,
        sharding=_place(axis, ctx.avals_out, everywhere))
    return results


def _batching(inputs, dims, **how):
    """One call after the other; an input without a batch stays one array."""
    def member(mapped):
        mapped = iter(mapped)
        return _on_several.bind(*(v if d is None else next(mapped) for v, d in zip(inputs, dims)), **how)

    results = jax.lax.map(member, [jnp.moveaxis(v, d, 0) for v, d in zip(inputs, dims) if d is not None])
    return results, [0] * len(results)


def _refuse_derivative(primals, tangents, **how):
    raise ValueError("A host computation has no derivative of its own. Use jax.custom_jvp around it.")


mlir.register_lowering(_on_several, _lowering, cacheable=False)
batching.primitive_batchers[_on_several] = _batching
ad.primitive_jvps[_on_several] = _refuse_derivative

_INTEGER = (((), np.dtype(np.int32)),)


def _integer(call, *inputs, **how):
    """An integer from the host on several devices, 0 on one."""
    return _on_several.bind(*inputs, call=call, alone=lambda *_: [jnp.int32(0)], shapes=_INTEGER, **how)[0]


def host_integer(host, *inputs):
    """``jax.pure_callback`` to a short ``host`` that returns an integer.

    On several devices ``host`` gets NumPy arrays that nothing has copied, on
    one device the arrays of the callback.
    """
    from rfx.backend import host_cpu_device

    def call(_, *values):
        with jax.default_device(host_cpu_device()):
            return (np.int32(host(*values)),)

    def alone(*values):
        return [jax.pure_callback(host, jax.ShapeDtypeStruct((), jnp.int32), *values, vmap_method="sequential")]

    return _on_several.bind(*map(jnp.asarray, inputs), call=call, alone=alone, shapes=_INTEGER, by_hand=True)[0]


def host_once(host, shapes, *inputs, **keywords):
    """``jax.pure_callback`` for a computation that can take long on several devices.

    Each device sends ``inputs`` to the host, so a whole-volume array does
    not belong here. ``keywords`` are those of the callback, which one device
    calls as it is. Like a callback, it has no derivative.
    """
    leaves, tree = jax.tree.flatten(inputs)
    if not any(isinstance(v, jax.core.Tracer) or isinstance(v, jax.Array) and len(v.devices()) > 1 for v in leaves):
        return jax.pure_callback(host, shapes, *inputs, **keywords)
    leaves = [jnp.asarray(value) for value in leaves]
    wanted, form = jax.tree.flatten(shapes)

    def alone(number, *values):
        return jax.tree.leaves(jax.pure_callback(host, shapes, *jax.tree.unflatten(tree, values), **keywords))

    shared = _Shared(lambda *values: host(*jax.tree.unflatten(tree, values)))
    number = _integer(shared.draw, *leaves)
    if not isinstance(number, jax.core.Tracer):
        number = jnp.asarray(np.asarray(number))
    results = _on_several.bind(number, *leaves, call=shared.arrive, alone=alone, everywhere=True,
                               shapes=tuple((tuple(w.shape), np.dtype(w.dtype)) for w in wanted))
    return jax.tree.unflatten(form, results)
