"""Raise a failed host check on every device before the first distributed update."""
from contextlib import contextmanager
from contextvars import ContextVar

import jax
import jax.numpy as jnp
import numpy as np
from jax.sharding import NamedSharding, PartitionSpec as P

from rfx._traced_check import _callback_transport, _host_with_concrete_leaves, host_flag

_pending: "ContextVar[_Pending | None]" = ContextVar("distributed_checks", default=None)


class _Pending:
    """Flags of the checks staged by one distributed call, and their failures."""

    def __init__(self):
        self.trace = jax.core.get_opaque_trace_state()
        self.flags = []
        self.failures = {}
        self.open = True


@contextmanager
def device_checks(distributed):
    """Share one set of checks across setup, port and probe resolution."""
    token = _pending.set(_Pending() if distributed else None)
    try:
        yield
    finally:
        _pending.reset(token)


def collecting():
    """Whether a check staged here is raised on every device before stepping.

    A flag made inside a nested transform cannot leave it, so a check there
    is not collected.
    """
    pending = _pending.get()
    return (pending is not None and pending.open
            and pending.trace == jax.core.get_opaque_trace_state())


def ask(question, *operands):
    """A traced Boolean answered on the host from traced operands."""
    leaves, tree = jax.tree.flatten(jax.tree.map(jax.lax.stop_gradient, operands))
    host, staged = _host_with_concrete_leaves(question, leaves, tree)
    host, staged = _callback_transport(host, tuple(staged))
    return host_flag(lambda *values: np.int32(bool(host(*values))), *staged) != 0


def collect(check, operands, when=None):
    """Run a check at its place in the program and keep its result as a flag.

    ``when`` limits the callback, and the transfer of its operands to the
    host, to runs in which the check can fail.
    """
    pending = _pending.get()
    if pending is None or not collecting():
        return False
    operands = jax.tree.map(jax.lax.stop_gradient, operands)
    leaves, tree = jax.tree.flatten(operands)
    if not any(isinstance(v, jax.core.Tracer) for v in leaves):
        check(*jax.device_get(operands))
        return True
    from rfx.model.pole_stability import _eager_batch_members
    members = _eager_batch_members(leaves)
    if members is not None:
        for member in members:
            check(*jax.device_get(jax.tree.unflatten(tree, member)))
        return True
    index = len(pending.flags)
    failures = pending.failures

    def record(*values):
        try:
            check(*values)
        except Exception as exc:
            failures[index] = exc
            return np.int32(1)
        return np.int32(0)

    def call():
        return host_flag(record, *operands)

    pending.flags.append(call() if when is None else jax.lax.cond(
        jax.lax.stop_gradient(when), call, lambda: jnp.int32(0)))
    return True


def checked_carry(carry, mesh):
    """Start with zero E only after all collected checks pass.

    Every device raises the first failure and adds the result to its own share
    of E. A refusal raised on one device alone would leave the others waiting
    at the first exchange until the process is ended.
    """
    pending = _pending.get()
    if pending is None:
        return carry
    pending.open = False
    if not pending.flags:
        return carry
    from rfx.stepping.slab import place
    failures = pending.failures

    def refuse(flags):
        if not np.any(flags):
            return np.int32(0)
        failed = [failures[int(i)] for i in np.flatnonzero(flags)]
        join = getattr(failed[0], 'join', None)
        raise join(failed) if join else failed[0]

    def admit(ex, flags):
        token = jax.lax.cond(jnp.any(flags != 0), lambda: host_flag(refuse, flags), lambda: jnp.int32(0))
        return ex + token.astype(ex.dtype)

    flags = place(jnp.stack(pending.flags), NamedSharding(mesh, P()))
    state = carry['fdtd']
    ex = jax.shard_map(admit, mesh=mesh, in_specs=(P('x'), P()), out_specs=P('x'))(state.ex, flags)
    return dict(carry, fdtd=state._replace(ex=ex))
