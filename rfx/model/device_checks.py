"""Raise a failed host check on every device before the first distributed update."""
from contextlib import contextmanager
from contextvars import ContextVar
import itertools

import jax
import jax.numpy as jnp
import numpy as np
from jax.extend.core import get_opaque_trace_state
from jax.sharding import NamedSharding, PartitionSpec as P

from rfx._traced_check import _callback_transport, _host_with_concrete_leaves, host_flag

_pending: "ContextVar[_Pending | None]" = ContextVar("distributed_checks", default=None)


class _Pending:
    """Results of the checks staged for the next solve; failures are kept by ticket.

    A check returns 0, or the ticket of its failure. A batch runs one check per
    member, so a failure cannot be kept by the place of its check.
    """

    def __init__(self, outer=None):
        self.trace = get_opaque_trace_state()
        self.flags = []
        self.failures = {} if outer is None else outer.failures
        self.tickets = itertools.count(1) if outer is None else outer.tickets
        self.passed = []
        self.mesh = None

    def refuse(self, flags):
        """Raise the staged failures of one solve as one refusal."""
        failed = [self.failures[int(ticket)] for ticket in np.ravel(flags) if ticket]
        if failed:
            join = getattr(failed[0], 'join', None)
            raise join(failed) if join else failed[0]
        return np.int32(0)

    def take(self):
        """The results staged since the last solve, as one array."""
        flags, self.flags = self.flags, []
        return jnp.concatenate([jnp.ravel(f) for f in flags]) if flags else None


    def raise_on(self, flags, mesh):
        """0 on every device of ``mesh``, each of which raises the failures itself.

        A program can hold several solves, and nothing orders the refusal of one
        against an exchange of another. A device that raised there would leave its
        partner waiting until the process is ended. XLA runs the exchanges of a
        program one at a time, in one order on all devices, and counts a loop that
        holds an exchange as one. So the refusal runs in such a loop: every device
        passes the exchange, then raises. The flags are the state of the loop and
        its end is the answer of the host, or XLA would move both out of it.
        """
        from rfx.stepping.slab import place
        ring = [(i, (i + 1) % mesh.size) for i in range(mesh.size)]

        def refuse(state):
            flags, _ = state
            passed = host_flag(lambda own, _: self.refuse(own), flags, jax.lax.ppermute(flags, 'x', ring))
            return flags * passed, passed

        def local(flags):
            return jax.lax.while_loop(lambda state: jnp.any(state[0] != 0), refuse, (flags, jnp.int32(0)))[1][None]

        return jax.shard_map(local, mesh=mesh, in_specs=P(), out_specs=P('x'))(place(flags, NamedSharding(mesh, P())))

    def attach(self, result):
        """Multiply every traced number of the result by the 1 its checks return.

        JAX removes a check nothing reads. The derivative of a linear record
        with respect to a source never reads the fields the check is added to,
        but every value and derivative passes through the returned records.
        """
        flags = self.take()
        if flags is not None:
            self.passed.append(host_flag(self.refuse, flags) if self.mesh is None else self.raise_on(flags, self.mesh))
        if not self.passed:
            return result
        token = jnp.max(jnp.stack([jnp.max(t) for t in self.passed]))

        def tie(value):
            if not isinstance(value, jax.core.Tracer) or not jnp.issubdtype(value.dtype, jnp.inexact):
                return value
            one = (1 + token).astype(jnp.finfo(value.dtype).dtype)
            if jnp.iscomplexobj(value):
                return jax.lax.complex(value.real * one, value.imag * one)
            return value * one

        return jax.tree.map(tie, result)


@contextmanager
def device_checks(distributed):
    """Share one set of checks across setup, port and probe resolution of every solve.

    Yields the function that ties the result of the call to its checks.
    """
    pending = _Pending() if distributed else None
    token = _pending.set(pending)
    try:
        yield (lambda result: result) if pending is None else pending.attach
    finally:
        _pending.reset(token)


def collecting():
    """Whether a check staged here is raised on every device before stepping.

    A flag made inside a nested transform cannot leave it, so a check there
    is not collected.
    """
    pending = _pending.get()
    return pending is not None and pending.trace == get_opaque_trace_state()


def ask(question, *operands):
    """A traced Boolean answered on the host from traced operands."""
    leaves, tree = jax.tree.flatten(jax.tree.map(jax.lax.stop_gradient, operands))
    host, staged = _host_with_concrete_leaves(question, leaves, tree)
    host, staged = _callback_transport(host, tuple(staged))
    return host_flag(lambda *values: np.int32(bool(host(*values))), *staged) != 0


def collect(check, operands, when=None):
    """Run a check at its place in the program and keep its result.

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

    def record(*values):
        try:
            check(*values)
        except Exception as exc:
            ticket = next(pending.tickets)
            pending.failures[ticket] = exc.with_traceback(None)
            return np.int32(ticket)
        return np.int32(0)

    def call():
        return host_flag(record, *operands)

    pending.flags.append(call() if when is None else jax.lax.cond(
        jax.lax.stop_gradient(when), call, lambda: jnp.int32(0)))
    return True


def collect_slabs(mesh, judge, slabs, shared):
    """Judge every slab on the device that holds it; one integer per slab leaves it.

    ``judge(rank, slabs, shared)`` is staged once for each rank with that
    device's own share of the x-sharded ``slabs`` and may collect one check.
    Reading a slab outside such a program would copy it to every device.
    """
    from rfx.stepping.rank import mesh_ranks, rank_shard_map
    from rfx.stepping.slab import place
    pending = _pending.get()
    assert pending is not None
    leaves, tree = jax.tree.flatten((slabs, shared))
    n_slabs = len(jax.tree.leaves(slabs))
    traced = [i for i, v in enumerate(leaves) if isinstance(v, jax.core.Tracer) or i < n_slabs and np.ndim(v)]
    cut = [i for i in traced if i < n_slabs and np.ndim(leaves[i])]
    whole = [i for i in traced if i not in cut]
    held = [None if i in traced else np.asarray(v) if isinstance(v, jax.Array) else v for i, v in enumerate(leaves)]

    def local(own, copies, *, rank):
        values = list(held)
        for i, v in zip(cut + whole, (*own, *copies)):
            values[i] = v
        slabs, shared = jax.tree.unflatten(tree, values)

        def branch(owner):
            def run():
                inner = _Pending(pending)
                token = _pending.set(inner)
                try:
                    judge(owner, slabs, shared)
                finally:
                    _pending.reset(token)
                if len(inner.flags) > 1:
                    raise ValueError('a slab may collect one check')
                return inner.flags[0] if inner.flags else jnp.int32(0)
            return run

        return jax.lax.switch(rank, [branch(owner) for owner in range(mesh.size)])[None]

    own = tuple(jax.lax.stop_gradient(leaves[i]) for i in cut)
    copies = tuple(place(jax.lax.stop_gradient(leaves[i]), NamedSharding(mesh, P())) for i in whole)
    pending.flags.append(rank_shard_map(local, mesh=mesh, in_specs=(P('x'), P()), out_specs=P('x'))(
        mesh_ranks(mesh), own, copies))


def checked_carry(carry, mesh):
    """Start with zero E only after all collected checks pass.

    Every device raises the first failure and adds the result to its own share
    of E. A refusal raised on one device alone would leave the others waiting
    at the first exchange until the process is ended. Checks staged later
    belong to the next solve of the same call.
    """
    pending = _pending.get()
    if pending is None:
        return carry
    flags = pending.take()
    if flags is None:
        return carry
    token = pending.raise_on(flags, mesh)
    pending.passed.append(token)
    pending.mesh = mesh
    state = carry['fdtd']
    ex = jax.shard_map(lambda ex, token: ex + token[0].astype(ex.dtype), mesh=mesh,
                       in_specs=(P('x'), P('x')), out_specs=P('x'))(state.ex, token)
    return dict(carry, fdtd=state._replace(ex=ex))
