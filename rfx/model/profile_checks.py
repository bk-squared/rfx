"""Order realized mesh checks before the first distributed field update."""
from contextlib import contextmanager
from contextvars import ContextVar

import jax
import jax.numpy as jnp
import numpy as np
from jax.sharding import NamedSharding, PartitionSpec as P

_pending = ContextVar("distributed_mesh_checks", default=None)


@contextmanager
def profile_checks(sim, distributed):
    """Share one validation scope across setup, port and probe resolution."""
    from rfx.core.jax_utils import is_tracer
    active = distributed and any(is_tracer(getattr(sim, name, None))
                                 for name in ("_dx_profile", "_dy_profile", "_dz_profile"))
    token = _pending.set([] if active else None)
    try:
        yield
    finally:
        _pending.reset(token)


def collect(check, operands):
    """Retain the normal check and its primal inputs for one ordered host call."""
    pending = _pending.get()
    if pending is None:
        return False
    pending.append((check, jax.tree.map(jax.lax.stop_gradient, operands)))
    return True


def checked_carry(carry, mesh):
    """Start with zero E only after all position and width checks pass.

    Every device runs the checks and adds the result to its own share of E. A
    refusal raised on one device alone would leave the others waiting at the
    first exchange until the process is ended.
    """
    checks = _pending.get()
    if not checks:
        return carry
    callbacks, inputs = zip(*checks)
    checks.clear()

    def validate(values):
        for check, operands in zip(callbacks, values, strict=True):
            check(*operands)
        return np.int32(0)

    if not any(isinstance(v, jax.core.Tracer) for v in jax.tree.leaves(inputs)):
        validate(jax.device_get(inputs))
        return carry
    from rfx._traced_check import traced_check
    from rfx.stepping.slab import place

    def admit(ex, *operands):
        token = traced_check("graded mesh", "realized cells", validate, jax.tree.unflatten(tree, operands),
                             result_shape=jax.ShapeDtypeStruct((), jnp.int32))
        return ex + token.astype(ex.dtype)

    leaves, tree = jax.tree.flatten(inputs)
    copies = [place(leaf, NamedSharding(mesh, P())) for leaf in leaves]
    state = carry['fdtd']
    ex = jax.shard_map(admit, mesh=mesh, in_specs=(P('x'), *(P() for _ in copies)), out_specs=P('x'))(state.ex, *copies)
    return dict(carry, fdtd=state._replace(ex=ex))
