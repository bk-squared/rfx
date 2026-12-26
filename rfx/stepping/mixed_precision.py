"""Refuse reverse differentiation through float16 field storage."""

import jax
import jax.numpy as jnp
from jax.extend.core import Primitive
from jax.interpreters import ad, batching, mlir

from rfx.errors import RfxUnsupported


def _refuse_transpose(cotangent):
    raise RfxUnsupported(
        "Reverse-mode differentiation through precision='mixed' is unsupported. "
        "Sensitivities of float16 electric and magnetic fields can underflow or "
        "overflow even when the measured fields are finite. Use precision='float32' "
        "for reverse mode or jax.jvp for a forward derivative."
    )


_mixed_output = Primitive("rfx_mixed_output")
_mixed_output.def_impl(lambda x: x)
_mixed_output.def_abstract_eval(lambda x: x)
mlir.register_lowering(_mixed_output, lambda ctx, x: [x])
batching.defvectorized(_mixed_output)
ad.deflinear(_mixed_output, _refuse_transpose)


def mixed_outputs(tree):
    """Mark each differentiable scan output before any measurement is unpacked.

    An identity with a transpose rule preserves JVPs and batching. Only a
    pullback through a marked result needs that rule, so an auxiliary result
    can coexist with an unrelated gradient. Wide accumulators also depend on
    the narrow fields and must carry the same restriction.
    """
    def mark(x):
        if hasattr(x, "dtype") and jnp.issubdtype(x.dtype, jnp.inexact):
            return _mixed_output.bind(x)
        return x

    return jax.tree.map(mark, tree)
