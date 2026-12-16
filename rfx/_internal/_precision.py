"""Precision admission and matrix-product precision for rfx.

On Ampere-class and newer NVIDIA GPUs, JAX's default precision for a float32
(and complex64) matrix product is TF32: the operands are rounded to a 10-bit
mantissa before multiplying, about 1e-3 relative per product. On an RTX 3090
that moved a completed S-parameter by up to 4e-4, twenty times the float32
bar of the ring-down tests; with ``HIGHEST`` the same tests agree to 1e-6.
CPUs and older GPUs compute the same thing either way.

Every ``jnp.einsum`` / ``jnp.matmul`` / ``jnp.dot`` / ``lax.conv*`` in rfx passes
``precision=HIGHEST``. A library routine whose derivative issues its own
products (``jnp.linalg.qr``) is called under
``jax.default_matmul_precision("highest")``. ``tests/contracts/test_matmul_precision.py``
lowers the entry points that reach them, including a gradient program, and
requires every ``stablehlo.dot_general`` and ``stablehlo.convolution`` to carry
``HIGHEST``, so a new contraction without it turns that test red on CPU.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Literal

import jax
import jax.numpy as jnp
import numpy as np

from rfx.backend import backend_class

HIGHEST = jax.lax.Precision.HIGHEST


FLOAT64_MODE_ERROR = (
    "precision='float64' needs JAX 64-bit mode, which is off in this process: "
    "rfx would compute in float32. Build and run the Simulation inside a scoped "
    "`with jax.enable_x64():` block (do not switch it on at module level)."
)


FLOAT64_MPS_ERROR = (
    "precision='float64' and JAX 64-bit mode are not available on the "
    "Apple-silicon 'mps' JAX backend: the device has no float64, so rfx would "
    "compute in float32 or return wrong complex128 values. Use "
    "precision='float32' with 64-bit mode off on this backend, or run float64 "
    "on the CPU with JAX_PLATFORMS=cpu."
)


@dataclass(frozen=True)
class PrecisionPolicy:
    """Storage, compute, accumulation and host synthesis precision for one run."""

    name: Literal["float32", "mixed", "float64"]
    field_real: object
    field_complex: object
    coeff_real: object
    coeff_complex: object
    accum_real: object
    accum_complex: object
    host_derived_real: object = np.float64
    host_derived_complex: object = np.complex128

    def field_dtype(self, *, complex_fields=False):
        """Return the requested real or complex field storage dtype."""
        return self.field_complex if complex_fields else self.field_real

    def compute_dtype(self, arr_dtype):
        """Promote arithmetic without narrowing complex or double fields."""
        return jnp.promote_types(jnp.dtype(arr_dtype), self.coeff_real)

    @property
    def sparam_accum_complex(self):
        """Use the same DFT accumulation precision on every runner lane."""
        return jnp.result_type(self.accum_complex, jnp.float64)


def resolve_precision_policy(precision):
    """Resolve precision without allocating or changing the caller's JAX mode."""
    if precision not in ("float32", "mixed", "float64"):
        raise ValueError(f"Unknown precision {precision!r}; use 'float32', 'mixed' or 'float64'.")
    if (precision == "float64" or jax.config.x64_enabled) and backend_class().name == "mps":
        raise ValueError(FLOAT64_MPS_ERROR)
    if precision == "float64":
        if not jax.config.x64_enabled:
            raise ValueError(FLOAT64_MODE_ERROR)
        return PrecisionPolicy(precision, jnp.float64, jnp.complex128,
                               jnp.float64, jnp.complex128, jnp.float64, jnp.complex128)
    return PrecisionPolicy(precision, jnp.float16 if precision == "mixed" else jnp.float32,
                           jnp.complex64, jnp.float32, jnp.complex64,
                           jnp.float32, jnp.complex64)


def policy_from_array_dtype(dtype):
    """Derive functional API precision from the effective JAX array dtype."""
    effective = jax.dtypes.canonicalize_dtype(jnp.dtype(dtype))
    if effective in (jnp.dtype(jnp.float64), jnp.dtype(jnp.complex128)):
        return resolve_precision_policy("float64")
    return resolve_precision_policy("mixed" if effective == jnp.dtype(jnp.float16) else "float32")


def ambient_precision_policy():
    """Resolve working precision from the caller's scoped x64 mode."""
    return resolve_precision_policy("float64" if jax.config.x64_enabled else "float32")


def resolve_field_dtype(precision):
    """Return the real field storage dtype for float64 or mixed, otherwise None (default float32)."""
    policy = resolve_precision_policy(precision)
    return policy.field_real if precision in ("float64", "mixed") else None


def resolve_coefficient_dtype(precision):
    """Compatibility wrapper for coefficient precision."""
    return resolve_precision_policy(precision).coeff_real
