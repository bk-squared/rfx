from __future__ import annotations

from rfx._internal._precision import policy_from_array_dtype, resolve_precision_policy
import jax.numpy as jnp


def _make_mats(shape, dtype=None):
    """Create vacuum MaterialArrays."""
    dtype = resolve_precision_policy("float32").coeff_real if dtype is None else policy_from_array_dtype(dtype).coeff_real
    from rfx.core.yee import MaterialArrays
    return MaterialArrays(
        eps_r=jnp.ones(shape, dtype=dtype),
        sigma=jnp.zeros(shape, dtype=dtype),
        mu_r=jnp.ones(shape, dtype=dtype),
    )


def _update_h_only(ex, ey, ez, hx, hy, hz, dt, dx, mats=None, *, high_wall):
    """H half-step only (Faraday)."""
    from rfx.core.yee import FDTDState
    from rfx.stepping import update_h
    shape = ex.shape
    state = FDTDState(ex=ex, ey=ey, ez=ez, hx=hx, hy=hy, hz=hz,
                      step=jnp.array(0, dtype=jnp.int32))
    if mats is None:
        mats = _make_mats(shape, ex.dtype)
    state = update_h(state, mats, dt, dx, high_wall=high_wall)
    return state.hx, state.hy, state.hz


def _update_e_only(ex, ey, ez, hx, hy, hz, dt, dx, mats=None,
                   pec_mask=None, boundary_pec=True, *, high_wall):
    """E full-step only (Ampere) + PEC."""
    from rfx.core.yee import FDTDState
    from rfx.stepping import update_e
    from rfx.boundaries.pec import apply_pec, apply_pec_mask
    shape = ex.shape
    state = FDTDState(ex=ex, ey=ey, ez=ez, hx=hx, hy=hy, hz=hz,
                      step=jnp.array(0, dtype=jnp.int32))
    if mats is None:
        mats = _make_mats(shape, ex.dtype)
    state = update_e(state, mats, dt, dx, high_wall=high_wall)
    if pec_mask is not None:
        state = apply_pec_mask(state, pec_mask)
    if boundary_pec:
        state = apply_pec(state)
    return state.ex, state.ey, state.ez




def _face_nonvacuum(mats, face_slice):
    return (
        jnp.any(jnp.abs(mats.eps_r[face_slice] - 1.0) > 1e-12)
        or jnp.any(jnp.abs(mats.mu_r[face_slice] - 1.0) > 1e-12)
    )

