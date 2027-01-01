"""Per-step conformal PEC and resistive-sheet electric-field operators."""

from dataclasses import replace

import jax.numpy as jnp


def apply_conformal_pec(state, pec_mask_ex, pec_mask_ey, pec_mask_ez):
    """Apply conformal PEC: zero E inside PEC, leave partial cells to update coefficients.

    For cells with w=0 (fully inside PEC): force E=0.
    For cells with 0<w<1 (partial PEC): do NOT multiply E by w every step.
    The Dey-Mittra correction for partial cells should be applied by modifying
    the material eps_r via `conformal_eps_correction()` once at setup time.

    The boolean w == 0 masks are formed by core_step_invariants in
    uniform_setup before the compiled loop. Call AFTER update_e each timestep.
    Non-boolean masks raise TypeError: float weights given here would zero
    every open edge and leave the PEC interior; the weight-taking form is
    ``rfx.geometry.conformal.apply_conformal_pec``.
    """
    for name, mask in (("pec_mask_ex", pec_mask_ex), ("pec_mask_ey", pec_mask_ey),
                       ("pec_mask_ez", pec_mask_ez)):
        dtype = getattr(mask, "dtype", None)
        if dtype is None or not jnp.issubdtype(dtype, jnp.bool_):
            raise TypeError(
                f"{name} must be a boolean w == 0 mask, got dtype {dtype}; "
                "rfx.geometry.conformal.apply_conformal_pec takes the weights")
    return state._replace(
        ex=jnp.where(pec_mask_ex, 0.0, state.ex),
        ey=jnp.where(pec_mask_ey, 0.0, state.ey),
        ez=jnp.where(pec_mask_ez, 0.0, state.ez),
    )


def sheet_step_masks(ctx):
    """Keep only edge ownership after forming the two coefficients per tangent."""
    return replace(ctx, sigma_sheet=None, footprint=None)


def sheet_takes_added(coeffs):
    """Whether :func:`rfx.materials.thin_conductor.sheet_edge_coeffs` formed the share for added terms."""
    return coeffs is not None and any(c is not None and len(c) == 3 for c in coeffs)


def added_e(before, after):
    """What a stage added to E, in at least float32."""
    dtype = jnp.promote_types(before.ex.dtype, jnp.float32)
    return tuple(getattr(after, name).astype(dtype) - getattr(before, name).astype(dtype)
                 for name in ("ex", "ey", "ez"))


def apply_sheet_impedance_e(state, e_prev, curls, ctx, coeffs, added=None):
    """Apply the node-thin resistive-sheet E update at tangential edges.

    Runs AFTER ``apply_pec_mask``/``apply_pec_occupancy`` and BEFORE domain
    PEC face writes, lumped updates, S-parameter DFT sampling and source
    injection. The following face writes enforce PEC wins on overlap at
    domain walls too. At every masked
    tangential edge the standard E-update result is REPLACED by::

        E^{n+1} = A * E^n + B * (curlH^{n+1/2} + J)

    with ``curls`` computed by the SAME stencil helpers the kernels use
    (``rfx.core.yee.curl_h``, uniform or graded) from the same H the E-update
    consumed. ``J`` is the current that the absorber, an incident wave or a
    waveguide port puts on the edge: they added ``Cb * J`` to E, and
    ``added`` holds that sum. Everywhere off-mask the state passes through untouched; the
    sheet-normal edge is never touched (its mask is all-False for a
    one-layer sheet).

    Parameters
    ----------
    state : FDTDState after the standard E update + boundary operators.
    e_prev : (ex, ey, ez) tuple — the E fields BEFORE the E update (E^n).
    curls : (curl_x, curl_y, curl_z) from the shared curl helper.
    ctx : SheetImpedanceCtx
    coeffs : one (A, B) or (A, B, B/Cb) per component from :func:`sheet_edge_coeffs`; ``None`` where the sheet
        has no edge.
    added : (ex, ey, ez), the change of E between the end of the E update and the end of its boundary terms;
        read with (A, B, B/Cb) only.
    """
    _fdtype = state.ex.dtype
    _cdtype = jnp.promote_types(_fdtype, jnp.float32)

    def _component(c, mask, field):
        if coeffs[c] is None:
            return field
        a, b, *share = coeffs[c]
        new = a * e_prev[c].astype(_cdtype) + b * curls[c]
        if share:
            new = new + share[0] * added[c]
        return jnp.where(mask, new.astype(_fdtype), field)

    ex = _component(0, ctx.mask_ex, state.ex)
    ey = _component(1, ctx.mask_ey, state.ey)
    ez = _component(2, ctx.mask_ez, state.ez)
    return state._replace(ex=ex, ey=ey, ez=ez)
