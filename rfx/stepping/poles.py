"""Yee E-field updates for Debye and Lorentz/Drude pole media."""

from __future__ import annotations

from rfx.core.yee import FDTDState, curl_h
from rfx.materials.debye import DebyeCoeffs, DebyeState
from rfx.materials.lorentz import LorentzCoeffs, LorentzState
from rfx.stepping.metric import is_graded


def update_e_debye(
    state: FDTDState,
    coeffs: DebyeCoeffs,
    debye_state: DebyeState,
    dt: float,
    dx: float,
    periodic: tuple = (False, False, False),
    boundary=None,
    *, frame=None, owned=None, bloch=None, bloch_operand=None,
) -> tuple[FDTDState, DebyeState]:
    """E-field update with Debye ADE dispersion: :func:`update_e_poles`.

    Replaces update_e() when Debye materials are present; conductivity
    enters through the loss and cb.
    """
    new, polarization, _ = update_e_poles(
        state, dt, dx, debye=(coeffs, debye_state), periodic=periodic, boundary=boundary,
        frame=frame, owned=owned, bloch=bloch if bloch_operand is None else bloch_operand)
    return new, polarization


def update_e_lorentz(
    state: FDTDState,
    coeffs: LorentzCoeffs,
    lor_state: LorentzState,
    dt: float,
    dx: float,
    periodic: tuple = (False, False, False),
    boundary=None,
    *, frame=None, owned=None, bloch=None, bloch_operand=None,
) -> tuple[FDTDState, LorentzState]:
    """E-field update with Lorentz/Drude ADE dispersion: :func:`update_e_poles`."""
    new, _, polarization = update_e_poles(
        state, dt, dx, lorentz=(coeffs, lor_state), periodic=periodic, boundary=boundary,
        frame=frame, owned=owned, bloch=bloch if bloch_operand is None else bloch_operand)
    return new, polarization


def update_e_poles(state, dt, spacing, *, debye=None, lorentz=None, e_old=None,
                   periodic=(False, False, False), boundary=None, frame=None, owned=None,
                   bloch=None, wide_lorentz_drive=False):
    """Advance E and one or both pole families (Debye, Lorentz/Drude) one step.

    ``spacing`` is the uniform width or the graded triple of E-update inverse
    duals; the curl divides after the subtraction where two axes share one
    width. ``e_old`` is E^n for the polarization update, the state's E unless
    a slab passes its pre-exchange snapshot. ``wide_lorentz_drive`` goes to
    :func:`rfx.core.yee.curl_h`; only the graded adapter sets it.

    Update order:
    1. curl(H) (backward differences)
    2. Lorentz: v^{n+1} = (v^n + (c E^n - damping v^n)) - restoring P^n,
       P^{n+1} = P^n + v^{n+1}
    3. E^{n+1} = Ca E^n + Cb curl(H) + Σ Cc_d P_d^n - Cc_l Σ(P_l^{n+1} - P_l^n)
    4. Debye: P^{n+1} = α P^n + β (E^{n+1} + E^n)

    Every output is narrowed back to the dtype of the carry it came from.
    The coefficients are built at setup from ``grid.dt``, a numpy float64
    scalar that JAX types strongly, so under x64 they are float64 and would
    otherwise widen a float32 field or pole carry. The pole dtype promotes
    rather than pins, so a complex Bloch envelope keeps its imaginary
    polarization; setup promotes the initial pole carry to the field dtype
    before entering the scan.

    Returns ``(state, debye_state or None, lorentz_state or None)``.
    """
    from rfx.stepping.pole_support import update_e_box_fields

    curls = curl_h(state.hx, state.hy, state.hz, spacing, periodic, bloch=bloch, boundary=boundary,
                   scale_after=True, frame=frame, owned=owned, wide_lorentz_drive=wide_lorentz_drive)
    return update_e_box_fields(state, curls, dt, debye, lorentz, e_old=e_old, graded=is_graded(spacing))
