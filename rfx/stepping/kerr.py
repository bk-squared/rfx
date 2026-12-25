"""Instantaneous reactive Kerr correction for the E-field step."""

from __future__ import annotations

import jax
import jax.numpy as jnp
import numpy as np


def _index_strength(drive):
    """Solve ``u (1 + u)^2 = drive`` for ``u = chi3 |E|^2 / eps_r``, on the branch that starts at ``u = 0``.

    ``drive`` is ``chi3 |D|^2 / eps_r^3``, a pure number. With ``u = t^2`` (chi3 >= 0) the equation is
    ``t^3 + t = sqrt(drive)`` and has one real root; with ``u = -t^2`` (chi3 < 0) it is ``t - t^3 = sqrt(-drive)``
    and the branch ends at ``u = -1/3``, ``drive = -4/27``. A drive below that by more than
    rounding has no root on the branch: NaN.

    The closed form is a constant start for two Newton steps. The steps remove its rounding and carry the
    first and second derivatives, which the square root alone would make infinite at zero field.
    """
    fixed = jax.lax.stop_gradient(drive)
    scale, reach = 2.0 / 3.0 ** 0.5, 1.5 * 3.0 ** 0.5
    q = reach * jnp.sqrt(jnp.abs(fixed))
    rising = (scale * jnp.sinh(jnp.arcsinh(q) / 3.0)) ** 2
    falling = -(scale * jnp.sin(jnp.arcsin(jnp.where(fixed < 0, q, 0.0)) / 3.0)) ** 2
    u = jnp.where(fixed < 0, falling, rising)
    for _ in range(2):
        u = u - (u * (1.0 + u) ** 2 - drive) / ((1.0 + u) * (1.0 + 3.0 * u))
    return u


def apply_kerr_ade(state, e_prev, chi3_arr, eps_r_arr):
    """Apply the instantaneous **reactive** Kerr correction to the E-field.

    A Kerr χ³ nonlinearity is a REACTIVE, intensity-dependent permittivity
    (LOSSLESS — it changes the phase velocity, not the amplitude):

        D = ε0·(ε_r + χ³·|E|²)·E     ⇔     P_NL = ε0·χ³·|E|²·E

    This solves that constitutive relation SELF-CONSISTENTLY (the "D-based" update),
    which is the rigorous reactive Kerr.  The displacement is reconstructed from the
    pre-update field and advanced linearly, then E is recovered by solving the cubic::

        D_target/ε0 = ε_r·E_lin + χ³·|E^n|²·E^n           (advance D linearly)
        solve  ε_r·E^{n+1} + χ³·|E^{n+1}|²·E^{n+1} = D_target   (its real root, to rounding)

    where ``E_lin`` is the linear (ε_r) E-update the scan already produced.  This is
    STATELESS — D^n is exactly reconstructable from E^n since E^n itself solved the
    constitutive relation — so no auxiliary D-field is carried.

    **Why the self-consistent solve, not the earlier increment scaling** (``E^n +
    ΔE/(1+χ³|E^n|²/ε_r)``): the increment form applies ε_eff to the E-update increment
    ``ΔE ∝ ∂ₓH``, which is 90° out of phase with E, so the χ³ correction hits the
    increment where it is smallest ⇒ it UNDERESTIMATES the self-phase-modulation index
    shift. The true-CW absolute oracle (tests/oracle/test_kerr_spm_absolute_oracle.py, using
    ``waveform='continuous_wave'`` so ⟨E²⟩=A²/2 is unambiguous) pins the D-based operator at
    ratio ≈0.95 of the (3/8)χ³A² textbook (residual ~5% = Yee dispersion), while the increment
    form scores ~0.33 there — the gate cleanly discriminates them. (An earlier pulsed-source
    3D estimate read the pair as ~0.21× increment vs ~0.59× D-based — a comparator-independent
    2.8× relative gain, but its absolute scale was biased low by the pulsed-⟨E²⟩ ambiguity that the CW oracle resolves.)
    The scaling form ``E → E/(1+factor)`` was worse still — a nonlinear
    ABSORBER (phase-neutral to first order). χ³=0 ⇒ D_target=ε_r·E_lin, denom=ε_r ⇒
    E=E_lin (byte-identical).

    **Range.** For χ³ ≥ 0 the cubic has one real root at every field strength and this returns it.
    For χ³ < 0 the medium has a largest displacement, reached at |E|² = ε_r/(3|χ³|); a step that asks for
    more has no solution and the cell becomes NaN. The time step can give out earlier. A small change along
    the field sees the permittivity ε_r + 3χ³|E|², and a step of 0.99 of the vacuum limit is stable while
    that is at least 0.99² = 0.9801, so inside the material up to |E|² = (ε_r − 0.981)/(3|χ³|). On a surface
    facing a lower permittivity the limit is lower: the linear update divides by the mean ε_e of the four
    cells around the edge, this solve by the ε_r of one cell, and a small change sees ε_e(1 + 3χ³|E|²/ε_r).

    **Place in the step.** An incident wave, a waveguide port and the absorber add to E after the curl, each as
    a change of displacement over ε_r, so the time step calls this once they have. The law keeps no state, so
    two solves in a row equal one with the summed displacement: the sources come later and are solved again at
    their own nodes (:func:`apply_at_nodes`). A surface-impedance sheet and a solved lumped element (a series
    one, or a parallel one with an inductor) still act on E through the linear permittivity, and conductivity
    is divided out before the solve as if the cell were linear.

    Parameters
    ----------
    state : FDTDState
        State **after** every linear contribution to E (contains ``E_lin``).
    e_prev : tuple(jnp.ndarray, jnp.ndarray, jnp.ndarray)
        The E-field components (ex, ey, ez) **before** those contributions: ``E^n`` for the whole grid, the
        field just before injection at the drive nodes. Used to reconstruct D and form the co-located intensity.
    chi3_arr : jnp.ndarray, shape (Nx, Ny, Nz)
        Third-order susceptibility at each cell (m^2/V^2). Zero where linear ⇒ the
        cubic reduces to E=E_lin (byte-identical).
    eps_r_arr : jnp.ndarray, shape (Nx, Ny, Nz)
        Relative permittivity per cell (ε_r ≥ 1).

    Returns
    -------
    FDTDState with the reactive-Kerr-corrected E-field components.
    """
    ex_p, ey_p, ez_p = e_prev
    e_sq_p = ex_p ** 2 + ey_p ** 2 + ez_p ** 2
    dtx = eps_r_arr * state.ex + chi3_arr * e_sq_p * ex_p
    dty = eps_r_arr * state.ey + chi3_arr * e_sq_p * ey_p
    dtz = eps_r_arr * state.ez + chi3_arr * e_sq_p * ez_p
    drive = chi3_arr * ((dtx / eps_r_arr) ** 2 + (dty / eps_r_arr) ** 2 + (dtz / eps_r_arr) ** 2) / eps_r_arr
    denom = eps_r_arr * (1.0 + _index_strength(drive))

    return state._replace(ex=dtx / denom, ey=dty / denom, ez=dtz / denom)


def drive_nodes(drives):
    """Each node that an electric drive writes, once, as one index array per axis."""
    return tuple(np.unique(np.concatenate([np.stack(n) for n in drives.nodes.values()], axis=1), axis=1))


def apply_at_nodes(solve, state, before, chi3_arr, eps_r_arr, nodes):
    """Solve the Kerr law again at ``nodes``, for what was added to E since ``before``.

    All three components of a node change, because the law couples them through |E|². A node without χ³ keeps
    its bits.
    """
    chi3 = chi3_arr[nodes]
    added = state._replace(ex=state.ex[nodes], ey=state.ey[nodes], ez=state.ez[nodes])
    solved = solve(added, (before.ex[nodes], before.ey[nodes], before.ez[nodes]), chi3, eps_r_arr[nodes])
    keep = lambda new, old: jnp.where(chi3 != 0, new, old).astype(old.dtype)
    return state._replace(ex=state.ex.at[nodes].set(keep(solved.ex, added.ex)),
                          ey=state.ey.at[nodes].set(keep(solved.ey, added.ey)),
                          ez=state.ez.at[nodes].set(keep(solved.ez, added.ez)))
