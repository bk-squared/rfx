"""The line current of a microstrip port: the closed Ampere loop around the strip."""

from __future__ import annotations

import numpy as np

from rfx.sources.msl_half_strip import msl_half_widths


def msl_loop_current(
    hy_plane,
    hz_plane,
    *,
    j_lo: int,
    j_hi: int,
    k_trace_lo: int,
    k_trace_hi: int,
    dy_arr,
    dz_arr,
    direction: str,
    half: str | None = None,
):
    """Longitudinal trace current via the closed Ampere loop ``∮H·dl``.

    The microstrip trace conductor occupies the grid cells
    ``y ∈ [j_lo, j_hi]``, ``z ∈ [k_trace_lo, k_trace_hi]``.  The line
    current ``I(f)`` is the closed contour integral of the transverse H
    field around that conductor in the x-normal probe plane.  By the
    discrete Ampere identity on the Yee grid this contour integral
    equals the longitudinal current threading the trace::

        I = ∮ H·dl
          = + Σ_j  Hy[j, k_trace_lo-1]·dy     (bottom leg, below trace)
            − Σ_j  Hy[j, k_trace_hi  ]·dy     (top leg,    above trace)
            + Σ_k  Hz[j_hi,   k]·dz           (right leg)
            − Σ_k  Hz[j_lo-1, k]·dz           (left leg)

    with ``j`` spanning ``[j_lo, j_hi]`` on the horizontal legs and ``k``
    spanning ``[k_trace_lo, k_trace_hi]`` on the side legs.

    Yee staggering (rfx convention — ``rfx/core/yee.py``): ``Hy[i,j,k]``
    sits at ``z=(k+½)dz``, so ``Hy[·,·,k_trace_lo-1]`` is the edge on the
    bottom face of the trace block and ``Hy[·,·,k_trace_hi]`` the edge on
    the top face.  ``Hz[i,j,k]`` sits at ``y=(j+½)dy``, so
    ``Hz[·,j_hi,·]`` / ``Hz[·,j_lo-1,·]`` are the right / left side edges.

    A bottom-leg-only Hy integral undercounted
    ``I`` by ~1.5x — it dropped the air-side return Hy and the trace-edge
    Hz — which inflated the de-embedded Z0 to ~74 ohm vs the ~48 ohm
    analytic Hammerstad-Jensen value.  Closing the loop restores Ampere's
    law.

    Parameters
    ----------
    hy_plane, hz_plane : (n_freqs, ny, nz) complex
        x-normal DFT-plane accumulators for Hy and Hz at the probe plane.
    j_lo, j_hi : int
        Trace-conductor y-cell span (inclusive).
    k_trace_lo, k_trace_hi : int
        Trace-conductor z-cell span (inclusive).
    dy_arr, dz_arr : array
        Per-cell sizes along the ``a`` / ``b`` axes (uniform or
        non-uniform).
    direction : str
        Propagation direction, one of :data:`rfx.sources.msl_port.MSL_SUPPORTED_DIRECTIONS`.
        The raw contour integral is negated for POSITIVE-going ports
        (``"+x"``, ``"+y"``) and left as-is for negative-going ones.

        **Sign convention.** The returned ``I`` is positive for a forward quasi-TEM wave (``Z0 = V/I > 0``) only for a
        POSITIVE-going port. The contour is traversed
        right-handedly about ``+p_hat`` regardless of the direction sign,
        so the raw integral is the current along ``+p_hat`` for both
        signs; negating it only on positive-going ports leaves a
        negative-going port's ``I`` referenced the opposite way round.
        Measured on the committed thru fixture, each port on its OWN
        drive: ``Re((alpha - gamma)/I1)`` = **+57.52 ohm** for the
        ``"+x"`` port and **-57.56 ohm** for the ``"-x"`` port — same
        magnitude to 0.08 %, opposite sign.

        That is not a defect, it is the convention, and the lane is
        self-consistent about it: ``compute_msl_s_matrix`` multiplies the
        REPORTED ``Z0`` by ``msl_axis_roles(direction)[3]`` so both ports
        report positive, while the wave split ``a = (V + Z0*I)/2``,
        ``b = (V - Z0*I)/2`` consumes the un-normalised current at every
        port, which keeps ``S = B A^-1`` physical (same fixture:
        ``|S11| = |S22|`` to 5 decimals, reciprocity
        ``max ||S21| - |S12|| = 1.27e-05``, column power <= 0.99998).
        The mechanism behind the flip is that ``extract_msl_nprobe`` is
        fed raw physical coordinates, so ``alpha`` is the ``+p_hat``
        wave at BOTH ports and the ``(alpha - gamma)`` numerator swaps
        role with the direction — visible in the same measurement as
        ``|alpha| >> |gamma|`` at both ports on drive 0 and the reverse
        on drive 1.

        On the shipped fixture (VESSL 369367257265), the two ports read |Gamma| 0.1799 and 0.1759, reproduced to 4
        decimals by the cell-aligned and ±y-rotated variants. The fitted Zc is 41.9 Ω against the Hammerstad-Jensen 47.9
        Ω, a dx bias rather than evidence of a termination error. The passive port's reflection remains unexplained.

    Axis generality
    ----------------------------
    The parameter names above are the ``"+x"``-frame names, but what the
    body actually needs is the right-handed transverse pair ``(a, b)``
    with ``a_hat x b_hat = p_hat`` for propagation axis ``p``
    (:func:`rfx.sources.msl_port.msl_ampere_pair`).  Read the arguments in that frame:

    * ``hy_plane`` / ``hz_plane`` are ``H_a`` / ``H_b``, each indexed
      ``[freq, a_index, b_index]``;
    * ``j_lo``/``j_hi`` is the trace span along ``a``, ``k_trace_lo``/
      ``k_trace_hi`` the span along ``b``;
    * ``dy_arr``/``dz_arr`` are the per-cell sizes along ``a`` / ``b``.

    For ``"+x"`` that is ``(a, b) = (y, z)``, i.e. literally the legacy
    meaning — this function's arithmetic is unchanged.  For ``"+y"`` it
    is ``(a, b) = (z, x)``: ``H_a`` is **Hz** and ``H_b`` is **Hx**, and
    the caller must transpose the recorded y-normal plane (which the DFT
    probe stores as ``[freq, x, z]``) into ``[freq, z, x]``.

    Do not "generalise" this by swapping x and y.  That is a reflection,
    not a rotation: measured on the committed thru fixture's own recorded
    H planes, the cyclic pair reproduces the x-port current to 9.2e-8
    relative while the swap returns exactly ``-I`` (ratio -1.00000009),
    which silently inverts the S-matrix.  See :data:`rfx.sources.msl_port._MSL_CYCLIC_PAIR`.

    On a magnetic wall (``half``, see :func:`rfx.sources.msl_half_strip.msl_half_strip`) the loop is
    that of the whole strip: H along the width is even about the wall and H
    normal to the board is odd, so the leg beyond the wall is the image of
    the one opposite.

    Returns
    -------
    (n_freqs,) complex line current ``I(f)``.
    """
    from rfx.sources.msl_port import msl_ampere_pair, msl_axis_roles
    n_y = int(hy_plane.shape[1])
    n_z = int(hy_plane.shape[2])
    _prop, _w, _n, sign = msl_axis_roles(direction)
    a_wall, b_wall = (half, None) if msl_ampere_pair(direction)[0] == _w else (None, half)
    if ((k_trace_lo < 1 and b_wall != "lo") or (j_lo < 1 and a_wall != "lo")
            or k_trace_hi >= n_z or j_hi >= n_y):
        raise ValueError(
            "msl_loop_current: the Ampere loop runs one cell outside the "
            "trace block, so the trace needs >=1 cell of margin below it, "
            "above it, and on each side. Got "
            f"j=[{j_lo},{j_hi}], k_trace=[{k_trace_lo},{k_trace_hi}] "
            f"on a ({n_y},{n_z}) y-z plane."
        )
    dy = np.asarray(dy_arr, dtype=float)
    dz = np.asarray(dz_arr, dtype=float)
    js = slice(j_lo, j_hi + 1)
    ks = slice(k_trace_lo, k_trace_hi + 1)

    a_len = dy[js] if a_wall is None else msl_half_widths(dy, j_lo, j_hi, a_wall)
    b_len = dz[ks] if b_wall is None else msl_half_widths(dz, k_trace_lo, k_trace_hi, b_wall)

    bottom = (hy_plane[:, js, k_trace_lo - 1] * a_len).sum(axis=1)
    top = (hy_plane[:, js, k_trace_hi] * a_len).sum(axis=1)
    right = (hz_plane[:, j_hi, ks] * b_len).sum(axis=1)
    left = (hz_plane[:, j_lo - 1, ks] * b_len).sum(axis=1)
    if a_wall is not None:
        right, left = (right, -right) if a_wall == "lo" else (-left, left)
    if b_wall is not None:
        bottom, top = (-top, top) if b_wall == "lo" else (bottom, -bottom)

    i_loop = bottom - top + right - left
    if sign > 0:
        i_loop = -i_loop
    return i_loop
