"""Yee time-step kernels, operating on explicit field and material arrays."""
from __future__ import annotations

from functools import partial

import jax
import jax.numpy as jnp

from rfx._internal import _realized
from rfx.core.yee import (
    FDTDState, MaterialArrays, MU_0,
    _diff_fwd_o, _require_pmc_stencil,
    _nu_e_metric_kwargs, _require_nu_aniso_metrics, _shift_fwd,
    component_e_materials, component_h_materials, curl_h,
    e_component_coeffs as e_component_coeffs,

)
from rfx.stepping.metric import is_graded, refuse_graded_fourth_order, scaled, uniform_spacing

from rfx.core.small_loss import (
    _electric_loss_coeffs, _inverse_electric_loss_coeffs, _material_loss_coeffs,
)


def _working_dtype(field, dx):
    """A complex field on one width steps in complex64; every other field keeps its type, at least float32."""
    if jnp.iscomplexobj(field) and not is_graded(dx):
        return jnp.complex64
    return jnp.promote_types(field.dtype, jnp.float32)


@partial(jax.jit, static_argnames=("periodic", "stencil_order", "bloch", "high_wall", "boundary"))
def update_h(state: FDTDState, materials: MaterialArrays, dt: float, dx: float | tuple,
             periodic: tuple = (False, False, False),
             stencil_order: int = 2,
             bloch: tuple | None = None, *, high_wall: tuple[bool, bool, bool],
             magnetic_factors=(None, None, None),
             h_row_factors=(None, None, None), bloch_operand=None, boundary=None,
             free=(None, None, None), cell_sizes=None) -> FDTDState:
    """Magnetic field half-step update (Faraday's law).

    H^{n+1/2} = H^{n-1/2} - (dt / μ) * curl(E^n)

    A scalar ``dx`` is shared by the three axes and divides. A triple gives
    each axis a width that divides or a one-dimensional H-update inverse
    primal metric that multiplies (:func:`rfx.stepping.metric.scaled`). The
    graded form needs realized component materials or the primal
    ``cell_sizes`` of the mu means.

    periodic: tuple of 3 bools selecting periodic boundary per axis (x, y, z).
    stencil_order: 2 (default, byte-identical) or 4 (Fang (2,4) wide stencil).
        Between the PEC walls named by ``boundary`` it reads their images; a
        non-periodic axis without that keeps second-order rows at its ends.
    free: with order 4 and metal inside the box, the open share of each E edge.
    bloch: None (default, real path, byte-identical) or a length-3 tuple of
        per-axis complex phases ``exp(-j·k_axis·dx)`` for the oblique-periodic
        Bloch field-transformation.  When set, the fields must be a
        complex dtype (the transformed envelope P); requires stencil_order=2.
    """
    if bloch_operand is not None:
        bloch = bloch_operand
    so = stencil_order
    if so not in (2, 4):
        raise ValueError(f"stencil_order must be 2 or 4, got {so}")
    _require_pmc_stencil(so, boundary)
    refuse_graded_fourth_order(dx, so)
    if materials.wire_factors is not None and so != 2:
        raise NotImplementedError("PEC PolylineWire radius requires the second-order Yee stencil")
    if materials.mu_r_wire is not None and so != 2:
        raise NotImplementedError("wire-port radius requires the second-order Yee stencil")
    if bloch is not None and so != 2:
        raise ValueError(
            f"bloch phase (oblique-periodic BC) requires stencil_order=2, got {so}"
        )
    if materials.components is None and cell_sizes is None and is_graded(dx):
        raise ValueError("graded H update requires realized component materials or primal cell_sizes")

    _fdtype = state.ex.dtype
    _cdtype = _working_dtype(state.ex, dx)
    ex = state.ex.astype(_cdtype)
    ey = state.ey.astype(_cdtype)
    ez = state.ez.astype(_cdtype)
    mu = (materials.components.mu_update if materials.components is not None
          else component_h_materials(materials, periodic, high_wall=high_wall, cell_sizes=cell_sizes))
    if _realized.ACTIVE is not None:
        mu = _realized.magnetic(materials, mu, "yee.H", periodic=periodic, cell_sizes=cell_sizes)
    mu_x, mu_y, mu_z = (m * MU_0 for m in mu)
    ch_x, ch_y, ch_z = dt / mu_x, dt / mu_y, dt / mu_z

    from rfx.boundaries.pmc import magnetic_update_coefficients
    ch_x, ch_y, ch_z = magnetic_update_coefficients(
        (ch_x, ch_y, ch_z), h_row_factors)

    axes = dx if isinstance(dx, tuple) else uniform_spacing(dx).h

    curl_x = (
        scaled(_diff_fwd_o(ez, 1, periodic, so, bloch, boundary=boundary, free=free[2]), 1, axes[1])
        - scaled(_diff_fwd_o(ey, 2, periodic, so, bloch, boundary=boundary, free=free[1]), 2, axes[2])
    )
    curl_y = (
        scaled(_diff_fwd_o(ex, 2, periodic, so, bloch, boundary=boundary, free=free[0]), 2, axes[2])
        - scaled(_diff_fwd_o(ez, 0, periodic, so, bloch, boundary=boundary, free=free[2]), 0, axes[0])
    )
    curl_z = (
        scaled(_diff_fwd_o(ey, 0, periodic, so, bloch, boundary=boundary, free=free[1]), 0, axes[0])
        - scaled(_diff_fwd_o(ex, 1, periodic, so, bloch, boundary=boundary, free=free[0]), 1, axes[1])
    )

    hx = (state.hx.astype(_cdtype) - ch_x * curl_x).astype(_fdtype)
    hy = (state.hy.astype(_cdtype) - ch_y * curl_y).astype(_fdtype)
    hz = (state.hz.astype(_cdtype) - ch_z * curl_z).astype(_fdtype)

    from rfx.boundaries.pmc import magnetic_update_fields
    hx, hy, hz = magnetic_update_fields((hx, hy, hz), magnetic_factors)

    return state._replace(hx=hx, hy=hy, hz=hz)


def _edge_metrics(materials, dx, cell_sizes):
    """Primal metrics of the E-edge means: a graded triple cannot do without them."""
    if cell_sizes is None and not is_graded(dx):
        return {}
    return _nu_e_metric_kwargs(materials, dx, cell_sizes)


def update_e_box(state: FDTDState, prev: FDTDState, box: tuple,
                 ca, cb, dx: float | tuple,
                 periodic: tuple = (False, False, False),
                 stencil_order: int = 2,
                 bloch: tuple | None = None,
                 inv_d: tuple | None = None, *, boundary=None, frame=None) -> FDTDState:
    """Redo a box using the explicit public Ca/Cb recurrence.

    ``dx`` is one width or a per-axis triple as :func:`curl_h` takes it.
    ``inv_d`` is the earlier spelling of the graded triple: with it ``dx``,
    ``periodic``, ``stencil_order``, ``bloch`` and ``frame`` are unused and
    ``boundary`` supplies the periodic flags.
    """
    if inv_d is not None:
        dx, periodic, stencil_order, bloch, frame = tuple(inv_d), (False,) * 3, 2, None, None
    return _update_e_box_diagonal(state, prev, box, ca, cb, dx, periodic,
        stencil_order, bloch, boundary=boundary, frame=frame)


def _update_e_box_small_loss(state: FDTDState, prev: FDTDState, box: tuple,
                 a, cb, dx: float | tuple,
                 periodic: tuple = (False, False, False),
                 stencil_order: int = 2,
                 bloch: tuple | None = None,
                 *, boundary=None, frame=None, free=None) -> FDTDState:
    """Redo a private a/Cb box with the canonical small-loss grouping."""
    return _update_e_box_diagonal(state, prev, box, a, cb, dx, periodic,
        stencil_order, bloch, boundary=boundary, frame=frame, small_loss=True, free=free)


def _update_e_box_diagonal(state: FDTDState, prev: FDTDState, box: tuple,
                 diagonal, cb, dx: float | tuple,
                 periodic: tuple = (False, False, False),
                 stencil_order: int = 2,
                 bloch: tuple | None = None,
                 *, boundary=None, frame=None, small_loss=False,
                 free=None) -> FDTDState:
    """Redo a box with the explicitly selected diagonal representation.

    ``prev`` is the state BEFORE the grid-wide E update of this timestep. It
    carries the same H^{n+1/2} that update consumed (nothing between the two
    touches H). The private a/Cb representation uses the canonical outer
    subtraction; the public Ca/Cb representation retains its historical
    multiply/add recurrence. Coefficients need not come from ``materials``.

    Why it exists: the Yee E update is LINEAR in the fields, so reverse-mode
    AD needs the primal field only where a coefficient is a design variable.
    With ``materials`` left constant and only this box recomputed from a
    traced permittivity, every array the backward pass has to keep is
    box-shaped — ``prev.E`` and ``curl(H)`` enter only through the sliced
    products, and slicing and scatter are both linear (they save nothing).
    The grid-sized alternative is a traced ``materials.eps_r``, which puts
    six grid-sized arrays per step on the tape.

    ``diagonal`` and ``cb`` are box-shaped (or scalar), built once outside the
    time loop by the matching private or public builder. Each may be a 3-TUPLE
    (or list) of box-shaped arrays, one per E component in x, y, z order:
    component ``c`` is then updated with ``diagonal[c]``/``cb[c]``. Two things
    produce that form. The edge average makes every coefficient
    per-component — an E component takes the mean of eps and sigma over the
    four cells its edge touches — which is what
    :func:`rfx.model.materials._design_box_edge_coeffs` builds. And a conducting
    SHEET gives each component its own conductivity: its current runs
    along the two in-plane edges only, so the third component must keep the
    background coefficient while the other two carry the design conductivity.
    ``(v, v, v)`` is the scalar/array form cell for cell. Both sequence types
    are accepted here because :func:`rfx.model.resolve_design_box`
    accepts either for ``DesignBoxSpec.sigma``; it normalises what it builds
    to a tuple, so a list reaches this kernel only from a direct call.

    ``dx`` is one width or a per-axis triple as :func:`curl_h` takes it. The
    graded step passes the E-update inverse duals :func:`update_e_nu` uses, so
    the box reproduces the graded update the same way it reproduces the
    uniform one, with ``boundary`` supplying the periodic flags.

    Cost: one extra whole-grid ``curl_h`` per step, the same shared stencil
    helper the E update and the sheet operator use. Slicing H to the box
    plus a halo would avoid it, at the price of a second spelling of the
    stencil; measured on CPU the extra curl is repaid by the smaller tape.
    """
    i0, i1, j0, j1, k0, k1 = box
    sl = (slice(i0, i1), slice(j0, j1), slice(k0, k1))

    _fdtype = state.ex.dtype
    _cdtype = (
        jnp.complex64 if jnp.iscomplexobj(state.ex)
        else jnp.promote_types(state.ex.dtype, jnp.float32)
    )
    curl_x, curl_y, curl_z = curl_h(
        prev.hx.astype(_cdtype), prev.hy.astype(_cdtype),
        prev.hz.astype(_cdtype), dx, periodic, stencil_order, bloch,
        boundary=boundary, frame=frame, free=free)

    def _comp(v, c):
        """``v`` for every component, or the c-th entry of a 3-sequence."""
        return v[c] if isinstance(v, (tuple, list)) else v

    old_x = prev.ex[sl].astype(_cdtype)
    ex = ((old_x - (_comp(diagonal, 0) * old_x - _comp(cb, 0) * curl_x[sl]))
          if small_loss else (_comp(diagonal, 0) * old_x
          + _comp(cb, 0) * curl_x[sl])).astype(_fdtype)
    old_y = prev.ey[sl].astype(_cdtype)
    ey = ((old_y - (_comp(diagonal, 1) * old_y - _comp(cb, 1) * curl_y[sl]))
          if small_loss else (_comp(diagonal, 1) * old_y
          + _comp(cb, 1) * curl_y[sl])).astype(_fdtype)
    old_z = prev.ez[sl].astype(_cdtype)
    ez = ((old_z - (_comp(diagonal, 2) * old_z - _comp(cb, 2) * curl_z[sl]))
          if small_loss else (_comp(diagonal, 2) * old_z
          + _comp(cb, 2) * curl_z[sl])).astype(_fdtype)

    return state._replace(
        ex=state.ex.at[sl].set(ex),
        ey=state.ey.at[sl].set(ey),
        ez=state.ez.at[sl].set(ez),
    )


@partial(jax.jit, static_argnames=("periodic", "stencil_order", "bloch", "boundary", "high_wall"))
def update_e(state: FDTDState, materials: MaterialArrays, dt: float, dx: float | tuple,
             periodic: tuple = (False, False, False),
             stencil_order: int = 2,
             bloch: tuple | None = None, *, boundary=None, high_wall: tuple[bool, bool, bool],
             frame=None, owned=None, bloch_operand=None, free=None, cell_sizes=None, coeffs=None) -> FDTDState:
    """Electric field full-step update (Ampere's law).

    For lossy media with conductivity σ:
    E^{n+1} = E^n - (a * E^n - Cb * curl(H^{n+1/2}))

    x = σ*dt/(2ε), a = 2*x/(1+x)
    Cb = (dt/ε) / (1 + σ*dt/(2ε))

    ε and σ are per COMPONENT: a Yee E component sits on an edge
    shared by four cells, and takes the mean of their ε and σ — see
    :func:`edge_averaged_materials` for the physics and the boundary
    convention. Homogeneous regions are bit-identical to the cell-owned rule
    this replaces.

    periodic: tuple of 3 bools selecting periodic boundary per axis (x, y, z).
    stencil_order: 2 (default, byte-identical) or 4 (Fang (2,4) wide stencil).
        Between the PEC walls named by ``boundary`` it reads their images; a
        non-periodic axis without that keeps second-order rows at its ends.
    free: with order 4 and metal inside the box, the open share of each E edge.
    bloch: None (default, real path, byte-identical) or a length-3 tuple of
        per-axis complex phases ``exp(-j·k_axis·dx)`` for the oblique-periodic
        Bloch field-transformation; requires stencil_order=2 and complex
        fields.  The backward differences use the conjugate phase automatically.
    coeffs: the ``(a, cb)`` of the three components where the loop has them already.

    A triple ``dx`` of one-dimensional E-update inverse duals is the graded
    update: the edge means then take the primal ``cell_sizes``.
    """
    if bloch_operand is not None:
        bloch = bloch_operand
    so = stencil_order
    if so not in (2, 4):
        raise ValueError(f"stencil_order must be 2 or 4, got {so}")
    if bloch is not None and so != 2:
        raise ValueError(
            f"bloch phase (oblique-periodic BC) requires stencil_order=2, got {so}"
        )

    _fdtype = state.ex.dtype
    _cdtype = _working_dtype(state.ex, dx)
    hx = state.hx.astype(_cdtype)
    hy = state.hy.astype(_cdtype)
    hz = state.hz.astype(_cdtype)
    (a_x, a_y, a_z), (cb_x, cb_y, cb_z) = coeffs or _material_loss_coeffs(
        materials, dt, periodic, **_edge_metrics(materials, dx, cell_sizes), high_wall=high_wall)

    curl_x, curl_y, curl_z = curl_h(hx, hy, hz, dx, periodic, so, bloch,
                                  boundary=boundary, frame=frame, owned=owned, free=free)

    ex = (state.ex.astype(_cdtype) - (a_x * state.ex.astype(_cdtype) - cb_x * curl_x)).astype(_fdtype)
    ey = (state.ey.astype(_cdtype) - (a_y * state.ey.astype(_cdtype) - cb_y * curl_y)).astype(_fdtype)
    ez = (state.ez.astype(_cdtype) - (a_z * state.ez.astype(_cdtype) - cb_z * curl_z)).astype(_fdtype)

    return state._replace(
        ex=ex, ey=ey, ez=ez,
        step=state.step + 1,
    )


def update_h_nu(state: FDTDState, materials: MaterialArrays, dt: float,
                inv_dx_h: jnp.ndarray, inv_dy_h: jnp.ndarray, inv_dz_h: jnp.ndarray,
                *, cell_sizes=None, periodic=(False, False, False),
                 high_wall: tuple[bool, bool, bool]) -> FDTDState:
    """Graded H update: :func:`update_h` with the H-update inverse primals.

    The H-curl differences two E nodes that straddle a single cell, so each
    entry is the inverse of the LOCAL cell width.

    Parameters
    ----------
    inv_dx_h, inv_dy_h, inv_dz_h : (N,) arrays
        H-update inverse spacing ``inv_d_h[k] = 1/d[k]`` for k<N-1,
        ``inv_d_h[N-1] = 0`` on non-periodic axes; periodic axes use 1/d
        everywhere. Built by
        ``rfx.nonuniform._profile_to_inv_arrays`` (second return value).
        Without ``cell_sizes`` the widths are read back from them.

    The call stays inside the caller's trace: it adds no compiled boundary.
    """
    axes = (inv_dx_h, inv_dy_h, inv_dz_h)
    if cell_sizes is None:
        cell_sizes = tuple(1 / jnp.where(v > 0, v, v[-2]) for v in axes)
    return update_h.__wrapped__(state, materials, dt, axes, periodic=periodic,
                                high_wall=high_wall, cell_sizes=cell_sizes)


def update_e_nu(state: FDTDState, materials: MaterialArrays, dt: float,
                inv_dx: jnp.ndarray, inv_dy: jnp.ndarray, inv_dz: jnp.ndarray,
                *, boundary=None, cell_sizes=None, high_wall: tuple[bool, bool, bool],
                frame=None, owned=None, coeffs=None) -> FDTDState:
    """Graded E update: :func:`update_e` with the E-update inverse duals.

    The E-curl differences two H cell-centres, whose separation is the
    MEAN of the two adjacent cell widths.

    Parameters
    ----------
    inv_dx, inv_dy, inv_dz : (N,) arrays
        E-update inverse spacing ``inv_d_e[k] = 2/(d[k-1]+d[k])`` for
        k>=1, ``inv_d_e[0] = 1/d[0]``. Built by
        ``rfx.nonuniform._profile_to_inv_arrays`` (first return value).
    frame, owned
        On an x slab, its physical rows and which domain ends it holds
        (:func:`rfx.core.yee.h_neighbor`).

    The call stays inside the caller's trace: it adds no compiled boundary.
    """
    return update_e.__wrapped__(
        state, materials, dt, (inv_dx, inv_dy, inv_dz),
        periodic=boundary.periodic if boundary is not None else (False,) * 3,
        boundary=boundary, high_wall=high_wall, cell_sizes=cell_sizes, frame=frame, owned=owned, coeffs=coeffs)


def update_h_fast(state: FDTDState, ch: jnp.ndarray | tuple) -> FDTDState:
    """H update using pre-computed coefficient ``ch = dt/(mu*dx)``.

    Avoids recomputing material coefficients each timestep.
    Non-periodic boundaries only (uses ``_shift_fwd``).
    """
    _fdtype = state.ex.dtype
    _cdtype = jnp.promote_types(_fdtype, jnp.float32)
    ex = state.ex.astype(_cdtype)
    ey = state.ey.astype(_cdtype)
    ez = state.ez.astype(_cdtype)
    cx, cy, cz = ch if isinstance(ch, tuple) else (ch,) * 3
    hx = (state.hx.astype(_cdtype) - cx * ((_shift_fwd(ez, 1) - ez) - (_shift_fwd(ey, 2) - ey))).astype(_fdtype)
    hy = (state.hy.astype(_cdtype) - cy * ((_shift_fwd(ex, 2) - ex) - (_shift_fwd(ez, 0) - ez))).astype(_fdtype)
    hz = (state.hz.astype(_cdtype) - cz * ((_shift_fwd(ey, 0) - ey) - (_shift_fwd(ex, 1) - ex))).astype(_fdtype)
    return state._replace(hx=hx, hy=hy, hz=hz)


def update_e_fast(
    state: FDTDState,
    ca_ex: jnp.ndarray, ca_ey: jnp.ndarray, ca_ez: jnp.ndarray,
    cb_ex: jnp.ndarray, cb_ey: jnp.ndarray, cb_ez: jnp.ndarray,
    *, boundary=None,
) -> FDTDState:
    """E update using pre-computed per-component coefficients.

    ``ca_*`` and ``cb_*`` already include PEC zeroing when built with
    :func:`precompute_coeffs` and ``pec_axes``, so no separate
    ``apply_pec()`` call is needed.

    Non-periodic boundaries only (uses ``_shift_bwd``).
    """
    _fdtype = state.ex.dtype
    _cdtype = jnp.promote_types(_fdtype, jnp.float32)
    hx = state.hx.astype(_cdtype)
    hy = state.hy.astype(_cdtype)
    hz = state.hz.astype(_cdtype)
    curl_x, curl_y, curl_z = curl_h(
        hx, hy, hz, None, (False, False, False), boundary=boundary)
    ex = (ca_ex * state.ex.astype(_cdtype) + cb_ex * curl_x).astype(_fdtype)
    ey = (ca_ey * state.ey.astype(_cdtype) + cb_ey * curl_y).astype(_fdtype)
    ez = (ca_ez * state.ez.astype(_cdtype) + cb_ez * curl_z).astype(_fdtype)
    return state._replace(ex=ex, ey=ey, ez=ez, step=state.step + 1)


@_require_nu_aniso_metrics
@partial(jax.jit, static_argnames=("boundary", "high_wall",))
def update_e_nu_aniso(state: FDTDState, materials: MaterialArrays,
                      eps_ex: jnp.ndarray, eps_ey: jnp.ndarray, eps_ez: jnp.ndarray,
                      dt: float,
                      inv_dx: jnp.ndarray, inv_dy: jnp.ndarray, inv_dz: jnp.ndarray,
                      *, boundary=None, cell_sizes=None, high_wall: tuple[bool, bool, bool]) -> FDTDState:
    """Graded anisotropic E update: :func:`update_e_aniso` with the inverse duals.

    The raw-cell metric check and the compiled boundary are this entry's own.
    With ``subpixel_smoothing="full_tensor"`` the node tensor's
    off-diagonal increment is added as on the uniform path, its couplings
    weighted by the local cell sizes.
    """
    return update_e_aniso(
        state, materials, eps_ex, eps_ey, eps_ez, dt, (inv_dx, inv_dy, inv_dz),
        periodic=boundary.periodic if boundary is not None else (False,) * 3,
        boundary=boundary, cell_sizes=cell_sizes, high_wall=high_wall)


@partial(jax.jit, static_argnames=("periodic", "bloch", "boundary", "high_wall"))
def update_e_aniso_inv(state: FDTDState, materials: MaterialArrays,
                       inv_xx: jnp.ndarray, inv_yy: jnp.ndarray, inv_zz: jnp.ndarray,
                       dt: float, dx: float,
                       periodic: tuple = (False, False, False), bloch: tuple | None = None,
                       *, boundary=None, high_wall: tuple[bool, bool, bool], bloch_operand=None) -> FDTDState:
    """Electric field update with per-component **inverse** permittivity.

    Stage 2 production form: takes the diagonal of the inverse-eps
    tensor (``inv_xx``, ``inv_yy``, ``inv_zz``) and uses it directly in
    the Yee update via *multiplication*. Numerically stable in the PEC
    limit (``inv = 0``): the private a/Cb coefficients reduce to ``a = 0``,
    ``Cb = 0`` cleanly, freezing the field. Compare to
    :func:`update_e_aniso` (forward-eps form), which would compute
    ``1/(eps + 1e-30)`` and produce a huge but finite scaling — the
    NaN-trap path the original Stage 1 implementation hit.

    Derivation: ``stage2_ca_cb_derivation.md`` §5. Let ``μ = 1/ε_r``
    (per-component dimensionless inverse permittivity); then
    ``ε_abs = ε₀/μ``, so:

        loss = σ · dt · μ / (2 · ε₀)
        a    = 2 · loss / (1 + loss)
        Cb   = (dt · μ / ε₀) / (1 + loss)
        E^{n+1} = E^n − (a · E^n − Cb · curl(H^{n+1/2}))

    For PEC tangential (``μ = 0``): loss = 0 → a = 0, Cb = 0 → field
    frozen. For dielectric (μ = 1/ε_r): same numerical form as the
    legacy ``update_e_aniso`` to within float-arithmetic ordering
    (~5 ULP). For partial-PEC perpendicular (``μ = (1−f)/ε_out``):
    finite scaling, no division hazard.

    Parameters
    ----------
    state : FDTDState
    materials : MaterialArrays
        Used only for ``sigma`` (conductivity, isotropic per cell).
        ``materials.eps_r`` is **not** consulted — the per-component
        inverse permittivity passed via ``inv_xx``/``inv_yy``/``inv_zz``
        is the source of truth.
    inv_xx, inv_yy, inv_zz : jnp.ndarray
        Per-component inverse-permittivity arrays (shape grid.shape,
        dtype float32). Typical sources:
        :func:`rfx.geometry.smoothing.compute_inv_eps_tensor_diag`.
    dt, dx : float
        ``dx`` is a width. Graded inverse spacings are refused: the
        conductivity means here take no cell sizes.
    periodic : tuple of 3 bools
    """
    if is_graded(dx):
        raise NotImplementedError(
            "update_e_aniso_inv takes a cell width; graded inverse spacings go to update_e_nu_aniso")
    _fdtype = state.ex.dtype
    _cdtype = jnp.promote_types(_fdtype, jnp.float32)
    hx = state.hx.astype(_cdtype)
    hy = state.hy.astype(_cdtype)
    hz = state.hz.astype(_cdtype)
    sigma_ex, sigma_ey, sigma_ez = (materials.components.sigma_update if materials.components is not None
        else component_e_materials(materials, periodic, high_wall=high_wall)[1])

    a_ex, cb_ex = _inverse_electric_loss_coeffs(inv_xx, sigma_ex, dt)
    a_ey, cb_ey = _inverse_electric_loss_coeffs(inv_yy, sigma_ey, dt)
    a_ez, cb_ez = _inverse_electric_loss_coeffs(inv_zz, sigma_ez, dt)

    if bloch_operand is not None:
        bloch = bloch_operand
    curl_x, curl_y, curl_z = curl_h(hx, hy, hz, dx, periodic, bloch=bloch, boundary=boundary)

    ex = (state.ex.astype(_cdtype) - (a_ex * state.ex.astype(_cdtype) - cb_ex * curl_x)).astype(_fdtype)
    ey = (state.ey.astype(_cdtype) - (a_ey * state.ey.astype(_cdtype) - cb_ey * curl_y)).astype(_fdtype)
    ez = (state.ez.astype(_cdtype) - (a_ez * state.ez.astype(_cdtype) - cb_ez * curl_z)).astype(_fdtype)

    return state._replace(
        ex=ex, ey=ey, ez=ez,
        step=state.step + 1,
    )


def update_e_aniso(state: FDTDState, materials: MaterialArrays,
                   eps_ex: jnp.ndarray, eps_ey: jnp.ndarray, eps_ez: jnp.ndarray,
                   dt: float, dx: float | tuple,
                   periodic: tuple = (False, False, False), bloch: tuple | None = None,
                   *, boundary=None, high_wall: tuple[bool, bool, bool], bloch_operand=None,
                   cell_sizes=None) -> FDTDState:
    """Electric field update with per-component anisotropic permittivity.

    Same as :func:`update_e` but uses separate permittivity arrays for
    each E-field component (Ex, Ey, Ez) to support subpixel smoothing.

    The conductivity from ``materials.sigma`` is still applied isotropically.

    Parameters
    ----------
    state : FDTDState
    materials : MaterialArrays
        Used only for ``sigma`` (conductivity).
    eps_ex, eps_ey, eps_ez : jnp.ndarray
        Per-component relative permittivity arrays, each of shape (Nx, Ny, Nz).
    dt : float
    dx : float, or the graded triple of E-update inverse duals
        The graded form takes ``cell_sizes`` for the edge means and is not
        recorded as a realized model, as :func:`update_e_nu_aniso` never was.
    periodic : tuple of 3 bools
    """
    _fdtype = state.ex.dtype
    _cdtype = jnp.promote_types(_fdtype, jnp.float32)
    hx = state.hx.astype(_cdtype)
    hy = state.hy.astype(_cdtype)
    hz = state.hz.astype(_cdtype)
    sigma_ex, sigma_ey, sigma_ez = (materials.components.sigma_update if materials.components is not None
        else component_e_materials(materials, periodic, high_wall=high_wall,
                                   **_edge_metrics(materials, dx, cell_sizes))[1])

    if _realized.ACTIVE is not None and not isinstance(dx, tuple):
        (eps_ex, eps_ey, eps_ez), (sigma_ex, sigma_ey, sigma_ez) = _realized.electric(
            materials, (eps_ex, eps_ey, eps_ez),
            (sigma_ex, sigma_ey, sigma_ez), "aniso.E", periodic=periodic)

    a_ex, cb_ex = _electric_loss_coeffs(eps_ex, sigma_ex, dt)
    a_ey, cb_ey = _electric_loss_coeffs(eps_ey, sigma_ey, dt)
    a_ez, cb_ez = _electric_loss_coeffs(eps_ez, sigma_ez, dt)

    if bloch_operand is not None:
        bloch = bloch_operand
    curl_x, curl_y, curl_z = curl_h(hx, hy, hz, dx, periodic, bloch=bloch, boundary=boundary)

    ex = (state.ex.astype(_cdtype) - (a_ex * state.ex.astype(_cdtype) - cb_ex * curl_x)).astype(_fdtype)
    ey = (state.ey.astype(_cdtype) - (a_ey * state.ey.astype(_cdtype) - cb_ey * curl_y)).astype(_fdtype)
    ez = (state.ez.astype(_cdtype) - (a_ez * state.ez.astype(_cdtype) - cb_ez * curl_z)).astype(_fdtype)

    tensor = materials.components.tensor if materials.components is not None else None
    if tensor is not None and tensor.node_smoothing is not None:
        from rfx.core.node_tensor import add_node_increment
        ex, ey, ez = add_node_increment(
            (ex, ey, ez), (state.ex, state.ey, state.ez), (curl_x, curl_y, curl_z), tensor.node_smoothing,
            (eps_ex, eps_ey, eps_ez), (sigma_ex, sigma_ey, sigma_ez), dt,
            periodic=periodic, boundary=boundary)

    return state._replace(
        ex=ex, ey=ey, ez=ez,
        step=state.step + 1,
    )
